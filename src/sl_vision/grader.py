"""Post-outlining A/B/C strong-lens grading: 5-dimension physical+image scorecard + deepseek-flash visual grader."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
import numpy as np
from scipy import ndimage as ndi
from scipy.stats import skew

from .tools import LensToolbox


def compute_grading_features(toolbox: LensToolbox) -> dict[str, Any]:
    """Compute 5-dimension quantitative grading features on the final outlined state & calibrated FITS data.

    Dimensions:
      1. Lensing Geometry & Multi-Image Configuration (curvature, arc_center_on_fg, angular span, 180-deg counter-image, quadrants)
      2. Multi-Band Color Contrast & YattaLens Achromatic Consistency (color_dist_to_fg, 4-band blue_excess_snr, inter-image color match)
      3. Brightness, Radial Sharpness Gradient & PS Image-Quality Metrics (peak/diag SNR, edge gradient, local contrast, annulus histogram skewness)
      4. Counter-Evidence Penalties (foreground-colored companions only, core-stuck overlap)
    """
    toolbox._refresh_color_consistency()
    cx, cy = toolbox.fg_center_xy
    h, w = toolbox.shape
    yy, xx = np.indices((h, w))
    px_scale = max(toolbox.pixel_scale_arcsec, 1e-4)
    r_arcsec = np.hypot(xx - cx, yy - cy) * px_scale

    # 1. Filter to inner valid lens candidates (inside angular threshold)
    all_dets = list(toolbox.detections.values())
    inner_dets = [d for d in all_dets if not d.metrics.get("outside_lens_radius_flag", False)]
    blue_dets = [
        d for d in inner_dets
        if d.metrics.get("color_verdict") in ("PRIMARY_ARC", "MATCH_ARC", "BLUE_OTHER")
        or (d.metrics.get("dmag_vis_h") is not None and float(d.metrics["dmag_vis_h"]) <= -0.35)
    ]
    # Active lens candidates: prefer blue inner detections; fall back to inner non-FG-colored or curved-on-FG arcs (red arcs!)
    active_dets = [
        d for d in inner_dets
        if d in blue_dets
        or (d.metrics.get("arc_center_on_fg") is True and d.kind == "arc")
        or (d.metrics.get("color_verdict") not in ("FG_COLOR_COMP", "OUTER_GAL"))
    ]
    if not active_dets:
        active_dets = inner_dets

    # --- Dimension 1: Geometry & Multi-Image Configuration ---
    max_span_deg = max((float(d.metrics.get("angular_span_deg", 0.0)) for d in active_dets), default=0.0)
    total_span_deg = min(360.0, sum(float(d.metrics.get("angular_span_deg", 0.0)) for d in active_dets))
    has_arc_on_fg = any(d.metrics.get("arc_center_on_fg") is True for d in active_dets)
    max_curv_gain = max(
        (float(d.metrics.get("curvature_vs_line_ratio") or 1.0) for d in active_dets),
        default=1.0,
    )
    max_axis_ratio = max((float(d.metrics.get("axis_ratio", 1.0)) for d in active_dets), default=1.0)
    max_tang_align = max((float(d.metrics.get("tangential_alignment", 0.0)) for d in active_dets), default=0.0)

    # Multi-image azimuthal configuration (180-deg counter-image & quadrant coverage)
    azimuths = [float(d.metrics.get("azimuth_deg", 0.0)) for d in active_dets]
    has_counter_180 = False
    for i in range(len(azimuths)):
        for j in range(i + 1, len(azimuths)):
            diff = abs(((azimuths[i] - azimuths[j] + 180.0) % 360.0) - 180.0)
            if diff >= 125.0:
                has_counter_180 = True
                break
    quadrants = {int(az // 90.0) % 4 for az in azimuths}
    n_quadrants = len(quadrants)

    # --- Dimension 2: Multi-Band Color Contrast & YattaLens Consistency ---
    color_dists_fg = [
        float(d.metrics["color_dist_to_fg"])
        for d in active_dets
        if d.metrics.get("color_dist_to_fg") is not None
    ]
    dmag_vh_vals = [
        float(d.metrics["dmag_vis_h"])
        for d in active_dets
        if d.metrics.get("dmag_vis_h") is not None
    ]
    max_color_dist_fg = max(color_dists_fg, default=0.0)
    bluest_dmag_vh = min(dmag_vh_vals, default=0.0)  # more negative = bluer
    n_matched_blue = sum(
        1 for d in active_dets
        if d.metrics.get("color_verdict") in ("PRIMARY_ARC", "MATCH_ARC")
    )
    inter_dists = [
        float(d.metrics["color_dist_to_primary_arc"])
        for d in active_dets
        if d.metrics.get("color_verdict") == "MATCH_ARC"
        and d.metrics.get("color_dist_to_primary_arc") is not None
    ]
    min_inter_color_dist = min(inter_dists) if inter_dists else None

    bex = toolbox.blue_excess_snr
    max_bex_snr = 0.0
    if bex is not None and active_dets:
        union_m = np.zeros((h, w), dtype=bool)
        for d in active_dets:
            union_m |= d.mask
        if union_m.any():
            max_bex_snr = float(np.max(bex[union_m]))

    # --- Dimension 3: Brightness, Radial Sharpness Gradient & PS Image-Quality Metrics ---
    max_peak_snr = max((float(d.metrics.get("peak_snr", 0.0)) for d in active_dets), default=0.0)
    max_diag_snr = max((float(d.metrics.get("diagonal_snr", 0.0)) for d in active_dets), default=0.0)
    max_local_contrast = max((float(d.metrics.get("local_contrast_residual", 0.0)) for d in active_dets), default=0.0)

    # Radial sharpness: gradient magnitude (center-to-edge drop-off in VIS residual_snr) on active masks
    res_clean = np.where(toolbox.fg_core_mask, 0.0, toolbox.residual_snr)
    gy, gx = np.gradient(ndi.gaussian_filter(res_clean, sigma=0.6))
    grad_mag = np.hypot(gx, gy)
    sharpness_p90 = 0.0
    mean_radial_width = 1.0
    if active_dets:
        sharp_vals = []
        rwidths = []
        for d in active_dets:
            # Measure gradient on the boundary ring (mask dilated by 1px minus eroded by 1px)
            edge = ndi.binary_dilation(d.mask, iterations=1) & (~ndi.binary_erosion(d.mask, iterations=1))
            edge &= (~toolbox.fg_core_mask)
            if edge.any():
                sharp_vals.append(float(np.percentile(grad_mag[edge], 90)))
            rw = d.metrics.get("radial_fractional_width")
            if rw is not None:
                rwidths.append(float(rw))
        if sharp_vals:
            sharpness_p90 = max(sharp_vals)
        if rwidths:
            mean_radial_width = min(rwidths)

    # PS Histogram metric: skewness & upper tail (p98 - p50) of 4-band blue-excess in the 0.5"-3.0" Einstein annulus
    r_hi = toolbox.angular_radius_threshold_arcsec if toolbox.angular_radius_threshold_arcsec > 0 else 5.0
    annulus = (r_arcsec >= 0.5) & (r_arcsec <= r_hi) & (~toolbox.fg_core_mask)
    annulus_bex_skew = 0.0
    annulus_bex_tail = 0.0
    if bex is not None and int(annulus.sum()) >= 30:
        vals = bex[annulus]
        vals = vals[np.isfinite(vals)]
        if vals.size >= 30:
            annulus_bex_skew = float(skew(vals))
            annulus_bex_tail = float(np.percentile(vals, 98) - np.percentile(vals, 50))
    annulus_res_tail = 0.0
    if int(annulus.sum()) >= 30:
        rvals = res_clean[annulus]
        rvals = rvals[np.isfinite(rvals)]
        if rvals.size >= 30:
            annulus_res_tail = float(np.percentile(rvals, 98) - np.percentile(rvals, 50))

    # --- Dimension 4: Counter-Evidence Penalties ---
    n_fg_col_only = sum(1 for d in inner_dets if d.metrics.get("color_verdict") == "FG_COLOR_COMP")
    fg_companion_frac = (n_fg_col_only / len(inner_dets)) if inner_dets else 1.0
    min_fg_overlap = min((float(d.metrics.get("fg_overlap_frac", 0.0)) for d in active_dets), default=1.0)
    interloper_all = bool(active_dets) and all(bool(d.metrics.get("interloper_galaxy_flag")) for d in active_dets)

    return {
        "n_inner_detections": len(inner_dets),
        "n_active_detections": len(active_dets),
        "n_blue_detections": len(blue_dets),
        "n_matched_blue_images": n_matched_blue,
        "max_angular_span_deg": round(max_span_deg, 1),
        "total_angular_span_deg": round(total_span_deg, 1),
        "has_arc_center_on_fg": has_arc_on_fg,
        "max_curvature_vs_line_ratio": round(max_curv_gain, 2),
        "max_axis_ratio": round(max_axis_ratio, 2),
        "max_tangential_alignment": round(max_tang_align, 2),
        "has_counter_image_180": has_counter_180,
        "n_quadrants": n_quadrants,
        "max_color_dist_to_fg": round(max_color_dist_fg, 2),
        "bluest_dmag_vis_h": round(bluest_dmag_vh, 2),
        "max_blue_excess_snr": round(max_bex_snr, 2),
        "min_inter_image_color_dist": round(min_inter_color_dist, 2) if min_inter_color_dist is not None else None,
        "max_peak_snr": round(max_peak_snr, 2),
        "max_diag_snr": round(max_diag_snr, 2),
        "radial_sharpness_grad_p90": round(sharpness_p90, 2),
        "min_radial_fractional_width": round(mean_radial_width, 3),
        "max_local_contrast_residual": round(max_local_contrast, 4),
        "annulus_bex_skewness": round(annulus_bex_skew, 2),
        "annulus_bex_p98_p50": round(annulus_bex_tail, 2),
        "annulus_res_p98_p50": round(annulus_res_tail, 2),
        "fg_companion_frac": round(fg_companion_frac, 2),
        "min_fg_overlap": round(min_fg_overlap, 2),
        "all_interloper_flagged": interloper_all,
    }


def score_lens_grade(
    features: dict[str, Any],
    *,
    a_threshold: float = 63.5,
    b_threshold: float = 36.0,
) -> dict[str, Any]:
    """258-sample train-calibrated physically monotone 5-dimension scorecard (0–100) mapping features to A/B/C."""
    f = features

    # 1. Geometry & Multi-Image Configuration (0–32 pts)
    geom = 0.0
    geom += min(9.0, (f["max_angular_span_deg"] / 140.0) * 9.0)
    geom += min(5.0, (f["total_angular_span_deg"] / 220.0) * 5.0)
    if f["has_counter_image_180"]:
        geom += 9.0
    if f["n_quadrants"] >= 3:
        geom += 6.0
    elif f["n_quadrants"] == 2:
        geom += 3.0
    if f["has_arc_center_on_fg"]:
        geom += 3.0
    geom = min(32.0, geom)

    # 2. 4-Band Color Contrast & PS Blue-Excess Histogram Tail (0–32 pts; #1 empirical predictor r=+0.178)
    color = 0.0
    color += min(14.0, (max(0.0, f["annulus_bex_p98_p50"]) / 11.0) * 14.0)
    color += min(12.0, (max(0.0, f["max_blue_excess_snr"]) / 18.0) * 12.0)
    color += min(4.0, (f["max_color_dist_to_fg"] / 3.0) * 4.0)
    if f["n_matched_blue_images"] >= 2:
        color += 2.0
    color = min(32.0, color)

    # 3. Brightness, Radial Sharpness Gradient & VIS Contrast (0–36 pts; #2 empirical predictor r=+0.164)
    sharp = 0.0
    sharp += min(14.0, (f["radial_sharpness_grad_p90"] / 2.6) * 14.0)
    sharp += min(10.0, (f["max_peak_snr"] / 16.0) * 10.0)
    sharp += min(7.0, (max(0.0, f["annulus_res_p98_p50"]) / 4.5) * 7.0)
    sharp += min(5.0, (f["max_diag_snr"] / 45.0) * 5.0)
    sharp = min(36.0, sharp)

    # 4. Counter-Evidence & Low-SNR/Blurriness Penalties (0 to -25 pts)
    penalty = 0.0
    if f["n_active_detections"] == 0:
        penalty += 25.0
    if f["fg_companion_frac"] >= 0.99 and not f["has_arc_center_on_fg"]:
        penalty += 15.0
    if f["min_fg_overlap"] >= 0.65:
        penalty += 6.0
    if f["max_peak_snr"] < 8.5 and f["radial_sharpness_grad_p90"] < 1.5 and f["annulus_bex_p98_p50"] < 6.0:
        penalty += 12.0

    total = max(0.0, min(100.0, geom + color + sharp - penalty))
    if total >= a_threshold:
        grade = "A"
    elif total >= b_threshold:
        grade = "B"
    else:
        grade = "C"

    return {
        "scorecard_total": round(total, 1),
        "scorecard_grade": grade,
        "subscores": {
            "geometry_and_config_32": round(geom, 1),
            "color_and_bex_hist_32": round(color, 1),
            "brightness_sharpness_36": round(sharp, 1),
            "counter_evidence_penalty": round(-penalty, 1),
        },
        "thresholds": {"A": a_threshold, "B": b_threshold},
    }


DEFAULT_ZENODO_MODEL_PATH = Path(__file__).resolve().parent / "models" / "zenodo_gam_v1.json"


def score_unified_zenodo_grade(
    features: dict[str, Any],
    vlm_audit: dict[str, Any] | None = None,
    *,
    model_path: Path = DEFAULT_ZENODO_MODEL_PATH,
) -> dict[str, Any]:
    """Unified single-step A/B/C & expert_score grader trained on official Zenodo 15025832 labels.

    - Uses glass-box `ebm_44Fusion` (38 physics/SIE + 6 VLM features) when `vlm_audit` is provided,
      falling back seamlessly to zero-API `ebm_38Phys` when `vlm_audit` is None.
    - Preserves VLM's galaxy/spiral/companion morphological audit as a human-readable warning block
      for the final report without requiring multi-head or multi-stage routing.
    """
    raw_models = json.loads(Path(model_path).read_text(encoding="utf-8"))
    use_fusion = vlm_audit is not None and "ebm_44Fusion" in raw_models
    model_key = "ebm_44Fusion" if use_fusion else "ebm_38Phys"
    spec = raw_models[model_key]

    merged = dict(features)
    if vlm_audit is not None:
        merged.update(vlm_audit)

    score = float(spec["intercept"])
    for term in spec["terms"]:
        val = float(merged.get(term["feature"], 0.0) or 0.0)
        idx = int(np.searchsorted(term["cuts"], val, side="right"))
        idx = max(0, min(idx, len(term["scores"]) - 1))
        score += float(term["scores"][idx])

    t_cb = float(spec["thresholds"]["c_to_b"])
    t_ba = float(spec["thresholds"]["b_to_a"])
    if score >= t_ba:
        grade = "A"
    elif score >= t_cb:
        grade = "B"
    else:
        grade = "C"

    audit_block = None
    if vlm_audit is not None:
        imp = str(vlm_audit.get("impostor_type") or "none")
        auth = float(vlm_audit.get("lens_authenticity_score", 5.0))
        spi = float(vlm_audit.get("is_spiral_or_tidal_arm", 0.0))
        ring = float(vlm_audit.get("is_ring_or_companion_impostor", 0.0))
        flagged = bool(imp != "none" or auth < 4.5 or spi >= 1.5 or ring >= 1.5)
        audit_block = {
            "has_galaxy_structure_warning": flagged,
            "impostor_type": imp,
            "lens_authenticity_score": round(auth, 2),
            "fg_is_red_elliptical": float(vlm_audit.get("fg_is_red_elliptical", 1.0)),
            "is_spiral_or_tidal_arm": round(spi, 2),
            "arc_detached_from_fg": float(vlm_audit.get("arc_detached_from_fg", 1.0)),
            "is_ring_or_companion_impostor": round(ring, 2),
            "lensing_geometry_plausibility": float(vlm_audit.get("lensing_geometry_plausibility", 1.0)),
            "reason": str(vlm_audit.get("reason") or ""),
        }

    return {
        "pred_grade": grade,
        "predicted_expert_score": round(score, 4),
        "model_key": model_key,
        "thresholds": {"c_to_b": round(t_cb, 4), "b_to_a": round(t_ba, 4)},
        "morphological_audit": audit_block,
    }


GRADER_SYSTEM_PROMPT = """你是一位强引力透镜终审分级专家（模型：deepseek-flash）。
前景星系、引力透镜弧（arc）与其他多像的圈选已经完成。你现在唯一的任务是根据最终 5 联诊断图与 5 维物理+图像定量证据卡，对该强透镜候选体给出客观的 **A / B / C** 终审等级：

分级标准（Euclid 强透镜标准）：
- **Grade A（确信强透镜 / Definite Lens）**：
  满足清晰、高可信度的强引力透镜特征，通常具备以下强证据组合：
  1. 清晰、锐利、高信噪比且明显围绕前景弯曲的引力透镜弧（或大半/完整爱因斯坦环，或经典四像爱因斯坦十字）；
  2. 存在对侧反像（~180°）或多像构型，且在 Panel 3（RingFinder 4 波段蓝超量图）与定量颜色中呈现显著前景-弧色差或多像间颜色一致（少数高红移红弧若几何极其标准亦可判 A）；
  3. 边缘锐度高（radial_sharpness_grad_p90 强）、环带对比度与直方图长尾显著，无明显旋涡星系旋臂或并合潮汐尾反证。
- **Grade B（很可能强透镜 / Probable Lens）**：
  具有较合理的弧形或多像候选（如单侧短弧、较暗弱的环/多像、或存在轻微伴星系干扰导致确信度略降），看起来像强透镜但尚不足以达到 A 级铁证。
- **Grade C（存疑或非强透镜 / Possible or Unlikely Lens）**：
  信号微弱模糊、缺乏明确弯曲弧或对称多像构型、或高度疑似前景旋涡星系旋臂、环星系、孤立伴星系/场星系、或前景拟合残差。

工作原则（独立视觉+定量终审）：
- 请以 5 联诊断图（Panel 1 VIS Raw、Panel 2 Residual、Panel 3 RingFinder 4 波段蓝超量图、Panel 4 RGB、Panel 5 Final Outlines）为主，结合定量物理指标（色差、多像颜色一致性、亮度与径向锐度、环带直方图长尾、曲率与对称性）**独立**给出 A / B / C 终审等级。
- 严格把关 A 级门槛：必须同时具备清晰弯曲弧/环/四像十字构型 + 可靠多像或强色差（蓝超量或高红移红超量）/高锐度证据；若仅为单侧短弧、边缘偏糊或疑似伴星系/旋臂，应保守判为 B 或 C。
- 若前景明显是旋涡星系带旋臂、并合潮汐尾、或仅剩低信噪比噪声斑块，应果断判为 C。

只输出严格 JSON：
{
  "grade": "A" | "B" | "C",
  "confidence": 0.0-1.0,
  "rationale": "2-3 句话综合几何构型、前景-弧色差、亮度锐度与视觉语境给出分级依据"
}
"""


class DeepSeekFlashGrader:
    """Hybrid post-outlining A/B/C grader combining 5-dimension scorecard with independent deepseek-flash visual review."""

    def __init__(self, client: Any):
        self.client = client

    def grade(
        self,
        final_outline_path: Path,
        features: dict[str, Any],
        scorecard: dict[str, Any],
        detections_summary: list[dict[str, Any]],
    ) -> dict[str, Any]:
        # Pass quantitative features & subscores WITHOUT leaking scorecard_grade letter (prevents anchoring bias!)
        payload = {
            "subscores": scorecard["subscores"],
            "grading_features": features,
            "final_detections": [
                {
                    "id": d.get("id"),
                    "kind": d.get("kind"),
                    "radius_arcsec": d.get("radius_arcsec"),
                    "angular_span_deg": d.get("angular_span_deg"),
                    "peak_snr": d.get("peak_snr"),
                    "arc_center_on_fg": d.get("arc_center_on_fg"),
                    "dmag_vis_h": d.get("dmag_vis_h"),
                    "color_dist_to_fg": d.get("color_dist_to_fg"),
                    "color_verdict": d.get("color_verdict"),
                }
                for d in detections_summary
            ],
        }
        parsed, usage, _ = self.client.chat_json(
            system_prompt=GRADER_SYSTEM_PROMPT,
            user_text=(
                "请结合最终 5 联圈选图与以下 5 维物理+图像定量指标，独立给出该样本的 A/B/C 分级（严格 JSON）：\n"
                f"{json.dumps(payload, ensure_ascii=False)}"
            ),
            image_paths=[final_outline_path],
            max_tokens=8192,
        )
        llm_grade = str(parsed.get("grade", scorecard["scorecard_grade"])).strip().upper()
        if llm_grade not in ("A", "B", "C"):
            llm_grade = scorecard["scorecard_grade"]
        conf = float(np.clip(float(parsed.get("confidence", 0.5)), 0.0, 1.0))

        # Scorecard-primary hybrid fusion: prevents LLM central-tendency hedging into "B".
        # Trust calibrated 5-dimension physical+PS scorecard unless LLM has very high confidence (>= 0.85).
        sc_g = scorecard["scorecard_grade"]
        if llm_grade == sc_g:
            hybrid_grade = llm_grade
        elif conf >= 0.85:
            hybrid_grade = llm_grade
        else:
            hybrid_grade = sc_g

        return {
            "grade": hybrid_grade,
            "llm_independent_grade": llm_grade,
            "confidence": round(conf, 3),
            "scorecard_grade": sc_g,
            "scorecard_total": scorecard["scorecard_total"],
            "scorecard_override": hybrid_grade != sc_g,
            "rationale": str(parsed.get("rationale", "")),
            "usage": usage,
        }


def score_physics_rule_grade(
    features: dict[str, Any],
    *,
    mge_summary: dict[str, Any] | None = None,
    mge_verdict: dict[str, Any] | None = None,
    vlm_audit: dict[str, Any] | None = None,
    snr_strong_thresh: float = 30.0,
    snr_weak_thresh: float = 15.0,
) -> dict[str, Any]:
    """Zero-training, 100% auditable 4-gate astronomical physics-rule grader (A / B / C).

    Grounded directly in Euclid Q1 Paper A (arXiv:2503.15324v1 / SYN-004):
      - Gate 1 (G1_ARC_SNR): Integrated arc S/N vs Paper A's S/N≈30 human expert threshold.
      - Gate 2 (G2_COUNTER_IMAGE): MGE 180-deg counter-image & multi-image confirmation (dipole-vetoed).
      - Gate 3 (G3_GEOM_COLOR): Tangential lensing geometry + MGE-cleaned multi-band color separation.
      - Gate 4 (G4_CONTAMINANT_GUARD): Spiral / ring / merger / streak / companion impostor guardrail.
    """
    mge = mge_summary or {}
    verd = mge_verdict or {}
    vlm = vlm_audit or {}

    # --- Gate 1: Total Lensed Arc/Ring Integrated SNR (Paper A S/N ≈ 30 benchmark) ---
    mge_arc_snr = float(mge.get("arc_integrated_snr", features.get("mge_arc_integrated_snr", 0.0)) or 0.0)
    mge_total_snr = float(mge.get("total_lensed_snr", features.get("mge_total_lensed_snr", 0.0)) or 0.0)
    diag_snr = float(features.get("max_diag_snr", 0.0) or 0.0)
    arc_snr = max(mge_total_snr, mge_arc_snr, diag_snr)
    if arc_snr >= snr_strong_thresh:
        g1_status = "strong"
    elif arc_snr >= snr_weak_thresh:
        g1_status = "moderate"
    else:
        g1_status = "weak"

    # --- Gate 2: MGE Counter-Image & Multi-Image Evidence ---
    ci_clean_pk = float(mge.get("ci_clean_peak_snr", features.get("mge_ci_clean_peak_snr", 0.0)) or 0.0)
    ci_int_snr = float(mge.get("ci_integrated_snr", features.get("mge_ci_integrated_snr", 0.0)) or 0.0)
    ci_vetoed = bool(mge.get("ci_dipole_vetoed", features.get("mge_ci_dipole_vetoed", False)))
    ci_verdict = str(verd.get("counter_image_verdict") or "").strip().lower()
    has_ci_180 = bool(features.get("has_counter_image_180", False))
    n_quad = int(features.get("n_quadrants", 0) or 0)
    ring_comps = int(mge.get("ring_component_count", features.get("mge_ring_component_count", 0)) or 0)
    n_blue_imgs = int(features.get("n_matched_blue_images", 0) or 0)

    if ci_verdict == "confirmed" or (
        (not ci_vetoed) and ci_clean_pk >= 5.0 and ci_int_snr >= 12.0
    ) or (has_ci_180 and n_blue_imgs >= 2) or (n_quad >= 3) or (ring_comps >= 3 and mge_total_snr >= 22.0):
        g2_status = "confirmed"
    elif ci_verdict == "tentative" or ((not ci_vetoed) and ci_clean_pk >= 3.0) or has_ci_180 or n_quad >= 2 or ring_comps >= 2:
        g2_status = "tentative"
    else:
        g2_status = "absent_or_dipole"

    # --- Gate 3: Tangential Lensing Geometry & Multi-Band Color Separation ---
    arc_on_fg = bool(features.get("has_arc_center_on_fg", False))
    tang = float(features.get("max_tangential_alignment", 0.0) or 0.0)
    span = float(features.get("total_angular_span_deg", 0.0) or 0.0)
    mge_elong = float(mge.get("arc_elongation", features.get("mge_arc_elongation", 1.0)) or 1.0)
    geom_ok = bool(arc_on_fg or tang >= 0.55 or span >= 35.0 or mge_elong >= 1.8)

    bex_p98 = float(features.get("annulus_bex_p98_p50", 0.0) or 0.0)
    max_bex = float(features.get("max_blue_excess_snr", 0.0) or 0.0)
    mge_bex_arc = float(features.get("mge_bex_arc_p90", 0.0) or 0.0)
    col_dist = float(features.get("max_color_dist_to_fg", 0.0) or 0.0)
    # Symmetric color separation: supports both blue star-forming arcs AND red high-z/dusty lensed sources
    color_ok = bool(abs(mge_bex_arc) >= 2.0 or bex_p98 >= 3.0 or max_bex >= 3.5 or col_dist >= 0.35)

    if (geom_ok and color_ok) or (span >= 60.0 and tang >= 0.65):
        g3_status = "strong"
    elif geom_ok or color_ok:
        g3_status = "partial"
    else:
        g3_status = "fail"

    # --- Gate 4: Contaminant Guardrail ---
    # Only flag true non-lens contaminants (VLM impostors, FG-colored-only companions, or extreme
    # achromatic straight streaks with no curved arc). Core subtraction dipoles are already handled
    # by Gate 2's ci_dipole_vetoed without double-penalizing bright near-core Grade-A lenses.
    flags: list[str] = []
    imp = str(vlm.get("impostor_type") or "none").strip().lower()
    auth_val = float(vlm.get("lens_authenticity_score", 5.0) or 5.0) if "lens_authenticity_score" in vlm else 5.0
    if auth_val <= 2.5:
        flags.append(f"vlm_strong_impostor:{imp}(auth={auth_val:.1f})")
    elif imp not in ("", "none", "lens", "unknown") and auth_val <= 3.0:
        flags.append(f"vlm_impostor:{imp}(auth={auth_val:.1f})")
    if float(features.get("linear_streak_score", 0.0) or 0.0) >= 12.0 and (not arc_on_fg) and (not color_ok):
        flags.append("linear_streak")
    if float(features.get("fg_companion_frac", 0.0) or 0.0) >= 0.99 and (not arc_on_fg):
        flags.append("fg_colored_companion_only")
    g4_status = "flagged" if flags else "clean"

    # --- Deterministic Decision Table ---
    if g1_status == "weak":
        grade = "C"
        path = "C_LOW_SNR"
        reason = f"弧积分总 S/N={arc_snr:.1f} < {snr_weak_thresh:.0f}（低于 Euclid 专家可辨门槛），判为 C。"
    elif g3_status == "fail" and g2_status == "absent_or_dipole":
        grade = "C"
        path = "C_FAILED_GEOM_COLOR"
        reason = "缺少切向透镜几何与前景色差，且无有效对侧反像，判为 C。"
    elif g4_status == "flagged" and g1_status != "strong":
        grade = "C"
        path = "C_CONTAMINANT_LOW_SNR"
        reason = f"触发污染源护栏（{', '.join(flags)}）且弧信噪比不足（S/N={arc_snr:.1f}），判为 C。"
    elif g4_status == "clean" and g3_status == "strong" and g2_status == "confirmed":
        grade = "A"
        path = "A1_COUNTER_IMAGE_CONFIRMED"
        reason = f"弧 S/N={arc_snr:.1f}、几何与色差清晰、且 MGE/多像反像确证（CI={ci_clean_pk:.1f}σ），无污染源告警，判为 A。"
    elif (
        g4_status == "clean"
        and g3_status == "strong"
        and g1_status == "strong"
        and arc_snr >= 40.0
        and g2_status == "tentative"
        and (span >= 45.0 or mge_elong >= 2.2)
    ):
        grade = "A"
        path = "A2_HIGH_SNR_GIANT_ARC"
        reason = f"高信噪比切向巨弧（S/N={arc_snr:.1f}、张角={span:.0f}°/伸长={mge_elong:.1f}）配疑似对侧反像且无污染源告警，判为 A。"
    else:
        grade = "B"
        if g4_status == "flagged":
            path = "B_CAPPED_BY_CONTAMINANT"
            reason = f"弧信号显著（S/N={arc_snr:.1f}），但触发污染源护栏（{', '.join(flags)}）封顶限为 B。"
        else:
            path = "B_TENTATIVE_OR_SINGLE_IMAGE"
            reason = f"具备一定弧信号（S/N={arc_snr:.1f}），但反像为 {g2_status} 或几何/色差为 {g3_status}，按 Paper A 口径需进一步确认，判为 B。"

    return {
        "rule_grade": grade,
        "rule_path": path,
        "gates": {
            "G1_ARC_SNR": {"status": g1_status, "arc_snr": round(arc_snr, 2), "mge_arc_snr": round(mge_arc_snr, 2)},
            "G2_COUNTER_IMAGE": {
                "status": g2_status,
                "ci_clean_peak_snr": round(ci_clean_pk, 2),
                "ci_integrated_snr": round(ci_int_snr, 2),
                "ci_dipole_vetoed": ci_vetoed,
                "verdict": ci_verdict or None,
            },
            "G3_GEOM_COLOR": {"status": g3_status, "geom_ok": geom_ok, "color_ok": color_ok},
            "G4_CONTAMINANT_GUARD": {"status": g4_status, "flags": flags},
        },
        "explanation": reason,
    }
