"""Unit tests for upgraded foreground/morphology features and VLM red-flag scorer utilities."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from sl_vision.grader import score_unified_zenodo_grade
from sl_vision.io_utils import LoadedSample
from sl_vision.morphology_features import compute_extended_morphology_features
from sl_vision.reporter import _build_report_payload
from sl_vision.vlm_veto import (
    VLM_FEATURE_KEYS,
    VLM_VETO_PROMPTS,
    build_compact_physics_summary,
    normalize_veto_response,
)


def _make_synthetic_lens_sample() -> tuple[LoadedSample, dict]:
    h, w = 80, 80
    cx, cy = 40.0, 40.0
    yy, xx = np.indices((h, w), dtype=np.float64)
    r = np.hypot(xx - cx, yy - cy)
    # Smooth red elliptical FG (stronger in NIR_H than VIS) + detached blue tangential arc at r=12 px
    fg_vis = 50.0 * np.exp(-0.5 * (r / 4.0) ** 2)
    fg_h = 500.0 * np.exp(-0.5 * (r / 4.0) ** 2)
    theta = np.arctan2(yy - cy, xx - cx)
    arc = 15.0 * np.exp(-0.5 * ((r - 12.0) / 1.5) ** 2) * (np.abs(theta) < 0.7)
    vis = fg_vis + arc
    rms = np.ones((h, w), dtype=np.float64)
    sample = LoadedSample(
        sample_id="synth_lens",
        category="A",
        sample_dir=Path("."),
        fits_path=Path("synth.fits"),
        data=vis,
        rms=rms,
        psf=None,
        rgb_paths=[],
        extra_bands={"NIR_H": fg_h, "NIR_J": fg_h * 0.8, "NIR_Y": fg_h * 0.5},
        pixel_scale_arcsec=0.10,
    )
    state = {
        "foreground": {"center_xy": [cx, cy], "axis_ratio_q": 0.85, "core_residual_max_snr": 2.0, "pixel_scale_arcsec": 0.10},
        "detections": [
            {
                "id": "R1",
                "kind": "arc",
                "centroid_xy": [cx + 12.0, cy],
                "radius_arcsec": 1.2,
                "outside_lens_radius_flag": False,
                "color_verdict": "PRIMARY_ARC",
                "arc_center_on_fg": True,
                "arc_center_offset_ratio": 0.12,
                "local_tangential_fraction": 0.85,
                "radial_fractional_width": 0.25,
                "ellipse_iou": 0.45,
                "interloper_galaxy_flag": False,
            }
        ],
    }
    return sample, state


def test_extended_morphology_features_detached_blue_arc():
    sample, state = _make_synthetic_lens_sample()
    feats = compute_extended_morphology_features(sample, state, {"best_overall_score": 8.2})
    # Red foreground: NIR_H >> VIS => fg_vis_minus_h > 0
    assert feats["fg_vis_minus_h"] > 1.0
    # Detached arc at r=12 px has a clear valley between core and arc
    assert feats["arc_fg_valley_depth"] > 0.3
    # Asymmetric VIS (arc) vs symmetric NIR_H (smooth FG) => ratio > 1.5
    assert feats["ann_vis_over_h_asym"] > 1.5
    assert feats["fg_conc_h"] > 0.2
    assert feats["best_arc_offset_ratio"] == 0.12
    assert feats["outlining_eval_score"] == 8.2
    # WP-012 SIE modeling-viability & streak features present and finite
    for k in ("sie_radius_mismatch", "linear_streak_score", "predicted_counter_bex_snr", "predicted_counter_vis_snr", "fg_chi2_vis", "fg_chi2_h"):
        assert k in feats and np.isfinite(feats[k])


def test_vlm_veto_normalization_and_prompts():
    assert "v1" in VLM_VETO_PROMPTS and "v3" in VLM_VETO_PROMPTS and "v6_zoom" in VLM_VETO_PROMPTS
    norm = normalize_veto_response({
        "fg_is_red_elliptical": 5,
        "is_spiral_or_tidal_arm": -1,
        "arc_detached_from_fg": "1.5",
        "is_ring_or_companion_impostor": "bad",
        "lensing_geometry_plausibility": 2,
        "lens_authenticity_score": 12.5,
        "impostor_type": "none",
        "reason": "clean arc",
    })
    assert set(VLM_FEATURE_KEYS).issubset(norm.keys())
    assert norm["fg_is_red_elliptical"] == 2.0
    assert norm["is_spiral_or_tidal_arm"] == 0.0
    assert norm["arc_detached_from_fg"] == 1.5
    assert norm["is_ring_or_companion_impostor"] == 1.0
    assert norm["lens_authenticity_score"] == 10.0

    summary_v3 = build_compact_physics_summary({"fg_vis_minus_h": 7.55, "max_blue_excess_snr": 12.3456}, prompt_version="v3")
    assert "fg_redness_vs_typical_lens" in summary_v3
    assert abs(summary_v3["fg_redness_vs_typical_lens"] - 0.3) < 1e-3


def test_unified_zenodo_grader_and_reporter_audit():
    # Zero-VLM mode (ebm_38Phys)
    r_phys = score_unified_zenodo_grade({"total_angular_span_deg": 240.0, "max_blue_excess_snr": 22.0, "annulus_res_p98_p50": 5.0})
    assert r_phys["model_key"] == "ebm_38Phys"
    assert r_phys["pred_grade"] in ("A", "B", "C")
    assert r_phys["morphological_audit"] is None

    # Fusion mode with VLM spiral-arm warning (ebm_44Fusion)
    vlm_spiral = {
        "fg_is_red_elliptical": 0.0,
        "is_spiral_or_tidal_arm": 2.0,
        "arc_detached_from_fg": 0.0,
        "is_ring_or_companion_impostor": 1.0,
        "lensing_geometry_plausibility": 0.0,
        "lens_authenticity_score": 2.0,
        "impostor_type": "spiral_arm",
        "reason": "前景为蓝盘旋涡星系，亮带沿旋臂连续延伸",
    }
    r_fus = score_unified_zenodo_grade({"total_angular_span_deg": 90.0, "max_blue_excess_snr": 6.0}, vlm_audit=vlm_spiral)
    assert r_fus["model_key"] == "ebm_44Fusion"
    assert r_fus["pred_grade"] in ("A", "B", "C")
    assert r_fus["morphological_audit"]["has_galaxy_structure_warning"] is True
    assert r_fus["morphological_audit"]["impostor_type"] == "spiral_arm"

    # Verify reporter payload preserves VLM morphological audit summary
    payload = _build_report_payload({
        "split": "test",
        "strategy": "v10",
        "total_samples": 1,
        "succeeded": 1,
        "failed": 0,
        "samples": [{
            "sample_id": "102045468_NEG536440857272232644",
            "category": "B",
            "pred_grade": r_fus["pred_grade"],
            "predicted_expert_score": r_fus["predicted_expert_score"],
            "morphological_audit": r_fus["morphological_audit"],
        }],
    })
    audit_sum = payload["vlm_morphological_audit_summary"]
    assert audit_sum["audited_samples"] == 1
    assert audit_sum["flagged_warning_count"] == 1
    assert audit_sum["impostor_type_counts"]["spiral_arm"] == 1

