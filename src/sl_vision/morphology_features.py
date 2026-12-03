"""Upgraded foreground-morphology, NIR-band structure, and arc-detachment physics features.

Designed specifically to separate true Euclid Q1 strong lenses (A/B/C) from hard
NN false positives that failed lens modeling (unsuccess: spiral arms, mergers,
edge-on disks, ring galaxies, bright companions).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any
import numpy as np
from scipy import ndimage as ndi

from .io_utils import LoadedSample


def _rot180_asymmetry(img: np.ndarray, cx: float, cy: float, mask: np.ndarray) -> float:
    """CAS-style 180-degree rotational asymmetry inside `mask` around (cx, cy)."""
    h, w = img.shape
    yy, xx = np.indices((h, w), dtype=np.float64)
    rx = 2.0 * cx - xx
    ry = 2.0 * cy - yy
    rot = ndi.map_coordinates(img, [ry, rx], order=1, mode="nearest")
    vals = img[mask]
    rvals = rot[mask]
    denom = float(np.sum(np.abs(vals)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(np.abs(vals - rvals)) / (2.0 * denom))


def _azimuthal_fourier_powers(img: np.ndarray, cx: float, cy: float, mask: np.ndarray) -> dict[str, float]:
    """Normalized azimuthal Fourier mode amplitudes (m=1 dipole, m=2 quadrupole/spiral/bar, m=4) inside mask."""
    if int(mask.sum()) < 20:
        return {"m1": 0.0, "m2": 0.0, "m4": 0.0}
    h, w = img.shape
    yy, xx = np.indices((h, w), dtype=np.float64)
    theta = np.arctan2(yy[mask] - cy, xx[mask] - cx)
    vals = np.maximum(img[mask], 0.0)
    m0 = float(np.sum(vals))
    if m0 <= 1e-12:
        return {"m1": 0.0, "m2": 0.0, "m4": 0.0}
    out = {}
    for m in (1, 2, 4):
        c = float(np.sum(vals * np.cos(m * theta)))
        s = float(np.sum(vals * np.sin(m * theta)))
        out[f"m{m}"] = float(math.hypot(c, s) / m0)
    return out


def _radial_concentration(img: np.ndarray, r_arcsec: np.ndarray, r_inner: float = 0.4, r_outer: float = 1.6) -> float:
    """Flux concentration ratio F(r <= r_inner) / F(r <= r_outer); higher = steeper ETG core vs flat disk."""
    m_in = r_arcsec <= r_inner
    m_out = r_arcsec <= r_outer
    f_in = float(np.sum(np.maximum(img[m_in], 0.0)))
    f_out = float(np.sum(np.maximum(img[m_out], 0.0)))
    if f_out <= 1e-12:
        return 0.0
    return float(np.clip(f_in / f_out, 0.0, 1.0))


def _arc_radial_valley_metrics(
    vis: np.ndarray,
    rms: np.ndarray,
    cx: float,
    cy: float,
    px_scale: float,
    detections: list[dict[str, Any]],
) -> dict[str, float]:
    """Measure radial detachment (dark valley between FG and arc) along rays from FG to active detections."""
    h, w = vis.shape
    snr = vis / np.maximum(rms, 1e-8)
    best_valley_depth = 0.0
    best_peak_to_valley = 1.0
    min_arc_r = 9.9
    primary_arc_r = 0.0

    inner_dets = [d for d in detections if not d.get("outside_lens_radius_flag", False)]
    active = [
        d for d in inner_dets
        if d.get("color_verdict") in ("PRIMARY_ARC", "MATCH_ARC", "BLUE_OTHER")
        or (d.get("arc_center_on_fg") is True and d.get("kind") == "arc")
        or d.get("color_verdict") not in ("FG_COLOR_COMP", "OUTER_GAL")
    ]
    if not active:
        active = inner_dets

    for d in active:
        r_arc = float(d.get("radius_arcsec") or 0.0)
        if r_arc > 0:
            min_arc_r = min(min_arc_r, r_arc)
            if d.get("color_verdict") == "PRIMARY_ARC" or primary_arc_r == 0.0:
                primary_arc_r = r_arc
        cxy = d.get("centroid_xy")
        if not cxy or len(cxy) != 2:
            continue
        dx = float(cxy[0]) - cx
        dy = float(cxy[1]) - cy
        dist_px = math.hypot(dx, dy)
        if dist_px < 4.5:
            continue
        # Sample along ray from 0.35*dist to 1.05*dist (averaging 3 parallel rays +/-1px perpendicular)
        ux, uy = dx / dist_px, dy / dist_px
        px_u, py_u = -uy, ux
        ts = np.linspace(0.35 * dist_px, 1.05 * dist_px, 24)
        prof = np.zeros_like(ts)
        for off in (-1.0, 0.0, 1.0):
            xs = cx + ux * ts + px_u * off
            ys = cy + uy * ts + py_u * off
            prof += ndi.map_coordinates(snr, [ys, xs], order=1, mode="nearest") / 3.0
        # Peak near the arc end (last 30% of ray), valley strictly before the peak (20%..80% of ray)
        peak_val = float(np.max(prof[int(0.65 * len(prof)):]))
        valley_val = float(np.min(prof[int(0.15 * len(prof)):int(0.80 * len(prof))]))
        if peak_val > 1.0:
            depth = (peak_val - valley_val) / max(peak_val, 1e-6)
            ratio = peak_val / max(valley_val, 0.5)
            if depth > best_valley_depth:
                best_valley_depth = float(np.clip(depth, -1.0, 1.0))
            if ratio > best_peak_to_valley:
                best_peak_to_valley = float(np.clip(ratio, 0.5, 25.0))

    if min_arc_r > 9.0:
        min_arc_r = 0.0
    return {
        "arc_fg_valley_depth": round(best_valley_depth, 4),
        "arc_peak_to_valley_ratio": round(best_peak_to_valley, 4),
        "min_arc_radius_arcsec": round(min_arc_r, 4),
        "primary_arc_radius_arcsec": round(primary_arc_r, 4),
    }


def compute_extended_morphology_features(
    sample: LoadedSample,
    state_dict: dict[str, Any],
    result_dict: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Compute foreground SED/morphology, NIR-band annulus structure, arc detachment, and extra geometry features."""
    fg = state_dict.get("foreground") or {}
    cxy = fg.get("center_xy") or [sample.data.shape[1] / 2.0, sample.data.shape[0] / 2.0]
    cx, cy = float(cxy[0]), float(cxy[1])
    px_scale = max(float(fg.get("pixel_scale_arcsec") or sample.pixel_scale_arcsec or 0.10), 1e-4)

    vis = sample.data
    rms = sample.rms
    h, w = vis.shape
    yy, xx = np.indices((h, w), dtype=np.float64)
    r_arcsec = np.hypot(xx - cx, yy - cy) * px_scale

    # Background-subtracted VIS & NIR_H (using outer sky annulus 5.0"-10.0" or image border)
    sky_mask = (r_arcsec >= 5.0) & (r_arcsec <= 10.0)
    if int(sky_mask.sum()) < 50:
        sky_mask = r_arcsec >= 4.0
    vis_bg = float(np.median(vis[sky_mask])) if sky_mask.any() else float(np.median(vis))
    vis_sub = vis - vis_bg

    # 1. Foreground SED color (VIS - NIR_H, VIS - NIR_J, NIR_Y - NIR_H) in r <= 0.8" aperture
    fg_ap = r_arcsec <= 0.8
    f_vis_fg = float(np.sum(vis_sub[fg_ap]))

    def _fg_color(band_name: str, ref_flux: float) -> float:
        b = sample.extra_bands.get(band_name)
        if b is None or b.shape != vis.shape:
            return 0.0
        b_bg = float(np.median(b[sky_mask])) if sky_mask.any() else float(np.median(b))
        f_b = float(np.sum((b - b_bg)[fg_ap]))
        if ref_flux <= 1e-9 or f_b <= 1e-9:
            return 0.0
        # -2.5 log10(F_ref / F_b): positive means REDDER (brighter in NIR)
        return float(np.clip(-2.5 * math.log10(ref_flux / f_b), -15.0, 15.0))

    fg_vis_minus_h = _fg_color("NIR_H", f_vis_fg)
    fg_vis_minus_j = _fg_color("NIR_J", f_vis_fg)
    nir_y = sample.extra_bands.get("NIR_Y")
    f_y_fg = 0.0
    if nir_y is not None and nir_y.shape == vis.shape:
        y_bg = float(np.median(nir_y[sky_mask])) if sky_mask.any() else float(np.median(nir_y))
        f_y_fg = float(np.sum((nir_y - y_bg)[fg_ap]))
    fg_y_minus_h = _fg_color("NIR_H", f_y_fg)

    # 2. Foreground VIS morphology: concentration, core & annulus A180, Fourier m1/m2/m4
    fg_conc_vis = _radial_concentration(vis_sub, r_arcsec, 0.4, 1.6)
    core_m = r_arcsec <= 0.8
    ann_m = (r_arcsec >= 0.5) & (r_arcsec <= 2.5)
    fg_core_asym_vis = _rot180_asymmetry(vis_sub, cx, cy, core_m)
    ann_asym_vis = _rot180_asymmetry(vis_sub, cx, cy, ann_m)
    ann_fourier_vis = _azimuthal_fourier_powers(vis_sub, cx, cy, ann_m)

    # 3. NIR_H morphology: spiral arms & edge-on disks remain strong/asymmetric/m2-heavy in NIR_H!
    nir_h = sample.extra_bands.get("NIR_H")
    fg_conc_h = fg_conc_vis
    ann_asym_h = ann_asym_vis
    ann_m2_h = ann_fourier_vis["m2"]
    ann_vis_over_h_asym = 1.0
    if nir_h is not None and nir_h.shape == vis.shape:
        h_bg = float(np.median(nir_h[sky_mask])) if sky_mask.any() else float(np.median(nir_h))
        h_sub = nir_h - h_bg
        fg_conc_h = _radial_concentration(h_sub, r_arcsec, 0.4, 1.6)
        ann_asym_h = _rot180_asymmetry(h_sub, cx, cy, ann_m)
        ann_m2_h = _azimuthal_fourier_powers(h_sub, cx, cy, ann_m)["m2"]
        # High ratio = asymmetric structure exists in VIS (blue arc) but NOT in NIR_H (smooth red FG)!
        ann_vis_over_h_asym = float(np.clip(ann_asym_vis / max(ann_asym_h, 0.03), 0.0, 10.0))

    # 4. Foreground axis ratio & core residual SNR from state
    fg_axis_ratio_q = float(fg.get("axis_ratio_q") or 0.8)
    fg_core_res_snr = float(fg.get("core_residual_max_snr") or 0.0)

    # 5. Arc-to-FG radial valley depth & detachment
    dets = state_dict.get("detections") or []
    valley = _arc_radial_valley_metrics(vis_sub, rms, cx, cy, px_scale, dets)

    # 6. Extra rich geometry metrics already computed in state_<best_iter>.json
    inner_dets = [d for d in dets if not d.get("outside_lens_radius_flag", False)]
    active = [
        d for d in inner_dets
        if d.get("color_verdict") in ("PRIMARY_ARC", "MATCH_ARC", "BLUE_OTHER")
        or (d.get("arc_center_on_fg") is True and d.get("kind") == "arc")
        or d.get("color_verdict") not in ("FG_COLOR_COMP", "OUTER_GAL")
    ] or inner_dets

    offset_ratios = [
        float(d["arc_center_offset_ratio"])
        for d in active
        if d.get("arc_center_offset_ratio") is not None
    ]
    best_arc_offset_ratio = min(offset_ratios) if offset_ratios else 2.5

    tang_fracs = [float(d.get("local_tangential_fraction") or 0.0) for d in active]
    max_local_tang_frac = max(tang_fracs, default=0.0)

    rad_widths = [
        float(d["radial_fractional_width"])
        for d in active
        if d.get("radial_fractional_width") is not None
    ]
    min_radial_width = min(rad_widths) if rad_widths else 1.0

    ellipse_ious = [float(d.get("ellipse_iou") or 0.0) for d in active]
    max_ellipse_iou = max(ellipse_ious, default=0.0)

    n_interloper = sum(1 for d in inner_dets if bool(d.get("interloper_galaxy_flag")))
    frac_interloper = (n_interloper / len(inner_dets)) if inner_dets else 0.0

    eval_score = float((result_dict or {}).get("best_overall_score") or 5.0)

    return {
        "fg_vis_minus_h": round(fg_vis_minus_h, 4),
        "fg_vis_minus_j": round(fg_vis_minus_j, 4),
        "fg_y_minus_h": round(fg_y_minus_h, 4),
        "fg_axis_ratio_q": round(fg_axis_ratio_q, 4),
        "fg_conc_vis": round(fg_conc_vis, 4),
        "fg_conc_h": round(fg_conc_h, 4),
        "fg_core_asym_vis": round(fg_core_asym_vis, 4),
        "ann_asym_vis": round(ann_asym_vis, 4),
        "ann_asym_h": round(ann_asym_h, 4),
        "ann_vis_over_h_asym": round(ann_vis_over_h_asym, 4),
        "ann_m1_vis": round(ann_fourier_vis["m1"], 4),
        "ann_m2_vis": round(ann_fourier_vis["m2"], 4),
        "ann_m2_h": round(ann_m2_h, 4),
        "fg_core_res_snr": round(fg_core_res_snr, 4),
        "best_arc_offset_ratio": round(best_arc_offset_ratio, 4),
        "max_local_tang_frac": round(max_local_tang_frac, 4),
        "min_radial_width": round(min_radial_width, 4),
        "max_ellipse_iou": round(max_ellipse_iou, 4),
        "frac_interloper": round(frac_interloper, 4),
        "outlining_eval_score": round(eval_score, 4),
        **valley,
    }
