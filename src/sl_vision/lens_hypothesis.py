"""Analytical SIE source-plane convergence, Liouville surface-brightness conservation,
elliptical ring coherence, and radial thinness tests to separate true lensed multiple images
from randomly projected field interlopers.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def estimate_fg_reff_px(
    fg_model: np.ndarray,
    x0: float,
    y0: float,
    max_r_px: float = 45.0,
) -> float:
    """Estimate foreground galaxy half-light radius R_eff (in pixels) from its 2D light model."""
    h, w = fg_model.shape
    yy, xx = np.indices((h, w))
    rr = np.hypot(xx - x0, yy - y0)
    m = rr <= max_r_px
    flux = np.maximum(np.asarray(fg_model, dtype=np.float64)[m], 0.0)
    tot = float(flux.sum())
    if tot <= 1e-12:
        return 8.0
    r_vals = rr[m]
    order = np.argsort(r_vals)
    csum = np.cumsum(flux[order])
    idx = int(np.searchsorted(csum, 0.5 * tot))
    idx = max(0, min(idx, len(order) - 1))
    return float(np.clip(r_vals[order[idx]], 2.5, max_r_px))


def sie_deflection_angle(
    x: np.ndarray,
    y: np.ndarray,
    x0: float,
    y0: float,
    theta_e: float,
    q: float,
    pa_rad: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact analytical Singular Isothermal Ellipsoid (SIE) deflection angle (Kormann+ 1994).

    Coordinates (x, y) and theta_e are in the same units (e.g. pixels or arcsec).
    """
    dx = np.asarray(x, dtype=np.float64) - x0
    dy = np.asarray(y, dtype=np.float64) - y0
    c, s = math.cos(pa_rad), math.sin(pa_rad)
    # Rotate into foreground major/minor axes
    xp = dx * c + dy * s
    yp = -dx * s + dy * c

    qc = float(np.clip(q, 0.25, 1.0))
    if qc > 0.995:
        r = np.maximum(np.hypot(xp, yp), 1e-6)
        ax_p = theta_e * xp / r
        ay_p = theta_e * yp / r
    else:
        f = math.sqrt(max(1.0 - qc * qc, 1e-8))
        psi = np.maximum(np.sqrt(qc * qc * xp * xp + yp * yp), 1e-6)
        pref = theta_e * math.sqrt(qc) / f
        ax_p = pref * np.arctan(f * xp / psi)
        ay_p = pref * np.arctanh(np.clip(f * yp / psi, -0.999999, 0.999999))

    # Rotate deflection back to image frame
    ax = ax_p * c - ay_p * s
    ay = ax_p * s + ay_p * c
    return ax, ay


def _fit_optimal_sie_theta_e(
    xs: np.ndarray,
    ys: np.ndarray,
    x0: float,
    y0: float,
    q: float,
    pa_rad: float,
    r_guess: float,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Find optimal SIE Einstein radius theta_e (in px) minimizing source-plane RMS scatter."""
    lo = max(3.0, 0.45 * r_guess)
    hi = min(65.0, max(1.65 * r_guess, lo + 10.0))
    grid = np.linspace(lo, hi, 60)

    best_te = float(r_guess)
    best_rms = 1e9
    best_bx = xs.copy()
    best_by = ys.copy()
    for te in grid:
        ax, ay = sie_deflection_angle(xs, ys, x0, y0, float(te), q, pa_rad)
        bx = xs - ax
        by = ys - ay
        rms_sc = float(np.sqrt(np.mean((bx - np.mean(bx)) ** 2 + (by - np.mean(by)) ** 2)))
        if rms_sc < best_rms:
            best_rms = rms_sc
            best_te = float(te)
            best_bx, best_by = bx, by

    # Fine local refinement around best_te
    step = (hi - lo) / 60.0
    fine = np.linspace(max(3.0, best_te - step), min(65.0, best_te + step), 25)
    for te in fine:
        ax, ay = sie_deflection_angle(xs, ys, x0, y0, float(te), q, pa_rad)
        bx = xs - ax
        by = ys - ay
        rms_sc = float(np.sqrt(np.mean((bx - np.mean(bx)) ** 2 + (by - np.mean(by)) ** 2)))
        if rms_sc < best_rms:
            best_rms = rms_sc
            best_te = float(te)
            best_bx, best_by = bx, by

    return best_te, best_rms, best_bx, best_by


def evaluate_lens_hypothesis(
    detections: dict[str, Any],
    region_ids: list[str] | None,
    residual: np.ndarray,
    rms: np.ndarray,
    *,
    x0: float,
    y0: float,
    q_fg: float,
    pa_rad: float,
    fg_reff_px: float,
    psf_fwhm_px: float = 1.8,
    blue_excess_snr: np.ndarray | None = None,
    pixel_scale_arcsec: float = 0.10,
) -> dict[str, Any]:
    """Test whether a set of candidate regions form a physically consistent co-source lens system
    vs. containing random field interlopers.

    Evaluates 5 physical invariants:
      1. Dimensionless radius r / R_eff_FG & elliptical ring coherence sigma(r_ell) / mean(r_ell)
      2. Liouville surface-brightness conservation (Delta_mu_SB in mag/arcsec^2)
      3. Radial thinness relative to VIS PSF FWHM
      4. Multi-band RingFinder blue-excess color consistency
      5. Analytical SIE source-plane back-projection convergence (normalized scatter)
    """
    ids = [rid for rid in (region_ids or sorted(detections.keys())) if rid in detections]
    if not ids:
        return {"status": "error", "message": "No valid region_ids provided for lens hypothesis test."}

    h, w = residual.shape
    yy, xx = np.indices((h, w))
    c, s = math.cos(pa_rad), math.sin(pa_rad)
    qc = float(np.clip(q_fg, 0.25, 1.0))

    per_region: list[dict[str, Any]] = []
    xs_list, ys_list, rell_list, sb_list, bex_list, rthin_list = [], [], [], [], [], []

    for rid in ids:
        det = detections[rid]
        m = det.mask
        if not m.any():
            continue
        vals = np.maximum(residual[m], 0.0)
        wsum = float(vals.sum())
        if wsum <= 1e-12:
            vals = np.ones(int(m.sum()), dtype=np.float64)
            wsum = float(vals.sum())
        cx = float(np.sum(xx[m] * vals) / wsum)
        cy = float(np.sum(yy[m] * vals) / wsum)
        r_px = float(math.hypot(cx - x0, cy - y0))
        dx, dy = cx - x0, cy - y0
        r_ell = float(math.hypot(dx * c + dy * s, (-dx * s + dy * c) / qc))

        # Surface brightness proxy: 80th percentile flux per pixel (robust to edge pixels & single hot pixel)
        sb_p80 = float(np.percentile(np.maximum(residual[m], 1e-6), 80))

        # Radial thinness: radial spread (2.355 * weighted radial std) / PSF FWHM
        r_pix = np.hypot(xx[m] - x0, yy[m] - y0)
        r_mean = float(np.sum(r_pix * vals) / wsum)
        r_std = float(math.sqrt(max(float(np.sum(vals * (r_pix - r_mean) ** 2) / wsum), 1e-6)))
        rad_fwhm_ratio = float((2.355 * r_std) / max(psf_fwhm_px, 1.0))

        # Color blue-excess median
        bex_med = None
        if blue_excess_snr is not None and blue_excess_snr.shape == (h, w):
            bv = blue_excess_snr[m]
            bv = bv[np.isfinite(bv)]
            if bv.size > 0:
                bex_med = float(np.median(bv))

        xs_list.append(cx)
        ys_list.append(cy)
        rell_list.append(r_ell)
        sb_list.append(sb_p80)
        rthin_list.append(rad_fwhm_ratio)
        if bex_med is not None:
            bex_list.append(bex_med)

        per_region.append({
            "id": rid,
            "kind": det.kind,
            "centroid_xy": [round(cx, 1), round(cy, 1)],
            "radius_arcsec": round(r_px * pixel_scale_arcsec, 2),
            "r_over_reff": round(r_px / max(fg_reff_px, 1.0), 2),
            "sb_p80": round(sb_p80, 4),
            "radial_fwhm_to_psf": round(rad_fwhm_ratio, 2),
            "blue_excess_med": round(bex_med, 2) if bex_med is not None else None,
        })

    n_reg = len(per_region)
    if n_reg == 0:
        return {"status": "error", "message": "Selected regions have empty masks."}

    xs_arr = np.asarray(xs_list, dtype=np.float64)
    ys_arr = np.asarray(ys_list, dtype=np.float64)
    rell_arr = np.asarray(rell_list, dtype=np.float64)
    sb_arr = np.asarray(sb_list, dtype=np.float64)

    mean_rell = float(np.mean(rell_arr))
    ring_coherence = float(np.std(rell_arr) / max(mean_rell, 1e-6)) if n_reg >= 2 else 0.0

    # Liouville SB spread in magnitudes: 2.5 * log10(max_SB / min_SB)
    sb_spread_mag = float(2.5 * math.log10(max(float(np.max(sb_arr)), 1e-6) / max(float(np.min(sb_arr)), 1e-6))) if n_reg >= 2 else 0.0

    # Color blue-excess spread
    bex_spread = float(np.std(bex_list)) if len(bex_list) >= 2 else 0.0
    bex_mean = float(np.mean(bex_list)) if bex_list else None

    # Analytical SIE source-plane convergence
    sie_theta_e_px, sie_rms_px, bx, by = _fit_optimal_sie_theta_e(
        xs_arr, ys_arr, x0, y0, qc, pa_rad, r_guess=max(mean_rell, 5.0)
    )
    sie_norm_scatter = float(sie_rms_px / max(sie_theta_e_px, 1.0)) if n_reg >= 2 else 0.0

    # Identify per-region outliers (source-plane distance > 0.45 * theta_E or SB deviates > 1.5 mag from median or r/Reff > 5.5)
    outliers: list[dict[str, Any]] = []
    if n_reg >= 2:
        med_bx, med_by = float(np.median(bx)), float(np.median(by))
        med_sb = float(np.median(sb_arr))
        for idx, reg in enumerate(per_region):
            reasons = []
            d_src = float(math.hypot(bx[idx] - med_bx, by[idx] - med_by)) / max(sie_theta_e_px, 1.0)
            reg["sie_src_offset_norm"] = round(d_src, 3)
            sb_dev = abs(2.5 * math.log10(max(sb_arr[idx], 1e-6) / max(med_sb, 1e-6)))
            if d_src > 0.45:
                reasons.append(f"sie_source_plane_offset={d_src:.2f}>0.45")
            if sb_dev > 1.5:
                reasons.append(f"liouville_sb_diff={sb_dev:.2f}mag>1.5")
            if reg["r_over_reff"] > 5.5:
                reasons.append(f"far_field_r/Reff={reg['r_over_reff']:.1f}>5.5")
            if reasons:
                outliers.append({"id": reg["id"], "reasons": reasons})

    # Overall physical hypothesis verdict
    if n_reg == 1:
        r0 = per_region[0]
        if r0["r_over_reff"] <= 4.5 and r0["radial_fwhm_to_psf"] <= 2.6:
            verdict = "SINGLE_ARC_PLAUSIBLE"
        else:
            verdict = "SINGLE_FAR_OR_THICK_INTERLOPER"
    else:
        if sie_norm_scatter <= 0.25 and sb_spread_mag <= 1.3 and ring_coherence <= 0.28 and not outliers:
            verdict = "STRONG_CO_SOURCE_SYSTEM"
        elif sie_norm_scatter <= 0.40 and len(outliers) == 0:
            verdict = "PLAUSIBLE_SYSTEM"
        elif len(outliers) < n_reg:
            verdict = "MIXED_WITH_INTERLOPER"
        else:
            verdict = "LIKELY_RANDOM_INTERLOPERS"

    return {
        "status": "ok",
        "tested_region_ids": ids,
        "fg_reff_arcsec": round(fg_reff_px * pixel_scale_arcsec, 2),
        "sie_fitted_theta_e_arcsec": round(sie_theta_e_px * pixel_scale_arcsec, 2),
        "sie_source_plane_scatter_arcsec": round(sie_rms_px * pixel_scale_arcsec, 3),
        "sie_normalized_scatter": round(sie_norm_scatter, 3),
        "ring_coherence_sigma_over_r": round(ring_coherence, 3),
        "liouville_sb_spread_mag": round(sb_spread_mag, 2),
        "median_radial_fwhm_to_psf": round(float(np.median(rthin_list)), 2),
        "blue_excess_mean": round(bex_mean, 2) if bex_mean is not None else None,
        "blue_excess_spread": round(bex_spread, 2),
        "hypothesis_verdict": verdict,
        "outlier_regions": outliers,
        "per_region": per_region,
    }
