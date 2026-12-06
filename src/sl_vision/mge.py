"""PSF-convolved Multi-Gaussian Expansion (MGE) foreground subtraction,
sub-pixel centroid refinement, dipole veto, and conjugate counter-image detection.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize, nnls
from scipy.signal import fftconvolve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge


@dataclass
class MGEResult:
    x0: float
    y0: float
    q: float
    pa_deg: float
    bg: float
    fit_mode: str
    core_radius_px: float
    refine_centroid: bool
    n_active_components: int
    total_components: int
    fit_time_ms: float
    pixel_scale_arcsec: float
    model: np.ndarray
    residual: np.ndarray
    residual_snr: np.ndarray
    fit_mask: np.ndarray
    core_neg_min_snr: float
    core_pos_max_snr: float
    core_dipole_score: float
    core_dipole_alert: bool
    arc_mask: np.ndarray
    arc_integrated_snr: float
    total_lensed_snr: float
    ring_component_count: int
    arc_radius_arcsec: float
    arc_angle_deg: float
    arc_source: str
    ci_mask: np.ndarray
    ci_peak_snr: float
    ci_integrated_snr: float
    ci_radius_arcsec: float | None
    ci_xy: tuple[float, float] | None
    ci_dipole_vetoed: bool
    ci_clean_peak_snr: float

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "center_xy": [round(self.x0, 2), round(self.y0, 2)],
            "axis_ratio_q": round(self.q, 3),
            "pa_deg": round(self.pa_deg, 1),
            "fit_mode": self.fit_mode,
            "core_radius_px": round(self.core_radius_px, 2),
            "refine_centroid": self.refine_centroid,
            "active_gaussians": f"{self.n_active_components}/{self.total_components}",
            "fit_time_ms": round(self.fit_time_ms, 1),
            "core_neg_min_snr": round(self.core_neg_min_snr, 2),
            "core_pos_max_snr": round(self.core_pos_max_snr, 2),
            "core_dipole_score": round(self.core_dipole_score, 2),
            "core_dipole_alert": self.core_dipole_alert,
            "arc_source": self.arc_source,
            "arc_integrated_snr": round(self.arc_integrated_snr, 2),
            "total_lensed_snr": round(self.total_lensed_snr, 2),
            "ring_component_count": self.ring_component_count,
            "arc_radius_arcsec": round(self.arc_radius_arcsec, 2),
            "arc_angle_deg": round(self.arc_angle_deg, 1),
            "ci_peak_snr": round(self.ci_peak_snr, 2),
            "ci_integrated_snr": round(self.ci_integrated_snr, 2),
            "ci_radius_arcsec": round(self.ci_radius_arcsec, 2) if self.ci_radius_arcsec is not None else None,
            "ci_xy": [round(self.ci_xy[0], 1), round(self.ci_xy[1], 1)] if self.ci_xy is not None else None,
            "ci_dipole_vetoed": self.ci_dipole_vetoed,
            "ci_clean_peak_snr": round(self.ci_clean_peak_snr, 2),
        }


def _normalize_psf(psf: np.ndarray | None) -> np.ndarray | None:
    if psf is None or psf.ndim != 2:
        return None
    p = np.where(np.isfinite(psf), np.maximum(np.asarray(psf, dtype=np.float64), 0.0), 0.0)
    s = float(p.sum())
    return (p / s) if s > 0 else None


def _estimate_initial_geometry(
    data_bg_sub: np.ndarray,
    rms: np.ndarray,
    center_hint: tuple[float, float] | None = None,
    core_radius_px: float = 3.5,
    q_min: float = 0.25,
    exclude_mask: np.ndarray | None = None,
) -> tuple[float, float, float, float]:
    """Estimate foreground centroid strictly inside core_radius_px and (q, pa_rad) in inner halo."""
    h, w = data_bg_sub.shape
    yy, xx = np.mgrid[0:h, 0:w]
    if center_hint is not None:
        hx, hy = float(center_hint[0]), float(center_hint[1])
    else:
        hx, hy = w / 2.0, h / 2.0

    # Peak search within 6 px of hint
    rr_h = np.hypot(xx - hx, yy - hy)
    search_r = 5.0 if center_hint is not None else 8.0
    core_search = rr_h <= search_r
    peak_idx = int(np.argmax(np.where(core_search, data_bg_sub, -np.inf)))
    py, px = np.unravel_index(peak_idx, data_bg_sub.shape)

    sub = np.maximum(data_bg_sub, 0.0)
    r_pk = np.hypot(xx - px, yy - py)
    r_c = float(np.clip(core_radius_px, 2.0, 10.0))
    m_c = r_pk <= r_c
    if exclude_mask is not None:
        # Never mask inner 2.0 px of core
        m_c = m_c & ((~exclude_mask) | (r_pk <= 2.0))
    wt_c = sub[m_c]
    if float(wt_c.sum()) > 0:
        x0 = float(np.sum(xx[m_c] * wt_c) / np.sum(wt_c))
        y0 = float(np.sum(yy[m_c] * wt_c) / np.sum(wt_c))
    else:
        x0, y0 = float(px), float(py)

    # Shape (q, pa) using isophotal SNR threshold (avoids circular-aperture rounding bias!)
    r_sh = max(14.0, r_c * 3.0)
    r3 = np.hypot(xx - x0, yy - y0)
    snr = sub / np.maximum(rms, 1e-8)
    peak_val = float(np.max(sub[r3 <= 3.0])) if (r3 <= 3.0).any() else float(np.max(sub))
    # Isophotal mask at > 12% of peak inside r_sh (naturally traces true ellipse without arc contamination)
    m_s = (r3 <= r_sh) & (sub >= max(0.12 * peak_val, 4.0 * float(np.median(rms))))
    if exclude_mask is not None:
        m_s = m_s & ((~exclude_mask) | (r3 <= 2.5))
    if int(m_s.sum()) < 12:
        m_s = (r3 <= max(6.5, r_c + 2.5)) & (snr > 3.0)
    if int(m_s.sum()) < 10:
        m_s = r3 <= 5.0
    wt = sub[m_s]
    dx = xx[m_s] - x0
    dy = yy[m_s] - y0
    wsum = max(float(wt.sum()), 1e-12)
    mxx = float(np.sum(wt * dx * dx) / wsum)
    myy = float(np.sum(wt * dy * dy) / wsum)
    mxy = float(np.sum(wt * dx * dy) / wsum)

    pa_rad = 0.5 * math.atan2(2.0 * mxy, mxx - myy)
    tr = mxx + myy
    det = max((mxx - myy) ** 2 + 4.0 * mxy * mxy, 0.0)
    lam1 = max(0.5 * (tr + math.sqrt(det)), 1e-6)
    lam2 = max(0.5 * (tr - math.sqrt(det)), 1e-6)
    q = float(np.clip(math.sqrt(lam2 / lam1), q_min, 1.0))
    return x0, y0, q, pa_rad


def _build_gaussian_bank(
    shape: tuple[int, int],
    x0: float,
    y0: float,
    q: float,
    pa_rad: float,
    psf_norm: np.ndarray | None,
    sigmas: np.ndarray,
    q_sets: list[float],
    a4: float = 0.0,
) -> np.ndarray:
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    dx = xx - x0
    dy = yy - y0
    c, s = math.cos(pa_rad), math.sin(pa_rad)
    xp = dx * c + dy * s
    yp = -dx * s + dy * c

    basis = []
    for qi in q_sets:
        y_s = yp / qi
        if abs(a4) > 1e-6:
            r_ell = np.hypot(xp, y_s)
            theta = np.arctan2(y_s, xp)
            r_eff = r_ell * np.maximum(1.0 - a4 * np.cos(4.0 * theta), 0.7)
            r_ell2 = r_eff * r_eff
        else:
            r_ell2 = xp * xp + y_s * y_s
        for sig in sigmas:
            g = np.exp(-0.5 * r_ell2 / (sig * sig))
            gs = float(g.sum())
            if gs > 0:
                g = g / gs
            if psf_norm is not None:
                g = fftconvolve(g, psf_norm, mode="same")
            basis.append(g)
    return np.stack(basis, axis=0)


def _estimate_outer_halo_geometry(
    roi_d: np.ndarray,
    roi_r: np.ndarray,
    lx0: float,
    ly0: float,
    pa_bulge_rad: float,
    exclude_roi: np.ndarray | None = None,
) -> tuple[float, float]:
    """Estimate outer contiguous galaxy halo (q_outer, pa_outer_rad) in 6 <= r <= 26 px.

    Restricts to the central connected component of (snr >= 3.0) containing (lx0, ly0)
    so detached arcs or companion galaxies never bias the outer disk axis ratio or PA.
    """
    rh, rw = roi_d.shape
    ryy, rxx = np.mgrid[0:rh, 0:rw]
    dx = rxx - lx0
    dy = ryy - ly0
    rrr = np.hypot(dx, dy)
    snr = roi_d / np.maximum(roi_r, 1e-8)
    body = (snr >= 3.0) & (rrr <= 26.0)
    if exclude_roi is not None:
        body = body & ((~exclude_roi) | (rrr <= 3.0))
    cy_i = int(np.clip(round(ly0), 0, rh - 1))
    cx_i = int(np.clip(round(lx0), 0, rw - 1))
    lbl, n_comp = ndi.label(body, structure=np.ones((3, 3)))
    core_lbl = int(lbl[cy_i, cx_i]) if n_comp > 0 else 0
    if core_lbl == 0:
        return 1.0, pa_bulge_rad
    m = (lbl == core_lbl) & (rrr >= 6.0)
    if int(m.sum()) < 16:
        return 1.0, pa_bulge_rad
    wt = np.maximum(roi_d[m], 0.0)
    wsum = float(wt.sum())
    if wsum <= 1e-12:
        return 1.0, pa_bulge_rad
    mxx = float(np.sum(wt * dx[m] * dx[m]) / wsum)
    myy = float(np.sum(wt * dy[m] * dy[m]) / wsum)
    mxy = float(np.sum(wt * dx[m] * dy[m]) / wsum)
    tr = mxx + myy
    det = max((mxx - myy) ** 2 + 4.0 * mxy * mxy, 0.0)
    lam1 = max(0.5 * (tr + math.sqrt(det)), 1e-6)
    lam2 = max(0.5 * (tr - math.sqrt(det)), 1e-6)
    q_outer = float(np.clip(math.sqrt(lam2 / lam1), 0.12, 1.0))
    pa_outer = 0.5 * math.atan2(2.0 * mxy, mxx - myy)
    return q_outer, pa_outer


def _estimate_outer_disk_pa_rad(
    roi_d: np.ndarray,
    roi_r: np.ndarray,
    lx0: float,
    ly0: float,
    pa_bulge_rad: float,
    exclude_roi: np.ndarray | None = None,
) -> float:
    """Estimate outer thin-disk position angle from outer major-axis strip (6<=|xp|<=28, |yp|<=8)."""
    rh, rw = roi_d.shape
    ryy, rxx = np.mgrid[0:rh, 0:rw]
    dx = rxx - lx0
    dy = ryy - ly0
    c, s = math.cos(pa_bulge_rad), math.sin(pa_bulge_rad)
    xp = dx * c + dy * s
    yp = -dx * s + dy * c
    snr = roi_d / np.maximum(roi_r, 1e-8)
    m = (np.abs(xp) >= 6.0) & (np.abs(xp) <= 28.0) & (np.abs(yp) <= 8.0) & (snr >= 3.0)
    if exclude_roi is not None:
        m = m & (~exclude_roi)
    if int(m.sum()) < 12:
        return pa_bulge_rad
    wt = np.maximum(roi_d[m], 0.0)
    wsum = float(wt.sum())
    if wsum <= 1e-12:
        return pa_bulge_rad
    mxx = float(np.sum(wt * dx[m] * dx[m]) / wsum)
    myy = float(np.sum(wt * dy[m] * dy[m]) / wsum)
    mxy = float(np.sum(wt * dx[m] * dy[m]) / wsum)
    pa_disk = 0.5 * math.atan2(2.0 * mxy, mxx - myy)
    # Angular difference modulo pi; guard against huge jumps from unrelated side sources
    diff = (pa_disk - pa_bulge_rad + 0.5 * math.pi) % math.pi - 0.5 * math.pi
    if abs(math.degrees(diff)) > 15.0:
        return pa_bulge_rad
    return pa_bulge_rad + diff


def _solve_asymmetric_irls_nnls(
    B_all: np.ndarray,
    d_all: np.ndarray,
    r_all: np.ndarray,
    m_flat: np.ndarray,
    n_irls: int = 4,
) -> np.ndarray:
    """Asymmetric Huber-style IRLS negative-feedback NNLS:
    - Downweights large POSITIVE residuals (>3 sigma, e.g. lensed arcs/companions) so foreground won't absorb them;
    - Upweights NEGATIVE residuals (<-1.5 sigma, over-subtraction troughs) to pull troughs back toward zero.
    """
    B_m = B_all[m_flat]
    d_m = d_all[m_flat]
    r_m = r_all[m_flat]
    w_irls = 1.0 / r_m
    weights = np.zeros(B_all.shape[1], dtype=np.float64)
    for _ in range(max(1, n_irls)):
        weights, _ = nnls(B_m * w_irls[:, None], d_m * w_irls)
        z = (d_m - (B_m @ weights)) / r_m
        mult = np.ones_like(z)
        pos = z > 3.0
        mult[pos] = np.clip(3.0 / z[pos], 0.15, 1.0)
        neg = z < -1.5
        mult[neg] = np.clip(1.0 + 0.35 * (np.abs(z[neg]) - 1.5), 1.0, 1.8)
        w_irls = mult / r_m
    return weights


def _refine_core_geometry(
    data_bg_sub: np.ndarray,
    rms: np.ndarray,
    x0: float,
    y0: float,
    q: float,
    pa_rad: float,
    q_min: float,
    psf_norm: np.ndarray | None,
    core_radius_px: float,
    exclude_mask: np.ndarray | None,
) -> tuple[float, float, float, float]:
    """Sub-pixel Nelder-Mead refinement of (x0, y0, q, pa) on a compact core crop to suppress dipole & quadrupole residuals."""
    h, w = data_bg_sub.shape
    half = 16
    cx_i, cy_i = int(round(x0)), int(round(y0))
    x1, x2 = max(0, cx_i - half), min(w, cx_i + half + 1)
    y1, y2 = max(0, cy_i - half), min(h, cy_i + half + 1)
    if (x2 - x1) < 11 or (y2 - y1) < 11:
        return x0, y0, q, pa_rad

    crop_d = data_bg_sub[y1:y2, x1:x2]
    crop_r = np.maximum(rms[y1:y2, x1:x2], 1e-8)
    ch, cw = crop_d.shape
    yy, xx = np.mgrid[0:ch, 0:cw]
    lx0, ly0 = x0 - x1, y0 - y1
    rr = np.hypot(xx - lx0, yy - ly0)
    fit_r = float(np.clip(core_radius_px + 3.0, 5.0, 9.5))
    crop_mask = rr <= fit_r
    if exclude_mask is not None:
        ex_c = exclude_mask[y1:y2, x1:x2]
        crop_mask = crop_mask & ((~ex_c) | (rr <= 2.2))
    if int(crop_mask.sum()) < 16:
        return x0, y0, q, pa_rad

    psf_small = None
    if psf_norm is not None:
        ph, pw = psf_norm.shape
        if ph > 15 or pw > 15:
            py0, px0 = ph // 2, pw // 2
            p_sub = psf_norm[max(0, py0 - 7):py0 + 8, max(0, px0 - 7):px0 + 8]
            ps = float(p_sub.sum())
            psf_small = (p_sub / ps) if ps > 0 else psf_norm
        else:
            psf_small = psf_norm

    sigmas_fast = np.geomspace(0.45, 9.0, 7)
    m_flat = crop_mask.ravel()
    w_flat = 1.0 / crop_r.ravel()[m_flat]
    b_vec = crop_d.ravel()[m_flat] * w_flat

    def obj(params: np.ndarray) -> float:
        dx_s, dy_s, dq_s, dpa_s = float(params[0]), float(params[1]), float(params[2]), float(params[3])
        if abs(dx_s) > 2.5 or abs(dy_s) > 2.5 or abs(dpa_s) > 0.8:
            return 1e12
        qi = float(np.clip(q + dq_s, q_min, 1.0))
        if abs(qi - (q + dq_s)) > 1e-6:
            return 1e12
        bank = _build_gaussian_bank(
            (ch, cw), lx0 + dx_s, ly0 + dy_s, qi, pa_rad + dpa_s, psf_small, sigmas_fast, [qi]
        )
        B = bank.reshape(bank.shape[0], -1).T[m_flat] * w_flat[:, None]
        wts, _ = nnls(B, b_vec)
        res = b_vec - B @ wts
        return float(np.dot(res, res))

    res_opt = minimize(
        obj,
        x0=np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64),
        method="Nelder-Mead",
        options={"xatol": 0.03, "fatol": 0.5, "maxiter": 55},
    )
    dx_b = float(np.clip(res_opt.x[0], -2.2, 2.2))
    dy_b = float(np.clip(res_opt.x[1], -2.2, 2.2))
    q_b = float(np.clip(q + res_opt.x[2], q_min, 1.0))
    pa_b = pa_rad + float(np.clip(res_opt.x[3], -0.7, 0.7))
    return x0 + dx_b, y0 + dy_b, q_b, pa_b


def fit_mge_fixed_geometry(
    band_bgsub: np.ndarray,
    band_rms: np.ndarray,
    band_psf: np.ndarray | None,
    *,
    x0: float,
    y0: float,
    q: float,
    pa_rad: float,
    fit_mode: str = "elliptical",
    exclude_mask: np.ndarray | None = None,
    aperture_radius_px: float = 42.0,
) -> np.ndarray:
    """Fast (~15 ms) fixed-geometry PSF-convolved MGE foreground model for NIR bands (Y/J/H).

    Reuses the VIS-refined (x0, y0, q, pa_rad) while solving non-negative Gaussian weights
    independently for each band, naturally absorbing foreground radial color gradients.
    """
    h, w = band_bgsub.shape
    rms_safe = np.maximum(np.asarray(band_rms, dtype=np.float64), 1e-8)
    psf_norm = _normalize_psf(band_psf)
    ap_r = float(min(aperture_radius_px, min(h, w) * 0.45))
    pad = int(math.ceil(ap_r)) + 10
    cx_i, cy_i = int(round(x0)), int(round(y0))
    rx1, rx2 = max(0, cx_i - pad), min(w, cx_i + pad + 1)
    ry1, ry2 = max(0, cy_i - pad), min(h, cy_i + pad + 1)

    roi_d = np.asarray(band_bgsub[ry1:ry2, rx1:rx2], dtype=np.float64)
    roi_r = rms_safe[ry1:ry2, rx1:rx2]
    rh, rw = roi_d.shape
    lx0, ly0 = x0 - rx1, y0 - ry1
    ryy, rxx = np.mgrid[0:rh, 0:rw]
    rrr = np.hypot(rxx - lx0, ryy - ly0)

    q_clamped = float(np.clip(q, 0.14 if fit_mode == "edge_on" else 0.25, 1.0))
    ex_roi = exclude_mask[ry1:ry2, rx1:rx2] if exclude_mask is not None else None
    q_outer, pa_outer_rad = _estimate_outer_halo_geometry(roi_d, roi_r, lx0, ly0, pa_rad, exclude_roi=ex_roi)
    use_thin_disk = (fit_mode == "edge_on") or (q_clamped < 0.55) or (q_outer < 0.65)
    if use_thin_disk:
        pa_disk_rad = pa_outer_rad if q_outer < 0.65 else _estimate_outer_disk_pa_rad(roi_d, roi_r, lx0, ly0, pa_rad, exclude_roi=ex_roi)
        sig_disk = np.geomspace(0.5, 32.0, 11)
        sig_bulge = np.geomspace(0.5, 28.0, 11)
        q_disk_sets = [0.12, 0.22, 0.42] if q_clamped >= 0.55 else [0.12, 0.20]
        b_disk = _build_gaussian_bank((rh, rw), lx0, ly0, q_disk_sets[0], pa_disk_rad, psf_norm, sig_disk, q_disk_sets, a4=0.04)
        b_bulge = _build_gaussian_bank((rh, rw), lx0, ly0, q_clamped, pa_rad, psf_norm, sig_bulge, [q_clamped, min(1.0, q_clamped + 0.25)])
        basis = np.concatenate([b_disk, b_bulge], axis=0)
    else:
        sigmas = np.geomspace(0.5, 28.0, 12)
        q_sets = [q_clamped, min(1.0, q_clamped + 0.25)] if q_clamped < 0.88 else [q_clamped, max(0.60, q_clamped - 0.18)]
        basis = _build_gaussian_bank((rh, rw), lx0, ly0, q_clamped, pa_rad, psf_norm, sigmas, q_sets)
    n_comp = basis.shape[0]
    B_all = basis.reshape(n_comp, -1).T
    d_all = roi_d.ravel()
    r_all = roi_r.ravel()
    w_all = 1.0 / r_all

    fit_ap = rrr <= ap_r
    cur_mask = fit_ap.copy()
    if ex_roi is not None:
        cur_mask = cur_mask & ((~ex_roi) | (rrr <= 2.5))

    if use_thin_disk:
        m_flat = cur_mask.ravel()
        if int(m_flat.sum()) < n_comp:
            m_flat = fit_ap.ravel()
        weights = _solve_asymmetric_irls_nnls(B_all, d_all, r_all, m_flat, n_irls=4)
    else:
        # 2-pass weighted NNLS (2nd pass clips unmasked >3 sigma outer positive residuals)
        weights = np.zeros(n_comp, dtype=np.float64)
        for it in range(2):
            m_flat = cur_mask.ravel()
            if int(m_flat.sum()) < n_comp:
                m_flat = fit_ap.ravel()
            A = B_all[m_flat] * w_all[m_flat, None]
            b = d_all[m_flat] * w_all[m_flat]
            weights, _ = nnls(A, b)
            if it == 0:
                roi_mod = (B_all @ weights).reshape(rh, rw)
                roi_snr = (roi_d - roi_mod) / roi_r
                pos_out = (roi_snr > 3.0) & (rrr > 3.5) & fit_ap
                pos_out = ndi.binary_dilation(pos_out, iterations=2)
                cur_mask = cur_mask & (~pos_out)

    roi_mod = (B_all @ weights).reshape(rh, rw)
    model_full = np.zeros((h, w), dtype=np.float64)
    model_full[ry1:ry2, rx1:rx2] = roi_mod
    return model_full


def _hysteresis_components(
    snr_map: np.ndarray,
    region_mask: np.ndarray,
    seed_thresh: float = 2.5,
    grow_thresh: float = 1.5,
) -> tuple[np.ndarray, int]:
    """Extract connected components above grow_thresh that contain at least one seed > seed_thresh."""
    low = (snr_map > grow_thresh) & region_mask
    high = (snr_map > seed_thresh) & region_mask
    lbl, n = ndi.label(low, structure=np.ones((3, 3)))
    if n == 0:
        return lbl, 0
    keep = np.zeros_like(low)
    for k in range(1, n + 1):
        comp = lbl == k
        if (comp & high).any():
            keep |= comp
    return ndi.label(keep, structure=np.ones((3, 3)))


def _component_arc_morphology(
    comp: np.ndarray,
    resid: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    x0: float,
    y0: float,
) -> tuple[float, float]:
    """Return (elongation, tangential_alignment in [0,1]) for a residual component."""
    if int(comp.sum()) < 4:
        return 1.0, 0.0
    wt = np.maximum(resid[comp], 0.0)
    wsum = float(wt.sum())
    if wsum <= 1e-12:
        wt = np.ones(int(comp.sum()), dtype=np.float64)
        wsum = float(wt.sum())
    xs, ys = xx[comp], yy[comp]
    cx = float(np.sum(xs * wt) / wsum)
    cy = float(np.sum(ys * wt) / wsum)
    dx, dy = xs - cx, ys - cy
    mxx = float(np.sum(wt * dx * dx) / wsum)
    myy = float(np.sum(wt * dy * dy) / wsum)
    mxy = float(np.sum(wt * dx * dy) / wsum)
    tr = mxx + myy
    det = max((mxx - myy) ** 2 + 4.0 * mxy * mxy, 0.0)
    lam1 = max(0.5 * (tr + math.sqrt(det)), 1e-6)
    lam2 = max(0.5 * (tr - math.sqrt(det)), 1e-6)
    elong = float(min(math.sqrt(lam1 / lam2), 8.0))

    # Major-axis unit vector vs tangential unit vector around (x0, y0)
    maj_ang = 0.5 * math.atan2(2.0 * mxy, mxx - myy)
    vx, vy = math.cos(maj_ang), math.sin(maj_ang)
    rx, ry = cx - x0, cy - y0
    rnorm = max(math.hypot(rx, ry), 1e-6)
    tx, ty = -ry / rnorm, rx / rnorm
    tang_align = float(abs(vx * tx + vy * ty))
    return elong, tang_align


def run_mge_subtraction(
    data: np.ndarray,
    rms: np.ndarray,
    psf: np.ndarray | None = None,
    *,
    pixel_scale_arcsec: float = 0.10,
    center_xy: tuple[float, float] | None = None,
    core_radius_px: float = 3.5,
    fit_mode: str = "elliptical",
    exclude_mask: np.ndarray | None = None,
    preferred_arc_mask: np.ndarray | None = None,
    refine_centroid: bool = True,
    n_iter: int = 3,
    aperture_radius_px: float = 42.0,
) -> MGEResult:
    """Run PSF-convolved MGE foreground subtraction with dipole & counter-image diagnostics.

    fit_mode:
      - "elliptical": standard 2-set elliptical MGE (q_min=0.28)
      - "edge_on": 3-set thin-disk MGE (q_min=0.14)
      - "multi_core": elliptical MGE + optional 2nd companion/BCG MGE component
    """
    t0 = time.perf_counter()
    h, w = data.shape
    yy, xx = np.mgrid[0:h, 0:w]
    rr_center = np.hypot(xx - w / 2.0, yy - h / 2.0)
    outer_bg_mask = rr_center > min(h, w) * 0.38
    bg = float(np.median(data[outer_bg_mask])) if outer_bg_mask.any() else float(np.median(data))
    data_bg = np.asarray(data, dtype=np.float64) - bg
    rms_safe = np.maximum(np.asarray(rms, dtype=np.float64), 1e-8)
    psf_norm = _normalize_psf(psf)

    mode = fit_mode if fit_mode in ("elliptical", "edge_on", "multi_core") else "elliptical"
    q_min = 0.14 if mode == "edge_on" else 0.28

    x0, y0, q, pa_rad = _estimate_initial_geometry(
        data_bg, rms_safe, center_hint=center_xy, core_radius_px=core_radius_px, q_min=q_min, exclude_mask=exclude_mask
    )

    if refine_centroid:
        x0, y0, q, pa_rad = _refine_core_geometry(
            data_bg, rms_safe, x0, y0, q, pa_rad, q_min, psf_norm, core_radius_px, exclude_mask
        )

    # Crop to working ROI around (x0, y0) for speed (aperture + padding)
    ap_r = float(min(aperture_radius_px, min(h, w) * 0.45))
    pad = int(math.ceil(ap_r)) + 10
    cx_i, cy_i = int(round(x0)), int(round(y0))
    rx1, rx2 = max(0, cx_i - pad), min(w, cx_i + pad + 1)
    ry1, ry2 = max(0, cy_i - pad), min(h, cy_i + pad + 1)
    roi_d = data_bg[ry1:ry2, rx1:rx2]
    roi_r = rms_safe[ry1:ry2, rx1:rx2]
    rh, rw = roi_d.shape
    lx0, ly0 = x0 - rx1, y0 - ry1
    ryy, rxx = np.mgrid[0:rh, 0:rw]
    rrr = np.hypot(rxx - lx0, ryy - ly0)

    ex_roi = exclude_mask[ry1:ry2, rx1:rx2] if exclude_mask is not None else None
    q_outer, pa_outer_rad = _estimate_outer_halo_geometry(roi_d, roi_r, lx0, ly0, pa_rad, exclude_roi=ex_roi)
    use_thin_disk = (mode == "edge_on") or (q < 0.55) or (q_outer < 0.65)
    if use_thin_disk:
        pa_disk_rad = pa_outer_rad if q_outer < 0.65 else _estimate_outer_disk_pa_rad(roi_d, roi_r, lx0, ly0, pa_rad, exclude_roi=ex_roi)
        sig_disk = np.geomspace(0.5, 32.0, 11)
        sig_bulge = np.geomspace(0.4, 28.0, 11)
        q_disk_sets = [0.12, 0.22, 0.42] if q >= 0.55 else [0.12, 0.20]
        basis_list = [
            _build_gaussian_bank((rh, rw), lx0, ly0, q_disk_sets[0], pa_disk_rad, psf_norm, sig_disk, q_disk_sets, a4=0.04),
            _build_gaussian_bank((rh, rw), lx0, ly0, q, pa_rad, psf_norm, sig_bulge, [q, min(1.0, q + 0.25)]),
        ]
    else:
        sigmas = np.geomspace(0.4, 28.0, 14)
        q_sets = [q, min(1.0, q + 0.25)] if q < 0.88 else [q, max(0.60, q - 0.18)]
        basis_list = [_build_gaussian_bank((rh, rw), lx0, ly0, q, pa_rad, psf_norm, sigmas, q_sets)]

    # Optional secondary core in multi_core mode (e.g., nearby bright BCG / group companion)
    if mode == "multi_core":
        comp_zone = (rrr >= 12.0) & (rrr <= ap_r - 4.0)
        if ex_roi is not None:
            comp_zone = comp_zone & (~ex_roi)
        if comp_zone.any():
            c_snr = roi_d / roi_r
            pk_c = int(np.argmax(np.where(comp_zone, c_snr, -np.inf)))
            cy2, cx2 = np.unravel_index(pk_c, (rh, rw))
            if float(c_snr[cy2, cx2]) >= 8.0:
                sig2 = np.geomspace(0.8, 22.0, 8)
                basis_list.append(_build_gaussian_bank((rh, rw), float(cx2), float(cy2), 0.85, 0.0, psf_norm, sig2, [0.85]))

    basis = np.concatenate(basis_list, axis=0)
    n_comp = basis.shape[0]
    B_all = basis.reshape(n_comp, -1).T
    d_all = roi_d.ravel()
    r_all = roi_r.ravel()
    w_all = 1.0 / r_all

    fit_ap = rrr <= ap_r
    base_mask = fit_ap.copy()
    if ex_roi is not None:
        # Never mask inner 2.2 px of core
        base_mask = base_mask & ((~ex_roi) | (rrr <= 2.2))

    cur_mask = base_mask.copy()
    if use_thin_disk:
        m_flat = cur_mask.ravel()
        if int(m_flat.sum()) < n_comp:
            m_flat = fit_ap.ravel()
        weights = _solve_asymmetric_irls_nnls(B_all, d_all, r_all, m_flat, n_irls=max(4, n_iter))
    else:
        weights = np.zeros(n_comp, dtype=np.float64)
        for it in range(max(1, n_iter)):
            m_flat = cur_mask.ravel()
            if int(m_flat.sum()) < n_comp:
                m_flat = fit_ap.ravel()
            A = B_all[m_flat] * w_all[m_flat, None]
            b = d_all[m_flat] * w_all[m_flat]
            weights, _ = nnls(A, b)
            roi_mod = (B_all @ weights).reshape(rh, rw)
            roi_res = roi_d - roi_mod
            roi_snr = roi_res / roi_r
            if it < n_iter - 1:
                pos_out = (roi_snr > 2.5) & (rrr > max(2.8, core_radius_px * 0.85)) & fit_ap
                pos_out = ndi.binary_dilation(pos_out, iterations=2)
                cur_mask = base_mask & (~pos_out)

    roi_mod = (B_all @ weights).reshape(rh, rw)
    model_full = np.zeros((h, w), dtype=np.float64)
    model_full[ry1:ry2, rx1:rx2] = roi_mod
    resid_full = data_bg - model_full
    snr_full = resid_full / rms_safe
    fit_mask_full = np.zeros((h, w), dtype=bool)
    fit_mask_full[ry1:ry2, rx1:rx2] = cur_mask

    # Core dipole diagnostics (within r <= 3.2 px, using 2nd-extremum to ignore single-pixel noise spikes)
    rr_full = np.hypot(xx - x0, yy - y0)
    core_zone = rr_full <= 3.2
    if int(core_zone.sum()) >= 4:
        cvals = np.sort(snr_full[core_zone])
        core_neg_min = float(cvals[1])   # 2nd most negative pixel
        core_pos_max = float(cvals[-2])  # 2nd most positive pixel
    else:
        core_neg_min, core_pos_max = 0.0, 0.0
    dipole_score = float(min(abs(min(core_neg_min, 0.0)), max(core_pos_max, 0.0)))
    dipole_alert = dipole_score >= 3.8

    # Detect main arc:
    # 1) Prefer Agent's outlined arc mask if provided and overlaps positive MGE residual
    best_arc_mask = np.zeros((h, w), dtype=bool)
    best_arc_snr = 0.0
    arc_source = "auto_morph"

    if preferred_arc_mask is not None and preferred_arc_mask.shape == (h, w) and preferred_arc_mask.any():
        # Grow slightly inside preferred_arc_mask where MGE residual SNR > 1.5
        pref_pos = preferred_arc_mask & (snr_full > 1.5)
        if int(pref_pos.sum()) >= 5:
            best_arc_mask = pref_pos
            best_arc_snr = float(
                np.sum(resid_full[best_arc_mask]) / math.sqrt(max(float(np.sum(rms_safe[best_arc_mask] ** 2)), 1e-12))
            )
            arc_source = "agent_arc_mask"

    if not best_arc_mask.any():
        # 2) Auto-detect via hysteresis (2.5σ seed -> 1.5σ wings) + morphology-weighted score
        # (favors elongated tangential arcs over bright round compact knots!)
        arc_annulus = (rr_full >= 4.0) & (rr_full <= 50.0)
        lbl, n_lbl = _hysteresis_components(snr_full, arc_annulus, seed_thresh=2.5, grow_thresh=1.5)
        best_score = 0.0
        for k in range(1, n_lbl + 1):
            comp = lbl == k
            if int(comp.sum()) < 6:
                continue
            int_snr = float(np.sum(resid_full[comp]) / math.sqrt(max(float(np.sum(rms_safe[comp] ** 2)), 1e-12)))
            elong, tang = _component_arc_morphology(comp, resid_full, xx, yy, x0, y0)
            elong_boost = (elong ** 1.35) if (elong >= 1.8 and tang >= 0.55) else (1.0 + 0.25 * max(elong - 1.3, 0.0))
            morph_weight = elong_boost * (0.40 + 0.85 * tang)
            score = int_snr * morph_weight
            if score > best_score:
                best_score = score
                best_arc_snr = int_snr
                best_arc_mask = comp

    arc_r_px = 12.0
    arc_ang = 0.0
    total_lensed_snr = best_arc_snr
    ring_comp_count = 1 if best_arc_mask.any() else 0
    ci_mask = np.zeros((h, w), dtype=bool)
    ci_peak_snr = 0.0
    ci_int_snr = 0.0
    ci_xy: tuple[float, float] | None = None
    ci_r_arcsec: float | None = None
    ci_dipole_vetoed = False

    if best_arc_mask.any():
        wt_a = np.maximum(resid_full[best_arc_mask], 0.0)
        wsa = max(float(wt_a.sum()), 1e-12)
        ax = float(np.sum(xx[best_arc_mask] * wt_a) / wsa)
        ay = float(np.sum(yy[best_arc_mask] * wt_a) / wsa)
        arc_r_px = float(math.hypot(ax - x0, ay - y0))
        arc_ang = float(math.atan2(ay - y0, ax - x0))

        # Einstein-ring total lensed SNR: combine all positive ring/arc/quad components in [0.55*r_arc, 1.35*r_arc]
        # (matches Euclid Paper A total lensed source S/N rather than a single fragmented piece!)
        r_ring_in = max(3.5, 0.55 * arc_r_px)
        r_ring_out = min(50.0, max(1.35 * arc_r_px, arc_r_px + 4.5))
        ring_zone = (rr_full >= r_ring_in) & (rr_full <= r_ring_out)
        r_lbl, r_n = _hysteresis_components(snr_full, ring_zone, seed_thresh=2.2, grow_thresh=1.5)
        ring_union = best_arc_mask.copy()
        ring_comp_count = 1
        for k in range(1, r_n + 1):
            comp = r_lbl == k
            if int(comp.sum()) < 5:
                continue
            if (comp & best_arc_mask).any():
                ring_union |= comp
                continue
            # Keep distinct ring segments / counter-arcs / Einstein-cross knots in the Einstein annulus
            ring_union |= comp
            ring_comp_count += 1
        total_lensed_snr = float(
            np.sum(resid_full[ring_union]) / math.sqrt(max(float(np.sum(rms_safe[ring_union] ** 2)), 1e-12))
        )

        opp_ang = arc_ang + math.pi
        ang_map = np.arctan2(yy - y0, xx - x0)
        d_ang = np.abs(np.arctan2(np.sin(ang_map - opp_ang), np.cos(ang_map - opp_ang)))
        r_min_ci = max(2.5, 0.25 * arc_r_px)
        r_max_ci = min(50.0, max(arc_r_px * 1.35, r_min_ci + 6.0))
        ci_sector = (d_ang <= math.radians(40.0)) & (rr_full >= r_min_ci) & (rr_full <= r_max_ci) & (~best_arc_mask)

        if ci_sector.any():
            ci_peak_snr = float(np.max(snr_full[ci_sector]))
            py_c, px_c = np.unravel_index(
                int(np.argmax(np.where(ci_sector, snr_full, -np.inf))), snr_full.shape
            )
            ci_xy = (float(px_c), float(py_c))
            ci_r_px = float(math.hypot(px_c - x0, py_c - y0))
            ci_r_arcsec = ci_r_px * pixel_scale_arcsec

            # Full connected counter-image contour containing the peak (hysteresis > 1.5 sigma)
            ci_low = (snr_full > 1.5) & (rr_full >= 2.2) & (rr_full <= 32.0) & (~best_arc_mask)
            ci_lbl, _ = ndi.label(ci_low, structure=np.ones((3, 3)))
            pk_lbl = int(ci_lbl[py_c, px_c])
            if pk_lbl > 0:
                ci_mask = ci_lbl == pk_lbl
                ci_int_snr = float(
                    np.sum(resid_full[ci_mask]) / math.sqrt(max(float(np.sum(rms_safe[ci_mask] ** 2)), 1e-12))
                )
            else:
                ci_ap = (np.hypot(xx - px_c, yy - py_c) <= 2.5) & (snr_full > 1.5)
                if ci_ap.any():
                    ci_mask = ci_ap
                    ci_int_snr = float(
                        np.sum(resid_full[ci_ap]) / math.sqrt(max(float(np.sum(rms_safe[ci_ap] ** 2)), 1e-12))
                    )

            # Dipole veto: if candidate counter-image is inside inner core (r < 4.5 px)
            # AND there is a significant negative hole (<-3.0 sigma) on the opposite side of core
            if ci_r_px < 4.5 and core_neg_min < -3.0:
                ci_dipole_vetoed = True

    ci_clean_peak = 0.0 if ci_dipole_vetoed else ci_peak_snr
    dt_ms = (time.perf_counter() - t0) * 1000.0

    return MGEResult(
        x0=x0,
        y0=y0,
        q=q,
        pa_deg=math.degrees(pa_rad),
        bg=bg,
        fit_mode=mode,
        core_radius_px=core_radius_px,
        refine_centroid=refine_centroid,
        n_active_components=int(np.sum(weights > 1e-6)),
        total_components=n_comp,
        fit_time_ms=dt_ms,
        pixel_scale_arcsec=pixel_scale_arcsec,
        model=model_full,
        residual=resid_full,
        residual_snr=snr_full,
        fit_mask=fit_mask_full,
        core_neg_min_snr=core_neg_min,
        core_pos_max_snr=core_pos_max,
        core_dipole_score=dipole_score,
        core_dipole_alert=dipole_alert,
        arc_mask=best_arc_mask,
        arc_integrated_snr=best_arc_snr,
        total_lensed_snr=total_lensed_snr,
        ring_component_count=ring_comp_count,
        arc_radius_arcsec=arc_r_px * pixel_scale_arcsec,
        arc_angle_deg=math.degrees(arc_ang),
        arc_source=arc_source,
        ci_mask=ci_mask,
        ci_peak_snr=ci_peak_snr,
        ci_integrated_snr=ci_int_snr,
        ci_radius_arcsec=ci_r_arcsec,
        ci_xy=ci_xy,
        ci_dipole_vetoed=ci_dipole_vetoed,
        ci_clean_peak_snr=ci_clean_peak,
    )


def render_mge_diagnostic(
    data: np.ndarray,
    rms: np.ndarray,
    mge_res: MGEResult,
    out_path: Path,
    title_prefix: str = "",
) -> Path:
    """Render crisp 4-panel MGE diagnostic figure for VLM inspection and archival."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = data.shape
    cx, cy = int(round(mge_res.x0)), int(round(mge_res.y0))
    half = 50  # ±5.0" (10"×10" FOV, matching Euclid Paper A modeling aperture so group-scale arcs stay in view!)
    x1, x2 = max(0, cx - half), min(w, cx + half)
    y1, y2 = max(0, cy - half), min(h, cy + half)
    med_rms = max(float(np.median(rms)), 1e-8)
    ps = mge_res.pixel_scale_arcsec
    data_bg = data - mge_res.bg
    extent = [x1, x2, y1, y2]

    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.7), dpi=150)
    fig.patch.set_facecolor("#0f1117")
    for ax in axes:
        ax.set_facecolor("#0f1117")
        ax.tick_params(colors="#d0d7de", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#30363d")

    v_orig = np.arcsinh(data_bg[y1:y2, x1:x2] / (3.0 * med_rms))
    vmax_o, vmin_o = float(np.percentile(v_orig, 99.7)), float(np.percentile(v_orig, 5.0))
    axes[0].imshow(v_orig, origin="lower", cmap="magma", extent=extent, vmin=vmin_o, vmax=vmax_o)
    axes[0].plot(mge_res.x0, mge_res.y0, "+", color="#58a6ff", ms=8, mew=1.5)
    axes[0].set_title(f"{title_prefix}1. Original VIS\ncenter=({mge_res.x0:.1f}, {mge_res.y0:.1f})", color="white", fontsize=9.2)
    axes[0].set_xlabel("x [px]", color="#d0d7de", fontsize=8)
    axes[0].set_ylabel("y [px]", color="#d0d7de", fontsize=8)

    v_mod = np.arcsinh(mge_res.model[y1:y2, x1:x2] / (3.0 * med_rms))
    axes[1].imshow(v_mod, origin="lower", cmap="magma", extent=extent, vmin=vmin_o, vmax=vmax_o)
    axes[1].set_title(
        f"2. MGE Model ({mge_res.fit_mode}, q={mge_res.q:.2f})\n{mge_res.n_active_components} Gaussians ({mge_res.fit_time_ms:.0f} ms)",
        color="white", fontsize=9.2,
    )
    axes[1].set_xlabel("x [px]", color="#d0d7de", fontsize=8)

    v_res = np.arcsinh(mge_res.residual[y1:y2, x1:x2] / (2.0 * med_rms))
    lim_r = max(float(np.percentile(np.abs(v_res), 99.5)), 1e-4)
    axes[2].imshow(v_res, origin="lower", cmap="inferno", extent=extent, vmin=-lim_r * 0.25, vmax=lim_r)
    axes[2].plot(mge_res.x0, mge_res.y0, "+", color="#58a6ff", ms=8, mew=1.5)
    dip_tag = f"DIPOLE ALERT ({mge_res.core_dipole_score:.1f}σ)" if mge_res.core_dipole_alert else f"Core clean (min={mge_res.core_neg_min_snr:.1f}σ)"
    axes[2].set_title(f"3. MGE Residual (Data − MGE)\n{dip_tag}", color="#ff7b72" if mge_res.core_dipole_alert else "#7ee787", fontsize=9.2)
    axes[2].set_xlabel("x [px]", color="#d0d7de", fontsize=8)

    snr_crop = mge_res.residual_snr[y1:y2, x1:x2]
    axes[3].imshow(snr_crop, origin="lower", cmap="RdBu_r", extent=extent, vmin=-4, vmax=12)
    axes[3].plot(mge_res.x0, mge_res.y0, "+", color="black", ms=8, mew=1.8)
    if mge_res.arc_mask[y1:y2, x1:x2].any():
        axes[3].contour(mge_res.arc_mask[y1:y2, x1:x2].astype(float), levels=[0.5], colors=["#00ff88"], linewidths=1.4, origin="lower", extent=extent)
        arc_r_px = mge_res.arc_radius_arcsec / max(ps, 1e-4)
        opp_deg = mge_res.arc_angle_deg + 180.0
        r_min_px = max(2.5, 0.25 * arc_r_px)
        r_max_px = min(30.0, max(arc_r_px * 1.35, r_min_px + 6.0))
        axes[3].add_patch(Wedge((mge_res.x0, mge_res.y0), r_max_px, opp_deg - 40, opp_deg + 40,
                                width=r_max_px - r_min_px, facecolor="none", edgecolor="#ffd700", linestyle="--", linewidth=1.4))
    ci_col = "#ff7b72" if mge_res.ci_dipole_vetoed else "#ffd700"
    if mge_res.ci_mask[y1:y2, x1:x2].any():
        axes[3].contour(mge_res.ci_mask[y1:y2, x1:x2].astype(float), levels=[0.5], colors=[ci_col], linewidths=1.5, origin="lower", extent=extent)
    elif mge_res.ci_xy is not None:
        axes[3].add_patch(Circle(mge_res.ci_xy, 2.5, facecolor="none", edgecolor=ci_col, linewidth=1.6))
    veto_str = " [VETOED]" if mge_res.ci_dipole_vetoed else ""
    axes[3].set_title(
        f"4. Residual SNR & 180° Sector\nArc={mge_res.arc_integrated_snr:.1f} | CI={mge_res.ci_peak_snr:.1f}σ (Int={mge_res.ci_integrated_snr:.1f}){veto_str}",
        color="white", fontsize=9.0,
    )
    axes[3].set_xlabel("x [px]", color="#d0d7de", fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path
