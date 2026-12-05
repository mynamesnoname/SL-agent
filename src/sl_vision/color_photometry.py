"""RingFinder-style PSF cross-convolution color photometry and YattaLens multi-image color consistency."""
from __future__ import annotations

import math
from typing import Any
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from skimage.measure import label as sk_label

from .mge import fit_mge_fixed_geometry


def _normalize_psf(psf: np.ndarray | None) -> np.ndarray | None:
    if psf is None or psf.ndim != 2:
        return None
    p = np.asarray(psf, dtype=np.float64)
    p = np.where(np.isfinite(p), np.maximum(p, 0.0), 0.0)
    s = float(p.sum())
    if s <= 0:
        return None
    return p / s


def _subtract_elliptical_fg(
    band_bgsub: np.ndarray,
    cx: float,
    cy: float,
    q: float,
    pa_rad: float,
    exclude: np.ndarray,
) -> np.ndarray:
    """Robust elliptical radial foreground model for a NIR band using VIS geometry."""
    h, w = band_bgsub.shape
    yy, xx = np.indices((h, w))
    dx, dy = xx - cx, yy - cy
    ct, st = math.cos(pa_rad), math.sin(pa_rad)
    r_ell = np.hypot(dx * ct + dy * st, (-dx * st + dy * ct) / max(float(q), 0.25))
    max_r = min(115.0, float(min(h, w)) * 0.45)
    valid = (~exclude) & np.isfinite(band_bgsub) & (r_ell <= max_r)
    edges = np.concatenate([
        np.arange(0.0, 5.0, 0.5),
        np.arange(5.0, 14.0, 1.0),
        np.arange(14.0, 34.0, 1.5),
        np.arange(34.0, max_r + 3.0, 3.0),
    ])
    rc, iv = [], []
    for r0, r1 in zip(edges[:-1], edges[1:]):
        ring = valid & (r_ell >= r0) & (r_ell < r1)
        if int(ring.sum()) >= 3:
            pct = 50.0 if r0 < 4.0 else 40.0
            rc.append(0.5 * (r0 + r1))
            iv.append(float(np.percentile(band_bgsub[ring], pct)))
    if len(rc) < 3:
        return np.zeros_like(band_bgsub)
    rc_arr = np.asarray(rc, dtype=np.float64)
    iv_arr = np.maximum(np.asarray(iv, dtype=np.float64), 0.0)
    for i in range(1, len(iv_arr)):
        if rc_arr[i] >= 4.0:
            iv_arr[i] = min(iv_arr[i], iv_arr[i - 1] * 1.03 + 1e-6)
    model = np.interp(r_ell, rc_arr, iv_arr, left=iv_arr[0], right=0.0)
    return np.where(r_ell <= max_r, model, 0.0)


class PSFColorWorkbench:
    """Performs RingFinder exact PSF cross-convolution and optimal shared-weight matched-aperture color photometry."""

    def __init__(
        self,
        vis_bgsub: np.ndarray,
        vis_res: np.ndarray,
        vis_rms: np.ndarray,
        vis_psf: np.ndarray | None,
        nir_bgsub: dict[str, np.ndarray],
        nir_psfs: dict[str, np.ndarray],
        nir_rms: dict[str, np.ndarray],
        fg_center_xy: tuple[float, float],
        fg_q: float,
        fg_pa_rad: float,
        exclude_mask: np.ndarray,
        use_mge_foreground: bool = False,
        mge_fit_mode: str = "elliptical",
    ):
        self.shape = vis_bgsub.shape
        self.bands: dict[str, dict[str, Any]] = {}
        self.blue_excess_snr: np.ndarray | None = None
        self.blue_excess_bands: list[str] = []
        self.use_mge_foreground = bool(use_mge_foreground)

        v_psf = _normalize_psf(vis_psf)
        h, w = self.shape
        cx, cy = float(fg_center_xy[0]), float(fg_center_xy[1])
        yy, xx = np.indices((h, w))
        r = np.hypot(xx - cx, yy - cy)
        fg_core_ap = r <= 5.0
        excl = np.asarray(exclude_mask, dtype=bool).copy()
        excl[r <= 3.5] = False

        for b in ("NIR_Y", "NIR_J", "NIR_H"):
            if b not in nir_bgsub or nir_bgsub[b].shape != self.shape:
                continue
            bgsub = np.asarray(nir_bgsub[b], dtype=np.float64)
            b_psf = _normalize_psf(nir_psfs.get(b))
            b_rms = nir_rms.get(b)
            if b_rms is None or b_rms.shape != self.shape:
                med_abs = float(np.median(np.abs(bgsub - np.median(bgsub))))
                b_rms = np.full(self.shape, max(1.4826 * med_abs, 1e-6), dtype=np.float64)

            if self.use_mge_foreground:
                fg_mod = fit_mge_fixed_geometry(
                    bgsub,
                    b_rms,
                    b_psf,
                    x0=cx,
                    y0=cy,
                    q=fg_q,
                    pa_rad=fg_pa_rad,
                    fit_mode=mge_fit_mode,
                    exclude_mask=excl,
                )
            else:
                fg_mod = _subtract_elliptical_fg(bgsub, cx, cy, fg_q, fg_pa_rad, excl)
            res = bgsub - fg_mod

            if v_psf is not None and b_psf is not None:
                vis_raw_m = fftconvolve(vis_bgsub, b_psf, mode="same")
                nir_raw_m = fftconvolve(bgsub, v_psf, mode="same")
                vis_res_m = fftconvolve(vis_res, b_psf, mode="same")
                nir_res_m = fftconvolve(res, v_psf, mode="same")
                vis_eff_rms = math.sqrt(float(np.sum(b_psf ** 2))) * vis_rms
                nir_eff_rms = math.sqrt(float(np.sum(v_psf ** 2))) * b_rms
                matched = True
            else:
                # Fallback when PSF kernels are unavailable (e.g. synthetic unit tests)
                vis_raw_m = vis_bgsub
                nir_raw_m = bgsub
                vis_res_m = vis_res
                nir_res_m = res
                vis_eff_rms = vis_rms
                nir_eff_rms = b_rms
                matched = False

            w_fg = np.maximum(vis_raw_m[fg_core_ap], 0.0)
            if float(w_fg.sum()) <= 1e-10:
                w_fg = np.ones(int(fg_core_ap.sum()), dtype=np.float64)
            f_vis_fg = float(np.sum(w_fg * vis_raw_m[fg_core_ap]))
            f_nir_fg = float(np.sum(w_fg * nir_raw_m[fg_core_ap]))
            if f_vis_fg <= 0 or f_nir_fg <= 0:
                continue
            fg_ratio = f_vis_fg / f_nir_fg

            # Always compute RingFinder Blue-Excess map via exact cross-PSF-matched raw cancellation
            # (vis_raw_m - fg_ratio * nir_raw_m). Subtracting independently-fitted VIS vs NIR MGE
            # residuals creates fake blue blobs whenever wide-PSF NIR MGE absorbs a near-core red
            # companion that sharp-PSF VIS MGE leaves in its residual!
            bex_map = vis_raw_m - fg_ratio * nir_raw_m
            bex_rms = np.hypot(vis_eff_rms, fg_ratio * nir_eff_rms)
            bex_snr = bex_map / np.maximum(bex_rms, 1e-8)

            self.bands[b] = {
                "vis_res_m": vis_res_m,
                "nir_res_m": nir_res_m,
                "vis_eff_rms": vis_eff_rms,
                "nir_eff_rms": nir_eff_rms,
                "fg_ratio": fg_ratio,
                "blue_excess_map": bex_map,
                "blue_excess_snr": bex_snr,
                "psf_matched": matched,
            }

        # Build 4-band weighted RingFinder Blue-Excess SNR map (VIS vs NIR_Y / NIR_J / NIR_H)
        # Coherently propagates shared VIS noise while combining independent NIR_Y/J/H noises in quadrature!
        avail = [b for b in ("NIR_Y", "NIR_J", "NIR_H") if b in self.bands]
        self.blue_excess_bands = avail
        if len(avail) == 1:
            self.blue_excess_snr = self.bands[avail[0]]["blue_excess_snr"]
        elif len(avail) >= 2:
            baseline_leverage = {"NIR_Y": 0.75, "NIR_J": 1.00, "NIR_H": 1.25}
            raw_weights: dict[str, np.ndarray] = {}
            for b in avail:
                nd = self.bands[b]
                nir_var = np.maximum((nd["fg_ratio"] * nd["nir_eff_rms"]) ** 2, 1e-12)
                raw_weights[b] = baseline_leverage.get(b, 1.0) / nir_var

            # Soft single-band outlier / hot-pixel guard when all 3 NIR bands are available
            if len(avail) == 3:
                snr_stack = np.stack([self.bands[b]["blue_excess_snr"] for b in avail], axis=0)
                med_snr = np.median(snr_stack, axis=0)
                mad_snr = np.maximum(1.4826 * np.median(np.abs(snr_stack - med_snr), axis=0), 1.0)
                for idx_b, b in enumerate(avail):
                    dev = np.abs(snr_stack[idx_b] - med_snr) / mad_snr
                    # Down-weight pixels where a single NIR band deviates by > 3.5σ from the other two
                    guard = np.where(dev > 3.5, 1.0 / (1.0 + (dev - 3.5) ** 2), 1.0)
                    raw_weights[b] = raw_weights[b] * guard

            w_sum = np.zeros(self.shape, dtype=np.float64)
            for b in avail:
                w_sum += raw_weights[b]
            w_sum = np.maximum(w_sum, 1e-12)

            d_comb = np.zeros(self.shape, dtype=np.float64)
            vis_sig_coh = np.zeros(self.shape, dtype=np.float64)
            nir_var_quad = np.zeros(self.shape, dtype=np.float64)
            for b in avail:
                nd = self.bands[b]
                wn = raw_weights[b] / w_sum
                d_comb += wn * nd["blue_excess_map"]
                vis_sig_coh += wn * nd["vis_eff_rms"]
                nir_var_quad += (wn * nd["fg_ratio"] * nd["nir_eff_rms"]) ** 2

            sig_comb = np.sqrt(np.maximum(vis_sig_coh ** 2 + nir_var_quad, 1e-16))
            self.blue_excess_snr = d_comb / sig_comb

    def measure_mask_colors(self, mask: np.ndarray, fg_core_mask: np.ndarray | None = None) -> dict[str, Any]:
        """Measure PSF-matched optimal shared-weight Δ(VIS - X) colors in mag relative to FG."""
        if not self.bands or not mask.any():
            return {}
        ap = ndi.binary_dilation(mask, iterations=1)
        if fg_core_mask is not None and fg_core_mask.shape == self.shape:
            ap_clean = ap & (~fg_core_mask)
            if ap_clean.any():
                ap = ap_clean

        out: dict[str, Any] = {}
        any_limit = False
        for b, key in (("NIR_Y", "dmag_vis_y"), ("NIR_J", "dmag_vis_j"), ("NIR_H", "dmag_vis_h")):
            if b not in self.bands:
                continue
            nd = self.bands[b]
            w_ap = np.maximum(nd["vis_res_m"][ap], 0.0)
            if float(w_ap.sum()) <= 1e-10:
                w_ap = np.ones(int(ap.sum()), dtype=np.float64)
            f_v = float(np.sum(w_ap * nd["vis_res_m"][ap]))
            f_n = float(np.sum(w_ap * nd["nir_res_m"][ap]))
            sig_n = math.sqrt(float(np.sum((w_ap * nd["nir_eff_rms"][ap]) ** 2)))
            is_limit = False
            if f_v <= 0:
                dmag = 0.0
            elif f_n < 2.0 * sig_n:
                is_limit = True
                any_limit = True
                ratio = f_v / max(2.0 * sig_n, 1e-8)
                dmag = -2.5 * math.log10(max(ratio / max(nd["fg_ratio"], 1e-8), 1e-4))
            else:
                ratio = f_v / f_n
                dmag = -2.5 * math.log10(max(ratio / max(nd["fg_ratio"], 1e-8), 1e-4))
            out[key] = round(float(dmag), 3)
            out[f"{key}_limit"] = is_limit
        out["nir_upper_limit"] = any_limit
        return out


def classify_color_consistency(det_metrics_map: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Apply YattaLens multi-image color consistency with FG-color exclusion and upper-limit awareness."""
    # Extract color vectors per detection
    vecs: dict[str, np.ndarray] = {}
    d_fgs: dict[str, float] = {}
    dh_vals: dict[str, float] = {}
    limits: dict[str, bool] = {}

    for rid, m in det_metrics_map.items():
        vals = [m[k] for k in ("dmag_vis_y", "dmag_vis_j", "dmag_vis_h") if k in m and m[k] is not None]
        if not vals:
            continue
        vec = np.asarray(vals, dtype=np.float64)
        vecs[rid] = vec
        d_fgs[rid] = float(np.linalg.norm(vec))
        dh_vals[rid] = float(m.get("dmag_vis_h", vec[-1]))
        limits[rid] = bool(m.get("nir_upper_limit", False))

    if not vecs:
        return {}

    # Fix 1: Select Primary Arc among inner candidates EXCLUDING foreground-colored companions.
    # Supports both standard blue star-forming sources (dmag_vis_h <= -0.35) AND high-z / dusty
    # red-source strong lenses (dmag_vis_h >= +0.35 and d_fg > 0.45, significantly REDDER than FG).
    inner_ids = [rid for rid in vecs if not det_metrics_map[rid].get("outside_lens_radius_flag", False)]
    blue_inner = [rid for rid in inner_ids if dh_vals[rid] <= -0.35]
    red_inner = [rid for rid in inner_ids if dh_vals[rid] >= 0.35 and d_fgs[rid] > 0.45]

    def _has_consistent_pair(cands: list[str]) -> bool:
        for i in range(len(cands)):
            for j in range(i + 1, len(cands)):
                vi, vj = vecs[cands[i]], vecs[cands[j]]
                if len(vi) == len(vj) and float(np.linalg.norm(vi - vj)) <= 0.65:
                    return True
        return False

    def _primary_score(rid: str) -> tuple[float, float]:
        m = det_metrics_map[rid]
        on_fg_bonus = 1.0 if m.get("arc_center_on_fg") is True else 0.0
        pers = float(m.get("topo_persistence_snr", m.get("peak_snr", 0.0)))
        col_contrast = min(abs(dh_vals[rid]), 2.0)
        return (on_fg_bonus, pers * (0.6 + 0.4 * col_contrast))

    primary_id = None
    primary_regime = "neutral"
    blue_has_strong_pair = _has_consistent_pair(blue_inner) and any(
        det_metrics_map[r].get("radius_arcsec", 9.9) <= 3.0 or det_metrics_map[r].get("arc_center_on_fg") is True
        for r in blue_inner
    )
    red_has_inner_pair = _has_consistent_pair([r for r in red_inner if det_metrics_map[r].get("radius_arcsec", 9.9) <= 2.5])

    if blue_inner and (blue_has_strong_pair or not red_has_inner_pair):
        primary_id = max(blue_inner, key=_primary_score)
        primary_regime = "blue"
    elif red_inner:
        primary_id = max(red_inner, key=_primary_score)
        primary_regime = "red"

    p_vec = vecs[primary_id] if primary_id is not None else None
    results: dict[str, dict[str, Any]] = {}

    for rid, vec in vecs.items():
        m = det_metrics_map[rid]
        d_fg = d_fgs[rid]
        dh = dh_vals[rid]
        is_lim = limits[rid]
        d_arc = float(np.linalg.norm(vec - p_vec)) if (p_vec is not None and len(p_vec) == len(vec)) else None

        if m.get("outside_lens_radius_flag", False):
            verdict = "OUTER_GAL"
        elif rid == primary_id:
            verdict = "PRIMARY_ARC"
        elif d_fg <= 0.45 and abs(dh) < 0.35:
            # Ultra-near-core bright VIS arcs (r <= 0.80", peak_snr >= 10) sit inside the wide NIR PSF
            # (FWHM ~ 4.5 px) of the bright foreground galaxy, so NIR leakage artificially shrinks d_fg.
            # Label as NEAR_CORE_BLENDED instead of FG_COLOR_COMP so VIS MGE morphology decides!
            rad_arcsec = float(m.get("radius_arcsec", 9.9) or 9.9)
            pk_snr = float(m.get("peak_snr", 0.0) or 0.0)
            if rad_arcsec <= 0.80 and pk_snr >= 10.0:
                verdict = "NEAR_CORE_BLENDED"
            else:
                verdict = "FG_COLOR_COMP"
        elif primary_regime == "red" and dh >= 0.35 and d_fg > 0.45:
            if d_arc is not None and d_arc <= 0.65:
                verdict = "MATCH_ARC"
            else:
                verdict = "RED_OTHER"
        elif dh <= -0.35:
            # Fix 2: If a faint blue counter-image hits 2σ NIR upper limit (even bluer than primary),
            # do not falsely flag it as MISMATCH_BG; treat it as consistent blue multi-image!
            if primary_id is None or (primary_regime == "blue" and ((d_arc is not None and d_arc <= 0.65) or is_lim)):
                verdict = "MATCH_ARC"
            else:
                verdict = "BLUE_OTHER"
        elif dh >= 0.35 and d_fg > 0.45:
            verdict = "RED_OTHER"
        else:
            verdict = "MISMATCH_BG"

        results[rid] = {
            "color_dist_to_fg": round(d_fg, 2),
            "color_dist_to_primary_arc": round(d_arc, 2) if d_arc is not None else None,
            "color_verdict": verdict,
            "primary_arc_id": primary_id,
            "source_color_regime": primary_regime,
        }
    return results


def _ellipse_radius_map(
    yy: np.ndarray,
    xx: np.ndarray,
    cx: float,
    cy: float,
    q: float,
    pa_deg: float,
) -> np.ndarray:
    rad = math.radians(pa_deg)
    ct, st = math.cos(rad), math.sin(rad)
    dx = xx - cx
    dy = yy - cy
    xr = dx * ct + dy * st
    yr = -dx * st + dy * ct
    return np.hypot(xr, yr / max(float(q), 0.25))


def trace_color_ellipses(
    blue_excess_snr: np.ndarray,
    residual_snr: np.ndarray,
    fg_center_xy: tuple[float, float],
    fg_core_mask: np.ndarray,
    seed_masks: list[tuple[str, np.ndarray]],
    *,
    pixel_scale_arcsec: float = 0.10,
    max_radius_arcsec: float = 3.0,
    min_blue_excess: float = 1.6,
    min_res_snr: float = 1.0,
    max_trajectories: int = 2,
) -> dict[str, Any]:
    """Replicate detectors.py geometric_path_search in RingFinder Color Space (blue_excess_snr + VIS residual).

    Fits circular/elliptical trajectories around FG through blue seeds (with center-based fallback when
    seeds are absent or weak), bridges broken arc segments along the trajectory corridor, and recovers
    missed faint arcs or Einstein-cross components while skipping foreground-colored companions.
    """
    h, w = blue_excess_snr.shape
    cx, cy = float(fg_center_xy[0]), float(fg_center_xy[1])
    yy, xx = np.indices((h, w))
    core = np.asarray(fg_core_mask, dtype=bool)
    res_clean = np.where(core, 0.0, residual_snr)
    res_smooth = np.where(core, 0.0, ndi.gaussian_filter(res_clean, sigma=0.7))

    px_scale = max(float(pixel_scale_arcsec), 1e-4)
    r_max_px = float(max_radius_arcsec) / px_scale
    r_min_px = 5.0

    geometries: list[tuple[float, float, float, float]] = [(cx, cy, 1.0, 0.0)]
    for ox in (-2.0, 0.0, 2.0):
        for oy in (-2.0, 0.0, 2.0):
            if ox != 0 or oy != 0:
                geometries.append((cx + ox, cy + oy, 1.0, 0.0))
    for q in (0.65, 0.75, 0.85, 0.93):
        for pa in (0.0, 22.5, 45.0, 67.5, 90.0, 112.5, 135.0, 157.5):
            geometries.append((cx, cy, q, pa))

    def _eval_corridor(
        gx: float, gy: float, q: float, pa: float, r_med: float, hw: float
    ) -> tuple[float, float] | None:
        r_map = _ellipse_radius_map(yy, xx, gx, gy, q, pa)
        on_path = (np.abs(r_map - r_med) <= hw) & (~core)
        off_path = (np.abs(r_map - r_med) > hw + 1.5) & (np.abs(r_map - r_med) <= hw + 5.5) & (~core)
        if int(on_path.sum()) < 20 or int(off_path.sum()) < 20:
            return None
        contrast = float(np.percentile(blue_excess_snr[on_path], 75) - np.median(blue_excess_snr[off_path]))
        py, px_i = np.where(on_path)
        ang = np.floor(((np.degrees(np.arctan2(py - gy, px_i - gx)) + 360.0) % 360.0) / 15.0).astype(int) % 24
        hits = 0
        for b_idx in range(24):
            bm = ang == b_idx
            if bm.any() and float(np.max(blue_excess_snr[py[bm], px_i[bm]])) >= 2.0:
                hits += 1
        return contrast, hits / 24.0

    proposals: list[tuple[float, str, float, float, float, float, float, float, float, float]] = []
    valid_seeds: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for sname, smask in seed_masks:
        ys, xs = np.where(smask)
        if len(xs) >= 4:
            valid_seeds.append((sname, ys.astype(float), xs.astype(float), smask))

    seed_sets: list[tuple[str, np.ndarray, np.ndarray]] = [(s[0], s[1], s[2]) for s in valid_seeds]
    if len(valid_seeds) >= 2:
        seed_sets.append((
            "ALL_BLUE",
            np.concatenate([s[1] for s in valid_seeds]),
            np.concatenate([s[2] for s in valid_seeds]),
        ))

    for sname, sy, sx in seed_sets:
        best_for_seed = None
        for gx, gy, q, pa in geometries:
            sr = _ellipse_radius_map(sy, sx, gx, gy, q, pa)
            r_med = float(np.median(sr))
            if not (r_min_px <= r_med <= r_max_px):
                continue
            scatter = float(1.4826 * np.median(np.abs(sr - r_med)))
            hw = float(np.clip(max(2.5, scatter * 1.25), 2.5, 4.5))
            ev = _eval_corridor(gx, gy, q, pa, r_med, hw)
            if ev is None:
                continue
            contrast, frac = ev
            score = contrast * (0.4 + frac) - 0.35 * (scatter / 2.5)
            if best_for_seed is None or score > best_for_seed[0]:
                best_for_seed = (score, sname, gx, gy, q, pa, r_med, hw, contrast, frac)
        if best_for_seed is not None:
            proposals.append(best_for_seed)

    # Center-based fallback sweep (recovers low-SB rings like A_102044187 even with 0 initial inner seeds)
    if not proposals or max(p[8] for p in proposals) < 2.0:
        best_fb = None
        for q in (0.75, 0.85, 0.93, 1.0):
            pas = (0.0,) if q >= 0.999 else (0.0, 30.0, 60.0, 90.0, 120.0, 150.0)
            for pa in pas:
                for r_med in range(8, max(10, int(r_max_px) - 2), 2):
                    ev = _eval_corridor(cx, cy, q, pa, float(r_med), 3.0)
                    if ev is None:
                        continue
                    contrast, frac = ev
                    if contrast < 1.8 or frac < 0.35:
                        continue
                    score = contrast * (0.3 + frac)
                    if best_fb is None or score > best_fb[0]:
                        best_fb = (score, "center_fallback", cx, cy, q, pa, float(r_med), 3.0, contrast, frac)
        if best_fb is not None:
            proposals.append(best_fb)

    proposals.sort(key=lambda item: item[0], reverse=True)
    chosen = []
    for p in proposals:
        if len(chosen) >= max_trajectories:
            break
        if any(abs(p[6] - c[6]) < 4.5 for c in chosen):
            continue
        if p[8] < 1.2:
            continue
        chosen.append(p)

    if not chosen:
        return {"trajectories": [], "recovered_masks": [], "route_mask": np.zeros((h, w), dtype=bool)}

    combined_route = np.zeros((h, w), dtype=bool)
    recovered_support = np.zeros((h, w), dtype=bool)
    traj_summaries: list[dict[str, Any]] = []
    for p in chosen:
        _, sname, gx, gy, q, pa, r_med, hw, contrast, frac = p
        r_map = _ellipse_radius_map(yy, xx, gx, gy, q, pa)
        route = (np.abs(r_map - r_med) <= hw) & (~core)
        combined_route |= route
        sup = route & (
            ((blue_excess_snr >= min_blue_excess) & (res_smooth >= min_res_snr))
            | ((blue_excess_snr >= min_blue_excess + 1.0) & (res_smooth >= max(0.45, min_res_snr * 0.5)))
            | (res_smooth >= max(2.2, min_res_snr + 1.2))
        )
        recovered_support |= sup
        traj_summaries.append({
            "seed": sname,
            "center_xy": [round(gx, 1), round(gy, 1)],
            "radius_arcsec": round(r_med * px_scale, 2),
            "axis_ratio_q": round(q, 2),
            "pa_deg": round(pa, 1),
            "half_width_arcsec": round(hw * px_scale, 2),
            "blue_contrast": round(contrast, 2),
            "azimuth_coverage": round(frac, 2),
        })

    known_blue = np.zeros((h, w), dtype=bool)
    for _, _, _, sm in valid_seeds:
        known_blue |= sm
    merged_field = known_blue | recovered_support
    merged_closed = ndi.binary_closing(merged_field, structure=np.ones((3, 3))) & (combined_route | known_blue)
    lab = sk_label(merged_closed, connectivity=2)
    recovered_masks: list[np.ndarray] = []
    for lbl in range(1, int(lab.max()) + 1):
        rm = lab == lbl
        if int(rm.sum()) < 6:
            continue
        if not (rm & known_blue).any():
            if float(np.max(blue_excess_snr[rm])) < 2.3 or float(np.max(res_smooth[rm])) < 1.5:
                continue
        recovered_masks.append(rm)

    return {
        "trajectories": traj_summaries,
        "recovered_masks": recovered_masks,
        "route_mask": combined_route,
    }
