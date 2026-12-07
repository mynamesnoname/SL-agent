"""Deterministic astronomical tools for foreground subtraction, arc/multi-image extraction, and photometry."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any
import numpy as np
import sep
from scipy import ndimage as ndi
from skimage.segmentation import watershed

from .arc_geometry import analyze_arc_center, analyze_ellipse_interloper, measure_curved_geometry
from .color_photometry import PSFColorWorkbench, classify_color_consistency, trace_color_ellipses
from .io_utils import LoadedSample, load_rgb_array, robust_rms
from .lens_hypothesis import estimate_fg_reff_px, evaluate_lens_hypothesis
from .mge import MGEResult, run_mge_subtraction
from .nn_preselector import MLP16PixelPreselector
from .topo_peaks import extract_topo_basins

ALLOWED_KINDS = ("arc", "counter_image", "einstein_cross_component", "other_lensed_image")


@dataclass
class Detection:
    id: str
    kind: str
    mask: np.ndarray  # bool (H, W)
    metrics: dict[str, Any] = field(default_factory=dict)
    notes: str = ""


class LensToolbox:
    """Stateful deterministic workbench operated by the LLM vision agent."""

    def __init__(
        self,
        sample: LoadedSample,
        psf_fwhm_px: float = 2.0,
        angular_radius_threshold_arcsec: float = 3.0,
        init_seed_max_radius_arcsec: float = 3.0,
        core_mask_radius_arcsec: float = 0.45,
        core_mask_mode: str = "gaussian_3sigma",
        core_mask_n_sigma: float = 3.0,
    ):
        self.sample = sample
        self.data = sample.data
        self.rms = sample.rms
        self.shape = self.data.shape
        self.psf_fwhm_px = float(psf_fwhm_px)
        self.pixel_scale_arcsec = float(getattr(sample, "pixel_scale_arcsec", 0.10))
        self.angular_radius_threshold_arcsec = float(angular_radius_threshold_arcsec)
        self.init_seed_max_radius_arcsec = max(0.5, float(init_seed_max_radius_arcsec))
        self.core_mask_radius_arcsec = max(0.0, float(core_mask_radius_arcsec))
        self.core_mask_mode = str(core_mask_mode)
        self.core_mask_n_sigma = max(0.0, float(core_mask_n_sigma))

        self.background_map = np.zeros(self.shape, dtype=np.float64)
        self.bg_sub = self.data.copy()
        self.raw_snr = np.zeros(self.shape, dtype=np.float64)

        self.fg_center_xy: tuple[float, float] = (self.shape[1] / 2.0, self.shape[0] / 2.0)
        self.fg_mask = np.zeros(self.shape, dtype=bool)
        self.fg_core_mask = np.zeros(self.shape, dtype=bool)
        self.fg_core_params: dict[str, Any] = {}
        self.fg_model = np.zeros(self.shape, dtype=np.float64)
        self.fg_params: dict[str, Any] = {}
        self.residual = self.data.copy()
        self.residual_snr = np.zeros(self.shape, dtype=np.float64)
        self.exclude_boxes: list[list[int]] = []
        self.last_mge_result: MGEResult | None = None

        self.detections: dict[str, Detection] = {}
        self._next_id = 1
        self._sep_seg = np.zeros(self.shape, dtype=np.int32)
        self._sep_objects = None
        self.nn_prob_map: np.ndarray | None = None
        self.nn_preselector_used: bool = False
        self.color_workbench: PSFColorWorkbench | None = None
        self.blue_excess_snr: np.ndarray | None = None
        self._nir_bg_sub: dict[str, np.ndarray] = {}
        yy_b, xx_b = np.indices(self.shape)
        sky_b = np.hypot(xx_b - self.shape[1] / 2.0, yy_b - self.shape[0] / 2.0) > 80.0
        for bname, arr in (sample.extra_bands or {}).items():
            if arr.shape == self.shape:
                bg_b = float(np.median(arr[sky_b])) if sky_b.any() else float(np.median(arr))
                self._nir_bg_sub[bname] = arr - bg_b
        self._rgb_aligned: np.ndarray | None = None
        if sample.rgb_paths:
            try:
                rgb = load_rgb_array(sample.rgb_paths[0])
                if rgb.shape[:2] == self.shape:
                    self._rgb_aligned = np.flipud(rgb)
            except Exception:
                self._rgb_aligned = None

    def _alloc_id(self) -> str:
        rid = f"R{self._next_id}"
        self._next_id += 1
        return rid

    def _estimate_background(self) -> None:
        bw = min(64, max(16, self.shape[1] // 4))
        bh = min(64, max(16, self.shape[0] // 4))
        bkg = sep.Background(np.ascontiguousarray(self.data, dtype=np.float64), bw=bw, bh=bh, fw=3, fh=3)
        self.background_map = bkg.back()
        self.bg_sub = self.data - self.background_map
        self.raw_snr = self.bg_sub / np.maximum(self.rms, 1e-8)

    def _centrosymmetric_mask(self, seg_mask: np.ndarray, cx: float, cy: float) -> np.ndarray:
        """Keep central 3px core plus 180-degree symmetric pixels so one-sided arcs are not absorbed."""
        h, w = seg_mask.shape
        yy, xx = np.indices((h, w))
        ry = np.rint(2.0 * cy - yy).astype(int)
        rx = np.rint(2.0 * cx - xx).astype(int)
        inside = (ry >= 0) & (ry < h) & (rx >= 0) & (rx < w)
        reflected = np.zeros_like(seg_mask)
        reflected[inside] = seg_mask[ry[inside], rx[inside]]
        core = np.hypot(xx - cx, yy - cy) <= 3.5
        return seg_mask & (reflected | core)

    def _fit_elliptical_foreground(
        self,
        cx: float,
        cy: float,
        q: float,
        pa_rad: float,
        exclude_mask: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Fit a smooth elliptical radial profile (median per elliptical annulus) with 180-deg robustness."""
        h, w = self.shape
        yy, xx = np.indices((h, w))
        dx = xx - cx
        dy = yy - cy
        cos_t, sin_t = math.cos(pa_rad), math.sin(pa_rad)
        x_rot = dx * cos_t + dy * sin_t
        y_rot = -dx * sin_t + dy * cos_t
        q_clamped = float(np.clip(q, 0.25, 1.0))
        r_ell = np.hypot(x_rot, y_rot / q_clamped)

        # Sub-pixel peak centroid refinement within 3px of (cx, cy) to eliminate core dipole residuals
        core_win = (np.hypot(xx - cx, yy - cy) <= 3.5) & (~exclude_mask) & np.isfinite(self.bg_sub)
        if int(core_win.sum()) >= 5:
            w_core = np.maximum(self.bg_sub[core_win], 0.0)
            if w_core.sum() > 0:
                cx = float(np.average(xx[core_win], weights=w_core))
                cy = float(np.average(yy[core_win], weights=w_core))
                dx = xx - cx
                dy = yy - cy
                x_rot = dx * cos_t + dy * sin_t
                y_rot = -dx * sin_t + dy * cos_t
                r_ell = np.hypot(x_rot, y_rot / q_clamped)

        max_r = min(115.0, float(min(h, w)) * 0.45)
        fit_valid = (~exclude_mask) & np.isfinite(self.bg_sub) & (r_ell <= max_r)

        # Radial bins: very fine (0.5px) in core to suppress dipole/PSF residual, wider in wings
        edges = np.concatenate([
            np.arange(0.0, 5.0, 0.5),
            np.arange(5.0, 14.0, 1.0),
            np.arange(14.0, 34.0, 1.5),
            np.arange(34.0, max_r + 3.0, 3.0),
        ])
        r_centers = []
        intensities = []
        for r0, r1 in zip(edges[:-1], edges[1:]):
            ring = fit_valid & (r_ell >= r0) & (r_ell < r1)
            if int(ring.sum()) >= 3:
                vals = self.bg_sub[ring]
                # Use median in core for clean subtraction; 40th percentile outside core to avoid arc bias
                pct = 50.0 if r0 < 4.0 else 40.0
                r_centers.append(0.5 * (r0 + r1))
                intensities.append(float(np.percentile(vals, pct)))

        if len(r_centers) < 3:
            model = np.zeros(self.shape, dtype=np.float64)
            return model, {"method": "empty_fallback", "q": q_clamped, "pa_deg": math.degrees(pa_rad)}

        rc = np.asarray(r_centers, dtype=np.float64)
        iv = np.asarray(intensities, dtype=np.float64)
        # Enforce non-negative outer wing & smooth monotonic decay beyond core
        iv = np.maximum(iv, 0.0)
        for i in range(1, len(iv)):
            if rc[i] >= 4.0:
                iv[i] = min(iv[i], iv[i - 1] * 1.03 + 1e-6)

        model = np.interp(r_ell, rc, iv, left=iv[0], right=0.0)
        # Smooth outer wings only; preserve sharp PSF core profile to avoid core over/under-subtraction
        smooth_model = ndi.gaussian_filter(model, sigma=0.7)
        core_blend = np.clip((r_ell - 2.5) / 3.0, 0.0, 1.0)
        model = (1.0 - core_blend) * model + core_blend * smooth_model
        model = np.where(r_ell <= max_r, model, 0.0)
        return model, {
            "method": "elliptical_subpixel_robust_radial",
            "center_xy": [round(cx, 2), round(cy, 2)],
            "axis_ratio_q": round(q_clamped, 3),
            "pa_deg": round(math.degrees(pa_rad), 1),
            "bins_used": len(r_centers),
        }

    def auto_init(
        self,
        init_snr_thresh: float = 2.8,
        max_init_candidates: int = 8,
        use_nn_preselector: bool = False,
        nn_prob_thresh: float | None = None,
        use_topo_peaks: bool = False,
        use_color_ellipse: bool = False,
        fg_center_hint: tuple[float, float] | None = None,
    ) -> dict[str, Any]:
        """Run initial SEP source extraction, foreground subtraction, and candidate seeding."""
        self._estimate_background()
        h, w = self.shape
        cx_img, cy_img = w / 2.0, h / 2.0
        target_x, target_y = (
            (float(np.clip(fg_center_hint[0], 5.0, w - 6.0)), float(np.clip(fg_center_hint[1], 5.0, h - 6.0)))
            if fg_center_hint is not None
            else (cx_img, cy_img)
        )

        sep.set_extract_pixstack(200000)
        objects, seg = sep.extract(
            np.ascontiguousarray(self.bg_sub, dtype=np.float64),
            thresh=2.0,
            err=np.ascontiguousarray(self.rms, dtype=np.float64),
            minarea=5,
            deblend_nthresh=32,
            deblend_cont=0.005,
            segmentation_map=True,
        )
        self._sep_objects = objects
        self._sep_seg = seg

        # Pick foreground galaxy around fg_center_hint (or image center if no hint)
        best_idx = None
        if len(objects) > 0:
            dists = np.hypot(objects["x"] - target_x, objects["y"] - target_y)
            search_r = 22.0 if fg_center_hint is not None else 35.0
            near = np.where(dists <= search_r)[0]
            if len(near) > 0:
                dist_pen = 0.25 if fg_center_hint is not None else 0.18
                scores = np.log1p(np.maximum(objects["flux"][near], 0.0)) - dist_pen * dists[near]
                best_idx = int(near[int(np.argmax(scores))])
            elif fg_center_hint is None:
                best_idx = int(np.argmin(dists))

        if best_idx is not None:
            obj = objects[best_idx]
            cx, cy = float(obj["x"]), float(obj["y"])
            a = max(float(obj["a"]), 1.0)
            b = max(float(obj["b"]), 0.5)
            q = float(np.clip(b / a, 0.25, 1.0))
            pa = float(obj["theta"])
            raw_fg_mask = seg == (best_idx + 1)
            self.fg_mask = self._centrosymmetric_mask(raw_fg_mask, cx, cy)
            # Exclude all other SEP objects from foreground fit
            exclude = (seg > 0) & (seg != (best_idx + 1))
            exclude = ndi.binary_dilation(exclude, iterations=2)
        else:
            cx, cy, q, pa = target_x, target_y, 0.85, 0.0
            yy, xx = np.indices(self.shape)
            self.fg_mask = np.hypot(xx - cx, yy - cy) <= 8.0
            exclude = np.zeros(self.shape, dtype=bool)

        self.fg_center_xy = (cx, cy)
        self.fg_model, self.fg_params = self._fit_elliptical_foreground(cx, cy, q, pa, exclude)
        self.residual = self.bg_sub - self.fg_model
        self.residual_snr = self.residual / np.maximum(self.rms, 1e-8)

        # Tighten fg_mask to core galaxy body (SNR >= 5.0, max radius 20px) so compact Einstein rings
        # around r=10-18px are not swallowed into the foreground contour.
        model_snr = self.fg_model / np.maximum(self.rms, 1e-8)
        yy, xx = np.indices(self.shape)
        r_from_fg = np.hypot(xx - cx, yy - cy)
        self.fg_mask = (model_snr >= 5.0) & (r_from_fg <= 20.0)
        if int(self.fg_mask.sum()) < 25:
            self.fg_mask = (model_snr >= 2.5) & (r_from_fg <= 14.0)
        if not self.fg_mask.any():
            self.fg_mask = r_from_fg <= 6.0
        self._update_fg_core_mask()

        # Initial candidate extraction: keep automatic iter_0 seeding inside the high-confidence inner core zone
        # (init_seed_max_radius_arcsec, default 3.0") so unverified 3"-6" field sources do not clutter iter_0.
        # Outer group-scale arcs (3"-5.5") remain fully visible in Panels 1-4 and uncapped for Agent tools.
        init_max_r_arcsec = (
            self.init_seed_max_radius_arcsec
            if self.angular_radius_threshold_arcsec <= 0
            else min(self.init_seed_max_radius_arcsec, self.angular_radius_threshold_arcsec)
        )
        init_max_r_px = init_max_r_arcsec / max(self.pixel_scale_arcsec, 1e-4)

        self.detections.clear()
        self._next_id = 1
        if use_nn_preselector:
            self._seed_nn_candidates(
                exclude_mask=exclude,
                prob_thresh=nn_prob_thresh,
                max_candidates=max_init_candidates,
                max_radius_px=init_max_r_px,
            )
            if use_topo_peaks:
                self._augment_with_topo_peaks(max_extra=3, max_radius_px=init_max_r_px)
            if not self.detections:
                self._seed_initial_candidates(
                    snr_thresh=init_snr_thresh,
                    max_candidates=max_init_candidates,
                    max_radius_px=init_max_r_px,
                )
        elif use_topo_peaks:
            self._augment_with_topo_peaks(max_extra=max_init_candidates, max_radius_px=init_max_r_px)
            if not self.detections:
                self._seed_initial_candidates(
                    snr_thresh=init_snr_thresh,
                    max_candidates=max_init_candidates,
                    max_radius_px=init_max_r_px,
                )
        else:
            self._seed_initial_candidates(
                snr_thresh=init_snr_thresh,
                max_candidates=max_init_candidates,
                max_radius_px=init_max_r_px,
            )
        self._refresh_color_workbench(exclude_mask=exclude)
        for det in self.detections.values():
            pers = det.metrics.get("topo_persistence_snr")
            det.metrics = self._measure_mask(det.mask)
            if pers is not None:
                det.metrics["topo_persistence_snr"] = pers
        self._refresh_color_consistency()
        if use_color_ellipse and self.blue_excess_snr is not None:
            self.trace_color_ellipse(max_radius_arcsec=init_max_r_arcsec)
        return self.summary()

    def trace_color_ellipse(
        self,
        min_blue_excess: float = 1.6,
        min_res_snr: float = 1.0,
        max_trajectories: int = 2,
        max_radius_arcsec: float | None = None,
    ) -> dict[str, Any]:
        """Trace elliptical trajectories in RingFinder color space to bridge broken arcs & recover missed images."""
        if self.blue_excess_snr is None:
            return {"status": "skipped", "message": "No multi-band RingFinder blue-excess map available."}
        self._refresh_color_consistency()
        eff_max_r = (
            float(max_radius_arcsec)
            if max_radius_arcsec is not None
            else (
                self.angular_radius_threshold_arcsec
                if self.angular_radius_threshold_arcsec > 0
                else 6.0
            )
        )
        seed_masks = [
            (rid, det.mask)
            for rid, det in self.detections.items()
            if (not det.metrics.get("outside_lens_radius_flag"))
            and det.metrics.get("color_verdict") != "FG_COLOR_COMP"
            and float(det.metrics.get("radius_arcsec", 0.0)) <= eff_max_r
        ]
        res = trace_color_ellipses(
            blue_excess_snr=self.blue_excess_snr,
            residual_snr=self.residual_snr,
            fg_center_xy=self.fg_center_xy,
            fg_core_mask=self.fg_core_mask,
            seed_masks=seed_masks,
            pixel_scale_arcsec=self.pixel_scale_arcsec,
            max_radius_arcsec=eff_max_r,
            min_blue_excess=float(min_blue_excess),
            min_res_snr=float(min_res_snr),
            max_trajectories=int(max_trajectories),
        )
        recovered = res["recovered_masks"]
        if not recovered:
            return {"status": "empty", "trajectories": res["trajectories"], "updated": []}

        # Replace inner blue detections overlapped by bridged/recovered regions; preserve outer/non-overlapped detections
        seed_id_set = {rid for rid, _ in seed_masks}
        to_remove: set[str] = set()
        for rm in recovered:
            for rid in seed_id_set:
                if rid in self.detections and bool((self.detections[rid].mask & rm).any()):
                    to_remove.add(rid)
        for rid in to_remove:
            del self.detections[rid]

        updated: list[dict[str, Any]] = []
        for rm in recovered:
            metrics = self._measure_mask(rm)
            is_arc = (
                metrics["axis_ratio"] >= 1.55
                and (metrics["tangential_alignment"] >= 0.45 or metrics["angular_span_deg"] >= 35.0)
                and metrics.get("concavity_toward_fg") is not False
            )
            kind = "arc" if is_arc else "counter_image"
            rid = self._alloc_id()
            self.detections[rid] = Detection(id=rid, kind=kind, mask=rm, metrics=metrics, notes="color_ellipse_trace")
            updated.append({"id": rid, "kind": kind, "pixels": metrics["pixels"], "radius_arcsec": metrics["radius_arcsec"]})

        self._refresh_color_consistency()
        return {"status": "ok", "trajectories": res["trajectories"], "removed": sorted(to_remove), "updated": updated}

    def _refresh_color_workbench(self, exclude_mask: np.ndarray | None = None) -> None:
        """Build RingFinder PSF cross-convolution color workbench for all available NIR bands."""
        if not self._nir_bg_sub:
            self.color_workbench = None
            self.blue_excess_snr = None
            return
        excl = np.zeros(self.shape, dtype=bool) if exclude_mask is None else np.asarray(exclude_mask, dtype=bool).copy()
        for det in self.detections.values():
            excl |= ndi.binary_dilation(det.mask, iterations=2)
        q = float(self.fg_params.get("axis_ratio_q", 0.85))
        pa_rad = math.radians(float(self.fg_params.get("pa_deg", 0.0)))
        use_mge = self.last_mge_result is not None and str(self.fg_params.get("method", "")).startswith("mge_")
        mge_fit_mode = self.last_mge_result.fit_mode if (use_mge and self.last_mge_result is not None) else "elliptical"
        self.color_workbench = PSFColorWorkbench(
            vis_bgsub=self.bg_sub,
            vis_res=self.residual,
            vis_rms=self.rms,
            vis_psf=self.sample.psf,
            nir_bgsub=self._nir_bg_sub,
            nir_psfs=getattr(self.sample, "extra_psfs", {}) or {},
            nir_rms=getattr(self.sample, "extra_rms", {}) or {},
            fg_center_xy=self.fg_center_xy,
            fg_q=q,
            fg_pa_rad=pa_rad,
            exclude_mask=excl,
            use_mge_foreground=use_mge,
            mge_fit_mode=mge_fit_mode,
        )
        self.blue_excess_snr = self.color_workbench.blue_excess_snr

    def _refresh_color_consistency(self) -> None:
        """Update YattaLens multi-image color consistency verdicts across all current detections."""
        if not self.detections:
            return
        verdicts = classify_color_consistency({rid: d.metrics for rid, d in self.detections.items()})
        for rid, cv in verdicts.items():
            if rid in self.detections:
                self.detections[rid].metrics.update(cv)

    def _fit_2d_gaussian_core(self, cx: float, cy: float, win_r: float = 6.0) -> dict[str, float] | None:
        """Fit a robust 2D elliptical Gaussian to the raw VIS foreground nucleus."""
        from scipy.optimize import least_squares

        h, w = self.shape
        ix, iy = int(round(cx)), int(round(cy))
        r_int = int(math.ceil(win_r)) + 1
        x0, x1 = max(0, ix - r_int), min(w, ix + r_int + 1)
        y0, y1 = max(0, iy - r_int), min(h, iy + r_int + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        in_win = (np.hypot(xx - cx, yy - cy) <= win_r) & np.isfinite(self.bg_sub[y0:y1, x0:x1])
        if int(in_win.sum()) < 12:
            return None
        xs = xx[in_win].astype(np.float64)
        ys = yy[in_win].astype(np.float64)
        vals = self.bg_sub[y0:y1, x0:x1][in_win].astype(np.float64)
        errs = np.maximum(self.rms[y0:y1, x0:x1][in_win].astype(np.float64), 1e-8)

        peak0 = max(float(np.max(vals)), 1e-6)
        bg0 = float(np.percentile(vals, 15))
        amp0 = max(peak0 - bg0, 1e-6)
        p0 = np.array([amp0, cx, cy, 2.0, 2.0, 0.0, bg0], dtype=np.float64)
        lb = np.array([0.0, cx - 2.5, cy - 2.5, 0.6, 0.6, -math.pi, -abs(peak0)], dtype=np.float64)
        ub = np.array([peak0 * 3.0, cx + 2.5, cy + 2.5, 6.0, 6.0, math.pi, peak0], dtype=np.float64)

        def resid(p: np.ndarray) -> np.ndarray:
            amp, x_c, y_c, sx, sy, th, off = p
            ct, st = math.cos(th), math.sin(th)
            dx = xs - x_c
            dy = ys - y_c
            xr = dx * ct + dy * st
            yr = -dx * st + dy * ct
            model = amp * np.exp(-0.5 * ((xr / sx) ** 2 + (yr / sy) ** 2)) + off
            return (model - vals) / errs

        try:
            res = least_squares(resid, p0, bounds=(lb, ub), loss="soft_l1", max_nfev=200)
            amp, x_c, y_c, sx, sy, th, off = [float(v) for v in res.x]
        except Exception:
            return None
        if sy > sx:
            sx, sy = sy, sx
            th += math.pi / 2.0
        th = ((th + math.pi / 2.0) % math.pi) - math.pi / 2.0
        return {
            "cx": x_c,
            "cy": y_c,
            "sigma_major_px": sx,
            "sigma_minor_px": sy,
            "theta_rad": th,
            "pa_deg": math.degrees(th),
        }

    def _update_fg_core_mask(self) -> None:
        """Build tight PSF-nucleus mask (adaptive 2D Gaussian 3σ ellipse or fixed circle) to punch out central dipole residuals."""
        mode = self.core_mask_mode
        if mode == "none" or (mode == "fixed" and self.core_mask_radius_arcsec <= 0.0) or (mode == "gaussian_3sigma" and self.core_mask_n_sigma <= 0.0):
            self.fg_core_mask = np.zeros(self.shape, dtype=bool)
            self.fg_core_params = {"mode": "none", "pixels": 0}
            return

        cx, cy = self.fg_center_xy
        yy, xx = np.indices(self.shape)
        px_scale = max(self.pixel_scale_arcsec, 1e-4)

        if mode == "gaussian_3sigma":
            g = self._fit_2d_gaussian_core(cx, cy, win_r=6.0)
            if g is not None:
                min_px = 0.25 / px_scale
                max_px = 0.40 / px_scale
                a_px = float(np.clip(self.core_mask_n_sigma * g["sigma_major_px"], min_px, max_px))
                b_px = float(np.clip(self.core_mask_n_sigma * g["sigma_minor_px"], min_px, max_px))
                ct, st = math.cos(g["theta_rad"]), math.sin(g["theta_rad"])
                dx = xx - g["cx"]
                dy = yy - g["cy"]
                xr = dx * ct + dy * st
                yr = -dx * st + dy * ct
                self.fg_core_mask = ((xr / a_px) ** 2 + (yr / b_px) ** 2) <= 1.0
                self.fg_core_params = {
                    "mode": "gaussian_3sigma",
                    "n_sigma": round(self.core_mask_n_sigma, 2),
                    "center_xy": [round(g["cx"], 2), round(g["cy"], 2)],
                    "sigma_major_px": round(g["sigma_major_px"], 2),
                    "sigma_minor_px": round(g["sigma_minor_px"], 2),
                    "semi_major_arcsec": round(a_px * px_scale, 3),
                    "semi_minor_arcsec": round(b_px * px_scale, 3),
                    "pa_deg": round(g["pa_deg"], 1),
                    "pixels": int(self.fg_core_mask.sum()),
                }
                return

        r_px = self.core_mask_radius_arcsec / px_scale
        self.fg_core_mask = np.hypot(xx - cx, yy - cy) <= r_px
        self.fg_core_params = {
            "mode": "fixed",
            "radius_arcsec": round(self.core_mask_radius_arcsec, 3),
            "pixels": int(self.fg_core_mask.sum()),
        }

    def _augment_with_topo_peaks(self, max_extra: int = 3, max_radius_px: float = 30.0) -> None:
        """Add high-persistence 3D contour-slicing VIS residual peaks missed by initial seeding."""
        basins = extract_topo_basins(
            self.residual_snr,
            self.fg_center_xy,
            core_mask=self.fg_core_mask,
            min_height=3.4,
            min_persistence=1.8,
            foot_snr=1.5,
            min_radius=4.5,
            max_radius=float(max_radius_px),
            min_pixels=5,
            max_basins=8,
        )
        added = 0
        for b in basins:
            if added >= max_extra:
                break
            m = b["mask"]
            # Skip if already substantially covered by an existing detection
            covered = any(
                int((det.mask & m).sum()) / max(min(int(det.mask.sum()), int(m.sum())), 1) > 0.45
                for det in self.detections.values()
            )
            if covered:
                continue
            metrics = self._measure_mask(m)
            if metrics["fg_overlap_frac"] >= 0.85 and metrics["local_contrast_raw"] <= 0.0:
                continue
            is_arc = (
                metrics["axis_ratio"] >= 1.65
                and metrics["tangential_alignment"] >= 0.50
                and metrics.get("concavity_toward_fg") is not False
            )
            kind = "arc" if is_arc else "counter_image"
            rid = self._alloc_id()
            metrics["topo_persistence_snr"] = b["persistence_snr"]
            self.detections[rid] = Detection(id=rid, kind=kind, mask=m, metrics=metrics, notes="topo_3d_peak_seed")
            added += 1

    def extract_topo_peaks(
        self,
        bounds: list[int],
        min_persistence: float = 1.4,
        foot_snr: float = 1.5,
        kind: str = "arc",
    ) -> dict[str, Any]:
        """Run 3D contour-slicing persistent peak/valley watershed inside bounds on VIS residual."""
        if kind not in ALLOWED_KINDS:
            kind = "other_lensed_image"
        x0, y0, x1, y1 = self._clip_box(bounds)
        basins = extract_topo_basins(
            self.residual_snr,
            self.fg_center_xy,
            bounds=(x0, y0, x1, y1),
            core_mask=self.fg_core_mask,
            min_height=max(2.5, float(foot_snr) + 1.0),
            min_persistence=float(min_persistence),
            foot_snr=float(foot_snr),
            min_pixels=4,
            max_basins=5,
        )
        if not basins:
            return {"status": "empty", "message": f"No persistent 3D peaks (persistence>={min_persistence}) in {bounds}"}
        created = []
        for b in basins:
            rid, metrics, replaced = self._register_or_dedup(b["mask"], kind, f"topo_3d(pers={b['persistence_snr']})")
            metrics["topo_persistence_snr"] = b["persistence_snr"]
            created.append({
                "id": rid,
                "kind": kind,
                "replaced_existing": replaced,
                "peak_xy": b["peak_xy"],
                "persistence_snr": b["persistence_snr"],
                "metrics": metrics,
            })
        return {"status": "ok", "created": created}

    def _seed_nn_candidates(
        self,
        exclude_mask: np.ndarray,
        prob_thresh: float | None = None,
        max_candidates: int = 8,
        max_radius_px: float = 30.0,
    ) -> None:
        """Seed initial detections using the bundled MLP16 pixel-level neural network."""
        preselector = MLP16PixelPreselector()
        fit_support = (~exclude_mask).astype(np.float64)
        prob_map, nn_mask, _ = preselector.predict_map(
            data=self.bg_sub,
            rms=self.rms,
            fg_model=self.fg_model,
            residual=self.residual,
            center_xy=self.fg_center_xy,
            fit_support=fit_support,
            psf_fwhm=max(self.psf_fwhm_px, 2.0),
            threshold=prob_thresh,
        )
        self.nn_prob_map = prob_map
        self.nn_preselector_used = True

        cx, cy = self.fg_center_xy
        yy, xx = np.indices(self.shape)
        r = np.hypot(xx - cx, yy - cy)
        r_hi = float(max_radius_px)
        # Keep initial auto-seed structures in the inner core lens annulus [3.0, r_hi] px
        cand_mask = nn_mask & (r >= 3.0) & (r <= r_hi)
        labels, n_comp = ndi.label(cand_mask, structure=np.ones((3, 3)))

        scored: list[tuple[float, np.ndarray]] = []
        for idx in range(1, n_comp + 1):
            m = labels == idx
            if int(m.sum()) < 5:
                continue
            mean_p = float(np.nanmean(prob_map[m]))
            diag_snr = float(self.residual[m].sum() / np.sqrt(np.maximum(np.square(self.rms[m]).sum(), 1e-12)))
            score = mean_p * max(diag_snr, 1.0)
            scored.append((score, m))

        # Adaptive lower-threshold pass for very faint lenses if default 0.777 finds < 2 candidates
        if len(scored) < 2 and prob_thresh is None:
            cand_low = np.isfinite(prob_map) & (prob_map >= 0.58) & (r >= 3.0) & (r <= r_hi)
            labels_low, n_low = ndi.label(cand_low, structure=np.ones((3, 3)))
            scored_low: list[tuple[float, np.ndarray]] = []
            for idx in range(1, n_low + 1):
                m = labels_low == idx
                if int(m.sum()) < 5:
                    continue
                mean_p = float(np.nanmean(prob_map[m]))
                diag_snr = float(self.residual[m].sum() / np.sqrt(np.maximum(np.square(self.rms[m]).sum(), 1e-12)))
                if diag_snr >= 3.5:
                    scored_low.append((mean_p * diag_snr, m))
            if len(scored_low) > len(scored):
                scored = scored_low

        scored.sort(key=lambda item: -item[0])
        for _, m in scored[:max_candidates]:
            metrics = self._measure_mask(m)
            if metrics["radius_px"] < 4.0 and metrics["fg_overlap_frac"] >= 0.85 and metrics["local_contrast_raw"] <= 0.0:
                continue
            is_arc = (
                metrics["axis_ratio"] >= 1.65
                and metrics["tangential_alignment"] >= 0.50
                and metrics.get("concavity_toward_fg") is not False
            )
            kind = "arc" if is_arc else "other_lensed_image"
            rid = self._alloc_id()
            self.detections[rid] = Detection(id=rid, kind=kind, mask=m, metrics=metrics, notes="nn_mlp16_seed")

    def _seed_initial_candidates(
        self,
        snr_thresh: float = 2.8,
        max_candidates: int = 8,
        max_radius_px: float = 30.0,
    ) -> None:
        cx, cy = self.fg_center_xy
        yy, xx = np.indices(self.shape)
        r = np.hypot(xx - cx, yy - cy)
        r_hi = float(max_radius_px)
        annulus = (r >= 3.5) & (r <= r_hi)

        smooth_snr = ndi.gaussian_filter(self.residual_snr, sigma=0.8)
        cand_mask = annulus & (smooth_snr >= snr_thresh)
        labels, n_comp = ndi.label(cand_mask, structure=np.ones((3, 3)))

        scored: list[tuple[float, np.ndarray]] = []
        for idx in range(1, n_comp + 1):
            m = labels == idx
            if int(m.sum()) < 6:
                continue
            # Ignore very far field galaxies with huge radius unless close
            med_r = float(np.median(r[m]))
            if med_r > r_hi:
                continue
            diag_snr = float(self.residual[m].sum() / np.sqrt(np.maximum(np.square(self.rms[m]).sum(), 1e-12)))
            if diag_snr < 4.5:
                continue
            scored.append((diag_snr, m))

        scored.sort(key=lambda item: -item[0])
        for _, m in scored[:max_candidates]:
            metrics = self._measure_mask(m)
            # Filter obvious core subtraction leakage seeds (deep inside core with negative/flat raw contrast)
            if metrics["radius_px"] < 4.5 and metrics["fg_overlap_frac"] >= 0.85 and metrics["local_contrast_raw"] <= 0.0:
                continue
            kind = "arc" if (metrics["axis_ratio"] >= 1.8 and metrics["tangential_alignment"] >= 0.55) else "other_lensed_image"
            rid = self._alloc_id()
            self.detections[rid] = Detection(id=rid, kind=kind, mask=m, metrics=metrics, notes="initial_seed")

    def refit_foreground(
        self,
        center_xy: list[float] | tuple[float, float] | None = None,
        exclude_boxes: list[list[int]] | None = None,
        mask_existing_detections: bool = True,
        axis_ratio_q: float | None = None,
        pa_deg: float | None = None,
    ) -> dict[str, Any]:
        """Refit foreground galaxy using updated center, exclusion boxes, and optional geometry."""
        cx, cy = (float(center_xy[0]), float(center_xy[1])) if center_xy is not None else self.fg_center_xy
        cx = float(np.clip(cx, 5.0, self.shape[1] - 6.0))
        cy = float(np.clip(cy, 5.0, self.shape[0] - 6.0))
        self.fg_center_xy = (cx, cy)

        if exclude_boxes is not None:
            self.exclude_boxes = [self._clip_box(b) for b in exclude_boxes]

        exclude = np.zeros(self.shape, dtype=bool)
        if self._sep_seg is not None and self._sep_seg.any():
            center_label = int(self._sep_seg[int(round(cy)), int(round(cx))])
            exclude |= (self._sep_seg > 0) & (self._sep_seg != center_label)
            exclude = ndi.binary_dilation(exclude, iterations=2)

        for x0, y0, x1, y1 in self.exclude_boxes:
            exclude[y0:y1, x0:x1] = True

        if mask_existing_detections:
            for det in self.detections.values():
                exclude |= ndi.binary_dilation(det.mask, iterations=1)

        # Ensure the very core (<=2.5 px) is never excluded
        yy, xx = np.indices(self.shape)
        r = np.hypot(xx - cx, yy - cy)
        exclude[r <= 2.5] = False

        q = float(axis_ratio_q) if axis_ratio_q is not None else float(self.fg_params.get("axis_ratio_q", 0.8))
        pa_rad = math.radians(float(pa_deg)) if pa_deg is not None else math.radians(float(self.fg_params.get("pa_deg", 0.0)))

        self.fg_model, self.fg_params = self._fit_elliptical_foreground(cx, cy, q, pa_rad, exclude)
        self.residual = self.bg_sub - self.fg_model
        self.residual_snr = self.residual / np.maximum(self.rms, 1e-8)

        model_snr = self.fg_model / np.maximum(self.rms, 1e-8)
        self.fg_mask = (model_snr >= 5.0) & (r <= 20.0)
        if int(self.fg_mask.sum()) < 25:
            self.fg_mask = (model_snr >= 2.5) & (r <= 14.0)
        if not self.fg_mask.any():
            self.fg_mask = r <= 6.0
        self._update_fg_core_mask()
        self._refresh_color_workbench(exclude_mask=exclude)

        for det in self.detections.values():
            pers = det.metrics.get("topo_persistence_snr")
            det.metrics = self._measure_mask(det.mask)
            if pers is not None:
                det.metrics["topo_persistence_snr"] = pers
        self._refresh_color_consistency()

        return {"status": "ok", "foreground": self.fg_params, "core_residual_max_snr": self._core_residual_max_snr()}

    def mge_subtract(
        self,
        center_xy: list[float] | tuple[float, float] | None = None,
        core_radius_px: float = 3.5,
        fit_mode: str = "elliptical",
        exclude_boxes: list[list[int]] | None = None,
        mask_existing_detections: bool = True,
        refine_centroid: bool = True,
        apply_to_residual: bool = True,
    ) -> dict[str, Any]:
        """Run PSF-convolved MGE foreground subtraction with agent-controlled core_radius, fit_mode, and masks."""
        cx, cy = (float(center_xy[0]), float(center_xy[1])) if center_xy is not None else self.fg_center_xy
        cx = float(np.clip(cx, 5.0, self.shape[1] - 6.0))
        cy = float(np.clip(cy, 5.0, self.shape[0] - 6.0))

        boxes = [self._clip_box(b) for b in exclude_boxes] if exclude_boxes is not None else list(self.exclude_boxes)
        exclude = np.zeros(self.shape, dtype=bool)
        if self._sep_seg is not None and self._sep_seg.any():
            center_label = int(self._sep_seg[int(round(cy)), int(round(cx))])
            exclude |= (self._sep_seg > 0) & (self._sep_seg != center_label)
            exclude = ndi.binary_dilation(exclude, iterations=2)
        for x0, y0, x1, y1 in boxes:
            exclude[y0:y1, x0:x1] = True
        if mask_existing_detections:
            for det in self.detections.values():
                exclude |= ndi.binary_dilation(det.mask, iterations=1)

        # Prefer Agent's single strongest outlined arc detection as main-arc anchor
        # (avoiding unioning two opposite arcs which would average their angles toward center!)
        arc_dets = [det for det in self.detections.values() if det.kind == "arc"]
        preferred_arc_mask = None
        if arc_dets:
            def _arc_rank(det: Detection) -> float:
                diag = float(det.metrics.get("diagonal_snr", 0.0) or 0.0)
                ar = float(det.metrics.get("axis_ratio", 1.0) or 1.0)
                tang = float(det.metrics.get("tangential_alignment", 0.5) or 0.5)
                return diag * (1.0 + 0.5 * max(ar - 1.3, 0.0)) * (0.5 + tang)
            best_arc_det = max(arc_dets, key=_arc_rank)
            preferred_arc_mask = best_arc_det.mask

        prev_mge = self.last_mge_result
        mge_res = run_mge_subtraction(
            self.sample.data,
            self.rms,
            self.sample.psf,
            pixel_scale_arcsec=self.pixel_scale_arcsec,
            center_xy=(cx, cy),
            core_radius_px=float(np.clip(core_radius_px, 2.0, 10.0)),
            fit_mode=str(fit_mode),
            exclude_mask=exclude,
            preferred_arc_mask=preferred_arc_mask,
            refine_centroid=bool(refine_centroid),
        )
        # Thin-disk anti-degradation guard: if a prior MGE fit at the same FG center already
        # established a thin disk (q <= 0.55) and masking detections caused the new fit to
        # flatten back into a round oval (q > 0.75), retry without masking detections.
        if (
            mask_existing_detections
            and prev_mge is not None
            and prev_mge.q <= 0.55
            and math.hypot(cx - prev_mge.x0, cy - prev_mge.y0) <= 5.0
            and mge_res.q > 0.75
        ):
            exclude_no_det = np.zeros(self.shape, dtype=bool)
            if self._sep_seg is not None and self._sep_seg.any():
                center_label = int(self._sep_seg[int(round(cy)), int(round(cx))])
                exclude_no_det |= (self._sep_seg > 0) & (self._sep_seg != center_label)
                exclude_no_det = ndi.binary_dilation(exclude_no_det, iterations=2)
            for x0, y0, x1, y1 in boxes:
                exclude_no_det[y0:y1, x0:x1] = True
            retry_mge = run_mge_subtraction(
                self.sample.data,
                self.rms,
                self.sample.psf,
                pixel_scale_arcsec=self.pixel_scale_arcsec,
                center_xy=(cx, cy),
                core_radius_px=float(np.clip(core_radius_px, 2.0, 10.0)),
                fit_mode="edge_on",
                exclude_mask=exclude_no_det,
                preferred_arc_mask=preferred_arc_mask,
                refine_centroid=bool(refine_centroid),
            )
            if retry_mge.q <= 0.65:
                mge_res = retry_mge
        self.last_mge_result = mge_res

        if apply_to_residual:
            self.fg_center_xy = (mge_res.x0, mge_res.y0)
            if exclude_boxes is not None:
                self.exclude_boxes = boxes
            self.fg_model = mge_res.model.copy()
            self.residual = mge_res.residual.copy()
            self.residual_snr = mge_res.residual_snr.copy()
            self.fg_params = {
                "method": f"mge_{mge_res.fit_mode}",
                "center_xy": [round(mge_res.x0, 2), round(mge_res.y0, 2)],
                "axis_ratio_q": round(mge_res.q, 3),
                "pa_deg": round(mge_res.pa_deg, 1),
                "active_gaussians": mge_res.n_active_components,
                "core_dipole_score": round(mge_res.core_dipole_score, 2),
            }
            yy, xx = np.indices(self.shape)
            r = np.hypot(xx - mge_res.x0, yy - mge_res.y0)
            model_snr = self.fg_model / np.maximum(self.rms, 1e-8)
            self.fg_mask = (model_snr >= 5.0) & (r <= 20.0)
            if int(self.fg_mask.sum()) < 25:
                self.fg_mask = (model_snr >= 2.5) & (r <= 14.0)
            if not self.fg_mask.any():
                self.fg_mask = r <= 6.0
            self._update_fg_core_mask()
            self._refresh_color_workbench(exclude_mask=exclude)
            for det in self.detections.values():
                pers = det.metrics.get("topo_persistence_snr")
                det.metrics = self._measure_mask(det.mask)
                if pers is not None:
                    det.metrics["topo_persistence_snr"] = pers
            self._refresh_color_consistency()

        return {"status": "ok", "applied_to_residual": apply_to_residual, "mge": mge_res.to_summary_dict()}

    def test_lens_hypothesis(self, region_ids: list[str] | None = None) -> dict[str, Any]:
        """Run analytical SIE source-plane convergence, Liouville surface-brightness conservation,
        ring coherence, and radial thinness tests to separate true lensed images from field interlopers."""
        cx, cy = self.fg_center_xy
        q_fg = float(self.fg_params.get("axis_ratio_q", 0.8))
        pa_rad = math.radians(float(self.fg_params.get("pa_deg", 0.0)))
        fg_reff_px = estimate_fg_reff_px(self.fg_model, cx, cy)
        return evaluate_lens_hypothesis(
            self.detections,
            region_ids,
            self.residual,
            self.rms,
            x0=cx,
            y0=cy,
            q_fg=q_fg,
            pa_rad=pa_rad,
            fg_reff_px=fg_reff_px,
            psf_fwhm_px=self.psf_fwhm_px,
            blue_excess_snr=self.blue_excess_snr,
            pixel_scale_arcsec=self.pixel_scale_arcsec,
        )

    def _core_residual_max_snr(self) -> float:
        cx, cy = self.fg_center_xy
        yy, xx = np.indices(self.shape)
        core = np.hypot(xx - cx, yy - cy) <= 5.0
        return round(float(np.max(np.abs(self.residual_snr[core]))) if core.any() else 0.0, 2)

    def _clip_box(self, bounds: list[int] | tuple[int, ...]) -> list[int]:
        if len(bounds) != 4:
            raise ValueError("bounds must be [x0, y0, x1, y1]")
        h, w = self.shape
        x0, y0, x1, y1 = [int(round(v)) for v in bounds]
        x0, x1 = sorted((max(0, min(w - 1, x0)), max(1, min(w, x1))))
        y0, y1 = sorted((max(0, min(h - 1, y0)), max(1, min(h, y1))))
        if x1 <= x0:
            x1 = min(w, x0 + 2)
        if y1 <= y0:
            y1 = min(h, y0 + 2)
        return [x0, y0, x1, y1]

    def _register_or_dedup(self, mask: np.ndarray, kind: str, notes: str) -> tuple[str, dict[str, Any], bool]:
        """Register mask, or merge/replace existing detection if IoU > 0.55 or containment > 0.75."""
        new_area = int(mask.sum())
        for existing_id, det in list(self.detections.items()):
            inter = int((det.mask & mask).sum())
            if inter == 0:
                continue
            old_area = int(det.mask.sum())
            union = old_area + new_area - inter
            iou = inter / max(union, 1)
            containment = inter / max(min(old_area, new_area), 1)
            if iou > 0.55 or containment > 0.75:
                merged = det.mask | mask if containment > 0.75 else mask
                det.mask = merged
                det.kind = kind
                det.notes = notes
                det.metrics = self._measure_mask(merged)
                return existing_id, det.metrics, True
        rid = self._alloc_id()
        metrics = self._measure_mask(mask)
        self.detections[rid] = Detection(id=rid, kind=kind, mask=mask, metrics=metrics, notes=notes)
        return rid, metrics, False

    def extract_region(
        self,
        bounds: list[int],
        snr_thresh: float = 2.0,
        plane: str = "residual",
        kind: str = "arc",
        split_peaks: bool = False,
        min_pixels: int = 4,
        label_note: str = "",
    ) -> dict[str, Any]:
        """Extract exact pixel mask(s) above snr_thresh inside bounds, with adaptive peak fallback."""
        if kind not in ALLOWED_KINDS:
            kind = "other_lensed_image"
        x0, y0, x1, y1 = self._clip_box(bounds)
        snr_map = self.residual_snr if plane == "residual" else self.raw_snr
        smooth = ndi.gaussian_filter(snr_map, sigma=0.7)

        roi = np.zeros(self.shape, dtype=bool)
        roi[y0:y1, x0:x1] = True
        above = roi & (smooth >= float(snr_thresh))

        # Adaptive fallback for faint arcs/counter-images: if peak >= 1.35 SNR, take 55%-of-peak contour
        adaptive_used = False
        if int(above.sum()) < min_pixels and roi.any():
            peak_val = float(np.max(smooth[roi]))
            if peak_val >= 1.35:
                eff_thresh = max(1.15, min(float(snr_thresh), 0.55 * peak_val))
                above = roi & (smooth >= eff_thresh)
                adaptive_used = True
            else:
                py, px = np.unravel_index(int(np.argmax(np.where(roi, smooth, -1e9))), self.shape)
                return {
                    "status": "empty",
                    "message": f"No significant signal in {bounds} (max_snr={peak_val:.2f} at ({px},{py}))",
                }

        if split_peaks:
            local_max = (smooth == ndi.maximum_filter(smooth, size=5)) & above
            markers, n_peaks = ndi.label(local_max)
            if n_peaks >= 2:
                ws = watershed(-smooth, markers, mask=above)
                comp_masks = [ws == i for i in range(1, n_peaks + 1)]
            else:
                labels, n = ndi.label(above, structure=np.ones((3, 3)))
                comp_masks = [labels == i for i in range(1, n + 1)]
        else:
            labels, n = ndi.label(above, structure=np.ones((3, 3)))
            comp_masks = [labels == i for i in range(1, n + 1)]

        created = []
        for m in comp_masks:
            if int(m.sum()) < min_pixels:
                continue
            rid, metrics, replaced = self._register_or_dedup(m, kind, label_note)
            created.append({"id": rid, "kind": kind, "replaced_existing": replaced, "adaptive": adaptive_used, "metrics": metrics})

        if not created:
            return {"status": "empty", "message": f"All components smaller than {min_pixels} pixels in {bounds}"}
        return {"status": "ok", "created": created}

    def add_point_source(
        self,
        x: float,
        y: float,
        radius_px: float = 5.0,
        snr_thresh: float = 2.0,
        kind: str = "counter_image",
        label_note: str = "",
    ) -> dict[str, Any]:
        """Extract a compact lensed image (counter-image or Einstein cross component) near (x, y)."""
        if kind not in ALLOWED_KINDS:
            kind = "counter_image"
        r_lim = float(np.clip(radius_px, 2.5, 15.0))
        yy, xx = np.indices(self.shape)
        disc = np.hypot(xx - float(x), yy - float(y)) <= r_lim
        smooth = ndi.gaussian_filter(self.residual_snr, sigma=0.6)
        above = disc & (smooth >= float(snr_thresh))
        if int(above.sum()) < 3:
            # Fallback to peak-relative 50% mask if faint but positive
            peak = float(np.max(smooth[disc])) if disc.any() else 0.0
            if peak < 1.2:
                return {"status": "empty", "message": f"No positive residual peak (max={peak:.2f}) near ({x:.1f},{y:.1f})"}
            above = disc & (smooth >= max(1.0, 0.5 * peak))

        # Keep component closest to (x, y)
        labels, n = ndi.label(above, structure=np.ones((3, 3)))
        best_m = None
        best_dist = 1e9
        for i in range(1, n + 1):
            m = labels == i
            my, mx = np.where(m)
            d = float(np.hypot(mx.mean() - x, my.mean() - y))
            if d < best_dist:
                best_dist = d
                best_m = m
        if best_m is None or int(best_m.sum()) < 3:
            return {"status": "empty", "message": "Component too small"}

        rid, metrics, replaced = self._register_or_dedup(best_m, kind, label_note)
        return {"status": "ok", "created": {"id": rid, "kind": kind, "replaced_existing": replaced, "metrics": metrics}}

    def snapshot(self) -> dict[str, Any]:
        """Deep snapshot of mutable state for score-guarded rollback."""
        return {
            "fg_center_xy": self.fg_center_xy,
            "fg_mask": self.fg_mask.copy(),
            "fg_core_mask": self.fg_core_mask.copy(),
            "fg_core_params": dict(self.fg_core_params),
            "fg_model": self.fg_model.copy(),
            "fg_params": dict(self.fg_params),
            "residual": self.residual.copy(),
            "residual_snr": self.residual_snr.copy(),
            "exclude_boxes": [list(b) for b in self.exclude_boxes],
            "last_mge_result": self.last_mge_result,
            "detections": {
                k: Detection(id=d.id, kind=d.kind, mask=d.mask.copy(), metrics=dict(d.metrics), notes=d.notes)
                for k, d in self.detections.items()
            },
            "_next_id": self._next_id,
        }

    def restore(self, snap: dict[str, Any]) -> None:
        self.fg_center_xy = snap["fg_center_xy"]
        self.fg_mask = snap["fg_mask"].copy()
        self.fg_core_mask = snap["fg_core_mask"].copy()
        self.fg_core_params = dict(snap.get("fg_core_params", {}))
        self.fg_model = snap["fg_model"].copy()
        self.fg_params = dict(snap["fg_params"])
        self.residual = snap["residual"].copy()
        self.residual_snr = snap["residual_snr"].copy()
        self.exclude_boxes = [list(b) for b in snap["exclude_boxes"]]
        self.last_mge_result = snap.get("last_mge_result")
        self.detections = {
            k: Detection(id=d.id, kind=d.kind, mask=d.mask.copy(), metrics=dict(d.metrics), notes=d.notes)
            for k, d in snap["detections"].items()
        }
        self._next_id = snap["_next_id"]

    def merge_regions(self, region_ids: list[str], new_kind: str = "arc", label_note: str = "") -> dict[str, Any]:
        valid_ids = [rid for rid in region_ids if rid in self.detections]
        if len(valid_ids) < 2:
            return {"status": "error", "message": "Need at least 2 valid region IDs to merge"}
        if new_kind not in ALLOWED_KINDS:
            new_kind = "arc"
        union = np.zeros(self.shape, dtype=bool)
        for rid in valid_ids:
            union |= self.detections[rid].mask
            del self.detections[rid]
        rid = self._alloc_id()
        metrics = self._measure_mask(union)
        self.detections[rid] = Detection(id=rid, kind=new_kind, mask=union, metrics=metrics, notes=label_note or f"merged:{','.join(valid_ids)}")
        return {"status": "ok", "merged_id": rid, "removed": valid_ids, "metrics": metrics}

    def split_region(
        self,
        region_id: str,
        bounds: list[int] | None = None,
        by_peaks: bool = True,
    ) -> dict[str, Any]:
        if region_id not in self.detections:
            return {"status": "error", "message": f"Unknown region {region_id}"}
        det = self.detections[region_id]
        m = det.mask
        parts: list[np.ndarray] = []
        if bounds is not None:
            x0, y0, x1, y1 = self._clip_box(bounds)
            box_m = np.zeros(self.shape, dtype=bool)
            box_m[y0:y1, x0:x1] = True
            p1 = m & box_m
            p2 = m & ~box_m
            if int(p1.sum()) >= 3 and int(p2.sum()) >= 3:
                parts = [p1, p2]
        elif by_peaks:
            smooth = ndi.gaussian_filter(self.residual_snr, sigma=1.0)
            peak_max = float(np.nanmax(smooth[m])) if m.any() else 0.0
            min_peak_snr = max(2.5, 0.20 * peak_max)
            local_max = (smooth == ndi.maximum_filter(smooth, size=7)) & m & (smooth >= min_peak_snr)
            if int(local_max.sum()) < 2:
                smooth = ndi.gaussian_filter(self.residual_snr, sigma=0.7)
                local_max = (smooth == ndi.maximum_filter(smooth, size=5)) & m & (smooth >= 2.0)
            ys_p, xs_p = np.where(local_max)
            if len(xs_p) >= 2:
                # Cap to top 5 brightest peaks so large blobs never shatter into 10+ noise shards
                order = np.argsort(smooth[ys_p, xs_p])[::-1][:5]
                markers = np.zeros(self.shape, dtype=np.int32)
                for idx_k, k in enumerate(order, start=1):
                    markers[ys_p[k], xs_p[k]] = idx_k
                ws = watershed(-smooth, markers, mask=m)
                min_part_px = 10 if int(m.sum()) >= 100 else 4
                parts = [ws == i for i in range(1, len(order) + 1) if int((ws == i).sum()) >= min_part_px]

        if len(parts) < 2:
            return {"status": "unchanged", "message": f"Could not split {region_id} into >=2 valid parts"}

        del self.detections[region_id]
        created = []
        for pm in parts:
            rid = self._alloc_id()
            metrics = self._measure_mask(pm)
            self.detections[rid] = Detection(id=rid, kind=det.kind, mask=pm, metrics=metrics, notes=f"split_from:{region_id}")
            created.append({"id": rid, "kind": det.kind, "metrics": metrics})
        return {"status": "ok", "removed": region_id, "created": created}

    def remove_region(self, region_id: str) -> dict[str, Any]:
        if region_id not in self.detections:
            return {"status": "error", "message": f"Unknown region {region_id}"}
        del self.detections[region_id]
        return {"status": "ok", "removed": region_id}

    def relabel_region(self, region_id: str, new_kind: str) -> dict[str, Any]:
        if region_id not in self.detections:
            return {"status": "error", "message": f"Unknown region {region_id}"}
        if new_kind not in ALLOWED_KINDS:
            return {"status": "error", "message": f"kind must be one of {ALLOWED_KINDS}"}
        self.detections[region_id].kind = new_kind
        return {"status": "ok", "id": region_id, "kind": new_kind}

    def _measure_mask(self, mask: np.ndarray) -> dict[str, Any]:
        y, x = np.where(mask)
        n_px = int(len(x))
        if n_px == 0:
            return {"pixels": 0}

        flux_w = np.maximum(self.residual[mask], 0.0)
        w = flux_w if flux_w.sum() > 0 else np.ones(n_px, dtype=np.float64)
        cx_m = float(np.average(x, weights=w))
        cy_m = float(np.average(y, weights=w))

        fg_x, fg_y = self.fg_center_xy
        dx = x - fg_x
        dy = y - fg_y
        radii = np.hypot(dx, dy)
        med_r = float(np.median(radii))
        pa_deg = float(math.degrees(math.atan2(cy_m - fg_y, cx_m - fg_x)) % 360.0)

        # Angular span around foreground center
        angles = np.sort(np.mod(np.arctan2(dy, dx), 2 * np.pi))
        if n_px >= 3:
            gaps = np.diff(np.r_[angles, angles[0] + 2 * np.pi])
            ang_span = float(math.degrees(2 * np.pi - gaps.max()))
        else:
            ang_span = 0.0

        # Axis ratio, major-axis PA & tangential alignment from covariance
        major_axis_pa_deg = 0.0
        if n_px >= 3:
            cov = np.cov(np.column_stack([x, y]), rowvar=False, bias=True)
            eigvals, eigvecs = np.linalg.eigh(cov)
            major = math.sqrt(max(float(eigvals[1]), 1e-8))
            minor = math.sqrt(max(float(eigvals[0]), 1e-8))
            axis_ratio = major / max(minor, 0.35)
            major_vec = eigvecs[:, 1]
            major_axis_pa_deg = float(math.degrees(math.atan2(major_vec[1], major_vec[0])) % 180.0)
            rad_vec = np.array([cx_m - fg_x, cy_m - fg_y], dtype=np.float64)
            rn = np.linalg.norm(rad_vec)
            if rn > 1e-6:
                rad_vec /= rn
                tang_vec = np.array([-rad_vec[1], rad_vec[0]])
                tang_align = float(abs(np.dot(major_vec, tang_vec)))
            else:
                tang_align = 0.0
        else:
            axis_ratio = 1.0
            tang_align = 0.0

        net_flux = float(self.residual[mask].sum())
        noise = float(np.sqrt(np.maximum(np.square(self.rms[mask]).sum(), 1e-12)))
        diag_snr = net_flux / noise
        peak_snr = float(np.max(self.residual_snr[mask]))

        # Local control annulus [1, 2] PSF outside mask
        dist_out = ndi.distance_transform_edt(~mask) / self.psf_fwhm_px
        ctrl = (dist_out >= 1.0) & (dist_out < 2.5)
        if int(ctrl.sum()) >= 8:
            ctrl_raw = float(self.bg_sub[mask].mean() - self.bg_sub[ctrl].mean())
            ctrl_res = float(self.residual[mask].mean() - self.residual[ctrl].mean())
            ctrl_fg = float(self.fg_model[mask].mean() - self.fg_model[ctrl].mean())
        else:
            ctrl_raw = ctrl_res = ctrl_fg = 0.0

        fg_overlap = float(np.mean(self.fg_mask[mask]))
        arc_geom = analyze_arc_center(mask, self.fg_center_xy, self.fg_mask)
        curved_geom = measure_curved_geometry(mask, self.fg_center_xy)

        # Calibrated FITS VIS/NIR_H color ratio relative to foreground (>1.35 means bluer than FG)
        vis_to_nirh_vs_fg = None
        if "NIR_H" in self._nir_bg_sub and self.fg_mask.any():
            nir_h = self._nir_bg_sub["NIR_H"]
            fg_vis = float(np.sum(np.maximum(self.bg_sub[self.fg_mask], 0.0)))
            fg_nir = float(np.sum(np.maximum(nir_h[self.fg_mask], 0.0)))
            det_vis = float(np.sum(np.maximum(self.bg_sub[mask], 0.0)))
            det_nir = float(np.sum(np.maximum(nir_h[mask], 0.0)))
            if fg_vis > 0 and fg_nir > 0 and det_vis > 0 and det_nir > 0:
                vis_to_nirh_vs_fg = round(float((det_vis / det_nir) / (fg_vis / fg_nir)), 3)

        interloper = analyze_ellipse_interloper(
            mask,
            self.residual,
            fg_mask=self.fg_mask,
            rgb_aligned=self._rgb_aligned,
            arc_center_on_fg=arc_geom.get("arc_center_on_fg"),
            vis_to_nirh_vs_fg=vis_to_nirh_vs_fg,
        )
        radius_arcsec = round(float(med_r * self.pixel_scale_arcsec), 2)
        outside_lens_radius_flag = bool(
            self.angular_radius_threshold_arcsec > 0 and radius_arcsec > self.angular_radius_threshold_arcsec
        )
        if outside_lens_radius_flag:
            interloper["interloper_galaxy_flag"] = True
            interloper["interloper_reasons"] = list(interloper.get("interloper_reasons") or []) + [
                f"radius_arcsec={radius_arcsec:.2f}>{self.angular_radius_threshold_arcsec:.1f}arcsec"
            ]
        arc_r_px = arc_geom.get("arc_radius_px")
        arc_r_arcsec = round(float(arc_r_px * self.pixel_scale_arcsec), 2) if arc_r_px is not None else None

        nn_stats: dict[str, Any] = {}
        if self.nn_prob_map is not None:
            vals = self.nn_prob_map[mask]
            finite_vals = vals[np.isfinite(vals)]
            if finite_vals.size > 0:
                nn_stats = {
                    "nn_mean_prob": round(float(np.mean(finite_vals)), 3),
                    "nn_max_prob": round(float(np.max(finite_vals)), 3),
                }
        color_stats = {"vis_to_nirh_vs_fg": vis_to_nirh_vs_fg} if vis_to_nirh_vs_fg is not None else {}
        if self.color_workbench is not None:
            color_stats.update(self.color_workbench.measure_mask_colors(mask, self.fg_core_mask))
        return {
            "pixels": n_px,
            "centroid_xy": [round(cx_m, 1), round(cy_m, 1)],
            "bbox_xyxy": [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)],
            "radius_px": round(med_r, 1),
            "radius_arcsec": radius_arcsec,
            "outside_lens_radius_flag": outside_lens_radius_flag,
            "azimuth_deg": round(pa_deg, 1),
            "major_axis_pa_deg": round(major_axis_pa_deg, 1),
            "angular_span_deg": round(ang_span, 1),
            "axis_ratio": round(float(axis_ratio), 2),
            "tangential_alignment": round(float(tang_align), 2),
            "net_flux": round(net_flux, 2),
            "diagonal_snr": round(diag_snr, 2),
            "peak_snr": round(peak_snr, 2),
            "mean_pixel_snr": round(diag_snr / math.sqrt(max(n_px, 1)), 2),
            "diffuse_halo_flag": bool(n_px >= 45 and (diag_snr / math.sqrt(max(n_px, 1))) < 1.8 and peak_snr < 4.5),
            "local_contrast_raw": round(ctrl_raw, 3),
            "local_contrast_residual": round(ctrl_res, 3),
            "local_contrast_fg": round(ctrl_fg, 3),
            "fg_overlap_frac": round(fg_overlap, 2),
            **nn_stats,
            **color_stats,
            **arc_geom,
            "arc_radius_arcsec": arc_r_arcsec,
            **curved_geom,
            **interloper,
        }

    def measure_photometry(self, region_ids: list[str] | None = None) -> dict[str, Any]:
        ids = region_ids if region_ids else sorted(self.detections.keys())
        out = {}
        for rid in ids:
            if rid in self.detections:
                det = self.detections[rid]
                det.metrics = self._measure_mask(det.mask)
                out[rid] = {"kind": det.kind, **det.metrics}
        return {"status": "ok", "measurements": out}

    def _find_outer_blue_excess_alerts(
        self,
        min_r_arcsec: float = 3.0,
        max_r_arcsec: float = 5.5,
        min_peak_bex_snr: float = 6.0,
        max_alerts: int = 3,
    ) -> list[dict[str, Any]]:
        """Advisory-only scan for high-SNR blue-excess knots/arcs in the 3.0\"-5.5\" outer ring.

        Never auto-outlines them (preventing iter_0 field-galaxy clutter); instead surfaces
        compact coordinates in summary() so the Agent can inspect and test_lens_hypothesis.
        """
        if self.blue_excess_snr is None or self.angular_radius_threshold_arcsec > 0:
            return []
        # Suppress 3.0"-5.5" outer field-galaxy blue alerts when a clear, high-SNR inner blue
        # arc/ring (r <= 2.5") is already detected, preventing Evaluator/Actor ping-pong on
        # unrelated 4"-5.5" background blue spirals.
        has_clear_inner_blue_lens = any(
            float(d.metrics.get("radius_arcsec", 9.9)) <= 2.5
            and float(d.metrics.get("peak_snr", 0.0)) >= 6.0
            and (
                d.metrics.get("color_verdict") in ("PRIMARY_ARC", "MATCH_ARC", "BLUE_OTHER")
                or (d.metrics.get("dmag_vis_h") is not None and float(d.metrics["dmag_vis_h"]) <= -0.35)
            )
            and (
                float(d.metrics.get("angular_span_deg", 0.0)) >= 30.0
                or d.metrics.get("arc_center_on_fg") is True
            )
            for d in self.detections.values()
        )
        if has_clear_inner_blue_lens:
            return []
        px_scale = max(self.pixel_scale_arcsec, 1e-4)
        r_lo = min_r_arcsec / px_scale
        r_hi = max_r_arcsec / px_scale
        cx, cy = self.fg_center_xy
        yy, xx = np.indices(self.shape)
        r = np.hypot(xx - cx, yy - cy)
        bex = self.blue_excess_snr
        cand = np.isfinite(bex) & (bex >= 3.0) & (r >= r_lo) & (r <= r_hi)
        if not cand.any():
            return []
        existing = np.zeros(self.shape, dtype=bool)
        for det in self.detections.values():
            existing |= det.mask
        labels, n_comp = ndi.label(cand, structure=np.ones((3, 3)))
        alerts: list[tuple[float, dict[str, Any]]] = []
        for idx in range(1, n_comp + 1):
            m = labels == idx
            n_px = int(m.sum())
            if n_px < 4:
                continue
            if int((m & existing).sum()) / max(n_px, 1) > 0.35:
                continue
            peak = float(np.nanmax(bex[m]))
            if peak < min_peak_bex_snr:
                continue
            ys, xs = np.where(m)
            w = np.maximum(bex[m], 0.1)
            mx = float(np.sum(xs * w) / np.sum(w))
            my = float(np.sum(ys * w) / np.sum(w))
            rad_arcsec = float(np.hypot(mx - cx, my - cy) * px_scale)
            alerts.append((
                peak,
                {
                    "xy": [round(mx, 1), round(my, 1)],
                    "radius_arcsec": round(rad_arcsec, 2),
                    "peak_bex_snr": round(peak, 2),
                    "pixels": n_px,
                    "suggested_bounds": [
                        max(0, int(xs.min()) - 4),
                        max(0, int(ys.min()) - 4),
                        min(self.shape[1], int(xs.max()) + 5),
                        min(self.shape[0], int(ys.max()) + 5),
                    ],
                },
            ))
        alerts.sort(key=lambda t: -t[0])
        return [a for _, a in alerts[:max_alerts]]

    def _find_faint_tangential_ridge_alerts(
        self,
        min_r_px: float = 7.0,
        max_r_px: float = 40.0,
        min_peak_ridge_snr: float = 5.5,
        min_span_deg: float = 18.0,
        max_alerts: int = 2,
    ) -> list[dict[str, Any]]:
        """Polar tangential-smoothed radial-ridge (-d2I/dr2) advisory scan for faint, thin arcs.

        Coherently integrates faint (~2-3 sigma/px) long tangential arcs along theta while
        suppressing compact round field galaxies and diffuse blobs. Never auto-outlines;
        surfaces suggested_bounds so Agent can extract_region(..., snr_thresh=1.6).
        """
        snr = self.residual_snr
        if snr is None or snr.shape != self.shape:
            return []
        cx, cy = self.fg_center_xy
        px_scale = max(self.pixel_scale_arcsec, 1e-4)
        n_r = int(round((max_r_px - min_r_px) / 0.5)) + 1
        r_grid = np.linspace(min_r_px, max_r_px, max(n_r, 10))
        th_grid = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False)
        RR, TT = np.meshgrid(r_grid, th_grid, indexing="ij")
        XX = cx + RR * np.cos(TT)
        YY = cy + RR * np.sin(TT)
        polar_snr = ndi.map_coordinates(np.nan_to_num(snr, nan=0.0), [YY, XX], order=1, mode="constant", cval=0.0)
        tang_smooth = ndi.gaussian_filter(polar_snr, sigma=(1.2, 3.5), mode=("nearest", "wrap"))
        ridge = -np.gradient(np.gradient(tang_smooth, axis=0), axis=0)
        quiet = ridge[r_grid >= max(min_r_px + 10.0, max_r_px - 10.0)]
        med = float(np.median(quiet)) if quiet.size else 0.0
        mad = float(np.median(np.abs(quiet - med))) if quiet.size else 1.0
        noise_std = max(1.4826 * mad, 1e-6)
        ridge_snr = (ridge - med) / noise_std

        cand = ((ridge_snr >= 3.2) & (tang_smooth >= 1.2)) | ((ridge_snr >= 5.0) & (tang_smooth >= 0.6))
        if not cand.any():
            return []
        lbl, n_comp = ndi.label(cand, structure=np.ones((3, 3)))
        existing = np.zeros(self.shape, dtype=bool)
        for det in self.detections.values():
            existing |= ndi.binary_dilation(det.mask, iterations=2)

        alerts: list[tuple[float, dict[str, Any]]] = []
        for idx in range(1, n_comp + 1):
            cm = lbl == idx
            if int(cm.sum()) < 8:
                continue
            th_bins = int(np.unique(np.where(cm)[1]).size)
            span_deg = th_bins * 2.0
            if span_deg < min_span_deg:
                continue
            pk_ridge = float(np.max(ridge_snr[cm]))
            if pk_ridge < min_peak_ridge_snr:
                continue
            xs = XX[cm]
            ys = YY[cm]
            ix = np.clip(np.round(xs).astype(int), 0, self.shape[1] - 1)
            iy = np.clip(np.round(ys).astype(int), 0, self.shape[0] - 1)
            covered_frac = float(np.mean(existing[iy, ix]))
            if covered_frac > 0.35:
                continue
            r_med = float(np.median(RR[cm]))
            alerts.append((
                pk_ridge,
                {
                    "xy": [round(float(np.median(xs)), 1), round(float(np.median(ys)), 1)],
                    "radius_arcsec": round(r_med * px_scale, 2),
                    "angular_span_deg": round(span_deg, 1),
                    "peak_ridge_snr": round(pk_ridge, 2),
                    "suggested_bounds": [
                        max(0, int(np.floor(xs.min())) - 4),
                        max(0, int(np.floor(ys.min())) - 4),
                        min(self.shape[1], int(np.ceil(xs.max())) + 5),
                        min(self.shape[0], int(np.ceil(ys.max())) + 5),
                    ],
                },
            ))
        alerts.sort(key=lambda t: -t[0])
        return [a for _, a in alerts[:max_alerts]]

    def export_contours(self) -> dict[str, Any]:
        """Export ordered closed contour pixel trajectories (native xy) for foreground and all detections."""
        return {
            "sample_id": self.sample.sample_id,
            "image_shape_hw": [int(self.shape[0]), int(self.shape[1])],
            "pixel_scale_arcsec": round(self.pixel_scale_arcsec, 4),
            "coordinate_frame": "native_pixel_xy_origin_lower_left",
            "foreground": {
                "center_xy": [round(self.fg_center_xy[0], 2), round(self.fg_center_xy[1], 2)],
                "pixels": int(self.fg_mask.sum()),
                "contours_xy": extract_mask_contours_xy(self.fg_mask),
            },
            "detections": [
                {
                    "id": det.id,
                    "kind": det.kind,
                    "notes": det.notes,
                    "pixels": int(det.mask.sum()),
                    "centroid_xy": det.metrics.get("centroid_xy"),
                    "radius_arcsec": det.metrics.get("radius_arcsec"),
                    "contours_xy": extract_mask_contours_xy(det.mask),
                }
                for det in self.detections.values()
            ],
        }

    def summary(self) -> dict[str, Any]:
        self._refresh_color_consistency()
        outer_alerts = self._find_outer_blue_excess_alerts()
        ridge_alerts = self._find_faint_tangential_ridge_alerts()

        # Relative Einstein-radius peripheral-FP & outer-FG-companion advisory flags
        inner_primary_radii = [
            float(det.metrics["radius_arcsec"])
            for det in self.detections.values()
            if det.metrics.get("radius_arcsec") is not None
            and float(det.metrics["radius_arcsec"]) <= 2.2
            and float(det.metrics.get("peak_snr", 0.0)) >= 6.0
            and (
                det.metrics.get("color_verdict") in ("PRIMARY_ARC", "MATCH_ARC", "BLUE_OTHER")
                or (det.metrics.get("dmag_vis_h") is not None and float(det.metrics["dmag_vis_h"]) <= -0.35)
                or det.metrics.get("arc_center_on_fg") is True
            )
            and (
                float(det.metrics.get("angular_span_deg", 0.0)) >= 25.0
                or det.metrics.get("arc_center_on_fg") is True
            )
        ]
        primary_inner_r = min(inner_primary_radii) if inner_primary_radii else None
        det_summaries: list[dict[str, Any]] = []
        for det in self.detections.values():
            entry = {"id": det.id, "kind": det.kind, "notes": det.notes, **det.metrics}
            r_det = float(det.metrics.get("radius_arcsec", 0.0) or 0.0)
            on_fg = det.metrics.get("arc_center_on_fg") is True
            if primary_inner_r is not None and r_det > max(2.4, 2.2 * primary_inner_r) and not on_fg:
                entry["far_outside_primary_ring_flag"] = True
            if r_det >= 2.0 and det.metrics.get("color_verdict") == "FG_COLOR_COMP" and not on_fg:
                entry["outer_fgcol_companion_flag"] = True
            det_summaries.append(entry)

        return {
            "sample_id": self.sample.sample_id,
            "image_shape_hw": list(self.shape),
            "foreground": {
                "center_xy": [round(self.fg_center_xy[0], 1), round(self.fg_center_xy[1], 1)],
                "pixels": int(self.fg_mask.sum()),
                "fg_reff_arcsec": round(estimate_fg_reff_px(self.fg_model, self.fg_center_xy[0], self.fg_center_xy[1]) * self.pixel_scale_arcsec, 2),
                "core_residual_max_snr": self._core_residual_max_snr(),
                "pixel_scale_arcsec": round(self.pixel_scale_arcsec, 4),
                "angular_radius_threshold_arcsec": round(self.angular_radius_threshold_arcsec, 2),
                "core_mask_radius_arcsec": round(self.core_mask_radius_arcsec, 2),
                "core_mask": dict(self.fg_core_params),
                **self.fg_params,
            },
            "detections": det_summaries,
            **({"outer_blue_excess_alerts": outer_alerts} if outer_alerts else {}),
            **({"faint_tangential_ridge_alerts": ridge_alerts} if ridge_alerts else {}),
            **({"mge_summary": self.last_mge_result.to_summary_dict()} if self.last_mge_result is not None else {}),
        }


def extract_mask_contours_xy(mask: np.ndarray) -> list[list[list[float]]]:
    """Extract ordered closed iso-contour trajectories in native pixel (x, y) coordinates."""
    arr = np.asarray(mask, dtype=bool)
    if not arr.any():
        return []
    from skimage.measure import find_contours

    padded = np.pad(arr.astype(np.float64), pad_width=1, mode="constant", constant_values=0.0)
    raw_contours = find_contours(padded, level=0.5)
    out: list[list[list[float]]] = []
    for c in raw_contours:
        if len(c) < 3:
            continue
        pts = [[round(float(col - 1.0), 2), round(float(row - 1.0), 2)] for row, col in c]
        out.append(pts)
    return out
