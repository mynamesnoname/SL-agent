"""Diagnostic and final outline visualization rendering for LLM vision and human presentation."""
from __future__ import annotations

from pathlib import Path
import threading
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy import ndimage as ndi

from .io_utils import load_rgb_array
from .tools import LensToolbox

_RENDER_LOCK = threading.Lock()

KIND_COLORS = {
    "arc": "#39ff14",                    # bright lime green
    "counter_image": "#ff9f1c",          # vivid orange
    "einstein_cross_component": "#ff2e93",  # magenta
    "other_lensed_image": "#ffd166",     # warm yellow-gold
}
FG_COLOR = "#00e5ff"  # cyan


def _arcsinh_norm(arr: np.ndarray, rms: np.ndarray, lo: float = -0.5, hi: float = 3.0) -> np.ndarray:
    scale = float(np.median(rms[np.isfinite(rms) & (rms > 0)])) if np.any(rms > 0) else 1.0
    v = np.arcsinh(arr / max(scale * 2.0, 1e-8))
    return np.clip((v - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


def _crop_bounds(toolbox: LensToolbox, half_size: int = 70) -> tuple[int, int, int, int]:
    h, w = toolbox.shape
    cx, cy = toolbox.fg_center_xy
    x0 = max(0, int(round(cx)) - half_size)
    x1 = min(w, int(round(cx)) + half_size)
    y0 = max(0, int(round(cy)) - half_size)
    y1 = min(h, int(round(cy)) + half_size)
    # Expand if any detection lies outside
    for det in toolbox.detections.values():
        if det.mask.any():
            ys, xs = np.where(det.mask)
            x0 = min(x0, max(0, int(xs.min()) - 10))
            x1 = max(x1, min(w, int(xs.max()) + 10))
            y0 = min(y0, max(0, int(ys.min()) - 10))
            y1 = max(y1, min(h, int(ys.max()) + 10))
    return x0, y0, x1, y1


def _draw_contours(ax, mask: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: str, lw: float = 1.6, ls: str = "-"):
    sub = mask[y0:y1, x0:x1].astype(float)
    if sub.any():
        ax.contour(sub, levels=[0.5], colors=[color], linewidths=lw, linestyles=ls, extent=[x0, x1, y0, y1], origin="lower")


def render_iteration_panel(
    toolbox: LensToolbox,
    out_path: Path,
    iteration: int,
    half_size: int = 70,
    title_suffix: str = "",
) -> Path:
    """Render 4-panel diagnostic & outline image with native xy coordinates for LLM vision."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = _crop_bounds(toolbox, half_size=half_size)
    cx, cy = toolbox.fg_center_xy

    raw_disp = _arcsinh_norm(toolbox.bg_sub, toolbox.rms, lo=-0.4, hi=3.2)
    res_disp = _arcsinh_norm(toolbox.residual, toolbox.rms, lo=-0.8, hi=2.2)

    with _RENDER_LOCK:
        has_bex = getattr(toolbox, "blue_excess_snr", None) is not None and toolbox.blue_excess_snr.shape == toolbox.shape
        n_panels = 5 if has_bex else 4
        fig = Figure(figsize=(19.5 if has_bex else 16.0, 4.3), dpi=130, facecolor="#111318")
        FigureCanvasAgg(fig)
        axes = fig.subplots(1, n_panels)
        for ax in axes:
            ax.set_facecolor("#111318")
            ax.tick_params(colors="#cccccc", labelsize=7)
            for spine in ax.spines.values():
                spine.set_color("#444a55")

        extent = [x0, x1, y0, y1]

        # Panel 1: VIS Raw
        axes[0].imshow(raw_disp[y0:y1, x0:x1], origin="lower", cmap="gray", extent=extent)
        axes[0].plot(cx, cy, "+", color=FG_COLOR, ms=7, mew=1.2)
        axes[0].grid(color="#3a404d", alpha=0.45, linestyle=":")
        axes[0].set_title("1. VIS Raw (arcsinh)", color="white", fontsize=9)

        # Draw angular-radius threshold circle (e.g. 3.0") on Panel 2 (Residual), Blue Excess, and Outlines
        r_thr_arcsec = float(getattr(toolbox, "angular_radius_threshold_arcsec", 3.0))
        px_scale = max(float(getattr(toolbox, "pixel_scale_arcsec", 0.10)), 1e-4)
        r_thr_px = r_thr_arcsec / px_scale
        theta_c = np.linspace(0.0, 2.0 * np.pi, 180)
        cx_circ = cx + r_thr_px * np.cos(theta_c)
        cy_circ = cy + r_thr_px * np.sin(theta_c)

        # Panel 2: VIS Residual (high contrast, with tight PSF nucleus cleanly masked if enabled)
        core_mask = getattr(toolbox, "fg_core_mask", None)
        has_core_mask = core_mask is not None and core_mask.shape == toolbox.shape and bool(core_mask.any())
        if has_core_mask:
            res_sub = np.ma.masked_where(core_mask[y0:y1, x0:x1], res_disp[y0:y1, x0:x1])
            cmap_res = matplotlib.colormaps["magma"].with_extremes(bad="#090b10")
            cmap_ov = matplotlib.colormaps["inferno"].with_extremes(bad=(0.035, 0.043, 0.063, 0.0))
        else:
            res_sub = res_disp[y0:y1, x0:x1]
            cmap_res = "magma"
            cmap_ov = "inferno"

        axes[1].imshow(res_sub, origin="lower", cmap=cmap_res, extent=extent)
        if has_core_mask:
            _draw_contours(axes[1], core_mask, x0, y0, x1, y1, color=FG_COLOR, lw=0.9, ls=":")
        axes[1].plot(cx, cy, "+", color=FG_COLOR, ms=7, mew=1.2)
        if r_thr_arcsec > 0:
            axes[1].plot(cx_circ, cy_circ, color="#ffb703", lw=1.0, ls="--", alpha=0.8)
            axes[1].text(cx + r_thr_px * 0.72, cy + r_thr_px * 0.72, f"{r_thr_arcsec:.1f}\"",
                         color="#ffb703", fontsize=7.5, fontweight="bold",
                         bbox=dict(facecolor="#000000", alpha=0.5, edgecolor="none", pad=0.6))
        axes[1].grid(color="#666c7a", alpha=0.4, linestyle=":")
        core_params = getattr(toolbox, "fg_core_params", None) or {}
        if has_core_mask and core_params.get("mode") == "gaussian_3sigma":
            a_s = float(core_params.get("semi_major_arcsec", 0.45))
            b_s = float(core_params.get("semi_minor_arcsec", 0.45))
            ns = float(core_params.get("n_sigma", 3.0))
            core_tag = f", {ns:.1f}σ({a_s:.2f}×{b_s:.2f}\")"
        else:
            r_core_arcsec = float(getattr(toolbox, "core_mask_radius_arcsec", 0.0))
            core_tag = f", Core<={r_core_arcsec:.2f}\"" if has_core_mask and r_core_arcsec > 0 else ""
        thr_tag = f"Dashed={r_thr_arcsec:.1f}\"" if r_thr_arcsec > 0 else "No R-Cap"
        axes[1].set_title(f"2. Residual ({thr_tag}{core_tag})", color="white", fontsize=8.5)

        if has_bex:
            # Panel 3: RingFinder PSF-Matched Color Excess (symmetric [-8, +8] centered at 0=white
            # so both blue star-forming arcs [+SNR] and high-z red lensed sources [-SNR] pop cleanly)
            bex_sub = np.clip(toolbox.blue_excess_snr[y0:y1, x0:x1], -8.0, 8.0)
            axes[2].imshow(bex_sub, origin="lower", cmap="RdBu", extent=extent, vmin=-8.0, vmax=8.0)
            axes[2].plot(cx, cy, "+", color="black", ms=7, mew=1.2)
            if r_thr_arcsec > 0:
                axes[2].plot(cx_circ, cy_circ, color="#ffb703", lw=1.0, ls="--", alpha=0.85)
            axes[2].grid(color="#4a5060", alpha=0.35, linestyle=":")
            cw = getattr(toolbox, "color_workbench", None)
            bex_bands = getattr(cw, "blue_excess_bands", []) if cw is not None else []
            bex_label = "VIS-YJH 4-Band" if len(bex_bands) >= 2 else "VIS-αH"
            axes[2].set_title(f"3. RingFinder Blue Excess ({bex_label})", color="white", fontsize=8.5)
            ax_rgb, ax_ov = axes[3], axes[4]
            rgb_idx, ov_idx = 4, 5
        else:
            ax_rgb, ax_ov = axes[2], axes[3]
            rgb_idx, ov_idx = 3, 4

        # RGB Color (or FG model if no RGB)
        if toolbox.sample.rgb_paths:
            rgb = load_rgb_array(toolbox.sample.rgb_paths[0])
            if rgb.shape[:2] == toolbox.shape:
                rgb_aligned = np.flipud(rgb)
                ax_rgb.imshow(rgb_aligned[y0:y1, x0:x1], origin="lower", extent=extent)
            else:
                ax_rgb.imshow(rgb)
            ax_rgb.set_title(f"{rgb_idx}. RGB Color Context", color="white", fontsize=9)
        else:
            fg_disp = _arcsinh_norm(toolbox.fg_model, toolbox.rms, lo=-0.2, hi=3.2)
            ax_rgb.imshow(fg_disp[y0:y1, x0:x1], origin="lower", cmap="viridis", extent=extent)
            ax_rgb.set_title(f"{rgb_idx}. Foreground Model", color="white", fontsize=9)
        ax_rgb.grid(color="#3a404d", alpha=0.35, linestyle=":")

        # Outlined Overlay (FG + Arc + Other Images)
        ax_ov.imshow(raw_disp[y0:y1, x0:x1], origin="lower", cmap="gray", extent=extent, alpha=0.75)
        ax_ov.imshow(res_sub, origin="lower", cmap=cmap_ov, extent=extent, alpha=0.35)
        if r_thr_arcsec > 0:
            ax_ov.plot(cx_circ, cy_circ, color="#ffb703", lw=1.1, ls="--", alpha=0.85)
            ax_ov.text(cx + r_thr_px * 0.72, cy + r_thr_px * 0.72, f"{r_thr_arcsec:.1f}\"",
                       color="#ffb703", fontsize=7.5, fontweight="bold",
                       bbox=dict(facecolor="#000000", alpha=0.55, edgecolor="none", pad=0.6))
        _draw_contours(ax_ov, toolbox.fg_mask, x0, y0, x1, y1, color=FG_COLOR, lw=1.4, ls="--")
        ax_ov.plot(cx, cy, "+", color=FG_COLOR, ms=8, mew=1.5)
        ax_ov.text(cx + 2, cy + 2, "FG", color=FG_COLOR, fontsize=7.5, fontweight="bold",
                   bbox=dict(facecolor="#000000", alpha=0.5, edgecolor="none", pad=0.8))

        for det in toolbox.detections.values():
            color = KIND_COLORS.get(det.kind, "#ffd166")
            _draw_contours(ax_ov, det.mask, x0, y0, x1, y1, color=color, lw=1.7, ls="-")
            cxy = det.metrics.get("centroid_xy")
            if cxy:
                short_kind = {
                    "arc": "arc",
                    "counter_image": "c-img",
                    "einstein_cross_component": "cross",
                    "other_lensed_image": "img",
                }.get(det.kind, "img")
                is_outer_gal = bool(det.metrics.get("outside_lens_radius_flag"))
                c_verdict = det.metrics.get("color_verdict")
                is_fg_col = c_verdict == "FG_COLOR_COMP"
                is_blue_match = c_verdict in ("PRIMARY_ARC", "MATCH_ARC")
                is_gal_flag = is_outer_gal or is_fg_col or (
                    bool(det.metrics.get("interloper_galaxy_flag")) and det.kind in ("arc", "other_lensed_image") and not is_blue_match
                )
                if is_outer_gal:
                    tag = f"{det.id}:gal(>{r_thr_arcsec:.1f}\")"
                elif is_fg_col:
                    tag = f"{det.id}:{short_kind}?fgcol"
                elif is_gal_flag:
                    tag = f"{det.id}:{short_kind}?gal"
                else:
                    tag = f"{det.id}:{short_kind}"
                ax_ov.text(
                    cxy[0] + 1.5, cxy[1] + 1.5, tag,
                    color="#ffee58" if is_gal_flag else color, fontsize=7.2, fontweight="bold",
                    bbox=dict(facecolor="#000000", alpha=0.6, edgecolor="#ffee58" if is_gal_flag else "none", lw=0.7, pad=0.8),
                )
                acxy = det.metrics.get("arc_center_xy")
                if det.kind == "arc" and acxy is not None and det.metrics.get("arc_fit_status") == "curved_fit":
                    ax_c, ay_c = float(acxy[0]), float(acxy[1])
                    if x0 <= ax_c <= x1 and y0 <= ay_c <= y1:
                        on_fg = bool(det.metrics.get("arc_center_on_fg"))
                        c_col = "#39ff14" if on_fg else "#ff3b30"
                        ax_ov.plot([cxy[0], ax_c], [cxy[1], ay_c], color=c_col, lw=0.9, ls=":", alpha=0.85)
                        ax_ov.plot(ax_c, ay_c, "x", color=c_col, ms=6.5, mew=1.5)
        ax_ov.grid(color="#555b68", alpha=0.35, linestyle=":")
        ax_ov.set_title(f"{ov_idx}. Outlines (Cyan=FG, Green=Arc, ×=ArcCtr)", color="white", fontsize=8.5)

        fig.suptitle(
            f"{toolbox.sample.sample_id} | Iter {iteration} | FG=({cx:.0f},{cy:.0f}) | Detections={len(toolbox.detections)} {title_suffix}",
            color="white", fontsize=10, y=0.98,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(out_path, dpi=130, facecolor=fig.get_facecolor())
        fig.clear()
    return out_path


def render_raw_fg_locator_panel(
    sample: Any,
    out_path: Path,
    crop_half: int = 75,
) -> Path:
    """Render a clean 2-panel raw VIS + RGB image (no '+' or masks) for Stage-0 FG identification."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(sample.data, dtype=np.float64)
    h, w = data.shape
    cx, cy = w / 2.0, h / 2.0
    x0 = max(0, int(round(cx)) - crop_half)
    x1 = min(w, int(round(cx)) + crop_half)
    y0 = max(0, int(round(cy)) - crop_half)
    y1 = min(h, int(round(cy)) + crop_half)
    extent = [x0, x1, y0, y1]
    bg = float(np.median(data))
    rms = np.maximum(np.asarray(sample.rms, dtype=np.float64), 1e-8)
    raw_disp = _arcsinh_norm(data - bg, rms, lo=-0.4, hi=3.2)

    with _RENDER_LOCK:
        has_rgb = bool(getattr(sample, "rgb_paths", None))
        ncols = 2 if has_rgb else 1
        fig = Figure(figsize=(5.2 * ncols, 5.2), dpi=130, facecolor="#111318")
        FigureCanvasAgg(fig)
        axes = fig.subplots(1, ncols)
        if ncols == 1:
            axes = [axes]
        for ax in axes:
            ax.set_facecolor("#111318")
            ax.tick_params(colors="#d0d4dc", labelsize=8)
            for sp in ax.spines.values():
                sp.set_color("#3a3f4b")

        axes[0].imshow(raw_disp[y0:y1, x0:x1], origin="lower", cmap="gray", extent=extent)
        axes[0].grid(color="#555b68", alpha=0.4, linestyle=":")
        axes[0].set_title("1. VIS Raw (arcsinh, native xy grid)", color="white", fontsize=9.5)

        if has_rgb:
            rgb = np.flipud(load_rgb_array(sample.rgb_paths[0]))
            rh, rw = rgb.shape[:2]
            if (rh, rw) == (h, w):
                rgb_sub = rgb[y0:y1, x0:x1]
                axes[1].imshow(rgb_sub, origin="lower", extent=extent)
            else:
                axes[1].imshow(rgb, origin="lower", extent=[0, w, 0, h])
                axes[1].set_xlim(x0, x1)
                axes[1].set_ylim(y0, y1)
            axes[1].grid(color="#555b68", alpha=0.4, linestyle=":")
            axes[1].set_title("2. RGB Color Context (locate main lens FG)", color="white", fontsize=9.5)

        fig.suptitle(
            f"{sample.sample_id} | Stage 0: Identify Foreground Lens Galaxy (Unanchored Raw View)",
            color="white", fontsize=10.5, y=0.98,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(out_path, dpi=130, facecolor=fig.get_facecolor())
        fig.clear()
    return out_path
