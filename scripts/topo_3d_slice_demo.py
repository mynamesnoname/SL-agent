"""3D contour-slicing (0D persistent homology + watershed) across all 4 Euclid FITS bands vs PSD ground truth."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy import ndimage as ndi
from skimage.segmentation import watershed
from psd_tools import PSDImage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


def load_psd_masks(psd_path: Path) -> dict[str, np.ndarray]:
    psd = PSDImage.open(psd_path)
    out = {}
    for layer in psd:
        if layer.is_group():
            continue
        if layer.name in ("fg", "arc", "image"):
            rgba = np.asarray(layer.composite(viewport=psd.viewbox).convert("RGBA"))
            out[layer.name] = np.flipud(rgba[:, :, 3] > 128)
    return out


def persistent_peaks_and_saddles(field: np.ndarray, min_height: float = 3.0, min_persistence: float = 1.2):
    """Exact 0D superlevel-set persistent homology (3D slicing from top to bottom).

    Returns list of peaks sorted by persistence:
      dict(y, x, birth, death, persistence, saddle_yx)
    """
    h, w = field.shape
    n = h * w
    flat = field.ravel()
    order = np.argsort(-flat, kind="mergesort")

    parent = np.full(n, -1, dtype=np.int32)
    root_peak = np.full(n, -1, dtype=np.int32)  # representative highest pixel index
    peaks_info: dict[int, dict] = {}

    def find(u: int) -> int:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    neigh = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

    for idx in order:
        val = float(flat[idx])
        if val < 1.0:
            break
        y, x = divmod(int(idx), w)
        adj_roots = set()
        for dy, dx in neigh:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w:
                nidx = ny * w + nx
                if parent[nidx] != -1:
                    adj_roots.add(find(nidx))

        if not adj_roots:
            # New local maximum (mountain peak born!)
            parent[idx] = idx
            root_peak[idx] = idx
            peaks_info[idx] = {
                "y": y,
                "x": x,
                "birth": val,
                "death": 0.0,
                "persistence": val,
                "saddle_yx": None,
            }
        else:
            # Sort adjacent components by their peak birth height (highest survives)
            sorted_roots = sorted(adj_roots, key=lambda r: -float(flat[root_peak[r]]))
            survivor = sorted_roots[0]
            parent[idx] = survivor
            for other in sorted_roots[1:]:
                # 'other' merges into 'survivor' at saddle pixel (y, x) with height 'val'
                pk = int(root_peak[other])
                peaks_info[pk]["death"] = val
                peaks_info[pk]["persistence"] = peaks_info[pk]["birth"] - val
                peaks_info[pk]["saddle_yx"] = (y, x)
                parent[other] = survivor

    kept = [
        info for info in peaks_info.values()
        if info["birth"] >= min_height and info["persistence"] >= min_persistence
    ]
    kept.sort(key=lambda d: (-d["birth"], -d["persistence"]))
    return kept


def iou_dice(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    inter = int((pred & gt).sum())
    union = int((pred | gt).sum())
    p_sum = int(pred.sum())
    g_sum = int(gt.sum())
    return {
        "pred_px": p_sum,
        "gt_px": g_sum,
        "inter_px": inter,
        "iou": round(inter / max(union, 1), 3),
        "dice": round(2.0 * inter / max(p_sum + g_sum, 1), 3),
        "precision": round(inter / max(p_sum, 1), 3),
        "recall": round(inter / max(g_sum, 1), 3),
    }


def main():
    sample_dir = Path("/Users/auhuf/code/sl-agent/SL-agent/data_extracted/train/A/102020539_NEG641383802490968352")
    fits_path = sample_dir / "102020539_NEG641383802490968352.fits"
    psd_path = sample_dir / "rgb_0.psd"
    out_dir = Path("/Users/auhuf/code/sl-agent/SL-agent/outputs/topo_3d_demo")
    out_dir.mkdir(parents=True, exist_ok=True)

    psd_masks = load_psd_masks(psd_path)
    gt_fg_full = psd_masks["fg"]
    gt_arc_full = psd_masks["arc"]

    # Crop 60x60 around center [120:180, 120:180]
    x0, x1, y0, y1 = 120, 180, 120, 180
    gt_fg = gt_fg_full[y0:y1, x0:x1]
    gt_arc = gt_arc_full[y0:y1, x0:x1]
    cx_loc, cy_loc = 150 - x0, 150 - y0

    bands = [
        ("VIS", "VIS_FLUX", "VIS_RMS", 0.7),
        ("NIR_Y", "NIR_Y_FLUX", "NIR_Y_RMS", 0.7),
        ("NIR_J", "NIR_J_FLUX", "NIR_J_RMS", 0.7),
        ("NIR_H", "NIR_H_FLUX", "NIR_H_RMS", 0.7),
    ]

    fig = plt.figure(figsize=(18, 12.5), dpi=135, facecolor="#111318")
    summary = {}

    with fits.open(fits_path, memmap=False) as hdul:
        for col, (bname, fkey, rkey, sigma) in enumerate(bands):
            flux = np.asarray(hdul[fkey].data, dtype=np.float64)
            rms = np.asarray(hdul[rkey].data, dtype=np.float64)
            # Estimate sky from outer annulus
            yy_f, xx_f = np.indices(flux.shape)
            sky_mask = np.hypot(xx_f - 150, yy_f - 150) > 80
            bg = float(np.median(flux[sky_mask & np.isfinite(flux)]))
            snr_full = (flux - bg) / np.maximum(np.where(np.isfinite(rms) & (rms > 0), rms, 1.0), 1e-8)

            snr = snr_full[y0:y1, x0:x1]
            smooth = ndi.gaussian_filter(snr, sigma=sigma)

            # 1. Exact 3D contour-slicing persistent peaks & saddles
            peaks = persistent_peaks_and_saddles(smooth, min_height=3.0, min_persistence=1.2)
            # Keep peaks within r <= 24 px of center
            local_peaks = [
                p for p in peaks
                if np.hypot(p["x"] - cx_loc, p["y"] - cy_loc) <= 24.0
            ]

            # Identify central FG peak (closest bright peak within 6px of center)
            fg_idx = None
            for i, p in enumerate(local_peaks):
                if np.hypot(p["x"] - cx_loc, p["y"] - cy_loc) <= 6.0:
                    fg_idx = i
                    break
            if fg_idx is None and local_peaks:
                fg_idx = 0

            # 2. Watershed basin reconstruction from significant peaks
            markers = np.zeros(smooth.shape, dtype=np.int32)
            for i, p in enumerate(local_peaks, start=1):
                markers[p["y"], p["x"]] = i
            support = smooth >= 2.5
            ws = watershed(-smooth, markers, mask=support, watershed_line=True) if local_peaks else np.zeros_like(markers)
            valley_lines = (ws == 0) & support

            fg_label = (fg_idx + 1) if fg_idx is not None else -1
            pred_fg = ws == fg_label
            # Restrict FG to core-connected high-SNR region or basin directly
            pred_arc = (ws > 0) & (ws != fg_label)

            # Metrics vs PSD
            m_fg = iou_dice(pred_fg, gt_fg)
            m_arc = iou_dice(pred_arc, gt_arc)
            # Also check total union (fg+arc) recovery
            m_union = iou_dice(pred_fg | pred_arc, gt_fg | gt_arc)

            summary[bname] = {
                "n_local_peaks": len(local_peaks),
                "peaks_native_xy": [
                    {
                        "x": p["x"] + x0,
                        "y": p["y"] + y0,
                        "birth_snr": round(p["birth"], 1),
                        "saddle_snr": round(p["death"], 1),
                        "persistence_snr": round(p["persistence"], 1),
                        "saddle_xy": [p["saddle_yx"][1] + x0, p["saddle_yx"][0] + y0] if p["saddle_yx"] else None,
                        "role": "FG" if (i == fg_idx) else "SIDE_PEAK",
                    }
                    for i, p in enumerate(local_peaks)
                ],
                "vs_psd_fg": m_fg,
                "vs_psd_arc": m_arc,
                "vs_psd_union": m_union,
            }

            extent = [x0, x1, y0, y1]
            # Row 1: 2D Contour Slices + Peaks & Saddles
            ax1 = fig.add_subplot(3, 4, col + 1, facecolor="#111318")
            disp = np.arcsinh(smooth / 3.0)
            ax1.imshow(disp, origin="lower", cmap="magma", extent=extent)
            levels = np.geomspace(2.5, max(float(smooth.max()), 5.0), 10)
            ax1.contour(smooth, levels=levels, colors="white", linewidths=0.6, alpha=0.65, extent=extent, origin="lower")
            for i, p in enumerate(local_peaks):
                px, py = p["x"] + x0, p["y"] + y0
                ax1.plot(px, py, "^", color="#00e5ff" if i == fg_idx else "#39ff14", ms=7, mec="black", mew=0.6)
                if p["saddle_yx"] is not None:
                    sy, sx = p["saddle_yx"]
                    ax1.plot(sx + x0, sy + y0, "v", color="#ff3b30", ms=5.5, mec="black", mew=0.5)
            ax1.set_title(f"{bname}: 2D Contour Slices\nPeaks={len(local_peaks)} (^FG/Side, vSaddle)", color="white", fontsize=9.5)
            ax1.tick_params(colors="#ccc", labelsize=7)

            # Row 2: 3D Terrain Surface
            ax2 = fig.add_subplot(3, 4, 4 + col + 1, projection="3d", facecolor="#111318")
            gx, gy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
            z = np.arcsinh(np.maximum(smooth, 0.0) / 2.0)
            ax2.plot_surface(gx, gy, z, cmap="magma", linewidth=0, antialiased=True, alpha=0.88)
            ax2.contour(gx, gy, z, zdir="z", offset=0.0, levels=8, cmap="cool", linewidths=0.7)
            ax2.set_zlim(0, max(float(z.max()) * 1.05, 1.0))
            ax2.view_init(elev=38, azim=-55)
            ax2.set_title(f"{bname}: 3D Flux Terrain", color="white", fontsize=9.5)
            ax2.tick_params(colors="#aaa", labelsize=6)
            for axis in (ax2.xaxis, ax2.yaxis, ax2.zaxis):
                axis.pane.fill = False

            # Row 3: Watershed Basins vs PSD Ground Truth
            ax3 = fig.add_subplot(3, 4, 8 + col + 1, facecolor="#111318")
            rgb_vis = np.zeros((*smooth.shape, 3), dtype=np.float32)
            # Base dim image
            norm_d = np.clip((disp - disp.min()) / max(disp.max() - disp.min(), 1e-6), 0, 1)
            rgb_vis[:, :, :] = norm_d[:, :, None] * 0.45
            # Overlay FG basin (blue) and Arc/side basins (green) and Valley lines (white)
            rgb_vis[pred_fg] = rgb_vis[pred_fg] * 0.4 + np.array([0.0, 0.65, 0.95]) * 0.6
            rgb_vis[pred_arc] = rgb_vis[pred_arc] * 0.4 + np.array([0.2, 0.95, 0.2]) * 0.6
            rgb_vis[valley_lines] = np.array([1.0, 1.0, 1.0])
            ax3.imshow(rgb_vis, origin="lower", extent=extent)
            # PSD Ground truth contours
            ax3.contour(gt_fg.astype(float), levels=[0.5], colors=["#00ffff"], linewidths=1.8, linestyles="--", extent=extent, origin="lower")
            ax3.contour(gt_arc.astype(float), levels=[0.5], colors=["#ff2e93"], linewidths=1.8, linestyles="-", extent=extent, origin="lower")
            ax3.set_title(
                f"{bname}: Watershed vs PSD GT\nFG IoU={m_fg['iou']:.2f} (Dice={m_fg['dice']:.2f}) | Arc IoU={m_arc['iou']:.2f} (Dice={m_arc['dice']:.2f})",
                color="white", fontsize=8.5,
            )
            ax3.tick_params(colors="#ccc", labelsize=7)

    fig.suptitle(
        "102020539_NEG641383802490968352 | 4-Band 3D Contour Slicing (Peak/Saddle/Watershed) vs PSD Annotation (Cyan--=FG, Pink=Arc)",
        color="white", fontsize=11, y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path = out_dir / "102020539_4band_topo_vs_psd.png"
    fig.savefig(fig_path, dpi=135, facecolor=fig.get_facecolor())
    plt.close(fig)

    (out_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Saved figure:", fig_path)


if __name__ == "__main__":
    main()
