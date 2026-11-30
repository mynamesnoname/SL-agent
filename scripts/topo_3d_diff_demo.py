"""Compare 3D contour-slicing (0D persistence + watershed) on:
1) VIS Raw
2) Cross-band color terrain: VIS - alpha * NIR_H
3) Elliptical-subtracted VIS Residual
against Photoshop PSD ground-truth annotations.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy import ndimage as ndi
from skimage.segmentation import watershed
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from sl_vision.io_utils import load_sample
from sl_vision.tools import LensToolbox
from topo_3d_slice_demo import iou_dice, load_psd_masks, persistent_peaks_and_saddles


def main():
    sample_dir = Path("/Users/auhuf/code/sl-agent/SL-agent/data_extracted/train/A/102020539_NEG641383802490968352")
    fits_path = sample_dir / "102020539_NEG641383802490968352.fits"
    psd_path = sample_dir / "rgb_0.psd"
    out_dir = Path("/Users/auhuf/code/sl-agent/SL-agent/outputs/topo_3d_demo")
    out_dir.mkdir(parents=True, exist_ok=True)

    psd_masks = load_psd_masks(psd_path)
    x0, x1, y0, y1 = 120, 180, 120, 180
    gt_fg = psd_masks["fg"][y0:y1, x0:x1]
    gt_arc = psd_masks["arc"][y0:y1, x0:x1]
    cx_loc, cy_loc = 150 - x0, 150 - y0

    with fits.open(fits_path, memmap=False) as hdul:
        vis = np.asarray(hdul["VIS_FLUX"].data, dtype=np.float64)
        vis_rms = np.asarray(hdul["VIS_RMS"].data, dtype=np.float64)
        nir_h = np.asarray(hdul["NIR_H_FLUX"].data, dtype=np.float64)
        nir_h_rms = np.asarray(hdul["NIR_H_RMS"].data, dtype=np.float64)

    yy_f, xx_f = np.indices(vis.shape)
    sky = np.hypot(xx_f - 150, yy_f - 150) > 80
    vis_bg = vis - float(np.median(vis[sky & np.isfinite(vis)]))
    nir_bg = nir_h - float(np.median(nir_h[sky & np.isfinite(nir_h)]))

    # Scale NIR_H to match VIS in central 3px foreground core
    core = np.hypot(xx_f - 150, yy_f - 150) <= 3.0
    alpha = float(np.sum(vis_bg[core]) / max(float(np.sum(nir_bg[core])), 1e-8))
    diff_flux = vis_bg - alpha * nir_bg
    diff_rms = np.sqrt(vis_rms ** 2 + (alpha * nir_h_rms) ** 2)
    diff_snr = diff_flux / np.maximum(diff_rms, 1e-8)

    # Also compute VIS Raw SNR and Elliptical Foreground Residual SNR
    vis_snr = vis_bg / np.maximum(vis_rms, 1e-8)
    sample = load_sample(sample_dir, category="A")
    tb = LensToolbox(sample)
    tb.auto_init()
    res_snr = tb.residual_snr

    planes = [
        ("VIS Raw (No Sub)", vis_snr[y0:y1, x0:x1], True),
        (f"VIS - {alpha:.2f}*NIR_H (Color Diff)", diff_snr[y0:y1, x0:x1], False),
        ("VIS Elliptical Residual", res_snr[y0:y1, x0:x1], False),
    ]

    fig = plt.figure(figsize=(15.5, 12.5), dpi=135, facecolor="#111318")
    summary = {"alpha_vis_over_nirh": round(alpha, 4), "planes": {}}

    for col, (title, snr_crop, has_fg_peak) in enumerate(planes):
        smooth = ndi.gaussian_filter(snr_crop, sigma=0.7)
        peaks = persistent_peaks_and_saddles(smooth, min_height=2.8, min_persistence=1.0)
        local_peaks = [p for p in peaks if np.hypot(p["x"] - cx_loc, p["y"] - cy_loc) <= 22.0]

        markers = np.zeros(smooth.shape, dtype=np.int32)
        for i, p in enumerate(local_peaks, start=1):
            markers[p["y"], p["x"]] = i

        support = smooth >= 2.2
        ws = watershed(-smooth, markers, mask=support, watershed_line=True) if local_peaks else np.zeros_like(markers)
        valleys = (ws == 0) & support

        if has_fg_peak:
            fg_idx = next((i for i, p in enumerate(local_peaks) if np.hypot(p["x"] - cx_loc, p["y"] - cy_loc) <= 5.0), 0)
            fg_label = fg_idx + 1
            pred_arc = (ws > 0) & (ws != fg_label)
            pred_fg = ws == fg_label
        else:
            # In foreground-subtracted planes, exclude tiny core residual peaks (r <= 3.5px) from arc
            arc_labels = [
                i + 1 for i, p in enumerate(local_peaks)
                if np.hypot(p["x"] - cx_loc, p["y"] - cy_loc) > 3.5
            ]
            pred_arc = np.isin(ws, arc_labels)
            pred_fg = tb.fg_mask[y0:y1, x0:x1]

        m_arc = iou_dice(pred_arc, gt_arc)
        m_fg = iou_dice(pred_fg, gt_fg)

        summary["planes"][title] = {
            "n_local_peaks": len(local_peaks),
            "peaks": [
                {
                    "x": p["x"] + x0,
                    "y": p["y"] + y0,
                    "birth_snr": round(p["birth"], 1),
                    "saddle_snr": round(p["death"], 1),
                    "persistence": round(p["persistence"], 1),
                    "r_from_center": round(float(np.hypot(p["x"] - cx_loc, p["y"] - cy_loc)), 1),
                }
                for p in local_peaks
            ],
            "vs_psd_arc": m_arc,
            "vs_psd_fg": m_fg,
        }

        extent = [x0, x1, y0, y1]
        disp = np.arcsinh(smooth / 3.0)

        # Row 1: 2D Contours + Peaks/Saddles
        ax1 = fig.add_subplot(3, 3, col + 1, facecolor="#111318")
        ax1.imshow(disp, origin="lower", cmap="magma", extent=extent)
        levels = np.geomspace(2.2, max(float(smooth.max()), 5.0), 10)
        ax1.contour(smooth, levels=levels, colors="white", linewidths=0.65, alpha=0.65, extent=extent, origin="lower")
        for i, p in enumerate(local_peaks):
            px, py = p["x"] + x0, p["y"] + y0
            is_core = np.hypot(p["x"] - cx_loc, p["y"] - cy_loc) <= 3.5
            ax1.plot(px, py, "^", color="#00e5ff" if is_core else "#39ff14", ms=7, mec="black", mew=0.6)
            if p["saddle_yx"] is not None:
                sy, sx = p["saddle_yx"]
                ax1.plot(sx + x0, sy + y0, "v", color="#ff3b30", ms=5.5, mec="black", mew=0.5)
        ax1.set_title(f"{title}\nPeaks={len(local_peaks)} (^Peak, vSaddle)", color="white", fontsize=9.5)
        ax1.tick_params(colors="#ccc", labelsize=7)

        # Row 2: 3D Terrain
        ax2 = fig.add_subplot(3, 3, 3 + col + 1, projection="3d", facecolor="#111318")
        gx, gy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        z = np.arcsinh(np.maximum(smooth, 0.0) / 2.0)
        ax2.plot_surface(gx, gy, z, cmap="magma", linewidth=0, antialiased=True, alpha=0.88)
        ax2.contour(gx, gy, z, zdir="z", offset=0.0, levels=8, cmap="cool", linewidths=0.7)
        ax2.set_zlim(0, max(float(z.max()) * 1.05, 1.0))
        ax2.view_init(elev=38, azim=-55)
        ax2.set_title(f"{title}: 3D Terrain", color="white", fontsize=9.5)
        ax2.tick_params(colors="#aaa", labelsize=6)
        for axis in (ax2.xaxis, ax2.yaxis, ax2.zaxis):
            axis.pane.fill = False

        # Row 3: Watershed Arc Reconstruction vs PSD GT
        ax3 = fig.add_subplot(3, 3, 6 + col + 1, facecolor="#111318")
        rgb_vis = np.zeros((*smooth.shape, 3), dtype=np.float32)
        norm_d = np.clip((disp - disp.min()) / max(disp.max() - disp.min(), 1e-6), 0, 1)
        rgb_vis[:, :, :] = norm_d[:, :, None] * 0.45
        rgb_vis[pred_arc] = rgb_vis[pred_arc] * 0.35 + np.array([0.2, 0.95, 0.2]) * 0.65
        rgb_vis[valleys] = np.array([1.0, 1.0, 1.0])
        ax3.imshow(rgb_vis, origin="lower", extent=extent)
        ax3.contour(gt_fg.astype(float), levels=[0.5], colors=["#00ffff"], linewidths=1.7, linestyles="--", extent=extent, origin="lower")
        ax3.contour(gt_arc.astype(float), levels=[0.5], colors=["#ff2e93"], linewidths=1.8, linestyles="-", extent=extent, origin="lower")
        ax3.set_title(
            f"Arc vs PSD (Pink=GT, Green=Pred)\nIoU={m_arc['iou']:.3f} | Dice={m_arc['dice']:.3f} | P={m_arc['precision']:.2f} R={m_arc['recall']:.2f}",
            color="white", fontsize=8.8,
        )
        ax3.tick_params(colors="#ccc", labelsize=7)

    fig.suptitle(
        "102020539_NEG641383802490968352 | 3D Contour Slicing: VIS Raw vs Cross-Band Color Diff (VIS - a*NIR_H) vs Elliptical Residual",
        color="white", fontsize=11, y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path = out_dir / "102020539_3d_color_diff_vs_psd.png"
    fig.savefig(fig_path, dpi=135, facecolor=fig.get_facecolor())
    plt.close(fig)

    (out_dir / "diff_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Saved figure:", fig_path)


if __name__ == "__main__":
    main()
