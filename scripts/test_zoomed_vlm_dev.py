"""WP-012 Path 3: Render 6"x6" zoomed core-crop 4-panel images and evaluate v6_zoom on 24 Train-dev samples."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sl_vision.io_utils import load_rgb_array, load_sample
from sl_vision.llm_client import DeepSeekVisionClient
from sl_vision.vlm_veto import VLM_FEATURE_KEYS, VLMRedFlagScorer
from tune_vlm_veto import get_train_dev_keys


def render_6arcsec_zoom_panel(sample_dir: Path, state_path: Path, out_path: Path) -> Path:
    """Render a crisp 6"x6" (60x60 px) 4-panel core closeup: VIS, VIS-FG Residual, Blue-Excess, RGB."""
    sample = load_sample(sample_dir)
    state = json.loads(state_path.read_text(encoding="utf-8"))
    fg = state.get("foreground") or {}
    cxy = fg.get("center_xy") or [sample.data.shape[1] / 2.0, sample.data.shape[0] / 2.0]
    cx, cy = float(cxy[0]), float(cxy[1])
    px_scale = max(float(fg.get("pixel_scale_arcsec") or sample.pixel_scale_arcsec or 0.10), 1e-4)

    vis = sample.data
    rms = sample.rms
    h, w = vis.shape
    half = max(25, int(round(3.0 / px_scale)))  # 3.0" half-width => 6.0"x6.0" total
    x0 = max(0, int(round(cx)) - half)
    x1 = min(w, int(round(cx)) + half)
    y0 = max(0, int(round(cy)) - half)
    y1 = min(h, int(round(cy)) + half)

    # Azimuthal-median foreground subtraction for clean core residual
    yy, xx = np.indices((h, w), dtype=np.float64)
    r_px = np.hypot(xx - cx, yy - cy)
    bg = float(np.median(vis[r_px >= 50])) if (r_px >= 50).any() else float(np.median(vis))
    vis_sub = vis - bg
    res = vis_sub.copy()
    for rb in range(1, half + 15):
        m = (r_px >= rb - 0.5) & (r_px < rb + 0.5)
        if m.any():
            res[m] -= float(np.median(vis_sub[m]))
    res_snr = res / np.maximum(rms, 1e-8)

    # Blue-excess proxy (VIS - alpha * NIR_H)
    nir_h = sample.extra_bands.get("NIR_H")
    bex = res_snr
    if nir_h is not None and nir_h.shape == vis.shape:
        h_bg = float(np.median(nir_h[r_px >= 50])) if (r_px >= 50).any() else float(np.median(nir_h))
        h_sub = nir_h - h_bg
        core = r_px <= 8.0
        fv = float(np.sum(np.maximum(vis_sub[core], 0.0)))
        fh = float(np.sum(np.maximum(h_sub[core], 0.0)))
        if fh > 1e-9 and fv > 1e-9:
            bex = (vis_sub - (fv / fh) * h_sub) / np.maximum(rms, 1e-8)

    # Crop all 4 panels
    vis_c = vis_sub[y0:y1, x0:x1]
    res_c = res_snr[y0:y1, x0:x1]
    bex_c = bex[y0:y1, x0:x1]
    lcx, lcy = cx - x0, cy - y0

    rgb_c = None
    if sample.rgb_paths:
        rgb = load_rgb_array(sample.rgb_paths[0])
        # RGB PNG has origin top-left; flip vertically to match FITS origin lower-left
        rgb_flip = rgb[::-1, :, :]
        if rgb_flip.shape[0] == h and rgb_flip.shape[1] == w:
            rgb_c = rgb_flip[y0:y1, x0:x1]
        else:
            rh, rw = rgb_flip.shape[:2]
            ry0, ry1 = int(y0 * rh / h), int(y1 * rh / h)
            rx0, rx1 = int(x0 * rw / w), int(x1 * rw / w)
            rgb_c = rgb_flip[ry0:ry1, rx0:rx1]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), facecolor="#111318")
    r1 = 1.0 / px_scale
    r2 = 2.0 / px_scale

    # Panel 1: VIS arcsinh
    s_vis = np.arcsinh(vis_c / max(float(np.percentile(np.abs(vis_c), 70)), 1e-6))
    axes[0].imshow(s_vis, origin="lower", cmap="gray", interpolation="nearest")
    axes[0].set_title('1. VIS Raw 6"×6" Zoom', color="white", fontsize=10)

    # Panel 2: Residual SNR
    axes[1].imshow(res_c, origin="lower", cmap="magma", vmin=-2.0, vmax=12.0, interpolation="nearest")
    axes[1].set_title('2. VIS-FG Residual 6"×6"', color="white", fontsize=10)

    # Panel 3: Blue-Excess SNR
    axes[2].imshow(bex_c, origin="lower", cmap="RdBu", vmin=-6.0, vmax=10.0, interpolation="nearest")
    axes[2].set_title('3. Blue-Excess (VIS-H) 6"×6"', color="white", fontsize=10)

    # Panel 4: RGB
    if rgb_c is not None and rgb_c.size > 0:
        axes[3].imshow(rgb_c, origin="lower", extent=[0, vis_c.shape[1], 0, vis_c.shape[0]], interpolation="nearest")
    else:
        axes[3].imshow(s_vis, origin="lower", cmap="viridis")
    axes[3].set_title('4. RGB Color 6"×6" Zoom', color="white", fontsize=10)

    for ax in axes:
        ax.plot(lcx, lcy, "+", color="cyan", markersize=8, markeredgewidth=1.2)
        ax.add_patch(Circle((lcx, lcy), r1, fill=False, edgecolor="#00e5ff", linestyle="--", linewidth=0.9, alpha=0.8))
        ax.add_patch(Circle((lcx, lcy), r2, fill=False, edgecolor="#ffb300", linestyle=":", linewidth=0.9, alpha=0.8))
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(f'{sample.sample_id} | 6"×6" Core Zoom (Cyan=1.0", Amber=2.0")', color="white", fontsize=11)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def main() -> None:
    ext = json.loads(Path("outputs/extended_features_4class.json").read_text(encoding="utf-8"))
    ext_train = ext["train"]
    dev_keys = get_train_dev_keys(ext_train)

    zoom_dir = Path("outputs/vlm_veto_tune/zoom_6arcsec")
    zoom_dir.mkdir(parents=True, exist_ok=True)
    out_file = Path("outputs/vlm_veto_tune/dev_v6_zoom.json")
    existing: dict[str, dict] = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {}

    # Render all 24 zoomed 6"x6" panels first
    zoom_paths: dict[str, Path] = {}
    for k in dev_keys:
        rec = ext_train[k]
        cat, sid = rec["category"], rec["sample_id"]
        sdir = Path("data_extracted_full/train") / cat / sid
        if not sdir.exists():
            from sl_vision.paths import DEFAULT_UNSUCCESS_DIR
            sdir = DEFAULT_UNSUCCESS_DIR / sid
        rdir = Path("outputs/full_train_v10") / k
        r = json.loads((rdir / "result.json").read_text(encoding="utf-8"))
        st_path = rdir / f"state_{r.get('best_iteration', 0)}.json"
        zp = zoom_dir / f"{k}_zoom6.png"
        if not zp.exists():
            render_6arcsec_zoom_panel(sdir, st_path, zp)
        zoom_paths[k] = zp

    todo = [k for k in dev_keys if k not in existing]
    print(f"[VLM Tune v6_zoom] Dev set={len(dev_keys)}, cached={len(existing)}, todo={len(todo)}")

    if todo:
        def _worker(key: str) -> tuple[str, dict]:
            client = DeepSeekVisionClient()
            scorer = VLMRedFlagScorer(client, prompt_version="v6_zoom")
            panel_path = Path("outputs/full_train_v10") / key / "final_outline.png"
            res = scorer.score_sample(panel_path, ext_train[key]["features"], extra_image_paths=[zoom_paths[key]])
            res["category"] = ext_train[key]["category"]
            return key, res

        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = {ex.submit(_worker, k): k for k in todo}
            for fut in as_completed(futs):
                k = futs[fut]
                try:
                    key, res = fut.result()
                    existing[key] = res
                    out_file.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
                    print(f"  done {key} ({res['category']}): score={res['lens_authenticity_score']} | {res['impostor_type']} | {res['reason'][:50]}")
                except Exception as exc:
                    print(f"  ERROR {k}: {exc}")

    # Compare v6_zoom vs v1 on the exact same 24 Train-dev samples + blend with Exp A+
    rows = [(k, existing[k]) for k in dev_keys if k in existing]
    y_lens = np.array([1 if r["category"] != "unsuccess" else 0 for _, r in rows])
    scores = np.array([float(r["lens_authenticity_score"]) for _, r in rows])
    auc = float(roc_auc_score(y_lens, scores))

    print(f"\n=== TRAIN-DEV REPORT (v6_zoom, n={len(rows)}) ===")
    print(f"lens_authenticity_score ROC-AUC (Lens vs Unsuccess): {auc:.3f} (vs v1: 0.657)")
    for cat in ("A", "B", "C", "unsuccess"):
        vals = [float(r["lens_authenticity_score"]) for _, r in rows if r["category"] == cat]
        if vals:
            print(f"  {cat:<10} mean={np.mean(vals):.2f}, med={np.median(vals):.2f}, min={np.min(vals):.1f}, max={np.max(vals):.1f}")
    for fk in VLM_FEATURE_KEYS:
        fv = np.array([float(r[fk]) for _, r in rows])
        f_auc = float(roc_auc_score(y_lens, fv)) if len(set(fv)) > 1 else 0.5
        print(f"  {fk:<32} AUC={f_auc:.3f}")


if __name__ == "__main__":
    main()
