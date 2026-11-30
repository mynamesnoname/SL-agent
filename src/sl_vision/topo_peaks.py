"""3D contour-slicing (0D superlevel-set persistent homology + watershed) for VIS peak/valley extraction."""
from __future__ import annotations

from typing import Any
import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed


def persistent_peaks_and_saddles(
    field: np.ndarray,
    min_height: float = 2.8,
    min_persistence: float = 1.2,
    floor: float = 1.0,
) -> list[dict[str, Any]]:
    """Exact 0D superlevel-set persistent homology on a 2D brightness/SNR terrain."""
    h, w = field.shape
    n = h * w
    flat = np.asarray(field, dtype=np.float64).ravel()
    order = np.argsort(-flat, kind="mergesort")

    parent = np.full(n, -1, dtype=np.int32)
    root_peak = np.full(n, -1, dtype=np.int32)
    peaks_info: dict[int, dict[str, Any]] = {}

    def find(u: int) -> int:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    neigh = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

    for idx in order:
        val = float(flat[idx])
        if val < floor:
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
            sorted_roots = sorted(adj_roots, key=lambda r: -float(flat[root_peak[r]]))
            survivor = sorted_roots[0]
            parent[idx] = survivor
            for other in sorted_roots[1:]:
                pk = int(root_peak[other])
                peaks_info[pk]["death"] = val
                peaks_info[pk]["persistence"] = peaks_info[pk]["birth"] - val
                peaks_info[pk]["saddle_yx"] = (y, x)
                parent[other] = survivor

    kept = [
        info for info in peaks_info.values()
        if info["birth"] >= min_height and info["persistence"] >= min_persistence
    ]
    kept.sort(key=lambda d: (-d["persistence"], -d["birth"]))
    return kept


def extract_topo_basins(
    snr_map: np.ndarray,
    fg_center_xy: tuple[float, float],
    *,
    bounds: tuple[int, int, int, int] | None = None,
    core_mask: np.ndarray | None = None,
    sigma: float = 0.7,
    min_height: float = 3.0,
    min_persistence: float = 1.5,
    foot_snr: float = 1.5,
    min_radius: float = 4.0,
    max_radius: float = 45.0,
    min_pixels: int = 5,
    max_basins: int = 8,
) -> list[dict[str, Any]]:
    """Run 3D contour-slicing persistent peak detection + watershed basin reconstruction on VIS SNR."""
    h, w = snr_map.shape
    cx, cy = float(fg_center_xy[0]), float(fg_center_xy[1])
    if bounds is not None:
        x0, y0, x1, y1 = bounds
    else:
        half = int(min(max_radius + 10, 70))
        x0 = max(0, int(round(cx)) - half)
        x1 = min(w, int(round(cx)) + half)
        y0 = max(0, int(round(cy)) - half)
        y1 = min(h, int(round(cy)) + half)

    crop = np.asarray(snr_map[y0:y1, x0:x1], dtype=np.float64)
    core_crop = None
    if core_mask is not None and core_mask.shape == (h, w) and core_mask.any():
        core_crop = np.asarray(core_mask[y0:y1, x0:x1], dtype=bool)
        crop = np.where(core_crop, 0.0, crop)
    smooth = ndi.gaussian_filter(crop, sigma=sigma)
    if core_crop is not None:
        smooth = np.where(core_crop, 0.0, smooth)
    peaks = persistent_peaks_and_saddles(
        smooth,
        min_height=min_height,
        min_persistence=min_persistence,
        floor=max(0.8, foot_snr * 0.7),
    )

    valid_peaks = []
    for p in peaks:
        gx, gy = p["x"] + x0, p["y"] + y0
        if core_mask is not None and core_mask.shape == (h, w) and core_mask[gy, gx]:
            continue
        r = float(np.hypot(gx - cx, gy - cy))
        if bounds is None and not (min_radius <= r <= max_radius):
            continue
        valid_peaks.append({**p, "gx": gx, "gy": gy, "r": r})

    if not valid_peaks:
        return []

    markers = np.zeros(smooth.shape, dtype=np.int32)
    for i, p in enumerate(valid_peaks, start=1):
        markers[p["y"], p["x"]] = i

    support = smooth >= foot_snr
    if core_crop is not None:
        support = support & (~core_crop)
    ws = watershed(-smooth, markers, mask=support)

    basins: list[dict[str, Any]] = []
    for i, p in enumerate(valid_peaks, start=1):
        sub_m = ws == i
        if int(sub_m.sum()) < min_pixels:
            continue
        full_m = np.zeros((h, w), dtype=bool)
        full_m[y0:y1, x0:x1] = sub_m
        basins.append({
            "mask": full_m,
            "peak_xy": [int(p["gx"]), int(p["gy"])],
            "birth_snr": round(float(p["birth"]), 2),
            "saddle_snr": round(float(p["death"]), 2),
            "persistence_snr": round(float(p["persistence"]), 2),
            "r_px": round(float(p["r"]), 1),
        })

    basins.sort(key=lambda b: (-b["persistence_snr"], -b["birth_snr"]))
    return basins[:max_basins]
