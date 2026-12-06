"""Arc curvature and arc-center-on-foreground geometric analysis.

Adapted from SL-agent's curved_geometry.py and arc_deblend/geometry.py:
uses Kasa algebraic initialization + soft_l1 robust geometric circle fitting
to verify whether a candidate arc's center of curvature falls on the foreground galaxy.
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np
from scipy.optimize import least_squares


from skimage.morphology import convex_hull_image, skeletonize


def _extract_ridge_points(mask: np.ndarray) -> np.ndarray:
    """Extract 1px skeleton/ridge points so filled blobs do not fit tiny self-centered circles."""
    skel = skeletonize(mask.astype(bool))
    ys, xs = np.where(skel)
    if len(xs) >= 8:
        return np.column_stack((xs, ys)).astype(np.float64)
    ys, xs = np.where(mask)
    return np.column_stack((xs, ys)).astype(np.float64)


def _fit_circle_robust(xy: np.ndarray, min_radius: float = 5.0) -> tuple[np.ndarray, float]:
    """Algebraic Kasa initialization followed by soft_l1 geometric distance refinement."""
    x, y = xy[:, 0], xy[:, 1]
    A = np.column_stack((2.0 * x, 2.0 * y, np.ones(len(x), dtype=np.float64)))
    b = x * x + y * y
    c, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    r0 = float(np.sqrt(max(1e-4, c[2] + c[0] ** 2 + c[1] ** 2)))
    r0 = float(np.clip(r0, min_radius, 500.0))
    c0 = np.clip(c[:2], -500.0, 800.0)
    fit = least_squares(
        lambda v: np.linalg.norm(xy - v[:2], axis=1) - v[2],
        np.array([c0[0], c0[1], r0], dtype=np.float64),
        loss="soft_l1",
        f_scale=1.0,
        max_nfev=300,
        bounds=([-500.0, -500.0, min_radius], [800.0, 800.0, 500.0]),
    )
    cond = float(np.linalg.cond(A))
    return fit.x, cond


def _fit_line_rms(xy: np.ndarray) -> float:
    """Orthogonal RMS distance of points to their best-fit straight line (PCA minor axis)."""
    centered = xy - xy.mean(axis=0)
    eigvals = np.linalg.eigvalsh(np.cov(centered, rowvar=False, bias=True))
    return float(math.sqrt(max(float(eigvals[0]), 0.0)))


def measure_curved_geometry(mask: np.ndarray, fg_center_xy: tuple[float, float]) -> dict[str, Any]:
    """Sector-wise tangential alignment and angular occupancy relative to foreground center."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return {
            "angular_occupied_deg": 0.0,
            "radial_fractional_width": None,
            "local_tangential_fraction": None,
        }
    dx = xs - float(fg_center_xy[0])
    dy = ys - float(fg_center_xy[1])
    radius = np.hypot(dx, dy)
    angles = np.degrees(np.arctan2(dy, dx)) % 360.0
    occupied = float(len(np.unique(np.floor(angles / 5.0).astype(int))) * 5.0)
    med_r = float(np.median(radius))
    width = float((np.percentile(radius, 90) - np.percentile(radius, 10)) / med_r) if med_r > 0 else None

    aligned = []
    for sector in range(12):
        use = (angles >= sector * 30.0) & (angles < (sector + 1) * 30.0)
        if int(use.sum()) < 5:
            continue
        xy = np.column_stack((dx[use], dy[use])).astype(np.float64)
        vals, vecs = np.linalg.eigh(np.cov(xy, rowvar=False, bias=True))
        if vals[-1] <= 0 or math.sqrt(vals[-1] / max(float(vals[0]), 1e-9)) < 1.5:
            continue
        mean = xy.mean(axis=0)
        norm = float(np.linalg.norm(mean))
        if norm <= 1e-6:
            continue
        tangent = np.array([-mean[1], mean[0]]) / norm
        cosine = float(np.clip(abs(np.dot(vecs[:, -1], tangent)), 0.0, 1.0))
        aligned.append(bool(math.degrees(math.acos(cosine)) <= 35.0))

    return {
        "angular_occupied_deg": round(occupied, 1),
        "radial_fractional_width": round(width, 3) if width is not None else None,
        "local_tangential_fraction": round(float(np.mean(aligned)), 2) if aligned else None,
    }


def analyze_arc_center(
    mask: np.ndarray,
    fg_center_xy: tuple[float, float],
    fg_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit a robust circle to mask pixels and test whether its arc center falls on the foreground galaxy."""
    ys, xs = np.where(mask)
    n_px = int(len(xs))
    fg_x, fg_y = float(fg_center_xy[0]), float(fg_center_xy[1])
    fg_equiv_r = math.sqrt(float(fg_mask.sum()) / math.pi) if (fg_mask is not None and fg_mask.any()) else 8.0

    base = {
        "arc_fit_status": "insufficient_pixels",
        "arc_center_xy": None,
        "arc_radius_px": None,
        "arc_span_deg": None,
        "arc_fit_rms_px": None,
        "line_fit_rms_px": None,
        "curvature_vs_line_ratio": None,
        "arc_center_offset_from_fg_px": None,
        "arc_center_offset_ratio": None,
        "arc_center_in_fg_mask": None,
        "arc_center_on_fg": None,
        "concavity_toward_fg": None,
    }
    if n_px < 10:
        return base

    xy_all = np.column_stack((xs, ys)).astype(np.float64)
    extent = float(np.linalg.norm(np.ptp(xy_all, axis=0)))
    cov = np.cov(xy_all, rowvar=False, bias=True)
    eigvals = np.linalg.eigvalsh(cov)
    axis_ratio = math.sqrt(max(float(eigvals[1]), 1e-8)) / max(math.sqrt(max(float(eigvals[0]), 1e-8)), 0.35)
    if extent < 6.0 or axis_ratio < 1.5:
        base["arc_fit_status"] = "too_compact"
        return base

    xy = _extract_ridge_points(mask)
    if len(xy) < 7:
        base["arc_fit_status"] = "too_compact"
        return base

    med_r_fg = float(np.median(np.hypot(xs - fg_x, ys - fg_y)))
    min_r = max(5.0, 0.35 * med_r_fg)
    try:
        circle, cond = _fit_circle_robust(xy, min_radius=min_r)
    except Exception:
        base["arc_fit_status"] = "fit_failed"
        return base

    acx, acy, ar = float(circle[0]), float(circle[1]), float(circle[2])
    dists = np.abs(np.linalg.norm(xy - np.array([acx, acy]), axis=1) - ar)
    circle_rms = float(np.sqrt(np.mean(dists ** 2)))
    line_rms = _fit_line_rms(xy)

    # Angular span relative to fitted arc center (on ridge points)
    theta = np.sort(np.mod(np.arctan2(xy[:, 1] - acy, xy[:, 0] - acx), 2.0 * np.pi))
    gaps = np.diff(np.r_[theta, theta[0] + 2.0 * np.pi])
    arc_span_deg = float(math.degrees(2.0 * np.pi - float(gaps.max())))

    # Check concavity direction: vector from arc midpoint to arc center vs to foreground center
    mid = xy.mean(axis=0)
    v_arc = np.array([acx - mid[0], acy - mid[1]], dtype=np.float64)
    v_fg = np.array([fg_x - mid[0], fg_y - mid[1]], dtype=np.float64)
    concavity_toward_fg = bool(np.dot(v_arc, v_fg) > 0)

    # Offset from foreground center
    offset_px = float(math.hypot(acx - fg_x, acy - fg_y))
    offset_ratio = offset_px / max(med_r_fg, 1.0)

    # Check if arc center falls inside foreground mask
    h, w = mask.shape
    ix, iy = int(round(acx)), int(round(acy))
    in_fg_mask = bool(
        fg_mask is not None
        and 0 <= iy < h
        and 0 <= ix < w
        and fg_mask[iy, ix]
    )
    # Physical "arc center on foreground" criterion:
    # either directly inside fg_mask, or within foreground body radius (and proportional tolerance for large cluster arcs)
    on_fg_radius = max(fg_equiv_r * 1.25, 9.0, 0.35 * med_r_fg)
    arc_center_on_fg = bool(
        concavity_toward_fg
        and ar <= 150.0
        and (in_fg_mask or (offset_px <= on_fg_radius and offset_ratio <= 0.65))
    )

    curv_ratio = line_rms / max(circle_rms, 0.25)
    status = "curved_fit" if (ar <= 150.0 and arc_span_deg >= 14.0 and curv_ratio >= 1.15) else "nearly_straight"

    return {
        "arc_fit_status": status,
        "arc_center_xy": [round(acx, 1), round(acy, 1)],
        "arc_radius_px": round(ar, 1),
        "arc_span_deg": round(arc_span_deg, 1),
        "arc_fit_rms_px": round(circle_rms, 2),
        "line_fit_rms_px": round(line_rms, 2),
        "curvature_vs_line_ratio": round(curv_ratio, 2),
        "arc_center_offset_from_fg_px": round(offset_px, 1),
        "arc_center_offset_ratio": round(offset_ratio, 2),
        "arc_center_in_fg_mask": in_fg_mask,
        "arc_center_on_fg": arc_center_on_fg,
        "concavity_toward_fg": concavity_toward_fg,
    }


def analyze_ellipse_interloper(
    mask: np.ndarray,
    residual: np.ndarray,
    fg_mask: np.ndarray | None = None,
    rgb_aligned: np.ndarray | None = None,
    arc_center_on_fg: bool | None = None,
    vis_to_nirh_vs_fg: float | None = None,
) -> dict[str, Any]:
    """Measure ellipse-likeness, convexity, 180-deg self-symmetry, and RGB color similarity to foreground.

    Flags regular convex elliptical neighbor/interloper galaxies so the LLM can inspect and
    remove/split/relabel them rather than confusing them with curved lensed arcs.
    """
    ys, xs = np.where(mask)
    n_px = int(len(xs))
    if n_px < 6:
        return {
            "ellipse_iou": None,
            "solidity": None,
            "self_symmetry_180": None,
            "rgb_color_dist_to_fg": None,
            "blue_excess_vs_fg": None,
            "interloper_galaxy_flag": False,
            "interloper_reasons": [],
        }

    # 1. Equivalent filled ellipse IoU from second moments
    mx, my = float(xs.mean()), float(ys.mean())
    cov = np.cov(np.column_stack((xs - mx, ys - my)), rowvar=False, bias=True)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Uniform filled ellipse has variance = a^2 / 4 along semi-axis a
    a = max(2.0 * math.sqrt(max(float(eigvals[1]), 1e-6)), 1.0)
    b = max(2.0 * math.sqrt(max(float(eigvals[0]), 1e-6)), 0.8)
    major_vec = eigvecs[:, 1]
    minor_vec = eigvecs[:, 0]

    h, w = mask.shape
    pad = max(3, int(math.ceil(a)) + 2)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + pad + 1)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + pad + 1)
    sub_mask = mask[y0:y1, x0:x1]

    gy, gx = np.indices(sub_mask.shape)
    dx = (gx + x0) - mx
    dy = (gy + y0) - my
    u = dx * major_vec[0] + dy * major_vec[1]
    v = dx * minor_vec[0] + dy * minor_vec[1]
    ell_mask = ((u / a) ** 2 + (v / b) ** 2) <= 1.0
    inter = int((sub_mask & ell_mask).sum())
    union = int((sub_mask | ell_mask).sum())
    ellipse_iou = float(inter / max(union, 1))

    # 2. Solidity (area / convex hull area)
    tight = mask[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
    hull = convex_hull_image(tight)
    solidity = float(n_px / max(int(hull.sum()), 1))

    # 3. 180-degree flux self-symmetry around detection's own brightness centroid
    flux_w = np.maximum(residual[mask], 0.0)
    if flux_w.sum() > 0:
        cx_f = float(np.average(xs, weights=flux_w))
        cy_f = float(np.average(ys, weights=flux_w))
    else:
        cx_f, cy_f = mx, my

    rx = np.rint(2.0 * cx_f - xs).astype(int)
    ry = np.rint(2.0 * cy_f - ys).astype(int)
    inside = (rx >= 0) & (rx < w) & (ry >= 0) & (ry < h)
    if int(inside.sum()) >= 5:
        vals_orig = np.maximum(residual[ys[inside], xs[inside]], 0.0)
        vals_refl = np.maximum(residual[ry[inside], rx[inside]], 0.0)
        denom = float(vals_orig.sum() + vals_refl.sum())
        self_sym = float(np.clip(1.0 - float(np.abs(vals_orig - vals_refl).sum()) / max(denom, 1e-8), 0.0, 1.0))
    else:
        self_sym = 0.0

    # 4. RGB color similarity vs foreground galaxy (if aligned RGB available)
    rgb_dist = None
    blue_excess = None
    if rgb_aligned is not None and rgb_aligned.shape[:2] == mask.shape and fg_mask is not None and fg_mask.any():
        det_rgb = rgb_aligned[mask].astype(np.float64).mean(axis=0)
        fg_rgb = rgb_aligned[fg_mask].astype(np.float64).mean(axis=0)
        det_sum = float(det_rgb.sum())
        fg_sum = float(fg_rgb.sum())
        if det_sum > 10.0 and fg_sum > 10.0:
            det_c = det_rgb / det_sum
            fg_c = fg_rgb / fg_sum
            rgb_dist = float(np.linalg.norm(det_c - fg_c))
            # (B - R) excess relative to foreground
            blue_excess = float((det_c[2] - det_c[0]) - (fg_c[2] - fg_c[0]))

    # 5. Composite interloper galaxy warning flag (never hard-deletes; flags for LLM review)
    reasons: list[str] = []
    if ellipse_iou >= 0.78:
        reasons.append(f"high_ellipse_iou={ellipse_iou:.2f}")
    if solidity >= 0.80:
        reasons.append(f"high_solidity={solidity:.2f}")
    if self_sym >= 0.68:
        reasons.append(f"high_self_sym180={self_sym:.2f}")
    if rgb_dist is not None and rgb_dist <= 0.06 and (blue_excess is not None and blue_excess <= 0.03):
        reasons.append(f"rgb_similar_to_fg(dist={rgb_dist:.3f})")

    is_ellipse_like = (ellipse_iou >= 0.78) and (solidity >= 0.80)
    supports_galaxy = (self_sym >= 0.68) or (rgb_dist is not None and rgb_dist <= 0.06 and (blue_excess is not None and blue_excess <= 0.03))
    # Do not flag if clearly foreground-centered curved arc OR clearly distinct color from foreground
    # (either clearly bluer star-forming source OR clearly redder high-z/dusty source in FITS/RGB)!
    clearly_bluer = (blue_excess is not None and blue_excess > 0.05) or (vis_to_nirh_vs_fg is not None and vis_to_nirh_vs_fg >= 1.35)
    clearly_redder = (vis_to_nirh_vs_fg is not None and vis_to_nirh_vs_fg <= 0.65) or (
        rgb_dist is not None and rgb_dist > 0.08 and blue_excess is not None and blue_excess < -0.05
    )
    flag = bool(is_ellipse_like and supports_galaxy and (arc_center_on_fg is not True) and (not clearly_bluer) and (not clearly_redder))

    return {
        "ellipse_iou": round(ellipse_iou, 3),
        "solidity": round(solidity, 3),
        "self_symmetry_180": round(self_sym, 3),
        "rgb_color_dist_to_fg": round(rgb_dist, 3) if rgb_dist is not None else None,
        "blue_excess_vs_fg": round(blue_excess, 3) if blue_excess is not None else None,
        "interloper_galaxy_flag": flag,
        "interloper_reasons": reasons if flag else [],
    }
