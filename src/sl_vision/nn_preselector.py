"""Bundled MLP16 pixel-level neural network pre-selector ported from SL-agent hybrid-b.

Loads src/sl_vision/models/structure_pixel_selection.json (two-branch 16-hidden-unit
MLP ensemble: 75% local multi-scale features + 25% wide radial/tangential context).
Pure NumPy/SciPy inference — runs in <0.2s per 300x300 cutout.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "structure_pixel_selection.json"

SCALES = (0.7, 1.4, 2.8, 5.6)
OFFSETS = (
    (-2, 0), (-1, 0), (1, 0), (2, 0),
    (0, -2), (0, -1), (0, 1), (0, 2),
    (-1, -1), (-1, 1), (1, -1), (1, 1),
)
WIDE_OFFSETS = (
    (-8, 0), (-4, 0), (4, 0), (8, 0),
    (0, -8), (0, -4), (0, 4), (0, 8),
)

FEATURE_NAMES = (
    ("raw_snr", "model_snr", "residual_snr")
    + tuple(f"{k}_smooth{s}" for s in SCALES for k in ("raw", "residual", "model", "residual_matched"))
    + (
        "raw_radial_excess",
        "residual_radial_excess",
        "radius_log",
        "radius_squared",
        "residual_fraction",
        "fit_support",
        "fit_support_smooth",
    )
    + tuple(
        f"{k}_gradient{s}_{direction}"
        for s in (1.0, 2.0)
        for k in ("raw", "residual")
        for direction in ("radial", "tangential")
    )
    + tuple(f"{k}_context_r{dr}_t{dt}" for k in ("raw", "residual") for dr, dt in OFFSETS)
)
CONTEXT_NAMES = tuple(f"{k}_wide_r{dr}_t{dt}" for k in ("raw", "residual") for dr, dt in WIDE_OFFSETS)


def _crop_slices(shape: tuple[int, int], center: tuple[float, float], half: int = 64) -> tuple[slice, slice]:
    cx, cy = float(center[0]), float(center[1])
    return (
        slice(max(0, int(cy) - half), min(shape[0], int(cy) + half + 1)),
        slice(max(0, int(cx) - half), min(shape[1], int(cx) + half + 1)),
    )


def _base_features(
    data: np.ndarray,
    rms: np.ndarray,
    model: np.ndarray,
    residual: np.ndarray,
    center: tuple[float, float],
    fit_support: np.ndarray,
    psf_fwhm: float = 3.0,
) -> np.ndarray:
    data, rms, model, residual = [np.asarray(a, dtype=np.float64) for a in (data, rms, model, residual)]
    yy, xx = np.indices(data.shape)
    cx, cy = float(center[0]), float(center[1])
    dx = xx - cx
    dy = yy - cy
    radius = np.hypot(dx, dy)
    cos = dx / np.maximum(radius, 1e-8)
    sin = dy / np.maximum(radius, 1e-8)

    def scaled(v: np.ndarray) -> np.ndarray:
        return np.arcsinh(np.clip(v, -1000.0, 1000.0) / 3.0)

    values = [scaled(data / rms), scaled(model / rms), scaled(residual / rms)]
    smooth_cache: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for s in SCALES:
        raw = ndi.gaussian_filter(data, s)
        res = ndi.gaussian_filter(residual, s)
        fore = ndi.gaussian_filter(model, s)
        smooth_cache[s] = (raw, res)
        t = np.arange(-int(4 * s + 0.5), int(4 * s + 0.5) + 1)
        k = np.exp(-t * t / (2.0 * s * s))
        k /= k.sum()
        variance = ndi.convolve1d(
            ndi.convolve1d(rms * rms, k * k, axis=0, mode="reflect"),
            k * k,
            axis=1,
            mode="reflect",
        )
        values.extend([
            scaled(raw / rms),
            scaled(res / rms),
            scaled(fore / rms),
            scaled(res / np.sqrt(np.maximum(variance, 1e-24))),
        ])

    indices = np.floor(radius).astype(int)
    max_idx = int(indices.max())
    for a in (data, residual):
        med = np.zeros(max_idx + 1, dtype=np.float64)
        for i in range(len(med)):
            use = indices == i
            if use.any():
                med[i] = float(np.median(a[use]))
        values.append(scaled((a - med[indices]) / rms))

    fs = np.asarray(fit_support, dtype=np.float64)
    values.extend([
        np.log1p(radius / 3.0),
        np.minimum((radius / 30.0) ** 2, 100.0),
        np.clip(residual / (np.abs(data) + rms), -3.0, 3.0),
        fs,
        ndi.gaussian_filter(fs, 2.0),
    ])

    for s in (1.0, 2.0):
        for a in (data, residual):
            gx = ndi.gaussian_filter(a, s, order=(0, 1))
            gy = ndi.gaussian_filter(a, s, order=(1, 0))
            values.extend([
                scaled((gx * cos + gy * sin) / rms),
                scaled((gx * sin - gy * cos) / rms),
            ])

    step = float(np.clip(float(psf_fwhm or 3.0) / 2.0, 1.0, 3.0))
    for a in smooth_cache[1.4]:
        a_sc = scaled(a / rms)
        for dr, dt in OFFSETS:
            values.append(
                ndi.map_coordinates(
                    a_sc,
                    [yy + step * (dr * sin + dt * cos), xx + step * (dr * cos - dt * sin)],
                    order=1,
                    mode="reflect",
                )
            )

    result = np.stack(values, axis=-1).astype(np.float32)
    if result.shape[-1] != len(FEATURE_NAMES):
        raise ValueError(f"Expected {len(FEATURE_NAMES)} base features, got {result.shape[-1]}")
    return result


def _context_features(
    data: np.ndarray,
    rms: np.ndarray,
    residual: np.ndarray,
    center: tuple[float, float],
    psf_fwhm: float = 3.0,
) -> np.ndarray:
    data, rms, residual = [np.asarray(a, dtype=np.float64) for a in (data, rms, residual)]
    yy, xx = np.indices(data.shape)
    dx = xx - float(center[0])
    dy = yy - float(center[1])
    radius = np.maximum(np.hypot(dx, dy), 1e-8)
    cos = dx / radius
    sin = dy / radius
    step = float(np.clip(float(psf_fwhm or 3.0) / 2.0, 1.0, 3.0))
    values = []
    for a in (data, residual):
        smooth = np.arcsinh(np.clip(ndi.gaussian_filter(a, 1.4) / rms, -1000.0, 1000.0) / 3.0)
        for dr, dt in WIDE_OFFSETS:
            values.append(
                ndi.map_coordinates(
                    smooth,
                    [yy + step * (dr * sin + dt * cos), xx + step * (dr * cos - dt * sin)],
                    order=1,
                    mode="reflect",
                )
            )
    return np.stack(values, axis=-1).astype(np.float32)


def _mlp16_forward(child: dict[str, Any], x: np.ndarray) -> np.ndarray:
    mean = np.asarray(child["mean"], dtype=np.float64)
    scale = np.asarray(child["scale"], dtype=np.float64)
    z = np.clip((x.astype(np.float64) - mean) / scale, -12.0, 12.0)
    p = child["parameters"]
    a = np.asarray(p["a"], dtype=np.float64)
    b = np.asarray(p["b"], dtype=np.float64)
    c = np.asarray(p["c"], dtype=np.float64)
    bias = float(p["bias"])
    return expit(np.tanh(z @ a + b) @ c + bias).astype(np.float32)


class MLP16PixelPreselector:
    """Wrapper around the bundled structure_pixel_selection.json MLP16 ensemble."""

    _cached_model: dict[str, Any] | None = None

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH):
        self.model_path = Path(model_path)
        if MLP16PixelPreselector._cached_model is None or self.model_path != DEFAULT_MODEL_PATH:
            model = json.loads(self.model_path.read_text(encoding="utf-8"))
            if model.get("schema") != "structure_pixel_ensemble_v1":
                raise ValueError(f"Unsupported NN model schema: {model.get('schema')}")
            if self.model_path == DEFAULT_MODEL_PATH:
                MLP16PixelPreselector._cached_model = model
            self.model = model
        else:
            self.model = MLP16PixelPreselector._cached_model
        self.default_threshold = float(self.model["threshold"])
        self.context_weight = float(self.model["context_weight"])
        self.half_width_px = int(self.model.get("half_width_px", 64))

    def predict_map(
        self,
        data: np.ndarray,
        rms: np.ndarray,
        fg_model: np.ndarray,
        residual: np.ndarray,
        center_xy: tuple[float, float],
        fit_support: np.ndarray | None = None,
        psf_fwhm: float = 3.0,
        threshold: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (prob_map float32, binary_mask bool, domain bool)."""
        if fit_support is None:
            fit_support = np.ones(data.shape, dtype=np.float64)
        cut = _crop_slices(data.shape, center_xy, half=self.half_width_px)
        domain = np.zeros(data.shape, dtype=bool)
        domain[cut] = True

        x = _base_features(data, rms, fg_model, residual, center_xy, fit_support, psf_fwhm=psf_fwhm)
        extra = _context_features(data, rms, residual, center_xy, psf_fwhm=psf_fwhm)

        base_prob = _mlp16_forward(self.model["base_model"], x[cut])
        ctx_in = np.concatenate([x[cut], extra[cut]], axis=-1)
        ctx_prob = _mlp16_forward(self.model["context_model"], ctx_in)

        prob_map = np.full(data.shape, np.nan, dtype=np.float32)
        w = np.float32(self.context_weight)
        prob_map[cut] = np.float32(1.0 - self.context_weight) * base_prob + w * ctx_prob

        thr = float(self.default_threshold if threshold is None else threshold)
        mask = domain & np.isfinite(prob_map) & (prob_map >= thr)
        return prob_map, mask, domain
