"""FITS and RGB loading utilities for Euclid strong-lens cutouts."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from astropy.io import fits
from PIL import Image


@dataclass
class LoadedSample:
    sample_id: str
    category: str
    sample_dir: Path
    fits_path: Path
    data: np.ndarray        # float64 (H, W), native origin lower-left
    rms: np.ndarray         # float64 (H, W), positive
    psf: np.ndarray | None  # optional 2D kernel
    rgb_paths: list[Path]
    extra_bands: dict[str, np.ndarray] = field(default_factory=dict)  # optional NIR_Y/J/H flux maps
    extra_psfs: dict[str, np.ndarray] = field(default_factory=dict)   # optional NIR_Y/J/H PSF kernels
    extra_rms: dict[str, np.ndarray] = field(default_factory=dict)    # optional NIR_Y/J/H RMS maps
    pixel_scale_arcsec: float = 0.10  # Euclid VIS native default 0.10"/px, overridden by FITS WCS if present


def robust_rms(arr: np.ndarray) -> float:
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return 1.0
    med = float(np.median(finite))
    mad = float(np.median(np.abs(finite - med)))
    sigma = 1.4826 * mad
    if sigma <= 0 or not np.isfinite(sigma):
        sigma = float(np.std(finite))
    return max(sigma, 1e-8)


def load_sample(sample_dir: Path, category: str = "unknown") -> LoadedSample:
    sample_dir = Path(sample_dir)
    fits_files = sorted(sample_dir.glob("*.fits"))
    if not fits_files:
        raise FileNotFoundError(f"No .fits file in {sample_dir}")
    fits_path = fits_files[0]

    data = None
    rms = None
    psf = None
    extra_bands: dict[str, np.ndarray] = {}
    extra_psfs: dict[str, np.ndarray] = {}
    extra_rms: dict[str, np.ndarray] = {}
    pixel_scale_arcsec = 0.10
    with fits.open(fits_path, memmap=False) as hdul:
        names = {hdu.name.upper(): hdu for hdu in hdul if hdu.data is not None}
        flux_header = None
        if "VIS_FLUX" in names:
            data = np.asarray(names["VIS_FLUX"].data, dtype=np.float64)
            flux_header = names["VIS_FLUX"].header
        else:
            for hdu in hdul:
                if hdu.data is not None and hdu.data.ndim == 2:
                    data = np.asarray(hdu.data, dtype=np.float64)
                    flux_header = hdu.header
                    break
        if flux_header is not None:
            try:
                from astropy.wcs import WCS
                from astropy.wcs.utils import proj_plane_pixel_scales
                w = WCS(flux_header)
                if w.has_celestial:
                    scales = proj_plane_pixel_scales(w.celestial) * 3600.0
                    val = float(np.mean(scales))
                    if np.isfinite(val) and 0.005 <= val <= 10.0:
                        pixel_scale_arcsec = val
            except Exception:
                pass
        if "VIS_RMS" in names:
            rms = np.asarray(names["VIS_RMS"].data, dtype=np.float64)
        for pname in ("PSF", "VIS_PSF"):
            if pname in names and names[pname].data.ndim == 2:
                psf = np.asarray(names[pname].data, dtype=np.float64)
                break
        for bprefix in ("NIR_Y", "NIR_J", "NIR_H"):
            fk, pk, rk = f"{bprefix}_FLUX", f"{bprefix}_PSF", f"{bprefix}_RMS"
            if fk in names and names[fk].data.ndim == 2:
                arr = np.asarray(names[fk].data, dtype=np.float64)
                fin = np.isfinite(arr)
                med = float(np.median(arr[fin])) if fin.any() else 0.0
                extra_bands[bprefix] = np.where(fin, arr, med)
            if pk in names and names[pk].data.ndim == 2:
                parr = np.asarray(names[pk].data, dtype=np.float64)
                parr = np.where(np.isfinite(parr), np.maximum(parr, 0.0), 0.0)
                psum = float(parr.sum())
                if psum > 0:
                    extra_psfs[bprefix] = parr / psum
            if rk in names and names[rk].data.ndim == 2:
                rarr = np.asarray(names[rk].data, dtype=np.float64)
                v = np.isfinite(rarr) & (rarr > 0)
                fb = float(np.median(rarr[v])) if v.any() else robust_rms(extra_bands.get(bprefix, np.ones((1, 1))))
                extra_rms[bprefix] = np.where(v, rarr, max(fb, 1e-8))

    if data is None or data.ndim != 2:
        raise ValueError(f"Could not find 2D flux image in {fits_path}")

    # Sanitize NaN/Inf
    finite_mask = np.isfinite(data)
    fill_val = float(np.median(data[finite_mask])) if finite_mask.any() else 0.0
    data = np.ascontiguousarray(np.where(finite_mask, data, fill_val), dtype=np.float64)

    if rms is None or rms.shape != data.shape:
        est = robust_rms(data)
        rms = np.full_like(data, est, dtype=np.float64)
    else:
        valid_rms = np.isfinite(rms) & (rms > 0)
        fallback = float(np.median(rms[valid_rms])) if valid_rms.any() else robust_rms(data)
        rms = np.ascontiguousarray(np.where(valid_rms, rms, max(fallback, 1e-8)), dtype=np.float64)

    rgb_paths = sorted(p for p in sample_dir.glob("rgb*.png"))
    return LoadedSample(
        sample_id=sample_dir.name,
        category=category,
        sample_dir=sample_dir,
        fits_path=fits_path,
        data=data,
        rms=rms,
        psf=psf,
        rgb_paths=rgb_paths,
        extra_bands=extra_bands,
        extra_psfs=extra_psfs,
        extra_rms=extra_rms,
        pixel_scale_arcsec=pixel_scale_arcsec,
    )


def load_rgb_array(rgb_path: Path) -> np.ndarray:
    """Load RGB PNG as uint8 (H, W, 3)."""
    return np.asarray(Image.open(rgb_path).convert("RGB"))
