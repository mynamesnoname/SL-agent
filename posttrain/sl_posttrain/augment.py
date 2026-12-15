"""Physically exact D4 dihedral symmetry transforms & extensible image preprocessing.

Key invariant:
  For 2x2 diagnostic composites (`panel_raw2x2.png` with TL=RGB_0, TR=RGB_1,
  BL=MGE Residual, BR=Blue Excess), the D4 sky transform MUST be applied
  independently to each quadrant so sky orientation spans all 8 physical
  symmetries while quadrant layout semantics remain invariant.
"""
from __future__ import annotations

from pathlib import Path
from PIL import Image

D4_OPS: tuple[str, ...] = (
    "id",
    "rot90",
    "rot180",
    "rot270",
    "flip_h",
    "flip_v",
    "transpose",
    "antitranspose",
)


def apply_d4_single(img: Image.Image, op: str) -> Image.Image:
    """Apply one of the 8 D4 dihedral group symmetries to a single square sky image."""
    if op == "id":
        return img.copy()
    if op == "rot90":
        return img.transpose(Image.Transpose.ROTATE_90)
    if op == "rot180":
        return img.transpose(Image.Transpose.ROTATE_180)
    if op == "rot270":
        return img.transpose(Image.Transpose.ROTATE_270)
    if op == "flip_h":
        return img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if op == "flip_v":
        return img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    if op == "transpose":
        return img.transpose(Image.Transpose.TRANSPOSE)
    if op == "antitranspose":
        return img.transpose(Image.Transpose.TRANSVERSE)
    raise ValueError(f"Unsupported D4 op: {op!r}. Must be one of {D4_OPS}")


def apply_d4_per_quadrant(img_2x2: Image.Image, op: str) -> Image.Image:
    """Apply a D4 symmetry independently to each quadrant of a 2x2 composite image."""
    if op == "id":
        return img_2x2.copy()
    w, h = img_2x2.size
    hw, hh = w // 2, h // 2
    boxes = [
        (0, 0, hw, hh),
        (hw, 0, w, hh),
        (0, hh, hw, h),
        (hw, hh, w, h),
    ]
    out = Image.new(img_2x2.mode, (w, h))
    for box in boxes:
        quad = img_2x2.crop(box)
        out.paste(apply_d4_single(quad, op), (box[0], box[1]))
    return out


def make_core_zoom_2x2(img_2x2: Image.Image, crop_frac: float = 0.55) -> Image.Image:
    """Extensible preprocessing hook: zoom into the inner ~5.5" core of each quadrant.

    Helpful for tight Einstein rings (theta_E < 1.2") and faint inner counter-images
    buried near the foreground galaxy core.
    """
    w, h = img_2x2.size
    hw, hh = w // 2, h // 2
    out = Image.new(img_2x2.mode, (w, h))
    for ox, oy in ((0, 0), (hw, 0), (0, hh), (hw, hh)):
        quad = img_2x2.crop((ox, oy, ox + hw, oy + hh))
        margin_x = int(round(hw * (1.0 - crop_frac) / 2.0))
        margin_y = int(round(hh * (1.0 - crop_frac) / 2.0))
        zoom = quad.crop((margin_x, margin_y, hw - margin_x, hh - margin_y))
        zoom = zoom.resize((hw, hh), Image.Resampling.LANCZOS)
        out.paste(zoom, (ox, oy))
    return out


def load_images_for_mode(
    dataset_dir: Path,
    image_rel_paths: dict[str, str],
    input_mode: str,
    d4_op: str = "id",
    include_core_zoom: bool = False,
) -> list[Image.Image]:
    """Load and preprocess PIL images for a given input ablation mode."""
    if input_mode == "vision_official_rgb":
        im0 = Image.open(dataset_dir / image_rel_paths["rgb_0"]).convert("RGB")
        im1 = Image.open(dataset_dir / image_rel_paths["rgb_1"]).convert("RGB")
        return [apply_d4_single(im0, d4_op), apply_d4_single(im1, d4_op)]

    if input_mode in ("vision_raw2x2", "vision_plus_physics"):
        raw = Image.open(dataset_dir / image_rel_paths["panel_raw2x2"]).convert("RGB")
        aug = apply_d4_per_quadrant(raw, d4_op)
        imgs = [aug]
        if include_core_zoom:
            imgs.append(make_core_zoom_2x2(aug))
        return imgs

    if input_mode == "vision_outline_plus_physics":
        # Outline panel contains R# text labels -> NEVER rotate text; keep canonical orientation
        raw = Image.open(dataset_dir / image_rel_paths["panel_raw2x2"]).convert("RGB")
        out_im = Image.open(dataset_dir / image_rel_paths["panel_outline2x2"]).convert("RGB")
        return [raw, out_im]

    if input_mode == "sl_p3m_2turn":
        # Turn 1 image = panel_raw2x2; Turn 2 tool response image = panel_outline2x2
        raw = Image.open(dataset_dir / image_rel_paths["panel_raw2x2"]).convert("RGB")
        out_im = Image.open(dataset_dir / image_rel_paths["panel_outline2x2"]).convert("RGB")
        return [raw, out_im]

    raise ValueError(f"Unsupported input_mode: {input_mode!r}")
