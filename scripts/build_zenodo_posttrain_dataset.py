"""Build the Zenodo-ready unified Euclid Q1 Strong-Lens Visual Inspection (VI)
and VLM Post-Training dataset (`euclid_q1_sl_vi_v1`).

Supports all four unified tasks from a single zero-leakage package:
  - Task 1 (vi_3class):        Official Euclid Q1 VI grade {A, B, C} (+ continuous expert_score)
  - Task 2 (modeling_4class):  Modeling-aware 4-class {A, B, C, unsuccess}
  - Task 3 (modeling_binary):  Successfully modeled lens {modeled_lens} vs {unsuccess}
  - Task 4 (sl_p3m_vetting):   2-turn parallel Candidate Vetting + VI Grading (Form 2)

Input modalities included for controlled ablations:
  - Official Euclid RGB cutouts (`rgb_0.png`, `rgb_1.png`, 300x300)
  - Clean zero-text 512x512 2x2 raw scientific composite (`panel_raw2x2.png`):
      [TL: RGB_0 | TR: RGB_1 | BL: MGE Residual | BR: Blue Excess]
      (100% D4 per-quadrant rotation/flip equivariant, zero text leakage)
  - Clean 512x512 2x2 outlined diagnostic composite (`panel_outline2x2.png`):
      [TL: VIS Raw | TR: MGE Residual | BL: Blue Excess | BR: Final Outlines]
  - Exact 59 deterministic physical features + 5 VLM outlining sub-scores (matching
    `scripts/benchmark_v5_ml_graders.py` and the AAS manuscript)
  - Structured candidate vetting registry, branch adjudication, and (train-only)
    100% independent visual audit annotations.

Strict SPEC-001 zero-leakage guarantees:
  - Frozen Test (`test`, N=92) is bit-for-bit identical to
    `data_splits/full_splits_zenodo_3class.json["test"]`.
  - Train (`N=369` valid FITS systems) is jointly stratified by
    `(vi_grade, modeling_4class)` into `train_core` (~84%) and `val` (~16%).
  - D4 8x dihedral augmentation manifest is generated STRICTLY on `train_core`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import glob
import hashlib
import json
from pathlib import Path
import random
import shutil
from typing import Any

import numpy as np
from PIL import Image

from sl_vision.io_utils import load_sample
from sl_vision.paths import (
    DEFAULT_PNG_TEST_DIR,
    DEFAULT_PNG_TRAIN_DIR,
    DEFAULT_UNSUCCESS_DIR,
    DEFAULT_ZENODO_CSV,
    REPO_ROOT,
)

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


def _to_float_or_none(v: Any) -> float | None:
    if v is None:
        return None
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    try:
        f = float(v)
        return round(f, 6) if np.isfinite(f) else None
    except Exception:
        return None


def _extract_5_panels(png_path: Path) -> list[np.ndarray]:
    """Auto-detect and crop the 5 square diagnostic image interiors from final_outline.png."""
    im = np.array(Image.open(png_path).convert("RGB"))
    bg = im[0, 0].astype(int)
    diff = np.abs(im.astype(int) - bg).sum(axis=2) > 25
    row_has = diff.mean(axis=1) > 0.35
    col_has = diff.mean(axis=0) > 0.35
    ys = np.where(row_has)[0]
    y0, y1 = int(ys[0]) + 1, int(ys[-1])
    xs = np.where(col_has)[0]
    splits = np.where(np.diff(xs) > 5)[0]
    x_segs = [s for s in np.split(xs, splits + 1) if len(s) > 100]
    panels = []
    for s in x_segs[:5]:
        x0, x1 = int(s[0]) + 1, int(s[-1])
        panels.append(im[y0:y1, x0:x1])
    if len(panels) != 5:
        raise ValueError(f"Expected 5 panels in {png_path}, got {len(panels)}")
    return panels


def _make_2x2(tl: np.ndarray, tr: np.ndarray, bl: np.ndarray, br: np.ndarray, tile_px: int = 256) -> Image.Image:
    """Assemble 4 square RGB arrays into a borderless (2*tile_px, 2*tile_px) composite."""
    def _sq(arr: np.ndarray) -> Image.Image:
        return Image.fromarray(arr).convert("RGB").resize((tile_px, tile_px), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (tile_px * 2, tile_px * 2))
    canvas.paste(_sq(tl), (0, 0))
    canvas.paste(_sq(tr), (tile_px, 0))
    canvas.paste(_sq(bl), (0, tile_px))
    canvas.paste(_sq(br), (tile_px, tile_px))
    return canvas


def _synthesize_fits_rgb(fits_dir: Path, stretch_hi: float = 3.0) -> np.ndarray | None:
    """Fallback VIS+NIR arcsinh RGB synthesis for the 6 unsuccess cutouts lacking official PNGs."""
    try:
        samp = load_sample(fits_dir)
    except Exception:
        return None
    vis = samp.data
    rms = np.maximum(samp.rms, 1e-8)
    med_rms = float(np.median(rms[np.isfinite(rms) & (rms > 0)])) if np.any(rms > 0) else 1.0

    def _norm(arr: np.ndarray, hi: float) -> np.ndarray:
        fin = arr[np.isfinite(arr)]
        med = float(np.median(fin)) if fin.size else 0.0
        mad = float(np.median(np.abs(fin - med))) * 1.4826 if fin.size else 1.0
        scale = max(mad, 1e-8)
        v = np.arcsinh((arr - med) / (2.0 * scale))
        return np.clip((v + 0.3) / max(hi + 0.3, 1e-4), 0.0, 1.0)

    b = _norm(vis, stretch_hi)
    if "NIR_Y" in samp.extra_bands and "NIR_H" in samp.extra_bands:
        g = _norm(samp.extra_bands["NIR_Y"], stretch_hi)
        r = _norm(samp.extra_bands["NIR_H"], stretch_hi)
    elif "NIR_J" in samp.extra_bands:
        g = _norm(0.5 * (vis + samp.extra_bands["NIR_J"]), stretch_hi)
        r = _norm(samp.extra_bands["NIR_J"], stretch_hi)
    else:
        g = b
        r = b
    rgb = np.stack([r, g, b], axis=-1)
    # Match north-up display orientation (origin="lower" -> flip vertically for PNG top-down)
    rgb = np.flipud(np.clip(rgb * 255.0, 0, 255).astype(np.uint8))
    return np.array(Image.fromarray(rgb).resize((300, 300), Image.Resampling.LANCZOS))


def _index_official_rgbs() -> tuple[dict[str, Path], dict[str, Path]]:
    rgb0, rgb1 = {}, {}
    for d in (DEFAULT_PNG_TRAIN_DIR, DEFAULT_PNG_TEST_DIR):
        if not d.exists():
            continue
        for p in d.glob("*_rgb_0.png"):
            rgb0[p.name.replace("_rgb_0.png", "")] = p
        for p in d.glob("*_rgb_1.png"):
            rgb1[p.name.replace("_rgb_1.png", "")] = p
    for root in (DEFAULT_UNSUCCESS_DIR, REPO_ROOT / "data_extracted_full"):
        if not root.exists():
            continue
        for p in root.rglob("rgb_0.png"):
            rgb0.setdefault(p.parent.name, p)
        for p in root.rglob("rgb_1.png"):
            rgb1.setdefault(p.parent.name, p)
    return rgb0, rgb1


def _load_audit_map(audit_path: Path | None) -> dict[str, dict[str, Any]]:
    if audit_path is None or not audit_path.exists():
        return {}
    rows = json.loads(audit_path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        key = str(r.get("key", ""))
        sid = key.split("_", 1)[1] if len(key) > 2 and key[0] in "ABC" and key[1] == "_" else key
        out[sid] = {
            "verdict": r.get("verdict"),
            "tags": list(r.get("tags") or []),
            "note": r.get("note", ""),
            "audited_branch": r.get("branch"),
            "audited_score": r.get("score"),
        }
    return out


def _stratified_train_val_split(
    records: list[dict[str, Any]], val_ratio: float = 0.16, seed: int = 20261215
) -> tuple[set[str], set[str]]:
    """Jointly stratify train samples on (vi_grade, modeling_4class) into train_core and val."""
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[str]] = defaultdict(list)
    for r in records:
        buckets[(r["vi_grade"], r["modeling_4class"])].append(r["sample_id"])

    train_core: set[str] = set()
    val_ids: set[str] = set()
    for key in sorted(buckets.keys()):
        sids = sorted(buckets[key])
        rng.shuffle(sids)
        n_val = max(1, int(round(len(sids) * val_ratio))) if len(sids) >= 4 else 0
        val_ids.update(sids[:n_val])
        train_core.update(sids[n_val:])
    return train_core, val_ids


def _extract_physics_and_eval(res: dict[str, Any]) -> tuple[dict[str, float | None], dict[str, float | None]]:
    gf = dict(res.get("grading", {}).get("features", {}) or {})
    mge = dict(res.get("mge_audit", {}) or {})
    ev = dict(res.get("best_evaluation", {}) or {})
    sc = dict(res.get("grading", {}).get("scorecard", {}) or {})

    phys: dict[str, float | None] = {}
    for k, v in sorted(gf.items()):
        if k == "outlining_eval_score":
            continue
        phys[k] = _to_float_or_none(v)
    for mk in ("mge_arc_snr", "mge_ci_peak_snr", "mge_ci_integrated_snr", "mge_dipole_score", "mge_total_snr", "fg_reff_arcsec", "fg_q"):
        if mk in mge:
            phys[f"mge_{mk}"] = _to_float_or_none(mge[mk])
    phys["scorecard_total"] = _to_float_or_none(sc.get("scorecard_total"))

    vlm_eval = {
        "eval_foreground": _to_float_or_none(ev.get("foreground_score")),
        "eval_arc_recall": _to_float_or_none(ev.get("arc_recall_score")),
        "eval_fp_control": _to_float_or_none(ev.get("false_positive_score")),
        "eval_boundary": _to_float_or_none(ev.get("boundary_and_label_score")),
        "eval_overall": _to_float_or_none(ev.get("overall_score")),
    }
    return phys, vlm_eval


def _compact_physics_summary(phys: dict[str, float | None]) -> str:
    """Compact deterministic physical summary string for Form 1 / Form 2 multimodal prompts."""
    selected = [
        ("n_det", "n_detections"),
        ("span_deg", "total_angular_span_deg"),
        ("r_e_arcsec", "r_einstein_arcsec"),
        ("arc_snr", "best_arc_vis_snr"),
        ("bex_snr", "best_arc_blue_excess_snr"),
        ("ci_vis_snr", "predicted_counter_vis_snr"),
        ("ci_bex_snr", "predicted_counter_bex_snr"),
        ("fg_res_snr", "fg_core_res_snr"),
        ("fg_Y-H", "fg_y_minus_h"),
        ("arc_offset", "best_arc_offset_ratio"),
        ("color_diff", "arc_fg_color_diff_mag"),
        ("mge_arc_snr", "mge_mge_arc_snr"),
        ("mge_ci_snr", "mge_mge_ci_peak_snr"),
        ("mge_dipole", "mge_mge_dipole_score"),
        ("scorecard", "scorecard_total"),
    ]
    parts = []
    for label, key in selected:
        val = phys.get(key)
        if val is not None:
            parts.append(f"{label}={val:.3g}")
    return "; ".join(parts)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_dataset(
    out_dir: Path,
    train_v5_dir: Path,
    test_v5_dir: Path,
    splits_path: Path,
    zenodo_csv: Path,
    audit_path: Path | None,
    val_ratio: float = 0.16,
    seed: int = 20261215,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)

    meta_dir = out_dir / "metadata"
    tasks_dir = out_dir / "tasks"
    rgb_out_dir = out_dir / "images" / "official_rgb"
    panel_out_dir = out_dir / "images" / "clean_panels"
    for d in (meta_dir, tasks_dir, rgb_out_dir, panel_out_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Load Zenodo catalog & canonical splits
    with zenodo_csv.open("r", encoding="utf-8") as fh:
        zenodo = {r["id_str"]: r for r in csv.DictReader(fh)}
    canonical_splits = json.loads(splits_path.read_text(encoding="utf-8"))
    split_meta: dict[str, dict[str, Any]] = {}
    canonical_test_ids: set[str] = set()
    for sp in ("train", "test"):
        for r in canonical_splits[sp]:
            sid = r["sample_id"]
            split_meta[sid] = {
                "canonical_split": sp,
                "vi_grade": r["category"],
                "expert_score": float(r["expert_score"]),
                "modeling_4class": r["source_category"],
                "modeling_binary": "unsuccess" if r["source_category"] == "unsuccess" else "modeled_lens",
            }
            if sp == "test":
                canonical_test_ids.add(sid)

    rgb0_map, rgb1_map = _index_official_rgbs()
    audit_map = _load_audit_map(audit_path)

    # Gather all valid v5 runs
    raw_entries: list[tuple[str, Path]] = []
    for sp, v5_root in (("train", train_v5_dir), ("test", test_v5_dir)):
        for rp in sorted(glob.glob(str(v5_root / "*" / "result.json"))):
            raw_entries.append((sp, Path(rp).parent))

    train_candidates = []
    loaded_by_sid: dict[str, dict[str, Any]] = {}
    for sp, sdir in raw_entries:
        res = json.loads((sdir / "result.json").read_text(encoding="utf-8"))
        sid = res["sample_id"]
        if sid not in split_meta:
            continue
        sm = split_meta[sid]
        assert sm["canonical_split"] == sp, f"Split mismatch for {sid}"
        loaded_by_sid[sid] = {"sdir": sdir, "res": res, **sm}
        if sp == "train":
            train_candidates.append({"sample_id": sid, **sm})

    train_core_ids, val_ids = _stratified_train_val_split(train_candidates, val_ratio=val_ratio, seed=seed)
    test_ids = {sid for sid, rec in loaded_by_sid.items() if rec["canonical_split"] == "test"}

    # Hard SPEC-001 zero-leakage assertions
    assert not (train_core_ids & val_ids), "Leakage between train_core and val!"
    assert not (train_core_ids & test_ids), "Leakage between train_core and test!"
    assert not (val_ids & test_ids), "Leakage between val and test!"
    assert test_ids == canonical_test_ids, (
        f"Frozen test mismatch: got {len(test_ids)}, expected {len(canonical_test_ids)}"
    )

    samples_rows = []
    physics_rows = []
    vetting_rows = []
    task1_rows, task2_rows, task3_rows, task4_rows = [], [], [], []
    aug_rows = []

    rgb_synthesized_count = 0

    for sid in sorted(loaded_by_sid.keys()):
        rec = loaded_by_sid[sid]
        sdir: Path = rec["sdir"]
        res: dict[str, Any] = rec["res"]
        if sid in train_core_ids:
            split = "train_core"
        elif sid in val_ids:
            split = "val"
        else:
            split = "test"

        # 1. Official RGB_0 / RGB_1 (or FITS-synthesized fallback for the 6 unsuccess cutouts)
        dst_rgb0 = rgb_out_dir / f"{sid}_rgb_0.png"
        dst_rgb1 = rgb_out_dir / f"{sid}_rgb_1.png"
        if sid in rgb0_map and sid in rgb1_map:
            shutil.copy2(rgb0_map[sid], dst_rgb0)
            shutil.copy2(rgb1_map[sid], dst_rgb1)
            rgb0_arr = np.array(Image.open(dst_rgb0).convert("RGB"))
            rgb1_arr = np.array(Image.open(dst_rgb1).convert("RGB"))
            rgb_source = "official_euclid_png"
        else:
            # Locate FITS dir
            fits_dir = REPO_ROOT / "data_extracted_full" / rec["canonical_split"] / rec["modeling_4class"] / sid
            if not fits_dir.exists():
                fits_dir = DEFAULT_UNSUCCESS_DIR / sid
            rgb0_arr = _synthesize_fits_rgb(fits_dir, stretch_hi=2.4)
            rgb1_arr = _synthesize_fits_rgb(fits_dir, stretch_hi=4.0)
            if rgb0_arr is None or rgb1_arr is None:
                # Last-resort fallback to aligned RGB panel from final_outline.png
                p5_tmp = _extract_5_panels(sdir / "final_outline.png")
                rgb0_arr = np.array(Image.fromarray(p5_tmp[3]).resize((300, 300), Image.Resampling.LANCZOS))
                rgb1_arr = rgb0_arr.copy()
                rgb_source = "panel_fallback"
            else:
                rgb_source = "fits_synthesized"
            Image.fromarray(rgb0_arr).save(dst_rgb0)
            Image.fromarray(rgb1_arr).save(dst_rgb1)
            rgb_synthesized_count += 1

        # 2. Extract 5 square diagnostic panels from v5 final_outline.png and build clean 512x512 2x2 composites
        p_vis, p_mge, p_bex, _p_rgb, p_out = _extract_5_panels(sdir / "final_outline.png")
        dst_raw2x2 = panel_out_dir / f"{sid}_panel_raw2x2.png"
        dst_out2x2 = panel_out_dir / f"{sid}_panel_outline2x2.png"
        _make_2x2(rgb0_arr, rgb1_arr, p_mge, p_bex, tile_px=256).save(dst_raw2x2, optimize=True)
        _make_2x2(p_vis, p_mge, p_bex, p_out, tile_px=256).save(dst_out2x2, optimize=True)

        # 3. Extract 59 physical features + 5 VLM sub-scores
        phys, vlm_eval = _extract_physics_and_eval(res)
        phys_summary = _compact_physics_summary(phys)
        zrow = zenodo.get(sid, {})

        # 4. Extract tree.json & contours.json for Form 2 (SL-p3m Candidate Vetting + Grading)
        tree = json.loads((sdir / "tree.json").read_text(encoding="utf-8")) if (sdir / "tree.json").exists() else {}
        contours = json.loads((sdir / "contours.json").read_text(encoding="utf-8")) if (sdir / "contours.json").exists() else {}
        win_id = tree.get("winner_node_id")
        win_node = next((n for n in tree.get("nodes", []) if n.get("node_id") == win_id), {})
        adjudication = tree.get("adjudication") or {}
        candidate_registry = tree.get("candidate_registry") or {}
        det_summaries = [
            {
                "id": d.get("id"),
                "kind": d.get("kind"),
                "centroid_xy": d.get("centroid_xy"),
                "radius_arcsec": d.get("radius_arcsec"),
                "pixels": d.get("pixels"),
            }
            for d in (contours.get("detections") or [])
        ]

        # Audit metadata strictly attached ONLY on train_core / val (never on frozen test)
        audit_info = audit_map.get(sid) if split != "test" else None

        rel_images = {
            "rgb_0": f"images/official_rgb/{sid}_rgb_0.png",
            "rgb_1": f"images/official_rgb/{sid}_rgb_1.png",
            "panel_raw2x2": f"images/clean_panels/{sid}_panel_raw2x2.png",
            "panel_outline2x2": f"images/clean_panels/{sid}_panel_outline2x2.png",
        }

        sample_record = {
            "sample_id": sid,
            "split": split,
            "canonical_split": rec["canonical_split"],
            "vi_grade": rec["vi_grade"],
            "expert_score": rec["expert_score"],
            "modeling_4class": rec["modeling_4class"],
            "modeling_binary": rec["modeling_binary"],
            "ra_deg": _to_float_or_none(zrow.get("right_ascension")),
            "dec_deg": _to_float_or_none(zrow.get("declination")),
            "rgb_source": rgb_source,
            "images": rel_images,
            "rule_pred_grade": (res.get("grading") or {}).get("pred_grade"),
            "winning_branch": win_node.get("branch_id", "main"),
            "vlm_overall_score": vlm_eval["eval_overall"],
            "audit_verdict": audit_info["verdict"] if audit_info else None,
        }
        samples_rows.append(sample_record)

        physics_rows.append({
            "sample_id": sid,
            "split": split,
            "vi_grade": rec["vi_grade"],
            "modeling_4class": rec["modeling_4class"],
            "modeling_binary": rec["modeling_binary"],
            "expert_score": rec["expert_score"],
            "physics_features": phys,
            "vlm_eval_scores": vlm_eval,
            "physics_summary_text": phys_summary,
        })

        vetting_rows.append({
            "sample_id": sid,
            "split": split,
            "vi_grade": rec["vi_grade"],
            "modeling_4class": rec["modeling_4class"],
            "winning_branch": win_node.get("branch_id", "main"),
            "num_branches": tree.get("num_branches", 1),
            "foreground": contours.get("foreground"),
            "final_detections": det_summaries,
            "candidate_registry": candidate_registry,
            "adjudication_winner_branch": adjudication.get("winner_branch_id"),
            "adjudication_reasoning": adjudication.get("reasoning"),
            "audit": audit_info,
        })

        # Unified task manifests (support BOTH vision_only and vision_plus_physics ablations!)
        base_task = {
            "sample_id": sid,
            "split": split,
            "images": rel_images,
            "physics_summary_text": phys_summary,
            "expert_score": rec["expert_score"],
        }
        task1_rows.append({**base_task, "task": "vi_3class", "label": rec["vi_grade"], "label_space": ["A", "B", "C"]})
        task2_rows.append({**base_task, "task": "modeling_4class", "label": rec["modeling_4class"], "label_space": ["A", "B", "C", "unsuccess"]})
        task3_rows.append({**base_task, "task": "modeling_binary", "label": rec["modeling_binary"], "label_space": ["modeled_lens", "unsuccess"]})
        task4_rows.append({
            **base_task,
            "task": "sl_p3m_vetting_grading",
            "vi_grade": rec["vi_grade"],
            "modeling_4class": rec["modeling_4class"],
            "modeling_binary": rec["modeling_binary"],
            "winning_branch": win_node.get("branch_id", "main"),
            "final_detections": det_summaries,
            "candidate_registry": candidate_registry,
            "adjudication_reasoning": adjudication.get("reasoning"),
            "audit_verdict": audit_info["verdict"] if audit_info else None,
            "audit_tags": audit_info["tags"] if audit_info else [],
        })

        # D4 8x augmentation index STRICTLY on train_core only
        if split == "train_core":
            for op in D4_OPS:
                aug_rows.append({
                    "aug_id": f"{sid}__{op}",
                    "sample_id": sid,
                    "split": "train_core",
                    "d4_op": op,
                    "vi_grade": rec["vi_grade"],
                    "modeling_4class": rec["modeling_4class"],
                    "modeling_binary": rec["modeling_binary"],
                    "expert_score": rec["expert_score"],
                    "panel_raw2x2": rel_images["panel_raw2x2"],
                    "panel_outline2x2": rel_images["panel_outline2x2"],
                    "apply_per_quadrant": True,
                })

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write_jsonl(meta_dir / "samples.jsonl", samples_rows)
    _write_jsonl(meta_dir / "physics_features.jsonl", physics_rows)
    _write_jsonl(meta_dir / "vetting_and_audit.jsonl", vetting_rows)
    _write_jsonl(tasks_dir / "task1_vi_3class.jsonl", task1_rows)
    _write_jsonl(tasks_dir / "task2_modeling_4class.jsonl", task2_rows)
    _write_jsonl(tasks_dir / "task3_modeling_binary.jsonl", task3_rows)
    _write_jsonl(tasks_dir / "task4_sl_p3m_vetting_grading.jsonl", task4_rows)
    _write_jsonl(tasks_dir / "train_core_d4_aug_index.jsonl", aug_rows)

    # Canonical splits.json
    split_counts: dict[str, Any] = {}
    for sp in ("train_core", "val", "test"):
        sub = [r for r in samples_rows if r["split"] == sp]
        split_counts[sp] = {
            "total": len(sub),
            "vi_3class": dict(sorted(Counter(r["vi_grade"] for r in sub).items())),
            "modeling_4class": dict(sorted(Counter(r["modeling_4class"] for r in sub).items())),
            "modeling_binary": dict(sorted(Counter(r["modeling_binary"] for r in sub).items())),
            "audit_verdict": dict(sorted(Counter(str(r["audit_verdict"]) for r in sub if r["audit_verdict"]).items())),
        }

    splits_obj = {
        "schema_version": "euclid_q1_sl_vi_v1",
        "seed": seed,
        "val_ratio_within_train": val_ratio,
        "frozen_test_source": "data_splits/full_splits_zenodo_3class.json",
        "zero_leakage_verified": True,
        "rgb_synthesized_fallback_count": rgb_synthesized_count,
        "d4_train_core_views": len(aug_rows),
        "counts": split_counts,
        "train_core_ids": sorted(train_core_ids),
        "val_ids": sorted(val_ids),
        "test_ids": sorted(test_ids),
    }
    (meta_dir / "splits.json").write_text(json.dumps(splits_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    # Zenodo Dataset Card (README.md)
    tc = split_counts["train_core"]
    vc = split_counts["val"]
    ec = split_counts["test"]
    readme = f"""# Euclid Q1 Strong Gravitational Lens Visual Inspection & Post-Training Dataset (`euclid_q1_sl_vi_v1`)

A clean, zero-leakage multimodal benchmark and post-training dataset derived from **Euclid Quick Data Release 1 (Q1)** strong gravitational lens candidates, combining official Euclid VIS+NIR color cutouts, PSF-convolved Multi-Gaussian Expansion (MGE) residual maps, VIS−NISP blue-excess maps, `SL-Graph Lite` candidate outlines, 59 deterministic physical diagnostics, and independent human/VLM visual audit annotations.

## 1. Split Summary & Zero-Leakage Guarantee

- **Total Valid Multimodal Systems**: `{len(samples_rows)}` (`369` Train + `92` Frozen Test; 2 corrupt-FITS systems excluded uniformly).
- **Frozen Test (`test`, N={ec['total']})**: Identical to the blind evaluation split in the accompanying AAS manuscript (`data_splits/full_splits_zenodo_3class.json`). Never used for training, augmentation, hyperparameter tuning, or model selection.
- **Train Split (`train_core` + `val`)**: Jointly stratified by `(vi_grade, modeling_4class)` with fixed seed `{seed}`.
- **$D_4$ Dihedral 8× Augmentation**: Strictly restricted to `train_core` (`{tc['total']} × 8 = {len(aug_rows)}` equivariant sky views; applied per-quadrant so panel layout semantics remain fixed).

| Split | Total | VI 3-Class (`A / B / C`) | Modeling 4-Class (`A / B / C / unsuccess`) | Modeling Binary (`modeled_lens / unsuccess`) |
| :--- | ---: | :--- | :--- | :--- |
| `train_core` | {tc['total']} | {tc['vi_3class'].get('A',0)} / {tc['vi_3class'].get('B',0)} / {tc['vi_3class'].get('C',0)} | {tc['modeling_4class'].get('A',0)} / {tc['modeling_4class'].get('B',0)} / {tc['modeling_4class'].get('C',0)} / {tc['modeling_4class'].get('unsuccess',0)} | {tc['modeling_binary'].get('modeled_lens',0)} / {tc['modeling_binary'].get('unsuccess',0)} |
| `val` | {vc['total']} | {vc['vi_3class'].get('A',0)} / {vc['vi_3class'].get('B',0)} / {vc['vi_3class'].get('C',0)} | {vc['modeling_4class'].get('A',0)} / {vc['modeling_4class'].get('B',0)} / {vc['modeling_4class'].get('C',0)} / {vc['modeling_4class'].get('unsuccess',0)} | {vc['modeling_binary'].get('modeled_lens',0)} / {vc['modeling_binary'].get('unsuccess',0)} |
| `test` *(Frozen)* | {ec['total']} | {ec['vi_3class'].get('A',0)} / {ec['vi_3class'].get('B',0)} / {ec['vi_3class'].get('C',0)} | {ec['modeling_4class'].get('A',0)} / {ec['modeling_4class'].get('B',0)} / {ec['modeling_4class'].get('C',0)} / {ec['modeling_4class'].get('unsuccess',0)} | {ec['modeling_binary'].get('modeled_lens',0)} / {ec['modeling_binary'].get('unsuccess',0)} |

## 2. Directory Structure

```text
euclid_q1_sl_vi_v1/
├── README.md
├── SHA256SUMS.txt
├── metadata/
│   ├── splits.json                  # Canonical train_core / val / test IDs and class counts
│   ├── samples.jsonl                # Master index (labels, coordinates, image paths, provenance)
│   ├── physics_features.jsonl       # 59 deterministic physical features + 5 VLM outlining sub-scores
│   └── vetting_and_audit.jsonl      # Candidate registry, branch adjudication, and train-only visual audit
├── images/
│   ├── official_rgb/                # 300x300 VIS+NIR color cutouts (rgb_0, rgb_1)
│   └── clean_panels/                # Borderless 512x512 2x2 diagnostic composites
│       ├── <id>_panel_raw2x2.png    # [TL: RGB_0 | TR: RGB_1 | BL: MGE Residual | BR: Blue Excess]
│       └── <id>_panel_outline2x2.png# [TL: VIS Raw | TR: MGE Residual | BL: Blue Excess | BR: Outlines]
└── tasks/
    ├── task1_vi_3class.jsonl                # Official Euclid VI grading: A / B / C
    ├── task2_modeling_4class.jsonl          # Modeling-aware grading: A / B / C / unsuccess
    ├── task3_modeling_binary.jsonl          # Modeling success vs. unsuccess: modeled_lens / unsuccess
    ├── task4_sl_p3m_vetting_grading.jsonl   # 2-turn SL-p3m Candidate Vetting + Grading
    └── train_core_d4_aug_index.jsonl        # Deterministic D4 8x augmentation index (train_core only)
```

## 3. Per-Quadrant $D_4$ Symmetry Transform (Zero Layout Scramble)

`panel_raw2x2.png` contains four borderless, text-free `256×256` sky panels (`TL=RGB_0`, `TR=RGB_1`, `BL=MGE Residual`, `BR=Blue Excess`). During training on `train_core`, apply the same $D_4$ operation (`rot90`, `rot180`, `rot270`, `flip_h`, `flip_v`, `transpose`, `antitranspose`) **independently to each `256×256` quadrant** so quadrant semantics stay invariant while the sky orientation spans all 8 dihedral symmetries.

## 4. Provenance & Integrity

- Official Euclid RGB cutouts are included for `{len(samples_rows) - rgb_synthesized_count}` systems; `{rgb_synthesized_count}` `unsuccess` cutouts lacking upstream PNGs have FITS-synthesized RGB equivalents flagged via `"rgb_source": "fits_synthesized"` in `metadata/samples.jsonl`.
- Verify metadata and task manifest checksums with `sha256sum -c SHA256SUMS.txt`.
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    # SHA-256 checksums for all metadata & task files
    checksum_lines = []
    for p in sorted(list(meta_dir.glob("*")) + list(tasks_dir.glob("*")) + [out_dir / "README.md"]):
        rel = p.relative_to(out_dir).as_posix()
        checksum_lines.append(f"{_sha256_file(p)}  {rel}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    return splits_obj


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Zenodo-ready Euclid Q1 VI & Post-Training dataset.")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "datasets" / "euclid_q1_sl_vi_v1")
    ap.add_argument("--train-v5-dir", type=Path, default=REPO_ROOT / "outputs" / "full_train_zenodo_v12_rule_v5")
    ap.add_argument("--test-v5-dir", type=Path, default=REPO_ROOT / "outputs" / "full_test_zenodo_v12_rule_v5")
    ap.add_argument("--splits-path", type=Path, default=REPO_ROOT / "data_splits" / "full_splits_zenodo_3class.json")
    ap.add_argument("--zenodo-csv", type=Path, default=DEFAULT_ZENODO_CSV)
    ap.add_argument(
        "--audit-json",
        type=Path,
        default=REPO_ROOT / "data_splits" / "train_v5_visual_audit_368.json",
        help="Optional 368-sample train visual audit JSON path",
    )
    ap.add_argument("--val-ratio", type=float, default=0.16)
    ap.add_argument("--seed", type=int, default=20261215)
    args = ap.parse_args()

    summary = build_dataset(
        out_dir=args.out_dir,
        train_v5_dir=args.train_v5_dir,
        test_v5_dir=args.test_v5_dir,
        splits_path=args.splits_path,
        zenodo_csv=args.zenodo_csv,
        audit_path=args.audit_json,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    print(json.dumps(summary["counts"], ensure_ascii=False, indent=2))
    print(f"Built Zenodo dataset at {args.out_dir} (D4 train_core views={summary['d4_train_core_views']})")


if __name__ == "__main__":
    main()
