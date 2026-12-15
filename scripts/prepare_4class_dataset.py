"""Organize 4-class (A/B/C/unsuccess) full and small train/val-test splits with strict zero leakage."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import random
import shutil

from sl_vision.paths import DEFAULT_PNG_TEST_DIR, DEFAULT_PNG_TRAIN_DIR, DEFAULT_UNSUCCESS_DIR


def build_4class_splits(
    unsuccess_root: Path = DEFAULT_UNSUCCESS_DIR,
    full_3class_manifest: Path = Path("data_splits/full_splits.json"),
    small_3class_manifest: Path = Path("data_splits/splits.json"),
    full_extracted_dir: Path = Path("data_extracted_full"),
    small_extracted_dir: Path = Path("data_extracted"),
    full_4class_out: Path = Path("data_splits/full_splits_4class.json"),
    small_4class_out: Path = Path("data_splits/splits_4class.json"),
    png_train_dir: Path = DEFAULT_PNG_TRAIN_DIR,
    png_test_dir: Path = DEFAULT_PNG_TEST_DIR,
    seed: int = 20261203,
) -> dict:
    full_3 = json.loads(full_3class_manifest.read_text(encoding="utf-8"))
    small_3 = json.loads(small_3class_manifest.read_text(encoding="utf-8"))

    abc_full_ids = {r["sample_id"] for r in full_3["train"] + full_3["test"]}
    abc_small_ids = {r["sample_id"] for r in small_3["train"] + small_3["test"]}

    all_u_dirs = sorted(
        p for p in unsuccess_root.iterdir()
        if p.is_dir() and not p.name.startswith(".") and list(p.glob("*.fits"))
    )
    overlap_ids = sorted(p.name for p in all_u_dirs if p.name in abc_full_ids)
    pure_u_dirs = [p for p in all_u_dirs if p.name not in abc_full_ids]

    # Stratify pure unsuccess by PNG availability so train/test have matching RGB coverage
    u_with_png = [p for p in pure_u_dirs if list(p.glob("rgb*.png"))]
    u_fits_only = [p for p in pure_u_dirs if not list(p.glob("rgb*.png"))]

    rng = random.Random(seed)
    rng.shuffle(u_with_png)
    rng.shuffle(u_fits_only)

    n_val_png = max(1, round(len(u_with_png) * 0.20))
    n_val_fo = max(1, round(len(u_fits_only) * 0.20)) if u_fits_only else 0

    u_test_dirs = sorted(u_with_png[:n_val_png] + u_fits_only[:n_val_fo], key=lambda p: p.name)
    u_train_dirs = sorted(u_with_png[n_val_png:] + u_fits_only[n_val_fo:], key=lambda p: p.name)

    # Small split: 12 train (strictly from u_train_dirs with PNG) and 6 test (strictly from u_test_dirs with PNG)
    u_train_png_pool = [p for p in u_train_dirs if list(p.glob("rgb*.png"))]
    u_test_png_pool = [p for p in u_test_dirs if list(p.glob("rgb*.png"))]
    rng_s = random.Random(seed + 1)
    u_small_train = sorted(rng_s.sample(u_train_png_pool, min(12, len(u_train_png_pool))), key=lambda p: p.name)
    u_small_test = sorted(rng_s.sample(u_test_png_pool, min(6, len(u_test_png_pool))), key=lambda p: p.name)

    def _copy_sample_dir(src_dir: Path, dst_dir: Path) -> None:
        dst_dir.mkdir(parents=True, exist_ok=True)
        for fname in sorted(src_dir.iterdir()):
            if not fname.is_file():
                continue
            if fname.suffix == ".fits" and fname.name.startswith(src_dir.name):
                dst = dst_dir / fname.name
                if not dst.exists():
                    shutil.copy2(fname, dst)
            elif fname.name.startswith("rgb") and fname.suffix == ".png":
                dst = dst_dir / fname.name
                if not dst.exists():
                    shutil.copy2(fname, dst)

    for p in u_train_dirs:
        _copy_sample_dir(p, full_extracted_dir / "train" / "unsuccess" / p.name)
    for p in u_test_dirs:
        _copy_sample_dir(p, full_extracted_dir / "test" / "unsuccess" / p.name)
    for p in u_small_train:
        _copy_sample_dir(p, small_extracted_dir / "train" / "unsuccess" / p.name)
    for p in u_small_test:
        _copy_sample_dir(p, small_extracted_dir / "test" / "unsuccess" / p.name)

    # Save 4-class manifests
    full_4 = {
        "seed": seed,
        "excluded_overlap_with_abc": overlap_ids,
        "train": full_3["train"] + [{"sample_id": p.name, "category": "unsuccess"} for p in u_train_dirs],
        "test": full_3["test"] + [{"sample_id": p.name, "category": "unsuccess"} for p in u_test_dirs],
    }
    small_4 = {
        "seed": seed,
        "excluded_overlap_with_abc": overlap_ids,
        "train": small_3["train"] + [{"sample_id": p.name, "category": "unsuccess"} for p in u_small_train],
        "test": small_3["test"] + [{"sample_id": p.name, "category": "unsuccess"} for p in u_small_test],
    }
    full_4class_out.write_text(json.dumps(full_4, ensure_ascii=False, indent=2), encoding="utf-8")
    small_4class_out.write_text(json.dumps(small_4, ensure_ascii=False, indent=2), encoding="utf-8")

    # Also supplement train & test PNG folders under DATA_ROOT and write 4-class CSVs
    def _update_png_csv(orig_csv: Path, out_csv: Path, out_dir: Path, u_dirs: list[Path]) -> int:
        rows = []
        if orig_csv.exists():
            with orig_csv.open("r", encoding="utf-8") as f:
                rows.extend(list(csv.DictReader(f)))
        added = 0
        for p in u_dirs:
            pngs = sorted(p.glob("rgb*.png"))
            if not pngs:
                continue
            out_names = []
            for img in pngs:
                dest_name = f"{p.name}_{img.name}"
                dest = out_dir / dest_name
                if not dest.exists():
                    shutil.copy2(img, dest)
                out_names.append(dest_name)
            rows.append({"sample_id": p.name, "category": "unsuccess", "png_files": ";".join(out_names)})
            added += 1
        with out_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["sample_id", "category", "png_files"])
            writer.writeheader()
            writer.writerows(rows)
        return added

    png_tr_added = _update_png_csv(png_train_dir / "train.csv", png_train_dir / "train_4class.csv", png_train_dir, u_train_dirs)
    png_te_added = _update_png_csv(png_test_dir / "test.csv", png_test_dir / "test_4class.csv", png_test_dir, u_test_dirs)

    # Strict zero-leakage assertions
    f_tr = {r["sample_id"] for r in full_4["train"]}
    f_te = {r["sample_id"] for r in full_4["test"]}
    s_tr = {r["sample_id"] for r in small_4["train"]}
    s_te = {r["sample_id"] for r in small_4["test"]}
    assert f_tr.isdisjoint(f_te), "Full train/test overlap!"
    assert s_tr.isdisjoint(s_te), "Small train/test overlap!"
    assert s_tr.issubset(f_tr), "Small train not subset of full train!"
    assert s_te.issubset(f_te), "Small test not subset of full test!"

    def _counts(recs):
        c = {}
        for r in recs:
            c[r["category"]] = c.get(r["category"], 0) + 1
        return c

    return {
        "excluded_overlap_ids": overlap_ids,
        "full_train_total": len(full_4["train"]),
        "full_train_counts": _counts(full_4["train"]),
        "full_test_total": len(full_4["test"]),
        "full_test_counts": _counts(full_4["test"]),
        "small_train_total": len(small_4["train"]),
        "small_train_counts": _counts(small_4["train"]),
        "small_test_total": len(small_4["test"]),
        "small_test_counts": _counts(small_4["test"]),
        "png_train_unsuccess_added": png_tr_added,
        "png_test_unsuccess_added": png_te_added,
    }


if __name__ == "__main__":
    print(json.dumps(build_4class_splits(), ensure_ascii=False, indent=2))
