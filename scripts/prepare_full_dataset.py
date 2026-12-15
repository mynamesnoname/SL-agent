"""Extract the full 262-train / 65-test dataset from newdata.tar.gz matching train.csv and test.csv."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import tarfile


from sl_vision.paths import DEFAULT_ARCHIVE, DEFAULT_PNG_TEST_DIR, DEFAULT_PNG_TRAIN_DIR


def prepare_full_dataset(
    archive_path: Path = DEFAULT_ARCHIVE,
    train_csv: Path = DEFAULT_PNG_TRAIN_DIR / "train.csv",
    test_csv: Path = DEFAULT_PNG_TEST_DIR / "test.csv",
    extracted_dir: Path = Path("data_extracted_full"),
    manifest_out: Path = Path("data_splits/full_splits.json"),
) -> dict[str, int]:
    def _read_csv(p: Path) -> dict[str, str]:
        out: dict[str, str] = {}
        with p.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                out[row["sample_id"].strip()] = row["category"].strip()
        return out

    train_map = _read_csv(train_csv)
    test_map = _read_csv(test_csv)
    assert set(train_map).isdisjoint(set(test_map)), "Train/test leakage detected!"

    manifest = {
        "train": [{"sample_id": sid, "category": cat} for sid, cat in sorted(train_map.items(), key=lambda kv: (kv[1], kv[0]))],
        "test": [{"sample_id": sid, "category": cat} for sid, cat in sorted(test_map.items(), key=lambda kv: (kv[1], kv[0]))],
    }
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    extracted_dir.mkdir(parents=True, exist_ok=True)
    n_files = 0
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            parts = Path(member.name).parts
            # Expected: <CAT>/<SAMPLE_ID>/<filename> or newdata/<CAT>/<SAMPLE_ID>/<filename>
            if len(parts) < 3:
                continue
            sid = parts[-2]
            fname = parts[-1]
            if sid in train_map:
                split, cat = "train", train_map[sid]
            elif sid in test_map:
                split, cat = "test", test_map[sid]
            else:
                continue
            dest = extracted_dir / split / cat / sid / fname
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            src_f = tf.extractfile(member)
            if src_f is not None:
                dest.write_bytes(src_f.read())
                n_files += 1
    return {"train": len(train_map), "test": len(test_map), "extracted_files": n_files}


if __name__ == "__main__":
    info = prepare_full_dataset()
    print(json.dumps(info, indent=2))
