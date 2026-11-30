"""Stratified train/test dataset split and on-demand extraction from newdata.tar.gz."""
from __future__ import annotations

import json
import random
import tarfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

DEFAULT_ARCHIVE = Path("/Users/auhuf/code/sl-agent/data/newdata.tar.gz")
DEFAULT_SPLIT_COUNTS = {
    "train": {"A": 12, "B": 8, "C": 4},
    "test": {"A": 6, "B": 4, "C": 2},
}


@dataclass(frozen=True)
class SampleRecord:
    sample_id: str
    category: str
    archive_prefix: str
    fits_member: str
    rgb_members: list[str]


def scan_archive(archive_path: Path = DEFAULT_ARCHIVE) -> dict[str, list[SampleRecord]]:
    """Index all unique samples (A/B/C) inside newdata.tar.gz without extracting."""
    archive_path = Path(archive_path)
    by_target: dict[tuple[str, str], dict[str, list[str]]] = defaultdict(lambda: {"fits": [], "rgb": []})

    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            parts = [p for p in member.name.split("/") if p]
            # Only top-level sample files: <CAT>/<SAMPLE_ID>/<FILE>
            if len(parts) != 3:
                continue
            cat, sid, fname = parts
            if cat not in {"A", "B", "C"}:
                continue
            low = fname.lower()
            if low.endswith(".fits"):
                by_target[(cat, sid)]["fits"].append(member.name)
            elif low.endswith(".png") and low.startswith("rgb"):
                by_target[(cat, sid)]["rgb"].append(member.name)

    grouped: dict[str, list[SampleRecord]] = {"A": [], "B": [], "C": []}
    for (cat, sid), files in sorted(by_target.items()):
        if not files["fits"]:
            continue
        # Prefer the primary <sid>.fits if multiple exist
        fits_sorted = sorted(files["fits"], key=lambda p: (Path(p).stem != sid, p))
        grouped[cat].append(
            SampleRecord(
                sample_id=sid,
                category=cat,
                archive_prefix=f"{cat}/{sid}",
                fits_member=fits_sorted[0],
                rgb_members=sorted(files["rgb"]),
            )
        )
    return grouped


def build_stratified_split(
    archive_path: Path = DEFAULT_ARCHIVE,
    output_manifest: Path | None = None,
    seed: int = 20261129,
    counts: dict[str, dict[str, int]] | None = None,
) -> dict:
    """Create deterministic, zero-overlap stratified train/test manifest."""
    counts = counts or DEFAULT_SPLIT_COUNTS
    grouped = scan_archive(archive_path)
    rng = random.Random(seed)

    train_records: list[SampleRecord] = []
    test_records: list[SampleRecord] = []

    for cat in ("A", "B", "C"):
        pool = list(grouped[cat])
        rng.shuffle(pool)
        n_train = counts["train"][cat]
        n_test = counts["test"][cat]
        if n_train + n_test > len(pool):
            raise ValueError(f"Requested {n_train + n_test} for {cat}, only {len(pool)} available")
        train_records.extend(pool[:n_train])
        test_records.extend(pool[n_train : n_train + n_test])

    # Sort deterministically by (category, sample_id)
    train_records.sort(key=lambda r: (r.category, r.sample_id))
    test_records.sort(key=lambda r: (r.category, r.sample_id))

    train_ids = {r.sample_id for r in train_records}
    test_ids = {r.sample_id for r in test_records}
    assert train_ids.isdisjoint(test_ids), "Train/test overlap detected!"

    manifest = {
        "schema": "sl_vision_split_v1",
        "archive_path": str(Path(archive_path).resolve()),
        "seed": seed,
        "test_frozen": True,
        "counts": {
            "train": {c: sum(1 for r in train_records if r.category == c) for c in ("A", "B", "C")},
            "test": {c: sum(1 for r in test_records if r.category == c) for c in ("A", "B", "C")},
        },
        "train": [asdict(r) for r in train_records],
        "test": [asdict(r) for r in test_records],
    }
    if output_manifest is not None:
        output_manifest = Path(output_manifest)
        output_manifest.parent.mkdir(parents=True, exist_ok=True)
        output_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def extract_split_samples(
    manifest_path: Path,
    dest_dir: Path,
    splits: Iterable[str] = ("train", "test"),
) -> dict[str, list[Path]]:
    """Extract only the FITS + RGB files listed in splits.json to dest_dir/<split>/<cat>/<sample_id>."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    archive_path = Path(manifest["archive_path"])
    dest_dir = Path(dest_dir)

    needed: dict[str, tuple[str, dict]] = {}
    for split_name in splits:
        for rec in manifest[split_name]:
            needed[rec["fits_member"]] = (split_name, rec)
            for rgb in rec["rgb_members"]:
                needed[rgb] = (split_name, rec)

    # Skip archive scan if every target file already exists
    missing = set()
    for member_name, (split_name, rec) in needed.items():
        target = dest_dir / split_name / rec["category"] / rec["sample_id"] / Path(member_name).name
        if not target.exists():
            missing.add(member_name)

    if missing:
        with tarfile.open(archive_path, "r:gz") as tf:
            for member in tf.getmembers():
                if member.name not in missing:
                    continue
                split_name, rec = needed[member.name]
                out_dir = dest_dir / split_name / rec["category"] / rec["sample_id"]
                out_dir.mkdir(parents=True, exist_ok=True)
                out_file = out_dir / Path(member.name).name
                src = tf.extractfile(member)
                if src is not None:
                    out_file.write_bytes(src.read())

    result: dict[str, list[Path]] = {}
    for split_name in splits:
        result[split_name] = [
            dest_dir / split_name / rec["category"] / rec["sample_id"]
            for rec in manifest[split_name]
        ]
    return result
