from pathlib import Path
import json
from sl_vision.dataset import DEFAULT_ARCHIVE, build_stratified_split, extract_split_samples


def test_stratified_split_zero_leakage(tmp_path: Path):
    manifest_path = tmp_path / "splits.json"
    manifest = build_stratified_split(DEFAULT_ARCHIVE, output_manifest=manifest_path, seed=20261129)
    assert manifest["counts"]["train"] == {"A": 12, "B": 8, "C": 4}
    assert manifest["counts"]["test"] == {"A": 6, "B": 4, "C": 2}
    assert len(manifest["train"]) == 24
    assert len(manifest["test"]) == 12
    train_ids = {r["sample_id"] for r in manifest["train"]}
    test_ids = {r["sample_id"] for r in manifest["test"]}
    assert train_ids.isdisjoint(test_ids)
    # Reproducibility check
    manifest2 = build_stratified_split(DEFAULT_ARCHIVE, seed=20261129)
    assert [r["sample_id"] for r in manifest["train"]] == [r["sample_id"] for r in manifest2["train"]]
    assert [r["sample_id"] for r in manifest["test"]] == [r["sample_id"] for r in manifest2["test"]]
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["test_frozen"] is True
