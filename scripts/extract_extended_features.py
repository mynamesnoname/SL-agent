"""Extract & cache extended foreground/morphology/detachment features for all 4-class Train & Test samples.

Prints Train-only feature correlations with (Lens vs Unsuccess) and (A vs B/C) so feature
selection & monotone sign choices never peek at the frozen Test set (SPEC-001).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sl_vision.io_utils import load_sample
from sl_vision.morphology_features import compute_extended_morphology_features


def extract_split(split_name: str, out_dir: Path, data_root: Path, records: list[dict]) -> dict[str, dict]:
    feats_by_key: dict[str, dict] = {}
    for rec in records:
        cat = rec["category"]
        sid = rec["sample_id"]
        key = f"{cat}_{sid}"
        res_dir = out_dir / key
        rf = res_dir / "result.json"
        if not rf.exists():
            continue
        r = json.loads(rf.read_text(encoding="utf-8"))
        if "error" in r or "grading" not in r:
            continue
        bi = r.get("best_iteration", 0)
        sf = res_dir / f"state_{bi}.json"
        if not sf.exists():
            continue
        state = json.loads(sf.read_text(encoding="utf-8"))
        sample_dir = data_root / split_name / cat / sid
        if not sample_dir.exists():
            # fallback for unsuccess under DEFAULT_UNSUCCESS_DIR
            from sl_vision.paths import DEFAULT_UNSUCCESS_DIR
            alt = DEFAULT_UNSUCCESS_DIR / sid
            if alt.exists():
                sample_dir = alt
            else:
                continue
        sample = load_sample(sample_dir, category=cat)
        ext = compute_extended_morphology_features(sample, state, r)
        base = r["grading"]["features"]
        merged = {**base, **ext}
        feats_by_key[key] = {"category": cat, "sample_id": sid, "features": merged}
    return feats_by_key


def main() -> None:
    manifest = json.loads(Path("data_splits/full_splits_4class.json").read_text(encoding="utf-8"))
    data_root = Path("data_extracted_full")
    train_feats = extract_split("train", Path("outputs/full_train_v10"), data_root, manifest["train"])
    test_feats = extract_split("test", Path("outputs/full_test_v10"), data_root, manifest["test"])

    out_path = Path("outputs/extended_features_4class.json")
    out_path.write_text(json.dumps({"train": train_feats, "test": test_feats}, indent=2), encoding="utf-8")
    print(f"Saved extended features: train={len(train_feats)}, test={len(test_feats)} -> {out_path}")

    # Train-only diagnostic: point-biserial correlation with y_lens (A/B/C=1 vs unsuccess=0)
    rows = list(train_feats.values())
    y_lens = np.array([1.0 if r["category"] != "unsuccess" else 0.0 for r in rows])
    y_a = np.array([1.0 if r["category"] == "A" else 0.0 for r in rows if r["category"] != "unsuccess"])
    lens_rows = [r for r in rows if r["category"] != "unsuccess"]

    all_keys = sorted(k for k, v in rows[0]["features"].items() if isinstance(v, (int, float, bool)))
    print("\n=== TRAIN-ONLY FEATURE DIAGNOSTICS (sorted by |r_lens|) ===")
    stats = []
    for k in all_keys:
        vals = np.array([float(r["features"].get(k, 0.0) or 0.0) for r in rows])
        if np.std(vals) < 1e-12:
            continue
        r_lens = float(np.corrcoef(vals, y_lens)[0, 1])
        v_lens = np.array([float(r["features"].get(k, 0.0) or 0.0) for r in lens_rows])
        r_a = float(np.corrcoef(v_lens, y_a)[0, 1]) if np.std(v_lens) > 1e-12 else 0.0
        m_a = float(np.mean([float(r["features"].get(k, 0.0) or 0.0) for r in rows if r["category"] == "A"]))
        m_b = float(np.mean([float(r["features"].get(k, 0.0) or 0.0) for r in rows if r["category"] == "B"]))
        m_u = float(np.mean([float(r["features"].get(k, 0.0) or 0.0) for r in rows if r["category"] == "unsuccess"]))
        stats.append((abs(r_lens), r_lens, r_a, k, m_a, m_b, m_u))

    stats.sort(reverse=True)
    print(f"{'Feature':<30} {'r_lens':>8} {'r_A|lens':>9} {'Mean(A)':>9} {'Mean(B)':>9} {'Mean(U)':>9}")
    print("-" * 80)
    for _, rl, ra, k, ma, mb, mu in stats[:30]:
        print(f"{k:<30} {rl:+8.3f} {ra:+9.3f} {ma:9.3f} {mb:9.3f} {mu:9.3f}")


if __name__ == "__main__":
    main()
