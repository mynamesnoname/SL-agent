"""Iterative Train-dev tuning harness for the VLM Red-Flag Scorer (strictly Train-only, SPEC-001)."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import sys
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sl_vision.llm_client import DeepSeekVisionClient
from sl_vision.vlm_veto import VLM_FEATURE_KEYS, VLMRedFlagScorer


def get_train_dev_keys(ext_train: dict[str, dict], seed: int = 20261203) -> list[str]:
    """Deterministic stratified 24-sample Train-dev set: 8 A, 4 B, 2 C, 10 unsuccess."""
    rng = random.Random(seed)
    by_cat: dict[str, list[str]] = {"A": [], "B": [], "C": [], "unsuccess": []}
    for k in sorted(ext_train.keys()):
        by_cat[ext_train[k]["category"]].append(k)
    targets = {"A": 8, "B": 4, "C": 2, "unsuccess": 10}
    chosen: list[str] = []
    for cat, n in targets.items():
        pool = list(by_cat[cat])
        rng.shuffle(pool)
        chosen.extend(pool[:n])
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="v1")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    ext = json.loads(Path("outputs/extended_features_4class.json").read_text(encoding="utf-8"))
    ext_train = ext["train"]
    dev_keys = get_train_dev_keys(ext_train)

    out_dir = Path("outputs/vlm_veto_tune")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"dev_{args.version}.json"
    existing: dict[str, dict] = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {}

    todo = [k for k in dev_keys if k not in existing]
    print(f"[VLM Tune {args.version}] Dev set={len(dev_keys)}, cached={len(existing)}, todo={len(todo)}")

    if todo:
        def _worker(key: str) -> tuple[str, dict]:
            client = DeepSeekVisionClient()
            scorer = VLMRedFlagScorer(client, prompt_version=args.version)
            panel_path = Path("outputs/full_train_v10") / key / "final_outline.png"
            res = scorer.score_sample(panel_path, ext_train[key]["features"])
            res["category"] = ext_train[key]["category"]
            return key, res

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_worker, k): k for k in todo}
            for fut in as_completed(futs):
                k = futs[fut]
                try:
                    key, res = fut.result()
                    existing[key] = res
                    out_file.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
                    print(f"  done {key} ({res['category']}): score={res['lens_authenticity_score']} | {res['impostor_type']} | {res['reason'][:50]}")
                except Exception as exc:
                    print(f"  ERROR {k}: {exc}")

    # Evaluate strictly on Train-dev
    rows = [(k, existing[k]) for k in dev_keys if k in existing]
    y_lens = np.array([1 if r["category"] != "unsuccess" else 0 for _, r in rows])
    scores = np.array([float(r["lens_authenticity_score"]) for _, r in rows])
    auc = float(roc_auc_score(y_lens, scores))

    print(f"\n=== TRAIN-DEV REPORT ({args.version}, n={len(rows)}) ===")
    print(f"lens_authenticity_score ROC-AUC (Lens vs Unsuccess): {auc:.3f}")
    for cat in ("A", "B", "C", "unsuccess"):
        vals = [float(r["lens_authenticity_score"]) for _, r in rows if r["category"] == cat]
        if vals:
            print(f"  {cat:<10} mean={np.mean(vals):.2f}, med={np.median(vals):.2f}, min={np.min(vals):.1f}, max={np.max(vals):.1f}")

    print("\nPer-rubric ROC-AUC (Lens=1 vs Unsuccess=0; <0.5 means higher=unsuccess as expected for impostor flags):")
    for fk in VLM_FEATURE_KEYS:
        fv = np.array([float(r[fk]) for _, r in rows])
        f_auc = float(roc_auc_score(y_lens, fv)) if len(set(fv)) > 1 else 0.5
        print(f"  {fk:<32} AUC={f_auc:.3f}")

    # Best threshold accuracy & F1 on dev
    best = (-1.0, 5.0, 0.0, 0.0, 0)
    for thr in np.linspace(2.0, 8.5, 27):
        pred = (scores >= thr).astype(int)
        acc = float(np.mean(pred == y_lens))
        tp_u = int(((y_lens == 0) & (pred == 0)).sum())
        fp_u = int(((y_lens == 1) & (pred == 0)).sum())
        fn_u = int(((y_lens == 0) & (pred == 1)).sum())
        f1_u = 2 * tp_u / max(2 * tp_u + fp_u + fn_u, 1)
        flips = sum(1 for (_, r), p in zip(rows, pred) if (r["category"] == "A" and p == 0) or (r["category"] == "unsuccess" and p == 1 and float(r["lens_authenticity_score"]) >= 7.0))
        if acc + 0.5 * f1_u > best[0]:
            best = (acc + 0.5 * f1_u, float(thr), acc, f1_u, flips)
    print(f"Best dev threshold={best[1]:.2f} -> BinAcc={best[2]:.3f}, Unsuccess F1={best[3]:.3f}")

    print("\n--- Top False Positives (unsuccess with HIGHEST score) ---")
    fps = sorted([(float(r["lens_authenticity_score"]), k, r) for k, r in rows if r["category"] == "unsuccess"], reverse=True)
    for sc, k, r in fps[:5]:
        print(f"  {sc:4.1f} | {k} | {r['impostor_type']} | fg={r['fg_is_red_elliptical']} spi={r['is_spiral_or_tidal_arm']} det={r['arc_detached_from_fg']} ring={r['is_ring_or_companion_impostor']} geo={r['lensing_geometry_plausibility']} | {r['reason']}")

    print("\n--- Top False Negatives (A/B with LOWEST score) ---")
    fns = sorted([(float(r["lens_authenticity_score"]), k, r) for k, r in rows if r["category"] in ("A", "B")])
    for sc, k, r in fns[:5]:
        print(f"  {sc:4.1f} | {k} ({r['category']}) | {r['impostor_type']} | fg={r['fg_is_red_elliptical']} spi={r['is_spiral_or_tidal_arm']} det={r['arc_detached_from_fg']} ring={r['is_ring_or_companion_impostor']} geo={r['lensing_geometry_plausibility']} | {r['reason']}")


if __name__ == "__main__":
    main()
