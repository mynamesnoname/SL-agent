"""Run frozen VLM Red-Flag Scorer (v1, max_tokens=8192) on all 368 Train + 92 Test samples.

Features:
  - Resumable JSONL checkpointing (outputs/vlm_veto_full/v1_train.jsonl & v1_test.jsonl)
  - Seeds from outputs/vlm_veto_tune/dev_v1.json so the 24 dev samples are not re-called
  - Concurrent workers with thread-safe checkpoint writes
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sl_vision.llm_client import DeepSeekVisionClient
from sl_vision.vlm_veto import VLMRedFlagScorer


def _load_jsonl(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            if "key" in rec and "error" not in rec:
                out[rec["key"]] = rec
        except Exception:
            pass
    return out


def run_split(
    split_name: str,
    split_feats: dict[str, dict],
    panel_root: Path,
    out_jsonl: Path,
    prompt_version: str,
    workers: int,
    seed_cache: dict[str, dict] | None = None,
) -> dict[str, dict]:
    done = _load_jsonl(out_jsonl)
    # Seed from dev cache if provided
    if seed_cache:
        added = 0
        with out_jsonl.open("a", encoding="utf-8") as fh:
            for k, rec in seed_cache.items():
                if k in split_feats and k not in done:
                    entry = {"key": k, "category": split_feats[k]["category"], **rec}
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    done[k] = entry
                    added += 1
        if added:
            print(f"[{split_name}] Seeded {added} cached samples from dev_{prompt_version}.json")

    todo = [k for k in sorted(split_feats.keys()) if k not in done]
    print(f"[{split_name}] total={len(split_feats)}, cached={len(done)}, todo={len(todo)}, workers={workers}")
    if not todo:
        return done

    lock = threading.Lock()
    t0 = time.time()
    completed = 0
    errors = 0

    def _worker(key: str) -> tuple[str, dict | None, str | None]:
        panel_path = panel_root / key / "final_outline.png"
        if not panel_path.exists():
            return key, None, f"Missing panel {panel_path}"
        try:
            client = DeepSeekVisionClient()
            scorer = VLMRedFlagScorer(client, prompt_version=prompt_version)
            res = scorer.score_sample(panel_path, split_feats[key]["features"])
            entry = {"key": key, "category": split_feats[key]["category"], **res}
            return key, entry, None
        except Exception as exc:
            return key, None, str(exc)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_worker, k): k for k in todo}
        for fut in as_completed(futs):
            k, entry, err = fut.result()
            with lock:
                completed += 1
                if entry is not None:
                    with out_jsonl.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    done[k] = entry
                else:
                    errors += 1
                    print(f"  [{split_name}] ERROR {k}: {err}", flush=True)
                if completed % 25 == 0 or completed == len(todo):
                    elapsed = time.time() - t0
                    rate = completed / max(elapsed, 1e-3)
                    rem = (len(todo) - completed) / max(rate, 1e-3)
                    print(f"  [{split_name}] {completed}/{len(todo)} (ok={len(done)}/{len(split_feats)}, err={errors}, elapsed={elapsed:.0f}s, eta={rem:.0f}s)", flush=True)
    return done


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="v1")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    ext = json.loads(Path("outputs/extended_features_4class.json").read_text(encoding="utf-8"))
    out_dir = Path("outputs/vlm_veto_full")
    out_dir.mkdir(parents=True, exist_ok=True)

    dev_cache_path = Path(f"outputs/vlm_veto_tune/dev_{args.version}.json")
    seed_cache = json.loads(dev_cache_path.read_text(encoding="utf-8")) if dev_cache_path.exists() else None

    tr_done = run_split(
        "train", ext["train"], Path("outputs/full_train_v10"),
        out_dir / f"{args.version}_train.jsonl", args.version, args.workers, seed_cache=seed_cache,
    )
    te_done = run_split(
        "test", ext["test"], Path("outputs/full_test_v10"),
        out_dir / f"{args.version}_test.jsonl", args.version, args.workers, seed_cache=None,
    )

    merged_path = out_dir / f"{args.version}_all.json"
    merged_path.write_text(json.dumps({"train": tr_done, "test": te_done}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE! Saved {merged_path}: train={len(tr_done)}/{len(ext['train'])}, test={len(te_done)}/{len(ext['test'])}")


if __name__ == "__main__":
    main()
