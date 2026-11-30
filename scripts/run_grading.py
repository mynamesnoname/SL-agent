"""Run post-outlining A/B/C grading (deterministic 5-dim scorecard + deepseek-flash visual review) on a split."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from typing import Any

from sl_vision.grader import DeepSeekFlashGrader, compute_grading_features, score_lens_grade
from sl_vision.io_utils import load_sample
from sl_vision.llm_client import DeepSeekVisionClient
from sl_vision.tools import LensToolbox


def _metrics(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    n = len(pairs)
    cm = Counter(pairs)
    acc = sum(1 for t, p in pairs if t == p) / max(n, 1)
    f1s = {}
    for c in ("A", "B", "C"):
        tp = cm[(c, c)]
        fp = sum(cm[(t, c)] for t in ("A", "B", "C") if t != c)
        fn = sum(cm[(c, p)] for p in ("A", "B", "C") if p != c)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1s[c] = round(2 * prec * rec / max(prec + rec, 1e-8), 3)
    # Within-1-grade (ordinal agreement: A-B or B-C off by 1, no A<->C catastrophic flip)
    catastrophic = cm[("A", "C")] + cm[("C", "A")]
    return {
        "n": n,
        "accuracy": round(acc, 3),
        "macro_f1": round(sum(f1s.values()) / 3.0, 3),
        "per_class_f1": f1s,
        "catastrophic_A_C_flips": catastrophic,
        "confusion_matrix": {t: {p: cm[(t, p)] for p in ("A", "B", "C")} for t in ("A", "B", "C")},
    }


def run_grading_split(
    manifest_path: Path,
    extracted_dir: Path,
    outline_dir: Path,
    split_name: str,
    output_dir: Path,
    *,
    use_llm: bool = True,
    workers: int = 4,
) -> dict[str, Any]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    records = list(manifest[split_name])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def _grade_one(rec: dict[str, Any]) -> dict[str, Any]:
        cat = rec["category"]
        sid = rec["sample_id"]
        sdir = Path(extracted_dir) / split_name / cat / sid
        panel_path = Path(outline_dir) / f"{cat}_{sid}" / "final_outline.png"
        sample = load_sample(sdir, category=cat)
        tb = LensToolbox(
            sample,
            angular_radius_threshold_arcsec=3.0,
            core_mask_mode="gaussian_3sigma",
            core_mask_n_sigma=3.0,
        )
        tb.auto_init(use_nn_preselector=False, use_topo_peaks=True, use_color_ellipse=True)
        feats = compute_grading_features(tb)
        sc = score_lens_grade(feats)
        det_summary = tb.summary()["detections"]

        row: dict[str, Any] = {
            "sample_id": sid,
            "true_grade": cat,
            "scorecard": sc,
            "features": feats,
            "final_outline_path": str(panel_path),
            "llm_grading": None,
            "final_grade": sc["scorecard_grade"],
        }
        if use_llm and panel_path.exists():
            client = DeepSeekVisionClient()
            grader = DeepSeekFlashGrader(client)
            lg = grader.grade(panel_path, feats, sc, det_summary)
            row["llm_grading"] = lg
            row["final_grade"] = lg["grade"]
        return row

    rows: list[dict[str, Any]] = []
    if use_llm and workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_grade_one, r) for r in records]
            for fut in as_completed(futs):
                res = fut.result()
                rows.append(res)
                lg = res["llm_grading"] or {}
                print(
                    f"[GRADE] {res['true_grade']}/{res['sample_id']} | "
                    f"score={res['scorecard']['scorecard_total']:5.1f} ({res['scorecard']['scorecard_grade']}) -> "
                    f"final={res['final_grade']} (conf={lg.get('confidence', '-')}, ovr={lg.get('scorecard_override', False)})",
                    flush=True,
                )
    else:
        for r in records:
            res = _grade_one(r)
            rows.append(res)
            print(
                f"[GRADE] {res['true_grade']}/{res['sample_id']} | "
                f"score={res['scorecard']['scorecard_total']:5.1f} -> {res['final_grade']}",
                flush=True,
            )

    rows.sort(key=lambda r: (r["true_grade"], r["sample_id"]))
    sc_metrics = _metrics([(r["true_grade"], r["scorecard"]["scorecard_grade"]) for r in rows])
    final_metrics = _metrics([(r["true_grade"], r["final_grade"]) for r in rows])
    total_tokens = sum((r["llm_grading"] or {}).get("usage", {}).get("total_tokens", 0) for r in rows)

    summary = {
        "split": split_name,
        "use_llm": use_llm,
        "scorecard_metrics": sc_metrics,
        "hybrid_final_metrics": final_metrics,
        "total_tokens": total_tokens,
        "samples": rows,
    }
    (output_dir / "grading_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        f"# {split_name.upper()} A/B/C Grading Report",
        "",
        f"- **Deterministic Scorecard**: Acc = **{sc_metrics['accuracy']:.3f}**, Macro-F1 = **{sc_metrics['macro_f1']:.3f}**, A↔C flips = `{sc_metrics['catastrophic_A_C_flips']}`",
        f"- **Hybrid Final (Scorecard + deepseek-flash)**: Acc = **{final_metrics['accuracy']:.3f}**, Macro-F1 = **{final_metrics['macro_f1']:.3f}**, A↔C flips = `{final_metrics['catastrophic_A_C_flips']}`",
        f"- Total Tokens: `{total_tokens}`",
        "",
        "## Hybrid Confusion Matrix",
        "| True \\ Pred | A | B | C |",
        "|---|---:|---:|---:|",
    ]
    for t in ("A", "B", "C"):
        c = final_metrics["confusion_matrix"][t]
        lines.append(f"| **{t}** | {c['A']} | {c['B']} | {c['C']} |")
    lines += ["", "## Sample Details", "| True | Sample | Score | Card | Final | Override | Rationale |", "|---|---|---:|---:|---:|:---:|---|"]
    for r in rows:
        lg = r["llm_grading"] or {}
        rat = str(lg.get("rationale", "")).replace("\n", " ").replace("|", "/")[:140]
        lines.append(
            f"| {r['true_grade']} | {r['sample_id']} | {r['scorecard']['scorecard_total']:.1f} | "
            f"{r['scorecard']['scorecard_grade']} | **{r['final_grade']}** | "
            f"{'Y' if lg.get('scorecard_override') else '-'} | {rat} |"
        )
    (output_dir / "grading_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("data_splits/splits.json"))
    parser.add_argument("--extracted", type=Path, default=Path("data_extracted"))
    parser.add_argument("--outlines", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    summary = run_grading_split(
        manifest_path=args.manifest,
        extracted_dir=args.extracted,
        outline_dir=args.outlines,
        split_name=args.split,
        output_dir=args.output,
        use_llm=not args.no_llm,
        workers=args.workers,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "samples"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
