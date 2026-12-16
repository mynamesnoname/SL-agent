"""Unified deterministic evaluator for val iteration and blind Frozen Test (SPEC-001)."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, roc_auc_score

from .config import PostTrainConfig
from .dataset_loader import EuclidVIDatasetBundle
from .modeling import load_model_with_adapter, render_chat_template
from .prompts import TASK_DESCRIPTIONS
from .rewards import compute_verifiable_reward

_LABEL_TO_NUM = {"C": 0.0, "B": 1.0, "A": 2.0, "unsuccess": 0.0, "modeled_lens": 1.0}


def compute_classification_report(
    rows: list[dict[str, Any]],
    task: str,
) -> dict[str, Any]:
    label_space = TASK_DESCRIPTIONS[task]["label_space"]
    y_true = [r["gt_label"] for r in rows]
    y_pred = [r["pred_label"] if r["pred_label"] in label_space else "__INVALID__" for r in rows]

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=label_space, average="macro", zero_division=0))
    prec, rec, f1s, supp = precision_recall_fscore_support(
        y_true, y_pred, labels=label_space, zero_division=0
    )

    per_class = {
        lbl: {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1s[i]), 4),
            "support": int(supp[i]),
        }
        for i, lbl in enumerate(label_space)
    }

    cm: dict[str, dict[str, int]] = {}
    for gt in label_space:
        c = Counter(p for t, p in zip(y_true, y_pred) if t == gt)
        cm[gt] = dict(sorted(c.items()))

    # Severe A <-> C inversions
    a_c_flips = sum(1 for t, p in zip(y_true, y_pred) if {t, p} == {"A", "C"})

    # Continuous Spearman & ROC-AUC where applicable
    spearman_rho = None
    roc_auc = None
    if task in ("vi_3class", "sl_p3m_2turn"):
        gt_scores = [float(r["expert_score"]) for r in rows]
        pred_ord = [_LABEL_TO_NUM.get(p, 1.0) + 0.1 * (r.get("pred_conf") or 0.5) for r, p in zip(rows, y_pred)]
        if len(set(pred_ord)) > 1:
            rho, _ = spearmanr(gt_scores, pred_ord)
            spearman_rho = round(float(rho), 4)
        y_bin_a = [1 if t == "A" else 0 for t in y_true]
        if len(set(y_bin_a)) == 2:
            roc_auc = round(float(roc_auc_score(y_bin_a, pred_ord)), 4)
    elif task == "modeling_binary":
        y_bin = [1 if t == "modeled_lens" else 0 for t in y_true]
        p_score = [
            (r.get("pred_conf") or 0.75) if p == "modeled_lens" else (1.0 - (r.get("pred_conf") or 0.75))
            for r, p in zip(rows, y_pred)
        ]
        if len(set(y_bin)) == 2:
            roc_auc = round(float(roc_auc_score(y_bin, p_score)), 4)

    n = max(len(rows), 1)
    return {
        "n_samples": len(rows),
        "task": task,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "roc_auc": roc_auc,
        "spearman_rho": spearman_rho,
        "a_c_severe_flips": a_c_flips,
        "format_ok_rate": round(sum(1 for r in rows if r["format_ok"]) / n, 4),
        "english_ok_rate": round(sum(1 for r in rows if r["english_ok"]) / n, 4),
        "no_repeat_ok_rate": round(sum(1 for r in rows if r["no_repeat_ok"]) / n, 4),
        "mean_analysis_words": round(sum(r["n_words"] for r in rows) / n, 1),
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def evaluate_model_on_records(
    model,
    processor,
    bundle: EuclidVIDatasetBundle,
    records: list[dict[str, Any]],
    cfg: PostTrainConfig,
    out_preds_path: Path | None = None,
) -> dict[str, Any]:
    import torch

    model.eval()
    was_gc = bool(getattr(model, "is_gradient_checkpointing", False))
    if was_gc:
        model.gradient_checkpointing_disable()
    prev_use_cache = getattr(model.config, "use_cache", None)
    model.config.use_cache = True
    device = next(model.parameters()).device
    pad_id = processor.tokenizer.pad_token_id
    eos_id = processor.tokenizer.eos_token_id

    pred_rows: list[dict[str, Any]] = []
    try:
        with torch.no_grad():
            for rec in records:
                imgs = bundle.load_example_images(rec)
                prompt_text = render_chat_template(processor, rec["messages"], add_generation_prompt=True)
                inputs = processor(
                    text=[prompt_text],
                    images=[imgs],
                    return_tensors="pt",
                    padding=True,
                )
                inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
                prompt_len = int(inputs["input_ids"].shape[1])

                gen_ids = model.generate(
                    **inputs,
                    do_sample=False,
                    use_cache=True,
                    max_new_tokens=cfg.grpo.max_completion_length,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                )
                comp = processor.tokenizer.decode(gen_ids[0, prompt_len:], skip_special_tokens=True)
                rew = compute_verifiable_reward(
                    completion=comp,
                    task=rec["task"],
                    gt_label=rec["gt_label"],
                    expert_score=rec["expert_score"],
                    constraints=cfg.output_constraints,
                    modeling_binary=rec["modeling_binary"],
                    gt_vetting=rec["gt_vetting"],
                    known_candidate_ids=rec["known_candidate_ids"],
                )
                pred_rows.append(
                    {
                        "sample_id": rec["sample_id"],
                        "split": rec["split"],
                        "gt_label": rec["gt_label"],
                        "expert_score": rec["expert_score"],
                        "completion": comp,
                        **rew,
                    }
                )
    finally:
        if prev_use_cache is not None:
            model.config.use_cache = prev_use_cache
        if was_gc:
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                model.gradient_checkpointing_enable()

    metrics = compute_classification_report(pred_rows, task=records[0]["task"])
    if out_preds_path is not None:
        out_preds_path.parent.mkdir(parents=True, exist_ok=True)
        with out_preds_path.open("w", encoding="utf-8") as fh:
            for r in pred_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return metrics


def run_eval_cli(
    cfg: PostTrainConfig,
    repo_root: Path,
    task: str,
    input_mode: str,
    split: str,
    adapter_dir: str | Path | None = None,
    max_samples: int | None = None,
) -> dict[str, Any]:
    bundle = EuclidVIDatasetBundle(cfg.resolve_dataset_dir(repo_root))
    records = bundle.get_split_records(
        split=split,
        task=task,
        input_mode=input_mode,
        use_d4_aug=False,
        include_core_zoom=cfg.include_core_zoom_crop,
        include_target=False,
        allow_frozen_test=(split == "test"),
        max_samples=max_samples,
    )
    model, processor = load_model_with_adapter(cfg, adapter_dir=adapter_dir)
    out_dir = cfg.resolve_output_dir(repo_root, task, input_mode, stage=f"eval_{split}")
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = Path(adapter_dir).name if adapter_dir else "zeroshot_base"
    metrics = evaluate_model_on_records(
        model=model,
        processor=processor,
        bundle=bundle,
        records=records,
        cfg=cfg,
        out_preds_path=out_dir / f"preds_{tag}.jsonl",
    )
    (out_dir / f"metrics_{tag}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return metrics
