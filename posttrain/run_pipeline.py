"""Unified CLI entrypoint for SOTA Qwen3.5-4B post-training (Colab H100 & Linux A100).

Subcommands:
  - dry_run : Zero-GPU end-to-end validation of dataset, D4 symmetry, prompts & rewards
  - sft     : Stage 1 Grounded Multimodal SFT (bf16 + differential-LR rsLoRA)
  - grpo    : Stage 2 Online Verifiable-Reward Dr.GRPO + DAPO (dual-adapter KL anchor)
  - eval    : Unified evaluator on `val` (iteration) or `test` (blind SPEC-001 evaluation)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

# Ensure posttrain/ and src/ are importable regardless of cwd
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sl_posttrain.config import VALID_INPUT_MODES, VALID_TASKS, load_config
from sl_posttrain.dataset_loader import EuclidVIDatasetBundle
from sl_posttrain.rewards import compute_verifiable_reward


def run_dry_run(cfg_path: Path, dataset_override: str | None = None) -> dict:
    overrides = {"dataset_dir": dataset_override} if dataset_override else None
    cfg = load_config(cfg_path, overrides=overrides)
    dataset_dir = cfg.resolve_dataset_dir(_REPO_ROOT)
    bundle = EuclidVIDatasetBundle(dataset_dir)

    report = {
        "profile": cfg.profile_name,
        "model_id": cfg.model_id,
        "dtype": cfg.dtype,
        "sft_effective_batch_size": cfg.sft.effective_batch_size,
        "dataset_dir": str(dataset_dir),
        "checks": {},
    }

    combos = [
        ("vi_3class", "vision_raw2x2"),
        ("vi_3class", "vision_plus_physics"),
        ("modeling_4class", "vision_plus_physics"),
        ("modeling_binary", "vision_raw2x2"),
        ("modeling_binary", "vision_plus_physics"),
        ("sl_p3m_2turn", "sl_p3m_2turn"),
    ]
    for task, mode in combos:
        tr = bundle.get_split_records(
            split="train_core",
            task=task,
            input_mode=mode,
            use_d4_aug=cfg.use_d4_augmentation,
            include_core_zoom=cfg.include_core_zoom_crop,
            include_target=True,
        )
        va = bundle.get_split_records(
            split="val",
            task=task,
            input_mode=mode,
            use_d4_aug=False,
            include_core_zoom=cfg.include_core_zoom_crop,
            include_target=True,
        )
        # Verify image loading & reward on first train example
        ex = tr[0]
        imgs = bundle.load_example_images(ex)
        target_text = ex["messages"][-1]["content"][0]["text"]
        rew = compute_verifiable_reward(
            completion=target_text,
            task=task,
            gt_label=ex["gt_label"],
            expert_score=ex["expert_score"],
            constraints=cfg.output_constraints,
            modeling_binary=ex["modeling_binary"],
            gt_vetting=ex["gt_vetting"],
            known_candidate_ids=ex["known_candidate_ids"],
        )
        assert rew["format_ok"] and rew["english_ok"] and rew["r_acc"] == 1.0, (
            f"Dry-run failed on {task}/{mode}: {rew}"
        )
        report["checks"][f"{task}__{mode}"] = {
            "train_views": len(tr),
            "val_examples": len(va),
            "image_sizes": [im.size for im in imgs],
            "sample_target_words": rew["n_words"],
            "sample_target_reward": rew["total_reward"],
            "format_ok": rew["format_ok"],
            "english_ok": rew["english_ok"],
        }

    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="SL-agent SOTA Qwen3.5-4B Post-Training Pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _add_common(p: argparse.ArgumentParser, with_task: bool = True) -> None:
        p.add_argument("--config", type=Path, required=True, help="Hardware profile YAML")
        p.add_argument("--model-id", type=str, default=None, help="Override HF model ID (e.g. Qwen/Qwen3.5-4B or Base)")
        p.add_argument("--dataset-dir", type=str, default=None, help="Override dataset path")
        p.add_argument("--output-root", type=str, default=None, help="Override output root (e.g. Drive path)")
        if with_task:
            p.add_argument("--task", type=str, required=True, choices=VALID_TASKS)
            p.add_argument("--input-mode", type=str, required=True, choices=VALID_INPUT_MODES)
            p.add_argument("--core-zoom", action="store_true", help="Attach central 5.5\" zoom-in 2x2 image")
            p.add_argument("--swanlab", action="store_true", help="Enable SwanLab experiment logging")

    p_dry = sub.add_parser("dry_run", help="Zero-GPU offline verification of dataset, prompts, D4 & rewards")
    _add_common(p_dry, with_task=False)

    p_sft = sub.add_parser("sft", help="Stage 1: Grounded Multimodal SFT")
    _add_common(p_sft)
    p_sft.add_argument("--resume-from-checkpoint", type=Path, default=None)
    p_sft.add_argument("--max-train-samples", type=int, default=None)
    p_sft.add_argument("--max-val-samples", type=int, default=None)

    p_grpo = sub.add_parser("grpo", help="Stage 2: Online Verifiable-Reward Dr.GRPO + DAPO")
    _add_common(p_grpo)
    p_grpo.add_argument("--sft-adapter", type=Path, required=True)
    p_grpo.add_argument("--resume-from-checkpoint", type=Path, default=None)
    p_grpo.add_argument("--max-train-samples", type=int, default=None)
    p_grpo.add_argument("--max-val-samples", type=int, default=None)

    p_eval = sub.add_parser("eval", help="Evaluate zero-shot or trained LoRA adapter on val / frozen test")
    _add_common(p_eval)
    p_eval.add_argument("--split", type=str, default="val", choices=("val", "test"))
    p_eval.add_argument("--adapter", type=Path, default=None)
    p_eval.add_argument("--max-samples", type=int, default=None)

    args = ap.parse_args()

    if args.cmd == "dry_run":
        run_dry_run(args.config, dataset_override=args.dataset_dir)
        return

    overrides = {
        "model_id": args.model_id,
        "dataset_dir": args.dataset_dir,
        "output_root": args.output_root,
    }
    cfg = load_config(args.config, overrides=overrides)
    if args.core_zoom:
        cfg.include_core_zoom_crop = True
    if args.swanlab:
        cfg.swanlab.enabled = True

    if args.cmd == "sft":
        from sl_posttrain.train_sft import run_sft
        run_sft(
            cfg=cfg,
            repo_root=_REPO_ROOT,
            task=args.task,
            input_mode=args.input_mode,
            resume_from_checkpoint=args.resume_from_checkpoint,
            max_train_samples=args.max_train_samples,
            max_val_samples=args.max_val_samples,
        )
    elif args.cmd == "grpo":
        from sl_posttrain.train_grpo import run_grpo
        run_grpo(
            cfg=cfg,
            repo_root=_REPO_ROOT,
            task=args.task,
            input_mode=args.input_mode,
            sft_adapter_dir=args.sft_adapter,
            resume_from_checkpoint=args.resume_from_checkpoint,
            max_train_samples=args.max_train_samples,
            max_val_samples=args.max_val_samples,
        )
    elif args.cmd == "eval":
        from sl_posttrain.evaluate import run_eval_cli
        run_eval_cli(
            cfg=cfg,
            repo_root=_REPO_ROOT,
            task=args.task,
            input_mode=args.input_mode,
            split=args.split,
            adapter_dir=args.adapter,
            max_samples=args.max_samples,
        )


if __name__ == "__main__":
    main()
