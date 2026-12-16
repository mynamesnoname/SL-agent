"""Stage 1: Grounded Multimodal SFT Trainer (bf16 + Differential-LR rsLoRA).

Features:
  - Assistant-only loss masking (prompt tokens masked with -100)
  - Per-quadrant D4 8x augmentation strictly on `train_core`
  - Separate Vision Tower LR (`vit_lr`) vs Projector/LLM LR (`llm_lr`)
  - Exact effective batch size preserved across H100 80GB, A100 80GB, and A100 40GB
  - Full checkpoint saving & seamless `--resume-from-checkpoint` across servers
  - Per-epoch greedy `val` Accuracy selection -> saves `best_adapter/`
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Any

from .config import PostTrainConfig
from .dataset_loader import EuclidVIDatasetBundle
from .evaluate import evaluate_model_on_records
from .modeling import attach_rslora, build_differential_optimizer, load_base_vlm_and_processor, render_chat_template


def _prepare_sft_batch(processor, bundle: EuclidVIDatasetBundle, batch_records: list[dict[str, Any]], max_seq_length: int):
    """Tokenize a multimodal SFT batch and mask all non-assistant prompt tokens with -100."""
    import torch

    full_texts: list[str] = []
    prompt_texts: list[str] = []
    batch_images: list[list[Any]] = []

    for rec in batch_records:
        imgs = bundle.load_example_images(rec)
        batch_images.append(imgs)
        msgs_full = rec["messages"]
        msgs_prompt = msgs_full[:-1]
        full_texts.append(render_chat_template(processor, msgs_full, add_generation_prompt=False))
        prompt_texts.append(render_chat_template(processor, msgs_prompt, add_generation_prompt=True))

    orig_side = processor.tokenizer.padding_side
    processor.tokenizer.padding_side = "right"
    try:
        inputs = processor(
            text=full_texts,
            images=batch_images,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_seq_length,
        )
        prompt_inputs = processor(
            text=prompt_texts,
            images=batch_images,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_seq_length,
        )
    finally:
        processor.tokenizer.padding_side = orig_side

    labels = inputs["input_ids"].clone()
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is not None:
        labels[labels == pad_id] = -100

    # Mask prompt prefix tokens for each item in batch
    for i in range(labels.size(0)):
        if "attention_mask" in prompt_inputs:
            prompt_len = int(prompt_inputs["attention_mask"][i].sum().item())
        else:
            prompt_len = int((prompt_inputs["input_ids"][i] != pad_id).sum().item())
        labels[i, :prompt_len] = -100

    inputs["labels"] = labels
    return inputs


def run_sft(
    cfg: PostTrainConfig,
    repo_root: Path,
    task: str,
    input_mode: str,
    resume_from_checkpoint: str | Path | None = None,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
) -> dict[str, Any]:
    import torch
    from transformers import get_cosine_schedule_with_warmup

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    dataset_dir = cfg.resolve_dataset_dir(repo_root)
    out_dir = cfg.resolve_output_dir(repo_root, task, input_mode, stage="sft")
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = EuclidVIDatasetBundle(dataset_dir)
    train_records = bundle.get_split_records(
        split="train_core",
        task=task,
        input_mode=input_mode,
        use_d4_aug=cfg.use_d4_augmentation,
        include_core_zoom=cfg.include_core_zoom_crop,
        include_target=True,
        max_samples=max_train_samples,
    )
    val_records = bundle.get_split_records(
        split="val",
        task=task,
        input_mode=input_mode,
        use_d4_aug=False,
        include_core_zoom=cfg.include_core_zoom_crop,
        include_target=False,
        max_samples=max_val_samples,
    )
    print(
        f"[SFT] profile={cfg.profile_name} task={task} input_mode={input_mode} "
        f"train_views={len(train_records)} val={len(val_records)} "
        f"eff_bs={cfg.sft.effective_batch_size}"
    )

    swan = None
    if cfg.swanlab.enabled:
        try:
            import swanlab
            swan = swanlab.init(
                project=cfg.swanlab.project,
                experiment_name=f"sft_{task}_{input_mode}_{cfg.profile_name}",
                config={"task": task, "input_mode": input_mode, "profile": cfg.profile_name},
            )
        except Exception as exc:
            print(f"[SFT] SwanLab disabled ({exc})")

    model, processor = load_base_vlm_and_processor(cfg)
    if resume_from_checkpoint is not None:
        from peft import PeftModel
        ckpt_dir = Path(resume_from_checkpoint)
        model = PeftModel.from_pretrained(model, str(ckpt_dir), is_trainable=True)
        print(f"[SFT] Resumed LoRA weights from {ckpt_dir}")
    else:
        model = attach_rslora(model, cfg)

    optimizer = build_differential_optimizer(
        model,
        vit_lr=cfg.lora.vit_lr,
        llm_lr=cfg.lora.llm_lr,
        weight_decay=cfg.sft.weight_decay,
    )

    bs = cfg.sft.per_device_train_batch_size
    grad_accum = cfg.sft.gradient_accumulation_steps
    steps_per_epoch = max(1, math.ceil(len(train_records) / (bs * grad_accum)))
    total_steps = steps_per_epoch * cfg.sft.epochs
    warmup_steps = max(1, int(total_steps * cfg.sft.warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    start_epoch = 0
    global_step = 0
    best_val_acc = -1.0

    if resume_from_checkpoint is not None:
        state_path = Path(resume_from_checkpoint) / "trainer_state.pt"
        if state_path.exists():
            st = torch.load(state_path, map_location="cpu")
            optimizer.load_state_dict(st["optimizer"])
            scheduler.load_state_dict(st["scheduler"])
            start_epoch = int(st.get("epoch", 0))
            global_step = int(st.get("global_step", 0))
            best_val_acc = float(st.get("best_val_acc", -1.0))
            print(f"[SFT] Restored trainer state: epoch={start_epoch}, step={global_step}, best_val_acc={best_val_acc:.4f}")

    device = next(model.parameters()).device
    history: list[dict[str, Any]] = []

    for epoch in range(start_epoch, cfg.sft.epochs):
        model.train()
        rng = random.Random(cfg.seed + epoch)
        epoch_recs = list(train_records)
        rng.shuffle(epoch_recs)

        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        micro_count = 0

        for idx in range(0, len(epoch_recs), bs):
            batch_recs = epoch_recs[idx : idx + bs]
            batch = _prepare_sft_batch(processor, bundle, batch_recs, cfg.sft.max_seq_length)
            batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}

            outputs = model(**batch)
            loss = outputs.loss / grad_accum
            loss.backward()
            running_loss += float(outputs.loss.detach().item())
            micro_count += 1

            is_last = (idx + bs) >= len(epoch_recs)
            if (micro_count % grad_accum == 0) or is_last:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.sft.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % cfg.sft.logging_steps == 0 or is_last:
                    avg_loss = running_loss / max(micro_count, 1)
                    lr_now = scheduler.get_last_lr()[0]
                    print(f"[SFT] epoch={epoch+1}/{cfg.sft.epochs} step={global_step}/{total_steps} loss={avg_loss:.4f} lr={lr_now:.2e}", flush=True)
                    if swan is not None:
                        swan.log({"sft/loss": avg_loss, "sft/lr": lr_now}, step=global_step)
                    running_loss = 0.0
                    micro_count = 0

        # Save epoch checkpoint (fully resumable across Colab <-> A100)
        ckpt_dir = out_dir / f"checkpoint-epoch-{epoch+1}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(ckpt_dir))
        processor.save_pretrained(str(ckpt_dir))
        torch.save(
            {
                "epoch": epoch + 1,
                "global_step": global_step,
                "best_val_acc": best_val_acc,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            },
            ckpt_dir / "trainer_state.pt",
        )

        # Evaluate on val split (strictly SPEC-001 compliant)
        val_metrics = evaluate_model_on_records(
            model=model,
            processor=processor,
            bundle=bundle,
            records=val_records,
            cfg=cfg,
            out_preds_path=out_dir / f"val_preds_epoch_{epoch+1}.jsonl",
        )
        val_acc = float(val_metrics["accuracy"])
        print(
            f"[SFT][VAL] epoch={epoch+1} accuracy={val_acc:.4f} macro_f1={val_metrics['macro_f1']:.4f} "
            f"format_ok={val_metrics['format_ok_rate']:.3f} english_ok={val_metrics['english_ok_rate']:.3f}",
            flush=True,
        )
        if swan is not None:
            swan.log(
                {
                    "val/accuracy": val_acc,
                    "val/macro_f1": val_metrics["macro_f1"],
                    "val/format_ok": val_metrics["format_ok_rate"],
                    "val/english_ok": val_metrics["english_ok_rate"],
                },
                step=global_step,
            )

        history.append({"epoch": epoch + 1, "global_step": global_step, "val": val_metrics})
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_dir = out_dir / "best_adapter"
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(best_dir))
            processor.save_pretrained(str(best_dir))
            (best_dir / "val_metrics.json").write_text(json.dumps(val_metrics, indent=2), encoding="utf-8")

    summary = {
        "stage": "sft",
        "task": task,
        "input_mode": input_mode,
        "profile": cfg.profile_name,
        "best_val_accuracy": best_val_acc,
        "best_adapter_dir": str(out_dir / "best_adapter"),
        "history": history,
    }
    (out_dir / "sft_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
