"""Stage 2: Online Verifiable-Reward Dr.GRPO + DAPO Trainer (Dual-Adapter Zero-Overhead KL).

Implements 2025/2026 SOTA RL post-training directly on multimodal Qwen3.5-4B:
  - **Dr.GRPO**: Advantage = r_i - mean(r) (NO per-group std division -> eliminates
    difficulty bias) and token-level loss normalized by fixed max_completion_length
    (eliminates length bias).
  - **DAPO Clip-Higher**: Asymmetric PPO/GRPO ratio clipping [1 - eps_low, 1 + eps_high]
    with eps_high=0.28 to prevent premature entropy collapse on small datasets.
  - **Dynamic Sampling**: Skips zero-variance groups (all-correct / all-wrong) so
    every gradient update focuses on informative decision-boundary examples.
  - **Zero-Overhead Exact SFT KL Anchor**: Loads ONE bf16 base model with two LoRA
    adapters (`policy` trainable + `sft_ref` frozen), computing exact
    beta * KL(pi_theta || pi_SFT) without duplicating the base model in VRAM!
  - **4-Layer Output Distribution Guardrails**: KL anchor + R_lang + R_norepeat +
    DAPO soft length window keep reports concise, monolingual English, and human-readable.
"""
from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any

from .config import PostTrainConfig
from .dataset_loader import EuclidVIDatasetBundle
from .evaluate import evaluate_model_on_records
from .modeling import build_differential_optimizer, load_base_vlm_and_processor, render_chat_template
from .rewards import compute_verifiable_reward


def _sequence_token_logprobs(model, inputs: dict[str, Any], prompt_len: int):
    """Compute per-token log-probabilities over the generated completion span."""
    import torch
    import torch.nn.functional as F

    out = model(**inputs)
    logits = out.logits[:, prompt_len - 1 : -1, :]  # (B, T_comp, V)
    target_ids = inputs["input_ids"][:, prompt_len:]  # (B, T_comp)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    token_lp = torch.gather(log_probs, dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
    return token_lp


def run_grpo(
    cfg: PostTrainConfig,
    repo_root: Path,
    task: str,
    input_mode: str,
    sft_adapter_dir: str | Path,
    resume_from_checkpoint: str | Path | None = None,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
) -> dict[str, Any]:
    import torch
    from peft import PeftModel
    from transformers import get_cosine_schedule_with_warmup

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    dataset_dir = cfg.resolve_dataset_dir(repo_root)
    out_dir = cfg.resolve_output_dir(repo_root, task, input_mode, stage="grpo")
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = EuclidVIDatasetBundle(dataset_dir)
    train_records = bundle.get_split_records(
        split="train_core",
        task=task,
        input_mode=input_mode,
        use_d4_aug=cfg.use_d4_augmentation,
        include_core_zoom=cfg.include_core_zoom_crop,
        include_target=False,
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
        f"[Dr.GRPO] profile={cfg.profile_name} task={task} input_mode={input_mode} "
        f"G={cfg.grpo.num_generations} beta_kl={cfg.grpo.beta_kl} "
        f"clip=[{1-cfg.grpo.epsilon_low:.2f}, {1+cfg.grpo.epsilon_high:.2f}] "
        f"max_steps={cfg.grpo.max_steps}"
    )

    swan = None
    if cfg.swanlab.enabled:
        try:
            import swanlab
            swan = swanlab.init(
                project=cfg.swanlab.project,
                experiment_name=f"drgrpo_{task}_{input_mode}_{cfg.profile_name}",
                config={"task": task, "input_mode": input_mode, "beta_kl": cfg.grpo.beta_kl},
            )
        except Exception as exc:
            print(f"[Dr.GRPO] SwanLab disabled ({exc})")

    # Load base model ONCE, attach `policy` (trainable) + `sft_ref` (frozen KL reference)
    base_model, processor = load_base_vlm_and_processor(cfg)
    policy_src = Path(resume_from_checkpoint) if resume_from_checkpoint else Path(sft_adapter_dir)
    model = PeftModel.from_pretrained(base_model, str(policy_src), adapter_name="policy", is_trainable=True)
    model.load_adapter(str(sft_adapter_dir), adapter_name="sft_ref", is_trainable=False)
    model.set_adapter("policy")

    optimizer = build_differential_optimizer(
        model,
        vit_lr=cfg.grpo.vit_lr,
        llm_lr=cfg.grpo.learning_rate,
        weight_decay=0.01,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(cfg.grpo.max_steps * 0.10)),
        num_training_steps=cfg.grpo.max_steps,
    )

    device = next(model.parameters()).device
    pad_id = processor.tokenizer.pad_token_id
    eos_id = processor.tokenizer.eos_token_id

    G = cfg.grpo.num_generations
    grad_accum = cfg.grpo.gradient_accumulation_steps
    eps_lo = cfg.grpo.epsilon_low
    eps_hi = cfg.grpo.epsilon_high
    beta_kl = cfg.grpo.beta_kl
    max_comp_len = cfg.grpo.max_completion_length

    global_step = 0
    best_val_acc = -1.0
    rng = random.Random(cfg.seed)

    # Prompt sampling mode (strictly on train_core):
    #   - "natural" (default): preserves true Euclid Q1 class prior -> maximizes primary Accuracy metric
    #   - "balanced": round-robin across labels -> boosts minority Macro-F1 (e.g. Grade C recall)
    sampling_mode = getattr(cfg.grpo, "sampling_mode", "natural")
    if sampling_mode == "balanced":
        by_label: dict[str, list[dict[str, Any]]] = {}
        for r in train_records:
            by_label.setdefault(r["gt_label"], []).append(r)
        label_keys = sorted(by_label.keys())
        for k in label_keys:
            rng.shuffle(by_label[k])
        label_cursors = {k: 0 for k in label_keys}
        rr_idx = 0

        def _next_record() -> dict[str, Any]:
            nonlocal rr_idx
            lbl = label_keys[rr_idx % len(label_keys)]
            rr_idx += 1
            bucket = by_label[lbl]
            cur = label_cursors[lbl]
            if cur >= len(bucket):
                rng.shuffle(bucket)
                cur = 0
            label_cursors[lbl] = cur + 1
            return bucket[cur]
    else:
        nat_pool = list(train_records)
        rng.shuffle(nat_pool)
        nat_idx = 0

        def _next_record() -> dict[str, Any]:
            nonlocal nat_idx
            if nat_idx >= len(nat_pool):
                rng.shuffle(nat_pool)
                nat_idx = 0
            item = nat_pool[nat_idx]
            nat_idx += 1
            return item

    if resume_from_checkpoint is not None:
        st_path = Path(resume_from_checkpoint) / "grpo_state.pt"
        if st_path.exists():
            st = torch.load(st_path, map_location="cpu")
            optimizer.load_state_dict(st["optimizer"])
            scheduler.load_state_dict(st["scheduler"])
            global_step = int(st.get("global_step", 0))
            best_val_acc = float(st.get("best_val_acc", -1.0))

    optimizer.zero_grad(set_to_none=True)
    accum_groups = 0
    skipped_zero_var = 0
    rollout_attempts = 0
    metrics_window: list[dict[str, float]] = []
    history: list[dict[str, Any]] = []

    while global_step < cfg.grpo.max_steps:
        rec = _next_record()
        rollout_attempts += 1

        imgs = bundle.load_example_images(rec)
        prompt_text = render_chat_template(processor, rec["messages"], add_generation_prompt=True)

        # 1. Online Rollout: disable gradient checkpointing temporarily so transformers 5.x honors use_cache=True (6-8x faster!)
        model.eval()
        model.set_adapter("policy")
        was_gc = bool(getattr(model, "is_gradient_checkpointing", False))
        if was_gc:
            model.gradient_checkpointing_disable()
        prev_cache = getattr(model.config, "use_cache", None)
        model.config.use_cache = True
        prompt_inputs = processor(
            text=[prompt_text],
            images=[imgs],
            return_tensors="pt",
            padding=True,
        )
        prompt_inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in prompt_inputs.items()}
        prompt_len = int(prompt_inputs["input_ids"].shape[1])

        try:
            with torch.no_grad():
                gen_ids = model.generate(
                    **prompt_inputs,
                    do_sample=True,
                    use_cache=True,
                    temperature=cfg.grpo.temperature,
                    top_p=cfg.grpo.top_p,
                    num_return_sequences=G,
                    max_new_tokens=max_comp_len,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                )
        finally:
            if prev_cache is not None:
                model.config.use_cache = prev_cache
            if was_gc:
                try:
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                except TypeError:
                    model.gradient_checkpointing_enable()

        comp_ids = gen_ids[:, prompt_len:]
        completions = processor.tokenizer.batch_decode(comp_ids, skip_special_tokens=True)

        # 2. Compute Verifiable Rewards (Accuracy + Readability + Format + R_lang + R_norepeat)
        reward_dicts = [
            compute_verifiable_reward(
                completion=c,
                task=task,
                gt_label=rec["gt_label"],
                expert_score=rec["expert_score"],
                constraints=cfg.output_constraints,
                modeling_binary=rec["modeling_binary"],
                gt_vetting=rec["gt_vetting"],
                known_candidate_ids=rec["known_candidate_ids"],
            )
            for c in completions
        ]
        rewards = torch.tensor([r["total_reward"] for r in reward_dicts], dtype=torch.float32, device=device)

        # Dynamic sampling: skip uninformative zero-variance groups (with live heartbeat every 10 attempts)
        if cfg.grpo.dynamic_sampling and float(rewards.std().item()) < 1e-4:
            skipped_zero_var += 1
            if skipped_zero_var % 10 == 0:
                print(
                    f"[Dr.GRPO][heartbeat] step={global_step}/{cfg.grpo.max_steps} "
                    f"attempts={rollout_attempts} accum={accum_groups}/{grad_accum} skipped_zv={skipped_zero_var}",
                    flush=True,
                )
            continue

        # Dr.GRPO advantage (mean-centered, NO std division!)
        advantages = rewards - rewards.mean()
        if cfg.grpo.scale_rewards:
            advantages = advantages / (rewards.std() + 1e-4)

        # Build batched full inputs (G sequences) sharing the same visual inputs
        full_texts = [prompt_text + c + (processor.tokenizer.eos_token or "") for c in completions]
        batch_full = processor(
            text=full_texts,
            images=[imgs for _ in range(G)],
            return_tensors="pt",
            padding=True,
        )
        batch_full = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch_full.items()}
        comp_mask = (batch_full["input_ids"][:, prompt_len:] != pad_id).float()
        if comp_mask.sum().item() < 1:
            continue

        # 3. Reference SFT log-probs & old policy log-probs (zero extra VRAM!)
        with torch.no_grad():
            model.set_adapter("sft_ref")
            ref_lp = _sequence_token_logprobs(model, batch_full, prompt_len)
            model.set_adapter("policy")
            old_lp = _sequence_token_logprobs(model, batch_full, prompt_len)

        # 4. Policy Gradient Step (Dr.GRPO + DAPO Clip-Higher + KL anchor)
        model.train()
        model.set_adapter("policy")
        new_lp = _sequence_token_logprobs(model, batch_full, prompt_len)

        ratio = torch.exp(new_lp - old_lp)
        adv_expanded = advantages.unsqueeze(1)
        surr1 = ratio * adv_expanded
        surr2 = torch.clamp(ratio, 1.0 - eps_lo, 1.0 + eps_hi) * adv_expanded
        pg_loss_tok = -torch.minimum(surr1, surr2)

        # Unbiased positive KL estimator (Schulman k3): exp(ref - new) - (ref - new) - 1
        kl_diff = torch.clamp(ref_lp - new_lp, -20.0, 20.0)
        kl_tok = torch.exp(kl_diff) - kl_diff - 1.0

        # Dr.GRPO normalization: divide by constant (G * max_comp_len) -> zero length bias!
        loss = ((pg_loss_tok + beta_kl * kl_tok) * comp_mask).sum() / float(G * max_comp_len)
        (loss / grad_accum).backward()
        accum_groups += 1

        metrics_window.append(
            {
                "loss": float(loss.detach().item()),
                "reward": float(rewards.mean().item()),
                "acc": float(sum(r["r_acc"] for r in reward_dicts) / G),
                "kl": float(((kl_tok * comp_mask).sum() / comp_mask.sum().clamp_min(1.0)).detach().item()),
                "format_ok": float(sum(1 for r in reward_dicts if r["format_ok"]) / G),
                "english_ok": float(sum(1 for r in reward_dicts if r["english_ok"]) / G),
                "words": float(sum(r["n_words"] for r in reward_dicts) / G),
            }
        )

        if accum_groups >= grad_accum:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            accum_groups = 0
            global_step += 1

            if global_step % cfg.grpo.logging_steps == 0:
                avg = {k: sum(m[k] for m in metrics_window) / len(metrics_window) for k in metrics_window[0]}
                print(
                    f"[Dr.GRPO] step={global_step}/{cfg.grpo.max_steps} "
                    f"reward={avg['reward']:.3f} acc={avg['acc']:.3f} kl={avg['kl']:.4f} "
                    f"fmt={avg['format_ok']:.2f} eng={avg['english_ok']:.2f} "
                    f"words={avg['words']:.1f} skipped_zv={skipped_zero_var}",
                    flush=True,
                )
                if swan is not None:
                    swan.log({f"grpo/{k}": v for k, v in avg.items()}, step=global_step)
                metrics_window.clear()

            if global_step % cfg.grpo.save_steps == 0 or global_step == cfg.grpo.max_steps:
                model.set_adapter("policy")
                ckpt_dir = out_dir / f"checkpoint-step-{global_step}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(ckpt_dir), selected_adapters=["policy"])
                processor.save_pretrained(str(ckpt_dir))
                torch.save(
                    {
                        "global_step": global_step,
                        "best_val_acc": best_val_acc,
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                    },
                    ckpt_dir / "grpo_state.pt",
                )

                val_metrics = evaluate_model_on_records(
                    model=model,
                    processor=processor,
                    bundle=bundle,
                    records=val_records,
                    cfg=cfg,
                    out_preds_path=out_dir / f"val_preds_step_{global_step}.jsonl",
                )
                val_acc = float(val_metrics["accuracy"])
                print(
                    f"[Dr.GRPO][VAL] step={global_step} accuracy={val_acc:.4f} "
                    f"macro_f1={val_metrics['macro_f1']:.4f} english_ok={val_metrics['english_ok_rate']:.3f}",
                    flush=True,
                )
                if swan is not None:
                    swan.log({"val/accuracy": val_acc, "val/macro_f1": val_metrics["macro_f1"]}, step=global_step)
                history.append({"step": global_step, "val": val_metrics})

                if val_acc >= best_val_acc:
                    best_val_acc = val_acc
                    best_dir = out_dir / "best_adapter"
                    best_dir.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(str(best_dir), selected_adapters=["policy"])
                    processor.save_pretrained(str(best_dir))
                    (best_dir / "val_metrics.json").write_text(json.dumps(val_metrics, indent=2), encoding="utf-8")

    summary = {
        "stage": "dr_grpo",
        "task": task,
        "input_mode": input_mode,
        "profile": cfg.profile_name,
        "best_val_accuracy": best_val_acc,
        "best_adapter_dir": str(out_dir / "best_adapter"),
        "skipped_zero_variance_groups": skipped_zero_var,
        "history": history,
    }
    (out_dir / "grpo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
