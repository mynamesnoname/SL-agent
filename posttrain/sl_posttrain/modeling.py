"""Model & differential-LR rsLoRA loader for Qwen3.5-4B / Qwen-VL on H100/A100/L4."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import PostTrainConfig


def resolve_attn_implementation(pref: str) -> str:
    if pref != "auto":
        return pref
    try:
        import flash_attn  # noqa: F401
        return "flash_attention_2"
    except Exception:
        return "sdpa"


def resolve_torch_dtype(name: str):
    import torch
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float16":
        return torch.float16
    return torch.float32


def load_base_vlm_and_processor(cfg: PostTrainConfig):
    """Load Qwen3.5-4B (or compatible Qwen-VL) in bf16 with auto FlashAttn2/SDPA."""
    import torch
    from transformers import AutoProcessor

    attn_impl = resolve_attn_implementation(cfg.attn_implementation)
    dtype = resolve_torch_dtype(cfg.dtype)

    processor = AutoProcessor.from_pretrained(
        cfg.model_id,
        max_pixels=cfg.image_max_pixels,
        trust_remote_code=True,
    )
    if getattr(processor, "tokenizer", None) is not None:
        tok = processor.tokenizer
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"

    model = None
    load_kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "attn_implementation": attn_impl,
        "device_map": "auto",
        "trust_remote_code": True,
    }
    try:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(cfg.model_id, **load_kwargs)
    except Exception:
        from transformers import AutoModelForVision2Seq
        model = AutoModelForVision2Seq.from_pretrained(cfg.model_id, **load_kwargs)

    if cfg.gradient_checkpointing:
        model.config.use_cache = False
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()

    print(
        f"[modeling] Loaded {cfg.model_id} in {dtype} (attn={attn_impl}, "
        f"grad_ckpt={cfg.gradient_checkpointing}, device={next(model.parameters()).device})"
    )
    return model, processor


def render_chat_template(processor, messages: list[dict[str, Any]], add_generation_prompt: bool) -> str:
    """Apply chat template with `enable_thinking=False` for Qwen3.5 so structured `<analysis>` is emitted directly."""
    try:
        return processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def attach_rslora(model, cfg: PostTrainConfig, adapter_name: str = "default"):
    """Attach Rank-Stabilized LoRA (`use_rslora=True`) with Qwen3.5 ViT + LLM support."""
    from peft import LoraConfig, get_peft_model

    targets = list(cfg.lora.target_modules)
    if cfg.lora.train_vision_tower:
        for vm in cfg.lora.vision_target_modules:
            if vm not in targets:
                targets.append(vm)

    lora_kwargs: dict[str, Any] = {
        "r": cfg.lora.r,
        "lora_alpha": cfg.lora.alpha,
        "lora_dropout": cfg.lora.dropout,
        "use_rslora": cfg.lora.use_rslora,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": targets,
    }
    if not cfg.lora.train_vision_tower:
        lora_kwargs["exclude_modules"] = r".*(visual|vision_tower|vision_model).*"

    peft_cfg = LoraConfig(**lora_kwargs)
    peft_model = get_peft_model(model, peft_cfg, adapter_name=adapter_name)
    peft_model.print_trainable_parameters()
    return peft_model


def is_vision_param(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in ("visual.", "vision_tower.", "vision_model."))


def build_differential_optimizer(
    model,
    vit_lr: float,
    llm_lr: float,
    weight_decay: float = 0.01,
):
    """Create AdamW with separate lower LR for Vision Tower LoRA vs Projector/LLM LoRA."""
    import torch

    vit_params, llm_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if is_vision_param(name):
            vit_params.append(param)
        else:
            llm_params.append(param)

    param_groups = []
    if llm_params:
        param_groups.append({"params": llm_params, "lr": llm_lr, "weight_decay": weight_decay})
    if vit_params:
        param_groups.append({"params": vit_params, "lr": vit_lr, "weight_decay": weight_decay})

    print(
        f"[modeling] Differential AdamW: llm_tensors={len(llm_params)} (lr={llm_lr:.2e}), "
        f"vit_tensors={len(vit_params)} (lr={vit_lr:.2e})"
    )
    return torch.optim.AdamW(param_groups)


def load_model_with_adapter(cfg: PostTrainConfig, adapter_dir: str | Path | None = None):
    """Load base model + optional saved PEFT LoRA adapter for evaluation or inference."""
    from peft import PeftModel

    model, processor = load_base_vlm_and_processor(cfg)
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
        model.eval()
        print(f"[modeling] Loaded PEFT adapter from {adapter_dir}")
    return model, processor
