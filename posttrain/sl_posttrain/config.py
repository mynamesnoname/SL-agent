"""Typed YAML configuration loader for Colab H100/L4 and Linux A100 servers."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_TASKS = ("vi_3class", "modeling_4class", "modeling_binary", "sl_p3m_2turn")
VALID_INPUT_MODES = (
    "vision_official_rgb",
    "vision_raw2x2",
    "vision_plus_physics",
    "vision_outline_plus_physics",
    "sl_p3m_2turn",
)


@dataclass
class LoraCfg:
    r: int = 32
    alpha: int = 64
    dropout: float = 0.05
    use_rslora: bool = True
    train_vision_tower: bool = True
    vit_lr: float = 1.5e-5
    llm_lr: float = 1.0e-4
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    vision_target_modules: list[str] = field(
        default_factory=lambda: ["qkv", "proj", "linear_fc1", "linear_fc2"]
    )


@dataclass
class SftCfg:
    epochs: int = 3
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 4
    warmup_ratio: float = 0.08
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    max_seq_length: int = 1536
    logging_steps: int = 10
    eval_every_epoch: bool = True
    save_total_limit: int = 3

    @property
    def effective_batch_size(self) -> int:
        return self.per_device_train_batch_size * self.gradient_accumulation_steps


@dataclass
class GrpoCfg:
    epochs: int = 2
    max_steps: int = 180
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    num_generations: int = 8
    max_prompt_length: int = 1024
    max_completion_length: int = 320
    learning_rate: float = 1.5e-5
    vit_lr: float = 3.0e-6
    beta_kl: float = 0.02
    loss_type: str = "dr_grpo"
    scale_rewards: bool = False
    epsilon_low: float = 0.20
    epsilon_high: float = 0.28
    temperature: float = 0.90
    top_p: float = 0.95
    sampling_mode: str = "natural"  # "natural" maximizes Accuracy; "balanced" maximizes Macro-F1
    dynamic_sampling: bool = True
    logging_steps: int = 5
    save_steps: int = 30
    save_total_limit: int = 3


@dataclass
class OutputConstraintsCfg:
    language: str = "english"
    min_words: int = 45
    target_min_words: int = 60
    target_max_words: int = 220
    hard_max_words: int = 280
    min_ascii_ratio: float = 0.98
    max_4gram_repeat_ratio: float = 0.12


@dataclass
class SwanlabCfg:
    enabled: bool = False
    project: str = "sl-agent-euclid-vi"


@dataclass
class PostTrainConfig:
    profile_name: str = "colab_h100_80g"
    model_id: str = "Qwen/Qwen3.5-4B"
    dataset_dir: str = "datasets/euclid_q1_sl_vi_v1"
    output_root: str = "outputs/posttrain"
    seed: int = 20261215
    dtype: str = "bfloat16"
    attn_implementation: str = "auto"
    gradient_checkpointing: bool = True
    use_d4_augmentation: bool = True
    include_core_zoom_crop: bool = False
    image_max_pixels: int = 401408
    lora: LoraCfg = field(default_factory=LoraCfg)
    sft: SftCfg = field(default_factory=SftCfg)
    grpo: GrpoCfg = field(default_factory=GrpoCfg)
    output_constraints: OutputConstraintsCfg = field(default_factory=OutputConstraintsCfg)
    swanlab: SwanlabCfg = field(default_factory=SwanlabCfg)

    def resolve_dataset_dir(self, repo_root: Path) -> Path:
        p = Path(self.dataset_dir)
        return p if p.is_absolute() else (repo_root / p).resolve()

    def resolve_output_dir(self, repo_root: Path, task: str, input_mode: str, stage: str) -> Path:
        root = Path(self.output_root)
        base = root if root.is_absolute() else (repo_root / root).resolve()
        return base / f"{task}__{input_mode}" / stage


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> PostTrainConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if overrides:
        for k, v in overrides.items():
            if v is not None:
                raw[k] = v

    return PostTrainConfig(
        profile_name=str(raw.get("profile_name", "custom")),
        model_id=str(raw.get("model_id", "Qwen/Qwen3.5-4B")),
        dataset_dir=str(raw.get("dataset_dir", "datasets/euclid_q1_sl_vi_v1")),
        output_root=str(raw.get("output_root", "outputs/posttrain")),
        seed=int(raw.get("seed", 20261215)),
        dtype=str(raw.get("dtype", "bfloat16")),
        attn_implementation=str(raw.get("attn_implementation", "auto")),
        gradient_checkpointing=bool(raw.get("gradient_checkpointing", True)),
        use_d4_augmentation=bool(raw.get("use_d4_augmentation", True)),
        include_core_zoom_crop=bool(raw.get("include_core_zoom_crop", False)),
        image_max_pixels=int(raw.get("image_max_pixels", 401408)),
        lora=LoraCfg(**(raw.get("lora") or {})),
        sft=SftCfg(**(raw.get("sft") or {})),
        grpo=GrpoCfg(**(raw.get("grpo") or {})),
        output_constraints=OutputConstraintsCfg(**(raw.get("output_constraints") or {})),
        swanlab=SwanlabCfg(**(raw.get("swanlab") or {})),
    )
