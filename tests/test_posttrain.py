"""Deterministic unit tests for the SOTA Qwen3.5-4B post-training suite.

Covers:
  - Hardware profile portability (identical effective batch size & bf16 across H100/A100)
  - Exact per-quadrant D4 8x dihedral symmetry (quadrant positions NEVER scramble)
  - SPEC-001 zero-leakage guards (test blocked in training; D4 blocked on val/test)
  - 4-layer readability & verifiable reward guardrails (R_lang, R_norepeat, soft length,
    strict JSON format, A<->C severe flip penalty, Form-2 candidate hallucination check)
  - Zero-hallucination prompt/target synthesis across pure-vision & physics-augmented modes
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_POSTTRAIN_DIR = _REPO_ROOT / "posttrain"
if str(_POSTTRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(_POSTTRAIN_DIR))

from sl_posttrain.augment import D4_OPS, apply_d4_per_quadrant, make_core_zoom_2x2
from sl_posttrain.config import OutputConstraintsCfg, load_config
from sl_posttrain.dataset_loader import EuclidVIDatasetBundle
from sl_posttrain.prompts import synthesize_grounded_target
from sl_posttrain.rewards import compute_verifiable_reward


def test_hardware_profiles_keep_portable_bf16_and_effective_batch_size():
    cfgs = [
        load_config(_POSTTRAIN_DIR / "configs" / name)
        for name in ("colab_h100_80g.yaml", "server_a100_80g.yaml", "server_a100_40g.yaml")
    ]
    for c in cfgs:
        assert c.dtype == "bfloat16"
        assert c.sft.effective_batch_size == 32
        assert c.grpo.loss_type == "dr_grpo"
        assert c.grpo.scale_rewards is False
        assert c.grpo.beta_kl > 0.0
        assert c.grpo.epsilon_high > c.grpo.epsilon_low


def test_per_quadrant_d4_preserves_quadrant_semantics_across_all_8_ops():
    # Color-code 4 quadrants distinctly with an asymmetric white dot inside each
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[:32, :32] = [200, 0, 0]    # TL red
    arr[:32, 32:] = [0, 200, 0]    # TR green
    arr[32:, :32] = [0, 0, 200]    # BL blue
    arr[32:, 32:] = [200, 200, 0]  # BR yellow
    # Asymmetric marker inside TL quadrant at (row=4, col=10)
    arr[4, 10] = [255, 255, 255]
    img = Image.fromarray(arr)

    seen_tl = set()
    for op in D4_OPS:
        out = np.array(apply_d4_per_quadrant(img, op))
        # Dominant color of each quadrant must NEVER swap!
        assert np.median(out[:32, :32, 0]) == 200
        assert np.median(out[:32, 32:, 1]) == 200
        assert np.median(out[32:, :32, 2]) == 200
        assert np.median(out[32:, 32:, 0]) == 200 and np.median(out[32:, 32:, 1]) == 200
        seen_tl.add(out[:32, :32].tobytes())

    assert len(seen_tl) == 8, "D4 group must produce 8 distinct sky orientations"
    zoomed = make_core_zoom_2x2(img)
    assert zoomed.size == img.size


def test_reward_guardrails_penalize_chinese_mixing_repetition_shorthand_and_ac_flips():
    constraints = OutputConstraintsCfg()
    good = (
        "<analysis>\n"
        "- Morphology: The cutout clearly exhibits a curved tangential arc wrapping around the central "
        "foreground deflector with coherent azimuthal curvature and clean outer background.\n"
        "- Residual & Color: The MGE foreground subtraction removes the central galaxy light cleanly "
        "while preserving bright blue-excess emission along the arc relative to the redder lens.\n"
        "- Physics Grounding: The measured angular span, Einstein radius, and counter-image signal "
        "support a strong lensing configuration rather than a spiral arm or interloper.\n"
        "- Decision: Consistent multi-band morphology and residual contrast justify official VI Grade A.\n"
        "</analysis>\n"
        '<answer>{"grade": "A", "confidence": 0.91}</answer>'
    )
    r_good = compute_verifiable_reward(good, "vi_3class", "A", 2.5, constraints)
    assert r_good["format_ok"] is True
    assert r_good["english_ok"] is True
    assert r_good["no_repeat_ok"] is True
    assert r_good["r_acc"] == 1.0
    assert r_good["total_reward"] > 1.4

    # 1. CJK language mixing must be penalized
    mixed = good.replace("clearly exhibits", "明显展示出")
    r_mixed = compute_verifiable_reward(mixed, "vi_3class", "A", 2.5, constraints)
    assert r_mixed["english_ok"] is False
    assert r_mixed["r_lang"] < 0.0
    assert r_mixed["total_reward"] < r_good["total_reward"]

    # 2. Repetitive looping must be penalized
    loop = (
        "<analysis>\n"
        + "The tangential arc around the foreground galaxy is bright. " * 12
        + "\n</analysis>\n"
        '<answer>{"grade": "A", "confidence": 0.9}</answer>'
    )
    r_loop = compute_verifiable_reward(loop, "vi_3class", "A", 2.5, constraints)
    assert r_loop["no_repeat_ok"] is False
    assert r_loop["r_norepeat"] < 0.0

    # 3. Unreadable shorthand must be penalized
    short = '<analysis>Arc blue.</analysis>\n<answer>{"grade": "A", "confidence": 0.9}</answer>'
    r_short = compute_verifiable_reward(short, "vi_3class", "A", 2.5, constraints)
    assert r_short["r_length"] < 0.0

    # 4. Catastrophic A <-> C flip incurs severe penalty
    flip = good.replace('"grade": "A"', '"grade": "C"')
    r_flip = compute_verifiable_reward(flip, "vi_3class", "A", 2.6, constraints)
    assert r_flip["r_acc"] == 0.0
    assert r_flip["r_severe_flip"] == -0.35

    # 5. Form-2 hallucinated candidate ID incurs vetting penalty
    p3m_bad = good.replace(
        '<answer>{"grade": "A", "confidence": 0.91}</answer>',
        '<answer>{"grade": "A", "modeling_status": "modeled_lens", "vetted_candidates": {"R99": "CONFIRMED_LENS"}, "confidence": 0.91}</answer>',
    )
    r_p3m = compute_verifiable_reward(
        p3m_bad,
        "sl_p3m_2turn",
        "A",
        2.5,
        constraints,
        modeling_binary="modeled_lens",
        gt_vetting={"R4": "CONFIRMED_LENS"},
        known_candidate_ids=["R4"],
    )
    assert r_p3m["r_vetting"] <= 0.0


def test_pure_vision_target_does_not_hallucinate_hidden_numbers():
    sample_row = {"sample_id": "TEST_1", "vi_grade": "A", "modeling_4class": "A", "modeling_binary": "modeled_lens", "expert_score": 2.4}
    phys = {"total_angular_span_deg": 143.7, "r_einstein_arcsec": 1.82, "best_arc_vis_snr": 42.9}
    txt = synthesize_grounded_target("vi_3class", "vision_raw2x2", sample_row, phys, {})
    assert "143.7" not in txt
    assert "42.9" not in txt
    assert "<analysis>" in txt and "<answer>" in txt


def test_zenodo_dataset_spec001_guards_if_built():
    ds_dir = _REPO_ROOT / "datasets" / "euclid_q1_sl_vi_v1"
    if not ds_dir.exists():
        pytest.skip("Zenodo dataset not built in this environment")
    bundle = EuclidVIDatasetBundle(ds_dir)

    with pytest.raises(PermissionError):
        bundle.get_split_records("test", "vi_3class", "vision_raw2x2", allow_frozen_test=False)

    with pytest.raises(ValueError):
        bundle.get_split_records("val", "vi_3class", "vision_raw2x2", use_d4_aug=True)

    tr_aug = bundle.get_split_records("train_core", "modeling_binary", "vision_raw2x2", use_d4_aug=True)
    assert len(tr_aug) == 310 * 8
