#!/usr/bin/env bash
# Turnkey experiment suite runner for rented Linux A100 servers (40GB or 80GB).
# Run inside tmux so training survives SSH disconnects:
#   tmux new -s sl_posttrain
#   bash posttrain/run_a100_suite.sh modeling_binary
#
# Modes:
#   modeling_binary  - Priority 1: Real A/B/C modeled lenses vs modeling-unsuccessful (vision_raw2x2 + vision_plus_physics)
#   vi_3class_ablate - Priority 2: VI A/B/C pure-vision vs vision+physics (with Qwen3.5 ViT LoRA + natural-prior Dr.GRPO)
#   modeling_4class  - Priority 3: 4-class A/B/C/unsuccess (vision_plus_physics)
#   sl_p3m_2turn     - Priority 4: Form-2 2-turn parallel Candidate Vetting + VI Grading
#   all              - Run all 4 suites sequentially (val selection only; NEVER touches frozen test!)
set -euo pipefail

SUITE="${1:-modeling_binary}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3.5-4B}"
DATASET_DIR="${DATASET_DIR:-datasets/euclid_q1_sl_vi_v1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/posttrain_a100}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Auto-detect A100 80GB vs 40GB unless CONFIG_PATH is explicitly set
if [[ -z "${CONFIG_PATH:-}" ]]; then
    VRAM_GB=$(python3 -c "import torch; print(int(torch.cuda.get_device_properties(0).total_memory / 1e9)) if torch.cuda.is_available() else print(0)")
    if (( VRAM_GB >= 70 )); then
        CONFIG_PATH="posttrain/configs/server_a100_80g.yaml"
    else
        CONFIG_PATH="posttrain/configs/server_a100_40g.yaml"
    fi
fi

echo "============================================================"
echo "[A100 Suite] suite=${SUITE} model=${MODEL_ID}"
echo "[A100 Suite] config=${CONFIG_PATH} dataset=${DATASET_DIR}"
echo "[A100 Suite] output_root=${OUTPUT_ROOT}"
echo "============================================================"

run_experiment() {
    local task="$1"
    local mode="$2"
    local run_grpo="${3:-true}"
    local run_dir="${OUTPUT_ROOT}/${task}__${mode}"

    echo ""
    echo ">>> [EXP] task=${task} input_mode=${mode} (zero-shot -> SFT -> Dr.GRPO)"
    python3 -u posttrain/run_pipeline.py eval \
        --config "${CONFIG_PATH}" --model-id "${MODEL_ID}" \
        --dataset-dir "${DATASET_DIR}" --output-root "${OUTPUT_ROOT}" \
        --task "${task}" --input-mode "${mode}" --split val

    python3 -u posttrain/run_pipeline.py sft \
        --config "${CONFIG_PATH}" --model-id "${MODEL_ID}" \
        --dataset-dir "${DATASET_DIR}" --output-root "${OUTPUT_ROOT}" \
        --task "${task}" --input-mode "${mode}"

    if [[ "${run_grpo}" == "true" ]]; then
        python3 -u posttrain/run_pipeline.py grpo \
            --config "${CONFIG_PATH}" --model-id "${MODEL_ID}" \
            --dataset-dir "${DATASET_DIR}" --output-root "${OUTPUT_ROOT}" \
            --task "${task}" --input-mode "${mode}" \
            --sft-adapter "${run_dir}/sft/best_adapter"
    fi
}

case "${SUITE}" in
    modeling_binary)
        run_experiment "modeling_binary" "vision_raw2x2" "true"
        run_experiment "modeling_binary" "vision_plus_physics" "true"
        ;;
    vi_3class_ablate)
        run_experiment "vi_3class" "vision_raw2x2" "true"
        run_experiment "vi_3class" "vision_plus_physics" "true"
        ;;
    modeling_4class)
        run_experiment "modeling_4class" "vision_plus_physics" "true"
        ;;
    sl_p3m_2turn)
        run_experiment "sl_p3m_2turn" "sl_p3m_2turn" "true"
        ;;
    all)
        run_experiment "modeling_binary" "vision_raw2x2" "true"
        run_experiment "modeling_binary" "vision_plus_physics" "true"
        run_experiment "vi_3class" "vision_raw2x2" "true"
        run_experiment "vi_3class" "vision_plus_physics" "true"
        run_experiment "modeling_4class" "vision_plus_physics" "true"
        run_experiment "sl_p3m_2turn" "sl_p3m_2turn" "true"
        ;;
    *)
        echo "Unknown suite: ${SUITE}. Use: modeling_binary | vi_3class_ablate | modeling_4class | sl_p3m_2turn | all"
        exit 1
        ;;
esac

echo "[A100 Suite] Completed suite=${SUITE}. Frozen Test (N=92) remains untouched (SPEC-001)."
