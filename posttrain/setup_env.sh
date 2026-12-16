#!/usr/bin/env bash
# Portable environment bootstrapper for Google Colab (H100/A100/L4) and Linux A100 servers.
# Usage: bash posttrain/setup_env.sh
set -euo pipefail

echo "[setup_env] Python: $(python3 --version)"
python3 - <<'PY'
import torch
print(f"[setup_env] PyTorch: {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"[setup_env] GPU: {torch.cuda.get_device_name(0)}, VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"[setup_env] bf16 supported: {torch.cuda.is_bf16_supported()}")
PY

pip install -U pip
pip install -U -r posttrain/requirements.txt
pip install -e . --no-deps

# Optional prebuilt FlashAttention-2 wheel only (never compile from source; PyTorch SDPA uses native Flash/cuDNN kernels)
if python3 -c "import torch; exit(0 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else 1)" 2>/dev/null; then
    echo "[setup_env] Checking for prebuilt flash-attn wheel (optional; PyTorch SDPA is used otherwise)..."
    pip install --only-binary=:all: flash-attn 2>/dev/null || echo "[setup_env] No prebuilt flash-attn wheel for this Python/CUDA; using native PyTorch SDPA."
fi

echo "[setup_env] Done! Verify with: python3 posttrain/run_pipeline.py dry_run --config posttrain/configs/colab_h100_80g.yaml"
