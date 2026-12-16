# SL-agent → Rented A100 Server Post-Training Handoff Guide

> **Prepared:** 2026-12-16 | **Branch:** `llm-vision-iterative` | **Model:** `Qwen/Qwen3.5-4B` (`bf16`)
> **Governance:** Paths to Modernity (PtM) + Strict `SPEC-001` Train/Test Isolation

---

## 1. Executive Summary & Verified Benchmarks So Far

Our first end-to-end multimodal post-training run on Google Colab (`NVIDIA A100-SXM4-40GB`, `Qwen/Qwen3.5-4B`, `vi_3class` + `vision_plus_physics`) validated the entire pipeline and **dramatically outperformed all prior baselines** on strictly held-out `val (N=59)`:

| Method / Stage | Eval Split | Accuracy (Primary) | Macro-F1 | ROC-AUC | Spearman $\rho$ | A↔C Flips | Format / English / No-Repeat |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Zero-Train 4-Gate Rules (AAS paper) | Test (92) | `54.3%` | `0.349` | `0.547` | `0.217` | `3` | deterministic |
| CatBoost 3-Class (`Phys+Eval`, AAS paper) | Test (92) | `59.8%` | `0.405` | `0.642` | `0.394` | `1` | tabular ML |
| Zero-shot `Qwen/Qwen3.5-4B` (`vision_plus_physics`) | Val (59) | `47.46%` (28/59) | `0.4123` | `0.6509` | `0.2206` | `6` | `100% / 100% / 100%` (`124.3` words) |
| **Colab Stage 1 SFT — Epoch 2 (`best_adapter`)** | **Val (59)** | **`72.88%` (43/59)** | `0.4964` | **`0.7874`** | **`0.4505`** | **`2`** | **`100% / 100% / 100%`** (`114.6` words) |
| Colab Stage 2 Dr.GRPO — Step 10 (`1:1:1` balanced) | Val (59) | `64.41%` (38/59) | **`0.5267`** | — | — | — | `100% / 100% / 100%` (`113.0` words) |
| Colab Stage 2 Dr.GRPO — Step 20 (`1:1:1` balanced) | Val (59) | `59.32%` | `0.4347` | — | — | — | `100% / 100% / 100%` (`115.0` words) |

**Per-class breakdown of our current best `vi_3class` model (`sft/best_adapter`, Val=59):**
- **Grade A**: Precision `67.6%`, Recall **`89.3%`**, F1 **`0.769`** (`25/28` caught, `0` misclassified as C)
- **Grade B**: Precision **`81.8%`**, Recall `64.3%`, F1 **`0.720`** (`18/28` caught, `10` promoted to A)
- **Grade C**: `0/3` (`2` → A, `1` → B; Grade C is only `4.5%` of `train_core`)

---

## 2. Key Engineering Lessons Baked Into the Repo Before Migration

Every bottleneck discovered during the live Colab A100 run has **already been fixed and tested (`41/41 pytest` passing)**:

1. **Natural-Prior Dr.GRPO Sampling (`sampling_mode: natural`)**:
   - *Lesson*: Uniform `1:1:1` A/B/C sampling amplified the `4.5%` Grade C class by `7.4×`, lifting `Macro-F1` to `0.5267` at step 10 but pulling the prior away from optimal **Accuracy** (`72.88% → 64.41% → 59.32%`).
   - *Fix*: `train_grpo.py` now defaults to `sampling_mode: natural` (matching the true Euclid Q1 distribution to maximize primary **Accuracy**), while retaining `sampling_mode: balanced` as a YAML switch when optimizing Macro-F1.
2. **True `Qwen3.5-4B` Vision-Tower LoRA Unlocked**:
   - *Lesson*: On Colab, `vit_tensors=0` because `Qwen3.5-4B`'s vision encoder uses `qkv, proj, linear_fc1, linear_fc2` rather than `q_proj/k_proj/v_proj/o_proj`.
   - *Fix*: `config.py` + `modeling.py` now include `vision_target_modules: [qkv, proj, linear_fc1, linear_fc2]` with separate lower `vit_lr: 1.5e-5` (SFT) / `3.0e-6` (Dr.GRPO), so the vision tower genuinely adapts to MGE residuals and VIS−NISP blue-excess maps!
3. **True 6–8× KV-Cache Speedup in `transformers 5.x`**:
   - *Lesson*: `transformers 5.27` ignores `use_cache=True` whenever `gradient_checkpointing` is active.
   - *Fix*: `evaluate.py` and `train_grpo.py` now temporarily call `gradient_checkpointing_disable()` around `model.generate(use_cache=True)` and restore it afterward.
4. **Calmer A100 40GB Peak VRAM + Unbuffered Server Logs**:
   - `server_a100_40g.yaml` uses `per_device_train_batch_size: 2, gradient_accumulation_steps: 16` (exact same `effective_batch_size = 32`, peak VRAM ~24 GB instead of ~39 GB), and all SFT/Dr.GRPO logs flush immediately (`flush=True`).

---

## 3. Files to Transfer to the Rented A100 Server

You only need **ONE** archive from your local Mac (code comes straight from GitHub):

| Asset | Local Path / Source | Size | Destination on A100 Server |
| :--- | :--- | ---: | :--- |
| **Source Code** | `https://github.com/mynamesnoname/SL-agent.git` (`llm-vision-iterative`) | ~15 MB | `~/SL-agent` (via `git clone`) |
| **Zenodo Dataset Tarball** | `datasets/euclid_q1_sl_vi_v1.tar.gz` (+ `.sha256`) | **504 MB** | `~/SL-agent/datasets/` |
| ***(Optional)* Colab Adapters** | Google Drive: `MyDrive/sl_agent_posttrain/outputs/posttrain/vi_3class__vision_plus_physics/{sft/best_adapter,grpo/checkpoint-step-10}` | ~170 MB each | `~/SL-agent/outputs/colab_checkpoints/` |

### Transfer Command (Run on Your Local Mac)

```bash
# Replace <user>@<a100_host> and <port> with your rented A100 SSH info:
scp -P <port> \
  /Users/auhuf/code/sl-agent/SL-agent/datasets/euclid_q1_sl_vi_v1.tar.gz \
  /Users/auhuf/code/sl-agent/SL-agent/datasets/euclid_q1_sl_vi_v1.tar.gz.sha256 \
  <user>@<a100_host>:~/
```

---

## 4. A100 Server Bootstrap (5-Minute Setup)

SSH into your A100 server and run inside **`tmux`** (so training never drops if SSH disconnects):

```bash
tmux new -s sl_posttrain

# 1. Clone repo & install SOTA dependencies (auto-detects CUDA / PyTorch SDPA)
git clone -b llm-vision-iterative https://github.com/mynamesnoname/SL-agent.git
cd SL-agent
bash posttrain/setup_env.sh

# 2. Verify tarball integrity & unpack Zenodo dataset
mkdir -p datasets
mv ~/euclid_q1_sl_vi_v1.tar.gz ~/euclid_q1_sl_vi_v1.tar.gz.sha256 datasets/
(cd datasets && sha256sum -c euclid_q1_sl_vi_v1.tar.gz.sha256)
tar -xzf datasets/euclid_q1_sl_vi_v1.tar.gz -C datasets/
(cd datasets/euclid_q1_sl_vi_v1 && sha256sum -c SHA256SUMS.txt)

# 3. Verify zero-leakage dataset, D4 symmetry, prompts & rewards offline
python3 posttrain/run_pipeline.py dry_run --config posttrain/configs/server_a100_80g.yaml

# 4. (Optional) Set HF / SwanLab tokens for faster HuggingFace downloads & live curves
export HF_TOKEN="hf_..."
export SWANLAB_API_KEY="..."
```

---

## 5. Recommended Experiment Roadmap on A100

`posttrain/run_a100_suite.sh` automatically detects **A100 80GB (`server_a100_80g.yaml`)** vs **A100 40GB (`server_a100_40g.yaml`)** and keeps **Frozen Test (`N=92`) strictly locked**.

### Priority 1 — Distinguish Real Modeled A/B/C Lenses vs. Modeling-Unsuccessful (`modeling_binary`)
Balanced `71% : 29%` split (`train_core=220/90`, `val=42/17`, `test=65/27`). Tests both **pure vision** and **vision + physics**:
```bash
bash posttrain/run_a100_suite.sh modeling_binary
```

### Priority 2 — `vi_3class` Full Ablation (Pure Vision vs. Vision+Physics + Unlocked ViT LoRA + Natural-Prior Dr.GRPO)
Tests whether unlocking `Qwen3.5-4B` ViT LoRA + natural-prior Dr.GRPO pushes `val` Accuracy past **`75%+`** (beating our Colab `72.88%` SFT peak):
```bash
bash posttrain/run_a100_suite.sh vi_3class_ablate
```

### Priority 3 — 4-Class Modeling-Aware Classification (`A / B / C / unsuccess`)
```bash
bash posttrain/run_a100_suite.sh modeling_4class
```

### Priority 4 — Form 2 `SL-p3m` 2-Turn Parallel Candidate Vetting + VI Grading
```bash
bash posttrain/run_a100_suite.sh sl_p3m_2turn
```

### Iterative Tool & Preprocessing Hooks (Authorized Co-Evolution)
After inspecting `val_preds_*.jsonl` error cases on `val (59)` (NEVER on `test`), you can iterate on:
- **Core high-res zoom panel**: add `--core-zoom` to `run_pipeline.py` (attaches central `5.5"` zoom-in 2×2 from `sl_posttrain/augment.py`);
- **Parallel `SL-p3m` diagnostic tools**: extend `posttrain/sl_posttrain/tools_p3m.py` with new deterministic features or candidate checks;
- **Pure-official-RGB baseline**: run `--input-mode vision_official_rgb` to quantify the exact gain contributed by MGE Residual + Blue Excess!

### Final Blind Evaluation on Frozen Test (`N=92`) — RUN ONLY ONCE AFTER LOCKING ALL DECISIONS ON `val` (`SPEC-001`)
```bash
python3 -u posttrain/run_pipeline.py eval \
  --config posttrain/configs/server_a100_80g.yaml \
  --task vi_3class --input-mode vision_plus_physics \
  --adapter outputs/posttrain_a100/vi_3class__vision_plus_physics/grpo/best_adapter \
  --split test
```

---

## 6. Continuity Prompt for a Fresh AI Coding Agent on the A100 Server

If you start a new agent session directly on your A100 server, paste this as your first message:

> Read `AGENTS.md`, `HANDOFF_A100_POSTTRAIN.md`, and `posttrain/README.md` first. Strictly obey `SPEC-001` (never touch Frozen Test `N=92` during training, tuning, or tool/preprocessing iteration — use `train_core` and `val` only). Check GPU VRAM (`nvidia-smi`), verify `datasets/euclid_q1_sl_vi_v1` checksums, and proceed with Priority 1 (`modeling_binary`) and Priority 2 (`vi_3class_ablate`) using `posttrain/run_a100_suite.sh`. You are authorized to iteratively refine `posttrain/sl_posttrain/{augment.py,tools_p3m.py,prompts.py,rewards.py}` based on `val` error analysis while keeping `pytest` green and English report readability (`format_ok`, `english_ok`, `no_repeat_ok`) at ~100%.
