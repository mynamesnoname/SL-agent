# SL-agent Post-Training Suite (`Qwen3.5-4B` SOTA SFT + Dr.GRPO/DAPO)

Hardware-portable multimodal post-training framework for **Euclid Q1 Strong-Lens Visual Inspection (VI)** and **Modeling Feasibility Classification**, running identically on **Google Colab Pro+ (H100 / A100 / L4)** and **rented Linux A100 servers**.

## 1. Supported Tasks & Controlled Input Ablations

- **Tasks (`--task`)**:
  - `vi_3class`: Official Euclid Q1 VI grade (`A / B / C`)
  - `modeling_4class`: Modeling-aware 4-class (`A / B / C / unsuccess`)
  - `modeling_binary`: Modeled strong lens vs. modeling-unsuccessful (`modeled_lens / unsuccess`)
  - `sl_p3m_2turn`: Form 2 — 2-turn parallel Candidate Vetting + VI Grading (`SL-p3m`)
- **Input Modes (`--input-mode`)**:
  - `vision_official_rgb`: Official Euclid `rgb_0 + rgb_1` only
  - `vision_raw2x2`: Borderless 512×512 `[RGB_0 | RGB_1 | MGE Residual | Blue Excess]` (zero text, exact per-quadrant $D_4$ equivariant)
  - `vision_plus_physics`: `panel_raw2x2` + compact 59-dim physical diagnostic readout
  - `vision_outline_plus_physics`: `panel_outline2x2` + 59-dim physical readout + candidate summary
  - `sl_p3m_2turn`: 2-turn parallel inspection workflow (`panel_raw2x2` -> parallel `SL-p3m` tool readout + `panel_outline2x2` -> Vetting + Grade)

## 2. SOTA Post-Training Architecture

1. **Differential-LR rsLoRA (`bf16` everywhere)**:
   - Vision Tower (ViT) LoRA uses low LR (`1.5e-5`) to adapt to MGE residuals & blue-excess false-color maps without overfitting;
   - Projector + LLM LoRA uses `1e-4` (`r=32, alpha=64, use_rslora=True`).
2. **Stage 1 — Grounded SFT Cold-Start**:
   - Trained strictly on `train_core` (`310` systems × per-quadrant $D_4$ 8× = `2,480` sky views);
   - Targets are strictly factual, human-readable English astronomy reports (`<analysis>...</analysis><answer>{...}</answer>`).
3. **Stage 2 — Verifiable-Reward Dr.GRPO + DAPO**:
   - `loss_type="dr_grpo"` (removes length bias & per-group std distortion), `epsilon_high=0.28` (DAPO Clip-Higher), dynamic filtering of zero-variance groups;
   - **4-Layer Output Distribution & Readability Guardrails**:
     1. KL anchor to SFT reference policy (`beta=0.02`);
     2. Monolingual English consistency reward (`R_lang`, zero CJK/garbage mixing);
     3. Anti-repetition 4-gram penalty (`R_norepeat`);
     4. Soft length window (`60–220` words) + strict `<answer>` JSON gate.

## 3. Seamless Migration: Colab H100 ↔ Rented Linux A100 Server

All profiles lock **`bf16`** and identical **global effective batch size (`32`)**:

| Profile YAML | Target GPU | Per-Device BS × Grad Accum | GRPO Rollout `G` |
| :--- | :--- | :---: | :---: |
| `configs/colab_h100_80g.yaml` | Colab H100 80GB | `8 × 4 = 32` | `8` |
| `configs/server_a100_80g.yaml` | Linux A100 80GB | `8 × 4 = 32` | `8` |
| `configs/server_a100_40g.yaml` | Linux A100 40GB | `4 × 8 = 32` | `4` |
| `configs/colab_l4_24g_debug.yaml` | Colab L4 24GB (smoke test) | `2 × 8 = 16` | `2` |

To migrate mid-run from Colab to a rented A100 server:
```bash
# 1. On the A100 server:
git clone <repo_url> SL-agent && cd SL-agent
bash posttrain/setup_env.sh
# 2. Copy dataset tarball + latest checkpoint directory from Google Drive / local:
tar -xzf euclid_q1_sl_vi_v1.tar.gz -C datasets/
# 3. Resume seamlessly from the exact checkpoint:
python3 posttrain/run_pipeline.py sft \
  --config posttrain/configs/server_a100_80g.yaml \
  --task vi_3class --input-mode vision_plus_physics \
  --resume-from-checkpoint outputs/posttrain/vi_3class_vision_plus_physics/sft/checkpoint-latest
```

## 4. Quick Commands

```bash
# 1. Offline dry-run check (verifies dataset, D4 symmetry, prompts & rewards with zero GPU)
python3 posttrain/run_pipeline.py dry_run --config posttrain/configs/colab_h100_80g.yaml

# 2. Stage 1 SFT (Train -> Val selection)
python3 posttrain/run_pipeline.py sft --config posttrain/configs/colab_h100_80g.yaml \
  --task vi_3class --input-mode vision_plus_physics

# 3. Stage 2 Online Dr.GRPO + DAPO (starts from best SFT adapter)
python3 posttrain/run_pipeline.py grpo --config posttrain/configs/colab_h100_80g.yaml \
  --task vi_3class --input-mode vision_plus_physics \
  --sft-adapter outputs/posttrain/vi_3class_vision_plus_physics/sft/best_adapter

# 4. Evaluate on val (for iteration) or ONCE blindly on frozen test (SPEC-001)
python3 posttrain/run_pipeline.py eval --config posttrain/configs/colab_h100_80g.yaml \
  --task vi_3class --input-mode vision_plus_physics \
  --adapter outputs/posttrain/vi_3class_vision_plus_physics/grpo/best_adapter \
  --split val
```
