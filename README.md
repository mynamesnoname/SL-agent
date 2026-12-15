# SL-agent: Vision-Language & Physics-Grounded Strong Gravitational Lens Analysis

Iterative vision-language outlining (`SL-Graph Lite`), multi-band PSF-matched photometry, visual inspection (VI) grading, and post-training dataset tooling for **Euclid Q1** strong gravitational lens candidates.

## Repository Layout

```text
SL-agent/
├── src/sl_vision/          # Core astronomical toolbox, MGE subtraction, SL-Graph Lite, paths
├── scripts/                # Experiment runners, ML grading benchmarks, Zenodo dataset builder
├── tests/                  # Deterministic unit & physics regression suite (pytest)
├── data_splits/            # Frozen Train/Test split manifests (strict zero-leakage SPEC-001)
├── paper/                  # AASTeX v7.0.1 manuscript source & reproducible figure scripts
├── datasets/               # Generated Zenodo-ready post-training packages (gitignored)
├── _aiHumanInteract/       # Paths to Modernity (PtM) governance graph, specs & chronicles
└── pyproject.toml          # Editable Python >= 3.12 package definition
```

## Portable Setup (macOS / Linux A100 Server / Google Colab)

No machine-specific paths are hardcoded. All repository and external data locations resolve via `src/sl_vision/paths.py` and can be overridden with environment variables:

```bash
# 1. Install package in editable mode
pip install -e .

# 2. Configure paths & credentials (optional if external data sits in ../data)
cp .env.example .env
export SL_AGENT_ROOT="$(pwd)"
export SL_DATA_DIR="/path/to/euclid_data"   # contains newdata.tar.gz, unsuccess/, train/, test/, q1_discovery_engine_lens_catalog.csv

# 3. Verify deterministic test suite
pytest -q
```

### Data Isolation Policy (`SPEC-001`)

- `data_splits/full_splits_zenodo_3class.json` defines the canonical **Train (371)** and **Frozen Test (92)** split.
- All feature scalers, ML classifiers, SFT trajectories, $D_4$ dihedral augmentations, and RL/GRPO rollouts **must** operate strictly on Train (or Train-internal `train_core` / `val` sub-splits). Frozen Test is evaluated blindly once.

## Key Commands

```bash
# Build the unified Zenodo-ready VI & post-training dataset package
python scripts/build_zenodo_posttrain_dataset.py

# Reproduce zero-leakage Rule vs. ML grading benchmark (Train CV -> Frozen Test)
python scripts/benchmark_v5_ml_graders.py

# Run SL-Graph Lite outlining + grading experiment
python scripts/run_experiment.py --help
```
