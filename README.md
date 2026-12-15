# IS 755 Final Project — Interaction-Aware Vehicle Position Reconstruction and Trajectory Forecasting under Missing Observations

[![Open Inference Demo in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sriman-p/is-755/blob/main/inference/IS755_Inference.ipynb)
[![Open Full Audit Notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sriman-p/is-755/blob/main/notebooks/IS755_Final_Project.ipynb)

**Team Vision:** Sriman and Vamsi · Department of Information Systems, University of Maryland, Baltimore County (UMBC) · IS 755: Advanced Artificial Intelligence (Fall 2026)

This repository contains the complete, audited codebase, trained model checkpoints (51 frozen fits), unit test suite (123 tests + 89 subtests), evaluation artifacts, Google Colab notebooks, presentation materials, and the NeurIPS 2026 technical report for our comparative study of **14 motion reconstruction and trajectory forecasting variants** under controlled missing-observation gaps on the Waymo Open Motion Dataset (WOMD v1.3.1).

---

## Quick Links

| Deliverable | Location |
|---|---|
| **Final Technical Report (NeurIPS 2026 PDF, 19 pp.)** | [`output/pdf/IS755_Final_Project_Report_NeurIPS2026.pdf`](output/pdf/IS755_Final_Project_Report_NeurIPS2026.pdf) |
| **LaTeX Source & Figures** | [`paper/IS755_Final_Project_Report_NeurIPS2026.tex`](paper/IS755_Final_Project_Report_NeurIPS2026.tex) (`paper/figures/`, `paper/references.bib`) |
| **Colab Live Inference Notebook (Zero Setup)** | [`inference/IS755_Inference.ipynb`](inference/IS755_Inference.ipynb) — [Open in Colab](https://colab.research.google.com/github/sriman-p/is-755/blob/main/inference/IS755_Inference.ipynb) |
| **Colab Full Audited Results & Verification Notebook** | [`notebooks/IS755_Final_Project.ipynb`](notebooks/IS755_Final_Project.ipynb) — [Open in Colab](https://colab.research.google.com/github/sriman-p/is-755/blob/main/notebooks/IS755_Final_Project.ipynb) |
| **Core Model & Attention Code** | [`src/is755_motion/`](src/is755_motion/) (`models.py`, `attention.py`, `advanced.py`, `generative.py`, `data.py`, `overlap.py`) |
| **Experiment, Audit & CLI Scripts** | [`scripts/`](scripts/) (`reproduce_final.py`, `run_final_experiments.py`, `predict_final.py`, `final_statistics.py`) |
| **Automated Test Suite** | [`tests/`](tests/) (123 unit tests + 89 subtests covering causality, invariances, and data/model integrity) |
| **Frozen External Metrics & Statistical Tests** | [`artifacts/final/external/summary.json`](artifacts/final/external/summary.json), [`artifacts/final/analysis/statistical_comparisons.json`](artifacts/final/analysis/statistical_comparisons.json) |
| **Method & Defense Guides** | [`docs/PROJECT_DEFENSE_GUIDE.md`](docs/PROJECT_DEFENSE_GUIDE.md), [`docs/CODE_LINE_BY_LINE_GUIDE.md`](docs/CODE_LINE_BY_LINE_GUIDE.md), [`PROJECT_OVERVIEW.md`](PROJECT_OVERVIEW.md) |

---

## How to Run

### Option 1: Run in Google Colab (Fastest — Zero Local Setup)

No GPU, Google Drive mount, or Waymo credentials are required to run either notebook in Colab:

1. **Live CPU Inference Demo ([Open in Colab](https://colab.research.google.com/github/sriman-p/is-755/blob/main/inference/IS755_Inference.ipynb)):**
   - Click **Runtime → Run all**.
   - Cell 1 automatically clones `https://github.com/sriman-p/is-755.git` into `/content/is-755` and loads the frozen seed-0 **`scene_attention`** checkpoint (`inference/scene_attention_seed0.pt`, 99,321 parameters).
   - Because licensed raw/processed WOMD `.npz` arrays are excluded from the public GitHub repository, Cell 1 automatically generates `data/processed/synthetic.npz` (~1 second) and Cell 2 runs live causal CPU inference (~0.8 ms/target) across 10 diverse `1.0 s`-gap test scenes, rendering the Actual-vs-Inferred error table and top-down trajectory plot.
   - *(If you have restored `data/processed/womd_final_external.npz` locally or on Google Drive, the notebook automatically switches to the 10 curated Waymo external scenarios.)*

2. **Full Audited Results, SHA-256 Verification & Figures ([Open in Colab](https://colab.research.google.com/github/sriman-p/is-755/blob/main/notebooks/IS755_Final_Project.ipynb)):**
   - Click **Runtime → Run all**.
   - Cell 1 automatically clones this repository into `/content/is-755` (no Drive required).
   - Verifies all **36 main neural fits + 15 retrained ablation fits**, displays all external metrics, subgroup analyses, bootstrap confidence intervals, Holm-adjusted tests, CPU runtime audits, inline diagnostic figures, and live SHA-256 integrity hashes in ~5 seconds without retraining (`RUN_TRAINING=False`).

---

### Option 2: Run Locally (Verify Checkpoints, Run All Tests & Offline Inference CLI)

Tested on Python 3.11+ (executed environment: Python 3.15, PyTorch 2.15, NumPy 2.5.4 on Apple Silicon CPU; `pyproject.toml` declares portable dependencies and `requirements-lock.txt` records the exact lockfile).

```bash
# 1. Clone the repository
git clone https://github.com/sriman-p/is-755.git
cd is-755

# 2. Create a virtual environment and install the package + test dependencies
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'

# 3. Verify all 51 delivered checkpoints against frozen code SHA-256 hashes & run all unit tests
python scripts/reproduce_final.py
```

`python scripts/reproduce_final.py` (default verification mode):
- Downloads & SHA-256-verifies the two tiny public Waymo unit-test fixtures (`scripts/fetch_fixtures.py`) and generates `data/processed/synthetic.npz` if absent,
- Cryptographically verifies all **51 delivered checkpoint, configuration, and CSV SHA-256 fingerprints** (`36` main fits + `15` ablation fits) against the frozen Python source files,
- Runs the full `pytest -q` suite (causality/zero-leakage assertions, permutation/batch invariances, kinematics, generative heads, and statistical helpers; 10 WOMD-only integration tests skip gracefully when licensed shards are absent),
- Does **not** overwrite `artifacts/final/` or require Waymo credentials.

#### Run the Offline Single-Target Prediction CLI Locally

Using the generated synthetic dataset (no Waymo credentials needed):

```bash
python scripts/generate_synthetic.py
python scripts/predict_final.py \
  --data data/processed/synthetic.npz \
  --row 2 \
  --model scene_attention \
  --seed 0 \
  --include-truth \
  --output output/demo/local_prediction
```

Or on restored WOMD external data:

```bash
python scripts/predict_final.py \
  --data data/processed/womd_final_external.npz \
  --row 2 \
  --output output/demo/prediction
```

By default, `scripts/predict_final.py` runs without reading future truth and writes a self-documenting `.json` + `.png` plot. Add `--include-truth` for a labeled diagnostic replay.

---

### Option 3: Full End-to-End WOMD v1.3.1 Data Restoration & Retraining

Per the Waymo Open Motion Dataset license, raw TFRecord shards (`16.784 GiB`) and processed `.npz` trajectory arrays are excluded from this public repository. Every shard's exact GCS object generation, byte size, MD5, SHA-256, and TFRecord CRC32C hash is pinned in the repository manifests.

With authorized Google Application Default Credentials (`gcloud auth application-default login`) and Waymo Open Dataset access:

```bash
python -m pip install -e '.[dev,data]'
python scripts/reproduce_final.py --restore-data --train --output artifacts/reproduced_final
```

This command:
1. Fetches and verifies the exact pinned WOMD v1.3.1 shards (skipping any valid cached files),
2. Rebuilds all primary and context-cap `.npz` datasets and executes the development-overlap release gate,
3. Trains all **36 main neural fits** (`12` architectures × `3` seeds) and **15 retrained context ablations**,
4. Freezes validation architecture selection before opening external test scores, and runs full external evaluation and bootstrap/Holm statistical tests into a separate `artifacts/reproduced_final/` directory without touching `artifacts/final/`.

---

## Repository Structure

```text
is-755/
├── README.md                              # Setup, Colab, CLI, and reproduction guide
├── PROJECT_OVERVIEW.md                    # High-level technical walkthrough
├── pyproject.toml & requirements-lock.txt # Package metadata & pinned environment
├── src/is755_motion/                      # Core Python package (frozen SHA-256 verified)
├── scripts/                               # Data prep, training, eval, stats, plotting & CLI
├── tests/                                 # 123 unit tests + 89 subtests (causality & invariances)
├── inference/
│   ├── IS755_Inference.ipynb              # Zero-setup Colab live CPU inference notebook
│   └── scene_attention_seed0.pt           # Validation-frozen seed-0 checkpoint (403 KB)
├── notebooks/
│   ├── IS755_Final_Project.ipynb          # Full audited verification & results notebook
│   └── IS755_Project.ipynb                # Earlier development notebook
├── paper/
│   ├── IS755_Final_Project_Report_NeurIPS2026.tex  # NeurIPS 2026 LaTeX manuscript
│   ├── IS755_Final_Project_Report_NeurIPS2026.pdf  # Compiled 19-page report
│   ├── neurips_2026.sty & references.bib  # Style file & 17 verified BibTeX references
│   └── figures/                           # 6 optimized 300-DPI RGB figures
├── output/
│   ├── pdf/                               # Final NeurIPS 2026 PDF & midterm report PDF
│   ├── figures/                           # All diagnostic & comparison PNG figures
│   ├── demo/                              # Sample offline prediction JSON & plot
│   ├── models/selected_model_seed0.pt     # Exported frozen winner checkpoint
│   └── presentation/                      # Slide deck & presentation assets
├── artifacts/final/                       # All 51 frozen checkpoints, configs, external metrics & stats
├── data/                                  # Dataset README & SHA-256 provenance manifests (no raw WOMD arrays)
└── docs/                                  # Independent audit reviews, defense guide & markdown report
```

---

## Summary of Key Results & Frozen Selection

- **Validation-Frozen Selection:** Among the 12 trainable neural variants (36 fits; external scores sealed), **`scene_attention`** achieved the best three-seed mean validation utility (**1.524 m**), ahead of `conditional_vae` (1.547 m) and `latent_attention` (1.612 m).
- **Prespecified Confirmatory Primary Hypothesis (`learned_gru` − `distance_gru`, 1.0 s gap-end error):** **−0.003572 m**, 95% source-cluster bootstrap CI **[−0.010235, +0.003186] m** across 284 external source groups (2,000 draws) — resolving no clear advantage for learned GRU neighbor weighting over fixed inverse-distance weighting.
- **Exploratory 1.0 s External Benchmark (561 targets, 284 source groups):**
  - **`scene_attention`:** Lowest point ADE across all four gaps (**1.189 ± 0.019 m** at 1.0 s vs. **1.842 m** for Constant Velocity; Gap End **0.207 ± 0.001 m**; minADE@6 **0.506 ± 0.001 m**).
  - **`conditional_vae`:** Lowest 1.0 s gap-end error (**0.196 ± 0.003 m**) and matched point ADE (**1.190 ± 0.012 m**).
  - **`trajectory_diffusion`:** Competitive gap reconstruction (**0.224 ± 0.007 m**) but severely underfit future decoding (**3.450 ± 0.145 m** ADE) under the uniform 18-epoch CPU budget.
- **Near-Instant Amortized CPU Inference Latency:** Across all 12 neural models (batch size 64, 2 CPU threads on Apple Silicon `arm64`, no GPU), full 64-vehicle batch inference takes **14.07–61.89 ms** (<100 ms / 10 Hz sensor cycle), or **0.220–0.967 ms per target** (`scene_attention`: **0.826 ms/target**; `latent_attention`: **0.357 ms/target**).

Read [`artifacts/final/external/summary.json`](artifacts/final/external/summary.json), [`artifacts/final/analysis/statistical_comparisons.json`](artifacts/final/analysis/statistical_comparisons.json), and [`artifacts/final/external/runtime.json`](artifacts/final/external/runtime.json) for full machine-readable results.

---

## Implemented Methods (14 Variants)

| Name | Actual Mechanism | Forecast Decision Rule |
|---|---|---|
| `cv`, `ca` | Constant velocity; least-squares acceleration from observed velocities | One path, $K=1$ |
| `target_gru`, `target_map_gru` | Target history without context; target history with static map | Highest-logit path, $K=6$ |
| `equal_gru`, `distance_gru`, `learned_gru` | Matched recurrent encoders with equal, inverse-distance, or learned neighbor weighting | Highest-logit path, $K=6$ |
| `transformer` | Target-history Transformer with recurrent neighbor/gap components | Highest-logit path, $K=6$ |
| `scene_attention` | Prefix temporal pooling, scene Transformer, target-state query attention | Highest-logit path, $K=6$ |
| `tcn_scene` | Causal dilated temporal convolutions (31-state receptive field) + scene attention | Highest-logit path, $K=6$ |
| `graph_attention` | Two layers of graph-attention messages with relative-state edge features | Highest-logit path, $K=6$ |
| `latent_attention` | Eight learned latent bottleneck queries and latent self-attention | Highest-logit path, $K=6$ |
| `conditional_vae` | Learned conditional prior/posterior and 16-D generative latent | Mean of 6 unranked prior samples |
| `trajectory_diffusion` | Residual-path $\epsilon$-diffusion (32 cosine levels) + deterministic DDIM sampling | Mean of 6 unranked samples |

---

## Scope Boundaries & Team Attribution

- **Scope:** Masks withhold otherwise valid offline target annotations while contemporary neighbor annotations remain available. This benchmark does **not** claim SOTA leaderboard scores, physical sensor occlusion recovery, calibrated predictive probabilities, causal neighbor attribution, or closed-loop deployment safety.
- **Team Contributions (Team Vision):** Sriman led WOMD data auditing, causal preprocessing, kinematic/statistical evaluation, bootstrap/Holm inference, runtime auditing, and offline CLI/Colab tooling; Vamsi led neural architecture implementations across all 12 trainable variants, multi-seed and ablation training orchestration, diagnostic visualizations, and literature synthesis, with joint review, interpretation, report authoring, and presentation.
