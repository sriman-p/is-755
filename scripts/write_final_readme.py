#!/usr/bin/env python3
"""Publish an evidence-checked final handoff README after all required fits."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    base=ROOT/'artifacts/final'
    main_fits=json.loads((base/'training_complete.json').read_text())
    ablations=json.loads((base/'ablations/training_complete.json').read_text())
    summary=json.loads((base/'external/summary.json').read_text())
    selection=json.loads((base/'selection_frozen.json').read_text())
    if len(main_fits['fits'])!=36 or len(ablations['fits'])!=15 or len(summary['by_gap'])!=56:
        raise ValueError('All 14 methods, 36 main fits, 15 ablation fits, and four gaps are required')
    primary=summary['primary_paired_contrast']
    chosen=selection['selected_model']
    text=f'''# IS 755 final project

**Interaction-Aware Vehicle Position Reconstruction and Trajectory Forecasting under Missing Observations**

Team Vision: Vamsi and Sriman. This completed final package addresses the available proposal and six visible professor comments. It includes a separate final report, presentation, notebook, trained models, and external evaluation. The additional collapsed comment and unreleased final rubric could not be verified.

## Completed deliverables

- Final academic report: `output/pdf/IS755_Final_Project_Report.pdf` and editable `docs/final_report.md`.
- Saved 18-slide presentation with speaker notes. Its verified artifact reference is in `output/presentation/final_artifact.json`. Export a PowerPoint copy from its viewer if needed. Reusable authoring source and slide data are in `scripts/author_final_presentation.mjs` and `output/presentation/`.
- Executed final notebook: `notebooks/IS755_Final_Project.ipynb`.
- Fourteen methods, 36 main neural fits, 15 retrained ablation fits, validation-selected checkpoints, complete external scores, uncertainty summaries, failure analysis, and measured runtime.
- Offline prediction CLI: `scripts/predict_final.py` with sample output in `output/demo/`.
- Fresh independent method, implementation, protocol, statistics, and final-release reviews in `docs/`.
- Methods and presentation-defense guide: `docs/PROJECT_DEFENSE_GUIDE.md` explains the implemented mechanisms and their claim limits.

The implementation and comparative study are complete. The work makes no claim to a new algorithm, reproduction of a published driving system, official leaderboard score, verified physical-occlusion recovery, calibrated probabilities, or deployment safety. The earlier midterm package remains separate.

## Results and selection

The validation-selected neural architecture was **{chosen}**, chosen among the twelve trainable variants using mean three-seed validation utility. Utility is point-forecast ADE across all four gaps plus gap-end error across the nonzero gaps. Selection was frozen before external predictions. CV and CA remain comparison baselines rather than fitted selection candidates, and may have lower external error.

The prespecified learned-GRU minus distance-GRU endpoint error at the one-second gap was **{primary['difference']:+.6f} m**, with a 95% source-cluster bootstrap interval of **[{primary['ci95'][0]:+.6f}, {primary['ci95'][1]:+.6f}] m**. Negative values favor learned weighting. This comparison retains the original hypothesis even if the result is null or negative. Comparisons across model families are exploratory and include Holm-adjusted approximate centered-bootstrap p values.

Read `artifacts/final/external/summary.json` and `artifacts/final/analysis/statistical_comparisons.json` for the complete results and assumptions. The confidence intervals are unadjusted; the reported p values use the stated multiplicity correction. Inference is conditional on the fitted seeds and detected source groups.

## Methods

| Name | Actual mechanism | Forecast decision rule |
|---|---|---|
| `cv`, `ca` | Constant velocity; least-squares acceleration from observed velocities | One path, K=1 |
| `target_gru`, `target_map_gru` | Target history without context; target history with map | Highest-logit path, K=6 |
| `equal_gru`, `distance_gru`, `learned_gru` | Matched recurrent encoders with different neighbor aggregation | Highest-logit path, K=6 |
| `transformer` | Target-history transformer with recurrent neighbor/gap components | Highest-logit path, K=6 |
| `scene_attention` | Prefix temporal pooling, scene transformer, target-state query attention | Highest-logit path, K=6 |
| `tcn_scene` | Causal dilated temporal convolutions plus scene attention, with a 31-state receptive field | Highest-logit path, K=6 |
| `graph_attention` | Two layers of graph-attention messages with relative-state edge features | Highest-logit path, K=6 |
| `latent_attention` | Eight learned latent bottleneck queries and latent self-attention | Highest-logit path, K=6 |
| `conditional_vae` | Learned conditional prior/posterior and a 16-dimensional generative latent | Mean of six unranked prior samples |
| `trajectory_diffusion` | Residual-path epsilon diffusion with 32 cosine levels and deterministic DDIM sampling | Mean of six unranked samples |

Generative models independently train the same causal scene-reconstructor architecture with different forecast heads; they do not reuse a frozen scene-attention checkpoint. Inference does not read future labels. CVAE posterior learning and diffusion noising use labels only in explicit supervised objectives. The CVAE surrogate averages KL over latent dimensions, raises beta to 0.01 over five epochs, and uses a fixed 10 m residual scale. Diffusion clamps estimated clean residuals to +/-80 m per coordinate. The encoder's original scored forecast heads remain allocated and computed but do not connect to the generative training loss. Runtime tables therefore distinguish allocated and loss-connected parameters.

## Audited data

The retained official WOMD v1.3.1 cache contains 56 files, 18,732 serialized records, and 16.784 GiB, with official MD5 and TFRecord CRC32C verification. Serialized nine-second windows can overlap and do not represent independent scenes.

Final fitting and tuning use new `training_20s` shards 00004-00019, separate from the earlier pilot. Of 1,165 inspected records, two were malformed and excluded. The 1,163 valid records supply 2,251 hash-selected eligible vehicle target instances and 9,004 masked examples. Training uses 7,132 examples from 901 contributing groups; validation uses 1,872 examples from 239 groups.

The reserved official validation shard supplies 286 records, 561 selected target instances, and 2,244 external examples. One detected overlapping window pair shares a cluster, yielding 284 contributing external groups. This partition does not guide fitting, checkpoint selection, architecture selection, or hyperparameter tuning. Necessary preprocessing and provenance inspection are distinct from examining predictive scores.

All four masks for a target and all targets from a source group remain together. The release audit screened 294 earlier pilot/fixture records against 1,449 valid final records and found no exact-ID or moving-trajectory overlap. Negative screening does not prove complete source independence. The manifests record sources, exclusion reasons, grouping rules, object generations, hashes, and remaining limitations.

Each source contributes at most two hash-selected eligible targets. This gives each vehicle in a sparse source more weight than uniform sampling over all eligible vehicles, changing the motion distribution. Main results describe the selected cohort. Separately labeled inverse-inclusion weighting examines eligible-vehicle sensitivity within retained sources. Moving subgroups use speed at index 20, observed under every mask. Future-derived maneuver labels serve only as evaluation heuristics.

## Frozen protocol

The cutoff is fixed at index 40, and forecasts cover indices 41-70. Target histories 20-40, 15-35, 10-30, and 0-20 each contain 21 states for gaps of 0, 0.5, 1, and 2 seconds respectively. Actual timestamps drive integration. Coordinates, neighbor selection, and map selection use the last observed target state. Reconstruction uses only neighbor prefixes available at that time.

All main neural methods use an 18-epoch ceiling, batch size 128, hidden width 48, Adam learning rate 0.001, gradient-norm clipping at 5, two CPU threads, and seeds 0/1/2. Encoders and family-specific objectives differ. Shared epoch budgets do not equalize computation or establish optimal tuning. The equal, distance, and learned GRU controls share the recurrent/decoder architecture and loss, with added active scoring capacity in the learned variant.

Five controls retrain the validation-selected architecture: no neighbors, no maps, 16 neighbors/32 map points, 8 neighbors/64 map points, and 16 neighbors/64 map points. They retain identical targets, labels, groups, and masks. Cropping the wider datasets to 8 neighbors/32 map points reproduces the primary inputs bitwise. If the selected architecture ignores a context input, the corresponding removal or cap change is an expected zero-effect control.

## Setup and reproduction

The executed environment uses Python 3.15, PyTorch 2.15, and NumPy 2.5.4 on a Mac CPU. `pyproject.toml` declares portable dependencies; `requirements-lock.txt` records the executed environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,data]'
python scripts/reproduce_final.py
```

The default orchestrator verifies the delivered checkpoints, configurations and result files and runs the tests. It preserves the delivered experiment; it does not train models, reopen architecture selection or download registered data.

To restore the exact data and repeat all 36 main fits, 15 supplementary fits and separate external evaluation in a fresh output directory, run:

```bash
python scripts/reproduce_final.py --restore-data --train --output artifacts/reproduced_final
```

The restoration step also rebuilds context variants and restores the earlier pilot/fixture sources needed for the development-overlap audit. The existing local raw cache is verified and reused without another download. A new machine needs authorized Google Application Default Credentials and official Waymo access. The source archive excludes registered raw and processed trajectories. Fetchers pin official object generations, sizes, MD5, and SHA-256 and skip valid cached inputs. Fresh results are written separately from `artifacts/final`.

The external scorer checks every frozen main fit, audited dataset hashes, suite completion, checkpoint/configuration/output hashes, and complete target/mask/seed coverage. Secondary comparisons use the frozen validation selection. The scorer rejects changed code, changed training settings, and incomplete result matrices.

## Offline prediction

```bash
python scripts/predict_final.py --data data/processed/womd_final_external.npz --row 2 --output output/demo/prediction
```

This loads the frozen selected checkpoint and produces JSON and a plot without future truth by default. Add `--include-truth` for a labeled diagnostic. Generative inference uses a fixed noise bank derived from example IDs. Predictions remain independent of labels and row order within the tested floating-point tolerance.

## Scope and attribution

The study imposes missing annotations. It does not measure sensor occlusion, tracker latency, collision avoidance, or closed-loop driving. Source dependence, convenience-shard sampling, the complete-label cohort, fixed context caps, and limited optimization restrict its conclusions. Attention weights over contextualized slots describe predictive coefficients rather than causal influence.

The proposal assigns data, baselines, and evaluation to Sriman, and encoders, model training, and related work to Vamsi, with shared cross-review, interpretation, and presentation. No course submission or faculty message was sent.
'''
    (ROOT/'README.md').write_text(text)
    print(ROOT/'README.md')


if __name__=='__main__':main()
