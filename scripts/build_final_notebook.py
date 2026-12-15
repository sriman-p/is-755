#!/usr/bin/env python3
"""Build the final research handover notebook; execute only after all evidence exists.

Default construction does not read external results and labels the notebook as
an unexecuted template. --execute requires the complete36-fit main suite,
15 retrained ablation fits, separate external exports, statistics, and runtime.
Training and single-case inference remain explicitly opt-in inside the notebook.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import time
from zoneinfo import ZoneInfo

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
MODELS = ["cv", "ca", "target_gru", "target_map_gru", "equal_gru", "distance_gru", "learned_gru",
          "transformer", "scene_attention", "tcn_scene", "graph_attention", "latent_attention",
          "conditional_vae", "trajectory_diffusion"]
CASES = ["no_neighbors", "no_maps", "context16_32", "context8_64", "context16_64"]


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def required_artifacts():
    return ["artifacts/final/protocol.json", "artifacts/final/training_complete.json", "artifacts/final/selection_frozen.json",
            "artifacts/final/ablations/training_complete.json", "artifacts/final/external/summary.json",
            "artifacts/final/external/predictions.csv", "artifacts/final/external/runtime.json",
            "artifacts/final/external/example_diagnostic.json",
            "artifacts/final/analysis/statistical_comparisons.json",
            "artifacts/final/analysis/ablation_comparison.json",
            "artifacts/final_data_verification.json", "artifacts/development_overlap_release_gate.json",
            "artifacts/final_cache_verification.json", "data/processed/womd_final_train.manifest.json",
            "data/processed/womd_final_external.manifest.json", "output/figures/final_cohort_eda.png",
            "output/figures/final_comparison.png", "output/figures/final_example.png",
            "output/figures/final_training_curves.png"]


def require_completed_evidence():
    missing = [name for name in required_artifacts() if not (ROOT/name).is_file()]
    if missing:
        raise RuntimeError("Final notebook execution awaits completed evidence: " + ", ".join(missing))
    proof = json.loads((ROOT/"artifacts/final/training_complete.json").read_text())
    expected = {(model, seed) for model in MODELS if model not in ("cv", "ca") for seed in (0,1,2)}
    if len(proof.get("fits",[])) != 36 or {(row["model"],row["seed"]) for row in proof["fits"]} != expected:
        raise ValueError("The completed36-fit main proof is required")
    ablations = json.loads((ROOT/"artifacts/final/ablations/training_complete.json").read_text())
    if len(ablations.get("fits",[])) != 15 or {(row["case"],row["seed"]) for row in ablations["fits"]} != {(case,seed) for case in CASES for seed in (0,1,2)}:
        raise ValueError("All15actual retrained ablation fits are required")
    summary = json.loads((ROOT/"artifacts/final/external/summary.json").read_text())
    if len(summary.get("runs",[])) != 36 or len(summary.get("by_gap",[])) != 56 or {(row["model"],row["gap_seconds"]) for row in summary.get("by_gap",[])} != {(model,gap) for model in MODELS for gap in (0,.5,1,2)}:
        raise ValueError("Separate complete14-method external evaluation is required")
    selection=json.loads((ROOT/"artifacts/final/selection_frozen.json").read_text())
    if selection.get("external_scores_opened") is not False or selection.get("selection_rule") != "minimum mean validation score across three seeds":
        raise ValueError("Architecture selection must have been frozen before external scoring")
    runtime=json.loads((ROOT/"artifacts/final/external/runtime.json").read_text())
    if {row["model"] for row in runtime.get("methods",[])} != set(MODELS):
        raise ValueError("A completed matched-hardware runtime audit of all14methods is required")


def build_notebook():
    nb=nbf.v4.new_notebook()
    def md(source):nb.cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(source).strip()))
    def code(source):nb.cells.append(nbf.v4.new_code_cell(textwrap.dedent(source).strip()))

    md(r"""
    # Interaction-Aware Vehicle Position Reconstruction and Trajectory Forecasting under Missing Observations

    **IS 755 Advanced Artificial Intelligence · Team Vision · Vamsi and Sriman**

    This research handover explains the task, audited data, fourteen implemented methods, recorded fitting, external evaluation, and five retrained context ablations. Numerical tables read saved experiment exports. Execution is gated on all **36 main neural fits and 15 ablation fits**; no missing run is treated as completed. Constant velocity and constant acceleration require no fitting.

    The contribution is a reproducible course-scale comparison of established compact mechanisms. It is not a new forecasting algorithm, an exact reproduction of a named published driving system, or an official WOMD leaderboard result.

    **Reading order:** research question and related work → frozen data/information boundaries → methods/objectives → recorded results/statistics → ablations/runtime → optional reproduction and checkpoint demo → limitations, references, and responsibilities.
    """)
    code("""
    from pathlib import Path
    import sys, json, hashlib
    from datetime import datetime
    from zoneinfo import ZoneInfo
    import numpy as np
    import pandas as pd
    import torch
    from IPython.display import display, Markdown, Image

    ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'src/is755_motion').is_dir())
    sys.path.insert(0, str(ROOT/'src'))
    sys.path.insert(0, str(ROOT/'scripts'))
    FINAL = ROOT/'artifacts/final'
    def read_json(path): return json.loads(Path(path).read_text())
    def file_sha(path):
        with Path(path).open('rb') as stream: return hashlib.file_digest(stream, 'sha256').hexdigest()
    from run_final_experiments import MAIN_MODELS, KINEMATIC, verify_completed_run, current_code_hashes
    from predict_final import LABELS
    protocol = read_json(FINAL/'protocol.json')
    main_proof = read_json(FINAL/'training_complete.json')
    ablation_proof = read_json(FINAL/'ablations/training_complete.json')
    selection = read_json(FINAL/'selection_frozen.json')
    cases = ['no_neighbors','no_maps','context16_32','context8_64','context16_64']
    assert len(main_proof['fits']) == 36
    assert {(r['model'],r['seed']) for r in main_proof['fits']} == {(m,s) for m in MAIN_MODELS if m not in KINEMATIC for s in (0,1,2)}
    assert len(ablation_proof['fits']) == 15
    assert {(r['case'],r['seed']) for r in ablation_proof['fits']} == {(c,s) for c in cases for s in (0,1,2)}
    assert selection['external_scores_opened'] is False
    assert selection['selection_rule'] == 'minimum mean validation score across three seeds'
    assert protocol['external_scores_opened'] is False and list(MAIN_MODELS) == protocol['models']
    pd.set_option('display.max_rows', 100)
    pd.set_option('display.max_columns', 12)
    pd.set_option('display.max_colwidth', 90)
    print('Executed locally:', datetime.now(ZoneInfo('America/New_York')).isoformat())
    print('Python', sys.version.split()[0], '| PyTorch', torch.__version__, '| NumPy', np.__version__)
    print('Evidence gate: 36 main fits and 15 retrained ablation fits exist; architecture selection was frozen before external scoring.')
    """)

    md(r"""
    ## 1. Significance, background, and research questions

    A previously tracked road vehicle can become temporarily unobserved. Extrapolating its last velocity can miss braking or turning. Other agents' motion and lane geometry may help, but proximity can also bring irrelevant information. The project reconstructs **missing target positions** as neighbor annotations arrive, then forecasts the next three seconds after a shared cutoff. Heading is held at its last observation; this is not complete vehicle-state recovery or unknown-object discovery.

    **Primary question:** does learned time-dependent neighbor weighting improve the endpoint position estimate after a one-second target gap relative to matched distance weighting? The prespecified effect is learned-GRU minus distance-GRU error; negative values favor learned weighting.

    **Exploratory questions:** how do compact temporal convolution, graph message passing, latent attention, and conditional generation compare with physical and recurrent controls? Do observed moving targets, sparse neighborhoods, within-source target weights, and retrained context changes alter the conclusions? What computational cost accompanies any measured difference?

    **Related work.** WOMD supplies interactive annotated motion and road context (Ettinger et al., 2021). Learned social relevance is established by Social Attention (Vemula et al., 2018); AgentFormer (Yuan et al., 2021), Scene Informer (Lange et al., 2024), and Wayformer (Nayakanti et al., 2022) motivate attention-based scene fusion. Krueger et al. (2022) and Liao et al. (2024) precede this project in environmental completion or missing-observation reconstruction. TCN, GAT, Perceiver, CVAE, DDPM, and DDIM papers motivate distinct mechanisms rather than guaranteeing their performance here. Full linked references appear below.

    The target gaps are **imposed annotation masks**. Annotation availability is not proof of physical visibility, sensor occlusion, or causal online detection. These distinctions remain part of the scientific conclusion.

    ## 2. Frozen task, acquisition, and information boundaries

    All ranges are inclusive and zero-based. Actual timestamps, not a hard-coded interval, drive physical integration.

    | Nominal target gap | Twenty-one observed states | Hidden target states | Common future labels |
    |---|---|---|---|
    | 0 s | 20–40 | None | 41–70 |
    | 0.5 s | 15–35 | 36–40 | 41–70 |
    | 1 s | 10–30 | 31–40 | 41–70 |
    | 2 s | 0–20 | 21–40 | 41–70 |

    A longer gap shifts the observed-history content as well as its age. Comparisons between methods use the same target/mask pairs; cross-gap changes are not a pure one-factor intervention.

    Eligible targets are non-recording vehicles with valid labels through indices 0–70. At most two targets per source are selected by a fixed ID hash, without future-motion ranking. A common observed index-20 speed defines the moving subgroup under every gap. Inverse-inclusion weights are `eligible_count / selected_count` within each retained source.

    Coordinates, nearest lane points, and candidate neighbor IDs use the last observed target state. IDs remain fixed during the gap; currently missing neighbors are masked. Primary inputs retain eight nearest candidates within 50 m and 32 lane-centerline/tangent points. At reconstruction step *t*, only target history, static map, neighbor prefixes through *t*, and earlier estimates enter. No neighbor state after 40 enters forecasting, and no hidden target teacher forcing is allowed.

    Official data is cached locally with generation identifiers, SHA-256, remote MD5, and TFRecord CRC32C checks. Credentials stay outside the repository. The source archive excludes licensed trajectories; [data access and exact fetch/preparation commands](../docs/data_access.md) recreate inputs with the user's approved access. The public fixtures and inspected four-shard pilot remain development evidence, separate from final fitting and external scoring.
    """)
    code("""
    fit_path = ROOT/'data/processed/womd_final_train.npz'
    external_path = ROOT/'data/processed/womd_final_external.npz'
    fit_manifest = read_json(fit_path.with_suffix('.manifest.json'))
    external_manifest = read_json(external_path.with_suffix('.manifest.json'))
    verification = read_json(ROOT/'artifacts/final_data_verification.json')
    gate = read_json(ROOT/'artifacts/development_overlap_release_gate.json')
    cache = read_json(ROOT/'artifacts/final_cache_verification.json')
    assert gate['release_status'] == 'cleared' and not gate['matched_final_records_requiring_quarantine']
    assert verification['development_overlap_release_gate']['status'] == 'cleared'
    approved = {Path(x['path']).name:x['sha256'] for x in verification['datasets']}
    assert len(approved) == 8 and verification['fit_tune_external_groups_disjoint']
    assert all(approved[Path(x['path']).name]==x['sha256'] for x in gate['frozen_final_dataset_hashes'])
    records=[]
    for split, manifest in [('train',fit_manifest),('val',fit_manifest),('test',external_manifest)]:
        records.append({'partition':split,'original_valid_records':manifest['source_records_by_split'][split],
                        'contributing_groups':manifest['groups_by_split'][split],
                        'selected_targets':manifest['targets_by_split'][split],
                        'target_mask_examples':manifest['examples_by_split'][split]})
    assert [r['target_mask_examples'] for r in records] == [7132,1872,2244]
    display(pd.DataFrame(records))
    display(pd.DataFrame(verification['datasets'])[['path','bytes','sha256']])
    checked_datasets=0
    for item in verification['datasets']:
        candidate=ROOT/item['path']
        if candidate.exists():
            assert file_sha(candidate)==item['sha256']
            checked_datasets+=1
    print('Audited prepared datasets: 8; locally present SHA-256 files verified now:',checked_datasets)
    print(f"Cached official files: {cache['files']}; serialized records: {cache['records']:,}; size: {cache['gib']:.3f} GiB.")
    print('Serialized windows and seed repetitions are not additional independent driving segments.')
    print('Development release gate:',gate['development_valid_records'],'development records versus',gate['final_valid_records'],'final records; no accepted cross-development match.')
    if fit_path.exists() and external_path.exists():
        assert file_sha(fit_path)==approved[fit_path.name] and file_sha(external_path)==approved[external_path.name]
        with np.load(fit_path) as fit, np.load(external_path) as ext:
            groups=[set(fit['group_ids'][fit['split']==s]) for s in ['train','val']]+[set(ext['group_ids'])]
            assert all(groups[i].isdisjoint(groups[j]) for i in range(3) for j in range(i+1,3))
            for arrays,manifest in [(fit,fit_manifest),(ext,external_manifest)]:
                assert (arrays['target_valid'].sum(1)==21).all() and arrays['target_valid'][:,20].all()
                assert not arrays['target'][~arrays['target_valid']].any()
                assert not arrays['neighbors'][~arrays['neighbors_valid']].any()
                assert np.isclose(arrays['sample_weight'][arrays['gap_steps']==10].sum(),manifest['all_eligible_targets'])
        print('Fresh array checks: hashes, disjoint groups, 21 observed states, hidden-input zeros, and inclusion weights pass.')
    else:
        print('Licensed prepared arrays are absent from this copy. Saved manifests/audits remain readable; fetch and prepare sources for fresh array checks.')
    display(Image(filename=str(ROOT/'output/figures/final_cohort_eda.png')))
    """)

    md(r"""
    **Dependence and selection limits.** Two malformed final fitting records are excluded as whole records rather than silently realigned. A shared-trajectory audit groups one overlapping pair inside the external cohort. A separate gate screens all 294 valid pilot/fixture records against all 1,449 valid final records. No exact-ID or accepted moving-trajectory overlap with development is detected. Negative screening is not proof of independence: changed IDs/origins, sparse or static scenes, label revisions, and sampling can conceal dependence.

    A target count refers to a `(scenario ID, track ID)` unit. Overlapping windows can describe the same physical vehicle, so these are not guaranteed counts of unique road users or trips. Linked windows stay in one resampling group; four masks and three fitted seeds do not multiply independent sample size.

    The external set is excluded from model fitting and model selection; preprocessing/provenance necessarily inspect its annotations. Initial first-record counts/duration metadata was inspected before the pilot, without external forecast errors. “Unseen” therefore means out of fitting/model selection, not that raw arrays were never inspected.

    The two-per-source cap favors sparse scenes. Index-20 moving fractions among all eligible versus selected vehicles differ; weighted metrics address only that within-source subsampling. They do not correct convenience-shard choice, the continuous-validity cohort, or unknown source dependence.

    ## 3. Fourteen methods and what actually changes

    | Code name | Implemented mechanism | Interpretation |
    |---|---|---|
    | `cv` | Last visible velocity with actual elapsed timestamps | One deterministic path; no fitted parameters |
    | `ca` | Unclipped least-squares velocity/time slope over the last five visible states | Stronger physical control; one path |
    | `target_gru` | Target-history GRU without neighbor or map context | Tests history alone |
    | `target_map_gru` | Target history plus static lane context | Tests map context without social input |
    | `equal_gru` | Available-neighbor GRU summaries with normalized equal weights | Matched weighting control |
    | `distance_gru` | Same modules with normalized `1/(1+distance)` | Primary fixed-weight comparator |
    | `learned_gru` | Same modules with learned target/neighbor/relative-state scores | Primary dynamic-weighting mechanism |
    | `transformer` | Causal target-history Transformer plus retained GRU components | Explicitly a hybrid, not an all-attention system |
    | `scene_attention` | Prefix temporal pooling, per-step scene Transformer and target-state query | Compact attention comparator; broader change than weighting |
    | `tcn_scene` | Causal depthwise/pointwise temporal convolutions with dilations 1,2,4,8 and a 31-state receptive field; scene fusion | Genuine compact temporal-convolution family |
    | `graph_attention` | Two directed four-head message-passing layers with relative position/velocity edge bias and values | Neighbor-to-neighbor messages affect the target readout |
    | `latent_attention` | Eight learned latent queries, input cross-attention, one latent Transformer block, target-query readout | Perceiver-style bottleneck adaptation |
    | `conditional_vae` | Shared causal scene reconstruction; learned conditional Gaussian prior and supervised posterior; 16-dimensional latent | Prior-sampled forecasts at inference; six unranked samples |
    | `trajectory_diffusion` | Shared causal scene reconstruction; conditional MLP noise predictor over a normalized 60-dimensional residual path | Cosine noise schedule; full 32-step deterministic DDIM sampling |

    These are compact implementations of established mechanisms, not reproductions of AgentFormer, Scene Informer, Wayformer, GAT, Perceiver, MID, or MotionDiffuser. Shared hidden width and epoch budgets do not equalize parameter capacity, objective scale, or compute.

    ### Dynamic weighting and causal rollout

    In the **matched GRU comparison**, the previous target state is h_i(t-1), the causal neighbor prefix is h_j(t), and relative position/velocity is delta_s_ij(t):

    ```text
    e_ij(t) = MLP([h_i(t-1), h_j(t), delta_s_ij(t)])
    alpha_ij(t) = exp(e_ij(t)) / sum_available_neighbors exp(e_ik(t))
    context_i(t) = sum_available_neighbors alpha_ij(t) * learned_value_j(t)
    ```

    Missing candidates have zero weight; no available neighbor gives zero context. Scores change as observations and the previous estimated state change. The scene-attention family has a different contextualized-token computation; the GRU equation is not its full architecture.

    Learned acceleration propagates missing positions with actual time intervals:

    ```text
    p_hat(t) = p_hat(t-1) + v_hat(t-1) * dt + 0.5 * a_hat(t) * dt^2
    v_hat(t) = v_hat(t-1) + a_hat(t) * dt
    ```

    Six-mode forecast heads then predict indices 41–70 without future agent input. Attention weights describe predictive coefficients over mixed representations, not causal influence.
    """)
    code("""
    completed=[]
    for name in MAIN_MODELS:
        if name in KINEMATIC: continue
        for seed in (0,1,2):
            done,config=verify_completed_run(FINAL/'runs'/f'{name}_seed{seed}_none')
            assert config['code_sha256']==current_code_hashes()==protocol['code_sha256']
            assert config['epochs']==18 and config['batch_size']==128 and config['hidden']==48
            assert config['learning_rate']==0.001 and config['device']=='cpu' and config['threads']==2
            completed.append(done)
    assert len(completed)==36
    model_rows=[]
    for name in MAIN_MODELS:
        fitted=[row for row in completed if row['model']==name]
        model_rows.append({'model':name,'label':LABELS[name],'completed_fits':len(fitted),
                           'K_paths':1 if name in KINEMATIC else 6,
                           'allocated_parameters':fitted[0]['parameters_allocated'] if fitted else 0,
                           'selected_epochs':[row['selected_epoch'] for row in fitted],
                           'mean_validation_score':np.mean([row['validation_score'] for row in fitted]) if fitted else np.nan})
    display(pd.DataFrame(model_rows))
    print('Fixed budget: 18 epochs, batch size 128, hidden width 48, Adam 1e-3, gradient clipping 5, CPU 2 threads per fit; training seeds 0/1/2.')
    print('Validation-selected architecture:',selection['selected_model'])
    print('Rule:',selection['selection_rule'],'| mean validation utility:',selection['mean_validation_score'])
    print('Checkpoint utility = mean future pointADE over four masks + mean gap-end error over nonzero masks.')
    objective_rows=[]
    for done in completed:
        if done['model'] not in ['conditional_vae','trajectory_diffusion']: continue
        history=pd.read_csv(FINAL/'runs'/f"{done['model']}_seed{done['seed']}_none"/'training.csv')
        chosen=history[history.epoch==done['selected_epoch']].iloc[0]
        item={'model':done['model'],'seed':done['seed'],'selected_epoch':done['selected_epoch']}
        item.update({key:chosen.get(key,np.nan) for key in ['future_normalized_mse','kl_per_dimension','beta','epsilon_mse','gap_mse']})
        objective_rows.append(item)
    display(Markdown('**Generative training-objective components at the validation-selected epoch** (different reductions/units; not cross-family quality scores).'))
    display(pd.DataFrame(objective_rows).round(6))
    print('Finite KL, low noise-prediction loss, or sample diversity alone does not establish calibrated or useful uncertainty.')
    """)

    md(r"""
    ### Actual generative objectives and sampler

    **Ranked neural heads.** The supervised objective is `winning-mode future squared-position error + 0.1 * mode cross-entropy + gap squared-position error`. The future mode minimizes time-mean squared Euclidean error during training; this label-based winner never selects a forecast at inference. The gap term averages valid hidden positions. These objectives and units differ from the generative surrogates, so raw training-loss values are not comparable across families; checkpoint selection uses the common validation error utility.

    Both generative heads use a fixed 10 m scale for residual future positions relative to their causal reconstructor's velocity continuation. They share the scene-attention reconstruction path, so differences compare forecast-head families and objectives rather than isolated encoders.

    **Conditional VAE.** The implementation uses a **learned conditional diagonal-Gaussian prior** `p(z|c)`, posterior `q(z|c,r)` used only by the supervised training objective, and 16 latent dimensions. The loss is normalized residual MSE + beta(epoch) times mean per-latent KL + gap-position squared error in m², with `beta(epoch) = 0.01 * min(epoch/5, 1)`. The reductions and auxiliary gap loss make this a beta-CVAE surrogate, not an exact unmodified calibrated ELBO. Ordinary inference samples only the prior. Inspect `ConditionalVAE.training_objective` in [generative.py](../src/is755_motion/generative.py); the earlier scope review lists alternatives, while the implemented source defines this experiment.

    **Trajectory diffusion.** Supervised training chooses one of 32 cosine noising levels and minimizes conditional epsilon-prediction MSE plus gap-position MSE. Evaluation starts from six independent fixed Gaussian noise draws, executes every reverse step using **DDIM with eta=0**, and clips reconstructed normalized residual coordinates to [-8,8] as a fixed numerical guard (±80 m before adding the causal baseline). This is not the stochastic DDPM posterior sampler. See `TrajectoryDiffusion.training_objective` and `TrajectoryDiffusion.forward` in [generative.py](../src/is755_motion/generative.py), and [the implementation review](../docs/advanced_implementation_review.md). The terminal cumulative signal factor is checked below 0.001 by the mechanism tests.

    The deterministic per-example sample bank hashes model, fitted seed, scenario, target and gap. It is invariant to evaluation order/batching and is not redrawn until a favorable forecast appears.

    ## 4. Evaluation rules and actual external measurements

    - **Gap mean/end error:** position error during the withheld target interval. These metrics are undefined at a zero gap, not zero.
    - **Point ADE/FDE:** highest-logit complete path for ranked heads and kinematic controls; **mean of six unranked samples** for CVAE/diffusion.
    - **Selected ADE/FDE:** for generative methods the fixed first sample, explicitly unranked, never a “highest-probability” forecast.
    - **minADE@K / minFDE@K:** complete-path oracle minima; learned methods use K=6, CV/CA K=1. The ADE and FDE minima can choose different paths. Oracle selection is not an available decision policy.
    - **Discrete whole-path energy score:** distances use the flattened 30-step trajectory norm divided by √30, with categorical forecast masses for ranked heads or uniform masses for unranked samples. It is a proper score for the declared finite discrete forecast; it does not establish calibrated uncertainty or a calibrated continuous likelihood. Diversity alone does not establish uncertainty quality.

    Different point-decision rules and training objectives are declared parts of this pragmatic family comparison. They prevent a clean encoder-only or weighting-only attribution for a broader score difference.
    """)
    code("""
    summary=read_json(FINAL/'external/summary.json')
    assert len(summary['runs'])==36
    assert {(r['model'],r['gap_seconds']) for r in summary['by_gap']}=={(m,g) for m in MAIN_MODELS for g in (0,.5,1,2)}
    assert summary['fit_data_sha256']==approved[fit_path.name] and summary['external_data_sha256']==approved[external_path.name]
    by_gap=pd.DataFrame(summary['by_gap'])
    by_seed=pd.DataFrame(summary['by_seed_gap'])
    predictions=pd.read_csv(FINAL/'external/predictions.csv',dtype={'scenario_id':str,'target_id':str,'group_id':str})
    assert len(predictions)==2244*(2+12*3) and set(predictions.model)==set(MAIN_MODELS)
    assert not predictions.duplicated(['model','seed','row_index']).any()
    expected_jobs={(m,s) for m in MAIN_MODELS for s in ([0] if m in KINEMATIC else [0,1,2])}
    assert set(predictions.groupby(['model','seed']).size().index)==expected_jobs
    assert (predictions.groupby(['model','seed']).size()==2244).all()
    metric_fields=['gap_end_error','ade_point','fde_point','minade6','minfde6','energy_score']
    recomputed=predictions[predictions.gap_seconds==1].groupby(['model','seed'])[metric_fields].mean().sort_index()
    reported=by_seed[by_seed.gap_seconds==1].set_index(['model','seed'])[metric_fields].sort_index()
    assert recomputed.index.equals(reported.index)
    np.testing.assert_allclose(recomputed.to_numpy(),reported.to_numpy(),rtol=1e-10,atol=1e-10)
    print('Per-example audit:',len(predictions),'external rows; 38 complete method/seed jobs; one-second means independently reproduce summary exports.')
    at1=by_gap[by_gap.gap_seconds==1].set_index('model').reindex(MAIN_MODELS)
    seed_sd=by_seed[by_seed.gap_seconds==1].groupby('model')['ade_point'].std()
    table=at1[['examples','source_groups','seed_count','gap_mean_error','gap_end_error','ade_point','fde_point','minade6','minfde6','energy_score']].copy()
    table.insert(3,'K',[1 if m in KINEMATIC else 6 for m in table.index])
    table['seedSD_pointADE']=seed_sd
    display(Markdown('**One-second external gap: fixed method order, errors in metres, lower is better.**'))
    display(table.round(4))
    print('NaN seed SD for physical controls means no fitted-seed repetition; learned-method SD describes three fitted runs, not a confidence interval.')
    print('At this gap every method evaluates 561 selected target units in 284 detected source groups.')
    display(Markdown('**Point ADE across all four gaps** (the observed-history window also changes with gap).'))
    display(by_gap.pivot(index='model',columns='gap_seconds',values='ade_point').reindex(MAIN_MODELS).round(4))
    """)

    md(r"""
    ## 5. Motion, neighborhood, and weighting sensitivity

    Moving membership is fixed by the observed speed at index 20. The density split is an operational count of **retained available neighbor slots at cutoff**: sparse means fewer than four; crowded means at least four. It is not a ground-truth physical interaction label. Counts are target/mask units and groups, not seed copies.

    Inverse-inclusion weighting estimates sensitivity to uniformly weighting eligible vehicles within the retained sources. It cannot recover missing-label vehicles, a representative shard sample, or independent driving events. Future-derived braking/turning heuristic labels are post-hoc descriptive diagnostics only and never choose inputs or model branches.
    """)
    code("""
    moving=pd.DataFrame(summary['by_moving'])
    density=pd.DataFrame(summary['by_density'])
    display(Markdown('**Stable observed-state moving breakdown at the one-second gap**'))
    display(moving[moving.gap_seconds==1][['model','moving_at_index20','examples','source_groups','gap_end_error','ade_point']].round(4))
    display(Markdown('**Retained-context sparse/crowded breakdown**'))
    display(density[density.gap_seconds==1][['model','density','examples','source_groups','gap_end_error','ade_point']].round(4))
    weighted=pd.DataFrame(summary['vehicle_weighted_by_gap'])
    sens=at1[['ade_point','gap_end_error']].rename(columns={'ade_point':'selected_pointADE','gap_end_error':'selected_gapend'})
    sens=sens.join(weighted[weighted.gap_seconds==1].set_index('model')[['ade_point','gap_end_error']].rename(columns={'ade_point':'vehicle_weighted_pointADE','gap_end_error':'vehicle_weighted_gapend'}))
    sens['weighted_minus_selected_ADE']=sens.vehicle_weighted_pointADE-sens.selected_pointADE
    display(Markdown('**Within-source inverse-inclusion sensitivity**'))
    display(sens.round(4))
    """)

    md(r"""
    ## 6. Primary comparison and exploratory statistical family

    The original primary contrast is learned-GRU minus distance-GRU **one-second gap-end error**, averaging matching fitted-seed errors within targets and resampling whole source groups. It retains the frozen **2,000-draw** percentile interval and RNG seed 2026.

    The exploratory family contains all **12 neural-minus-CV one-second point-ADE contrasts**, with 20,000 paired source-cluster draws, nominal marginal 95% intervals, centered-null approximate two-sided bootstrap p-values, and Holm stepdown across twelve comparisons. The target-count denominator varies when source groups are resampled; this estimates a selected-target mean difference rather than an unweighted mean of group means.

    Holm adjusts the approximate p-values, not the displayed marginal intervals. These are conditional, asymptotic analyses of the three fitted/sampling seeds and detected groups, not exact randomization tests, fully retrained-population uncertainty, or proof of WOMD-wide superiority. A missing interval/p-value for a degenerate contrast is not replaced by an invented number. See [statistical procedure review](../docs/final_statistics_review.md) and [implementation](../scripts/final_statistics.py).
    """)
    code("""
    statistics=read_json(FINAL/'analysis/statistical_comparisons.json')
    primary=statistics['primary_preserved']
    saved=summary['primary_paired_contrast']
    assert np.isclose(primary['difference'],saved['difference']) and np.allclose(primary['ci95'],saved['ci95'])
    lo,hi=primary['ci95']
    direction='favors learned weighting' if hi<0 else 'favors distance weighting' if lo>0 else 'does not resolve a directional advantage'
    display(Markdown(f"**Primary effect:** learned minus distance = **{primary['difference']:+.4f} m**, 95% source-group interval **[{lo:+.4f}, {hi:+.4f}] m**. The interval {direction} on this external selected cohort, conditional on the fitted seeds."))
    display(pd.DataFrame([primary]))
    family=pd.DataFrame(statistics['exploratory_family'])
    assert set(family.model)==set(MAIN_MODELS)-set(KINEMATIC) and len(family)==12
    columns=['model','baseline','metric','difference_m','ci95','approximate_centered_bootstrap_p','holm_adjusted_approximate_p','source_groups','target_pairs','seed_count','inference_status']
    display(family[[c for c in columns if c in family.columns]].round(6))
    print(statistics['procedure'])
    print('Other subgroup, maneuver and ablation tables are descriptive; do not treat every cell as a separate confirmed discovery.')
    """)

    md(r"""
    ## 7. Five actually retrained context ablations

    One architecture is chosen **only by the minimum mean internal-validation utility across three seeds**, before opening external errors. Its five controls are: no neighbors; no maps; 16 neighbors/32 map points; 8 neighbors/64 map points; and 16 neighbors/64 map points. All are independently retrained for three seeds under the same 18-epoch budget. This is **15 additional fits**, not inference-time deletion presented as retraining.

    The larger-context tensors preserve the source/target/mask cohort and all labels. Cropping the 16/64 tensors to 8/32 matches every primary array bit for bit. Removal changes both fitting and evaluation context. Broader context can add information or noise; no favorable direction is assumed. These ablations are exploratory mechanism/context sensitivity, with no external-driven reselection.
    """)
    code("""
    ablation_table=read_json(FINAL/'analysis/ablation_comparison.json')
    assert ablation_table['selection'].get('model',ablation_table['selection'].get('selected_model'))==selection['selected_model']
    verified_ablations=[]
    for case in cases:
        removal=case if case in ['no_neighbors','no_maps'] else 'none'
        for seed in (0,1,2):
            done,config=verify_completed_run(FINAL/'ablations'/case/'runs'/f"{selection['selected_model']}_seed{seed}_{removal}")
            assert done['model']==selection['selected_model'] and config['epochs']==18
            assert config['code_sha256']==protocol['code_sha256']
            prefix='womd_final' if removal!='none' else 'womd_final_'+case
            assert config['data_sha256']==approved[prefix+'_train.npz']
            assert config['batch_size']==128 and config['hidden']==48 and config['learning_rate']==0.001
            verified_ablations.append(done)
    assert len(verified_ablations)==15
    ablation_rows=pd.DataFrame(ablation_table['rows'])
    cols=['name','model','neighbor_cap','map_point_cap','seed_count','pointADE1','gapend1','minADE6_1','comparison_kind']
    assert set(cols)<=set(ablation_rows.columns), 'Incomplete ablation comparison export'
    retrained=ablation_rows[ablation_rows.comparison_kind=='retrained']
    assert len(retrained)==5 and (retrained.seed_count==3).all()
    display(ablation_rows[cols].round(4))
    print('Verified all 15 retrained ablation checkpoints and saved output seals. Selected architecture:',selection['selected_model'])
    """)

    md(r"""
    ## 8. Recorded diagnostics and learning curves

    The comparison figure uses the frozen method order. Its error bars are fitted-seed standard deviations, not confidence intervals. The example figure uses a largest-CV-error case and a metadata-selected moving case, chosen independently of learned improvement; two examples cannot establish population performance. Training curves display all 36 main fits and each validation-selected checkpoint. Attention over contextualized tokens does not identify causal influence.
    """)
    code("""
    for name in ['final_comparison.png','final_example.png','final_training_curves.png']:
        path=ROOT/'output/figures'/name
        assert path.exists(), f'Missing completed diagnostic: {name}'
        display(Image(filename=str(path)))
    diagnostic=read_json(FINAL/'external/example_diagnostic.json')
    print('Example architecture selection:',diagnostic['architecture_selection'])
    print('Illustrations are replayed frozen checkpoints, not separately fitted demonstrations.')
    """)

    md(r"""
    ## 9. Parameters, runtime, and resource fairness

    The audit times an identical 64-example validation microbatch, using seed-0 checkpoints, three warmups, and ten inference-mode repeats after concurrent final training has stopped. Timings include causal encoding, reconstruction, all declared forecast paths (K=1 for physical controls and K=6 for neural methods), and the diffusion reverse chain where applicable; they exclude disk input and preprocessing.

    **Amortized batch throughput is not single-target online latency.** The active-parameter audit uses `grad is None` under the actual declared objective; a zero-valued gradient remains connected. One batch cannot prove reachability on every example. Some matched GRU controls allocate unused interaction parameters, and generative encoders retain ranked-head parameters unused by their objective. These allocated/connected differences matter when interpreting “same width” or “same budget.”
    """)
    code("""
    runtime=read_json(FINAL/'external/runtime.json')
    assert {r['model'] for r in runtime['methods']}==set(MAIN_MODELS)
    print(json.dumps(runtime['hardware'],indent=2))
    print(runtime['protocol'])
    timing=pd.DataFrame(runtime['methods']).set_index('model').reindex(MAIN_MODELS)
    display(timing[['parameters_allocated','parameters_connected_to_training_objective',
                    'batch_size','warmup_calls','timed_calls','batch_ms_median','amortized_ms_per_example']].round(4))
    print(runtime['latency_note'])
    print(runtime['inactive_head_note'])
    """)

    md(r"""
    ## 10. Optional reproduction — no automatic retraining

    Install the project and development dependencies in a virtual environment. For a fresh source-archive checkout, use the supported restoration entrypoint with approved data access:

    ```bash
    python -m pip install -e '.[dev]'
    python -m pip install google-auth requests google-crc32c nbclient ipykernel
    python scripts/reproduce_final.py --restore-data
    ```

    This restores missing exact final sources, earlier pilot sources and public fixtures, rebuilds absent primary and context-variant arrays, then runs the development-overlap/data audits, verifies delivered fits, and runs tests in the required order. Matching cached sources are verified and reused. It does **not** retrain by default. See [data access](../docs/data_access.md) and the final README for authorization/setup details. The saved completion/configuration/checkpoint hashes are the record of this run; exact numerical reruns can vary with software and hardware, so retain the supplied environment lock and immutable source/data identifiers.

    Full fitting is a separate explicit option, matching the final README:

    ```bash
    python scripts/reproduce_final.py --restore-data --train --output artifacts/reproduced_final
    ```

    The opt-in cell below uses this entrypoint and a **separate destination**, preserving `artifacts/final`. It runs 36 main fits plus 15 ablations and their sealed evaluation. Matching completed fits can resume under the script's fingerprint checks. A reproduction after results are known is not a new untouched confirmatory experiment.
    """)
    code("""
    RUN_TRAINING=False
    reproduced=ROOT/'artifacts/reproduced_final'
    restore_command=[sys.executable,str(ROOT/'scripts/reproduce_final.py'),'--restore-data']
    training_command=restore_command+['--train','--output',str(reproduced)]
    if RUN_TRAINING:
        import subprocess
        subprocess.run(training_command,cwd=ROOT,check=True)
    else:
        print('RUN_TRAINING=False: saved results only; no model was retrained by executing this notebook.')
        print('Restore/verify command (not executed by this cell):',' '.join(restore_command))
        print('Optional full-training command (not executed by this cell):',' '.join(training_command))
    """)

    md(r"""
    ## 11. Optional frozen-checkpoint command-line demo

    [predict_final.py](../scripts/predict_final.py) safely verifies a completed checkpoint, selects the validation-frozen architecture by default, applies the same per-example sampling hash, and exports one trajectory JSON plus a PNG. It performs no fitting or full-dataset scoring. The row below is fixed in advance; change it to inspect another case rather than searching until a favorable illustration appears. Add `--include-truth` only for a clearly labeled diagnostic after external evaluation has opened.
    """)
    code("""
    RUN_DEMO=False
    demo_command=[sys.executable,str(ROOT/'scripts/predict_final.py'),'--data',str(external_path),
                  '--row','0','--seed','0','--output',str(ROOT/'output/demo/notebook_prediction')]
    if RUN_DEMO:
        import subprocess
        subprocess.run(demo_command,cwd=ROOT,check=True)
        bundle=read_json(ROOT/'output/demo/notebook_prediction.json')
        print('Model:',bundle['model'],'| sample seed:',bundle['sample_seed'])
        display(Image(filename=str(ROOT/'output/demo/notebook_prediction.png')))
    else:
        print('RUN_DEMO=False: optional single-case command only:')
        print(' '.join(demo_command))
    """)

    md(r"""
    ## 12. Interpretation, professor-feedback traceability, and handover

    The original weighting question is answered by its preserved paired endpoint estimate and interval above. Broader model-family results, motion/density tables, inverse-inclusion sensitivity, runtime, and context retraining are exploratory. Negative results remain part of the comparison. A conditional source-cluster interval is not proof of general performance across all driving events; mean generative paths can also be physically implausible even when coordinate error is small.

    | Visible professor feedback | Concrete response and evidence |
    |---|---|
    | More reflective title | Position reconstruction, future forecasting, and missing observations are explicit |
    | Better references | Coherent related-work discussion, linked references below, complete bibliography |
    | Why only GRU? | Physical and matched recurrent controls plus genuine attention, TCN, graph, latent-attention, CVAE and diffusion variants |
    | Dataset too small | Fresh final fit/tune sources, separate external window sample, exclusions, hashes, grouping and development-overlap gate |
    | What is dynamic weighting? | Normalized masked score equation, actual inputs/update policy, code and retrained no-neighbor control |
    | Which baselines? | All fourteen code names, exact K, seeds, budget, metrics and completed-fit table |

    One collapsed professor comment was unreadable in the supplied screenshots; no claim is made that its unknown contents were addressed. The final assignment requirements available to the project are covered by the background, literature, questions, data/preprocessing, methods, measured results, issues, deliverables, and responsibilities in this handover and the report. Unseen rubric requirements or professor acceptance are not asserted.

    **Limits and future work.** This is a convenience shard subset, one early cutoff per source, continuous-validity target cohort, and at most two ID-hash-selected vehicles/source. Known overlap is clustered, but negative screening cannot exclude all shared source dependence. The eight-neighbor/32-map cap truncates context; the three controlled variants quantify that sensitivity within the same cohort. Wider data, stronger provenance, varied cutoffs, realistic detector/tracker outputs, larger resource studies, and independently held-out evaluation would be needed before broader driving or safety conclusions. Three training seeds do not characterize all retraining uncertainty. No calibrated uncertainty, causal attention attribution, official benchmark comparability, or deployment safety is established.

    **Team roles.** Sriman led data preparation, exploratory analysis, baselines, evaluation, and dataset/results writing, and Vamsi led encoders, training, and related-work writing, with shared cross-review and interpretation. See [professor response](../docs/professor_response.md), [protocol review](../docs/final_protocol_audit.md), and [statistical review](../docs/final_statistics_review.md).

    **Deliverables:** [final report](../output/pdf/IS755_Final_Project_Report.pdf), [full report source](../docs/final_report.md), [portable seed-0 checkpoint](../output/models/selected_model_seed0.pt), [model card](../output/models/model_card.json), full verified run evidence under `artifacts/final`, this executed notebook, scripts/tests, [data provenance](../docs/data_access.md), and the generated presentation. The architecture is selected by validation; seed 0 is fixed for the portable illustration rather than selected from external errors. Raw registered data and Google credentials are excluded from the portable source package; the verified local cache remains reusable.

    **Workflow timeline and status:** proposal/feedback → development fixtures and pilot → fresh registered-source acquisition and overlap release gate → frozen fitting/model selection → all 36 main fits and 15 retrained ablations → separate external scoring, statistical review and runtime → this evidence-driven handover. Each stage is tied to saved manifests or completion records rather than an invented student work date. Student understanding/contribution verification and the final course submission are human responsibilities; this notebook does not claim an LMS submission or professor approval.

    ## References

    1. Ettinger et al. (2021). *Large Scale Interactive Motion Forecasting for Autonomous Driving: The Waymo Open Motion Dataset*. ICCV. [Primary paper](https://arxiv.org/abs/2104.10133).
    2. Vemula, Muelling, and Oh (2018). *Social Attention: Modeling Attention in Human Crowds*. ICRA, 4601–4607. [Primary paper](https://arxiv.org/abs/1710.04689).
    3. Yuan et al. (2021). *AgentFormer: Agent-Aware Transformers for Socio-Temporal Multi-Agent Forecasting*. ICCV, 9813–9823. [Primary paper](https://arxiv.org/abs/2103.14023).
    4. Lange, Li, and Kochenderfer (2024). *Scene Informer: Anchor-based Occlusion Inference and Trajectory Prediction in Partially Observable Environments*. ICRA. [Primary paper](https://arxiv.org/abs/2309.13893).
    5. Liao et al. (2024). *Physics-Informed Trajectory Prediction for Autonomous Driving under Missing Observation*. IJCAI, 6841–6849. [Official proceedings](https://doi.org/10.24963/ijcai.2024/756).
    6. Nayakanti et al. (2022). *Wayformer: Motion Forecasting via Simple and Efficient Attention Networks*. [Primary paper](https://arxiv.org/abs/2207.05844).
    7. Krueger et al. (2022). *Recognition Beyond Perception: Environmental Model Completion by Reasoning for Occluded Vehicles*. IEEE RA-L 7(4), 10999–11006. [Publisher record](https://doi.org/10.1109/LRA.2022.3196459). Bibliography was verified; unavailable full publisher text limits architecture-specific comparisons.
    8. Bai, Kolter, and Koltun (2018). *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling*. [Primary paper](https://arxiv.org/abs/1803.01271).
    9. Veličković et al. (2018). *Graph Attention Networks*. ICLR. [Primary paper](https://arxiv.org/abs/1710.10903).
    10. Jaegle et al. (2021). *Perceiver: General Perception with Iterative Attention*. ICML, PMLR 139, 4651–4664. [Official proceedings](https://proceedings.mlr.press/v139/jaegle21a.html).
    11. Sohn, Yan, and Lee (2015). *Learning Structured Output Representation using Deep Conditional Generative Models*. NeurIPS 28. [Primary paper](https://papers.nips.cc/paper/2015/file/8d55a249e6baa5c06772297520da2051-Paper.pdf).
    12. Ho, Jain, and Abbeel (2020). *Denoising Diffusion Probabilistic Models*. NeurIPS 33. [Primary paper](https://arxiv.org/abs/2006.11239).
    13. Song, Meng, and Ermon (2021). *Denoising Diffusion Implicit Models*. ICLR. [Primary paper](https://arxiv.org/abs/2010.02502).
    14. Nichol and Dhariwal (2021). *Improved Denoising Diffusion Probabilistic Models*. ICML, PMLR 139, 8162–8171. [Official proceedings](https://proceedings.mlr.press/v139/nichol21a.html).

    Exact bibliographic entries and official schema links are retained in [references.bib](../docs/references.bib). These sources establish prior mechanisms, not measured improvements in this project.
    """)
    code("""
    evidence_paths=[FINAL/'protocol.json',FINAL/'training_complete.json',FINAL/'selection_frozen.json',
                    FINAL/'ablations/training_complete.json',FINAL/'external/summary.json',
                    FINAL/'analysis/statistical_comparisons.json',FINAL/'analysis/ablation_comparison.json',
                    FINAL/'external/runtime.json',ROOT/'artifacts/final_data_verification.json',
                    ROOT/'artifacts/development_overlap_release_gate.json']
    evidence=pd.DataFrame([{'artifact':str(p.relative_to(ROOT)),'sha256':file_sha(p)} for p in evidence_paths])
    display(evidence)
    print('Verified handover: 14 methods; 36 main fits; 15 retrained ablation fits; separate external results; actual saved statistics/runtime.')
    print('Default notebook execution performed no fitting and no new external model search.')
    """)

    assert sum(cell.cell_type=="code" for cell in nb.cells)==12
    nb.metadata.update(kernelspec={"display_name":"IS755 project","language":"python","name":"is755-project"},
                       language_info={"name":"python","version":sys.version.split()[0]},
                       is755={"status":"unexecuted_template","default_retraining":False,"code_cells":12})
    return nb


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"notebooks/IS755_Final_Project.ipynb")
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    nb=build_notebook()
    started=time.time()
    if args.execute:
        require_completed_evidence()
        kernel_root=ROOT/"tmp/jupyter"
        kernel_json=kernel_root/"share/jupyter/kernels/is755-project/kernel.json"
        if not kernel_json.exists():
            subprocess.run([sys.executable,"-m","ipykernel","install","--prefix",str(kernel_root),
                            "--name","is755-project","--display-name","IS755 project"],check=True,cwd=ROOT)
        search_path=str(kernel_root/"share/jupyter")
        os.environ["JUPYTER_PATH"]=search_path+(os.pathsep+os.environ["JUPYTER_PATH"] if os.environ.get("JUPYTER_PATH") else "")
        from nbclient import NotebookClient
        NotebookClient(nb,timeout=300,kernel_name="is755-project",resources={"metadata":{"path":str(ROOT)}}).execute()
        cells=[cell for cell in nb.cells if cell.cell_type=="code"]
        if any(cell.execution_count is None or any(output.output_type=="error" for output in cell.outputs) for cell in cells):
            raise RuntimeError("Notebook did not execute every code cell cleanly")
        nb.metadata["is755"].update(status="executed_saved_evidence",executed_at_local=datetime.now(ZoneInfo("America/New_York")).isoformat(),
                                    execution_seconds=time.time()-started,main_fits=36,ablation_fits=15)
    nbf.validate(nb)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    nbf.write(nb,args.output)
    if args.execute:
        record={"path":str(args.output.resolve()),"sha256":sha(args.output),"executed_code_cells":12,"error_outputs":0,
                "main_fits":36,"ablation_fits":15,"default_retraining":False,"execution_seconds":time.time()-started,
                "evidence_sha256":{name:sha(ROOT/name) for name in required_artifacts()}}
        args.output.with_suffix(".execution.json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps({"notebook":str(args.output),"status":nb.metadata["is755"]["status"],"code_cells":12,"executed":args.execute}))


if __name__=="__main__":main()
