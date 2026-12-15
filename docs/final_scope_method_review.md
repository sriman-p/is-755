# Final scope and scientific-method review

Reviewed 8 November 2026 by a fresh reviewer assigned without the preceding design conversation. This is a prospective scope/protocol review, not a certification that the final implementations or experiments have passed. It inspected the existing pilot code, source manifest, experimental runner, and previous independent reviews. No implementation file was changed by this reviewer.

**Verdict: approve the expanded course-scale comparative study subject to the gates below.** Preserve the original primary weighting question, add genuinely different compact encoder and generative-head families as exploratory comparisons, and evaluate once on a frozen independent holdout. More model names alone do not establish scientific advancement. A well-audited comparison with negative results is a useful final project; this scope does not establish a new algorithm or guarantee professor acceptance.

## Frozen scope and claim

The project studies a previously tracked vehicle with an imposed terminal gap in its target annotations, while contemporaneous neighbor annotations remain available. At each hidden step it reconstructs the target position causally, then forecasts 3 seconds after cutoff. This is controlled missing-annotation reconstruction followed by forecasting. It does not validate physical occlusion, detection/re-identification of an unknown object, or online sensor availability.

Keep cutoff index 40, 21 observed target states, gaps of 0/5/10/20 steps, actual timestamps, and future indices 41–70. Anchor coordinates, map selection, and candidate neighbor identities at the last observed target state. The allowed information for reconstruction at time `t` is target history, static map, neighbors through `t`, and previous estimates. Neighbor states after 40 may not enter any forecast. Ground truth can supervise losses and define the common eligible cohort but may not enter inference features.

The existing pilot's test scores have already been inspected. Its first four source shards are development evidence, not an untouched final test. New shards 00004–00019 are a reasonable fresh cohort, with immutable file checksums and exclusions recorded before training. Approximately 1,200 source records is a scale target, not a measured count until the parser inventory completes. Report original records, contributing source groups, distinct targets, and generated masks separately; four masks and three fitted seeds do not multiply the number of independent targets.

### Approved methods

| Role | Method | Minimum genuine implementation and permitted interpretation |
|---|---|---|
| Physical controls | Constant velocity; constant acceleration | Same final observation and timestamps as learned methods; CA slope computed only from observed velocities. These are essential baselines, not optional weak controls. |
| Context controls | Target GRU; target-plus-map GRU | Establish whether social context is useful on this selected cohort. |
| Primary mechanism comparison | Equal, distance, learned GRU | Same backbone, inputs, heads, optimizer, seed set, training and validation policy. Active learned-scoring capacity still differs. Only this matched comparison isolates the weighting rule reasonably closely. |
| Historical comparator | Target-history Transformer/GRU hybrid | Label the remaining GRUs explicitly. It is not an all-attention model. |
| Attention comparator | Existing scene-attention model | Preserve the temporal-prefix and per-step scene re-encoding causality rules. Its broader changes prevent a weighting-only conclusion. |
| New temporal family | Causal TCN scene encoder | Actual left-padded, dilated temporal convolutions over track states, with masks and time information, then current scene fusion. Changing an MLP or name is insufficient. State whether residual/dilated blocks and full-history receptive field are present. |
| New relational family | Graph-attention message passing | Explicit nodes, adjacency/edge mask, edge-relative motion, neighbor aggregation, and a stated number of message-passing layers. At least one layer must update neighbor nodes from other agents before the target readout; another target-only weighted sum largely duplicates the existing mechanism. |
| New latent-attention family | Perceiver-style scene encoder | Learned latent queries cross-attend to input tokens; latent self-attention processes the bottleneck; a target query reads it. State latent count/depth. This is an adaptation of the latent-bottleneck principle, not reproduction of the full original model. |
| New probabilistic head | Conditional variational autoencoder | Separate posterior training and prior sampling, as specified below. Shared causal reconstruction plus a CVAE forecast head. |
| New generative head | Conditional trajectory diffusion | Explicit forward noising, time-conditioned denoising loss, and complete reverse sampling. Shared causal reconstruction plus a diffusion forecast head. A noise-augmented MLP alone is not diffusion. |

The TCN, graph, and Perceiver families are motivated by established primary methods: [Bai, Kolter, and Koltun, 2018](https://arxiv.org/abs/1803.01271), [Veličković et al., 2018](https://arxiv.org/abs/1710.10903), and [Jaegle et al., 2021](https://proceedings.mlr.press/v139/jaegle21a.html). These works establish their respective mechanisms; they do not predict comparative performance on this protocol.

Use the same hidden width and deterministic forecast-head dimensions where applicable. Report total and active parameters, training epochs/updates, selected epoch, elapsed training time, inference latency, and sampling count/steps. Shared width and epoch budgets are controlled resource choices, not proof of equal capacity, equal compute, or equal optimization quality. Generative heads necessarily use different losses and output semantics. They cannot support an encoder-only or weighting-only causal explanation of a score difference.

With the November 9 deadline, compact versions are feasible engineering targets; complete training, audit, and reporting are the release gates. Do not promise all families will converge or improve. Freeze a common training budget before results, log failures, and retain valid negative outcomes. Omit an unverified family from empirical tables rather than presenting a smoke run as a trained result. Additional architecture search, joint multi-agent generation, occupancy detection, or named leaderboard-system reproduction is outside this scope.

## Exact CVAE contract

Let `x` contain permitted observations only, `c = encoder(x)` be the final causal context, and `b(c)` the causal reconstructor's constant-velocity continuation from its estimated cutoff position/velocity. Define `r = (future - b(c))/s`, with a fixed scale such as `s = 10 m`, or a scale estimated on training data only and saved in the checkpoint. The decoder predicts a 30-by-2 residual added back to `b(c)`.

Recommended frozen specification: 16 latent dimensions; diagonal Gaussian posterior `q_phi(z|c,r)`; fixed standard-normal prior `p(z)=N(0,I)`; conditional decoder `d_theta(c,z)`. A learned conditional Gaussian prior is also legitimate but is a distinct design choice that must be fixed before the test. For the simpler standard-normal prior:

```
mu, logvar = posterior(concat(c, flatten(r)))
z = mu + exp(0.5 * logvar) * epsilon, epsilon ~ N(0, I)
L_future = mean_over_examples_and_60_coordinates((d(c,z) - r)^2)
L_KL = mean_over_examples_and_16_latents(
    0.5 * (mu^2 + exp(logvar) - 1 - logvar))
L = L_gap_m2 + L_future + beta(epoch) * L_KL
```

Freeze `beta(epoch)=0.01*min(epoch/5,1)` for a 20-epoch run, with the chosen reductions recorded. Using a sum over 16 latent coordinates changes the relative weighting sixteenfold. This is a beta-CVAE surrogate with a deliberately weighted auxiliary gap loss, not the exact unmodified conditional likelihood/ELBO. Log all components and the effective beta; train-only diagnostics should identify a near-zero KL or negligible prior-sample diversity as possible posterior collapse. A finite KL does not establish useful or calibrated uncertainty.

The posterior may read future labels **only inside an explicit supervised training objective**. It must never supply validation/test trajectories. Ordinary `forward`/`predict` must be label-free even while the module is in training mode. At inference, draw six latent samples from the prior and decode them conditioned on the permitted context; never pass a held-out future to `q`. Posterior reconstruction error is a training diagnostic and cannot replace prior-sampled forecast error. The causal gap reconstruction must not depend on posterior latent information about the future. This implements the conditional latent-generation principle of [Sohn, Yan, and Lee, 2015](https://papers.nips.cc/paper_files/paper/2015/hash/8d55a249e6baa5c06772297520da2051-Abstract.html), without reproducing their application architecture.

## Exact diffusion contract

Use the same normalized 30-by-2 residual `r_0 = (future - b(c))/s`. Freeze 32 diffusion steps with a cosine cumulative-noise schedule, clipping individual betas below 1 and verifying `alpha_bar_T <= 0.001` numerically. Save the exact schedule. A 20-step linear beta schedule from 0.0001 to 0.02 leaves substantial signal at its terminal state and is inconsistent with initializing the reverse chain from pure standard Gaussian noise.

In the explicit supervised objective, sample `t` uniformly from `1..T` and `epsilon ~ N(0,I)`, then construct:

```
r_t = sqrt(alpha_bar_t) * r_0 + sqrt(1-alpha_bar_t) * epsilon
epsilon_hat = denoiser(r_t, timestep_embedding(t), c)
L = L_gap_m2 + mean((epsilon_hat - epsilon)^2)
```

An MLP denoiser with timestep/context conditioning is acceptable for a compact 60-dimensional target. State that it is an MLP residual-trajectory diffusion head, not the joint-agent architecture of a named system. At inference start each of six samples at `r_T ~ N(0,I)`, then apply the complete fixed reverse chain:

```
mu_t = (r_t - beta_t/sqrt(1-alpha_bar_t) * epsilon_hat) / sqrt(alpha_t)
posterior_variance_t = beta_t * (1-alpha_bar_(t-1)) / (1-alpha_bar_t)
r_(t-1) = mu_t + sqrt(posterior_variance_t) * noise, t > 1
r_0 = mu_1, t == 1
```

There is no held-out truth in this sampler. Do not noisify a held-out true future, initialize from it, or use it to choose a diffusion step. If clipping reconstructed clean trajectories or using accelerated sampling, freeze and disclose those different rules; the simple full chain above needs neither. Noise-prediction training and reverse sampling follow [Ho, Jain, and Abbeel, 2020](https://arxiv.org/abs/2006.11239); a cosine schedule is supported by [Nichol and Dhariwal, 2021](https://arxiv.org/abs/2102.09672). Trajectory diffusion itself is established, including [Gu et al., 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Gu_Stochastic_Trajectory_Prediction_via_Motion_Indeterminacy_Diffusion_CVPR_2022_paper.html) and [Jiang et al., 2023](https://arxiv.org/abs/2306.03083). This implementation is not MID or MotionDiffuser: it does not reproduce their encoders, joint-agent distribution, PCA representation, or evaluation.

Global seeded stochastic training is acceptable. Validation and test sampling must use a frozen per-example bank derived from scenario ID, target ID, gap, model, fit seed, and sample index. Include reverse-step noise in that bank or its deterministic generator stream. Results should be invariant to evaluation batching and row order. Changing labels must preserve predictions under the same sample bank. No trial can be repeated until a favorable sample set appears.

## Evaluation and baseline fairness

Retain gap mean and endpoint error for nonzero gaps. Zero-gap reconstruction is undefined, not zero. The primary endpoint is **learned GRU minus distance GRU mean gap-end error at 1 second**, averaging paired fitted seeds within each target and resampling verified source groups together. Negative favors learned weighting. Preserve the original pilot result separately even if a fresh-data direction changes.

For deterministic six-mode heads, report selected/top-logit ADE and FDE plus minADE@6 and minFDE@6. CV and CA have one path: annotate K=1 rather than implying an equal six-sample coverage contest. Identical replication of a kinematic path does not add coverage.

CVAE and diffusion samples have no probability ranking by default. Six equal logits are a compatibility representation, not six estimated mode probabilities. Report:

- `ade_point` / `fde_point`: the arithmetic mean of the six sampled coordinate trajectories as a point prediction; deterministic scored-head comparators use their top-logit path, with that distinct selection rule stated beside the table.
- `ade_selected` / `fde_selected`: optionally the fixed first, unranked sample, explicitly labeled as such; it is never the highest-probability forecast.
- `minADE@6` / `minFDE@6`: best-of-six oracle coverage measures. The ADE and FDE minima may refer to different sample paths; this is not an implementable selection policy.
- Samplewise mean ADE/FDE or dispersion when useful to expose poor sample quality. Sample diversity alone does not establish a correct uncertainty distribution.

Use a fixed validation bank. Select each checkpoint solely by the predeclared validation point-ADE plus nonzero-gap endpoint-error score, averaged over all four gap cohorts as documented. Applying a distinct explicit point-estimator rule to each model family is legitimate for a pragmatic method comparison; it does not isolate the effect of architecture or make modes equally calibrated. Keep legacy `ade_top1` fields only with correct semantic metadata; do not let a generic plotting label silently call an unranked sample a highest-probability prediction.

All family, gap, subgroup, removal, and cap comparisons beyond the one primary contrast are **exploratory**. Descriptive tables and seed variation are appropriate without significance claims. If inferential family comparisons are added, freeze the full hypothesis family and apply Holm multiplicity correction to valid paired tests; do not mark unadjusted bootstrap intervals as multiplicity-controlled. Avoid selecting the best test-scoring model and then reporting its unadjusted interval as a prespecified result.

Source-cluster uncertainty is conditional on this dataset and the fitted seeds. It does not capture uncertainty over fully retrained model populations. Three seeds should be shown as variation across fitted runs, without counting them as new scenes. Sparse motion/density subgroups should carry their actual group/target counts and descriptive interpretation. Future-derived motion categories may be evaluation strata but may not select training inputs or inference branches.

## Data-independence gates

Official documentation describes 20-second source segments subdivided into overlapping 9-second windows, relative timestamps starting at zero, and scene-specific coordinate origins. Therefore unique Scenario IDs, shard names, relative start timestamps, or different local coordinates alone do not establish event independence. The planned official-validation sample may also contain mutually overlapping windows. [Waymo Motion documentation](https://waymo.com/intl/es/open/data/motion/)

Before final training/evaluation:

1. Verify CRCs, file hashes/object generations, duplicate record IDs, schema/timestamp alignment, finite values, eligibility, and exclusion counts. Freeze target selection by IDs, not future motion ranking. Keep all targets and masks from one source together.
2. Check the new source cohort against the development pilot as well as final train/validation/test splits. Prefer reliable original source-segment provenance. Supplement it with exact/quantized multi-frame motion fingerprints and candidate-pair alignment, including translation-invariant velocities and relative agent geometry, to detect windows with changed IDs/origins.
3. Scan official validation against **all** data used for fitting or design, and internally for overlapping windows. Require a discriminative moving-track match over a substantial common interval, with corroborating other-track or map geometry, before merging. A stationary zero-velocity signature is not a unique event identity. Connected components of accepted overlap matches define conservative source groups.
4. Quarantine proven cross-split duplicates and ambiguous strong overlap candidates before looking at predictive scores. Record the audit's algorithm, tolerance, candidate/match counts, and exclusions. A fingerprint nonmatch only means no overlap was detected by that audit; it does not prove statistical independence between all trips, road segments, or collection days.
5. If original event groups cannot be established for official-validation windows, describe them as a secondary external-window sample and avoid independence-based precision claims. Either retain one window per verified/inferred group or bootstrap whole groups. Do not bootstrap every 9-second ID as independent by default.

Official validation is external to fitting only if it has not guided architecture, hyperparameters, budgets, feature selection, or checkpoint selection. Freeze code/config/checkpoint hashes before opening its scores. If a defect is discovered afterward, disclose the evaluation-driven correction; the same set is no longer a pristine untouched holdout for renewed model search.

This project uses cutoff 40 even on a 9-second record. It consequently uses some annotations that are labeled "future" relative to WOMD's official index-10 challenge cutoff. They are permitted by the project's explicitly later custom cutoff. This is not the official challenge task, official forecast horizon, target selection, or leaderboard evaluation. State that clearly when presenting external-validation results.

## Release gates and final wording

Required verification before claiming a completed final contribution:

- Prediction invariance to future/reconstruction labels; perturbing neighbors after `t` cannot change reconstruction through `t`; perturbing neighbors after 40 cannot change forecasts.
- Masked-garbage invariance, finite zero-neighbor/zero-map cases, neighbor-permutation consistency, correct timestamp use, and no hidden target-based frame/context selection.
- Actual new mechanisms verified in code, meaningful gradients, a small training-only overfit check, complete intended seed/epoch runs or explicitly reported departures, and reproducible checkpoint loading.
- CVAE prior-sampling and diffusion full-chain tests, a terminal-noise schedule assertion, and per-example batch/order-invariant sampling checks.
- Counts and every displayed metric independently recomputed from saved per-example predictions; primary paired estimate/interval and exploratory labels preserved in report and presentation.
- Final report and presentation rendered/visually checked; bibliography supports actual mechanisms; no claimed exact named-method reproduction, invented student contributions, or unverified faculty acceptance.

Permitted final claim: **a reproducible course-scale comparison of physical, recurrent, convolutional, relational, latent-attention, and generative forecasting variants for known-target position reconstruction under imposed missing observations on an audited WOMD subset**. Improvements, if measured, apply to the named metric, cohort, gap, and resource protocol. A family that does worse remains informative. Algorithmic novelty, general real-world occlusion robustness, causal meaning of attention, calibrated uncertainty, SOTA performance, official benchmark comparability, and deployment safety remain unestablished.

Professor feedback is addressed concretely by a precise position-reconstruction title, primary references, explicit physical and matched GRU baselines, equations for dynamic weights, a larger audited dataset, and measured advanced-family comparisons. This review cannot know whether those satisfy an unseen final rubric or a collapsed comment. Actual student understanding, contribution verification, and course AI-use compliance still require their review.

Browser note: the Yab skill entrypoint was read and `yab guide` was attempted; the installed wrapper failed because `/Applications/yab.app/Contents/MacOS/yab` was absent. Primary literature and official dataset documentation were verified with the available web fallback. No other website/account was mutated.
