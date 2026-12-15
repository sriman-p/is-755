# Interaction-Aware Vehicle Position Reconstruction and Trajectory Forecasting under Missing Observations

Team Vision: Vamsi and Sriman. Final comparative study with separate external evaluation.

IS 755 Advanced Artificial Intelligence | Team Vision | Vamsi and Sriman

Final research project | Completed experiment report | November 2026

## Abstract and research question

This project evaluates fourteen compact forecasting variants on a known-target missing-observation task. It uses 2,251 fit/tune vehicle target instances from new approximately 20 s source records and 561 target instances in a separately reserved official-validation sample. Four target gaps share one later cutoff and a three-second forecast horizon. Twelve neural variants each receive three fitted seeds. Five validation-selected context settings add fifteen fits, giving 51 fitted runs; constant velocity and constant acceleration require no fitting.

The prespecified learned-minus-distance GRU endpoint contrast at the 1 s gap is -0.0036 m, with 95% source-group bootstrap interval [-0.0102, +0.0032] m over 284 groups. The interval does not resolve a clear direction on this external subset, conditional on the fitted seeds.

The additional encoder and generative families are exploratory comparisons. The study separates selected-path accuracy from six-sample oracle coverage, examines moving and inverse-inclusion-weighted populations, and reports context sensitivity, source dependence, computation, and negative results. It contributes a reproducible applied comparison rather than a new attention algorithm or an exact reproduction of a published driving system.

### Significance and problem statement

When a previously tracked vehicle becomes unobserved, maintaining its last velocity can miss braking or turning. Neighbor motion and static lane geometry may help, but nearby agents can also provide irrelevant or misleading cues. The research question is whether dynamically learned interaction improves position reconstruction beyond fixed weighting, and how distinct temporal, relational, latent-attention, and generative mechanisms behave under the same task and bounded compute protocol.

> Scope: masks remove otherwise valid target annotations. Contemporary neighbor annotations remain available. The experiment does not certify physical occlusion, online sensor availability, unknown-agent discovery, full-state recovery, or deployment safety.

## Related work and study positioning

| Prior work | Established mechanism and connection |
| --- | --- |
| Motion data [1] | WOMD provides interactive agent trajectories and road maps. Our later cutoff, target selection, and three-second horizon differ from the official challenge. |
| Social Attention [2] | Learned social relevance beyond proximity is established. The primary GRU ablation tests its predictive value in this particular missing-annotation protocol. |
| AgentFormer / Scene Informer [3,4] | Agent-aware social-temporal modeling and transformer-based partial-observability forecasting motivate the attention comparisons. Occupancy inference and the original latent-intent machinery are outside our implementation. |
| Missing observations [5,7] | Physics-informed reconstruction and environmental-model completion precede this project. Contiguous terminal masking is a task specification, not evidence of algorithmic novelty. |
| Wayformer [6] | Attention fusion of motion and map inputs motivates scene attention. Our compact implementation does not reproduce its architecture or leaderboard training. |
| TCN / GAT / Perceiver [8-10] | Dilated causal convolution, attention-based graph messages, and learned latent compression motivate three distinct compact encoder families. |
| Conditional generation [11-14] | Conditional Gaussian latent variables and residual-trajectory denoising motivate the CVAE and diffusion heads. Their source papers establish mechanisms rather than comparative performance on this task. |

### Contribution boundary

The completed deliverable is a protocol, audited data processing, implemented model families, checkpointed fitting, separately evaluated external predictions, statistical and diagnostic analysis, and a report/presentation tied to saved measurements. No claim of state-of-the-art performance, calibrated uncertainty, causal neighbor attribution, or exhaustive novelty search is made. A method that performs poorly remains part of the result.

> Full bibliography appears on the final page. Krueger et al.'s authors, title, venue, and year are supported by the authors' university publication record; unavailable publisher full text limits architecture-specific comparisons.

## Data, acquisition, and cohort selection

The local registered cache contains 56 files, 16.784 GiB and 18,732 serialized records at verification time. Serialized records include overlapping task windows and must not be counted as independent source events. The final fit/tune cohort uses source shards 00004-00019, separate from the inspected development pilot; the external sample uses a reserved official validation file.

| Partition | Parsed records | Contributing groups | Target instances | Target/mask pairs |
| --- | --- | --- | --- | --- |
| Training | 918 | 901 | 1,783 | 7,132 |
| Validation | 245 | 239 | 468 | 1,872 |
| External test | 286 | 284 | 561 | 2,244 |

> Target counts denote distinct (scenario ID, track ID) instances, not proven globally unique physical vehicles. Accepted overlapping external windows remain in the same source group.

Eligibility requires a non-recording vehicle with valid labels throughout indices 0-70. At most two eligible vehicles per source are selected using an ID hash, without future-motion ranking. All four masks from a target and all selected targets from a source stay together. New 20 s sources use a frozen hash-based 80/20 fit/validation assignment. External labels determine cohort eligibility and evaluation only; they do not supply model features or neighbor/map selection.

### Sampling changes the population

At the shared observed index 20, 922/2,251 fit/tune vehicles and 231/561 external vehicles move at least 1 m/s. The all-eligible populations contain 18,550 and 4,800 vehicles respectively. A two-per-source cap weights traffic scenes differently from uniform sampling of all vehicles, and the complete-label rule preferentially retains stable tracks.

The moving fraction changes from 25.5% among all eligible fit/tune vehicles to 41.0% among selected target instances; external fractions are 27.7% and 41.2%. Thus scene balancing materially changes the evaluated mix even without motion-priority selection.

The main estimand is the selected-target cohort. Inverse-inclusion sensitivity assigns each retained vehicle its source's eligible-count divided by selected-count. This addresses within-source target subsampling, not convenience-shard selection, invalid-label exclusion, or residual source dependence. Moving strata use speed at index 20 so membership is the same across all four gap settings.

> Integrity: source file hashes, object generations, MD5 where available, and TFRecord length/payload CRC32C are retained. 2 malformed fit/tune source records were excluded for track/timestamp-length mismatch; no alignment was guessed.

## Source dependence and information boundaries

The overlap audit screened 1,449 final-cohort records and found 1 connected component with multiple records. The accepted pair lies inside the external partition and shares moving trajectories at a 50-state offset. Those windows are grouped for uncertainty analysis. No cross-partition overlap was detected by this audit; a nonmatch does not establish statistical independence.

| Audit element | Implementation and limitation |
| --- | --- |
| Fingerprints | Sample up to twelve ID-hash-selected moving tracks per record. Quantize positions/velocities to 0.01 and match shared track IDs at a common offset with multi-track corroboration. |
| Grouping | Connected components of accepted matches define conservative source groups. Cross-split accepted components are quarantined before external errors are examined. |
| Failure modes | Stationary scenes, changed IDs, coordinate origins, label revisions, sparse tracks, or hash sampling can hide overlap. Different scenario IDs and shard files do not prove independence. |
| Development separation | The inspected first-four-shard pilot remains development evidence. Final fitting uses new source shards and a separate fit/tune partition. Code/configuration/checkpoint hashes document the freeze before external scoring. |

### Permitted information at reconstruction step t

Inputs consist of the observed target prefix, static lane geometry, available neighbor states through t, and earlier estimates. The target's later position, velocity, and heading are zeroed. Candidate neighbor IDs, map selection, and coordinate frames use the last observed target state. Prefix-only temporal representations and per-step scene encoding prevent later neighbor evidence from flowing backward into earlier reconstruction steps. No neighbor state after index 40 enters forecasting.

The previously inspected development pilot favored distance weighting: learned-minus-distance endpoint error was +0.0166 m with interval [+0.0048, +0.0282] m across 39 pilot source groups. That result remains separate in the midterm artifact. The final suite uses fresh fit/tune sources and the reserved external cohort rather than treating the development pilot as untouched confirmation.

> The official validation record's index-10 challenge boundary is not this study's cutoff. Here index 40 intentionally permits later observed annotations and forecasts indices 41-70. External results therefore do not constitute official WOMD leaderboard scores.

## Task protocol and causal preprocessing

| Gap | Observed target indices | Hidden indices | Forecast labels |
| --- | --- | --- | --- |
| 0 s | 20-40 | None | 41-70 |
| 0.5 s | 15-35 | 36-40 | 41-70 |
| 1 s | 10-30 | 31-40 | 41-70 |
| 2 s | 0-20 | 21-40 | 41-70 |

All ranges are inclusive and zero-based. Twenty-one observations span approximately two seconds. Actual record timestamps drive elapsed time. A larger gap shifts the entire observed history earlier, so cross-gap comparisons change history content as well as staleness. Every method receives the same target/mask pair within a gap.

The target coordinate frame uses its last observed center and heading. The primary input cap is 8 nearest other tracks within 50 m, valid at that target observation; IDs stay frozen across the gap. Per-step validity removes currently unavailable agents. Static context contains 32 nearest lane-centerline positions and tangent directions. A conservative frozen candidate set excludes newly appearing tracks rather than leaking their later existence.

agent_state = [local_x, local_y, local_vx, local_vy, sin(local_heading), cos(local_heading)]

Validity masks and actual timestamps accompany those states. Lane tokens contain local x/y and a tangent direction. The project uses vector tracks and lane centerlines; camera, LiDAR, traffic-signal and curated interaction labels are not model inputs.

### Physical rollout shared by the attention families

p_hat(t) = p_hat(t-1) + v_hat(t-1) dt + 0.5 a_hat(t) dt^2

v_hat(t) = v_hat(t-1) + a_hat(t) dt

The learned acceleration depends on permitted context and the current estimated state. Position errors supervise missing-interval reconstruction. Heading stays at its last observation and is not a reconstructed output. The gap task is filtering/reconstruction because neighbor observations continue to arrive. The future decoder then predicts from the cutoff without future agent inputs.

### Boundary checks

Behavioral tests change future labels, reconstruction labels, hidden target garbage, later neighbor values, neighbor order, masked context, and batch ordering. Earlier reconstructions must remain invariant to later evidence; generative predictions must remain invariant to held-out labels under the same sampling bank. Empty neighbors/maps remain finite, and actual timestamps affect the physical predictions.

> Annotation-validity flags do not label physical visibility. Offline auto-labels also do not reproduce causal online tracking. The controlled experiment measures robustness to imposed missing annotation intervals.

## Physical and recurrent controls

| Method | Actual mechanism |
| --- | --- |
| Constant velocity | One path from the last observed position and annotated velocity using actual elapsed time. No training. |
| Constant acceleration | One path; estimate unclipped acceleration by least-squares slope over the last five observed velocities and timestamps. No training. |
| Target GRU | Pure target-history control removes neighbor and static map context. |
| Target + map GRU | Retains map encoding while removing neighbors, separating map benefit from social context. |
| Equal GRU | Uniform normalized weights over currently available candidates; the same recurrent encoder and decoder family as distance/learned controls. |
| Distance GRU | Normalize 1/(1 + distance in metres), measured from the previous target estimate to current available neighbors. |
| Learned GRU | Recompute a score from target hidden state, neighbor prefix hidden state, relative position, and relative velocity, then masked softmax and value aggregation. |
| Hybrid transformer | Replace target-history encoding with a causal transformer, while retaining recurrent neighbor encoding and gap rollout. It is explicitly a hybrid. |

### Primary mechanism contrast

e_ij(t) = MLP([h_i(t-1), h_j(t), relative_xy_ij(t), relative_vxy_ij(t)])

alpha_ij(t) = masked_softmax_j(e_ij(t));  c_i(t) = sum_j alpha_ij(t) value_j(t)

Equal, distance, and learned GRU variants share input policy, parameter shapes, recurrent/decoder family, target estimates, masks, seeds, and fitting budget. The learned scorer adds active parameters, so even this controlled contrast contains the capacity needed to compute its weights. Observation age in the GRU scorer is implicit through recurrence rather than a separate scalar feature.

> The primary hypothesis concerns 1 s missing-interval endpoint error. Beating constant velocity alone would not establish a benefit of learned weighting over equal or distance weighting.

## Advanced temporal, relational, and latent encoders

| Family | Distinct implemented mechanism | Interpretation |
| --- | --- | --- |
| Scene attention | Prefix-only attention pooling of motion/time tokens; per-step scene transformer over target, neighbor, and lane tokens; target-state cross-attention query. | GRU-free context fusion. Recomputed scene tokens prevent upstream future mixing. |
| Causal TCN [8] | Four depthwise-separable temporal residual blocks with kernel 3, dilations 1/2/4/8, pointwise channel mixing, and per-time channel LayerNorm; target-query scene fusion. | 31-state receptive field covers the 21-state target history, but not every slot of the longest neighbor sequence. |
| Graph attention [9] | Two directed multihead message-passing layers over target and valid neighbor nodes, with learned relative position/velocity edge bias and edge values; pooled map fusion. | Second-layer target readout includes neighbor-to-neighbor information. Final-layer weights are conditional source weights. |
| Latent attention [10] | Eight learned latent queries compress target/neighbor/map tokens; a latent transformer processes the bottleneck; a target-state query reads the latents. | Perceiver-style adaptation. Logged input-compression weights are not final-output attribution. |

### Shared and differing components

These deterministic advanced families retain physical gap rollout and six scored future paths with aligned decoder/head dimensions. Hidden width is shared, but total parameters, loss-connected parameters, computation, temporal receptive fields, and optimization difficulty differ. Family-level accuracy differences therefore do not identify a pure effect of attention, graph structure, or capacity.

### Attention is a predictive coefficient

Where a model attends over target, neighbor, and map slots, the displayed neighbor weights renormalize only the neighbor slice. Raw neighbor-slot mass is reported separately. Scene self-attention and graph messages already mix evidence, so a large displayed slot weight is not proof that one raw vehicle causally caused the prediction. Neighbor-removal experiments measure predictive sensitivity and can introduce distribution shift.

> All models are compact implementations inspired by established mechanisms. They do not reproduce AgentFormer, Wayformer, Scene Informer, full Perceiver, MID, or MotionDiffuser.

## Conditional generative forecast heads

The CVAE and diffusion variants independently train the same causal scene-reconstructor architecture and forecast residuals relative to its physical continuation. They do not reuse frozen scene-attention weights. Residuals use a fixed 10 m scale. Original scored forecast heads remain allocated in each encoder but do not connect to the generative training objective; actual runtime includes those forward computations.

### Conditional variational autoencoder [11]

A learned conditional diagonal-Gaussian prior p(z|c) and separate posterior q(z|c,r) use a 16-dimensional latent. Only the explicit supervised objective supplies future residual r to the posterior. Both log variances are clamped to [-6,3]. Prediction samples six z values from the learned prior and decodes each with permitted context. Ordinary forward remains label-free even in module training mode.

L_CVAE = L_gap(m^2) + mean_60coords((decoded_normalized_r - r)^2)

         + beta(epoch) mean_16latents(KL(q(z|c,r) || p(z|c)))

beta(epoch) = 0.01 min(epoch/5, 1)

This is a weighted beta-CVAE surrogate with an auxiliary position loss, not an exact calibrated likelihood. Nonzero KL or diverse samples do not by themselves establish useful uncertainty. Training logs retain KL, normalized future MSE, beta, and gap MSE.

### Residual-trajectory diffusion [12-14]

The diffusion head uses a context/time-conditioned MLP to predict Gaussian noise added to the normalized 60-coordinate future residual. A frozen cosine cumulative-noise schedule has 32 levels and terminal signal below 0.001. Inference starts six residual samples from a per-example Gaussian bank and visits all 32 reverse levels with deterministic DDIM sampling, eta=0.

r_t = sqrt(alpha_bar_t) r_0 + sqrt(1-alpha_bar_t) epsilon

L_diffusion = L_gap(m^2) + mean((epsilon_hat(r_t,t,c) - epsilon)^2)

Every estimated clean residual coordinate is clamped to [-8,8] normalized units, equivalent to +/-80 m around the physical baseline. This fixed numeric guard may truncate tails and bias sample coverage. It is not a physical constraint or an externally tuned threshold. No held-out future initializes or guides sampling.

> Six generative samples are unranked. Their arithmetic trajectory mean is the declared point forecast; the first fixed sample is separately labeled as selected/unranked. Equal compatibility logits are not estimated mode probabilities.

## Frozen fitting and evaluation protocol

The frozen main suite fits twelve neural variants with seeds 0/1/2, hidden width 48, Adam learning rate 0.001, at most 18 epochs, batch size 128, and gradient clipping at norm 5. All 36 main fits and their checkpoint selection complete before a separate command opens external predictive errors. Checkpoints minimize validation point-ADE plus nonzero-gap endpoint error. The same seeds and nominal epoch budget do not imply equal runtime or optimal tuning.

| Metric | Exact semantics |
| --- | --- |
| Gap mean / endpoint error | Euclidean target position error over the missing interval / at its final step. Undefined for zero gap. |
| Point ADE / FDE | Ranked deterministic heads: highest-logit path. CVAE/diffusion: mean of six fixed unranked samples. These different declared estimators are compared pragmatically. |
| Selected ADE / FDE | Highest-logit deterministic path or the fixed first unranked generative sample. Unranked samples are never described as highest probability. |
| minADE@K / minFDE@K | Oracle complete-path minima, independently minimized per metric. K=6 learned paths/samples; K=1 CV/CA. The minima can select different modes. |
| Energy score | Finite discrete forecast energy using whole-trajectory Euclidean norm divided by sqrt(30), categorical masses for scored paths and equal masses for unranked samples. Lower is better; no calibration conclusion follows alone. |
| Primary uncertainty | Paired learned-minus-distance GRU 1 s endpoint errors, fitted-seed average per target, then source-group bootstrap with 2,000 draws. Conditional on the retained cohort and those fits. |

Per-example sampling seeds hash the model, fit seed, scenario ID, target ID, gap, and sample stream. Validation and test banks stay fixed, preserving evaluation under row reordering and batching within float precision. Scores are not rerun until a favorable sample draw appears.

> Only the original weighting contrast is primary; all other comparisons are exploratory. The method suite and five supplementary controls were also predeclared before external scoring. Descriptive rankings and seed variation are not multiplicity-controlled significance claims.

## External results and the primary hypothesis

> Table 1. External 1 s-gap results. Errors in metres. Point ADE shows mean +/- SD of fitted-seed means. All other entries are seed-averaged; deterministic controls need one evaluation. G=generative mean-of-six point rule.

| Method | K | Gap end | Point ADE +/- SD | Point FDE | minADE | minFDE | Energy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant velocity | 1 | 0.315 | 1.842 | 3.874 | 1.842 | 3.874 | 2.135 |
| Constant acceleration | 1 | 0.263 | 1.712 | 3.807 | 1.712 | 3.807 | 2.019 |
| Target GRU | 6 | 0.249 | 1.446 +/- 0.098 | 3.127 | 0.643 | 1.322 | 1.220 |
| Target + map GRU | 6 | 0.265 | 1.478 +/- 0.084 | 3.120 | 0.690 | 1.377 | 1.283 |
| Equal GRU | 6 | 0.258 | 1.431 +/- 0.130 | 2.984 | 0.690 | 1.378 | 1.191 |
| Distance GRU | 6 | 0.244 | 1.373 +/- 0.045 | 2.856 | 0.678 | 1.330 | 1.145 |
| Learned GRU | 6 | 0.240 | 1.348 +/- 0.101 | 2.820 | 0.664 | 1.300 | 1.146 |
| Hybrid transformer | 6 | 0.250 | 1.293 +/- 0.068 | 2.683 | 0.676 | 1.341 | 1.138 |
| Scene attention | 6 | 0.219 | 1.189 +/- 0.019 | 2.517 | 0.597 | 1.200 | 1.070 |
| Causal TCN | 6 | 0.269 | 1.447 +/- 0.161 | 3.041 | 0.665 | 1.308 | 1.241 |
| Graph attention | 6 | 0.299 | 1.378 +/- 0.025 | 2.861 | 0.711 | 1.386 | 1.253 |
| Latent attention | 6 | 0.233 | 1.256 +/- 0.100 | 2.661 | 0.625 | 1.253 | 1.117 |
| Conditional VAE (G) | 6 | 0.196 | 1.190 +/- 0.012 | 2.543 | 0.712 | 1.473 | 1.122 |
| Trajectory diffusion (G) | 6 | 0.224 | 3.450 +/- 0.036 | 6.234 | 3.165 | 4.068 | 3.364 |

The prespecified learned-minus-distance GRU endpoint contrast at the 1 s gap is -0.0036 m, with 95% source-group bootstrap interval [-0.0102, +0.0032] m over 284 groups. The interval does not resolve a clear direction on this external subset, conditional on the fitted seeds.

The paired estimate does not resolve a clear improvement for either weighting rule. The uncertainty and modest effect should remain visible rather than treating a nominal ranking as a confirmed benefit.

> K=1 and K=6 oracle coverage are different candidate-set sizes. Generative point means can lie between coherent sampled paths. Complete per-seed, per-gap and selected-sample metrics are retained in the result CSVs.

### Unranked generative sample diagnostics

| Head | Point ADE | First-sample ADE | Mean sample ADE | Sample spread |
| --- | --- | --- | --- | --- |
| Conditional VAE | 1.190 | 1.569 | 1.552 | 1.232 |
| Trajectory diffusion | 3.450 | 6.565 | 6.543 | 6.939 |

> The selected generative sample is the fixed first draw, without probability ranking. Spread is RMS coordinate displacement around the six-path mean. Diversity can increase while accuracy or energy score worsens.

## Gap length, motion, and population sensitivity

![Measured results and diagnostic](../output/figures/final_report_comparison.png)

> Figure 1. External errors averaged across fitted seeds. Curves compare the same selected-target cohort within each gap. Cross-gap history windows differ by design.

| Method | Slow/stationary ADE | Moving ADE | Vehicle-weighted ADE |
| --- | --- | --- | --- |
| Constant velocity | 0.514 | 3.739 | 1.249 |
| Distance GRU | 0.565 | 2.527 | 1.016 |
| Learned GRU | 0.575 | 2.451 | 0.998 |
| Scene attention | 0.433 | 2.270 | 0.799 |
| Causal TCN | 0.512 | 2.784 | 0.964 |
| Conditional VAE | 0.453 | 2.243 | 0.804 |
| Trajectory diffusion | 3.111 | 3.935 | 3.329 |

> Stratum sizes: 330 slow/stationary target instances in 204 source groups; 231 moving target instances in 154 source groups. A source may contribute to both strata. Fitted-seed repeats do not increase these sample sizes.

The moving threshold uses speed >=1 m/s at observed index 20, common to every gap. Future braking/turning labels are evaluation strata only. Sparse strata can have few independent groups even when repeated seed rows are numerous; their effects are descriptive. The full exports retain group and target counts.

Inverse-inclusion weighting reweights target subsampling within retained records. A change in ranking exposes sensitivity to scene balancing, but it does not correct source-shard selection, the complete-label cohort, undetected event overlap, or unobserved real sensor failures.

### Exploratory density and maneuver diagnostics

| Stratum | N | Groups | CV end | Distance end | Learned end | Scene end |
| --- | --- | --- | --- | --- | --- | --- |
| Sparse | 38 | 30 | 0.353 | 0.285 | 0.288 | 0.262 |
| Crowded | 523 | 271 | 0.312 | 0.240 | 0.236 | 0.216 |
| Braking | 70 | 56 | 0.712 | 0.368 | 0.339 | 0.373 |
| Turning | 28 | 27 | 1.123 | 0.844 | 0.839 | 0.647 |
| Other moving | 133 | 93 | 0.512 | 0.380 | 0.378 | 0.392 |

> N counts target instances; groups count source clusters. Entries are 1 s-gap endpoint errors in metres. Density counts retained valid candidates at index 40: fewer than four is sparse, otherwise crowded, within the eight-neighbor cap. Maneuver labels prioritize slow speed at index 20, then a final-speed decrease over 2 m/s, then future-path bearing over 15 degrees in the observed target frame. They are post-hoc label heuristics, not verified maneuver annotations or causal interaction labels. Sparse and turning strata are small; no subgroup significance claim is made.

## Context ablations and diagnostic sensitivity

| Variant | Gap end (1 s) | Point ADE (1 s) | minADE@6 |
| --- | --- | --- | --- |
| main | 0.219 | 1.189 | 0.597 |
| no_neighbors | 0.227 | 1.214 | 0.609 |
| no_maps | 0.223 | 1.219 | 0.592 |
| context16_32 | 0.209 | 1.191 | 0.584 |
| context8_64 | 0.219 | 1.177 | 0.604 |
| context16_64 | 0.211 | 1.173 | 0.612 |

The validation-selected neural architecture is Scene attention. Selection compares the twelve trainable variants using minimum mean validation score across three seeds; CV and CA are comparison baselines rather than fitted selection candidates. The five secondary settings retain the target cohort and source split: no neighbors, no maps, 16 neighbors/32 map points, 8/64, and 16/64. Retrained settings use three seeds and the same epoch budget.

Architecture selection and all five control settings were frozen before main external scoring. Supplementary fitting continued under that frozen protocol while main external evaluation and analysis proceeded. The control code, input policies and training settings were not changed in response to those errors; secondary scoring followed completion of all fifteen retrained fits.

### Exploratory retrained-control minus main point-ADE contrasts

| Retrained setting | ADE difference (m) | Nominal 95% interval (m) | Holm-adjusted approximate p |
| --- | --- | --- | --- |
| no_neighbors | +0.0246 | [-0.0588, +0.1087] | 1 |
| no_maps | +0.0295 | [-0.0176, +0.0782] | 1 |
| context16_32 | +0.0014 | [-0.0638, +0.0662] | 1 |
| context8_64 | -0.0120 | [-0.0575, +0.0335] | 1 |
| context16_64 | -0.0166 | [-0.0728, +0.0405] | 1 |

> Negative differences favor the retrained control over the primary 8-neighbor/32-map-point architecture. These five contrasts form their own exploratory Holm family, separate from the twelve neural-versus-CV contrasts. Each uses 20,000 paired source-group draws after fitted-seed averaging; intervals remain nominal and unadjusted. The same centered-bootstrap approximation and dependence limits apply. Gap-end and minADE entries above are descriptive.

All five control intervals include zero. The exploratory analysis does not resolve a point-ADE advantage from either dropping context or increasing the context caps. Nominal rankings remain useful descriptive measurements, rather than a reason to replace the frozen primary input policy.

### What the ablation can identify

| Comparison | Interpretation boundary |
| --- | --- |
| Target GRU vs target + map GRU | A trained static-map control, retaining the same target-history family. |
| Target + map vs social GRU variants | Tests predictive value of available neighbors under this cohort and optimization budget; no causal neighbor inference. |
| Inference-only removal (conceptual contrast) | Removing an input from an already trained model shifts its input distribution. This differs from the reported retrained controls; no additional inference-only result is claimed here. |
| Retrained removal variants | A separate fitting comparison with its own complete seed/checkpoint records; shared budgets still do not ensure equal optimization. |
| Higher neighbor or map caps | Tests context truncation while holding cohort/source selection fixed. More context can improve or confuse a compact model, and can increase compute. |

The main cap truncates 6,545 fit/tune target/mask pairs and 1,688 external pairs. These counts are input-policy diagnostics, not evidence that the removed agents would improve prediction. Complete cap variants preserve target IDs, masks, splits, and labels.

> All reported final removal rows are separately retrained variants. Context and removal contrasts are exploratory. An improvement in one gap, subgroup, or input setting does not establish a universally better family.

## Computation and qualitative error analysis

| Method | Allocated parameters | Loss-connected parameters | Median ms / batch |
| --- | --- | --- | --- |
| Constant velocity | 0 | 0 | 0.1 |
| Constant acceleration | 0 | 0 | 0.1 |
| Target GRU | 97,161 | 79,064 | 14.1 |
| Target + map GRU | 97,161 | 81,656 | 14.5 |
| Equal GRU | 97,161 | 92,264 | 16.9 |
| Distance GRU | 97,161 | 92,264 | 17.1 |
| Learned GRU | 97,161 | 97,161 | 20.4 |
| Hybrid transformer | 125,385 | 125,385 | 23.1 |
| Scene attention | 99,321 | 99,321 | 52.9 |
| Causal TCN | 88,472 | 88,472 | 18.9 |
| Graph attention | 102,977 | 102,977 | 31.4 |
| Latent attention | 99,801 | 99,801 | 22.8 |
| Conditional VAE | 161,853 | 111,735 | 53.7 |
| Trajectory diffusion | 195,773 | 145,655 | 61.9 |

> Timing protocol: main 8-neighbor/32-map-point inputs, seed-0 checkpoints, cpu, 2 threads, batch size 64, 3 warmups and 10 repeats. Values show median local batch time rather than deployed online latency; fitting jobs are inactive during this audit.

Loss-connected counts indicate parameters with a gradient tensor for the training objective, not importance. The learned GRU scorer and distinct advanced encoders have different active capacities. Generative encoder forecast heads remain allocated and computed but are disconnected from their losses. Timing must include the CVAE's six prior decodes and diffusion's six 32-level DDIM chains.

![Measured results and diagnostic](../output/figures/final_report_cases.png)

> Figure 2. Two reproducibly selected external cases: the largest CV gap-end error, and the middle lexical scenario/target ID among index-20-moving cases after excluding that first case. The validation-selected architecture and seed 0 are fixed for both illustrations; cases are not chosen for learned-model improvement.

![Measured results and diagnostic](../output/figures/final_attention_weights.png)

> Figure 3. Conditional weights renormalize attention over currently valid neighbor slots; the lower panels retain raw query mass on neighbors relative to target/map tokens. Zero can indicate an unavailable candidate. Slots remain fixed within an example and do not identify the same vehicles across examples. Scene mixing contextualizes every slot, so these coefficients are descriptive rather than causal agent importance.

The saved case export retains selection rules, target/source IDs, checkpoint hashes, replayed trajectories and attention values. Neighbor removal changes the permitted input distribution. Successful and failed reconstructions remain visible rather than choosing cases only because a learned model beats a baseline.

## Discussion and completed-study conclusions

The prespecified learned-minus-distance GRU endpoint contrast at the 1 s gap is -0.0036 m, with 95% source-group bootstrap interval [-0.0102, +0.0032] m over 284 groups. The interval does not resolve a clear direction on this external subset, conditional on the fitted seeds.

### Exploratory family comparison

At the 1 s gap, the lowest descriptive point-ADE mean is Scene attention at 1.189 m, compared with 1.842 m for CV. This is a metric/cohort-specific ranking among the methods evaluated. It did not choose the neural architecture for supplementary controls, which used validation utility. It does not establish superiority on oracle coverage, reconstruction, energy score, all gaps, or future data.

Scene attention and the CVAE sample mean have closely spaced point-ADE means (1.1893 and 1.1900 m). A descriptive difference this small does not establish a meaningful separation; no confirmatory scene-versus-CVAE test was specified. Their reconstruction errors, oracle coverage and runtime provide additional distinctions.

Diffusion performs poorly on the saved external point forecast: 3.450 m ADE versus 1.842 m for CV. Its oracle minADE@6 is 3.165 m. Adding a denoising mechanism therefore does not improve this bounded experiment. The fixed small-data/optimization budget and normalized objective are plausible limitations, not evidence that a different diffusion configuration would succeed.

### Exploratory neural-minus-CV contrasts at the 1 s gap

| Method | ADE difference (m) | Nominal 95% interval (m) | Holm-adjusted approximate p |
| --- | --- | --- | --- |
| Target GRU | -0.3963 | [-0.5221, -0.2758] | 0.0006 |
| Target + map GRU | -0.3644 | [-0.5081, -0.2295] | 0.0006 |
| Equal GRU | -0.4111 | [-0.5813, -0.2522] | 0.0006 |
| Distance GRU | -0.4687 | [-0.6380, -0.3108] | 0.0006 |
| Learned GRU | -0.4941 | [-0.6824, -0.3150] | 0.0006 |
| Hybrid transformer | -0.5486 | [-0.7273, -0.3808] | 0.0006 |
| Scene attention | -0.6525 | [-0.8288, -0.4841] | 0.0006 |
| Causal TCN | -0.3945 | [-0.5501, -0.2451] | 0.0006 |
| Graph attention | -0.4640 | [-0.6156, -0.3203] | 0.0006 |
| Latent attention | -0.5858 | [-0.7595, -0.4214] | 0.0006 |
| Conditional VAE | -0.6519 | [-0.8122, -0.4992] | 0.0006 |
| Trajectory diffusion | +1.6081 | [+1.4030, +1.8085] | 0.0006 |

> Negative differences favor the named neural variant over CV. These twelve comparisons use 20,000 paired source-group bootstrap draws after averaging fitted seeds. Nominal intervals are unadjusted; Holm stepdown applies only to the twelve reported two-sided centered-bootstrap approximate p values. The plus-one Monte Carlo correction gives a minimum raw p of 1/20,001, rather than zero. The approximation has no finite-sample randomized-treatment guarantee. Unidentified source dependence remains a limitation.

The completed comparison can support a bounded applied result even when a proposed learned method fails. Strong short-horizon kinematics, slow-target prevalence, uncertain neighbor relevance, context caps, differing objective scales, and limited optimization can all affect rankings. Generative sample diversity can worsen point prediction or energy score; a mean path can average mutually incompatible behaviors.

### Material limitations

| Limit | Practical implication |
| --- | --- |
| Selective population | Convenience shards, at most two vehicles per source, and continuous-label eligibility restrict generalization. Weighting sensitivity addresses only one part of that selection. |
| Dependence uncertainty | Moving-trajectory overlap screening finds some repeated events but cannot rule out all related trips, locations, changed IDs, or missing signatures. |
| Annotation model | Withholding valid offline labels while leaving neighbors available does not validate physical occlusion, online detection, or tracker identity failures. |
| Unequal capacity and optimization | Shared hidden width, output dimensions and epochs do not equalize total/active parameters, objective scale, inference cost, or tuning quality. |
| Exploratory multiplicity | Family, gap, subgroup, weighting and removal rankings exceed the single primary question. Unadjusted descriptive patterns are not confirmatory tests. |

> Conclusion: this final project completes an auditable course-scale comparison under an explicit protocol. The evidence does not establish a new algorithm, state-of-the-art forecasting, calibrated uncertainty, causal interaction discovery, or deployment safety.

## Professor feedback, contributions, and disclosure

| Visible feedback | Completed response and evidence |
| --- | --- |
| Reflective title | Position reconstruction and future forecasting appear explicitly in the title and model/output definitions. |
| Proper references | A dedicated bibliography and source-linked method descriptions cover motion forecasting, social attention, convolutional/graph/latent mechanisms, and generative heads. |
| Why only a GRU? | GRU variants remain matched controls. The completed suite also includes a GRU-free scene model, causal TCN, graph attention, latent bottleneck, CVAE and diffusion heads. |
| Small dataset | Separate fit/tune and external cohorts replace the two-fixture-only evidence. Counts, exclusions, hashes, overlap screening, target selection, and cap bias remain explicit. |
| Meaning of dynamic weights | Masked time-dependent relevance scores and model-specific attention semantics are defined. Conditional slot weights and removal diagnostics do not assert causal influence. |
| Baseline identity | Two physical controls, target/map controls, three GRU weighting rules, a hybrid, and six advanced/generative variants have completed run records and external metrics. |

### Student roles and contributions

| Contributor | Assigned responsibilities |
| --- | --- |
| Sriman | Data preparation, EDA, masks, baselines, evaluation, dataset/results sections. |
| Vamsi | Encoders, interaction model, reconstruction/decoding, training, related work/methods. |
| Both | Cross-review, interpretation, report, and presentation. |

> The screenshots expose six readable professor comments and one collapsed additional comment. Its unseen text cannot be certified as resolved. No final rubric was supplied, no professor acceptance is guaranteed, and no Blackboard submission or email is claimed. The separate midterm artifact is preserved.

## Reproducibility and execution appendix

| Artifact / command | Purpose |
| --- | --- |
| Source and tests | src/is755_motion/{data,models,attention,advanced,generative}.py and tests/ implement the parser, causal boundaries, actual mechanisms, metric semantics and sampling invariances. |
| Data manifests and overlap audit | womd_final_train.manifest.json, womd_final_external.manifest.json, and womd_final.overlap.json identify source paths, checksums, exclusions, splits, cohorts, context caps and accepted overlap components. |
| Fit/tune phase | scripts/run_final_suite.py launches bounded method/seed jobs. Each run records code/data hashes, optimizer settings, training curves, validation selection, best checkpoint and completion metadata. |
| External evaluation phase | scripts/run_final_experiments.py --phase evaluate loads frozen checkpoints and a wholly test-only external NPZ, then exports per-example errors and source-group primary uncertainty. |
| Report and slides | scripts/build_final_report.py regenerates this PDF, docs/final_report.md, output/presentation/final_slides.json and speaker notes from completed exports. |
| Archive distribution | Raw/processed registered data and credentials remain outside the submission archive. Reproduction requires the user's authorized official data access and the recorded release/files. |

The main fit-phase completion record contains 36 neural fits and reports 2212.7 seconds elapsed for its bounded parallel orchestration. Every displayed score comes from saved external prediction rows; three seeds are model repetitions rather than independent scenes. A separate audit recomputes displayed metrics and checks complete model/seed/target pairing.

The supplementary completion record contains 15 retrained fits and reports 2152.5 seconds for its own orchestration. Main and supplementary timings describe separate bounded phases; they are not single-target inference latency.

The saved final code check records 123 passed tests and 89 passed subtests, with 0 failures. Dependency validation reports: No broken requirements found. These checks support implementation correctness; they do not establish population performance.

### Completed main-fitting inventory

| Method | Fits | Selected epochs (seeds 0 / 1 / 2) | Mean fit time (s) |
| --- | --- | --- | --- |
| Target GRU | 3 | 16 / 17 / 16 | 55.4 |
| Target + map GRU | 3 | 18 / 17 / 11 | 55.6 |
| Equal GRU | 3 | 18 / 18 / 14 | 92.9 |
| Distance GRU | 3 | 18 / 18 / 17 | 96.2 |
| Learned GRU | 3 | 18 / 18 / 18 | 112.9 |
| Hybrid transformer | 3 | 18 / 18 / 18 | 158.9 |
| Scene attention | 3 | 17 / 17 / 18 | 352.2 |
| Causal TCN | 3 | 18 / 18 / 18 | 163.5 |
| Graph attention | 3 | 14 / 16 / 15 | 227.4 |
| Latent attention | 3 | 18 / 18 / 18 | 164.9 |
| Conditional VAE | 3 | 13 / 18 / 11 | 358.3 |
| Trajectory diffusion | 3 | 6 / 6 / 5 | 354.0 |

> Main methods share an 18-epoch ceiling; validation selects earlier checkpoints. Per-fit elapsed time includes validation and local parallel contention. It is distinct from the measured inference benchmark and the suite orchestration wall time. Supplementary retrained settings have separate completion records.

> The README provides the executable acquisition, preprocessing, testing, fit/freeze, external-evaluation and reporting sequence. Saved configurations and hashes govern reproduction, including supplementary context paths. External scores must not be used to rerun architecture selection.

## References

[1] S. Ettinger et al. Large Scale Interactive Motion Forecasting for Autonomous Driving: The Waymo Open Motion Dataset. ICCV, 2021. https://arxiv.org/abs/2104.10133

[2] A. Vemula, K. Muelling, and J. Oh. Social Attention: Modeling Attention in Human Crowds. ICRA, 2018, pp. 4601-4607. https://arxiv.org/abs/1710.04689

[3] Y. Yuan, X. Weng, Y. Ou, and K. M. Kitani. AgentFormer: Agent-Aware Transformers for Socio-Temporal Multi-Agent Forecasting. ICCV, 2021, pp. 9813-9823. https://arxiv.org/abs/2103.14023

[4] B. Lange, J. Li, and M. J. Kochenderfer. Scene Informer: Anchor-based Occlusion Inference and Trajectory Prediction in Partially Observable Environments. ICRA, 2024. https://arxiv.org/abs/2309.13893

[5] H. Liao, C. Wang, Z. Li, Y. Li, B. Wang, G. Li, and C. Xu. Physics-Informed Trajectory Prediction for Autonomous Driving under Missing Observation. IJCAI, 2024, pp. 6841-6849. https://doi.org/10.24963/ijcai.2024/756

[6] N. Nayakanti, R. Al-Rfou, A. Zhou, K. Goel, K. S. Refaat, and B. Sapp. Wayformer: Motion Forecasting via Simple & Efficient Attention Networks. arXiv:2207.05844, 2022. https://arxiv.org/abs/2207.05844

[7] M. Krueger, P. Palmer, C. Diehl, T. Osterburg, and T. Bertram. Recognition Beyond Perception: Environmental Model Completion by Reasoning for Occluded Vehicles. IEEE RA-L 7(4), 2022, pp. 10999-11006. https://doi.org/10.1109/LRA.2022.3196459

[8] S. Bai, J. Z. Kolter, and V. Koltun. An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling. arXiv:1803.01271, 2018. https://arxiv.org/abs/1803.01271

[9] P. Velickovic, G. Cucurull, A. Casanova, A. Romero, P. Lio, and Y. Bengio. Graph Attention Networks. ICLR, 2018. https://arxiv.org/abs/1710.10903

[10] A. Jaegle, F. Gimeno, A. Brock, O. Vinyals, A. Zisserman, and J. Carreira. Perceiver: General Perception with Iterative Attention. ICML, PMLR 139, 2021, pp. 4651-4664. https://proceedings.mlr.press/v139/jaegle21a.html

[11] K. Sohn, X. Yan, and H. Lee. Learning Structured Output Representation using Deep Conditional Generative Models. NeurIPS 28, 2015. https://papers.nips.cc/paper/2015/file/8d55a249e6baa5c06772297520da2051-Paper.pdf

[12] J. Ho, A. Jain, and P. Abbeel. Denoising Diffusion Probabilistic Models. NeurIPS 33, 2020. https://arxiv.org/abs/2006.11239

[13] J. Song, C. Meng, and S. Ermon. Denoising Diffusion Implicit Models. ICLR, 2021. https://arxiv.org/abs/2010.02502

[14] A. Q. Nichol and P. Dhariwal. Improved Denoising Diffusion Probabilistic Models. ICML, PMLR 139, 2021, pp. 8162-8171. https://proceedings.mlr.press/v139/nichol21a.html

> Official schemas: https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/protos/scenario.proto and map.proto. Source records and generated artifacts supply the project-specific counts and measured results; source literature does not establish the comparative outcomes reported here.

