# Response to the professor's proposal feedback

Team Vision: Vamsi and Sriman. Evidence reviewed November 8, 2026.

This document translates the six visible comments in the supplied screenshots into concrete project requirements. The methods screenshot also shows a collapsed **"1 more comment"**. Its text is unavailable; this document cannot claim to address that unseen comment.

The revised working title is **Interaction-Aware Vehicle Position Reconstruction and Trajectory Forecasting under Missing Observations**. Final experimental counts and results belong in the generated report and manifests; the original two-scene pilot must never be presented as a large training experiment. Position is the supervised reconstructed output; heading is not reconstructed as a complete state.

| Professor's visible comment | Revision and rationale | Evidence required for closure |
|---|---|---|
| "update the title to be more reflective of the project" | State the application, position-reconstruction task, forecast task, and missing-observation condition in the title. | Matching title in report, README, notebook, and presentation. |
| "cite them under references; write these references better under a section" | Use in-text citations in a coherent related-work discussion, followed by a dedicated References section. Verified bibliography is in `references.bib`. | Report contains in-text citations and complete references with usable primary-source links. |
| "Why GRU is proposed while related works use more advanced models/methods" | Compare a compact causal scene-attention implementation and distinct convolutional, graph, latent-attention, and generative mechanisms. Keep GRU equal/distance/learned variants as controlled baselines. Report parameters, training budget, and inference cost; the compact models adapt established ideas, with no named-paper reproduction claim. | Actual matched GRU ablations plus trained advanced-family runs; causal-prefix checks; clearly separate an architecture comparison from a weighting-only comparison. |
| "dataset appears limited/small" | Distinguish the original two repository fixtures from an expanded real-data training/evaluation corpus. Save file hashes, unique scenario counts, target counts, eligibility exclusions, and split membership. | An expanded real-data manifest and scenario-separated held-out results. Synthetic validation or many targets from two scenes does not resolve this comment. If access prevents expansion, state that it remains unresolved. |
| "what is this?" next to "dynamic weighting" | Define normalized time-dependent attention over currently available neighbors, its inputs, missing-neighbor mask, update rule, and learning objective. Include a weight visualization and predictive neighbor-removal analysis when data permit. | Method equations tied to actual code; qualitative example. Attention weight is a learned predictive coefficient, not proof of causal influence. |
| "which baseline models are you comparing against?" | Name constant velocity; a stronger acceleration-based kinematic control; target-history GRU; GRU with equal weights; GRU with inverse-distance weights; GRU with learned weights; and compact transformer. | Results table lists exact implemented names, shared forecast horizon/cohort/masks, and actual completed seed counts. Constant velocity requires no training. |

## Method clarification

The scene-attention implementation uses shared pointwise motion/time embeddings and valid-prefix temporal attention pooling, then one scene self-attention block over the observed target summary, available neighbor summaries, and static map tokens. A query built from the previous estimated target position/velocity and observation age cross-attends to those scene tokens. An acceleration head integrates the next missing step using actual timestamps; a six-mode decoder forecasts the following three seconds at the fixed cutoff. Scene attention is recomputed from the available prefix at each missing step, so even contextualized map tokens cannot carry later neighbor information backward. Temporal pooling is not temporal Transformer self-attention, and the complete system is not an all-Transformer encoder-decoder. Behavioral tests check the causal-prefix boundary and output contract.

The following equations describe the **controlled GRU weighting ablation**, whose matched variants isolate the aggregation rule. They should not be used as equations for the separate scene-attention model.

Let `h_i(t-1)` be the target's recurrent state before hidden step `t`, and let `h_j(t)` contain only neighbor `j`'s available states through `t`. A learned score can be written as

`e_ij(t) = MLP([h_i(t-1), h_j(t), relative_position_ij(t), relative_velocity_ij(t)])`.

For available candidate neighbors `N_i(t)`, normalize `alpha_ij(t) = softmax_j(e_ij(t))`, and aggregate a learned value projection of neighbor history and relative motion: `c_i(t) = sum_j alpha_ij(t) tanh(W_v [h_j(t), relative_position_ij(t), relative_velocity_ij(t)] + b_v)`. Missing candidates receive zero weight. If no neighbor is available, use a zero context. The target transition combines its previous estimate and this context; it never reads the withheld target state. This is **dynamic** because the scores are recomputed as the target estimate, recurrent state, and available neighbor motion change. Observation age is represented only implicitly through repeated recurrent updates in this implementation; the earlier pitch's explicit age-aware gate is not claimed as implemented.

Equal weighting uses `1 / |N_i(t)|`. Inverse-distance weighting normalizes `1 / (1 + distance_ij(t))` over the same candidate set; the one-metre additive scale prevents singular weights. All compared learned-weight variants use the same target-reference policy, candidate IDs, coordinate convention, decoder capacity, masks, training examples, and optimizer budget.

The GRU is retained for a bounded course-scale ablation because it supports sequential prefix processing at modest compute cost. The scene-attention model tests a stronger architectural alternative; whether it improves performance remains empirical. A full literature-model comparison would require original code, compatible inputs, matched retraining, and much larger data/compute; no such reproduction is claimed. The independent method review in `method_choice_review.md` records the architecture and evidence gates.

## Fixed task and leakage requirements

Use an offline, custom known-target task with cutoff index 40. All indices below are inclusive and zero-based. Approximate durations use WOMD's nominal 10 Hz; calculations should use actual timestamps.

| Gap | Observed target history | Withheld target interval | Forecast labels |
|---|---|---|---|
| 0 s | 20-40 | None | 41-70 |
| 0.5 s | 15-35 | 36-40 | 41-70 |
| 1 s | 10-30 | 31-40 | 41-70 |
| 2 s | 0-20 | 21-40 | 41-70 |

- Target: a vehicle other than the recording vehicle, with valid labels for the required supervision interval. A common valid-0-to-70 cohort permits matched gap comparisons but favors continuously labeled vehicles.
- At hidden step `t`, target coordinates are estimated and neighbor encodings use prefixes ending at `t`. No target teacher forcing or future neighbor states enter reconstruction.
- Coordinate transforms and candidate selection use available observations. A future-validity flag may determine whether labels exist for evaluation; it cannot become an input or select neighbors.
- Separate scenarios before generating target windows. Audit overlapping source segments when provenance permits; a scenario ID alone does not prove source independence.
- Forecasts begin after the shared cutoff, not immediately after each gap's last target observation.
- Simulated masking of valid annotations is not evidence of physical occlusion or online sensor latency. Describe neighbors as having available annotations, not as proven visible to a sensor.

Primary comparison: paired difference in target position error at the end of a 1 s gap, learned versus distance weighting. Also report average hidden-interval error, point-forecast ADE/FDE, six-mode minADE/minFDE, per-gap outcomes, and moving/slow/turning/braking and neighbor-density strata. Ranked heads use the highest-logit path; unranked generative heads use the six-sample mean and separately retain fixed-first-sample errors. Show actual sample sizes and seed variability. Source-cluster bootstrap conditions on the retained cohort, fitted seeds and detected grouping; a two-scene fixture experiment cannot support strong generalization claims.

## Related work and references

Vemula, Muelling, and Oh (2018) already model learned social attention beyond simple spatial proximity in human-crowd trajectory prediction. This directly overlaps the general learned-versus-distance motivation: learning neighbor relevance is established rather than a new algorithmic contribution. The present study examines that established idea in a different controlled setting: previously observed vehicle targets, terminal missing-observation reconstruction, annotation-neighbor prefixes, static map context, and a subsequent three-second forecast. That task framing is a study scope, not a priority claim that the combination has never been studied. [Primary CMU publication record](https://publications.ri.cmu.edu/social-attention-modeling-attention-in-human-crowds), [author paper](https://arxiv.org/abs/1710.04689).

Krueger et al. (2022) establish environmental-model completion for occluded vehicles as prior work. The author-university publication list verifies the citation; full publisher text was inaccessible, so detailed architecture comparisons are not asserted. [Author publication list](https://rst.etit.tu-dortmund.de/en/chair/team/krueger/), [publisher DOI](https://doi.org/10.1109/LRA.2022.3196459).

Lange, Li, and Kochenderfer (2024) use transformer-based scene aggregation for occupancy/occlusion inference and trajectory prediction on WOMD. Their anchor-based scene task motivates this study but differs from propagating a previously observed target through a terminal observation gap. [Scene Informer primary paper](https://arxiv.org/html/2309.13893v3).

Yuan et al. (2021) model agent identity and joint social-temporal dependencies with AgentFormer. This supports using attention as established forecasting machinery, rather than claiming attention itself as this project's novelty. [AgentFormer primary paper](https://arxiv.org/abs/2103.14023).

Liao et al. (2024) combine reconstruction under missing observations with physical constraints. Their official proceedings describe wavelet reconstruction and a kinematic bicycle model; our controlled neighbor-weighting study does not reproduce that system. [IJCAI paper](https://ijcai.org/proceedings/2024/756).

Nayakanti et al. (2022) study attention-based fusion of heterogeneous motion and map inputs in Wayformer. A small transformer is therefore a useful course-scale comparator, with explicitly narrower scope. [Wayformer primary paper](https://arxiv.org/abs/2207.05844).

WOMD supplies motion annotations and maps for an interactive forecasting benchmark. Its original paper and official schema provide dataset context; this custom cutoff/horizon does not produce official leaderboard-comparable scores. [WOMD primary paper](https://arxiv.org/abs/2104.10133), [official Scenario schema](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/protos/scenario.proto).

Full bibliographic entries are in [references.bib](references.bib). The implemented code and generated experiment artifacts determine completion status; this response document is a requirements record.


## Final completion evidence

The expanded final project is complete against the available proposal and six visible comments. It is distinct from the earlier midterm pilot. The [final report](../output/pdf/IS755_Final_Project_Report.pdf) contains the measured fourteen-method comparison, and [final slide data](../output/presentation/final_slides.json) and [speaker notes](presentation_speaker_notes.md) support the saved eighteen-slide presentation.

| Visible comment | Completed evidence |
|---|---|
| Reflect the project in the title | The final report, README and presentation use **Interaction-Aware Vehicle Position Reconstruction and Trajectory Forecasting under Missing Observations**. The supervised output is position, rather than full-state recovery. |
| Cite the related work properly under References | The report has numbered in-text citations, a dedicated References section and primary-source links. [references.bib](references.bib) retains the verified bibliography, including Social Attention and the advanced/generative mechanisms. |
| Explain GRU versus advanced methods | GRUs serve as controlled baselines alongside a GRU-free scene model, causal TCN, graph attention, latent attention, conditional VAE and diffusion. [Main completion](../artifacts/final/training_complete.json) records 36 neural fits; [supplementary completion](../artifacts/final/ablations/training_complete.json) records 15 retrained controls. The report distinguishes architecture-shape matching from unequal active capacity, objective scales and measured computation. |
| Expand the small dataset | Final fitting/tuning uses 1,163 valid new source records, 2,251 selected source-record/track target instances and 9,004 masks. Reserved external evaluation uses 286 records, 561 target instances and 2,244 masks in 284 contributing source clusters. [Training manifest](../data/processed/womd_final_train.manifest.json), [external manifest](../data/processed/womd_final_external.manifest.json) and [overlap audit](../data/processed/womd_final.overlap.json) retain selection, exclusions, source hashes and dependence limits. Counts do not treat masks or fitted seeds as new independent scenes. |
| Define dynamic weighting | The report defines the actual masked GRU scores, normalization, invalid-neighbor handling and update rule, and distinguishes these from contextualized scene-token attention. [Saved-case weight visualization](../output/figures/final_attention_weights.png) shows conditional slot weights and raw neighbor attention mass. [Retrained context comparisons](../artifacts/final/analysis/ablation_comparison.json) supply predictive sensitivity without claiming causal influence. |
| Name the baselines | The report and [external summary](../artifacts/final/external/summary.json) explicitly identify all fourteen implemented methods, their K=1/K=6 outputs, declared point rules, matched targets/masks and actual seed counts. CV and CA are unfitted controls; the twelve neural variants each have three fits. |

The original primary hypothesis is preserved: learned-minus-distance GRU one-second endpoint error is **-0.003572 m**, with 95% source-cluster bootstrap interval **[-0.010235, +0.003186] m**. It does not resolve a learned-weight advantage on this cohort. All five exploratory retrained-control intervals also include zero; no control-policy advantage is established. The report retains these outcomes rather than requiring a favorable result for completion.

The final implementation check records **123 tests and 89 subtests passed**, zero failures, and no broken dependencies in [verification.json](../artifacts/final/verification.json). The collapsed additional comment and unreleased final rubric remain unavailable; this evidence does not certify their resolution or professor acceptance. No course submission is claimed.
