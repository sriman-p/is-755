# Independent method-choice review

**Design-stage review:** empirical evidence gates below distinguish what each future evidence tier can support. See `final_independent_review.md` and the measured midterm report for the subsequently completed real-data pilot.

Reviewed 8 November 2026 from the submitted Team Vision proposal, current `src/is755_motion/models.py`, and primary literature. This review began without the earlier design discussion. It is a design recommendation; it does not certify an implementation or empirical improvement.

## Recommendation

Use a **compact attention-based temporal, neighbor, and map encoder with causal state rollout** as the main implementation. Retain the GRU models as baselines and controlled weighting ablations. Keep the existing target-history Transformer/GRU hybrid explicitly labeled as a hybrid, if retained at all. Its neighbor encoder and missing-step state update remain GRUs; it does not answer a comparison against a fully attention-based context model.

This addresses the professor's concern more convincingly than defending GRU solely as inexpensive. GRU remains a useful controlled baseline, but there is no evidence yet that attention will improve this small-data task. The strongest defensible project contribution is the **controlled empirical study of known-target reconstruction and forecasting under terminal missing observations**, including where learned neighbor fusion helps or fails. The proposed architecture combines established components and should not be presented as a novel algorithm.

## Stronger methods and task fit

| Method | What the primary paper establishes | Fit and decision |
|---|---|---|
| Scene Informer, Lange et al., ICRA 2024 | Encodes observed-agent/map polylines, applies a Transformer scene encoder, and uses anchor queries to predict occupancy and multimodal trajectories in partially observable scenes. | Closest motivation. Its unknown-agent/anchor occupancy task differs from reconstructing a previously tracked target. Borrow the scene-context/query principle; do not add an occupancy task without labels and evaluation. [Paper](https://arxiv.org/html/2309.13893v2) |
| AgentFormer, Yuan et al., ICCV 2021 | Joint time/social attention includes a specific agent-aware mechanism; a CVAE models multi-agent latent intent and a sampler supports diverse trajectories. | Strong social-temporal reference. A generic small Transformer is not AgentFormer. Exact reproduction, joint-agent latent prediction, and a new sampler are unnecessary for tomorrow's report. [Paper](https://openaccess.thecvf.com/content/ICCV2021/papers/Yuan_AgentFormer_Agent-Aware_Transformers_for_Socio-Temporal_Multi-Agent_Forecasting_ICCV_2021_paper.pdf) |
| Wayformer, Nayakanti et al., ICRA 2023 | Studies simple attention scene encoders/decoders, modality fusion, and factorized or latent-query attention. | Best architectural justification for a compact attention baseline. Its study shows sophisticated modality-specific machinery is not required for a defensible attention design; it does not establish that this project's reduced model will outperform GRU. [Author page](https://waymo.com/research/wayformer/) |
| MTR, Shi et al., NeurIPS 2022 | Uses motion query pairs for intention localization and iterative trajectory refinement, with auxiliary dense future prediction. | Strong WOMD forecasting reference, but significant additional machinery. Reproducing it would change the decoder and confound a weighting comparison. A compact MLP six-mode decoder is not MTR. [Paper](https://arxiv.org/abs/2209.13508) |

Missing-observation reconstruction is also established: Liao et al. use wavelet reconstruction, interaction modeling, and bicycle-model regularization. Position integration alone does not reproduce their method or justify a new physics-informed contribution. [IJCAI 2024 paper](https://www.ijcai.org/proceedings/2024/0756)

These papers motivate stronger model families; their published scores are not baselines for this different 3-second, terminal-gap protocol. No claim about the current 2026 state of the art is needed.

## Selected exact architecture

The selected design removes GRUs while preserving the task. Use hidden dimension 48, four attention heads, feed-forward dimension 96, one scene self-attention layer, one target-query cross-attention block, and dropout 0 initially. Fix choices before inspecting held-out results. The sequence below reflects the architecture selected after this review; completed-code and training claims still require verification.

1. **Temporal prefix pooling.** Encode each six-feature motion state and actual time relative to the last observation with the same pointwise MLP. Compute a content-dependent scalar score for every valid token, then weighted cumulative sums with a cumulative denominator. Each neighbor summary at `t` contains valid states only through `t`. Pool only the 21 observed target states for its summary. This is temporal attention pooling, not temporal Transformer self-attention. It compresses each track; actual-time embeddings carry order information. Never normalize over future steps. Avoid arbitrary neighbor-index embeddings.
2. **Map tokens.** Project the existing 32 static `(x, y, tangent_x, tangent_y)` points with an MLP. This is lane-point context, not a topology-aware graph or a Scene Informer polyline reproduction. Selection remains anchored at the last observed target state.
3. **Scene self-attention.** At each missing step, concatenate one target summary, up to eight current neighbor-prefix summaries, and up to 32 map tokens, with modality embeddings and validity masks. Enrich neighbor tokens with current relative position and velocity measured against the previous target estimate. Apply one Transformer encoder layer to this roughly 41-token scene. Recompute it at each step from that step's causal summaries; static map slots become contextualized only within the current available prefix.
4. **Target query.** Form a query from the target history summary, previous estimated position/velocity, and elapsed observation age. Cross-attend to the current scene tokens with residual normalization and a feed-forward block. This makes the query, scene context, and neighbor weights change during the gap. Always keep the observed-target summary as a valid token so all-masked scene attention is impossible. Missing neighbors/maps remain masked.
5. **Causal reconstruction.** An MLP predicts acceleration. Update `x_t = x_(t-1) + v_(t-1)*dt + 0.5*a_t*dt^2` and `v_t = v_(t-1) + a_t*dt` using actual timestamps. Continue using predicted states through the gap. No GRU or other recurrent neural cell is required; recursion through estimated physical state is intentional.
6. **Forecast.** At cutoff 40, use the final scene/query representations and estimated position/velocity to produce six 30-step residual trajectories and mode scores. No neighbor observations after cutoff enter this decoder. Preserve the forecast head's depth, width, input dimension, output dimensions, and loss across neural models if claiming the same decoder budget; inspect parameter counts rather than assuming equality.

This is a temporal attention-pooling and Transformer scene-context model with a kinematic update and MLP output heads. It is not an all-Transformer encoder-decoder or a reproduction of a named paper. Its modest size makes it practical; neither expressiveness nor better performance than GRU follows from the architecture label.

Keep comparisons distinct: weighting changes within the fixed GRU backbone; GRU versus scene attention under matched data/decoder/training budgets; and target-only versus target-plus-map versus neighbors. The scene model changes multiple components, so its comparison with distance-GRU cannot isolate learned weighting. If making a weighting-only claim for the scene model, implement equal/distance controls in that same computation; otherwise confine that claim to matched GRU ablations. Report active parameter count and measured latency. Equal decoder capacity does not mean equal total capacity.

Attention returned from the target query refers to **contextualized token slots**: scene self-attention has already mixed information across target, neighbor, and map tokens. Renormalizing only the neighbor slice gives a distribution conditional on query attention falling on a neighbor slot. Report the unnormalized total neighbor-slot attention mass as well. Neither conditional weights nor that mass are direct measures of neighbor contribution or causal importance. Predictive neighbor-removal tests can supplement the plots, with the usual limitation that removal changes the model input.

Social Attention already learns social relevance beyond proximity, so dynamic neighbor relevance itself is established. A terminal-gap vehicle study can investigate that idea in a new experimental setting without asserting algorithmic novelty. [Vemula, Muelling, and Oh, ICRA 2018](https://publications.ri.cmu.edu/social-attention-modeling-attention-in-human-crowds)

## Leakage and interpretation gates

- The allowed information at reconstruction step `t` is the observed target prefix, neighbors through `t`, static map, and earlier estimates. This protocol permits a neighbor observation at the same step `t`; the target estimate is made after that observation arrives. Call this filtering/reconstruction rather than forecasting every hidden step from the pre-gap cutoff alone.
- A causal mask applied only to the final query is insufficient if upstream scene/map tokens have already mixed future neighbor information. Use causal temporal-prefix summaries and recompute scene self-attention at every reconstruction step, or re-encode the complete available scene prefix separately for that step. Never reuse a bidirectional all-41-step scene encoding for earlier gap positions.
- Hidden target position, velocity, heading, target-derived map selection, and normalization frames must not enter inputs. Zero or remove hidden target features before projection, and mask them as keys/values. No hidden-target teacher forcing during training. Ground truth may supervise losses.
- Freeze neighbor IDs and map selection using the last observed target state. Current code does this conservatively. Retain annotation-validity checks at every step and document that this excludes newly appearing neighbors. No future existence flags or future-derived ordering may influence model inputs.
- Split source-overlapping windows together, including all targets and gap variants from each source. Grouped train/validation/test separation matters more than three random seeds on two scenes. Three seeds do not create independent scenes.
- The zero-gap control has 21 samples ending at cutoff; larger gaps shift those 21 samples earlier. Thus comparisons across gap lengths change both staleness and the history interval. Weighting methods remain paired within each gap; do not claim gap length is the only changed input property.
- Full future validity used to define a common evaluation cohort is label-based eligibility, not a model input. It still selects a fully tracked population and limits generalization to real missing tracks.
- Offline annotation availability is not online sensor visibility. Artificially hiding the target while leaving annotation neighbors available is a controlled missing-observation experiment, not validated physical occlusion or deployment safety evidence.

Required invariance checks: changing reconstruction/future labels leaves predictions unchanged; changing neighbors after `t` leaves reconstruction through `t` unchanged; masked garbage has no effect; permuting neighbor order permutes weights and preserves predictions; zero neighbors/maps remain finite; all gap lengths use their documented last observation and timestamps. Verify gradients and a small overfit run before training.

## Claims permitted at each evidence level

| Evidence | Permitted claim | Claim withheld |
|---|---|---|
| Two WOMD fixtures | Parser, shapes, masking, and inference/training smoke checks on real schema | Generalization, real-data superiority, representative subgroup effects |
| Synthetic set with held-out generator scenarios | Engineering behavior and performance under specified synthetic dynamics | WOMD performance, naturally occurring occlusion robustness, real-world safety |
| Registered WOMD subset with verified source-group splits | Comparative performance on that subset and protocol, with sample/group counts and uncertainty | Full WOMD benchmark reproduction, SOTA performance, universal superiority |
| Matched weighting ablations, three seeds, independent held-out groups | Whether learned fusion improves the prespecified 1-second endpoint metric; report negative or mixed results | A claim that learned weights identify causal neighbors or explain behavior |

Use paired differences on the same held-out targets, with uncertainty resampled at the source-group level when enough independent groups exist. Report six-mode minADE/minFDE alongside top-probability ADE/FDE; minimum-over-six gains alone can reflect coverage rather than better selected forecasts. The present mode-classification loss does not establish calibrated probabilities.

For the November 9 midterm, the defensible outcome is a reviewed architecture, audited causal pipeline, real-schema fixture checks, separately labeled synthetic results, and an explicit registered-data status. If independent real data remain unavailable, report the empirical hypothesis as untested. Do not replace that limitation with stronger wording or a rushed named-method reproduction.
