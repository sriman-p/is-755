# Final independent implementation and claim review

Reviewed November 8, 2026, by a fresh reviewer who began without the earlier design conversation. This review evaluates the files and measured artifacts; it does not certify student authorship, course-rubric compliance, or professor acceptance.

**Final status: PASS within the stated pilot scope. No blocking implementation, data-count, result-table, or report-claim defect remains in the inspected package. The scientific limits below remain material.**

## Evidence independently checked

- Read `src/is755_motion/data.py`, `models.py`, `attention.py`, the preparation/training/analysis/report scripts, manifests, saved prediction rows, and checkpoints.
- Ran the current test suite: **29 tests and 25 subtests passed**.
- Recomputed the prepared NPZ SHA-256: `79e7a7174f0f5ac4eca2c7291e059786a4310f31162c61fadf75f3ad404c7a8a`, matching the experiment configuration and checkpoints inspected.
- Re-read all four pilot TFRecord files, checked their SHA-256 values and every length/payload CRC32C, and reparsed their records. Reconstructed the first source record's selected examples from each file: **32 examples exactly matched all stored fields**.
- Checked all 6,992 final evaluation rows for method/seed/target-mask completeness and duplicates; independently recomputed all grouped summary means.
- Rebuilt the saved seed-0 distance-GRU, learned-GRU, and scene-attention checkpoints and reevaluated 12 held-out rows each. GRU metrics matched saved values exactly; scene-attention differences were below `1e-6` metres from batch arithmetic.
- Reimplemented the primary target/seed pairing and source-group bootstrap independently of the project's bootstrap function; its estimate and interval matched.
- Opened the cited primary publication records and official protobuf schemas. Yab was attempted first but its app executable was unavailable; the available web tool supplied the primary-source checks below.

The cache-wide claim of 40 files, 17,567 serialized records, and 15.351 GiB is supported by `artifacts/womd_cache_verification.json` and the acquisition manifests. This reviewer independently reverified the four pilot source files, rather than repeating the entire 40-file remote-MD5 audit. Serialized records are not a count of independent sources.

## Data and information boundaries

The independent raw-file audit found **293 scanned records, 292 successfully parsed records, 4,702 common-eligible vehicles, and 563 selected source/target units**, producing **2,252 target/mask examples**. The excluded record is index 42 of source shard 00001, scenario `424ff6ebf97676ac`, with a timestamp/track-length mismatch. Excluding the whole record is recorded rather than concealing or guessing alignment.

| Split | Assigned valid source records | Contributing source groups | Source/target units | Target/mask examples |
|---|---:|---:|---:|---:|
| Train | 212 | 209 | 413 | 1,652 |
| Validation | 40 | 39 | 74 | 296 |
| Test | 40 | 39 | 76 | 304 |

Five valid source records have no eligible target. Every selected target has exactly the four masks 0, 5, 10, and 20 steps. Source-group and scenario identities do not cross splits. Target and neighbor values outside their validity masks are zero. Histories contain 21 observed target states; the last observation is index `40-gap_steps`. Forecast supervision remains indices 41–70. Actual timestamps are used in integration.

The protocol does **not** expose withheld target states or forecast labels in the forward pass. Neighbor candidate IDs and map selection use the last observed target frame. Reconstruction at step `t` may use neighbor annotations through `t`, so it is filtering/reconstruction with contemporaneous neighbor information. Forecasts use no neighbor state after index 40. Future target validity defines the eligible label cohort; it is not a model feature or a neighbor/map-selection signal.

The two-target cap uses an ID hash, with no future-speed or maneuver ranking. It still changes the sampling distribution: moving at least 1 m/s at index 30 describes **1,248/4,702 (26.5%)** of eligible vehicles and **239/563 (42.5%)** of selected targets. Sparse sources receive more relative weight. First-four-shard sampling, one early cutoff, a complete-label cohort, fixed neighbor identities, and eight-neighbor/32-map-point caps are material limitations. The neighbor cap truncates 1,656/2,252 examples. IDs prevent sharing derived targets/masks across splits; they do not establish independence between different recorded source segments or distinct physical identity across records.

## Models, controls, and interpretation

**Pass:** the actual `scene_attention` checkpoint is GRU-free. It contains independent state/time embeddings, learned valid-prefix temporal pooling, a Transformer scene encoder, target-query multihead attention, and estimated position/velocity integration. It is neither a temporal Transformer encoder-decoder nor a reproduction of Scene Informer, AgentFormer, or Wayformer. State recursion through physical estimates is not a recurrent neural cell. Supervised reconstruction is two-dimensional position, so the title's use of “position reconstruction” is appropriately precise.

**Pass:** CV and CA are real deterministic controls. CA estimates acceleration by a least-squares velocity/time slope over the final five observed states. The target-only and target-plus-map GRUs distinguish the presence of map context. Equal/distance/learned GRU controls share parameter shapes, inputs, output heads, training data, seeds, optimizer, and epoch budget. The learned scorer adds active capacity; equal allocation does not imply identical active computation. The earlier `transformer` model retains GRUs and must remain labeled a hybrid.

Dynamic weights are recomputed from currently available neighbor motion and the estimated target state; the main model also uses elapsed observation age. Scene query weights refer to **contextualized token slots** after scene self-attention. Conditional normalization over neighbor slots and raw total neighbor-slot attention mass are different quantities. Neither establishes causal neighbor importance. Neighbor removal is a sensitivity diagnostic with a changed input distribution.

The scene model changes several components and total capacity. Its comparison with GRU is exploratory and cannot isolate a weighting mechanism. A weighting-only claim for scene attention would require equal/distance controls within that architecture. The present primary weighting contrast properly remains within the matched GRU family.

## Results and uncertainty

**Pass:** all nine methods have all four test masks; each neural method has fitted seeds 0, 1, and 2, for **21 neural fits**. Deterministic methods are evaluated once. Each method/seed has 304 test examples, with 76 per gap and 39 source clusters. There are no duplicate method/seed/row keys. Seed repetitions do not inflate unique examples.

The independent primary calculation uses the same 76 targets at a one-second gap and matching three-seed sets. It first averages fitted-seed differences within target, then resamples the 39 source-group clusters 2,000 times, retaining targets from a sampled group together:

**Learned GRU minus distance GRU gap-end error = +0.016597 m; 95% source-group bootstrap interval [+0.004820, +0.028236] m.**

The result favors **distance weighting**, contrary to the anticipated learned-weighting benefit. Its absolute size is about 1.7 cm and must be interpreted separately from practical importance. The interval is conditional on this selected dataset and these fitted seeds. It does not include variation over newly retrained models, eliminate possible dependence between different sources, or establish WOMD-wide superiority.

| Method, 1 s gap | Gap endpoint error (m) | Top-ranked forecast ADE (m) | Top-ranked forecast FDE (m) |
|---|---:|---:|---:|
| Constant velocity | 0.247966 | 1.389761 | 2.843005 |
| Constant acceleration | 0.276556 | 1.751363 | 3.818214 |
| Target GRU | 0.280214 | 1.436708 | 2.910464 |
| Target + map GRU | 0.272154 | 1.439578 | 2.952064 |
| Equal GRU | 0.315578 | 1.560688 | 3.178277 |
| Distance GRU | 0.291615 | 1.683158 | 3.430235 |
| Learned GRU | 0.308212 | 1.733553 | 3.534616 |
| Hybrid transformer | 0.327127 | 1.456062 | 2.914755 |
| Scene attention | 0.232498 | 1.171664 | 2.372866 |

Scene attention has lower descriptive one-second-gap ADE than CV by **0.218096 m** in this pilot. This does not show that learned weighting caused the difference or that attention models generally outperform recurrent models. Most GRU social variants do not beat the kinematic or target-only controls here; they cannot support a general interaction-benefit claim. Minimum-over-six ADE/FDE are oracle coverage measures, whereas CV/CA have one path. The top-ranked forecast measures remain necessary, and the mode classifier does not demonstrate calibrated uncertainty. Zero-gap reconstruction errors are undefined.

## Primary-reference checks

The related-work framing is supported at the level claimed: learned social relevance beyond proximity predates this project in [Social Attention](https://arxiv.org/abs/1710.04689); [AgentFormer](https://arxiv.org/abs/2103.14023) models joint social-temporal dependencies; [Scene Informer](https://arxiv.org/abs/2309.13893) combines occupancy/occlusion inference and trajectory prediction; [Wayformer](https://arxiv.org/abs/2207.05844) studies attention-based scene fusion; and [Liao et al.](https://ijcai.org/proceedings/2024/756) address missing observations using reconstruction and physical constraints. These are motivations and precedents, not reproduced benchmark baselines.

The [author-university publication record](https://rst.etit.tu-dortmund.de/en/chair/team/krueger/) supports the title, authors, venue, and year of Recognition Beyond Perception. No detailed full-text architecture claim is certified from that record alone. The [WOMD paper](https://arxiv.org/abs/2104.10133) and official [Scenario](https://raw.githubusercontent.com/waymo-research/waymo-open-dataset/master/src/waymo_open_dataset/protos/scenario.proto) / [Map](https://raw.githubusercontent.com/waymo-research/waymo-open-dataset/master/src/waymo_open_dataset/protos/map.proto) schemas support the dataset context and decoded fields. A schema commit pin would strengthen long-term reproducibility.

## Findings sent for correction

During review, the report/document owner was notified about a duplicate BibTeX key, inconsistent “state”/“position” titles, a report placeholder check that could reject an accurate attribution sentence, ambiguous future-validity wording, stale historical review status, and an incorrect relative figure path in the Markdown export. These were documentation/build findings rather than demonstrated model leakage. The duplicate key was removed; the title now specifies position; training-placeholder checks permit the accurate student-verification attribution; eligibility wording distinguishes labels from inputs; earlier reviews are labeled historical/design-stage snapshots; and the figure path was corrected in both the export and generator.

## Completed report audit

Read `docs/midterm_report.md` and the generated eight-page `output/pdf/IS755_Midterm_Progress_Report.pdf`. Independently checked every displayed number in the nine-model one-second-gap results table, including sample SD across seed means, plus all four displayed gap-ADE rows against the saved per-example data. They match to the report's displayed precision. The runtime and neighbor-removal summaries agree with their JSON artifacts. The primary difference, confidence interval, 39-cluster count, negative-result direction, 21-fit count, K=1 versus K=6 distinction, and descriptive-only scene-attention interpretation are consistent across the PDF and prose.

The report contains the requested significance, background, related work/references, objectives, progress, implementation/data/methods, issues/results, timeline, deliverables, and team-contribution sections. It states the November 9 due date and November 8 preparation date. The title reflects the actual position output. The report does not claim the collapsed additional professor comment is resolved and does not invent completed student contributions. Its data-scale discussion distinguishes cached bytes/records from the processed pilot.

The rendered eight-page contact sheet and the full-resolution results page were inspected. No clipping, overlapping table content, missing result values, or broken glyphs were seen. The result table and limitation text are readable. No unresolved training/result placeholder appears in the final PDF; the remaining student-review status is an intentional attribution limitation.

The report names sampling and capacity limits; this review and the README additionally quantify the cap-induced motion-distribution shift. Broader and motion-stratified evaluation, cross-record dependence checks, context-cap sensitivity, optimization, and stronger external implementations remain substantive final-phase work. Their absence does not invalidate the measured pilot tables, but it prevents stronger generalization claims.

## Bounded-claim verdict

The saved evidence supports a completed, tested **course-scale implementation and comparative registered-WOMD pilot** for known-target position reconstruction and subsequent forecasting under imposed missing annotations. It supports the negative primary learned-versus-distance result and descriptive exploratory scene-attention scores. It does not establish algorithmic novelty, named-system reproduction, official leaderboard comparability, physical-occlusion recovery, online detection performance, causal interaction explanations, representative WOMD effects, or deployment safety.

The expanded data are sufficient to support a measured initial midterm pilot with held-out comparisons; the original two fixtures alone were not. This does not make the pilot representative or establish adequacy for every final-rubric requirement. Scale, selection, optimization, source-dependence, and external-comparison limits remain. An unseen collapsed professor comment and unreleased final rubric cannot be certified as addressed. Student understanding, verified contributions, and adherence to the course's actual AI-use rules require student review. A sound technical audit cannot guarantee a grade or faculty acceptance.
