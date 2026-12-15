# Final project presentation speaker notes

## Slide 1: Interaction-aware vehicle position reconstruction and trajectory forecasting under missing observations
Controlled comparison of established compact forecasting mechanisms. The target is known and annotations are artificially withheld.

Primary data source: Ettinger et al., WOMD (ICCV 2021), https://arxiv.org/abs/2104.10133. The report and saved manifests identify the exact registered release, files, target-selection policy and custom task.

## Slide 2: Can neighbors improve a temporarily unobserved vehicle estimate?
The primary hypothesis is learned versus distance weighting at the one-second missing-interval endpoint. Advanced families are exploratory comparisons. The task does not certify physical visibility.

## Slide 3: Every model receives the same target and gap protocol
Indices are inclusive. Actual timestamps drive integration. Twenty-one observations span about two seconds. Gap comparisons also change the earlier observed window.

## Slide 4: Separate source cohorts support fitting and external evaluation
All target instances and masks from a source stay together. Counts identify source-record/track pairs, rather than proven globally unique physical vehicles. The external sample comes from reserved official validation windows. Three seeds do not multiply independent targets.

## Slide 5: Data auditing exposes dependence and selection limits
Multi-track fingerprints identify one overlapping pair within the external cohort and group those windows. Negative screening does not establish independence. The source cap changes population weighting; inverse-inclusion sensitivity addresses only within-source subsampling.

The cache counts serialized records rather than independent traffic events. The hash-based two-target cap changes population weighting without using future motion. A negative trajectory-overlap screen cannot establish source independence.

## Slide 6: Fourteen methods cover distinct mechanism families
These are compact implementations rather than reproductions of named driving systems. Sources: Social Attention, AgentFormer, Scene Informer, Wayformer, TCN, GAT, Perceiver, CVAE, DDPM and DDIM. Full references accompany the report.

Forecasting context: AgentFormer https://arxiv.org/abs/2103.14023; Scene Informer https://arxiv.org/abs/2309.13893; Wayformer https://arxiv.org/abs/2207.05844. Missing-observation context: Liao et al. https://doi.org/10.24963/ijcai.2024/756; Krueger et al. https://doi.org/10.1109/LRA.2022.3196459. These sources establish prior mechanisms; they do not establish our comparative results. The compact implementations are not named-paper reproductions.

## Slide 7: The primary GRU comparison changes the weighting rule
The scorer uses target hidden state, neighbor hidden state and relative position/velocity. Shared parameter shapes do not imply identical loss-connected parameter counts. Source: Social Attention https://arxiv.org/abs/1710.04689

Candidate IDs are fixed using the last observed target state. Invalid candidates receive zero weight; an empty valid set gives zero neighbor context. Conditional scene-token weights are contextualized by previous token mixing and cannot be interpreted as causal physical-agent influence.

## Slide 8: Advanced encoders change how context enters the forecast
TCN: Bai et al. 2018, https://arxiv.org/abs/1803.01271. Graph attention: Velickovic et al. 2018, https://arxiv.org/abs/1710.10903. Latent bottleneck: Jaegle et al. 2021, https://proceedings.mlr.press/v139/jaegle21a.html

The TCN uses depthwise separable causal kernel-3 convolutions with per-time channel normalization. Its 31-state field covers the complete 21-sample target history, but not every early state of a 41-slot neighbor stream. The graph and latent models change context fusion rather than the masking protocol.

## Slide 9: Generative heads produce six unranked future samples
The CVAE uses a learned conditional prior and a separate supervised posterior, 16 latent dimensions, a fixed 10 m residual scale, and beta rising to 0.01 over five epochs. Diffusion uses 32 cosine noise levels and deterministic DDIM sampling with eta zero. Its fixed clean-residual guard is 80 m per coordinate. These are compact conditional generation heads, without a calibrated probability claim. Sources: Sohn et al. 2015, https://papers.nips.cc/paper/2015/file/8d55a249e6baa5c06772297520da2051-Paper.pdf; Ho et al. 2020, https://arxiv.org/abs/2006.11239; Song et al. 2021, https://arxiv.org/abs/2010.02502; Nichol and Dhariwal 2021, https://proceedings.mlr.press/v139/nichol21a.html

Each generative fit independently trains the same scene-reconstructor architecture; it does not reuse frozen scene-attention weights. The CVAE objective averages normalized forecast-coordinate MSE (10 m residual scale), adds gap MSE in square metres, and averages KL across 16 latent dimensions with the stated beta anneal. It is a weighted surrogate, not a calibrated likelihood. The diffusion objective uses noise MSE plus gap MSE. Six samples are unranked; uniform empirical masses are not learned mode probabilities. Original scored forecast heads remain allocated and computed but have no gradient path to either generative objective.

## Slide 10: A frozen fit phase precedes external scoring
Each neural variant receives three fitted seeds and an 18-epoch budget. Checkpoint selection uses validation point ADE plus nonzero-gap endpoint error. The external partition does not select architecture, epochs, or a favorable sample bank. Family comparisons beyond the primary weighting contrast are exploratory. Fixed per-example generative seeds preserve sampling under batching and reordering.

Architecture selection compares twelve fitted neural variants by mean three-seed validation utility before external scoring; CV and CA are external references rather than fitted selection candidates. The method suite and five supplementary controls were also predeclared. The original weighting contrast is primary; the other comparisons are exploratory. Matching width, heads and epochs does not match active capacity, objective scale, optimization quality or runtime.

## Slide 11: The primary interval does not resolve a clear direction
This is the primary contrast; the other predeclared comparisons are exploratory. The interval is conditional on retained source groups and the fitted seed set. It does not establish universal WOMD behavior.

The primary estimate uses 561 source-record/track target instances in 284 detected source groups. Average matched errors over the three fitted seeds before the 2,000-draw source-group bootstrap. Interpret the interval and declared sign together rather than treating the point ranking as a confirmed benefit. This is separate from the earlier development-pilot result.

## Slide 12: External 1 s gap results for physical and recurrent controls
All values are in metres and average fitted seeds. Physical controls have one path, while learned methods have six. Ranked point forecasts use the highest-logit path. This family summary does not replace the prespecified paired uncertainty analysis. Discuss exact differences without interpreting every nominal ranking as a significant effect.

Three fitted seeds are repeated model fits, not three times as many traffic scenes. Oracle minima choose complete candidate paths and may choose different modes for ADE and FDE. Physical baselines use K=1 and learned methods K=6. Point forecasts and oracle coverage answer different questions; seed SD and full per-example rows are retained in the report/exports.

## Slide 13: Advanced and generative families have different tradeoffs
The generative point forecast averages six unranked samples. Oracle minADE can improve through candidate coverage even when point prediction worsens. The report retains per-seed variation, energy score, sample dispersion and fixed first-sample errors. A method can therefore perform well on one metric and poorly on another.

Scene attention and CVAE have nearly identical one-second point-ADE means; their small descriptive difference does not establish a meaningful separation. Diffusion has worse point and oracle error than CV under this fixed budget. The energy score and sample dispersion accompany accuracy without establishing probability calibration.

## Slide 14: Forecast error changes as the target history becomes stale
The native chart uses point ADE from saved external scores. Larger gaps shift the 21-sample observed target history earlier. The learned-method lines average three fitted seeds, while CV uses one deterministic path. The same target cohort appears within every gap, but history content changes between gaps.

The native chart treats the four gap settings as categories, so equal horizontal spacing does not imply equal elapsed-time differences or justify slope comparisons. The report figure uses numeric gap spacing. Each larger gap also shifts the entire observed target window earlier, changing history content as well as staleness.

## Slide 15: Motion and sampling sensitivity change the measured population
Moving means speed at least 1 m/s at observed index 20. This stratum is stable across gap settings. Inverse-inclusion weights address the two-vehicle source cap within sampled records. They do not correct convenience-shard sampling, the complete-label rule, or undetected event dependence.

At the one-second gap, slow/stationary strata contain 330 target instances and 204 source groups; moving strata contain 231 instances and 154 groups. Source groups may occur in both strata. Inverse-inclusion weights correct only target subsampling inside retained source records, not convenience-shard selection, invalid-label exclusions or hidden source dependence.

## Slide 16: Context sensitivity and computation accompany accuracy
The neural architecture for the five retrained context settings is selected among the twelve trainable variants using mean validation utility before external scores. CV and CA remain comparison baselines, rather than fitted selection candidates. These exploratory ablations retain source/target cohorts. Runtime includes actual sampling. Shared width and epochs do not equalize capacity or compute. Loss-connected counts indicate gradient-tensor presence, not parameter importance.

The validation-selected neural architecture is Scene attention. The five retrained controls have three seeds each and retain targets, masks and source groups. Their uncertainty analysis is an exploratory five-test Holm family, separate from the twelve neural-minus-CV point-ADE comparisons. Local timing is median batch time for batch size 64, 2 CPU threads, 3 warmups and 10 repeats, with fitting jobs inactive. Loss-connected counts mean autograd gradient-tensor presence for the actual objective on the audit batch, including zero-valued gradients; they are not parameter-importance scores or a proof of reachability for every example.

## Slide 17: Replayed cases expose remaining failure modes
The first case has the largest CV gap-end error. The second is the middle lexical scenario/target ID among index-20-moving targets, excluding the first. Shading marks the one-second reconstruction gap; later errors compare point forecasts. Vertical scales differ. The validation-selected architecture and seed 0 were fixed for illustration. Cases are not selected merely to demonstrate a learned-model gain. Removing neighbors changes the input distribution. Contextualized attention weights do not identify causal importance of individual vehicles.

## Slide 18: The completed study answers a bounded empirical question
The completed comparison makes no algorithmic-novelty, named-model-reproduction, physical-occlusion safety, uncertainty-calibration or faculty-acceptance claim. Full primary references accompany the final report.

Six readable professor comments are addressed with evidence. One collapsed additional comment and the unreleased final rubric cannot be certified as resolved. No course submission or faculty acceptance is claimed.

