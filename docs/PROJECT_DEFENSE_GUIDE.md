# Explaining and defending the project

This guide explains the actual implementation. Read the final measured report for results. It does not substitute for understanding the code or establish individual student authorship.

## What is the research question?

Can the available motion of neighboring road users help reconstruct a previously observed vehicle while its latest annotations are withheld, and improve its subsequent three-second forecast? The original primary test compares learned versus distance-based neighbor weights at a one-second gap. The expanded study also compares established model families and checks the effects of removing context or increasing context capacity.

## What is the contribution?

The contribution is an implemented, reproducible comparative study on registered WOMD data, with a precise masking protocol, causal-input checks, source-group splits, explicit baselines, repeated training, and failure analysis. Attention, hidden-agent prediction, graph networks, VAEs, and diffusion already exist. The project does not claim to invent those ideas or reproduce a named state-of-the-art system.

## Why keep the GRU after the professor questioned it?

The GRU controls isolate the weighting question: equal, distance, and learned weights share encoders, output heads, data, and loss. The main comparison also includes a genuine scene Transformer, a causal temporal convolution, graph attention, a latent attention bottleneck, and conditional generative heads. A GRU provides a useful control without being the only implementation choice. The results, rather than complexity, determine which method performs better under this experiment.

## What is dynamic weighting?

For the recurrent learned-weight control, an MLP scores each available neighbor using the target hidden state, neighbor prefix representation, relative position, and relative velocity. A masked softmax normalizes scores over currently available candidates. The model recomputes the scores during the missing interval as the estimated target state and observed neighbor prefixes change. Equal and inverse-distance weights replace that scoring rule in the controlled baselines.

The scene Transformer uses multihead attention over contextualized scene tokens. Those token weights refer to representations that have already exchanged information. Neither kind of attention weight establishes that a particular physical agent caused the target's behavior.

## What information is available at a hidden step?

The target contributes only its 21 observed states ending at the last observed step. At step t, neighbor inputs end at t. Static map points and neighbor identities were selected relative to the target's last observed frame. Hidden target locations never determine coordinate centering, neighbor selection, or an inference input.

Ground-truth hidden positions and future paths supervise training and measure errors. CVAE posterior conditioning and diffusion noising use future labels only inside explicit supervised training objectives. Their ordinary forward methods use the learned prior or fixed noise and ignore labels, including when called in training mode.

## Why is cutoff 40 used when WOMD usually has cutoff 10?

This is a custom offline task. The original 20-second records provide annotations across time. The experiment treats annotations through index 40 as potentially available and withholds the target's terminal interval. The shared forecast covers indices 41–70. Thus some annotations called future under the official benchmark become available observations in this later-cutoff experiment. Its scores are not official WOMD leaderboard scores.

## How are data leakage and repeated samples handled?

All target instances and four masks from a source record stay in one split. Original source records separate fitting from tuning; the reserved official validation shard supplies external evaluation. A moving-trajectory audit detects overlapping windows and clusters them. The earlier pilot and fixtures were screened against final sources. Model and checkpoint selection use validation utility before external scores open.

Mask versions and training seeds are repeated measurements, not additional independent vehicles or scenes. The bootstrap resamples detected source groups after averaging the matched fitted-seed errors. Negative overlap screening does not prove complete source independence, so that uncertainty remains explicit.

## What does the two-target cap change?

The target IDs are selected by a fixed hash rather than by future motion or model performance. However, selecting at most two vehicles per source gives sparse sources more weight. It changes the moving-vehicle distribution even without motion-based selection. The main estimand is the selected cohort. Inverse-inclusion weighting is a separate sensitivity analysis toward eligible vehicles within the sampled source files. The study still does not represent all of WOMD.

## How are six-mode models compared fairly with constant velocity?

Every method has a declared point forecast. Ranked neural models use the path with highest logit; unranked generative models use the mean of six fixed samples; kinematic controls use their single path. The report separates these point errors from oracle minADE/minFDE. The oracle metrics use K=6 for learned models and K=1 for kinematic methods, and may select different complete paths for ADE and FDE. They never switch modes independently at each future timestep.

The first sample of an unranked generator is labeled as such, never as the highest-probability path. The finite-distribution energy score supplies an additional forecast-distribution measure without claiming calibrated uncertainty.

## What makes the advanced implementations distinct?

- The TCN uses actual dilated causal convolutions with a 31-state receptive field.
- The graph model passes learned relative-state messages over two graph-attention layers.
- The latent model compresses agent-prefix and map tokens through eight learned latent queries, then performs latent self-attention and query readout.
- The conditional VAE learns both a future-conditioned posterior and a causal-context-conditioned prior, with a 16-dimensional latent variable.
- The diffusion head learns epsilon on a normalized residual trajectory and samples through a full 32-step cosine-schedule DDIM chain. Its fixed ±80 m clean-residual clamp is disclosed.

These are compact family comparators. Their encoder capacities, loss functions, and inference costs differ. Matching the epoch/update budget does not make them fully tuned or compute-matched reproductions of published systems.

## How should positive or negative results be explained?

Report the saved result in its declared direction and units. Preserve the original learned-versus-distance result even if an advanced family has lower point error. An exploratory family comparison changes several architectural or objective choices and cannot identify one causal mechanism. A context-free validation winner legitimately yields zero-effect neighbor-removal controls. Do not change eligibility rules or select a different model after seeing external results.

## What remains outside the experiment's claims?

The experiment does not validate physical camera occlusion, online tracker latency, collision avoidance, closed-loop driving, calibrated probability estimates, or deployment safety. The limited source subset, complete-label cohort, fixed optimization budget, context caps, and residual dependence limit generalization. A final project can be technically complete while stating these scientific limits.

## How should team contributions be described?

The submitted proposal assigns Sriman data preparation, baselines, and evaluation, and Vamsi encoders, model training, and related work, with shared cross-review, interpretation, and presentation.
