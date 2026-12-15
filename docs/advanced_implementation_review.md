# Independent advanced-method implementation review

Reviewed 8 November 2026 from a fresh assignment without the earlier design conversation. Scope: `advanced.py`, `generative.py`, and the new context return in `attention.py`, against the prospective requirements in `final_scope_method_review.md`. This reviewer wrote `tests/test_generative.py`; model and final-runner files were not changed. No external-test predictive scores were inspected.

**Verdict: the five new families implement their stated mechanisms and have no identified implementation blocker in the reviewed paths.** They may proceed to the frozen experiment after the separate data, runner, metric-recomputation, and report gates. This verdict establishes software behavior on targeted fixtures; it does not establish comparative accuracy, uncertainty calibration, research novelty, or reproduction of a named published driving system.

## Mechanisms checked

| Family | Actual implementation | Permitted description and limits |
|---|---|---|
| TCN scene | Four residual temporal blocks with kernel width 3 and dilations 1/2/4/8, depthwise temporal kernels, pointwise channel mixing, per-time channel LayerNorm, state/time/validity inputs, followed by target-query scene attention. | A compact causal depthwise-separable TCN with 31-state receptive field. This covers the 21-state target history at its anchor, but does not span every slot of a 41-slot neighbor sequence at cutoff. The optimized explicit FIR was numerically checked against the actual left-padded dilated Conv1d parameters at every dilation, including a nonzero kernel gradient. It is not a complete published TCN application reproduction. |
| Graph attention | Target and currently available neighbors are nodes. Two directed multihead layers use relative position/velocity edge bias and edge values. Every layer updates all valid nodes; the target reads the second layer, with pooled-map fusion. | A compact relative-state graph-attention comparator. A direct derivative check confirmed that one neighbor's first-layer representation depends on another agent. This is distinct from repeating a target-only pooling operation. Final-layer target weights are conditional source weights, not causal influence. |
| Latent attention | Eight learned latent queries cross-attend to target, neighbor-prefix, and map tokens; a latent Transformer block processes the compressed representation; the target-state query cross-attends to the latents. | A compact Perceiver-style bottleneck adaptation, not a reproduction of the full Perceiver architecture or a named forecasting system. Logged neighbor weights describe input compression averaged over latents, not final-output attribution. |
| CVAE | Separate learned conditional diagonal-Gaussian prior and supervised posterior, latent dimension 16, reparameterized posterior sample during the explicit training objective, prior samples during ordinary prediction, residual decoder relative to causal physical continuation. | A conditional latent forecast head on the shared causal reconstructor. The learned conditional prior is an allowed explicit choice differing from the prospective review's simpler fixed-normal recommendation. Both log variances are clamped to [-6,3]. Six samples are unranked; no likelihood or calibrated mode-probability claim is supported. |
| Diffusion | Cosine schedule with 32 stored cumulative noise levels; uniform training timestep, Gaussian forward noising of a normalized 60-coordinate residual, context/time-conditioned MLP epsilon prediction, complete 32-level DDIM reverse chain with eta=0 from the per-example Gaussian bank. | A conditional MLP residual-trajectory diffusion head. It uses deterministic full-level DDIM sampling rather than the prospective review's illustrative stochastic DDPM recurrence. This is a declared sampler choice, not a reproduction of MID or MotionDiffuser. |

The CVAE objective was checked by controlled arithmetic: future squared error is averaged over the 60 normalized coordinates; Gaussian KL is averaged over the 16 latent dimensions and examples; gap loss remains squared Euclidean error in m². Forecast residual scale is fixed at 10 m. Beta is `0.01 * min(epoch/5, 1)` through `set_training_progress`; the runner must call it with its declared epoch convention. This is a weighted beta-CVAE training surrogate, not an unmodified calibrated ELBO.

The diffusion objective's noised input was checked directly at a prescribed timestep. The terminal cumulative signal fraction is below 0.001, all levels 31 through 0 are used exactly once, and an oracle epsilon function recovers a known clean residual through the full sampler. The schedule is in the model state dictionary. No true held-out future initializes or guides the reverse chain.

## Boundaries and reproducibility

Ordinary generative forward passes were tested with changed future/reconstruction labels, changed reconstruction-validity masks, hidden target garbage, and with all supervision arrays removed. Predictions were identical in both module training and evaluation modes. A posterior hook that raises an exception was never invoked by CVAE prediction; captured decoder latents exactly matched the learned-prior Gaussian draw. Explicit training objectives respond to changed labels and have finite, nonzero gradients through the new head mechanisms and shared reconstructor.

Changing neighbor states and validity after time 35 preserved all reconstruction values through time 35. Masked finite garbage, neighbor permutations, zero/all-missing neighbors, zero/all-missing maps, all four gap lengths, and standalone zero/max-gap training losses passed. The models enforce 41 observation slots, so they cannot silently consume post-cutoff neighbor slots. Existing advanced tests additionally verify irregular timestamps and physical rollout behavior for mixed-gap batches. The new scene-attention context and physical-baseline returns preserve the tested prediction boundaries.

The CPU Gaussian bank is bitwise invariant to global RNG state, batch size, and row ordering when `sample_seed` follows each example. Samples within an example and different seeds produce distinct draws. Model forecasts were invariant under reordering and singleton evaluation within float32 tolerance (absolute 0.0002 m plus relative 0.00002); bitwise equality of floating matrix kernels across batch shapes is not claimed. The production runner remains responsible for deriving seeds from model, fitted seed, scenario ID, target ID, and gap before evaluation. The no-ID fallback deliberately shares a zero-seeded bank between examples and must not be mistaken for the production identity scheme.

Both generative families return six zero compatibility logits and `point_trajectory = trajectories.mean(1)`. The logits are not learned sample probabilities. The final runner must use that mean for `ade_point`/`fde_point`, clearly label the first sample as unranked when reporting `ade_selected`/`fde_selected`, and keep minADE@6/minFDE@6 as oracle coverage. Deterministic scored heads use their top-logit path for the point metric. The final runner and saved-prediction recomputation were outside this source review; those gates are still required.

## Declared limitations and improvements

- Diffusion clamps every reconstructed normalized clean residual coordinate to [-8,8], equivalent to ±80 m around the causal baseline at each forecast coordinate. This is a fixed sampler guard, not a fitted external-label rule. It can truncate genuine tail residuals, bias forecasts and coverage, and place sample mass on the bounds; the bound is not a physical-speed or position guarantee. The report must disclose it beside the diffusion specification. No performance benefit of clipping has been established.
- The generative encoder currently constructs SceneAttention's original scored future head/classifier, whose predictions are replaced by the generative head. Their parameters have no path to the generative training objective, although their forward computations still cost time. Report allocated and loss-connected parameter counts separately and measure actual inference cost. Removing these unused heads/context-only refactoring is a reversible engineering improvement, not necessary to establish the present algorithm; any such change needs the targeted checks rerun before freezing.
- Shared hidden width, rollout, and deterministic head dimensions do not equalize encoder capacity, active parameters, objective scale, or training/sampling compute. Generative head comparisons do not isolate an encoder or neighbor-weighting effect. The primary matched GRU weighting contrast remains separate.
- A nonzero KL, sample dispersion, convergence on a tiny fixture, or passing invariance tests does not establish useful multimodality or calibrated uncertainty. Report training KL/diversity diagnostics and retain negative outcomes. The sample mean can lie between coherent paths.

## Verification evidence

Targeted command: `.venv/bin/python -m pytest -q tests/test_generative.py tests/test_advanced.py tests/test_attention.py`. Result: **36 tests passed, 68 subtests passed, in 1.42 seconds**. The tests include state-dictionary restoration with identical sampled predictions. No large training or external-test evaluation was run by this reviewer.

A separate training-only optimization check used four synthetic fixture examples with a small curved forecast offset, hidden width 8, Adam learning rate 0.01, and 60 updates. Training latent/noise draws were fixed solely for this plumbing check. It demonstrates optimization on these fixtures, not held-out forecasting skill; diffusion in particular can memorize the fixed training noise. Objective values are not comparable between families because their losses differ.

| Family | Initial objective | After 60 updates | Allocated parameters | Parameters with a loss-connected gradient tensor |
|---|---:|---:|---:|---:|
| TCN scene | 2.266924 | 0.037183 | 8,352 | 8,352 |
| Graph attention | 2.181750 | 0.000778 | 8,857 | 8,857 |
| Latent attention | 2.193706 | 0.010016 | 8,641 | 8,641 |
| CVAE | 0.011301 | 0.00000213 | 13,333 | 6,575 |
| Diffusion | 1.084361 | 0.000635 | 15,093 | 8,335 |

The connected count records gradient-tensor presence for this objective, not parameter importance or a guarantee of informative gradients on every dataset. These hidden-width-8 counts are test-fixture measurements, not the final hidden-width-48 model table.

Reviewed implementation SHA-256 values:

```
advanced.py   7e3dac482052a56f8dd302244039c087150a3dbda2478b9a1003866e6b5dd05c
generative.py 72196dbecf8064678aee0be265378d25aaadf0aa7d92f9435e0dfdf4825bf515
attention.py  5772207fc50a10fb91dbf9b1031c986010e7a11a3317fb0efc76705ef7e06c05
```

Any implementation change after these hashes needs relevant regression checks before code/checkpoint freeze. Training completion, checkpoint selection, source-group independence, metrics computed from saved predictions, and report wording remain distinct release gates.
