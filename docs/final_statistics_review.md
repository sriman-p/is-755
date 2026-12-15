# Final statistical procedure review

Reviewed November 8, 2026, before opening external model predictions or errors. This is a fresh statistical review of `artifacts/final/protocol.json`, the final evaluation/aggregation code, the existing paired-bootstrap helper, and final cohort metadata. It approves the procedure below for this experiment; implementation and numerical outputs still require verification after scoring. It does not revise the frozen training/evaluation runners or the primary contrast.

## Decision

Preserve the predeclared learned-GRU minus distance-GRU **one-second gap-end position error** contrast and its existing 2,000-draw, seed-averaged, paired source-cluster percentile interval exactly.

For the exploratory family, report all **12 neural-minus-CV contrasts in one-second `ade_point`**, with effects in metres, nominal 95% paired source-cluster percentile intervals, and **Holm-adjusted two-sided approximate centered cluster-bootstrap p-values**, using 20,000 draws. Freeze this analysis specification before external errors are opened. This implements the frozen protocol's Holm wording. It is an approximate large-cluster analysis, not an exact randomization test or a finite-sample guarantee.

Bonferroni bootstrap intervals are not intrinsically better calibrated: their multiplicity correction cannot fix a poorly calibrated marginal bootstrap interval. They are unnecessary for the planned table. If simultaneous intervals are additionally desired, the separately labelled basic-bootstrap construction below is acceptable as an asymptotic exploratory supplement; do not substitute it for the primary interval or call nominal intervals simultaneous.

## Units, pairing, and estimand

The external manifest contains 2,244 target/mask rows, 561 selected target/scenario units per gap, and 284 source groups. Four masks of the same target are repeated measurements, not four independent targets. Any accepted overlapping source records belong to the same resampling cluster. Distinct targets or records in that cluster stay together. The source-group definition and overlap audit reduce known dependence; they do not prove independence between different groups.

At a fixed gap and endpoint, let `g = 1,...,G` index source groups, `i = 1,...,n_g` the selected target/scenario units in group `g`, and `s = 0,1,2` the fitted seeds. For method `m`, define the per-target mean error

```text
e_bar[m,g,i] = (e[m,g,i,0] + e[m,g,i,1] + e[m,g,i,2]) / 3.
```

Average the **errors**, not the predicted trajectories. Averaging trajectories would evaluate a different ensemble. For CV, use its single deterministic per-target error without pretending that three duplicated CV entries are independent fits. Define a paired difference `d[m,g,i] = e_bar[m,g,i] - e[CV,g,i]`. Negative values favor the neural method. For the primary comparison, use `e_bar[learned_gru,g,i] - e_bar[distance_gru,g,i]` and the primary endpoint instead.

For one contrast, write

```text
N         = sum_g n_g
S_g       = sum_i d[g,i]
delta_hat = (sum_g S_g) / N.
```

This is the **unweighted selected-target mean difference**. It is not the unweighted mean of source-group means when group sizes differ. The corresponding source-population interpretation, if the sampled groups can be treated as independent draws, is the ratio `E[S_g] / E[n_g]`. The empirical cohort effect itself does not require a population sampling model; the bootstrap uncertainty interpretation does.

The stored `ade_point` rule remains highest-logit trajectory for ranked models and the mean trajectory of six fixed unranked samples for CVAE/diffusion. It is not oracle minimum-of-six error. Mean errors across fitted seeds are conditional on those three fitted models and, for generative models, the fixed sample banks. They do not integrate over unlimited retraining or unlimited generative sampling.

Before calculations, require exact equality of target keys, source-group assignments, gaps, finite endpoint values, and expected seed sets. Reject duplicate target/model/seed keys and missing methods or pairs. Do not use a pairwise intersection that silently changes cohorts. All 12 contrasts use the same 561 target keys and 284 groups at the one-second gap.

## Paired source-cluster resampling

For each bootstrap draw `b`, sample `G` groups independently with replacement from the observed `G` groups. Let `W[b,g]` be a group's integer multiplicity. Keep every selected target and both sides of a contrast together. Calculate

```text
delta_star[b] = (sum_g (W[b,g] * S_g)) / (sum_g (W[b,g] * n_g)).
```

The denominator is the number of selected target units in that draw; it can change across draws. This is exactly the effect of concatenating all targets from the sampled clusters. Use the same multiplicities for the full 12-column difference matrix. This preserves the dependence from the shared CV baseline and paired targets. Holm does not require tests to be independent.

For the existing primary result, retain the implementation's RNG seed 2026, 2,000 draws, target/cluster construction and default NumPy quantile convention. Report its estimate and the 0.025 and 0.975 quantiles of `delta_star`. Do not replace this field with a more favorable interval, more draws, another endpoint, or a family-adjusted result.

For the exploratory nominal 95% intervals, use the 0.025 and 0.975 quantiles of the 20,000 `delta_star` values. These are marginal percentile intervals. Freeze and record the exploratory RNG seed, group ordering, NumPy version/quantile method, and draw count. Preserve draw counts and procedure metadata with the output.

## Approximate null test and Holm adjustment

An ordinary pairs bootstrap is centered near the observed effect. Its sign proportions are **not** a justified generic two-sided null p-value. For each contrast, center the target differences by the overall target mean. In cluster-sum form,

```text
U_g       = S_g - n_g * delta_hat
Z_star[b] = (sum_g (W[b,g] * U_g)) / (sum_g (W[b,g] * n_g))
          = delta_star[b] - delta_hat.
```

The factor `n_g` is essential. Subtracting an unweighted mean of cluster means changes the estimand. For `H0: delta = 0`, use the two-sided approximate bootstrap tail area

```text
k         = count_b(abs(Z_star[b]) >= abs(delta_hat))
p_raw     = (1 + k) / (B + 1),  B = 20,000.
```

The add-one convention prevents zero Monte Carlo estimates; it does not make this an exact test. This is an unstudentized, first-order centered pairs-cluster bootstrap. Its justification requires sufficiently many independent source groups, suitable finite moments, no dominating group, and a nondegenerate sampling distribution. Cluster bootstrap guidance explicitly requires recentering pairs-bootstrap test statistics; this specific ratio formula is the reviewer's algebraic application of that principle to the selected-target mean. See [MacKinnon, Nielsen and Webb, *Cluster-robust inference: A guide to empirical practice*, section 5](https://doi.org/10.1016/j.jeconom.2022.04.001).

Sort all 12 raw p-values: `p_(1) <= ... <= p_(12)`. The Holm-adjusted values in sorted order are

```text
p_Holm_(j) = min(1, max_{k <= j} ((12 - k + 1) * p_(k))).
```

Return adjusted values to the original method order. Use `p_Holm <= 0.05` as the declared exploratory family decision; retain both positive and negative effects and all 12 tests. Missing or non-estimable tests must not silently reduce the family size. Holm controls familywise error under arbitrary dependence **when the input p-values are valid**; here that control is only as accurate as the approximate marginal bootstrap tests. See [Holm (1979)](https://www.jstor.org/stable/4615733) and the [official R `p.adjust` documentation](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html).

Report very small values as bounded by Monte Carlo resolution, never `p = 0`. With 20,000 draws, the smallest raw estimate is `1/20,001`; the binomial Monte Carlo standard error near `0.05/12` is approximately 0.00046. Decisions close to a Holm threshold should be described as Monte Carlo-sensitive. Do not repeatedly change RNG seeds or draw counts until rejection occurs. Any predeclared higher-draw sensitivity should apply to the whole family and retain the original result.

Do not claim that the marginal percentile CI and the Holm-adjusted centered-bootstrap test are inversions of the same procedure. A nominal interval can exclude zero while a Holm test does not reject. Their labels and interpretations must remain distinct.

As an optional supplementary interval, let `a = 0.05/(2*12)` and `q_p` be the empirical `p` quantile of the centered draws `Z_star`. The basic Bonferroni interval is

```text
[delta_hat - q_(1-a), delta_hat - q_a].
```

These 12 intervals have approximate simultaneous 95% coverage only to the extent that their marginal bootstrap coverage is adequate. At 20,000 draws each extreme tail contains only about 42 observations, so Monte Carlo tail uncertainty matters. These are not Holm-adjusted intervals and need not exactly reproduce the absolute-tail test above.

## Ablations, sensitivity analyses, and reporting limits

Select the architecture by the already frozen minimum three-seed validation mean of `ade_point + gap_end_error`, before opening external errors. Evaluate all five predeclared retrained ablations on exactly the same external target keys. Define effects as **ablated minus selected full model**, averaging fitted-seed errors within target first, and resample source groups as above. Validation-only architecture selection preserves separation from external evaluation; it does not identify a universally best architecture.

Report the five ablation effects with nominal paired cluster intervals as exploratory sensitivity results. If inferential p-values are reported for one specified ablation endpoint/gap, use the same approximate procedure and Holm over all five ablations as a separately declared family. Separate family adjustment does not provide 5% familywise error control over the union of the primary, 12-model family, five ablations, and every displayed endpoint/stratum. Additional endpoints, gaps, and subgroup results remain descriptive unless separately specified before scoring. Avoid choosing a subgroup or endpoint because it gives a favorable result.

Inverse-inclusion weighting is a separate eligible-agent sensitivity estimand. For point estimates, use `sum_i w_i*d_i / sum_i w_i`, with seed averaging and pairing first. Do not mix those effects with the unweighted primary/family inference. These weights address target subsampling within sampled records; they do not correct the reserved-first-shard design, continuous-validity selection, or unobserved between-source dependence.

Before interpreting tests, report the cluster-size range and inspect finite draw values, skewness/extremes, and whether a single cluster dominates the effect. Flag degenerate cluster variation rather than manufacturing a p-value. A cluster-robust diagnostic standard error for this ratio is `sqrt((G/(G-1))*sum_g U_g^2)/N`; a zero value requires explicit handling. Do not remove difficult groups merely to obtain narrower intervals. The count 284 is useful but does not establish representativeness or independence.

The primary interval and every exploratory interval describe source-sampling variability conditional on the selected cohort construction, training/tuning data, architecture-selection procedure as realized, fitted seeds, and fixed sample banks. They do not include uncertainty from newly collected training data or newly fitted seeds. Sampling one official-validation shard and using an internal implementation prevents WOMD-wide, official-benchmark, or state-of-the-art claims.

Use wording such as: "In this selected external cohort, the three-fit mean error for method M differed from CV by X m (nominal 95% paired source-cluster interval [L, U]); the exploratory two-sided centered-bootstrap p-value was P, Holm-adjusted over the 12 neural-versus-CV contrasts to Q. Inference is approximate and conditional on the fitted models." State practical effect sizes alongside uncertainty. A non-rejection does not establish equivalence, and even rejection for all 12 contrasts would not establish superiority over every model or population. No algorithmic novelty claim follows from these comparisons.

## Scope of this review

No external model error, prediction table, or ranking was inspected, and no frozen source/runners were edited. This note approves the specified analysis approach, not unseen numerical outputs. The new `scripts/final_statistics.py` remains outside the frozen hash list. Its implementation was independently checked using `tests/test_final_statistics.py`: all **25 constructed-data tests pass**. A separate list-concatenation implementation reproduces its unequal-cluster bootstrap effect, interval, and centered p-value, including a draw count crossing the helper's chunk boundary. Further checks cover source-order invariance, reversal of contrasts, the Monte Carlo p-value floor, Holm's running maximum and full-family size, exact averaging of three seed errors, rejection of duplicate/missing/misidentified matrix rows, nonfinite seed errors, and conservative retention of non-estimable contrasts in the family. These checks exposed and prompted corrections to duplicate-row, degenerate-variation, and nonfinite-value handling. External numerical outputs still need an independent check after the full matrix is complete.
