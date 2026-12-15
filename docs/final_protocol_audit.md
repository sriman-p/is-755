# Independent audit of the fresh final experiment protocol

Reviewed November 8, 2026. This reviewer began from the assigned final runners and data without the prior design conversation. This is a separate review of the new final cohort, not a restatement of the earlier pilot review. No external forecast score was computed during this audit.

Status: **PASS to begin the frozen full training suite**. The data, metric, provenance, resume, and preflight regression checks below pass after the runner owner's corrections. This is a protocol release decision, not certification that the 36 final fits or their external results have completed. The evaluator requires every final fit to pass preflight before loading the external NPZ for scoring.

The intended primary protocol contains 14 methods: two deterministic controls and 12 trainable methods, with three fitted seeds per trainable method (36 fits), 18 epochs, batch size 128, hidden width 48, Adam learning rate 0.001, and CPU execution. Checkpoints are selected using only the separate internal validation rows. The external official-validation sample must not select architectures, hyperparameters, budgets, or checkpoints.

## Data checks

The prepared final NPZ files independently pass the existing data loader and the new focused tests. Their SHA-256 digests are `6fd03034b51a82c1c3d7d4fead1d6cf63298cbc7eab33f4c0308e634d3751a1e` (fit/tune) and `2be5114b175575a84c8c90eca1375cf919e45323abd385331cb91a659f7f8a42` (external), as recorded in the dataset-verification artifact.

| Partition | Source groups contributing examples | Selected source/target units | Target/mask rows |
|---|---:|---:|---:|
| Fit | 901 | 1,783 | 7,132 |
| Internal validation | 239 | 468 | 1,872 |
| External | 284 | 561 | 2,244 |

No scenario or source-group identifier crosses these partitions. Every selected target has exactly one row for each gap of 0, 5, 10, and 20 steps; target/mask keys are unique. Group, split, inclusion probability, weight, and the index-20 motion metadata remain constant over a target's four masks. All target and neighbor entries outside validity masks are zero.

Index 20 is an observed target state for all four masks. Its stored velocity norm agrees with `speed_at_index20`; `moving_at_index20` is exactly speed at least 1 m/s. This common observed-state stratum avoids assigning different moving labels solely because a mask changes the last observed anchor. Positive finite inclusion weights are the reciprocal of the target inclusion probabilities. Their per-gap sums recover 18,550 eligible vehicles in the retained fit/tune records and 4,800 in the external records. These are within-record sensitivity weights; they do not correct first-shard sampling or continuous-validity cohort selection.

The preparation manifest scans new 20-second shards 00004–00019 and the reserved official-validation shard. Its overlap audit contains 1,449 parsed records and one accepted pair within the external cohort. The final NPZ uses source groups rather than treating that pair as independent windows. The preparation audit initially omitted the development pilot and fixture sources; this was escalated and corrected by the separate `artifacts/development_overlap_release_gate.json` audit before full training. That artifact reports 294 valid development records versus 1,449 final records, zero exact scenario-ID matches, zero accepted shared-trajectory matches against development, and no final records requiring quarantine. It binds its decision to the same final NPZ digests. This reviewer inspected the artifact and binding; the separate data reviewer performed the raw-file rescan. Negative shared-trajectory screening cannot establish general independence, particularly with changed track IDs/origins or sparse/static scenes.

## Forecast and inference checks

The sample bank seed is the first 15 hexadecimal digits of SHA-256 over `model:fit_seed:scenario_id:target_id:gap_steps`. It is independent of row position, batch size, evaluation order, and context ablation. It changes with fitted seed, model, or gap identity. Existing generative tests separately check that model noise and forecasts preserve per-example identity across batch composition and order.

The independent metric tests use prescribed complete trajectories and independently compute all relevant quantities with NumPy. Ranked forecasts use the highest-logit complete trajectory for both point and selected prediction. The conditional VAE and diffusion forecast use the mean of their six fixed unranked samples as point prediction, retain the first sample as the explicitly unranked selected prediction, and use uniform mass for finite-sample energy scoring. No top-probability interpretation is appropriate for these samples.

Energy score uses Euclidean distance between whole flattened 30-step trajectories, divided by the square root of 30. It does not average a separate two-dimensional energy score over timesteps. The second term includes all ordered sample pairs, including zero diagonal distances. The minimum ADE and minimum FDE are complete-mode oracle measures and may choose different modes. Learned methods have six paths; CV and CA each have one path. Zero-gap reconstruction metrics are undefined and become null in aggregate JSON.

The primary comparison remains learned-GRU minus distance-GRU gap-end error at the nominal one-second gap. The bootstrap first averages matching fitted-seed repetitions within target and then resamples entire source-group clusters, retaining all selected targets from a sampled group together. Repeated fitted seeds do not inflate unique example counts. Weighted sensitivity means also preserve the count of unique target/mask units.

The additional `motion` maneuver field is a heading-relative descriptive heuristic: its turn angle compares future displacement with the local last-observed heading axis. It can vary across masks and is not an independent or target-invariant maneuver ground truth. The index-20 moving stratum is the primary mask-invariant motion breakdown.

## Execution findings and release checks

The first inspection found that resume trusted only the NPZ digest and epoch count. It could silently accept changed hidden width, batch size, learning rate, code, or missing/replaced checkpoint. Evaluation also checked jobs in sequence while scoring them, allowing external predictions before discovering a later missing fit. Arbitrary method/seed subsets could overwrite the main external output. The fit-data gate rejected `test` but did not reject other unexpected split labels. Duplicate method/seed arguments could cause concurrent writes to the same run directory in the suite. Finally, the shared bootstrap rejected seed mismatches but silently omitted target/model keys absent on one side.

The corrected runner seals each completed fit with a canonical training fingerprint over method, seed, ablation, dataset hash, epochs, batch size, width, learning rate, device, thread count, Torch version, and implementation hashes. Those hashes include the shared experiment helpers and suite runner. Completion verification checks the saved configuration against the requested configuration, hashes the checkpoint and output CSVs, and checks checkpoint provenance and selected-epoch metadata. An identical completed job is skipped; a changed request or changed/missing artifact fails closed. Duplicate jobs and invalid budgets are rejected.

Before external loading, main evaluation requires the audited primary cohort and its corresponding external digest, cleared development-overlap release evidence, the exact 14-method/three-seed protocol, a 36-fit suite proof, matching frozen budgets, current code hashes, and every verified fit. The suite proof's fingerprints and checkpoint hashes must match the verified completions. Regression tests demonstrate that a missing final fit fails after examining all preceding fit metadata and before any external NPZ load. Arbitrary partial main runs and secondary ablations cannot use the main-evaluation route. Secondary evaluations require a validation-frozen selected model and all three seeds. Completed prediction rows must cover every requested method/seed/target/mask exactly once before being summarized or written. The final primary wrapper rejects unmatched target/model/seed key sets instead of allowing the shared pilot bootstrap to drop them silently.

Verification results:

- `.venv/bin/python -m pytest -q tests/test_final_protocol.py tests/test_reporting.py`: **41 passed**. These include the 36-fit preflight, late missing fit, stale suite proof, 12 changed training settings, checkpoint/CSV corruption and removal, and unranked semantics even when a head supplies misleading logits or a point field.
- `.venv/bin/python -m pytest -q`: **98 passed, 89 subtests passed**.
- A one-epoch, eight-row, training-only target-GRU run in a temporary directory completed; checkpoint and output seals verified; identical resume safely skipped; changing batch size was rejected. No registered external example was forecast by this smoke check, and the temporary run was removed afterward.
- The frozen `artifacts/final/protocol.json` implementation hashes exactly match the current files; its dataset-verification and development-overlap artifact hashes also match.

These checks read external annotations only to audit data boundaries and metadata; they do not produce external forecasts or compare model quality. The final trained checkpoints and final external prediction tables still require the separate completion/result audit after training.
