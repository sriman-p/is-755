# Recovered project memory

Recovered November 8, 2026 for the IS 755 Team Vision project, Vamsi and Sriman. Earlier drafts used Team Clarity; the user-supplied submitted proposal uses **Vision**, which governs the current package.

Current title: **Interaction-Aware Vehicle Position Reconstruction and Trajectory Forecasting under Missing Observations**. This title describes supervised two-dimensional position reconstruction rather than full-state recovery.

## Final study status

The user subsequently requested completion of the whole final project and a broad set of advanced methods. The midterm execution below is historical development evidence; final-study artifacts under `artifacts/final/` govern the final results.

- The retained official cache now contains 56 files, 18,732 serialized records and 18,021,707,031 bytes (16.784 GiB), with official MD5 and all TFRecord CRC checks verified.
- Fresh final fitting/tuning data contain 9,004 examples from 2,251 selected target instances; the reserved official validation sample contains 2,244 examples from 561 selected target instances and 284 contributing source groups. Four observation gaps accompany each target instance. Source-overlap and development-overlap checks are recorded; negative screening does not prove complete independence.
- All 36 main neural fits are complete: twelve learned methods, three seeds, eighteen epochs. Together with constant velocity and acceleration, the main comparison covers fourteen methods, including scene attention, a Transformer hybrid, causal TCN, graph attention, latent attention, conditional VAE and trajectory diffusion.
- The architecture selected on tuning utility before opening external scores is `scene_attention`. Its representative seed-0 checkpoint is `output/models/selected_model_seed0.pt`; its model card records inputs, transforms, selection and limitations.
- Main external scoring is complete. At the one-second gap, mean scene-attention point forecast ADE is 1.189327 m versus 1.841864 m for constant velocity; conditional VAE is nearly tied at 1.189982 m. Diffusion is worse in this compact resource budget. These are results on the defined external subset, not universal method rankings.
- The preserved primary contrast, learned-GRU minus distance-GRU gap-end error at one second, is −0.003572 m, with a 95% source-cluster interval [−0.010235, +0.003186] m. The interval crosses zero; improved learned weighting is not established.
- All fifteen supplementary fits are complete: three seeds each for no neighbors, no maps, and context caps 16/32, 8/64 and 16/64. Secondary external scoring is complete. Inference timing covers all fourteen methods with the same 64 validation examples, three warmups, ten repeats and two CPU threads after training stopped. The final report, executed notebook and saved eighteen-slide presentation are available. Release review status and reviewed hashes are recorded in `docs/final_release_review.md` and `artifacts/final/analysis/final_release_independent_audit.json`; packaging writes `artifacts/final/completion.json` only after approval.
- Final requirements had not been released. Work covers the submitted proposal and six visible feedback comments; the collapsed additional comment and unseen rubric remain unverifiable. No course submission or messaging to faculty was performed.

## Completed midterm execution — historical development evidence

- Cached and verified official WOMD v1.3.1 data: 40 files, 17,567 serialized records, 15.351 GiB. Every file matches official MD5 metadata; all TFRecord length/payload CRC32C checks pass. Cache files remain in `data/registered/`.
- Real pilot: four original `training_20s` shards, 293 inspected records, one malformed record excluded, 292 valid source records, 563 selected target vehicles, 2,252 gap examples. Contributing source groups train/validation/test: 209/39/39; target counts 413/74/76. Group IDs and all masks stay together across splits. The separate official 9-second validation file is reserved.
- Implemented nine methods, including a GRU-free scene-attention primary candidate, six neural controls/ablations, and CV/CA controls. Completed 21 neural fits on real data: seven learned methods, seeds 0/1/2, 12 epochs. Separate synthetic engineering experiment uses 25 epochs and remains separate evidence.
- Primary weighting result: learned-GRU minus distance-GRU one-second gap-end error +0.016597 m, 95% source-cluster bootstrap interval [+0.004820, +0.028236], 39 test source groups. This favors distance weighting on this pilot.
- Scene attention one-second gap: highest-probability forecast ADE 1.171664 m versus CV 1.389761 m; gap-end error 0.232498 m. These are descriptive pilot results. Target-only GRU has lower best-of-six ADE than scene attention, so do not claim universal superiority.
- Report: `output/pdf/IS755_Midterm_Progress_Report.pdf`; executed notebook: `notebooks/IS755_Project.ipynb`; measurements/checkpoints: `artifacts/womd_pilot/`.
- Scientific limitations: first-four-shard convenience sample, one early cutoff per source, two selected targets per source, common valid-0:70 cohort, source-record dependence uncertainty, eight-neighbor cap truncation in 1,656/2,252 examples, annotation masks rather than measured sensor occlusion. No research novelty or SOTA reproduction is established.

The user requested fresh, no-history agent review of each proposed new contribution. Historical claim review, fresh method-choice review, and final independent audit are recorded in `docs/`. At the midterm stage, the user supplied the November 9 progress-report template; the later request expanded work to the complete final project. Detailed final-project instructions had not been released. No course submission or messaging to faculty was performed.

## Sources inspected

| Source | Verified identifier or local path | Useful context |
|---|---|---|
| Submitted proposal | `/Users/sriman/Downloads/IS755_ProjectProposal_Vision (1).pdf` | Three-page proposal; known-target reconstruction, three-second forecast, six predicted modes, GRU/equal/distance/learned weighting, 0/0.5/1/2 s gaps, three seeds proposed. |
| Professor feedback | The three image attachments supplied with this chat | Six readable comments; an additional methods comment is collapsed. |
| Course syllabus | `/Users/sriman/Downloads/Syllabus IS 755 (1).pdf`, pages 9-10 | Tentative Nov 9 progress report, Dec 7 final presentations, Dec 14 final report; explicitly subject to change. No detailed final-project rubric found there. |

The desktop memory database contained no relevant project entries. The related project chats and files used for recovery are listed above. Connected Drive search initially found proposal/pitch materials but no TFRecord training files in the returned results. Search absence did not establish the absence of other data; the subsequent registered-data work is documented in the final manifests.

## Frozen protocol recovered from the factual audit

Prediction cutoff is index 40. For gaps of 0, 0.5, 1, and 2 s, use observed target intervals 20-40, 15-35, 10-30, and 0-20 respectively. The corresponding hidden intervals are empty, 36-40, 31-40, and 21-40. Every model forecasts indices 41-70. All ranges are inclusive; the 21 samples span approximately two seconds.

The target must be a non-SDC vehicle. Use only available target history, neighbor prefixes, and static map information at each reconstruction step. Do not feed withheld target coordinates, later neighbor observations, future existence flags, or future-derived coordinate frames. Keep scenarios/source-overlapping windows grouped across splits. The primary planned comparison is learned versus distance weighting on one-second-gap endpoint position error.

Two fixtures are suitable for parser/inference smoke tests, not a representative training corpus. Prior audit counts were 83 and 257 tracks, 259 total vehicles, 33 eligible non-SDC vehicles valid throughout indices 0-70, with eight moving at the one-second-gap last observation. The separate early pilot used different eligibility and a different stale-observation experiment; its 19-agent scores must not be mixed with the later 33-target protocol.

## Requirements retained

Deliver code, a reproducible real-data processing/training/evaluation path, actual trained checkpoints/results where data permit, error analysis, and a report. Prepare a progress report appropriate for November 9 as well as a research-report artifact. Address professor feedback explicitly; use verified references; explain the compact GRU choice and compare against a compact transformer. Keep any expanded-data experiment and fixture smoke test visibly distinct.

Do not claim state-of-the-art performance, real occlusion recovery, statistically supported generalization from two scenes, or completion of runs that have not actually finished. The current run's output manifests are the authority for newly executed experiments.

## Handover notes

No course submission or email was authorized by this task. No document can establish the contents of the collapsed professor comment without additional evidence.
