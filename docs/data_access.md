# Real-data access and handoff

Registered WOMD v1.3.1 vector Scenario data is now cached locally: 35 training
files, one labeled validation file, and twenty original `training_20s` files.
The total is 18,021,707,031 bytes (16.784 GiB), containing 18,732 serialized
records. This is not a count of independent driving segments. No camera or LiDAR payload package
was requested. Exact object names, local paths, byte counts, and SHA-256 values
are in `artifacts/womd_authenticated_download.json` and
`artifacts/womd_source20s_download.json`, and
`artifacts/final_sources_download.json`. All 56 files match official remote MD5
metadata and every TFRecord length/payload CRC32C; the combined verification is
`artifacts/final_cache_verification.json`. Cached files can be reused without
downloading them again.

Anonymous access initially returned HTTP 403, as recorded in
`artifacts/womd_access_status.json`. After the user authenticated through the
normal Google OAuth flow, authenticated requests succeeded. Google Cloud SDK
592.0.0 was installed from Google's official ARM package and its published
SHA-256 was checked. Credentials are held in the standard Google Cloud user
configuration outside the project, not in project files or the submission.
No dataset terms were accepted by the agent.

## Final fit/tune and reserved external-test cohorts

The final model-selection data uses fresh original `training_20s` shards
00004 through 00019, excluding all four earlier development-pilot shards. These
files contain 1,165 source records. Two whole records with timestamp/track-length
mismatches are excluded, leaving 1,163 valid original sources and 18,550
common-cohort eligible vehicles. ID-only hash sampling selects at most two
vehicles per source, retaining 2,251 targets and 9,004 masked examples.

Training and validation are assigned by a fixed source-ID hash with an 80/20
threshold. All targets and masks from a source stay together. There is no
internal final-test split. The previously reserved official validation file is
used only for external testing: 286 nine-second records, 4,800 eligible vehicles,
561 selected targets, and 2,244 masked examples. External future errors are not
used to choose checkpoints, methods, or hyperparameters.

| Final split | Original valid records | Contributing source groups | Targets | Masked examples |
| --- | ---: | ---: | ---: | ---: |
| Training | 918 | 901 | 1,783 | 7,132 |
| Model-selection validation | 245 | 239 | 468 | 1,872 |
| Official-validation external test | 286 | 284 | 561 | 2,244 |

A conservative raw-trajectory overlap screen detects one external-window pair
with eight matching moving-track IDs and a common 50-step offset. That pair is
kept in one group for clustered evaluation. The screen finds no cross-split
matches, so no record is quarantined for cross-split overlap. A negative screen
does not prove independence: only twelve ID-hash-selected moving tracks per
record are indexed, and changed IDs, map origins, label revisions, sparse/static
scenes, or sampling can conceal shared provenance. The exact evidence and
limits are in `data/processed/womd_final.overlap.json`.

Before release, an additional screen compares **all 294 valid earlier
development records** (the four pilot source shards and both official fixtures)
with **all 1,449 valid final records**. It finds no exact Scenario-ID match and
no moving-trajectory match between development and final data. The release gate
is cleared without changing any immutable dataset. The pinned source/data
checksums and complete scope are in
`artifacts/development_overlap_release_gate.json`.

```bash
PYTHONPATH=src python scripts/audit_development_overlap.py
python scripts/audit_final_data.py
```

The same negative-screen limitations apply. The external set is excluded from
model fitting and model selection; it is necessarily inspected for preprocessing
and provenance. Initial first-record counts/duration metadata was also inspected
before the pilot, without computing external prediction errors or tuning scores.
Do not describe the external raw states as literally never inspected.

The source sampling cap favors sparse scenes. Every example includes inverse
target-inclusion weight `eligible_count/selected_count`; weighted metrics are a
sensitivity analysis alongside the selected-cohort metrics. Those weights do
not remove shard-selection or valid-cohort bias. The moving subgroup is defined
by speed >=1 m/s at index 20, which is actually observed under every gap setting;
motion does not determine target selection. All data remains an annotation
masking experiment, not a physical-occlusion benchmark.

From a fresh archive checkout with approved WOMD access and normal Google ADC:

```bash
python scripts/fetch_final_sources.py
PYTHONPATH=src python scripts/prepare_final_data.py
```

The fetcher pins the exact generations/checksums of sixteen fresh training
sources and the reserved external file, at most 1,801,187,476 bytes. Matching
local files are verified and skipped. The prepared datasets are
`data/processed/womd_final_train.npz` and
`data/processed/womd_final_external.npz`, with adjacent source inventories and
manifests. They refuse overwrite; choose a new output prefix for a separately
declared context ablation. The primary limits are eight neighbors and 32 map
points. `--neighbor-cap 16 --map-point-cap 64` can generate a distinct context
variant without changing the frozen source/target assignment.

The three controlled context variants are prepared separately. Their target
IDs, source groups, splits, labels, weights, and masks match the primary cohort
exactly. Cropping the largest tensors back to eight neighbors and 32 map points
matches every primary array bit for bit:

```bash
PYTHONPATH=src python scripts/prepare_final_data.py --neighbor-cap 16 --map-point-cap 64 \
  --output-prefix data/processed/womd_final_context16_64
python scripts/derive_context_variant.py --neighbor-cap 16 --map-point-cap 32 \
  --output-prefix data/processed/womd_final_context16_32
python scripts/derive_context_variant.py --neighbor-cap 8 --map-point-cap 64 \
  --output-prefix data/processed/womd_final_context8_64
python scripts/audit_final_data.py
```

The larger neighbor cap reduces context truncation from 6,545 to 3,907 fit/tune
examples and from 1,688 to 978 external examples. Context ablations should use
the architecture chosen from model-selection validation and fixed settings;
external results must not choose the architecture or context cap. The audit
writes `artifacts/final_data_verification.json`. The final input/cohort figure
is `output/figures/final_cohort_eda.png`.

## Earlier development pilot

The first real pilot uses only the four original approximately 20 s source
files. It scans 293 source records and excludes one entire record because its
195 timestamps disagree with its tracks' 197 states. It retains 292 valid
source records, with 4,702 eligible non-SDC vehicles. At most two vehicles per
record are selected by a fixed hash of IDs, yielding 563 targets and 2,252
examples across the four missing-observation masks. Target selection does not
prioritize future speed or trajectory. All masks and targets from a source stay
in the same split.

| Split | Original valid source records | Contributing source records | Targets | Masked examples |
| --- | ---: | ---: | ---: | ---: |
| Training | 212 | 209 | 413 | 1,652 |
| Validation | 40 | 39 | 74 | 296 |
| Held-out test | 40 | 39 | 76 | 304 |

Five valid sources have no eligible targets. The split uses fixed SHA-256
thresholds for an intended 70/15/15 allocation, rather than adjusting source
assignment to match labels. One cutoff is generated per original source record.
The official 9 s validation file is retained for future external evaluation and
does not train, tune, or evaluate this pilot. The exact selection and split
manifest is `data/processed/womd_pilot.manifest.json`.

This is a small first-four-shard convenience pilot, not a powered confirmatory
study or official leaderboard evaluation. Grouping by original approximately
20 s record prevents sharing generated masks/targets between splits. IDs alone
do not prove independence between different source records; residual source
dependence remains a limitation.

## Rebuild the registered pilot from the local cache

The portable source archive excludes licensed raw files. Fetch the exact four
frozen official source generations when they are not already cached:

```bash
python -m pip install google-auth requests
python scripts/fetch_pilot_sources.py
```

This command requires approved WOMD access and existing Google ADC only for
uncached inputs. It checks frozen lengths, MD5, and SHA-256, skips valid cached
files, and transfers at most 377,082,789 bytes (360 MiB). Cached sources need
no repeat download. The exact model inputs use eight neighbor slots and 32
map points; these limits are declared in the preparation manifest.

```bash
PYTHONPATH=src python scripts/prepare_real_pilot.py \
  data/registered/training_20s/training_20s.tfrecord-00000-of-01000 \
  data/registered/training_20s/training_20s.tfrecord-00001-of-01000 \
  data/registered/training_20s/training_20s.tfrecord-00002-of-01000 \
  data/registered/training_20s/training_20s.tfrecord-00003-of-01000
python scripts/plot_real_pilot.py
```

The real input/cohort EDA is `output/figures/real_pilot_eda.png`. Of the selected
targets, 239/563 move at least 1 m/s at index 30. The eight-neighbor cap truncates
context for 1,656/2,252 examples. This cap and the common valid-0:70 cohort need
further ablation and population analysis.

To check all cached files against official remote MD5 metadata and both CRC32C
checks in every TFRecord payload:

```bash
PYTHONPATH=src python scripts/verify_cache.py \
  artifacts/womd_authenticated_download.json artifacts/womd_source20s_download.json
```

The verification summary is `artifacts/womd_cache_verification.json`.

## Reproduce the earlier fixture checks

```bash
python scripts/fetch_fixtures.py
PYTHONPATH=src python scripts/audit_data.py \
  data/raw/motion_data_one_scenario.tfrecord data/raw/womd_scenario_input.tfrecord
```

The second command writes `output/figures/fixture_eda.png`, machine-readable
`fixture_eda.json`, and five CSV tables covering per-scene counts, eligible-target
speed/turning/density, vehicle observation completeness, per-target kinematic
errors, and errors aggregated by gap/motion stratum. It uses actual timestamp
offsets. These measurements are descriptive checks of the fixtures; they are
not results from trained-model comparison.

The fixtures have 28 and 141 tracks with no valid original-history states at
indices 0-10 but some later valid states. They must not be treated as already
observed before they appear. For this custom later-cutoff protocol, input
availability is checked at each relevant timestep and neighbor candidates are
frozen using the last visible target state.

These two repository fixtures contain 33 eligible vehicles and only eight
moving targets at index 30. Their 132 masks remain software checks and are
separate from the registered pilot; they are never split into training data.

## Expand the registered study

1. Use the [official Waymo download portal](https://waymo.com/open/download/)
   with the user's own approved access. Dataset terms must be reviewed and
   accepted by the authorized user. No unofficial mirror is required.
2. Download a manageable selection of vector-only **Scenario** training and
   labeled validation files. Record the dataset release, exact bucket object
   names, checksums, and byte sizes. Public challenge test futures are hidden
   and cannot evaluate this custom task.

   The provided downloader probes anonymous official access and stops on a
   denial. After authorized registration and authentication, it can use an
   existing Google Application Default Credentials session:

   ```bash
   python -m pip install google-auth requests
   python scripts/download_womd.py --adc --download --max-gib 15
   ```

   It reserves a labeled validation file, caps total bytes, leaves 5 GiB disk
   free, checks byte counts and available server MD5 values, and records local
   SHA-256 checksums. It does not accept terms, log in, or save access tokens.
3. Inventory local files and create a grouping template:

   ```bash
   PYTHONPATH=src python scripts/make_group_map.py /path/to/scenario.tfrecord \
     --output data/group_map.template.json
   ```

4. Use verified source-segment metadata or a documented overlap audit to fill
   every `group_id` and `split` (`train`, `val`, `test`). Keep overlapping windows
   and all target vehicles from each source group together. Scenario IDs or
   shard filenames alone do not prove independence. The inventory intentionally
   leaves assignments blank; it does not invent source identities.
5. Prepare data with the reviewed mapping:

   ```bash
   PYTHONPATH=src python -m is755_motion.data /path/to/scenario.tfrecord \
     --group-map data/group_map.reviewed.json --output data/processed/womd_registered.npz
   ```

6. Inspect retention, speed/turning/braking diversity, neighborhood density,
   missing annotations, candidate truncation, map coverage, and any overlap
   remaining across splits. Freeze target eligibility and the primary comparison
   before examining held-out test results. Train with three seeds under matched
   budgets, select checkpoints only using validation data, and compare models
   on identical held-out target/mask pairs.

Grouping is enforced mechanically once supplied, but the code cannot verify
that a user-provided ID is a correct source-segment identity. Disclose residual
overlap uncertainty. A scale target such as 5,000 scenarios is a planning
quantity, not a power calculation or a completed-data claim.

## Distribution

The final source archive should exclude raw and processed real-data files by
default. The public fixture download script verifies frozen SHA-256 checksums
before saving; the official site and repository remain the source of the files.
Do not assume that the repository's Apache license for code grants identical
rights to redistribute all dataset content. No registered WOMD files, account
tokens, or credentials belong in the submission archive.

The array schema and input-time safeguards are documented in `data/README.md`.
The experiment masks valid annotations and does not establish physical sensor
occlusion. Offline trajectory labels do not measure online detector latency.
