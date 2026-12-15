# Data and provenance

Registered WOMD v1.3.1 data is retained in `registered/`: 35 regular training
files, one labeled validation file, and twenty original `training_20s` files,
totaling 16.784 GiB across 56 files and 18,732 serialized records. Exact source objects and checksums are recorded in
`artifacts/womd_authenticated_download.json` and
`artifacts/womd_source20s_download.json` and
`artifacts/final_sources_download.json` at the project root. The complete cache
verification is `artifacts/final_cache_verification.json`. These local files
can be reused without another download. Authentication credentials remain in
Google Cloud's standard user configuration outside this repository.

The immutable final data is `processed/womd_final_train.npz` (9,004 fit/tune
examples from 1,163 valid fresh original sources) and
`processed/womd_final_external.npz` (2,244 external examples from the reserved
official validation shard). At most two ID-hash-selected eligible vehicles per
record generate all four gaps. Source/trajectory groups stay together; a shared
external-window pair is clustered. Selection weights and a subgroup defined
from observed index-20 speed are stored as metadata, not model features. See the
adjacent manifests and `docs/data_access.md` for grouping/selection limits.
The development release gate additionally screens all old pilot and fixture
sources against final records: no exact-ID or moving-trajectory match is found.
`artifacts/development_overlap_release_gate.json` records its scope, hashes,
cleared status, and the remaining limits of negative overlap screening.

`python scripts/fetch_final_sources.py` recreates the exact final raw inputs
from pinned official generations when approved Google ADC is available; valid
cached inputs are skipped. `python scripts/prepare_final_data.py` rebuilds final
arrays in a fresh checkout and refuses to overwrite existing final data.

`processed/womd_pilot.npz` preserves the earlier development pilot from four original
approximately 20 s files: 292 valid source records, 563 selected targets, and
2,252 masks, split at the source-record level. One malformed source record is
excluded rather than silently realigned. See its adjacent manifest and
`docs/data_access.md` for exact selection, source grouping, counts, and
limitations. The official 9 s validation file is not used in this pilot.

The two older `raw/` files below are official Waymo repository fixtures copied
from the September 25 research folder. They are **not a training/validation
sample** and are never assigned training splits by fixture preparation.

| File | Scenario | SHA-256 |
| --- | --- | --- |
| `raw/motion_data_one_scenario.tfrecord` | `637f20cafde22ff8` | `953f907b38e009ed5dfd34f8d33c3bfec3f815ddc66e68ac37eda6fec6510be3` |
| `raw/womd_scenario_input.tfrecord` | `ee519cf571686d19` | `a0a714e107038c20054b3d37655bb635da4bd8b542f61439db1de31aea7d4f3b` |

Original source: [official WOMD repository fixtures](https://github.com/waymo-research/waymo-open-dataset/tree/master/src/waymo_open_dataset/utils/testdata).
Field definitions: [Scenario schema](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/protos/scenario.proto)
and [map schema](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/protos/map.proto).
The repository code license and dataset terms are separate. The user completed
the account sign-in/authorization; the agent did not accept dataset terms.
Registered data was subsequently downloaded through the official bucket.

## Rebuild the fixture arrays

```bash
PYTHONPATH=src python -m is755_motion.data \
  data/raw/motion_data_one_scenario.tfrecord \
  data/raw/womd_scenario_input.tfrecord \
  --fixture --output data/processed/womd_fixtures.npz
```

Preparation validates the TFRecord length and payload CRC32C checksums and
records SHA-256 checksums and array shapes in the adjacent manifest. The result
contains 33 non-SDC vehicles valid at indices 0 through 70, each with four
missing-observation settings, for 132 examples. Those examples represent 33
targets in two correlated scenes, not 132 independent scenes.

The fixed cutoff is index 40; forecast labels are indices 41 through 70. A gap
of `d` samples uses 21 target observations at indices `20-d` through `40-d`, then
hides `41-d` through `40`. The nominal gaps are 0, 0.5, 1, and 2 seconds. Actual
timestamp offsets are stored rather than assuming all intervals are identical.

## Array contract

Let `E` denote examples. Features use the last visible target center and heading
as their coordinate frame. Distances are metres and velocities metres/second.

| Key | Shape | Meaning |
| --- | --- | --- |
| `target` | E,41,6 | x,y,vx,vy,sin heading,cos heading; only the 21 visible target states are nonzero |
| `target_valid` | E,41 | Boolean visible-history mask |
| `neighbors` | E,41,8,6 | Neighbor features; invalid positions are zero |
| `neighbors_valid` | E,41,8 | Per-time neighbor annotation availability |
| `neighbor_ids` | E,8 | Frozen candidates, with -1 padding |
| `maps` | E,32,4 | Static lane centerline x,y,tangent x,tangent y |
| `map_valid` | E,32 | Boolean map padding mask |
| `reconstruction` | E,20,2 | Hidden target labels, left aligned, then zero padding |
| `reconstruction_valid` | E,20 | Exactly d true labels |
| `future` | E,30,2 | Target labels after the fixed cutoff |
| `gap_steps` | E | 0,5,10,20 |
| `anchor_velocity` | E,2 | Last visible target velocity in the local frame |
| `relative_times` | E,71 | Real timestamp offsets relative to last visible target state |
| `center`, `rotation` | E,2 and E,2,2 | Local-to-global plotting metadata; global xy = local xy @ rotation.T + center |
| `scenario_ids`, `target_ids` | E | Source identifiers |
| `group_ids`, `split` | E | Source grouping and explicit split labels |

Neighbor IDs are the closest eight tracks within 50 m that have a valid
annotation at the last observed target state. This selection is fixed for the
gap. Candidate future states, hidden target positions, future validity, curated
`objects_of_interest`, and `tracks_to_predict` do not enter model inputs. The
neighbor mask is checked again at every timestep. The map encoder sees only the
32 nearest static lane points. This is a compact context representation; the
manifest reports how often the neighbor cap truncates available candidates.

## Use registered training shards

Obtain authorized vector Scenario shards through the [official download
portal](https://waymo.com/open/download/). Keep the release version, exact object
names, and checksums. The preparation module consumes local TFRecord files;
it does not circumvent authentication or download from unofficial mirrors.

Provide a JSON source-group manifest. Every scenario must map to a source group
and a split; all windows from a shared source segment must stay together:

```json
{
  "actual_scenario_id": {"group_id": "verified_source_segment_id", "split": "train"},
  "another_scenario_id": {"group_id": "another_source_segment_id", "split": "val"},
  "held_out_scenario_id": {"group_id": "held_out_source_segment_id", "split": "test"}
}
```

```bash
PYTHONPATH=src python -m is755_motion.data /path/to/local/shard.tfrecord \
  --group-map /path/to/verified_groups.json --output data/processed/womd_registered.npz
```

The reader rejects missing group assignments, duplicate scenario IDs, malformed
records, and source groups that cross splits. It cannot prove that an invented
or incorrect group ID identifies a true source segment. Audit overlapping
windows before claiming independent held-out evaluation; Scenario IDs alone do
not establish this. A representative registered-data experiment remains
necessary before any conclusion about WOMD predictive performance.
