"""Freeze a small registered WOMD training_20s source-record pilot.

One cutoff per original 20 s Scenario, at most two hash-selected eligible
vehicles, all four observation gaps, and hash-frozen 70/15/15 source-record
splits. Official 9 s validation files are not read or used. Source-record groups
prevent generated-window/target overlap; residual dependence between source
records is not ruled out by IDs alone.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from is755_motion.data import MAP_POINTS, NEIGHBORS, build_examples, iter_tfrecord, parse_scenario


def digest(seed, *values):
    return hashlib.sha256((str(seed) + ":" + ":".join(map(str, values))).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/processed/womd_pilot.npz"))
    parser.add_argument("--seed", type=int, default=7552026)
    parser.add_argument("--targets-per-source", type=int, default=2)
    args = parser.parse_args()
    if args.targets_per_source < 1:
        raise ValueError("targets-per-source must be positive")
    rows, inventory, sources, seen, excluded = [], [], [], set(), []
    raw_speeds, selected_speeds, completeness = [], [], []
    full_target_count, total_tracks, total_vehicles, truncated = 0, 0, 0, 0
    for path in args.inputs:
        if "training_20s" not in str(path):
            raise ValueError("This pilot accepts explicitly identified official training_20s files only")
        with path.open("rb") as stream:
            sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        records = 0
        for records, payload in enumerate(iter_tfrecord(path), start=1):
            try:
                scene = parse_scenario(payload)
            except ValueError as error:
                if "timestamp/track length mismatch" not in str(error):
                    raise
                excluded.append({"source_file": str(path.resolve()), "record_index": records - 1,
                                 "reason": str(error), "action": "exclude whole record; no inferred alignment or padding"})
                print(f"Excluded source record: {error}", flush=True)
                continue
            sid, times = scene["scenario_id"], scene["timestamps"]
            duration = float(times[-1] - times[0])
            if duration < 18 or len(times) < 181:
                raise ValueError(f"{sid}: expected original approximately 20 s record, received {duration:.3f} s/{len(times)} states")
            if sid in seen:
                raise ValueError(f"Duplicate source Scenario ID {sid}")
            seen.add(sid)
            total_tracks += len(scene["tracks"])
            vehicles = [t for t in scene["tracks"] if t["type"] == 1]
            total_vehicles += len(vehicles)
            completeness.extend(float(t["valid"][:71].mean()) for t in vehicles)
            eligible = [t for i, t in enumerate(scene["tracks"]) if t["type"] == 1
                        and i != scene["sdc_index"] and t["valid"][:71].all()]
            full_target_count += len(eligible)
            raw_speeds.extend(float(np.linalg.norm(t["states"][30, 2:4])) for t in eligible)
            # Hash IDs only. No future speed, trajectory, endpoint, or motion class
            # determines which eligible targets enter this throughput-limited pilot.
            selected = sorted(eligible, key=lambda t: digest(args.seed, "target", sid, t["id"]))[:args.targets_per_source]
            selected_speeds.extend(float(np.linalg.norm(t["states"][30, 2:4])) for t in selected)
            split_draw = int(digest(args.seed, "split", sid)[:16], 16) / 16**16
            split = "train" if split_draw < .7 else "val" if split_draw < .85 else "test"
            examples, audit = build_examples(scene, split=split, group_id=sid,
                                             target_ids={t["id"] for t in selected})
            rows.extend(examples)
            truncated += audit["neighbors_truncated"]
            inventory.append({"scenario_id": sid, "source_file": str(path.resolve()),
                              "record_index": records - 1, "time_steps": len(times), "duration_seconds": duration,
                              "tracks": len(scene["tracks"]), "vehicles": len(vehicles),
                              "all_eligible_targets": len(eligible), "selected_targets": len(selected),
                              "selected_target_ids": ";".join(str(t["id"]) for t in selected),
                              "split": split, "source_group_id": sid,
                              "future_only_original_history": audit["future_only_original_history"],
                              "neighbor8_cap_truncated_examples": audit["neighbors_truncated"]})
        sources.append({"path": str(path.resolve()), "sha256": sha256, "bytes": path.stat().st_size,
                        "records": records, "tfrecord_all_crc32c_verified": True})
        print(f"Parsed {path.name}: {records} source records; {len(rows)} accumulated masked examples", flush=True)
    if not rows:
        raise ValueError("No eligible target examples")
    arrays = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
    assert arrays["neighbors"].shape[1:] == (41, NEIGHBORS, 6)
    assert arrays["maps"].shape[1:] == (MAP_POINTS, 4)
    if set(np.unique(arrays["split"])) != {"train", "val", "test"}:
        raise ValueError("The frozen source hash did not populate every split; use more original sources")
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert set(arrays["group_ids"][arrays["split"] == a]).isdisjoint(arrays["group_ids"][arrays["split"] == b])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    def distribution(values):
        return {"count": len(values), "median": float(np.median(values)), "p90": float(np.percentile(values, 90)),
                "mean": float(np.mean(values)), "at_least1mps": int(np.sum(np.asarray(values) >= 1))}
    split_sources = dict(Counter(row["split"] for row in inventory))
    manifest = {"source_kind": "registered official WOMD v1.3.1 training_20s source-record pilot",
                "fixture_only": False, "synthetic": False,
                "status": "custom source-record held-out pilot; not official WOMD challenge evaluation",
                "seed": args.seed, "sources": sources, "source_records": len(seen),
                "source_records_scanned": sum(source["records"] for source in sources),
                "excluded_source_records": excluded,
                "source_grouping": "original approximately 20 s Scenario ID; one cutoff per record; all targets and masks from a record share a split",
                "split_policy": "SHA256(seed:split:scenario_id) fixed thresholds .70/.85; no label stratification",
                "target_selection": f"at most {args.targets_per_source} common-eligible non-SDC vehicles per source, smallest SHA256(seed:target:scenario_id:track_id); no future-motion ranking",
                "cutoff_index": 40, "forecast_indices_inclusive": [41, 70], "observed_history_states": 21,
                "gap_steps": [0, 5, 10, 20], "windows_per_source": 1,
                "neighbor_cap": NEIGHBORS, "map_point_cap": MAP_POINTS,
                "all_eligible_targets": full_target_count, "selected_targets": len(rows) // 4,
                "examples": len(rows), "source_records_by_split": split_sources,
                "contributing_source_records_by_split": {s: len(set(arrays["group_ids"][arrays["split"] == s])) for s in ["train", "val", "test"]},
                "examples_by_split": {s: int(np.sum(arrays["split"] == s)) for s in ["train", "val", "test"]},
                "selected_targets_by_split": {s: int(np.sum(arrays["split"] == s)) // 4 for s in ["train", "val", "test"]},
                "total_tracks": total_tracks, "total_vehicle_tracks": total_vehicles,
                "all_eligible_speed_index30_mps": distribution(raw_speeds),
                "selected_speed_index30_mps": distribution(selected_speeds),
                "all_vehicle_observation_completeness0to70": {"mean": float(np.mean(completeness)), "median": float(np.median(completeness))},
                "neighbor8_cap_truncated_examples": truncated,
                "coordinates": "last observed target center/heading; xy metres, velocities m/s",
                "neighbors": "8 nearest tracks valid at last target observation within50m; candidate IDs fixed before target gap; timestep masks applied",
                "maps": "32 nearest static lane-centerline xy/tangent points",
                "official_9s_validation_used": False,
                "array_shapes": {key: list(value.shape) for key, value in arrays.items()},
                "limitations": ["A small first-four-shard convenience pilot; not a representative dataset sample or powered confirmatory test.",
                                "Only two ID-hash-selected eligible vehicles per source are used for throughput, with no motion-priority selection.",
                                "Source-record splitting prevents sharing generated masks/targets across splits. Scenario IDs alone do not rule out dependence between different source records.",
                                "The common valid-0:70 cohort favors continuously labeled tracks and can overrepresent stationary vehicles.",
                                "Annotation masking does not establish physical occlusion or online detector availability.",
                                "Eight-neighbor/32-map-point caps reduce context."]}
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with args.output.with_suffix(".sources.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(inventory[0]))
        writer.writeheader(); writer.writerows(inventory)
    print(json.dumps({key: manifest[key] for key in ["source_records", "all_eligible_targets", "selected_targets", "examples", "source_records_by_split", "examples_by_split"]}, indent=2))


if __name__ == "__main__":
    main()
