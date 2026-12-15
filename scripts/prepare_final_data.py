"""Prepare immutable final fit/tune and external-test datasets from pinned data.

New training_20s shards00004-00019 use ID-hash80/20 train/validation assignment.
The reserved official9s validation shard is external test only. Target IDs are
sampled at most2/source without motion priority. All4 masks stay together.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import is755_motion.data as data
from is755_motion.overlap import TrajectoryOverlapAudit


def digest(seed, *values):
    return hashlib.sha256((str(seed) + ":" + ":".join(map(str, values))).encode()).hexdigest()


def distribution(values):
    array = np.asarray(values)
    return {"count": len(values), "mean": float(array.mean()) if len(array) else None,
            "median": float(np.median(array)) if len(array) else None,
            "p90": float(np.percentile(array, 90)) if len(array) else None,
            "moving_at_least1mps": int((array >= 1).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, default=Path("artifacts/final_sources_download.json"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/registered"))
    parser.add_argument("--external", type=Path, default=Path("data/registered/validation/validation.tfrecord-00000-of-00150"))
    parser.add_argument("--output-prefix", type=Path, default=Path("data/processed/womd_final"))
    parser.add_argument("--seed", type=int, default=7552026)
    parser.add_argument("--targets-per-source", type=int, default=2)
    parser.add_argument("--neighbor-cap", type=int, default=8)
    parser.add_argument("--map-point-cap", type=int, default=32)
    args = parser.parse_args()
    outputs = {cohort: Path(str(args.output_prefix) + suffix + ".npz") for cohort, suffix in [("train20s", "_train"), ("external9s", "_external")]}
    if any(path.exists() for path in outputs.values()):
        raise FileExistsError("Final datasets are immutable; choose a new --output-prefix for another cohort or context variant")
    if args.targets_per_source != 2 or args.neighbor_cap not in (8, 16) or args.map_point_cap not in (32, 64):
        raise ValueError("Frozen final protocol:2targets/source; context8/16neighbors and32/64map points")
    data.NEIGHBORS, data.MAP_POINTS = args.neighbor_cap, args.map_point_cap
    source_manifest = json.loads(args.source_manifest.read_text())
    expected_sources = {f"training_20s.tfrecord-{index:05d}-of-01000" for index in range(4, 20)}
    if len(source_manifest["files"]) != 16 or {Path(source["object"]).name for source in source_manifest["files"]} != expected_sources:
        raise ValueError("Frozen final cohort requires exactly official20s shards00004-00019")
    paths = []
    for source in source_manifest["files"]:
        path = args.raw_dir / "training_20s" / Path(source["object"]).name
        if path.name in {f"training_20s.tfrecord-{index:05d}-of-01000" for index in range(4)}:
            raise ValueError("Development-pilot sources cannot enter final fit/tune")
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if sha != source["sha256"]:
            raise ValueError(f"Frozen source checksum mismatch: {path}")
        paths.append((path, "train20s", sha))
    with args.external.open("rb") as stream:
        external_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if external_sha != "272260d9e724f429fd41ede3bbbb4776a6eb08aa419486317f6a2896205d3e18":
        raise ValueError("External source does not match the frozen reserved official validation shard")
    paths.append((args.external, "external9s", external_sha))
    audit = TrajectoryOverlapAudit()
    rows, inventory, excluded, sources = [], [], [], []
    seen = {"train20s": set(), "external9s": set()}
    for path, cohort, sha in paths:
        records = 0
        for records, payload in enumerate(data.iter_tfrecord(path), start=1):
            try:
                scene = data.parse_scenario(payload)
            except ValueError as error:
                if "timestamp/track length mismatch" not in str(error):
                    raise
                excluded.append({"source": str(path), "cohort": cohort, "record_index": records-1, "reason": str(error)})
                continue
            sid, times = scene["scenario_id"], scene["timestamps"]
            duration = float(times[-1] - times[0])
            if cohort == "train20s" and (duration < 18 or len(times) < 181):
                excluded.append({"source": str(path), "cohort": cohort, "record_index": records-1, "reason": "Not an approximately20s original record"})
                continue
            if sid in seen[cohort]:
                raise ValueError(f"Duplicate Scenario ID within cohort: {sid}")
            seen[cohort].add(sid)
            split_draw = int(digest(args.seed, "split", sid)[:16], 16) / 16**16
            split = ("train" if split_draw < .8 else "val") if cohort == "train20s" else "test"
            audit_index = audit.add(scene, cohort, split)
            eligible = [track for index, track in enumerate(scene["tracks"]) if track["type"] == 1
                        and index != scene["sdc_index"] and track["valid"][:71].all()]
            selected = sorted(eligible, key=lambda track: digest(args.seed, "target", sid, track["id"]))[:2]
            selected_ids = {track["id"] for track in selected}
            metadata = {track["id"]: float(np.linalg.norm(track["states"][20, 2:4])) for track in eligible}
            examples, scene_audit = data.build_examples(scene, split=split, group_id=sid, target_ids=selected_ids)
            sampling_weight = len(eligible) / len(selected) if selected else 0
            for example_index, example in enumerate(examples):
                speed = metadata[int(example["target_ids"])]
                example.update(source_kind=cohort, sample_weight=np.float32(sampling_weight),
                               sampling_probability=np.float32(len(selected)/len(eligible)),
                               eligible_targets_in_source=np.int64(len(eligible)),
                               moving_at_index20=np.bool_(speed >= 1), speed_at_index20=np.float32(speed),
                               neighbor_count_before_cap=np.int64(scene_audit["neighbor_counts"][example_index]),
                               _audit_index=audit_index)
                rows.append(example)
            inventory.append({"scenario_id": sid, "cohort": cohort, "record_index": records-1,
                              "source_file": str(path), "audit_index": audit_index, "split": split,
                              "duration_seconds": duration, "time_steps": len(times), "tracks": len(scene["tracks"]),
                              "vehicle_tracks": sum(track["type"] == 1 for track in scene["tracks"]),
                              "eligible_targets": len(eligible), "selected_targets": len(selected),
                              "all_eligible_speed20": list(metadata.values()),
                              "selected_speed20": [metadata[track["id"]] for track in selected],
                              "neighbor_cap_truncated_examples": scene_audit["neighbors_truncated"]})
        sources.append({"path": str(path), "cohort": cohort, "sha256": sha, "bytes": path.stat().st_size,
                        "records": records, "all_tfrecord_crc32c_verified": True})
        print(f"Prepared {path.name}: {records} records; {len(rows):,} cumulative examples", flush=True)
    groups, quarantined, overlap = audit.finish()
    for row in rows:
        row["group_ids"] = groups[row["_audit_index"]]
    retained = [row for row in rows if row["_audit_index"] not in quarantined]
    for record in inventory:
        record.update(group_id=groups[record["audit_index"]], quarantined=record["audit_index"] in quarantined)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    audit_path = Path(str(args.output_prefix) + ".overlap.json")
    audit_path.write_text(json.dumps(overlap, indent=2) + "\n")
    for cohort, output in outputs.items():
        cohort_rows = [row for row in retained if row["source_kind"] == cohort]
        if not cohort_rows:
            raise ValueError(f"No retained examples in {cohort}")
        arrays = {key: np.asarray([row[key] for row in cohort_rows]) for key in cohort_rows[0] if key != "_audit_index"}
        assert arrays["neighbors"].shape[1:] == (41, args.neighbor_cap, 6)
        assert arrays["maps"].shape[1:] == (args.map_point_cap, 4)
        assert np.all(arrays["target"][~arrays["target_valid"]] == 0)
        assert np.all(arrays["neighbors"][~arrays["neighbors_valid"]] == 0)
        np.savez_compressed(output, **arrays)
        records = [record for record in inventory if record["cohort"] == cohort and not record["quarantined"]]
        splits = sorted(set(arrays["split"]))
        manifest = {"protocol": "final registered WOMD source-record experiment with reserved official-validation external test",
                    "source_kind": cohort, "fixture_only": False, "synthetic": False,
                    "development_pilot_sources_used": False, "seed": args.seed,
                    "sources": [source for source in sources if source["cohort"] == cohort],
                    "source_records_scanned": sum(source["records"] for source in sources if source["cohort"] == cohort),
                    "retained_valid_source_records": len(records),
                    "contributing_source_groups": len(set(arrays["group_ids"])),
                    "groups_by_split": {split: len(set(arrays["group_ids"][arrays["split"] == split])) for split in splits},
                    "source_records_by_split": dict(Counter(record["split"] for record in records)),
                    "examples_by_split": {split: int((arrays["split"] == split).sum()) for split in splits},
                    "targets_by_split": {split: int((arrays["split"] == split).sum()) // 4 for split in splits},
                    "examples": len(cohort_rows), "selected_targets": len(cohort_rows)//4,
                    "all_eligible_targets": sum(record["eligible_targets"] for record in records),
                    "total_tracks": sum(record["tracks"] for record in records),
                    "total_vehicle_tracks": sum(record["vehicle_tracks"] for record in records),
                    "all_eligible_speed_at_observed_index20": distribution([speed for record in records for speed in record["all_eligible_speed20"]]),
                    "selected_speed_at_observed_index20": distribution([speed for record in records for speed in record["selected_speed20"]]),
                    "selection": "at most2eligible vehicles/source by SHA256(seed:target:scenario_id:track_id); all4masks; no motion priority",
                    "sample_weight": "eligible_vehicle_count/selected_vehicle_count in each source; inverse target inclusion probability, repeated consistently across masks",
                    "moving_stratum": "speed>=1m/s at index20, an observed target state common to all4gap settings",
                    "split": "new20s sources:SHA256(seed:split:scenario_id)<.8 train,otherwise validation; reserved official9s validation:testonly",
                    "source_grouping": "shared-moving-trajectory connected components; all crosssplit components quarantined",
                    "overlap_audit": str(audit_path),
                    "excluded_malformed_records": [entry for entry in excluded if entry["cohort"] == cohort],
                    "quarantined_records": [record for record in inventory if record["cohort"] == cohort and record["quarantined"]],
                    "cutoff_index": 40, "history_states": 21, "gap_steps": [0,5,10,20],
                    "future_indices_inclusive": [41,70], "windows_per_record": 1,
                    "neighbor_cap": args.neighbor_cap, "map_point_cap": args.map_point_cap,
                    "neighbor_cap_truncated_examples": sum(record["neighbor_cap_truncated_examples"] for record in records),
                    "array_shapes": {key: list(value.shape) for key,value in arrays.items()},
                    "limitations": ["Convenience shard subset, at most2vehicles/source, and common valid0:70cohort limit population generalization.",
                                    "Inverse-inclusion weights address target subsampling within retained records, not shard or validity-cohort sampling bias.",
                                    "Negative overlap screening does not prove source independence; sparse/static scenes, changed IDs/origins, and sampling can conceal overlap.",
                                    "Source groups and seed repetitions must not be treated as additional independent target examples.",
                                    "Masked annotations do not establish physical occlusion or online detector availability."]}
        output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        csv_records = [{key: value for key,value in record.items() if key not in {"all_eligible_speed20", "selected_speed20"}} for record in inventory if record["cohort"] == cohort]
        with output.with_suffix(".sources.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(csv_records[0])); writer.writeheader(); writer.writerows(csv_records)
        print(json.dumps({"output": str(output), "records": len(records), "groups": manifest["contributing_source_groups"], "targets": manifest["selected_targets"], "examples": len(cohort_rows), "splits": manifest["examples_by_split"]}), flush=True)


if __name__ == "__main__":
    main()
