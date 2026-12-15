"""Strict WOMD Scenario reader and terminal-gap dataset preparation.

The small wire reader deliberately decodes only the published Scenario fields we
use. Unknown fields are skipped. It avoids a TensorFlow installation; TFRecord
length/data CRC32C checks are still mandatory. All positions use metres.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
from typing import Iterator

import numpy as np

try:
    import google_crc32c as _accelerated_crc32c
except ImportError:
    _accelerated_crc32c = None

CUTOFF = 40
HISTORY = 21
FUTURE = 30
GAPS = (0, 5, 10, 20)
NEIGHBORS = 8
MAP_POINTS = 32


def _crc_table() -> tuple[int, ...]:
    out = []
    for n in range(256):
        for _ in range(8):
            n = (n >> 1) ^ (0x82F63B78 if n & 1 else 0)
        out.append(n)
    return tuple(out)


_CRC_TABLE = _crc_table()


def crc32c(data: bytes) -> int:
    if _accelerated_crc32c is not None:
        return _accelerated_crc32c.value(data)
    value = 0xFFFFFFFF
    for byte in data:
        value = _CRC_TABLE[(value ^ byte) & 255] ^ (value >> 8)
    return value ^ 0xFFFFFFFF


def _masked_crc(data: bytes) -> int:
    value = crc32c(data)
    return (((value >> 15) | (value << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def iter_tfrecord(path: str | Path) -> Iterator[bytes]:
    """Stream complete records and reject truncation or either CRC mismatch."""
    with Path(path).open("rb") as stream:
        while header := stream.read(12):
            if len(header) != 12:
                raise ValueError(f"Truncated TFRecord header: {path}")
            size, checksum = struct.unpack("<QI", header)
            if checksum != _masked_crc(header[:8]):
                raise ValueError(f"TFRecord length CRC32C mismatch: {path}")
            if size > 512 * 1024 * 1024:
                raise ValueError("Refusing a Scenario record larger than 512 MiB")
            payload, footer = stream.read(size), stream.read(4)
            if len(payload) != size or len(footer) != 4:
                raise ValueError(f"Truncated TFRecord payload: {path}")
            if struct.unpack("<I", footer)[0] != _masked_crc(payload):
                raise ValueError(f"TFRecord payload CRC32C mismatch: {path}")
            yield payload


def _varint(data: bytes, index: int) -> tuple[int, int]:
    value = 0
    for shift in range(0, 70, 7):
        if index >= len(data):
            raise ValueError("Truncated protobuf varint")
        byte = data[index]
        index += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, index
    raise ValueError("Oversized protobuf varint")


def wire_fields(data: bytes) -> dict[int, list[tuple[int, int | bytes]]]:
    fields: dict[int, list[tuple[int, int | bytes]]] = {}
    index = 0
    while index < len(data):
        key, index = _varint(data, index)
        number, wire = key >> 3, key & 7
        if number == 0:
            raise ValueError("Protobuf field zero is invalid")
        if wire == 0:
            value, index = _varint(data, index)
        elif wire in (1, 5):
            size = 8 if wire == 1 else 4
            value = data[index:index + size]
            index += size
            if len(value) != size:
                raise ValueError("Truncated protobuf fixed value")
        elif wire == 2:
            size, index = _varint(data, index)
            value = data[index:index + size]
            index += size
            if len(value) != size:
                raise ValueError("Truncated protobuf message")
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire}")
        fields.setdefault(number, []).append((wire, value))
    return fields


def _scalar(fields, number, kind="int", default=0):
    if number not in fields:
        return default
    wire, value = fields[number][0]
    expected = {"int": 0, "float": 5, "double": 1}[kind]
    if wire != expected:
        raise ValueError(f"Field {number} expected {kind}, got wire {wire}")
    return value if kind == "int" else struct.unpack("<f" if kind == "float" else "<d", value)[0]


def parse_scenario(payload: bytes, include_map: bool = True) -> dict:
    fields = wire_fields(payload)
    scenario_id = fields.get(5, [(2, b"")])[0][1].decode("utf-8")
    if not scenario_id:
        raise ValueError("Scenario has no ID")
    times = []
    for wire, value in fields.get(1, []):
        if wire == 1:
            times.append(struct.unpack("<d", value)[0])
        elif wire == 2 and len(value) % 8 == 0:
            times.extend(struct.unpack("<" + "d" * (len(value) // 8), value))
        else:
            raise ValueError("Malformed Scenario timestamps")
    times = np.asarray(times, dtype=np.float64)
    if len(times) < 71 or not np.isfinite(times).all() or not (np.diff(times) > 0).all():
        raise ValueError(f"Scenario {scenario_id}: need >=71 strictly increasing timestamps")
    tracks = []
    for _, value in fields.get(2, []):
        track = wire_fields(value)
        states = [wire_fields(s) for _, s in track.get(3, [])]
        if len(states) != len(times):
            raise ValueError(f"Scenario {scenario_id}: timestamp/track length mismatch")
        data = np.zeros((len(times), 6), dtype=np.float64)
        valid = np.zeros(len(times), dtype=bool)
        for index, state in enumerate(states):
            valid[index] = bool(_scalar(state, 11))
            if valid[index]:
                heading = _scalar(state, 8, "float")
                data[index] = [_scalar(state, 2, "double"), _scalar(state, 3, "double"),
                               _scalar(state, 9, "float"), _scalar(state, 10, "float"),
                               math.sin(heading), math.cos(heading)]
        if not np.isfinite(data).all():
            raise ValueError(f"Scenario {scenario_id}: nonfinite track state")
        tracks.append({"id": _scalar(track, 1), "type": _scalar(track, 2), "states": data, "valid": valid})
    lanes = []
    for _, value in fields.get(8, []) if include_map else []:
        feature = wire_fields(value)
        if 3 not in feature:
            continue
        lane = wire_fields(feature[3][0][1])
        points = []
        for _, point in lane.get(8, []):
            p = wire_fields(point)
            points.append([_scalar(p, 1, "double"), _scalar(p, 2, "double")])
        if len(points) >= 2:
            xy = np.asarray(points, dtype=np.float64)
            direction = np.gradient(xy, axis=0)
            direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-8)
            lanes.append(np.concatenate([xy, direction], axis=1))
    return {"scenario_id": scenario_id, "timestamps": times, "tracks": tracks,
            "sdc_index": _scalar(fields, 6, default=-1),
            "map": np.concatenate(lanes) if lanes else np.zeros((0, 4))}


def local_states(states: np.ndarray, center: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    out = states.copy()
    out[..., :2] = (out[..., :2] - center) @ rotation
    out[..., 2:4] = out[..., 2:4] @ rotation
    heading_xy = np.stack([out[..., 5], out[..., 4]], axis=-1) @ rotation
    out[..., 4], out[..., 5] = heading_xy[..., 1], heading_xy[..., 0]
    return out


def build_examples(scenario: dict, split: str = "fixture", group_id: str | None = None,
                   target_ids: set[int] | None = None) -> tuple[list[dict], dict]:
    """Create a common 0:70-valid cohort, then hide each terminal target gap.

    Neighbor IDs and map points are fixed using the last observed target frame.
    No target hidden labels, future states, curated interest flags, or future
    validity are used to construct inputs. Future validity selects labels only.
    """
    tracks = scenario["tracks"]
    eligible = [i for i, t in enumerate(tracks) if t["type"] == 1
                and i != scenario["sdc_index"] and t["valid"][:71].all()]
    if target_ids is not None:
        eligible = [i for i in eligible if tracks[i]["id"] in target_ids]
    examples = []
    audit = {"scenario_id": scenario["scenario_id"], "tracks": len(tracks),
             "eligible_targets": len(eligible), "moving_targets_index30": 0,
             "future_only_original_history": int(sum(not t["valid"][:11].any() and t["valid"][11:].any() for t in tracks)),
             "neighbor_counts": [], "neighbors_truncated": 0,
             "duration_seconds": float(scenario["timestamps"][-1] - scenario["timestamps"][0])}
    for index in eligible:
        track = tracks[index]
        audit["moving_targets_index30"] += int(np.linalg.norm(track["states"][30, 2:4]) >= 1)
        for gap in GAPS:
            last = CUTOFF - gap
            start = last - HISTORY + 1
            anchor = track["states"][last]
            center = anchor[:2]
            cosine, sine = anchor[5], anchor[4]
            rotation = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float64)
            target = np.zeros((41, 6), dtype=np.float32)
            target_valid = np.zeros(41, dtype=bool)
            target[start:last + 1] = local_states(track["states"][start:last + 1], center, rotation)
            target_valid[start:last + 1] = True
            candidates = [(float(np.linalg.norm(other["states"][last, :2] - center)), other["id"], j)
                          for j, other in enumerate(tracks) if j != index and other["valid"][last]]
            candidates = sorted(candidates)
            nearby = [candidate for candidate in candidates if candidate[0] <= 50.0]
            audit["neighbor_counts"].append(len(nearby))
            audit["neighbors_truncated"] += int(len(nearby) > NEIGHBORS)
            neighbors = np.zeros((41, NEIGHBORS, 6), dtype=np.float32)
            neighbors_valid = np.zeros((41, NEIGHBORS), dtype=bool)
            neighbor_ids = np.full(NEIGHBORS, -1, dtype=np.int64)
            for slot, (_, neighbor_id, j) in enumerate(nearby[:NEIGHBORS]):
                other = tracks[j]
                mask = other["valid"][start:41]
                neighbors[start:41, slot] = local_states(other["states"][start:41], center, rotation)
                neighbors[start:41, slot][~mask] = 0
                neighbors_valid[start:41, slot] = mask
                neighbor_ids[slot] = neighbor_id
            maps = np.zeros((MAP_POINTS, 4), dtype=np.float32)
            map_valid = np.zeros(MAP_POINTS, dtype=bool)
            if len(scenario["map"]):
                static = scenario["map"].copy()
                static[:, :2] = (static[:, :2] - center) @ rotation
                static[:, 2:4] = static[:, 2:4] @ rotation
                order = np.argsort(np.linalg.norm(static[:, :2], axis=1), kind="stable")[:MAP_POINTS]
                maps[:len(order)] = static[order]
                map_valid[:len(order)] = True
            reconstruction = np.zeros((20, 2), dtype=np.float32)
            reconstruction_valid = np.zeros(20, dtype=bool)
            if gap:
                reconstruction[:gap] = (track["states"][last + 1:41, :2] - center) @ rotation
                reconstruction_valid[:gap] = True
            future = ((track["states"][41:71, :2] - center) @ rotation).astype(np.float32)
            examples.append({"target": target, "target_valid": target_valid,
                             "neighbors": neighbors, "neighbors_valid": neighbors_valid,
                             "neighbor_ids": neighbor_ids, "maps": maps, "map_valid": map_valid,
                             "reconstruction": reconstruction, "reconstruction_valid": reconstruction_valid,
                             "future": future, "gap_steps": np.int64(gap),
                             "anchor_velocity": (anchor[2:4] @ rotation).astype(np.float32),
                             "relative_times": (scenario["timestamps"][:71] - scenario["timestamps"][last]).astype(np.float32),
                             "center": center.astype(np.float64), "rotation": rotation.astype(np.float64),
                             "scenario_ids": scenario["scenario_id"], "target_ids": np.int64(track["id"]),
                             "group_ids": group_id or scenario["scenario_id"], "split": split})
    return examples, audit


def prepare(paths: list[Path], output: Path, fixture: bool = False, group_map: dict | None = None) -> dict:
    if not fixture and not group_map:
        raise ValueError("External training data requires --group-map with source group IDs and train/val/test assignments; scenario-only random splitting is unsafe for overlapping WOMD windows")
    groups = {}
    for scenario_id, entry in (group_map or {}).items():
        if entry.get("split") not in {"train", "val", "test"} or not entry.get("group_id"):
            raise ValueError(f"Invalid split/group entry for {scenario_id}")
        if entry["group_id"] in groups and groups[entry["group_id"]] != entry["split"]:
            raise ValueError("A source group occurs in multiple splits")
        groups[entry["group_id"]] = entry["split"]
    examples, audits, sources, seen = [], [], [], set()
    for path in paths:
        with path.open("rb") as source:
            checksum = hashlib.file_digest(source, "sha256").hexdigest()
        count = 0
        for payload in iter_tfrecord(path):
            scenario = parse_scenario(payload)
            sid = scenario["scenario_id"]
            if sid in seen:
                raise ValueError(f"Duplicate scenario ID: {sid}; remove duplicate source records")
            seen.add(sid)
            if fixture:
                split, group_id = "fixture", sid
            else:
                if sid not in group_map:
                    raise ValueError(f"Missing source-group assignment for {sid}")
                split, group_id = group_map[sid]["split"], group_map[sid]["group_id"]
            rows, audit = build_examples(scenario, split, group_id)
            examples.extend(rows)
            audits.append(audit)
            count += 1
        sources.append({"path": str(path.resolve()), "sha256": checksum, "records": count, "crc32c_verified": True})
    if not examples:
        raise ValueError("No eligible non-SDC vehicles with valid states 0:70")
    output.parent.mkdir(parents=True, exist_ok=True)
    arrays = {key: np.asarray([row[key] for row in examples]) for key in examples[0]}
    np.savez_compressed(output, **arrays)
    manifest = {"task": "known-target terminal missing-observation forecasting",
                "fixture_only": fixture, "source_kind": "official repository test fixtures" if fixture else "user-provided registered WOMD shards",
                "sources": sources, "scenarios": len(seen), "target_count": sum(a["eligible_targets"] for a in audits),
                "examples": len(examples), "gaps_steps": list(GAPS), "cutoff_index": CUTOFF,
                "history_states": HISTORY, "future_indices_inclusive": [41, 70],
                "neighbor_policy": "up to 8 tracks valid at last target observation, nearest within 50 m; candidate IDs frozen before the gap",
                "coordinates": "last observed target center/heading; xy metres, velocity m/s",
                "map_policy": "nearest 32 static lane-centerline points and tangent vectors at last observed target frame",
                "splits": {s: int(np.sum(arrays["split"] == s)) for s in np.unique(arrays["split"])},
                "source_grouping": "not split: fixtures only" if fixture else "explicit user-supplied source groups; identity/overlap quality must be audited",
                "array_shapes": {key: list(value.shape) for key, value in arrays.items()}, "scene_audit": audits,
                "limitations": ["Synthetic removal of valid annotations does not label physical occlusion.",
                                "Offline annotations do not establish causal online sensor availability.",
                                "The common valid-0:70 cohort favors continuously tracked vehicles.",
                                "Eight-neighbor/32-map-point caps reduce context; truncation is counted."]}
    output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/processed/womd_fixtures.npz"))
    parser.add_argument("--fixture", action="store_true", help="Label ALL examples fixture; never assign them training splits")
    parser.add_argument("--group-map", type=Path, help="JSON scenario_id -> {group_id, split}; source groups cannot cross splits")
    args = parser.parse_args()
    group_map = json.loads(args.group_map.read_text()) if args.group_map else None
    manifest = prepare(args.inputs, args.output, args.fixture, group_map)
    print(json.dumps({key: manifest[key] for key in ["fixture_only", "scenarios", "target_count", "examples", "splits"]}, indent=2))


if __name__ == "__main__":
    main()
