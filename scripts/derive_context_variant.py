"""Slice a prepared larger-context cohort into a controlled context ablation.

All source/target/mask IDs, labels, weights, groups and splits are preserved.
Only nearest-neighbor and nearest-map prefixes are cropped. Existing datasets
are never overwritten.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-prefix", type=Path, default=Path("data/processed/womd_final_context16_64"))
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--neighbor-cap", type=int, required=True)
    parser.add_argument("--map-point-cap", type=int, required=True)
    args = parser.parse_args()
    outputs = [Path(str(args.output_prefix) + suffix + ".npz") for suffix in ["_train", "_external"]]
    if any(path.exists() for path in outputs):
        raise FileExistsError("Context variants are immutable; select a new output prefix")
    for suffix, output in zip(["_train", "_external"], outputs):
        source = Path(str(args.from_prefix) + suffix + ".npz")
        with np.load(source) as loaded:
            arrays = {key: loaded[key] for key in loaded.files}
        if not 0 < args.neighbor_cap <= arrays["neighbors"].shape[2] or not 0 < args.map_point_cap <= arrays["maps"].shape[1]:
            raise ValueError("A derived context cap must fit within the source tensors")
        arrays["neighbors"] = arrays["neighbors"][:, :, :args.neighbor_cap]
        arrays["neighbors_valid"] = arrays["neighbors_valid"][:, :, :args.neighbor_cap]
        arrays["neighbor_ids"] = arrays["neighbor_ids"][:, :args.neighbor_cap]
        arrays["maps"] = arrays["maps"][:, :args.map_point_cap]
        arrays["map_valid"] = arrays["map_valid"][:, :args.map_point_cap]
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output, **arrays)
        manifest = json.loads(source.with_suffix(".manifest.json").read_text())
        with source.open("rb") as stream:
            source_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest.update(neighbor_cap=args.neighbor_cap, map_point_cap=args.map_point_cap,
                        neighbor_cap_truncated_examples=int((arrays["neighbor_count_before_cap"] > args.neighbor_cap).sum()),
                        array_shapes={key: list(value.shape) for key,value in arrays.items()},
                        derived_from={"path": str(source), "sha256": source_sha,
                                      "operation": "crop nearest context prefixes only; no label, group, source, selection, weight, or split changes"})
        output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        records = list(csv.DictReader(source.with_suffix(".sources.csv").open()))
        for record in records:
            mask = arrays["scenario_ids"] == record["scenario_id"]
            record["neighbor_cap_truncated_examples"] = int((arrays["neighbor_count_before_cap"][mask] > args.neighbor_cap).sum())
        with output.with_suffix(".sources.csv").open("w", newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
        print(json.dumps({"output": str(output), "examples": len(arrays["target"]), "neighbor_cap": args.neighbor_cap, "map_point_cap": args.map_point_cap}), flush=True)


if __name__ == "__main__":
    main()
