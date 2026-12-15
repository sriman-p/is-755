"""Inventory local Scenario records and create an explicitly unfinished split template.

Run this before preparing registered WOMD. Fill the group_id and split fields
using verified source-segment metadata. This script never guesses groups or
randomly splits potentially overlapping windows.
"""

import argparse
import csv
import json
from pathlib import Path

from is755_motion.data import iter_tfrecord, parse_scenario


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/group_map.template.json"))
    args = parser.parse_args()
    template, inventory = {}, []
    for path in args.inputs:
        for record_index, payload in enumerate(iter_tfrecord(path)):
            scenario = parse_scenario(payload)
            sid = scenario["scenario_id"]
            if sid in template:
                raise ValueError(f"Duplicate scenario ID {sid}")
            template[sid] = {"group_id": "", "split": ""}
            inventory.append({"scenario_id": sid, "source_file": str(path.resolve()),
                              "record_index": record_index, "time_steps": len(scenario["timestamps"]),
                              "timestamp_start": scenario["timestamps"][0],
                              "timestamp_end": scenario["timestamps"][-1],
                              "tracks": len(scenario["tracks"]),
                              "eligible_targets": sum(t["type"] == 1 and i != scenario["sdc_index"] and bool(t["valid"][:71].all())
                                                      for i, t in enumerate(scenario["tracks"]))})
    if not inventory:
        raise ValueError("No scenarios found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(template, indent=2) + "\n")
    inventory_path = args.output.with_suffix(".inventory.csv")
    with inventory_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(inventory[0]))
        writer.writeheader()
        writer.writerows(inventory)
    print(f"Inventoried {len(inventory)} scenarios. Fill every group_id and split in {args.output} using verified source metadata.")
    print("No training split has been assigned. Scenario IDs, relative timestamps, or shard names do not prove independence.")


if __name__ == "__main__":
    main()
