"""Plot registered-pilot input/cohort EDA without inspecting held-out future errors."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/womd_pilot.npz"))
    parser.add_argument("--output", type=Path, default=Path("output/figures/real_pilot_eda.png"))
    args = parser.parse_args()
    arrays = np.load(args.data)
    manifest = json.loads(args.data.with_suffix(".manifest.json").read_text())
    inventory = list(csv.DictReader(args.data.with_suffix(".sources.csv").open()))
    select = arrays["gap_steps"] == 10
    speeds = np.linalg.norm(arrays["anchor_velocity"][select], axis=1)
    counts = arrays["neighbors_valid"][select, 30].sum(axis=1)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "axes.grid": True, "grid.alpha": .18})
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.4), layout="constrained")
    splits = ["train", "val", "test"]
    source_counts = [manifest["source_records_by_split"][split] for split in splits]
    bars = axes[0, 0].bar(["Train", "Validation", "Held-out test"], source_counts, color=["#1d6d82", "#769f52", "#d98d2b"])
    for bar in bars:
        axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3, str(int(bar.get_height())), ha="center")
    axes[0, 0].set(title="A. Whole 20 s source records stay together", ylabel="Original source records", ylim=(0, max(source_counts) * 1.16))
    axes[0, 1].hist(speeds, bins=[0, 1, 3, 6, 9, 12, 15, 20, 30], color="#1d6d82", edgecolor="white")
    axes[0, 1].axvline(1, color="#d95f02", linestyle="--")
    axes[0, 1].set(title=f"B. {int((speeds >= 1).sum())}/{len(speeds)} selected targets move >=1 m/s",
                   xlabel="Target speed at last observation, 1 s gap (m/s)", ylabel="Selected targets")
    axes[1, 0].hist([int(row["all_eligible_targets"]) for row in inventory], bins=15, color="#769f52", edgecolor="white")
    axes[1, 0].set(title="C. At most two ID-hash-selected targets per source",
                   xlabel="All eligible vehicle targets in each source record", ylabel="Source records")
    axes[1, 1].hist(counts, bins=np.arange(-.5, 9.5, 1), color="#d98d2b", edgecolor="white")
    axes[1, 1].set(title="D. Compact neighbor cap limits available context",
                   xlabel="Retained valid neighbors at last observation (maximum 8)", ylabel="Selected targets", xticks=range(9))
    fig.suptitle(f"Registered WOMD v1.3.1 pilot: {manifest['source_records']} source records, {manifest['selected_targets']} targets, {manifest['examples']:,} masks\nSource-record split; one cutoff per record; 9 s official validation remains unused", fontsize=12, fontweight="bold")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)
    summary = {key: manifest[key] for key in ["source_records_scanned", "source_records", "all_eligible_targets", "selected_targets", "examples", "source_records_by_split", "examples_by_split", "selected_speed_index30_mps", "neighbor8_cap_truncated_examples"]}
    summary["exclusions"] = manifest["excluded_source_records"]
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(str(args.output))


if __name__ == "__main__":
    main()
