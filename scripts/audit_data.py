"""Measure the two real repository fixtures without presenting them as a benchmark."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from is755_motion.data import build_examples, iter_tfrecord, parse_scenario


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("output/figures"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    scene_rows, target_rows, all_rows, cv = [], [], [], []
    for path in args.inputs:
        for payload in iter_tfrecord(path):
            scene = parse_scenario(payload)
            examples, audit = build_examples(scene)
            eligible_ids = {int(row["target_ids"]) for row in examples}
            vehicles = [t for t in scene["tracks"] if t["type"] == 1]
            eligible = [t for t in scene["tracks"] if t["id"] in eligible_ids]
            speeds = [float(np.linalg.norm(t["states"][30, 2:4])) for t in eligible]
            scene_rows.append({"scenario_id": scene["scenario_id"], "tracks": len(scene["tracks"]),
                               "vehicles": len(vehicles), "eligible_targets": len(eligible),
                               "eligible_moving_at_index30": int(sum(speed >= 1 for speed in speeds)),
                               "future_only_at_original_cutoff10": audit["future_only_original_history"],
                               "valid_tracks_at_original_cutoff10": int(sum(t["valid"][10] for t in scene["tracks"])),
                               "complete_original_history0to10": int(sum(t["valid"][:11].all() for t in scene["tracks"])),
                               "eligible_median_speed_mps": float(np.median(speeds)),
                               "eligible_p90_speed_mps": float(np.percentile(speeds, 90)),
                               "neighbor8_cap_truncated_examples": audit["neighbors_truncated"],
                               "example_count": len(examples)})
            for track in vehicles:
                all_rows.append({"scenario_id": scene["scenario_id"], "target_id": int(track["id"]),
                                 "cohort_eligible": track["id"] in eligible_ids,
                                 "valid_fraction0to70": float(track["valid"][:71].mean()),
                                 "valid_index30": bool(track["valid"][30]),
                                 "speed_index30_mps": float(np.linalg.norm(track["states"][30, 2:4])) if track["valid"][30] else ""})
            for track in eligible:
                center = track["states"][30, :2]
                counts = [float(np.linalg.norm(other["states"][30, :2] - center))
                          for other in scene["tracks"] if other["id"] != track["id"] and other["valid"][30]]
                heading_delta = np.arctan2(track["states"][40, 4], track["states"][40, 5]) - np.arctan2(track["states"][30, 4], track["states"][30, 5])
                heading_delta = float(np.arctan2(np.sin(heading_delta), np.cos(heading_delta)))
                target_rows.append({"scenario_id": scene["scenario_id"], "target_id": int(track["id"]),
                                    "speed_index30_mps": float(np.linalg.norm(track["states"][30, 2:4])),
                                    "speed_index40_mps": float(np.linalg.norm(track["states"][40, 2:4])),
                                    "heading_change30to40_deg": float(np.rad2deg(heading_delta)),
                                    "neighbors_within30m_at30": sum(distance <= 30 for distance in counts),
                                    "neighbors_within50m_at30": sum(distance <= 50 for distance in counts)})
            for row in examples:
                gap = int(row["gap_steps"])
                predicted = row["relative_times"][41:71, None] * row["anchor_velocity"]
                errors = np.linalg.norm(predicted - row["future"], axis=1)
                cutoff_error = float(np.linalg.norm(row["relative_times"][40] * row["anchor_velocity"] - row["reconstruction"][gap - 1])) if gap else 0.0
                cv.append({"scenario_id": scene["scenario_id"], "target_id": int(row["target_ids"]),
                           "gap_seconds_nominal": gap / 10,
                           "moving_last_observation": bool(np.linalg.norm(row["anchor_velocity"]) >= 1),
                           "cutoff_error_m": cutoff_error, "future_ade_m": float(errors.mean()),
                           "future_fde_m": float(errors[-1])})
    write_csv(args.output / "fixture_scenes.csv", scene_rows)
    write_csv(args.output / "fixture_targets.csv", target_rows)
    write_csv(args.output / "fixture_vehicle_completeness.csv", all_rows)
    write_csv(args.output / "fixture_cv_per_target.csv", cv)
    summary_rows = []
    for gap in [0, .5, 1, 2]:
        for label in ["all", "moving_last_observation"]:
            rows = [r for r in cv if r["gap_seconds_nominal"] == gap and (label == "all" or r["moving_last_observation"])]
            summary_rows.append({"gap_seconds_nominal": gap, "stratum": label, "targets": len(rows),
                                 **{key: float(np.mean([r[key] for r in rows])) for key in ["cutoff_error_m", "future_ade_m", "future_fde_m"]}})
    write_csv(args.output / "fixture_cv_summary.csv", summary_rows)
    summary = {"status": "two official repository fixtures only; descriptive EDA and pipeline verification",
               "scenes": scene_rows, "total_eligible_targets": len(target_rows), "total_vehicles": len(all_rows),
               "moving_targets_index30": sum(t["speed_index30_mps"] >= 1 for t in target_rows),
               "cv_summary": summary_rows,
               "interpretation": "Slow/stationary vehicles dominate this tiny convenience sample. No training, significance, population, real occlusion, or benchmark performance claim follows from these measurements."}
    (args.output / "fixture_eda.json").write_text(json.dumps(summary, indent=2) + "\n")

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "axes.grid": True, "grid.alpha": .18})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.7), layout="constrained")
    ax = axes[0, 0]
    ax.hist([t["speed_index30_mps"] for t in target_rows], bins=[0, 1, 3, 6, 9, 12, 15, 20], color="#1d6d82", edgecolor="white")
    ax.axvline(1, color="#d95f02", linestyle="--", label="Moving threshold: 1 m/s")
    ax.set(xlabel="Eligible target speed at index 30 (m/s)", ylabel="Targets", title="A. 25 of 33 eligible targets are below 1 m/s")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[0, 1]
    ax.hist([t["valid_fraction0to70"] for t in all_rows], bins=np.linspace(0, 1, 11), color="#769f52", edgecolor="white")
    ax.set(xlabel="Fraction of valid states at indices 0-70", ylabel="Vehicle tracks", title="B. Common complete-history selection is restrictive")
    ax = axes[1, 0]
    ids = [s["scenario_id"] for s in scene_rows]
    ax.boxplot([[t["neighbors_within30m_at30"] for t in target_rows if t["scenario_id"] == sid] for sid in ids], tick_labels=["Scene A (23 targets)", "Scene B (10 targets)"], patch_artist=True, boxprops={"facecolor": "#91b7c2"}, medianprops={"color": "#163e52"})
    ax.set(ylabel="Valid neighbors within 30 m at index 30", title="C. Neighbor density varies sharply by scene")
    ax = axes[1, 1]
    for label, color, display in [("all", "#1d6d82", "All eligible targets"), ("moving_last_observation", "#d95f02", "Moving at last observation")]:
        rows = [r for r in summary_rows if r["stratum"] == label]
        ax.plot([r["gap_seconds_nominal"] for r in rows], [r["future_ade_m"] for r in rows], marker="o", color=color, label=display)
    ax.set(xlabel="Nominal target observation gap (s)", ylabel="Constant-velocity future ADE (m)", title="D. Motion strata change the apparent baseline error")
    ax.set_xticks([0, .5, 1, 2])
    ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Real WOMD fixture audit: 2 scenes, 33 eligible targets\nDescriptive measurements only; no representative held-out benchmark", fontsize=13, fontweight="bold")
    fig.savefig(args.output / "fixture_eda.png", dpi=180)
    plt.close(fig)
    print(json.dumps({"scenes": len(scene_rows), "vehicles": len(all_rows), "eligible_targets": len(target_rows),
                      "moving_targets_index30": summary["moving_targets_index30"], "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
