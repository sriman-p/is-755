#!/usr/bin/env python3
"""Train controlled models on scenario-disjoint data and export measured results.

Examples:
  python scripts/run_experiments.py --data data/prepared/dataset.npz --output artifacts/experiment
  python scripts/run_experiments.py --data data/prepared/fixtures.npz --models cv --output artifacts/fixtures
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from is755_motion.models import MODEL_NAMES, build_model, constant_velocity, constant_acceleration, training_loss

TENSOR_FIELDS = ("target", "target_valid", "neighbors", "neighbors_valid", "maps", "map_valid", "reconstruction", "reconstruction_valid", "future", "gap_steps", "anchor_velocity")
METRICS = ("gap_mean_error", "gap_end_error", "ade_top1", "fde_top1", "minade6", "minfde6")


class MotionDataset(Dataset):
    def __init__(self, arrays, indices):
        self.arrays = {name: torch.from_numpy(arrays[name][indices]).float() for name in TENSOR_FIELDS}
        if "relative_times" in arrays:
            self.arrays["relative_times"] = torch.from_numpy(arrays["relative_times"][indices]).float()
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        result = {name: value[index] for name, value in self.arrays.items()}
        result["row_index"] = int(self.indices[index])
        return result


def load_data(path):
    with np.load(path, allow_pickle=False) as source:
        arrays = {key: source[key] for key in source.files}
    required = set(TENSOR_FIELDS) | {"scenario_ids", "target_ids", "split"}
    if required - arrays.keys():
        raise ValueError(f"Missing dataset fields: {sorted(required - arrays.keys())}")
    count = len(arrays["target"])
    if not count or any(len(arrays[key]) != count for key in required):
        raise ValueError("Dataset is empty or has inconsistent lengths.")
    if any(not np.isfinite(arrays[k]).all() for k in TENSOR_FIELDS):
        raise ValueError("Dataset contains non-finite tensor values.")
    expected_shapes = {"target": (count, 41, 6), "target_valid": (count, 41),
                       "reconstruction": (count, 20, 2), "reconstruction_valid": (count, 20),
                       "future": (count, 30, 2), "gap_steps": (count,), "anchor_velocity": (count, 2)}
    for key, shape in expected_shapes.items():
        if arrays[key].shape != shape:
            raise ValueError(f"Invalid shape for {key}: expected {shape}, got {arrays[key].shape}")
    if arrays["neighbors"].ndim != 4 or arrays["neighbors"].shape[:2] != (count, 41) or arrays["neighbors"].shape[-1] != 6:
        raise ValueError("Invalid neighbors shape; expected [examples,41,neighbors,6]")
    if arrays["neighbors_valid"].shape != arrays["neighbors"].shape[:-1]:
        raise ValueError("Invalid neighbors_valid shape")
    if arrays["maps"].ndim != 3 or arrays["maps"].shape[0] != count or arrays["maps"].shape[-1] != 4 or arrays["map_valid"].shape != arrays["maps"].shape[:-1]:
        raise ValueError("Invalid maps/map_valid shape")
    if "relative_times" in arrays:
        timestamps = arrays["relative_times"]
        if timestamps.shape != (count, 71) or not np.isfinite(timestamps).all() or not (np.diff(timestamps, axis=1) > 0).all():
            raise ValueError("relative_times must be finite, strictly increasing [examples,71]")
    for identity_field in ("scenario_ids", "group_ids"):
        if identity_field not in arrays:
            if identity_field == "group_ids" and set(arrays["split"].astype(str)) != {"fixture"}:
                raise ValueError("Training data requires source group_ids to prevent overlap leakage")
            continue
        if arrays[identity_field].shape != (count,):
            raise ValueError(f"Invalid shape for {identity_field}")
        for identity in np.unique(arrays[identity_field]):
            labels = np.unique(arrays["split"][arrays[identity_field] == identity])
            if len(labels) != 1:
                raise ValueError(f"{identity_field} leakage across splits: {identity}")
    gap = arrays["gap_steps"].astype(int)
    if not np.isin(gap, [0, 5, 10, 20]).all():
        raise ValueError("Only protocol gap lengths 0,5,10,20 are supported.")
    for i, d in enumerate(gap):
        expected = np.zeros(41, dtype=bool)
        expected[20-d:41-d] = True
        if not np.array_equal(arrays["target_valid"][i].astype(bool), expected):
            raise ValueError(f"Target history mask violates the causal protocol at row {i}")
        if np.any(arrays["target"][i, ~expected] != 0):
            raise ValueError(f"Unobserved target values must be zero at row {i}")
        if not np.array_equal(arrays["reconstruction_valid"][i].astype(bool), np.arange(20) < d):
            raise ValueError(f"Reconstruction mask violates gap length at row {i}")
    return arrays


def move_batch(batch, device):
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def finite_mean(values):
    values = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.mean(values)) if values else None


def motion_category(future, anchor_velocity, future_times=None):
    speed = np.linalg.norm(anchor_velocity)
    displacement = future[-1] - future[0]
    angle = abs(np.arctan2(anchor_velocity[0] * displacement[1] - anchor_velocity[1] * displacement[0], np.dot(anchor_velocity, displacement)))
    interval = float(future_times[-1] - future_times[-6]) if future_times is not None else .5
    future_speed = np.linalg.norm(future[-1] - future[-6]) / interval
    if speed < .5 and np.linalg.norm(displacement) < 1.5:
        return "stationary"
    if speed > 1 and future_speed < speed - 2:
        return "braking"
    if speed > 1 and angle > np.deg2rad(15):
        return "turning"
    return "other_moving"


@torch.no_grad()
def evaluate(model, loader, arrays, device, model_name, seed):
    if model is not None:
        model.eval()
    rows = []
    for batch in loader:
        batch = move_batch(batch, device)
        result = (constant_acceleration(batch) if model_name == "ca" else constant_velocity(batch)) if model is None else model(batch)
        errors = (result["trajectories"] - batch["future"][:, None]).norm(dim=-1)
        ade, fde = errors.mean(-1), errors[..., -1]
        top = result["logits"].argmax(-1)
        indexes = torch.arange(len(top), device=device)
        gap_error = (result["reconstruction"] - batch["reconstruction"]).norm(dim=-1)
        mask = batch["reconstruction_valid"]
        gmean = (gap_error * mask).sum(-1) / mask.sum(-1).clamp_min(1)
        gaps = batch["gap_steps"].long()
        gend = gap_error[indexes, (gaps-1).clamp_min(0)]
        measurements = {"gap_mean_error": gmean, "gap_end_error": gend,
                        "ade_top1": ade[indexes, top], "fde_top1": fde[indexes, top],
                        "minade6": ade.min(1).values, "minfde6": fde.min(1).values}
        values = {key: value.cpu().numpy() for key, value in measurements.items()}
        for j, source_index in enumerate(batch["row_index"].cpu().numpy()):
            i = int(source_index)
            density = int(arrays["neighbors_valid"][i, 40].sum())
            row = {"model": model_name, "seed": seed, "row_index": i,
                   "scenario_id": str(arrays["scenario_ids"][i]), "target_id": str(arrays["target_ids"][i]),
                   "group_id": str(arrays.get("group_ids", arrays["scenario_ids"])[i]),
                   "split": str(arrays["split"][i]), "gap_seconds": float(gaps[j].cpu()) / 10,
                   "motion": motion_category(arrays["future"][i], arrays["anchor_velocity"][i], arrays["relative_times"][i, 41:71] if "relative_times" in arrays else None),
                   "neighbor_count": density, "density": "sparse" if density < 4 else "crowded",
                   "modes": int(result["trajectories"].shape[1])}
            row.update({key: (float(value[j]) if row["gap_seconds"] or not key.startswith("gap_") else float("nan")) for key, value in values.items()})
            rows.append(row)
    return rows


def aggregate(rows, group_fields):
    groups = {}
    for row in rows:
        key = tuple(row[field] for field in group_fields)
        groups.setdefault(key, []).append(row)
    result = []
    for key, group in sorted(groups.items()):
        item = dict(zip(group_fields, key))
        item.update({"examples": len({(r["scenario_id"],r["target_id"],r["gap_seconds"]) for r in group}),
                     "evaluations_including_seeds": len(group), "seed_count": len({r["seed"] for r in group}),
                     "scenarios": len({r["scenario_id"] for r in group}),
                     "source_groups": len({r.get("group_id",r["scenario_id"]) for r in group})})
        item.update({metric: finite_mean(r[metric] for r in group) for metric in METRICS})
        result.append(item)
    return result


def paired_bootstrap(rows):
    """Source-group bootstrap after averaging seeds; preserve matched target/mask pairs."""
    filtered = [r for r in rows if r["gap_seconds"] == 1.0 and r["model"] in ("learned_gru", "distance_gru")]
    observations = {}
    source_groups = {}
    for row in filtered:
        key = (row["scenario_id"], row["target_id"], row["model"])
        per_seed = observations.setdefault(key, {})
        if row["seed"] in per_seed:
            raise ValueError("Duplicate target/mask/seed in paired primary contrast")
        per_seed[row["seed"]] = row["gap_end_error"]
        source_groups[row["scenario_id"]] = row.get("group_id", row["scenario_id"])
    scenarios = {}
    for scene, target, name in observations:
        if name != "learned_gru" or (scene, target, "distance_gru") not in observations:
            continue
        learned = observations[(scene, target, "learned_gru")]
        distance = observations[(scene, target, "distance_gru")]
        if set(learned) != set(distance):
            raise ValueError("Paired primary contrast requires identical fitted seed sets")
        difference = np.mean(list(learned.values())) - np.mean(list(distance.values()))
        scenarios.setdefault(source_groups[scene], []).append(float(difference))
    if not scenarios:
        return None
    scene_values = [np.asarray(v) for v in scenarios.values()]
    rng = np.random.default_rng(2026)
    draws = []
    for _ in range(2000):
        sampled = [scene_values[i] for i in rng.integers(0, len(scene_values), len(scene_values))]
        draws.append(float(np.concatenate(sampled).mean()))
    return {"contrast": "learned_gru minus distance_gru", "metric": "gap_end_error", "gap_seconds": 1.0,
            "unit": "meters", "difference": float(np.concatenate(scene_values).mean()),
            "ci95": [float(v) for v in np.quantile(draws, [.025, .975])],
            "source_group_clusters": len(scenarios), "bootstrap_draws": 2000,
            "seeds_per_model": {name:len({r["seed"] for r in filtered if r["model"]==name}) for name in ("learned_gru", "distance_gru")},
            "interpretation": "Negative favors learned weights; source-group bootstrap conditional on this dataset and fitted seeds, not WOMD-wide evidence."}


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=48)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    arrays = load_data(args.data)
    splits = arrays["split"].astype(str)
    train = np.flatnonzero(splits == "train")
    val = np.flatnonzero(splits == "val")
    test = np.flatnonzero(splits == "test")
    fixture_only = set(splits) <= {"fixture"}
    if any(name not in ("cv", "ca") for name in args.models) and (not len(train) or not len(val) or not len(test)):
        parser.error("Trainable models require nonempty, scenario-disjoint train/val/test. Fixtures cannot establish generalization.")
    if not len(test):
        if not fixture_only:
            parser.error("No test split; only explicit fixture-only CV evaluation is supported.")
        test = np.arange(len(splits))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "checkpoints").mkdir(exist_ok=True)
    provenance_path = args.data.with_suffix(".manifest.json")
    provenance = json.loads(provenance_path.read_text()) if provenance_path.exists() else {}
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update({"data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(), "torch_version": torch.__version__,
                   "split_counts": {split: int((splits == split).sum()) for split in np.unique(splits)},
                   "source_manifest": provenance, "fixture_only": fixture_only,
                   "units": "meters", "min_metric_note": "minade6/minfde6 use K=6 for learned models and K=1 for CV/CA; inspect modes in predictions.csv."})
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    test_loader = DataLoader(MotionDataset(arrays, test), batch_size=args.batch_size, shuffle=False)
    all_rows, training_rows, runs = [], [], []
    start = time.time()
    for name in args.models:
        seeds = [args.seeds[0]] if name in ("cv", "ca") else args.seeds
        for seed in seeds:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if name in ("cv", "ca"):
                all_rows += evaluate(None, test_loader, arrays, device, name, seed)
                continue
            generator = torch.Generator().manual_seed(seed)
            train_loader = DataLoader(MotionDataset(arrays, train), batch_size=args.batch_size, shuffle=True, generator=generator)
            val_loader = DataLoader(MotionDataset(arrays, val), batch_size=args.batch_size, shuffle=False)
            model = build_model(name, hidden=args.hidden).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
            checkpoint = args.output / "checkpoints" / f"{name}_seed{seed}.pt"
            best, best_epoch = float("inf"), -1
            for epoch in range(1, args.epochs + 1):
                model.train()
                losses = []
                for batch in train_loader:
                    batch = move_batch(batch, device)
                    optimizer.zero_grad(set_to_none=True)
                    output = model(batch)
                    loss, _ = training_loss(output, batch)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Nonfinite loss: {name} seed {seed} epoch {epoch}")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                    optimizer.step()
                    losses.append((float(loss.detach()), len(batch["target"])))
                validation = evaluate(model, val_loader, arrays, device, name, seed)
                # Predeclared score averages top-1 forecasting ADE and gap-end
                # position error across the validation masks, in meters.
                v_ade = finite_mean(r["ade_top1"] for r in validation)
                v_gap = finite_mean(r["gap_end_error"] for r in validation)
                score = v_ade + (v_gap or 0)
                train_loss = sum(loss * count for loss, count in losses) / sum(count for _, count in losses)
                training_rows.append({"model": name, "seed": seed, "epoch": epoch, "train_loss": train_loss,
                                      "val_ade_top1": v_ade, "val_gap_end_error": v_gap, "val_score": score})
                if score < best:
                    best, best_epoch = score, epoch
                    torch.save({"state_dict": model.state_dict(), "model": name, "hidden": args.hidden,
                                "modes": 6, "seed": seed, "epoch": epoch, "validation_score": best,
                                "data_sha256": config["data_sha256"]}, checkpoint)
                print(f"{name} seed={seed} epoch={epoch}/{args.epochs} train={train_loss:.4f} val={score:.4f}", flush=True)
            saved = torch.load(checkpoint, map_location=device, weights_only=True)
            model.load_state_dict(saved["state_dict"])
            all_rows += evaluate(model, test_loader, arrays, device, name, seed)
            runs.append({"model": name, "seed": seed, "parameters": sum(p.numel() for p in model.parameters()),
                         "selected_epoch": best_epoch, "validation_score": best, "checkpoint": str(checkpoint)})
            write_csv(args.output / "predictions.csv", all_rows)
            write_csv(args.output / "training.csv", training_rows)
    write_csv(args.output / "predictions.csv", all_rows)
    write_csv(args.output / "training.csv", training_rows)
    summaries = {
        "by_seed_gap": aggregate(all_rows, ["model", "seed", "gap_seconds"]),
        "by_gap": aggregate(all_rows, ["model", "gap_seconds"]),
        "by_motion": aggregate(all_rows, ["model", "gap_seconds", "motion"]),
        "by_density": aggregate(all_rows, ["model", "gap_seconds", "density"]),
        "primary_paired_contrast": paired_bootstrap(all_rows), "runs": runs,
        "elapsed_seconds": time.time() - start,
        "scope": "official test fixtures: software/kinematic checks only" if fixture_only else provenance.get("source_kind", provenance.get("dataset_kind", "Unspecified data provenance; inspect source manifest")),
    }
    (args.output / "summary.json").write_text(json.dumps(summaries, indent=2, allow_nan=False))
    write_csv(args.output / "metrics.csv", summaries["by_seed_gap"])
    print(json.dumps({"output": str(args.output), "elapsed_seconds": summaries["elapsed_seconds"],
                      "primary_paired_contrast": summaries["primary_paired_contrast"]}, indent=2))


if __name__ == "__main__":
    main()
