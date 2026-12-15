#!/usr/bin/env python3
"""Build final figures, diagnostic examples, and an offline runtime audit.

Run only after the frozen suite has finished its separate external-evaluation
phase. This script never fits a model or chooses an architecture from external
scores. Runtime measurements should run after all training/ablation jobs finish.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from is755_motion.models import constant_acceleration, constant_velocity, training_loss
from run_experiments import load_data, write_csv
from run_final_experiments import (FinalDataset, KINEMATIC, MAIN_MODELS, FINAL_METRICS,
                                   sha, verify_completed_run)
from predict_final import LABELS, draw_prediction, load_frozen_model, prediction_bundle


def read_rows(path):
    with Path(path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key, value in tuple(row.items()):
            if key in ("seed", "row_index", "modes", "neighbor_count", "epoch"):
                row[key] = int(value)
            elif key in FINAL_METRICS or key in ("gap_seconds", "sample_weight", "speed_at_index20", "val_score", "train_loss", "val_ade_point", "val_gap_end_error"):
                row[key] = float(value) if value else float("nan")
            elif key == "moving_at_index20":
                if value not in ("True", "False"):
                    raise ValueError("Unexpected boolean in final prediction CSV")
                row[key] = value == "True"
    return rows


def finite_mean(values):
    values = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.mean(values)) if values else None


def checked_selection(final_dir):
    path = final_dir / "selection_frozen.json"
    selection = json.loads(path.read_text())
    if selection.get("selection_rule") != "minimum mean validation score across three seeds":
        raise ValueError("Examples require a validation-frozen architecture selection")
    if selection["selected_model"] not in MAIN_MODELS or selection["selected_model"] in KINEMATIC:
        raise ValueError("Unexpected selected architecture")
    return selection, path


def ensure_main_runs_complete(final_dir):
    completed = []
    for name in MAIN_MODELS:
        if name in KINEMATIC:
            continue
        for seed in (0, 1, 2):
            directory = final_dir / "runs" / f"{name}_seed{seed}_none"
            complete, _ = verify_completed_run(directory)
            completed.append(complete)
    return completed


def plot_comparison(rows, selected_name, destination):
    import matplotlib.pyplot as plt
    metrics = (("gap_end_error", "Position error after 1 s gap (m)"),
               ("ade_point", "Future point-forecast ADE (m)"),
               ("energy_score", "Whole-trajectory energy score (m)"))
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 7.5), sharey=True)
    for axis, (metric, xlabel) in zip(axes, metrics):
        means, deviations = [], []
        for name in MAIN_MODELS:
            by_seed = []
            subset = [r for r in rows if r["model"] == name and r["gap_seconds"] == 1]
            for seed in sorted({r["seed"] for r in subset}):
                by_seed.append(finite_mean(r[metric] for r in subset if r["seed"] == seed))
            means.append(float(np.mean(by_seed)))
            deviations.append(float(np.std(by_seed, ddof=1)) if len(by_seed) > 1 else 0.)
        colors = ["#9ca7ad" if n in KINEMATIC else "#aa7bc1" if n in ("conditional_vae", "trajectory_diffusion")
                  else "#428f9c" if n in ("scene_attention", "tcn_scene", "graph_attention", "latent_attention") else "#648ab2" for n in MAIN_MODELS]
        bars = axis.barh(np.arange(len(MAIN_MODELS)), means, xerr=deviations, color=colors,
                         error_kw=dict(ecolor="#283d48", capsize=2, linewidth=.8), alpha=.9)
        for index, name in enumerate(MAIN_MODELS):
            if name == selected_name:
                bars[index].set_edgecolor("#172c3f")
                bars[index].set_linewidth(2)
        axis.set_xlabel(xlabel)
        axis.grid(axis="x", alpha=.18)
        axis.set_axisbelow(True)
        axis.set_yticks(np.arange(len(MAIN_MODELS)), [LABELS[n] + (" *" if n == selected_name else "") for n in MAIN_MODELS])
    axes[0].invert_yaxis()
    fig.suptitle("Frozen 14-method comparison on the separate external cohort", fontsize=15, y=.99)
    fig.text(.02, .025, "All panels use the 1 s mask. Bars average training seeds; error bars are seed SD, not confidence intervals. * Chosen using validation only.", fontsize=9)
    fig.text(.02, .005, "Point forecast: highest logit for ranked methods; mean of six unranked samples for VAE/diffusion. Lower is better. Method order was fixed before external scoring.", fontsize=9)
    fig.tight_layout(rect=(0, .065, 1, .96))
    fig.savefig(destination, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_training(final_dir, destination):
    import matplotlib.pyplot as plt
    names = [name for name in MAIN_MODELS if name not in KINEMATIC]
    fig, axes = plt.subplots(3, 4, figsize=(14.5, 9.8), squeeze=False)
    colors = ("#295f97", "#af753b", "#51916c")
    for axis, name in zip(axes.flat, names):
        for seed, color in enumerate(colors):
            directory = final_dir / "runs" / f"{name}_seed{seed}_none"
            values = read_rows(directory / "training.csv")
            epochs = [r["epoch"] for r in values]
            scores = [r["val_score"] for r in values]
            axis.plot(epochs, scores, color=color, linewidth=1.3, label=f"Seed {seed}")
            best = int(np.argmin(scores))
            axis.scatter([epochs[best]], [scores[best]], color=color, s=16, zorder=3)
        axis.set_title(LABELS[name], fontsize=11)
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Validation score (m)")
        axis.set_xticks([1, 6, 12, 18])
        axis.grid(alpha=.15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, .975))
    fig.suptitle("Validation curves across all 36 main fits", fontsize=15, y=.998)
    fig.text(.02, .009, "Score = mean future point ADE + mean gap-end error across nonzero masks. Dots mark each run's validation-selected checkpoint; external labels were not used.", fontsize=9)
    fig.tight_layout(rect=(0, .03, 1, .94))
    fig.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(fig)


def failure_categories(rows):
    """Seed-average errors first; counts are target/mask examples, not seed copies."""
    pooled = {}
    for row in rows:
        if row["gap_seconds"] != 1:
            continue
        pooled.setdefault((row["model"], row["row_index"]), []).append(row)
    averaged = {}
    for (name, index), group in pooled.items():
        item = dict(group[0])
        item.update({metric: finite_mean(r[metric] for r in group) for metric in FINAL_METRICS})
        averaged[name, index] = item
    definitions = {
        "all": "All 1 s target masks",
        "moving_at_index20": "Metadata speed at fixed index20 >=1 m/s; membership shared across masks",
        "gap_end_gt_2m": "Seed-mean 1 s gap-end error >2 m",
        "point_ADE_gt_5m": "Seed-mean future point ADE >5 m",
        "worse_gap_than_cv": "Gap-end error exceeds CV by more than 1e-6 m",
        "better_gap_than_cv": "Gap-end error improves over CV by more than 1e-6 m",
    }
    outputs = []
    for name in MAIN_MODELS:
        examples = [v for (n, _), v in averaged.items() if n == name]
        for category, definition in definitions.items():
            selected = []
            for row in examples:
                baseline = averaged["cv", row["row_index"]]
                delta = row["gap_end_error"] - baseline["gap_end_error"]
                keep = (category == "all" or category == "moving_at_index20" and row["moving_at_index20"]
                        or category == "gap_end_gt_2m" and row["gap_end_error"] > 2
                        or category == "point_ADE_gt_5m" and row["ade_point"] > 5
                        or category == "worse_gap_than_cv" and delta > 1e-6
                        or category == "better_gap_than_cv" and delta < -1e-6)
                if keep:
                    selected.append((row, delta))
            outputs.append(dict(model=name, category=category, definition=definition, gap_seconds=1.,
                examples=len(selected), source_groups=len({row["group_id"] for row, _ in selected}),
                mean_gap_end_error=finite_mean(row["gap_end_error"] for row, _ in selected),
                mean_ade_point=finite_mean(row["ade_point"] for row, _ in selected),
                mean_gap_change_vs_cv=finite_mean(delta for _, delta in selected),
                interpretation="descriptive counts; no category-specific significance test"))
        for motion in sorted({row["motion"] for row in examples}):
            selected = [row for row in examples if row["motion"] == motion]
            outputs.append(dict(model=name, category=f"posthoc_motion_{motion}",
                definition="Post-hoc label-based maneuver diagnostic; not a model input", gap_seconds=1.,
                examples=len(selected), source_groups=len({row["group_id"] for row in selected}),
                mean_gap_end_error=finite_mean(row["gap_end_error"] for row in selected),
                mean_ade_point=finite_mean(row["ade_point"] for row in selected),
                mean_gap_change_vs_cv=finite_mean(row["gap_end_error"] - averaged["cv", row["row_index"]]["gap_end_error"] for row in selected),
                interpretation="descriptive counts; small strata are unstable"))
    return outputs


def plot_examples(rows, arrays, final_dir, selection, selection_path, figure_path, diagnostic_path):
    import matplotlib.pyplot as plt
    name = selection["selected_model"]
    directory = final_dir / "runs" / f"{name}_seed0_none"
    model, complete, _ = load_frozen_model(directory)
    cv_rows = [r for r in rows if r["model"] == "cv" and r["gap_seconds"] == 1]
    worst = max(cv_rows, key=lambda r: (r["gap_end_error"], r["scenario_id"], r["target_id"]))
    moving = [r for r in cv_rows if r["moving_at_index20"] and r["row_index"] != worst["row_index"]]
    moving.sort(key=lambda r: (r["scenario_id"], r["target_id"], r["row_index"]))
    if not moving:
        raise ValueError("No distinct index20-moving example for the metadata diagnostic")
    stable_case = moving[len(moving)//2]
    choices = [("Largest CV gap error", worst), ("Metadata-selected moving example", stable_case)]
    # Long, nearly straight roads make equal-aspect spatial plots a thin strip.
    # Coordinate-versus-time panels expose both longitudinal and lateral errors
    # without distorting a map's physical aspect ratio.
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.3), sharex="col")
    cases = []
    for column, (role, row) in enumerate(choices):
        index = row["row_index"]
        bundle = prediction_bundle(arrays, index, name, 0, model, include_truth=True)
        baseline = prediction_bundle(arrays, index, "cv", 0, include_truth=True)
        recorded = next(r for r in rows if r["model"] == name and r["seed"] == 0 and r["row_index"] == index)
        for metric in ("gap_end_error", "ade_point", "fde_point"):
            if not np.isclose(bundle["metrics"][metric], recorded[metric], rtol=2e-4, atol=2e-4):
                raise ValueError(f"Single-case replay differs from frozen external scoring: {metric}")
        title = f"{role}\nGap error: model {bundle['metrics']['gap_end_error']:.2f} m; CV {baseline['metrics']['gap_end_error']:.2f} m"
        observed = np.asarray(bundle["observed_states"])
        observed_times = np.asarray(bundle["observed_times"])
        gap_times, future_times = np.asarray(bundle["reconstruction_times"]), np.asarray(bundle["future_times"])
        gap_estimate = np.asarray(bundle["reconstruction"])
        future = np.asarray(bundle["point_trajectory"])
        samples = np.asarray(bundle["trajectories"])
        truth = np.vstack((observed[-1, :2], np.asarray(bundle["truth_reconstruction"]), np.asarray(bundle["truth_future"])))
        all_times = np.r_[observed_times[-1], gap_times, future_times]
        cv_path = np.vstack((observed[-1, :2], np.asarray(baseline["reconstruction"]), np.asarray(baseline["point_trajectory"])))
        for component in (0, 1):
            axis = axes[component, column]
            for mode, sample in enumerate(samples):
                axis.plot(future_times, sample[:, component], color="#9db3d2", alpha=.5, linewidth=.9,
                          label="Six forecast modes" if mode == 0 else None)
            axis.plot(observed_times, observed[:, component], color="#37638d", linewidth=2, label="Observed target")
            axis.plot(np.r_[observed_times[-1], gap_times], np.r_[observed[-1, component], gap_estimate[:, component]],
                      color="#dc8d2d", linewidth=2, label="Estimated missing segment")
            axis.plot(np.r_[gap_times[-1], future_times], np.r_[gap_estimate[-1, component], future[:, component]],
                      color="#195faa", linewidth=2.1, label="Model point forecast")
            axis.plot(all_times, cv_path[:, component], "--", color="#7c6350", linewidth=1.5, label="Constant velocity")
            axis.plot(all_times, truth[:, component], ":", color="#253038", linewidth=1.7, label="Held-out annotation")
            axis.axvline(0, color="#b58f51", linewidth=.8, alpha=.65)
            axis.axvline(gap_times[-1], color="#8599b5", linewidth=.8, alpha=.65)
            axis.axvspan(0, gap_times[-1], color="#e4ba76", alpha=.09)
            axis.set_ylabel(f"Local {'x' if component == 0 else 'y'} (m)")
            axis.grid(alpha=.15)
            axis.margins(x=.02)
            if component == 0:
                axis.set_title(title, fontsize=11)
            else:
                axis.set_xlabel("Time from last observed target state (s)")
        cases.append(dict(role=role, selection="CV gap error only" if row is worst else "middle lexical scenario/target ID among index20-moving cases, excluding the first example",
                          prediction=bundle, constant_velocity_metrics=baseline["metrics"],
                          gap_change_vs_cv=bundle["metrics"]["gap_end_error"] - baseline["metrics"]["gap_end_error"]))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(.5, .015))
    fig.suptitle(f"{LABELS[name]}, seed 0: external examples selected independently of learned improvement", fontsize=14, y=.995)
    fig.tight_layout(rect=(0, .10, 1, .95))
    fig.savefig(figure_path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    diagnostic = dict(selected_model=name, checkpoint_seed=0,
        architecture_selection="Validation only; seed0 fixed for illustrations, not chosen by external errors",
        selection_file_sha256=sha(selection_path), checkpoint_sha256=complete["checkpoint_sha256"],
        attention_note="Attention weights describe contextualized token slots and are not causal explanations.", cases=cases)
    diagnostic_path.write_text(json.dumps(diagnostic, indent=2, allow_nan=False) + "\n")


def active_training_processes():
    result = subprocess.run(["ps", "-Ao", "pid=,args="], check=True, capture_output=True, text=True)
    return [line.strip().split(None, 1)[0] for line in result.stdout.splitlines()
            if "run_final_experiments.py" in line and ("--phase train" in line or "--phase=train" in line)]


def runtime_audit(final_dir, fit_arrays, output, warmups=3, repeats=10, batch_size=64):
    if active_training_processes():
        raise RuntimeError("Finish concurrent final/ablation training before the matched-hardware runtime audit")
    torch.set_num_threads(2)
    validation = np.flatnonzero(fit_arrays["split"] == "val")[:batch_size]
    if len(validation) != batch_size:
        raise ValueError("Runtime audit requires the declared 64-example validation microbatch")
    results = []
    for name in MAIN_MODELS:
        model, complete, config = None, None, None
        if name not in KINEMATIC:
            model, complete, config = load_frozen_model(final_dir / "runs" / f"{name}_seed0_none")
        batch = next(iter(DataLoader(FinalDataset(fit_arrays, validation, name, 0), batch_size=batch_size, shuffle=False)))
        operation = (lambda: (constant_acceleration if name == "ca" else constant_velocity)(batch)) if model is None else lambda: model(batch)
        if model is not None:
            model.eval()
        with torch.inference_mode():
            for _ in range(warmups):
                operation()
            durations = []
            for _ in range(repeats):
                start = time.perf_counter()
                operation()
                durations.append((time.perf_counter() - start) * 1000)
        allocated = connected = nonzero = 0
        inactive = []
        zero_gradient_tensors = []
        if model is not None:
            model.train()
            if hasattr(model, "set_training_progress"):
                model.set_training_progress(config["epochs"], config["epochs"])
            model.zero_grad(set_to_none=True)
            torch.manual_seed(755)
            if hasattr(model, "training_objective"):
                objective, _ = model.training_objective(batch)
                objective_name = "model.training_objective"
            else:
                objective, _ = training_loss(model(batch), batch)
                objective_name = "winner-take-all forecast + mode CE + gap reconstruction"
            objective.backward()
            for parameter_name, parameter in model.named_parameters():
                allocated += parameter.numel()
                if parameter.grad is None:
                    inactive.append(dict(name=parameter_name, parameters=parameter.numel()))
                else:
                    connected += parameter.numel()
                    count = int(torch.count_nonzero(parameter.grad))
                    nonzero += count
                    if not count:
                        zero_gradient_tensors.append(parameter_name)
            model.zero_grad(set_to_none=True)
            model.eval()
        else:
            objective_name = "no fitted parameters"
        result = dict(model=name, seed=0 if model is not None else None,
            parameters_allocated=allocated, parameters_connected_to_training_objective=connected,
            nonzero_gradient_elements_in_audit=nonzero, inactive_parameters=inactive,
            zero_gradient_tensors=zero_gradient_tensors, training_objective=objective_name,
            inactive_definition="Autograd grad=None after the actual declared training objective; zero-valued gradients are counted as connected.",
            batch_size=batch_size, warmup_calls=warmups, timed_calls=repeats,
            batch_ms_median=float(np.median(durations)), batch_ms_mean=float(np.mean(durations)),
            batch_ms_p10=float(np.quantile(durations, .1)), batch_ms_p90=float(np.quantile(durations, .9)),
            amortized_ms_per_example=float(np.median(durations) / batch_size),
            timing_includes="all causal input encoding, reconstruction, all declared forecast paths, and fixed-noise reverse sampling where applicable; excludes disk IO and data preparation",
            checkpoint_sha256=complete["checkpoint_sha256"] if complete else None)
        results.append(result)
        print(f"Runtime {name}: {result['batch_ms_median']:.2f} ms/batch64; connected {connected}/{allocated}", flush=True)
        del model
    document = dict(captured_local_time=datetime.now(ZoneInfo("America/New_York")).isoformat(),
        hardware=dict(os=platform.system(), os_version=platform.release(), architecture=platform.machine(),
                      logical_cpus=os.cpu_count(), torch_version=torch.__version__, python_version=platform.python_version(),
                      device="cpu", torch_intraop_threads=2, torch_interop_threads=torch.get_num_interop_threads()),
        protocol="Identical first64 validation rows, seed0 checkpoints, three warmup calls, ten inference-mode repeats; no other final training jobs active at audit start.",
        latency_note="Amortized throughput at batch64, not single-target online latency. One objective/backward audit does not prove a parameter is reachable on every example.",
        inactive_head_note="Several matched GRU controls allocate unused interaction parameters; generative encoders allocate ranked forecast heads unused by their own training objective. All are disclosed below.", methods=results)
    output.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-dir", type=Path, default=ROOT / "artifacts/final")
    parser.add_argument("--fit-data", type=Path, default=ROOT / "data/processed/womd_final_train.npz")
    parser.add_argument("--external-data", type=Path, default=ROOT / "data/processed/womd_final_external.npz")
    parser.add_argument("--figures", type=Path, default=ROOT / "output/figures")
    parser.add_argument("--skip-runtime", action="store_true", help="Reuse an existing runtime audit while rebuilding plots")
    parser.add_argument("--runtime-only", action="store_true", help="Run the runtime audit after training has finished")
    args = parser.parse_args()
    torch.set_num_threads(2)
    external = args.final_dir / "external"
    external.mkdir(exist_ok=True)
    ensure_main_runs_complete(args.final_dir)
    fit_arrays = load_data(args.fit_data)
    if args.runtime_only:
        runtime_audit(args.final_dir, fit_arrays, external / "runtime.json")
        return
    selection, selection_path = checked_selection(args.final_dir)
    summary = json.loads((external / "summary.json").read_text())
    if summary["fit_data_sha256"] != sha(args.fit_data) or summary["external_data_sha256"] != sha(args.external_data):
        raise ValueError("Analysis data differ from the externally scored frozen cohorts")
    rows = read_rows(external / "predictions.csv")
    if {r["model"] for r in rows} != set(MAIN_MODELS):
        raise ValueError("All14 frozen methods must be externally scored before building final plots")
    args.figures.mkdir(parents=True, exist_ok=True)
    plot_comparison(rows, selection["selected_model"], args.figures / "final_comparison.png")
    plot_training(args.final_dir, args.figures / "final_training_curves.png")
    write_csv(external / "failure_categories.csv", failure_categories(rows))
    write_csv(external / "final_metrics_1s.csv", [row for row in summary["by_gap"] if row["gap_seconds"] == 1])
    arrays = load_data(args.external_data)
    plot_examples(rows, arrays, args.final_dir, selection, selection_path,
                  args.figures / "final_example.png", external / "example_diagnostic.json")
    if not args.skip_runtime:
        runtime_audit(args.final_dir, fit_arrays, external / "runtime.json")
    print(json.dumps(dict(figures=str(args.figures.resolve()), diagnostics=str(external.resolve()),
                          selected_model=selection["selected_model"]), indent=2))


if __name__ == "__main__":
    main()
