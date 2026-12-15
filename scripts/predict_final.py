#!/usr/bin/env python3
"""Run one frozen checkpoint offline and export a trajectory JSON/PNG.

No fitting or full-dataset scoring is performed. Sampling uses the same
model/seed/scenario/target/mask hash as the final experiment runner.

Example:
  python scripts/predict_final.py --data data/processed/womd_final_external.npz \
      --row 12 --model scene_attention --seed 0 --output output/demo/example
"""
from __future__ import annotations  # WHAT: Enable modern type hints | WHY: Clean annotations

import argparse  # WHAT: Parse CLI arguments (--data, --row, --model) | WHY: Flexible live inference CLI
import json  # WHAT: Export JSON bundle | WHY: Inspectable predicted coordinates & metrics
from pathlib import Path  # WHAT: Cross-platform paths | WHY: Portable macOS & Colab paths
import sys  # WHAT: Python path setup | WHY: Imports src/ and scripts/

import numpy as np  # WHAT: NumPy math & metrics | WHY: Fast coordinate calculations
import torch  # WHAT: PyTorch CPU inference | WHY: Runs saved .pt checkpoints in milliseconds without GPU
from torch.utils.data import DataLoader  # WHAT: Wrap 1 row in batch=1 DataLoader | WHY: Reuses exact FinalDataset preprocessing

ROOT = Path(__file__).resolve().parents[1]  # WHAT: Project root directory | WHY: Locates artifacts/ and output/
sys.path.insert(0, str(ROOT / "src"))  # WHAT: Add `src/` to import path | WHY: Imports is755_motion models
sys.path.insert(0, str(ROOT / "scripts"))  # WHAT: Add `scripts/` to import path | WHY: Imports dataset & verifier helpers
from is755_motion.models import MODEL_NAMES, build_model, constant_acceleration, constant_velocity  # WHAT: Model factory & physics baselines | WHY: Supports predicting with any of the 14 methods
from run_experiments import load_data  # WHAT: Load compressed .npz dataset | WHY: Reads test scenario without needing raw Waymo TFRecords
from run_final_experiments import FinalDataset, current_code_hashes, sha, verify_completed_run  # WHAT: Causal dataset wrapper & SHA-256 provenance checks | WHY: Guarantees demo uses exact frozen code & weights

LABELS = {"cv": "Constant velocity", "ca": "Constant acceleration", "target_gru": "Target GRU",  # WHAT: Clean display titles for figures & tables | WHY: Consistent naming across notebook, report, and slides
          "target_map_gru": "Target + map GRU", "equal_gru": "Equal-weight GRU", "distance_gru": "Distance-weight GRU",  # WHAT: Matched GRU labels | WHY: Readable charts
          "learned_gru": "Learned-weight GRU", "transformer": "Transformer history", "scene_attention": "Scene attention",  # WHAT: Attention family labels | WHY: Readable charts
          "tcn_scene": "Temporal convolution", "graph_attention": "Graph attention", "latent_attention": "Latent attention",  # WHAT: Advanced encoder labels | WHY: Readable charts
          "conditional_vae": "Conditional VAE", "trajectory_diffusion": "Trajectory diffusion"}  # WHAT: Generative labels | WHY: Readable charts


def load_frozen_model(directory: Path):  # WHAT: Verifies checkpoint SHA-256 & loads trained model onto CPU | WHY: Ensures live demo uses exact verified frozen weights
    """Check the training configuration and checkpoint before safe weight loading."""
    directory = Path(directory)  # WHAT: Completed run folder | WHY: Holds best.pt & config.json
    complete, config = verify_completed_run(directory)  # WHAT: Check config, CSV, and .pt hashes | WHY: Tamper detection
    if config["code_sha256"] != current_code_hashes():  # WHAT: Check source files match training-time hashes | WHY: Strict provenance check (triggered if source .py files change!)
        raise ValueError("Current model/training source differs from the checkpoint's frozen source hashes")  # WHAT: Error if code drifted | WHY: Scientific reproducibility
    saved = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)  # WHAT: Load best validation weights onto CPU | WHY: Safe (`weights_only=True`) & zero GPU needed
    model = build_model(saved["model"], hidden=saved["hidden"], modes=saved["modes"])  # WHAT: Rebuild architecture (e.g. SceneAttention hidden=48, modes=6) | WHY: Match saved weights
    model.load_state_dict(saved["state_dict"])  # WHAT: Restore trained weights | WHY: Ready for inference
    model.eval()  # WHAT: Evaluation mode | WHY: Deterministic forward pass
    return model, complete, config  # WHAT: Return model & verified metadata | WHY: Used by CLI main()


@torch.no_grad()  # WHAT: Disable gradient computation | WHY: Fast CPU inference (~0.8 ms/car)
def prediction_bundle(arrays, row: int, name: str, seed: int, model=None, ablation="none", include_truth=False):  # WHAT: CORE DEMO FUNCTION — runs 1-car inference & packages inputs, outputs, and optional metrics | WHY: Powers IS755_Inference.ipynb & CLI demo
    if not 0 <= row < len(arrays["target"]):  # WHAT: Bounds check on row index (0..2243 for external test) | WHY: Clear error on out-of-range row
        raise ValueError(f"row must be between 0 and {len(arrays['target']) - 1}")  # WHAT: Error | WHY: Guard
    dataset = FinalDataset(arrays, np.asarray([row]), name, seed, ablation)  # WHAT: Wrap 1 row into causal Dataset | WHY: Generates identical deterministic sample_seed & causal masking as full eval
    batch = next(iter(DataLoader(dataset, batch_size=1, shuffle=False)))  # WHAT: Build batch of size 1 (`B=1`) | WHY: Matches model input shape [1, 41, 6], [1, 41, 8, 6], [1, 32, 4]
    if name in ("cv", "ca"):  # WHAT: Physics baseline branch | WHY: Allows comparing CV/CA side-by-side in demo plots
        result = (constant_acceleration if name == "ca" else constant_velocity)(batch)  # WHAT: Run zero-param physics formula | WHY: Instant baseline
        ranked = True  # WHAT: Single deterministic trajectory | WHY: No multi-sample averaging
    else:  # WHAT: Neural model inference branch (`scene_attention` etc.) | WHY: Runs trained model!
        if model is None:  # WHAT: Require loaded PyTorch model | WHY: Safety guard
            raise ValueError("A loaded neural checkpoint is required")  # WHAT: Error | WHY: Fail fast
        model.eval()  # WHAT: Ensure eval mode | WHY: Consistent inference
        result = model(batch)  # WHAT: Run forward pass -> outputs `reconstruction` [1,20,2], `trajectories` [1,6,30,2], `logits` [1,6] | WHY: Never touches ground truth!
        ranked = getattr(model, "ranked_modes", True)  # WHAT: True for SceneAttention/GRUs; False for CVAE/Diffusion | WHY: Selects proper point-forecast rule
    if any(not torch.isfinite(value).all() for value in result.values() if torch.is_tensor(value)):  # WHAT: Guard against NaN/Inf outputs | WHY: Reliability
        raise ValueError("Non-finite model output")  # WHAT: Abort on invalid output | WHY: Safety
    paths = result["trajectories"][0].cpu().numpy()  # WHAT: All 6 predicted future trajectories [6, 30, 2] in meters | WHY: Multimodal coverage
    logits = result["logits"][0]  # WHAT: Mode scores [6] | WHY: Ranks candidate paths
    probabilities = torch.softmax(logits, -1).cpu().numpy() if ranked else np.full(len(paths), 1 / len(paths))  # WHAT: Softmax weights (e.g. [0.466, ..., 0.274]) or uniform 1/6 | WHY: Shows relative mode confidence (uncalibrated!)
    point = paths[int(logits.argmax())] if ranked else paths.mean(0)  # WHAT: Top-ranked 3.0s path [30, 2] | SAMPLE: end [67.33, -0.61] m for row 46 | WHY: Declared single point forecast
    valid = batch["target_valid"][0].bool().cpu().numpy()  # WHAT: Target observation mask [41] (21 True frames) | WHY: Extracts exact observed history
    last = int(np.flatnonzero(valid)[-1])  # WHAT: Last observed frame index (40/35/30/20) | SAMPLE: 30 for 1s gap | WHY: Marks start of gap
    gap = int(arrays["gap_steps"][row])  # WHAT: Gap length in 0.1s frames (0, 5, 10, or 20) | SAMPLE: 10 = 1.0 s | WHY: Determines gap slice length
    times = arrays["relative_times"][row] if "relative_times" in arrays else (np.arange(71) - last) * .1  # WHAT: Elapsed timestamps [-2.0..0.0..+4.0] s | WHY: Time-axis plotting
    neighbor_valid = batch["neighbors_valid"][0, 40].bool().numpy()  # WHAT: Which of 8 neighbor slots are valid at cutoff 40 | WHY: Plots active neighbors
    map_valid = batch["map_valid"][0].bool().numpy()  # WHAT: Valid static lane points out of 32 | WHY: Plots road lanes
    output = dict(model=name, model_label=LABELS.get(name, name), seed=seed, ablation=ablation,  # WHAT: Assemble complete self-documenting JSON output | WHY: Easy inspection in demos & prediction.json
                  row_index=row, scenario_id=str(arrays["scenario_ids"][row]), target_id=str(arrays["target_ids"][row]),  # WHAT: Waymo IDs e.g. scenario "8648f5e79d851915", car "826" | WHY: Traceability
                  group_id=str(arrays["group_ids"][row]), split=str(arrays["split"][row]),  # WHAT: Disjoint cluster & split ('test') | WHY: Provenance
                  gap_steps=gap, gap_seconds=gap / 10, anchor_index=last,  # WHAT: Gap duration & anchor frame | WHY: Context
                  sample_seed=int(batch["sample_seed"][0]), units="meters; velocities meters/second",  # WHAT: Units & seed | WHY: Clear metric units
                  coordinate_frame="last observed target position and heading",  # WHAT: Origin (0,0) = target car's OWN last position (+x = forward) | WHY: Clarifies local coordinates vs ego car!
                  ranked_modes=bool(ranked), point_forecast_rule="highest_logit" if ranked else "mean_of_six_fixed_unranked_samples",  # WHAT: Point forecast rule | WHY: Fair evaluation
                  selected_rule="highest_logit" if ranked else "first_fixed_sample",  # WHAT: Selection rule | WHY: Auditability
                  probability_semantics=("Unit empirical weight on one deterministic forecast; no trajectory-likelihood or calibration claim."  # WHAT: Honest probability disclaimer | WHY: Never overclaim calibrated probabilities
                                         if name in ("cv", "ca") else  # WHAT: Kinematic disclaimer | WHY: Deterministic
                                         "Softmax mode scores over candidate trajectories; probabilistic calibration is unverified."  # WHAT: Ranked disclaimer | WHY: Calibration noted as future work!
                                         if ranked else  # WHAT: Generative disclaimer | WHY: Uniform sample weights
                                         "Uniform empirical sample weights; these are not learned trajectory likelihoods, a calibrated density, or a mode ranking."),  # WHAT: Discloses unranked sampling | WHY: Honesty
                  probabilities=probabilities.tolist(), trajectories=paths.tolist(), point_trajectory=point.tolist(),  # WHAT: Probabilities, 6 modes, and top point path | WHY: Core predictions
                  observed_times=times[:41][valid].tolist(), observed_states=batch["target"][0].numpy()[valid].tolist(),  # WHAT: 21 observed frames | SAMPLE: [-30.98,-0.36,..] to [0,0,16.47,..] | WHY: Plotting & audit
                  reconstruction=result["reconstruction"][0, :gap].cpu().tolist(),  # WHAT: Predicted missing gap positions [gap, 2] | SAMPLE: [1.65,0.0]..[16.38,0.01] | WHY: Core reconstruction output
                  reconstruction_times=times[last+1:41].tolist(), future_times=times[41:71].tolist(),  # WHAT: Gap & future timestamps | WHY: Time plots
                  neighbor_cutoff_positions=batch["neighbors"][0, 40].numpy()[neighbor_valid, :2].tolist(),  # WHAT: Neighbor (x, y) at cutoff 40 | SAMPLE: [[-1.88, 9.27], ...] | WHY: Spatial plot
                  map_points=batch["maps"][0].numpy()[map_valid, :2].tolist(),  # WHAT: 32 nearest lane points | SAMPLE: [[-0.07, -0.07], ...] | WHY: Spatial plot
                  attention_semantics=getattr(model, "attention_semantics", "Learned/contextual token weights are descriptive and are not causal explanations."))  # WHAT: Attention caveat | WHY: Predictive != causal
    if "attention" in result:  # WHAT: Include per-step neighbor attention weights if model outputs them | WHY: Visualization
        output["neighbor_attention"] = result["attention"][0].cpu().tolist()  # WHAT: [41, 8] weights | WHY: Inspection
    if "neighbor_attention_mass" in result:  # WHAT: Include total neighbor mass if available | WHY: Diagnostics
        output["neighbor_attention_mass"] = result["neighbor_attention_mass"][0].cpu().tolist()  # WHAT: [41] mass | WHY: Inspection
    if "speed_at_index20" in arrays:  # WHAT: Include target speed at shared frame 20 if present | WHY: Moving vs stationary context
        output["speed_at_index20"] = float(arrays["speed_at_index20"][row])  # WHAT: Speed m/s | WHY: Metadata
        output["moving_at_index20"] = bool(arrays["speed_at_index20"][row] >= 1)  # WHAT: Moving flag | WHY: Cohort stratum
    if include_truth:  # WHAT: Optionally score against held-out ground truth (for verification/demos) | WHY: Computes ADE, FDE, minADE6, and gap-end error for that car
        truth = arrays["future"][row]  # WHAT: Actual 3.0s future [30, 2] | WHY: Ground truth
        errors = np.linalg.norm(paths - truth[None], axis=-1)  # WHAT: Errors across all 6 modes [6, 30] | WHY: Computes minADE6
        point_errors = np.linalg.norm(point - truth, axis=-1)  # WHAT: Top-mode error [30] | WHY: Computes point ADE & FDE
        gap_errors = np.linalg.norm(result["reconstruction"][0, :gap].cpu().numpy() - arrays["reconstruction"][row, :gap], axis=-1)  # WHAT: Missing-gap error [gap] | WHY: Computes gap-end error
        output.update(truth_future=truth.tolist(), truth_reconstruction=arrays["reconstruction"][row, :gap].tolist(),  # WHAT: Attach ground-truth paths | WHY: Side-by-side actual vs inferred plot
                      metrics=dict(ade_point=float(point_errors.mean()), fde_point=float(point_errors[-1]),  # WHAT: Point ADE & FDE (m) | SAMPLE: Set 6 -> 0.330 m ADE | WHY: Headline accuracy
                                   minade6=float(errors.mean(-1).min()), minfde6=float(errors[:, -1].min()),  # WHAT: Oracle best of 6 modes | WHY: Multimodal coverage
                                   gap_mean_error=float(gap_errors.mean()) if gap else None,  # WHAT: Mean error in missing gap (None if 0.0s) | WHY: Gap accuracy
                                   gap_end_error=float(gap_errors[-1]) if gap else None))  # WHAT: Error right at cutoff 40 | SAMPLE: Set 6 -> 0.048 m! | WHY: Primary gap metric
    return output  # WHAT: Return full inference dictionary | WHY: Ready for JSON or plotting


def draw_prediction(ax, bundle, cv_bundle=None, title=None):  # WHAT: Renders top-down 2D map view of lanes, neighbors, observed path, gap, and 6 future predictions | WHY: Clear visual intuition
    observed = np.asarray(bundle["observed_states"])  # WHAT: Observed history | WHY: Blue line
    paths, point = np.asarray(bundle["trajectories"]), np.asarray(bundle["point_trajectory"])  # WHAT: 6 modes + top point forecast | WHY: Predicted futures
    gap = np.asarray(bundle["reconstruction"])  # WHAT: Predicted missing gap | WHY: Orange segment
    maps, neighbors = np.asarray(bundle["map_points"]), np.asarray(bundle["neighbor_cutoff_positions"])  # WHAT: Static lanes + neighbors | WHY: Scene context
    if maps.size:  # WHAT: Plot road lane dots | WHY: Visual road context
        ax.scatter(maps[:, 0], maps[:, 1], s=6, color="#cbd5df", alpha=.7, label="Lane samples", zorder=0)  # WHAT: Light gray lane points | WHY: Uncluttered background
    if neighbors.size:  # WHAT: Plot nearby cars | WHY: Visual social context
        ax.scatter(neighbors[:, 0], neighbors[:, 1], marker="^", s=22, color="#8896a3", label="Available neighbors", zorder=1)  # WHAT: Gray triangles | WHY: Distinguish from target
    for index, path in enumerate(paths):  # WHAT: Draw all 6 candidate trajectories | WHY: Shows multimodal uncertainty
        ax.plot(path[:, 0], path[:, 1], color="#91acd0", alpha=.45, linewidth=.9, label="Six forecast modes/samples" if index == 0 and len(paths) > 1 else None)  # WHAT: Faint blue mode curves | WHY: Highlights spread
    ax.plot(observed[:, 0], observed[:, 1], "o-", ms=2.3, linewidth=2, color="#37638d", label="Observed target")  # WHAT: Solid observed track | WHY: Past 2.1s
    if gap.size:  # WHAT: Draw reconstructed missing gap if gap > 0 | WHY: Shows how model bridges perception dropout
        joined = np.vstack((observed[-1, :2], gap))  # WHAT: Connect anchor to gap | WHY: Continuous curve
        ax.plot(joined[:, 0], joined[:, 1], linewidth=2.1, color="#dc8d2d", label="Estimated missing segment")  # WHAT: Orange gap curve | WHY: Highlights missing interval
    cutoff = gap[-1] if gap.size else observed[-1, :2]  # WHAT: Position at cutoff 40 | WHY: Connects gap to 3s forecast
    joined = np.vstack((cutoff, point))  # WHAT: Connect cutoff to future | WHY: Continuous curve
    ax.plot(joined[:, 0], joined[:, 1], linewidth=2.2, color="#195faa", label="Model point forecast")  # WHAT: Dark blue point forecast | WHY: Top prediction
    if cv_bundle is not None:  # WHAT: Optional Constant Velocity overlay | WHY: Visually shows how SceneAttention beats straight-line CV!
        cv_path = np.asarray(cv_bundle["point_trajectory"])  # WHAT: CV forecast | WHY: Baseline comparison
        ax.plot(cv_path[:, 0], cv_path[:, 1], "--", linewidth=1.6, color="#7c6350", label="Constant velocity")  # WHAT: Dashed brown CV line | WHY: Clear contrast
    bounds = [observed[:, :2], point]  # WHAT: Collect points for axis scaling | WHY: Auto-zoom nicely
    if "truth_future" in bundle:  # WHAT: Overlay held-out ground truth if `--include-truth` passed | WHY: Visual accuracy proof
        truth = np.asarray(bundle["truth_future"])  # WHAT: Actual 3s path | WHY: Ground truth
        missing = np.asarray(bundle["truth_reconstruction"])  # WHAT: Actual gap path | WHY: Ground truth
        whole_truth = np.vstack((observed[-1, :2], missing, truth)) if missing.size else np.vstack((observed[-1, :2], truth))  # WHAT: Full actual curve | WHY: Continuous truth
        ax.plot(whole_truth[:, 0], whole_truth[:, 1], color="#253038", linewidth=1.5, linestyle=":", label="Held-out annotation")  # WHAT: Dotted dark ground truth | WHY: Compare actual vs inferred
        bounds.append(truth)  # WHAT: Include truth in bounds | WHY: Never clip plot
    bounds = np.vstack(bounds)  # WHAT: Stack all bounds | WHY: Compute min/max
    lower, upper = bounds.min(0), bounds.max(0)  # WHAT: Bounding box | WHY: Auto-framing
    padding = np.maximum((upper-lower) * .12, 3)  # WHAT: >= 3m margin | WHY: Readable whitespace
    ax.set_xlim(lower[0]-padding[0], upper[0]+padding[0])  # WHAT: Set X range | WHY: Framing
    ax.set_ylim(lower[1]-padding[1], upper[1]+padding[1])  # WHAT: Set Y range | WHY: Framing
    ax.set_aspect("equal", adjustable="box")  # WHAT: Equal 1:1 meter scaling | WHY: Preserves true road curvature without stretching!
    ax.set_xlabel("Local x (m)")  # WHAT: Forward axis label | WHY: Units
    ax.set_ylabel("Local y (m)")  # WHAT: Lateral axis label | WHY: Units
    ax.grid(alpha=.15)  # WHAT: Subtle grid | WHY: Read distances
    ax.set_title(title or f"{bundle['model_label']} | {bundle['gap_seconds']:g} s observation gap", fontsize=11)  # WHAT: Plot title | WHY: Context


def draw_time_prediction(axes, bundle):  # WHAT: Plots Local x(t) and Local y(t) vs seconds | WHY: Shows straight-road acceleration/braking much clearer than top-down X-Y!
    """Readable coordinate-time curves even for nearly straight long road traces."""
    observed, point = np.asarray(bundle["observed_states"]), np.asarray(bundle["point_trajectory"])  # WHAT: Observed & predicted coords | WHY: Plot data
    observed_times, future_times = np.asarray(bundle["observed_times"]), np.asarray(bundle["future_times"])  # WHAT: Time axes | WHY: X axis seconds
    gap, gap_times = np.asarray(bundle["reconstruction"]), np.asarray(bundle["reconstruction_times"])  # WHAT: Gap predictions & times | WHY: Missing region
    paths = np.asarray(bundle["trajectories"])  # WHAT: All 6 modes | WHY: Show multimodal spread vs time
    cutoff = gap[-1] if gap.size else observed[-1, :2]  # WHAT: Cutoff position | WHY: Stitch forecast
    cutoff_time = gap_times[-1] if gap_times.size else observed_times[-1]  # WHAT: Cutoff timestamp | WHY: Stitch forecast
    for component, axis in enumerate(axes):  # WHAT: Panel 0 = forward x(t), Panel 1 = lateral y(t) | WHY: Separates longitudinal braking from lateral lane change!
        for index, path in enumerate(paths):  # WHAT: Draw 6 future modes | WHY: Spread
            axis.plot(future_times, path[:, component], color="#9db3d2", linewidth=.9, alpha=.5,  # WHAT: Faint mode lines | WHY: Background
                      label="Forecast modes/samples" if index == 0 and len(paths) > 1 else None)  # WHAT: Legend once | WHY: Clean legend
        axis.plot(observed_times, observed[:, component], color="#37638d", linewidth=2, label="Observed target")  # WHAT: Observed curve | WHY: History
        if gap.size:  # WHAT: Draw gap segment | WHY: Missing interval
            axis.plot(np.r_[observed_times[-1], gap_times], np.r_[observed[-1, component], gap[:, component]],  # WHAT: Connect anchor to gap | WHY: Continuity
                      color="#dc8d2d", linewidth=2, label="Estimated missing segment")  # WHAT: Orange curve | WHY: Visual clarity
        axis.plot(np.r_[cutoff_time, future_times], np.r_[cutoff[component], point[:, component]],  # WHAT: Connect cutoff to forecast | WHY: Continuity
                  color="#195faa", linewidth=2.1, label="Point forecast")  # WHAT: Blue forecast | WHY: Main prediction
        if "truth_future" in bundle:  # WHAT: Overlay held-out truth | WHY: Accuracy comparison
            missing = np.asarray(bundle["truth_reconstruction"])  # WHAT: True gap | WHY: Ground truth
            truth = np.asarray(bundle["truth_future"])  # WHAT: True future | WHY: Ground truth
            path = np.vstack((observed[-1, :2], missing, truth)) if missing.size else np.vstack((observed[-1, :2], truth))  # WHAT: Stitch truth | WHY: Continuous reference
            axis.plot(np.r_[observed_times[-1], gap_times, future_times], path[:, component], ":", color="#253038", linewidth=1.5, label="Reference annotation")  # WHAT: Dotted truth | WHY: Visual comparison
        axis.axvline(0, color="#b58f51", alpha=.7, linewidth=.8)  # WHAT: Line at t=0 (last observed frame) | WHY: Marks start of dropout
        if gap_times.size:  # WHAT: Shade missing observation gap [0..cutoff] | WHY: Highlights blind interval
            axis.axvline(cutoff_time, color="#8599b5", alpha=.7, linewidth=.8)  # WHAT: Line at cutoff 40 | WHY: Marks start of 3s forecast
            axis.axvspan(0, cutoff_time, color="#e4ba76", alpha=.09)  # WHAT: Light amber shading | WHY: Easy visual cue
        axis.set_ylabel(f"Local {'x' if component == 0 else 'y'} (m)")  # WHAT: Axis label | WHY: Metric units
        axis.grid(alpha=.15)  # WHAT: Grid | WHY: Readability
        axis.margins(x=.02)  # WHAT: Tight margins | WHY: Clean look
    axes[-1].set_xlabel("Time from last observed target state (s)")  # WHAT: Shared time axis label | WHY: Explains t=0 anchor


def main():  # WHAT: CLI ENTRYPOINT — runs offline inference on 1 example & writes .json + .png | WHY: Zero training, millisecond CPU demo
    parser = argparse.ArgumentParser(description=__doc__)  # WHAT: Build parser | WHY: CLI flags
    parser.add_argument("--data", required=True, type=Path)  # WHAT: Input .npz file e.g. womd_final_external.npz | WHY: Source data
    parser.add_argument("--row", required=True, type=int)  # WHAT: Example row index e.g. 46 or 1822 | WHY: Selects vehicle + gap
    parser.add_argument("--model", choices=MODEL_NAMES)  # WHAT: Model name (defaults to validation winner `scene_attention`) | WHY: Flexible comparison
    parser.add_argument("--seed", type=int, default=0)  # WHAT: Seed 0/1/2 (default 0) | WHY: Checkpoint choice
    parser.add_argument("--final-dir", type=Path, default=ROOT / "artifacts/final")  # WHAT: Artifacts folder | WHY: Locates selection & runs
    parser.add_argument("--checkpoint", type=Path, help="Verified best.pt; defaults to the chosen model/seed under --final-dir")  # WHAT: Optional explicit checkpoint | WHY: Override path
    parser.add_argument("--output", type=Path, default=ROOT / "output/demo/prediction")  # WHAT: Output file prefix | WHY: Writes .json and .png
    parser.add_argument("--include-truth", action="store_true", help="Include held-out annotations and single-case diagnostic errors")  # WHAT: Attach truth + metrics | WHY: Demo evaluation
    parser.add_argument("--plot-style", choices=("time", "space"), default="time", help="Coordinate-time curves, or a spatial plot with equal metric aspect")  # WHAT: Time or space plot | WHY: Readable visuals
    args = parser.parse_args()  # WHAT: Parse CLI | WHY: Read user flags
    torch.set_num_threads(2)  # WHAT: 2 CPU threads | WHY: Matches frozen protocol
    model_name = args.model  # WHAT: Requested model | WHY: Check default
    selection = None  # WHAT: Frozen selection metadata | WHY: Provenance
    if model_name is None:  # WHAT: Default to frozen validation winner (`scene_attention`) | WHY: Zero post-hoc selection
        selection_path = args.final_dir / "selection_frozen.json"  # WHAT: Selection lock file | WHY: Proves pre-test choice
        selection = json.loads(selection_path.read_text())  # WHAT: Read selection | WHY: Get winning name
        model_name = selection["selected_model"]  # WHAT: `scene_attention` | WHY: Winner
    model, complete, config = None, None, None  # WHAT: Placeholders | WHY: Optional for CV/CA
    if model_name not in ("cv", "ca"):  # WHAT: Load verified checkpoint for neural models | WHY: Restore trained weights
        checkpoint = args.checkpoint or args.final_dir / "runs" / f"{model_name}_seed{args.seed}_none" / "best.pt"  # WHAT: Locate best.pt | WHY: Default run path
        if checkpoint.name != "best.pt":  # WHAT: Require best.pt | WHY: Safety guard
            parser.error("--checkpoint must point to a verified completed run's best.pt")  # WHAT: Error | WHY: Provenance
        model, complete, config = load_frozen_model(checkpoint.parent)  # WHAT: Verify SHA-256 & load model | WHY: Integrity
        if complete["model"] != model_name or complete["seed"] != args.seed:  # WHAT: Verify requested model/seed matches checkpoint | WHY: Consistency
            parser.error("Requested model/seed differs from the verified checkpoint")  # WHAT: Error | WHY: Safety
    arrays = load_data(args.data)  # WHAT: Load .npz arrays | WHY: Fast offline read
    digest = sha(args.data)  # WHAT: Hash dataset | WHY: Provenance check
    approval = ROOT / "artifacts/final_data_verification.json"  # WHAT: Approved dataset hashes | WHY: Integrity
    if approval.exists():  # WHAT: Verify dataset hash if registry exists | WHY: Ensures authentic external test
        approved = json.loads(approval.read_text())  # WHAT: Load registry | WHY: Compare hashes
        matching = [item for item in approved["datasets"] if Path(item["path"]).name == args.data.name]  # WHAT: Find matching dataset | WHY: Check hash
        if matching and digest != matching[0]["sha256"]:  # WHAT: Reject modified .npz | WHY: Data integrity
            raise ValueError("Data checksum differs from the audited frozen cohort")  # WHAT: Error | WHY: Safety
    bundle = prediction_bundle(arrays, args.row, model_name, args.seed, model, include_truth=args.include_truth)  # WHAT: Run single-car CPU inference | WHY: Produces predictions & metrics
    bundle.update(data_sha256=digest, data_path=str(args.data.resolve()),  # WHAT: Attach provenance fields | WHY: Auditable output
                  checkpoint_sha256=complete["checkpoint_sha256"] if complete else None,  # WHAT: Checkpoint hash | WHY: Traceability
                  checkpoint_validation_score=complete["validation_score"] if complete else None,  # WHAT: Val score (1.5146) | WHY: Traceability
                  selected_architecture_rule=selection.get("selection_rule") if selection else None,  # WHAT: Selection rule | WHY: Auditability
                  execution="offline single-case inference; no training or full-dataset evaluation")  # WHAT: Execution note | WHY: Honesty
    args.output.parent.mkdir(parents=True, exist_ok=True)  # WHAT: Create output folder | WHY: Ready to write
    json_path, image_path = args.output.with_suffix(".json"), args.output.with_suffix(".png")  # WHAT: Output .json and .png paths | WHY: Paired artifacts
    json_path.write_text(json.dumps(bundle, indent=2, allow_nan=False) + "\n")  # WHAT: Write JSON bundle | WHY: Inspectable numbers
    import matplotlib  # WHAT: Import matplotlib lazily | WHY: Only needed for saving PNG
    matplotlib.use("Agg")  # WHAT: Headless image backend | WHY: Works without GUI display
    import matplotlib.pyplot as plt  # WHAT: Pyplot interface | WHY: Plotting
    if args.plot_style == "space":  # WHAT: Spatial X-Y map plot | WHY: Shows lanes & curves
        fig, ax = plt.subplots(figsize=(7.4, 5.3))  # WHAT: Create figure | WHY: Readable size
        draw_prediction(ax, bundle)  # WHAT: Draw 2D spatial trajectories | WHY: Visual inspection
        ax.legend(fontsize=8, loc="best")  # WHAT: Add legend | WHY: Clarity
        fig.tight_layout()  # WHAT: Clean layout | WHY: No clipped labels
    else:  # WHAT: Default x(t), y(t) coordinate-time plot | WHY: Highlights longitudinal braking/speed clearly
        fig, axes = plt.subplots(2, 1, figsize=(7.6, 6), sharex=True)  # WHAT: 2 stacked axes | WHY: X and Y vs time
        draw_time_prediction(axes, bundle)  # WHAT: Draw time curves | WHY: Visual comparison
        handles, labels = axes[0].get_legend_handles_labels()  # WHAT: Shared legend handles | WHY: Single tidy legend
        fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(.5, .005))  # WHAT: Place legend below plots | WHY: Uncluttered view
        fig.suptitle(f"{bundle['model_label']} | {bundle['gap_seconds']:g} s observation gap", fontsize=13)  # WHAT: Title | WHY: Context
        fig.tight_layout(rect=(0, .10, 1, .96))  # WHAT: Adjust layout for legend | WHY: Clean spacing
    fig.savefig(image_path, dpi=180, bbox_inches="tight")  # WHAT: Save 180-DPI PNG | WHY: Crisp slide/notebook graphic
    plt.close(fig)  # WHAT: Close figure | WHY: Free memory
    print(json.dumps(dict(json=str(json_path.resolve()), plot=str(image_path.resolve()),  # WHAT: Print output paths & seed | WHY: Quick CLI confirmation
                          model=model_name, sample_seed=bundle["sample_seed"]), indent=2))  # WHAT: End summary | WHY: Done


if __name__ == "__main__":  # WHAT: Script guard | WHY: Runs CLI only when executed directly
    main()  # WHAT: Invoke CLI | WHY: Entry point
