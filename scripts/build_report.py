#!/usr/bin/env python3
"""Build the midterm report from completed manifests and measured result exports.

Default execution refuses to create a final report before all registered-pilot
model/seed runs finish. --allow-pending creates an explicitly provisional preview.
The PDF skill's operation marker is a session action, not repeated by this script.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
from pathlib import Path
import re
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
TITLE = "Interaction-Aware Vehicle Position Reconstruction and Trajectory Forecasting under Missing Observations"
MODELS = ["cv", "ca", "target_gru", "target_map_gru", "equal_gru", "distance_gru", "learned_gru", "transformer", "scene_attention"]
LABELS = {"cv": "Constant velocity", "ca": "Constant acceleration", "target_gru": "Target-only GRU",
          "target_map_gru": "Target + map GRU", "equal_gru": "Equal-weight GRU", "distance_gru": "Distance-weight GRU",
          "learned_gru": "Learned-weight GRU", "transformer": "Hybrid history transformer", "scene_attention": "Scene-attention transformer"}
SHORT = {"cv": "CV", "ca": "CA", "target_gru": "Target GRU", "target_map_gru": "Target + map GRU",
         "equal_gru": "Equal GRU", "distance_gru": "Distance GRU", "learned_gru": "Learned GRU",
         "transformer": "Hybrid transformer", "scene_attention": "Scene attention"}
BLUE, INK, GRAY = colors.HexColor("#16516c"), colors.HexColor("#172b38"), colors.HexColor("#526571")


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def number(value, digits=3):
    return f"{float(value):.{digits}f}" if value is not None and math.isfinite(float(value)) else "-"


def comma(value):
    return f"{int(value):,}" if value is not None else "pending"


def metric(summary, model, gap, key):
    rows = [r for r in summary.get("by_gap", []) if r["model"] == model and r["gap_seconds"] == gap]
    return rows[0].get(key) if rows else None


def seed_spread(summary, model, gap, key):
    values = [r[key] for r in summary.get("by_seed_gap", [])
              if r["model"] == model and r["gap_seconds"] == gap and r.get(key) is not None]
    return statistics.stdev(values) if len(values) > 1 else None


def clean_text(text):
    return text.replace("\u2013", "-").replace("\u2014", "-").replace("\u2011", "-").replace("\u00a0", " ")


def completion(summary):
    missing = []
    for model in MODELS:
        rows = [r for r in summary.get("by_gap", []) if r["model"] == model]
        if len(rows) != 4:
            missing.append(f"{model}: four gap summaries")
        if model not in ("cv", "ca"):
            seeds = {r["seed"] for r in summary.get("runs", []) if r["model"] == model}
            if seeds != {0, 1, 2}:
                missing.append(f"{model}: seeds 0,1,2")
    return missing


def make_plot(summary, output):
    selected = ["cv", "ca", "distance_gru", "learned_gru", "scene_attention"]
    palette = ["#788894", "#ad6b41", "#9b68a7", "#249a8d", "#155673"]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.2), constrained_layout=True)
    for model, color in zip(selected, palette):
        for ax, key in zip(axes, ["gap_end_error", "ade_top1"]):
            gaps = [.5, 1., 2.] if key == "gap_end_error" else [0., .5, 1., 2.]
            values = [metric(summary, model, gap, key) for gap in gaps]
            if all(v is not None for v in values):
                ax.plot(gaps, values, marker="o", ms=4, lw=1.7, color=color, label=SHORT[model])
    for ax, title in zip(axes, ["Position error at end of missing interval", "Top-probability future ADE"]):
        ax.set_title(title, fontsize=10, loc="left", weight="bold")
        ax.set_xlabel("Target observation gap (seconds)", fontsize=9)
        ax.set_ylabel("Error (metres; lower is better)", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.set_xticks([0, .5, 1, 2])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    handles, labels = axes[1].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.19), fontsize=8, frameon=False)
    else:
        axes[0].text(.5, .5, "Real-pilot runs pending", transform=axes[0].transAxes, ha="center")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_pages(manifest, real, synthetic, download, config, pending, cache=None, runtime=None, diagnostic=None):
    cache, runtime, diagnostic = cache or {}, runtime or [], diagnostic or {}
    pages = []
    def page(title):
        result = [("h1", title)]
        pages.append(result)
        return result
    def para(p, text):
        p.append(("p", text))
    def heading(p, text):
        p.append(("h2", text))
    def table(p, headers, rows, widths=None):
        p.append(("table", headers, rows, widths))
    def note(p, text):
        p.append(("note", text))

    p = page("Project overview and objectives")
    p.insert(0, ("cover", TITLE))
    p.insert(1, ("subtitle", "IS 755 Advanced Artificial Intelligence | Team Vision | Vamsi and Sriman"))
    p.insert(2, ("subtitle", "Midterm progress report | Due November 9, 2026 | Prepared November 8, 2026"))
    if pending:
        note(p, "PROVISIONAL PREVIEW: registered-data training is still running. This preview is not the final submission artifact.")
    elif real.get("primary_paired_contrast"):
        finding = real["primary_paired_contrast"]
        lo, hi = finding["ci95"]
        outcome = ("Distance weighting performed better than learned weighting on the prespecified pilot endpoint."
                   if lo > 0 else "Learned weighting performed better on the prespecified pilot endpoint."
                   if hi < 0 else "The pilot did not resolve a clear learned-versus-distance advantage.")
        note(p, f"MIDTERM FINDING: {outcome} Learned minus distance error: {number(finding['difference'], 4)} m; 95% source-group bootstrap interval [{number(lo, 4)}, {number(hi, 4)}] m. This conclusion is conditional on the small registered subset and fitted seeds.")
    heading(p, "Significance and motivation")
    para(p, "A previously tracked vehicle may become temporarily unobserved while it brakes, turns, or continues at nearly constant speed. Extrapolating the last velocity ignores those changes. Nearby road users and lane geometry can offer additional predictive information, but proximity alone does not identify which neighbors matter. This project studies when interaction information helps reconstruct a known vehicle's position and predict its future path.")
    heading(p, "Problem description and background")
    para(p, "Given approximately two seconds of a non-recording vehicle's observed motion, static lane points, and available neighbor annotations, estimate the target's two-dimensional positions through a terminal observation gap and forecast three seconds beyond a shared cutoff. Target states inside the gap are withheld from inputs but retained as supervision. Neighbor information may arrive during the gap, so the missing-interval task is filtering/reconstruction; the future forecast uses no agent states after the cutoff.")
    para(p, "This is a controlled annotation-masking experiment on the Waymo Open Motion Dataset (WOMD), not verified physical-occlusion inference or recovery from a production detector. Track identities are known. Heading is held at its last observed value during rollout; the supervised reconstruction output is position, rather than a complete vehicle state.")
    heading(p, "Overall objectives")
    table(p, ["Objective", "Operational test"], [
        ["Reconstruct missing positions", "Measure average and endpoint position error for 0.5, 1, and 2 s terminal gaps; retain a zero-gap control."],
        ["Test neighbor weighting", "Compare equal, inverse-distance, and learned weights under the same GRU backbone, data, masks, and training budget."],
        ["Evaluate an attention-first model", "Use a compact GRU-free scene transformer; compare it with kinematic and recurrent controls without asserting a published-model reproduction."],
        ["Make results reviewable", "Preserve source hashes, frozen source-group splits, three fitted seeds, checkpoints, per-example errors, subgroup analysis, and a rerunnable notebook."],
    ], [.28, .72])
    note(p, "Prespecified primary comparison: learned-weight GRU minus distance-weight GRU on the 1 s gap endpoint-position error. Negative differences favor learned weighting. No algorithmic novelty or state-of-the-art claim is made.")

    p = page("Related works and positioning")
    para(p, "The study uses established attention and motion-forecasting ideas to test a narrow applied question. The distinction is the controlled terminal-gap protocol for an already observed target; that distinction alone does not establish research novelty.")
    table(p, ["Work", "Connection to this study"], [
        ["Social Attention [1]", "Learns the relative importance of surrounding pedestrians beyond proximity. This directly precedes the learned-versus-distance motivation; learned social relevance is established."],
        ["AgentFormer [2]", "Models joint social-temporal dependencies with agent-aware attention. Our compact models do not reproduce its architecture, latent intent model, or published evaluation."],
        ["Scene Informer [3]", "Combines transformer-based occupancy/occlusion inference and forecasting on WOMD. Our target is already identified, and we do not output occupancy or discover unknown agents."],
        ["Physics-informed prediction [4]", "Addresses missing observations through reconstruction and physical constraints. Our model instead uses a contiguous terminal gap and physical position/velocity rollout."],
        ["Wayformer [5]", "Demonstrates attention-based fusion of heterogeneous agent and map inputs. It motivates an attention-first comparator; this implementation is a smaller custom system."],
        ["Recognition Beyond Perception [6]", "Establishes environmental-model completion for occluded vehicles. Its publication record is verified; inaccessible publisher full text limits detailed architecture comparison."],
    ], [.25, .75])
    heading(p, "References")
    references = [
        "[1] A. Vemula, K. Muelling, and J. Oh. Social Attention: Modeling Attention in Human Crowds. ICRA, 2018, pp. 4601-4607. https://arxiv.org/abs/1710.04689",
        "[2] Y. Yuan, X. Weng, Y. Ou, and K. M. Kitani. AgentFormer: Agent-Aware Transformers for Socio-Temporal Multi-Agent Forecasting. ICCV, 2021, pp. 9813-9823. https://arxiv.org/abs/2103.14023",
        "[3] B. Lange, J. Li, and M. J. Kochenderfer. Scene Informer: Anchor-based Occlusion Inference and Trajectory Prediction in Partially Observable Environments. ICRA, 2024. https://arxiv.org/abs/2309.13893",
        "[4] H. Liao, C. Wang, Z. Li, Y. Li, B. Wang, G. Li, and C. Xu. Physics-Informed Trajectory Prediction for Autonomous Driving under Missing Observation. IJCAI, 2024, pp. 6841-6849. https://doi.org/10.24963/ijcai.2024/756",
        "[5] N. Nayakanti, R. Al-Rfou, A. Zhou, K. Goel, K. S. Refaat, and B. Sapp. Wayformer: Motion Forecasting via Simple & Efficient Attention Networks. arXiv:2207.05844, 2022. https://arxiv.org/abs/2207.05844",
        "[6] M. Krueger, P. Palmer, C. Diehl, T. Osterburg, and T. Bertram. Recognition Beyond Perception: Environmental Model Completion by Reasoning for Occluded Vehicles. IEEE RA-L 7(4), 2022, pp. 10999-11006. https://doi.org/10.1109/LRA.2022.3196459",
        "[7] S. Ettinger et al. Large Scale Interactive Motion Forecasting for Autonomous Driving: The Waymo Open Motion Dataset. ICCV, 2021. https://arxiv.org/abs/2104.10133",
    ]
    for reference in references:
        p.append(("ref", reference))
    note(p, "Dataset fields follow the official Scenario/Map protobuf schemas. Bibliographic records and primary links are also stored in docs/references.bib; full-text access limitations are recorded in the project review documents.")

    p = page("Current progress and data acquisition")
    completed = len(real.get("runs", []))
    para(p, f"Current implementation includes registered WOMD acquisition, source-record preprocessing, recurrent weighting controls, and the GRU-free scene-attention model. The pilot export records {completed} completed neural fits; CV and CA require no fitting. All result tables use saved evaluation exports.")
    heading(p, "Data sources and scope")
    table(p, ["Evidence layer", "Actual scope", "Purpose"], [
        ["Official repository fixtures", "2 scenes; 33 eligible vehicle targets; 132 target/mask pairs", "Parser, CRC32C, coordinate, masking, and kinematic smoke checks."],
        ["Synthetic engineering set", "160 train / 40 validation / 60 test scenarios; 4 gap masks per scenario", "Debug learning and social aggregation under constructed correlated motion; not WOMD evidence."],
        ["Registered WOMD pilot", f"{comma(manifest.get('source_records_scanned'))} scanned source records; {comma(manifest.get('source_records'))} parsed; {comma(manifest.get('selected_targets'))} selected vehicle targets", "Measured real-data model comparisons on one cutoff per approximately 20 s source record."],
    ], [.23, .36, .41])
    bytes_downloaded = cache.get("bytes", download.get("bytes_downloaded", 0))
    if cache:
        acquisition = (f"The retained cache contains {comma(cache.get('files'))} files totaling {bytes_downloaded / 2**30:.3f} GiB: "
                       f"{comma(cache.get('records'))} serialized TFRecord records, not independent driving sources. "
                       "The initial 15 GiB vector-window download was supplemented with four original approximately 20 s source files for the pilot. "
                       "All retained files match official object-metadata MD5 values and pass TFRecord length/payload CRC32C checks.")
    else:
        acquisition = f"The acquisition log records {bytes_downloaded / 2**30:.2f} GiB downloaded at report-build time."
    para(p, "Access uses an existing authorized Google credentials session and the official v1.3.1 bucket. " + acquisition + " Download volume is separate from the subset actually processed and trained. No account token or registered raw data is included in the submission archive.")
    source_rows = []
    for split in ["train", "val", "test"]:
        source_rows.append([{"train": "Training", "val": "Validation", "test": "Held-out test"}[split],
                            comma(manifest.get("contributing_source_records_by_split", {}).get(split)),
                            comma(manifest.get("selected_targets_by_split", {}).get(split)),
                            comma(manifest.get("examples_by_split", {}).get(split))])
    heading(p, "Frozen pilot split inventory")
    table(p, ["Split", "Contributing source groups", "Unique targets", "Target/mask pairs"], source_rows, [.23, .29, .23, .25])
    para(p, "A SHA-256-based 70/15/15 split keeps each source record's targets and masks together. A separate ID hash selects at most two eligible vehicles per source, without future-speed or maneuver ranking. Official 9 s validation windows are excluded from this pilot.")
    speed = manifest.get("selected_speed_index30_mps", {})
    completeness = manifest.get("all_vehicle_observation_completeness0to70", {})
    para(p, f"Exploratory checks: {comma(manifest.get('all_eligible_targets'))} vehicles meet the common eligibility rule before the throughput cap. Of the {comma(speed.get('count'))} selected targets, {comma(speed.get('at_least1mps'))} move at least 1 m/s at index 30; median speed is {number(speed.get('median'), 2)} m/s. Mean vehicle annotation completeness over indices 0-70 is {number(completeness.get('mean'), 3)}. The eight-neighbor cap truncates {comma(manifest.get('neighbor8_cap_truncated_examples'))} selected target/mask examples.")
    excluded = manifest.get("excluded_source_records", [])
    exclusion_count = "1 source record was" if len(excluded) == 1 else f"{len(excluded)} source records were"
    note(p, f"Integrity and exclusions: file SHA-256 fingerprints and TFRecord CRC32C checks are retained. {exclusion_count} excluded for timestamp/track-length mismatch; no alignment was guessed or padded. A first-shard convenience pilot and common complete-label cohort are selective, so these counts do not establish dataset-wide representativeness.")
    if runtime:
        heading(p, "Measured model size and inference cost")
        cost_rows = []
        for model in ["distance_gru", "learned_gru", "scene_attention"]:
            row = next((r for r in runtime if r["model"] == model), None)
            if row:
                cost_rows.append([SHORT[model], comma(row.get("parameters_allocated")),
                                  comma(row.get("parameters_connected_to_training_loss")),
                                  number(row.get("milliseconds_per_batch"), 1)])
        table(p, ["Model", "Allocated parameters", "Loss-connected parameters", "ms / 64 examples"], cost_rows, [.28, .24, .26, .22])
        note(p, "CPU, two threads; three warmups and ten timed batches. Loss-connected counts indicate gradient-tensor presence, not learned importance. Batch throughput does not measure deployed online latency.")

    p = page("Implementation: preprocessing and methods")
    heading(p, "Observation masking and preprocessing")
    para(p, "The cutoff is fixed at index 40. Every example has 21 observed target samples spanning approximately two seconds. Larger gaps move that history earlier; therefore the between-gap comparison changes staleness and the history interval. Models remain paired on identical targets within each gap. Actual timestamps, rather than a fixed 0.1 s interval, drive kinematic integration and forecast elapsed time.")
    table(p, ["Nominal gap", "Observed target history", "Withheld positions", "Future forecast labels"], [
        ["0 s", "20-40", "None", "41-70"], ["0.5 s", "15-35", "36-40", "41-70"],
        ["1 s", "10-30", "31-40", "41-70"], ["2 s", "0-20", "21-40", "41-70"],
    ], [.17, .29, .26, .28])
    para(p, "Coordinates are centered and rotated using the last observed target position and heading. Neighbors are the eight nearest other tracks within 50 m that are valid at that last observation; candidate IDs stay fixed through the gap. Per-step validity masks suppress unavailable neighbors. Static context consists of the 32 nearest lane-centerline points with tangent vectors. The target's withheld position, velocity, and heading are zeroed before inference. Future labels and future-validity flags are excluded from model features and neighbor/map selection; future validity determines label-cohort eligibility only.")
    heading(p, "Main model: scene-attention transformer")
    para(p, "Independent state/time token embeddings are summarized with prefix-only temporal attention. At each hidden step, a small scene transformer processes one target-history token, up to eight currently available neighbor-prefix tokens, and 32 static lane tokens. A query built from the current estimated position, velocity, observation age, and target history attends to these contextualized scene tokens. The architecture contains no GRU; a physical position/velocity rollout connects successive hidden steps.")
    p.append(("formula", "a(t) = MLP(context(t), estimated_position(t-1), estimated_velocity(t-1), age(t))"))
    p.append(("formula", "p(t) = p(t-1) + v(t-1) dt + 0.5 a(t) dt^2;   v(t) = v(t-1) + a(t) dt"))
    para(p, "A six-mode residual decoder predicts future paths beyond the shared cutoff, and a classification head assigns mode scores. Winner-take-all future regression, mode cross-entropy, and masked position-reconstruction loss train the model. Scores are not asserted to be calibrated probabilities. Heading is not reconstructed as an output.")
    heading(p, "What dynamic neighbor weights mean")
    para(p, "The main model's multihead query attention is recomputed as the estimated target state, age, and available neighbor motion change. The neighbor slice is normalized conditionally on attention falling on a neighbor slot; raw neighbor-slot attention mass is also retained. Scene self-attention has already mixed information across tokens, so these weights indicate attention to contextualized slots, not causal importance of an individual vehicle.")
    note(p, "Causal boundary: hidden-step reconstruction at t may use neighbor annotations through t. Prefix temporal summaries and per-step scene encoding prevent later neighbor inputs from influencing earlier reconstructions. Tests mutate labels, later inputs, and masked garbage to verify these invariances.")

    p = page("Experimental design, controls, and metrics")
    table(p, ["Model", "Exact role"], [
        ["Constant velocity (CV)", "Single-path extrapolation from last observed velocity using actual elapsed timestamps."],
        ["Constant acceleration (CA)", "Single-path kinematic control; acceleration is the least-squares slope of the final five observed velocity samples, without clipping."],
        ["Target-only / target + map GRU", "Separate controls remove all context or retain static map while removing neighbors; this isolates map and neighbor effects."],
        ["Equal / distance / learned GRU", "Controlled weighting comparison; shared recurrent/decoder family and candidate policy. Distance weights normalize 1/(1 + distance in metres). Learned scores use target/neighbor hidden states and relative position/velocity."],
        ["Hybrid history transformer", "Replaces target-history encoding with attention but keeps recurrent neighbor/gap processing. It is a sensitivity comparator."],
        ["Scene-attention transformer", "Main attention-first model with prefix pooling, scene encoding, and state-query attention. It is not a reproduction of AgentFormer, Scene Informer, or Wayformer."],
    ], [.31, .69])
    epochs = config.get("epochs", "pending")
    batch = config.get("batch_size", "pending")
    hidden = config.get("hidden", "pending")
    lr = config.get("learning_rate", "pending")
    para(p, f"Registered-pilot training uses seeds 0, 1, and 2, hidden width {hidden}, at most {epochs} epochs per fit, batch size {batch}, and Adam learning rate {lr}. Validation selects the checkpoint by top-probability future ADE plus nonzero-gap endpoint error. Test outcomes do not select epochs. These are bounded pilot settings, not an extensive hyperparameter search.")
    para(p, "The equal/distance/learned GRU controls retain the same parameter shapes, data, decoder, masks, and budget; the learned scorer adds active capacity. Total parameters across GRU and transformer families differ, even though decoder/head dimensions are aligned. Thus a cross-family result combines architecture and capacity effects; it is not a parameter-matched causal test of attention versus recurrence.")
    table(p, ["Metric", "Definition and interpretation"], [
        ["Gap mean / endpoint", "Euclidean position error averaged through the withheld interval / evaluated at its final step. Zero-gap reconstruction errors are not defined."],
        ["Top-probability ADE / FDE", "Mean future path displacement / final future displacement for the highest-scoring predicted mode. These are the primary like-for-like forecast summaries."],
        ["minADE / minFDE", "Best error among K candidate modes, independently minimized for each metric. K=6 for learned models and K=1 for CV/CA; oracle minima are not equivalent selected-path comparisons."],
        ["Primary contrast and uncertainty", "Learned-minus-distance GRU gap endpoint error at 1 s. Average fitted seeds per matched target, then bootstrap source groups 2,000 times; uncertainty is conditional on those fits and this subset."],
    ], [.29, .71])
    note(p, "Report unique targets, source groups, gap masks, and fitted seeds separately. Three fits of one target/mask pair are repeated model evaluations, not three independent observations. All errors are in metres; lower is better.")

    p = page("Initial registered-data results")
    table_rows = []
    for model in MODELS:
        ade = metric(real, model, 1., "ade_top1")
        spread = seed_spread(real, model, 1., "ade_top1")
        ade_text = number(ade) + (f" +/- {number(spread)}" if spread is not None else "")
        table_rows.append([SHORT[model], "1" if model in ("cv", "ca") else "6",
                           number(metric(real, model, 1., "gap_end_error")), ade_text,
                           number(metric(real, model, 1., "fde_top1")), number(metric(real, model, 1., "minade6")),
                           number(metric(real, model, 1., "minfde6"))])
    note(p, "Table 1. Held-out registered-pilot performance for the 1 s target gap. Means average fitted seeds; ADE also shows sample standard deviation across the three seed means. CV/CA are deterministic. Units: metres.")
    table(p, ["Model", "K", "Gap end", "Top-1 ADE +/- SD", "Top-1 FDE", "minADE", "minFDE"], table_rows,
          [.245, .045, .11, .22, .13, .125, .125])
    contrast = real.get("primary_paired_contrast") or {}
    if contrast:
        lo, hi = contrast["ci95"]
        if lo <= 0 <= hi:
            verdict = "The interval includes zero, so this pilot does not resolve a clear advantage for learned over distance weighting."
        elif hi < 0:
            verdict = "The interval favors learned weighting on this pilot's prespecified endpoint metric; it does not establish universal or full-WOMD superiority."
        else:
            verdict = "The interval favors distance weighting on this pilot's prespecified endpoint metric; the learned variant does not support the expected benefit here."
        para(p, f"Primary paired contrast: {number(contrast['difference'], 4)} m, 95% source-group bootstrap interval [{number(lo, 4)}, {number(hi, 4)}] m, based on {comma(contrast.get('source_group_clusters'))} source groups and matched fitted seeds. {verdict}")
    else:
        para(p, "The registered-pilot primary contrast is pending completed matched model/seed exports. No inferential conclusion is available in this preview.")
    heading(p, "Effect of gap length")
    gaps = []
    for gap in [0., .5, 1., 2.]:
        gaps.append([f"{gap:g} s", number(metric(real, "cv", gap, "ade_top1")),
                     number(metric(real, "distance_gru", gap, "ade_top1")), number(metric(real, "learned_gru", gap, "ade_top1")),
                     number(metric(real, "scene_attention", gap, "ade_top1"))])
    table(p, ["Gap", "CV ADE", "Distance GRU ADE", "Learned GRU ADE", "Scene attention ADE"], gaps, [.10, .17, .25, .24, .24])
    heading(p, "Interpretation of preliminary outcomes")
    scene = metric(real, "scene_attention", 1., "ade_top1")
    cv = metric(real, "cv", 1., "ade_top1")
    if scene is not None and cv is not None:
        direction = "lower" if scene < cv else "higher"
        para(p, f"At the 1 s gap, scene attention's top-probability ADE is {number(scene)} m versus {number(cv)} m for CV ({direction} by {number(abs(scene-cv))} m). This is a descriptive pilot comparison. It does not substitute for the prespecified weighting contrast or establish that transformer capacity is the cause of any difference.")
    para(p, "Strong kinematic baselines, stationary-target prevalence, limited optimization, or uninformative neighbors can all reduce the benefit of social modeling. A negative or mixed result is informative: it narrows the conditions under which learned interaction is worth its added complexity. The current experiment does not assume the proposed model must win.")

    p = page("Analysis, engineering checks, and ongoing issues")
    example_plot = ROOT / "output/figures/real_example.png"
    if example_plot.exists() and diagnostic:
        p.append(("image", example_plot, 7.15, 2.7))
        note(p, "Figure 1. Registered-pilot diagnostic: the held-out 1 s-gap target with the largest CV future ADE, selected without learned-model gains. The right panel shows conditional weights over contextualized neighbor slots; a dark slot does not establish causal importance.")
        masses = diagnostic.get("neighbor_attention_mass_during_gap", [])
        mass_text = f" Mean raw neighbor-slot attention mass is {number(np.mean(masses), 3)}." if masses else ""
        para(p, f"For this one baseline-selected case (seed 0), scene-attention top-path ADE is {number(diagnostic.get('with_neighbors_top1_ade'))} m with neighbors and {number(diagnostic.get('without_neighbors_top1_ade'))} m after removing neighbor inputs.{mass_text} Removal changes the input distribution; the difference is diagnostic predictive sensitivity, not a causal effect or a population-level result.")
    else:
        p.append(("image", ROOT / "output/figures/report_real_results.png", 7.15, 2.7))
        note(p, "Figure 1. Registered-pilot errors versus target observation gap. Each learned-model curve averages three fitted seeds on the same held-out target/mask cohort. Different gaps also shift the observed history window earlier.")
    heading(p, "Separate synthetic engineering results")
    syn = synthetic.get("primary_paired_contrast") or {}
    if syn:
        para(p, f"The synthetic set deliberately correlates nearby agents through shared braking/turning commands. Its learned-minus-distance 1 s endpoint contrast is {number(syn['difference'], 4)} m with interval [{number(syn['ci95'][0], 4)}, {number(syn['ci95'][1], 4)}] m across 60 held-out generator scenes. This is an implementation stress test; it is not evidence about the frequency or predictability of real driving interactions.")
    else:
        para(p, "Synthetic runs are used only to debug fitting, causal rollout, masks, and exported metrics. They are not merged with registered-data measurements.")
    heading(p, "Ongoing issues and limits")
    table(p, ["Issue", "Implication and next action"], [
        ["Pilot selection and motion balance", "First-shard sampling, two targets per source, and the fully labeled cohort limit representativeness. Expand sources and quantify stationary, braking, turning, sparse, and dense strata before final conclusions."],
        ["Context limits and identity", "Eight neighbors and 32 lane points can remove useful information. Fixed pre-gap candidate IDs also exclude newly appearing tracks. Test cap sensitivity and document missing-context cases."],
        ["Attention interpretation", "Plot conditional neighbor weights together with raw neighbor-slot mass. Neighbor-removal sensitivity is predictive evidence, not causal identification or proof of physical interaction."],
        ["Source dependence and uncertainty", "Original-record grouping prevents generated-target/mask leakage. It does not prove independence between different recorded segments; audit metadata/overlap as scale grows."],
        ["Optimization and external comparison", "Three seeds and a short shared budget do not establish optimal tuning. Broader data and stronger reference implementations remain final-phase work, subject to the unreleased rubric."],
    ], [.29, .71])
    note(p, "Engineering validation covers TFRecord corruption, local coordinates, hidden-target/label invariance, neighbor-prefix causality, masked garbage, neighbor permutation, empty contexts, actual timestamps, gradients, group splits, seed pairing, and metric definitions. Passing these checks supports software behavior; it is not a proof of real-world generalization.")

    p = page("Timeline, deliverables, and team contributions")
    heading(p, "Updated plan after the midterm")
    table(p, ["Period", "Work and reviewable deliverable"], [
        ["November 9 midterm", "Submit this progress report, runnable source/notebook, source-record data inventory, completed pilot tables, and identified limitations. Professor's final rubric is not yet released."],
        ["November 10-22", "Expand registered source coverage; audit dependence and eligibility; assess motion/density balance; train controlled comparisons under a documented larger budget."],
        ["November 23-30", "Complete per-seed uncertainty, failure-case inspection, neighbor-removal and context-cap sensitivity; verify claims against results and professor feedback."],
        ["December 1-7", "Prepare and rehearse the final presentation. December 7 is the tentative syllabus presentation date, subject to course updates."],
        ["December 8-14", "Revise to the released final rubric; freeze reproducible code, report, references, and artifact inventory. December 14 is the tentative syllabus final-report date."],
    ], [.24, .76])
    heading(p, "Deliverables and completion boundary")
    para(p, "The midterm package contains the documented data/masking protocol, preprocessing and training code, completed model checkpoints and measured result exports, generated analysis figures, a rerunnable notebook, this report, verified references, and a professor-feedback response. Registered raw files and credentials are excluded from distribution. The project remains a midterm study; final evaluation breadth and final-rubric compliance are future deliverables.")
    heading(p, "Team contributions and verification")
    table(p, ["Contributor", "Proposal allocation and responsibilities"], [
        ["Sriman", "Planned lead: data acquisition/preparation, exploratory analysis, observation masks, baselines, evaluation, and dataset/results writing."],
        ["Vamsi", "Planned lead: motion/map encoders, interaction model, reconstruction/decoding, training, and related-work/methods writing."],
        ["Both team members", "Planned: cross-review code and experiments, interpret outcomes, and prepare report and presentation."],
    ], [.23, .77])
    heading(p, "Professor-feedback follow-through")
    para(p, "The title now names position reconstruction and forecasting; related works have explicit references; the main model uses scene attention while GRU controls isolate weighting; registered source records expand the original two-scene evidence; dynamic weights and their interpretation are defined; and all comparison baselines are named. The supplied screenshot contains one collapsed additional comment whose text is unavailable, so its resolution cannot be asserted.")
    note(p, "No submission to Blackboard is claimed.")
    return pages


def paragraph_markup(text):
    result = html.escape(clean_text(str(text)))
    return re.sub(r"https?://[^\s]+", lambda m: f'<link href="{m.group(0)}" color="#16516c">{m.group(0)}</link>', result)


def render(pages, pdf_path, md_path, *, document_title=TITLE,
           header_label="IS 755 | TEAM VISION | MIDTERM PROGRESS", header_date="NOVEMBER 9, 2026",
           footer_label="Controlled annotation masking | Registered-data pilot | Team Vision",
           metadata_subject="IS 755 midterm progress report", markdown_subtitle="Team Vision: Vamsi and Sriman. Midterm progress report due November 9, 2026.",
           page_breaks=True, body_font_size=9.7, body_leading=13.0):
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("ReportBody", fontName="Helvetica", fontSize=body_font_size, leading=body_leading, textColor=INK, spaceAfter=7))
    styles.add(ParagraphStyle("ReportH1", fontName="Helvetica-Bold", fontSize=16, leading=19, textColor=BLUE, spaceBefore=0, spaceAfter=12, keepWithNext=True))
    styles.add(ParagraphStyle("ReportH2", fontName="Helvetica-Bold", fontSize=11.1, leading=14, textColor=BLUE, spaceBefore=7, spaceAfter=5, keepWithNext=True))
    styles.add(ParagraphStyle("ReportCover", fontName="Helvetica-Bold", fontSize=23, leading=27, textColor=INK, spaceAfter=13))
    styles.add(ParagraphStyle("ReportSubtitle", fontName="Helvetica", fontSize=9.4, leading=12, textColor=GRAY, spaceAfter=4))
    styles.add(ParagraphStyle("ReportNote", fontName="Helvetica", fontSize=8.5, leading=11.2, textColor=GRAY, spaceBefore=3, spaceAfter=7))
    styles.add(ParagraphStyle("ReportRef", fontName="Helvetica", fontSize=8.1, leading=10.6, textColor=INK, spaceAfter=5, wordWrap="CJK"))
    styles.add(ParagraphStyle("ReportCell", fontName="Helvetica", fontSize=8.5, leading=10.7, textColor=INK))
    styles.add(ParagraphStyle("ReportHeadCell", parent=styles["ReportCell"], fontName="Helvetica-Bold", textColor=colors.white))
    styles.add(ParagraphStyle("ReportFormula", fontName="Courier", fontSize=7.4, leading=10, textColor=BLUE, leftIndent=5, spaceAfter=5))
    width = letter[0] - 1.1 * inch
    story, markdown = [], [f"# {document_title}", "", markdown_subtitle, ""]
    for page_index, page in enumerate(pages):
        if page_index and (page_breaks is True or (page_breaks is not False and page_index in page_breaks)):
            story.append(PageBreak())
        for item in page:
            kind = item[0]
            if kind in {"p", "h1", "h2", "note", "ref", "cover", "subtitle", "formula"}:
                style = {"p": "ReportBody", "h1": "ReportH1", "h2": "ReportH2", "note": "ReportNote",
                         "ref": "ReportRef", "cover": "ReportCover", "subtitle": "ReportSubtitle", "formula": "ReportFormula"}[kind]
                story.append(Paragraph(paragraph_markup(item[1]), styles[style]))
                prefix = "## " if kind == "h1" else "### " if kind == "h2" else "> " if kind == "note" else ""
                if kind != "cover":
                    markdown.extend([prefix + clean_text(item[1]), ""])
            elif kind == "table":
                _, headers, rows, fractions = item
                fractions = fractions or [1 / len(headers)] * len(headers)
                fractions = np.asarray(fractions) / np.sum(fractions)
                data = [[Paragraph(paragraph_markup(text), styles["ReportHeadCell"]) for text in headers]]
                data += [[Paragraph(paragraph_markup(text), styles["ReportCell"]) for text in row] for row in rows]
                grid = Table(data, colWidths=(fractions * width).tolist(), hAlign="LEFT", repeatRows=1)
                grid.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), BLUE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                    ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f0f5f7"), colors.white]),
                    ("LINEBELOW", (0, 1), (-1, -1), .25, colors.HexColor("#d8e2e8")),
                ]))
                story.extend([grid, Spacer(1, 8)])
                markdown.extend(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"])
                markdown.extend("| " + " | ".join(str(t).replace("|", "/") for t in row) + " |" for row in rows)
                markdown.append("")
            elif kind == "image":
                _, path, image_width, image_height = item
                from PIL import Image as PillowImage
                with PillowImage.open(path) as source:
                    source_width, source_height = source.size
                aspect = source_height / source_width
                image_width = min(image_width * inch, width)
                image_height = min(image_height * inch, image_width * aspect)
                image_width = image_height / aspect
                story.extend([Image(str(path), image_width, image_height, hAlign="CENTER"), Spacer(1, 5)])
                markdown.extend([f"![Measured results and diagnostic]({Path(os.path.relpath(path, md_path.parent)).as_posix()})", ""])
    def header_footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#d6e2e7"))
        canvas.setLineWidth(.6)
        canvas.line(.55 * inch, 10.43 * inch, 7.95 * inch, 10.43 * inch)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(GRAY)
        canvas.drawString(.55 * inch, 10.53 * inch, header_label)
        canvas.drawRightString(7.95 * inch, 10.53 * inch, header_date)
        canvas.drawString(.55 * inch, .35 * inch, footer_label)
        canvas.drawRightString(7.95 * inch, .35 * inch, str(doc.page))
        canvas.restoreState()
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(str(pdf_path), pagesize=letter, rightMargin=.55 * inch, leftMargin=.55 * inch,
                                 topMargin=.72 * inch, bottomMargin=.58 * inch,
                                 title=document_title, author="Team Vision",
                                 subject=metadata_subject)
    document.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(markdown) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", type=Path, default=ROOT / "artifacts/womd_pilot")
    parser.add_argument("--pdf", type=Path, default=ROOT / "output/pdf/IS755_Midterm_Progress_Report.pdf")
    parser.add_argument("--markdown", type=Path, default=ROOT / "docs/midterm_report.md")
    parser.add_argument("--allow-pending", action="store_true")
    args = parser.parse_args()
    manifest = read_json(ROOT / "data/processed/womd_pilot.manifest.json")
    real = read_json(args.real / "summary.json")
    config = read_json(args.real / "config.json")
    missing = completion(real)
    if (missing or not manifest) and not args.allow_pending:
        raise SystemExit("Final report requires completed registered-data runs and manifest: " + "; ".join(missing))
    download = read_json(ROOT / "artifacts/womd_authenticated_download.json")
    synthetic = read_json(ROOT / "artifacts/synthetic/summary.json")
    cache = read_json(ROOT / "artifacts/womd_cache_verification.json")
    runtime = read_json(args.real / "runtime.json")
    diagnostic = read_json(args.real / "example_diagnostic.json")
    make_plot(real, ROOT / "output/figures/report_real_results.png")
    pages = build_pages(manifest, real, synthetic, download, config, bool(missing or not manifest), cache, runtime, diagnostic)
    render(pages, args.pdf, args.markdown)
    from pypdf import PdfReader
    reader = PdfReader(args.pdf)
    count = len(reader.pages)
    if count != 8:
        raise RuntimeError(f"Expected an eight-page report; got {count}. Review and fix pagination before delivery.")
    forbidden = ["PROVISIONAL PREVIEW", "Real-pilot runs pending", "contrast is pending completed"] if not args.allow_pending else []
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    for token in forbidden:
        if token in text:
            raise RuntimeError(f"Unresolved final-report placeholder: {token}")
    print(json.dumps({"pdf": str(args.pdf), "markdown": str(args.markdown), "pages": count,
                      "provisional": bool(missing or not manifest), "registered_neural_fits": len(real.get("runs", []))}, indent=2))


if __name__ == "__main__":
    main()
