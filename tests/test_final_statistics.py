"""Independent inference checks using constructed data only; no external scores."""
from __future__ import annotations

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import final_statistics as statistics


def concatenation_reference(differences, groups, draws, seed):
    """Resample whole target lists instead of using the helper's cluster sums."""
    differences = np.asarray(differences, dtype=float)
    groups = np.asarray(groups)
    lists = [differences[groups == group] for group in sorted(set(groups))]
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(draws):
        selected = rng.integers(0, len(lists), len(lists))
        means.append(np.concatenate([lists[index] for index in selected]).mean())
    means = np.asarray(means)
    effect = differences.mean()
    raw_p = (1 + np.count_nonzero(np.abs(means - effect) >= abs(effect))) / (draws + 1)
    return effect, np.quantile(means, [0.025, 0.975]), raw_p


def test_unequal_cluster_sizes_target_weighting_and_centered_null():
    # The target mean is 0.5; averaging group means gives 2/3 instead.
    differences = [0, 0, 0, 0, 4, 4, -2, -2]
    groups = ["A"] * 4 + ["B"] * 2 + ["C"] * 2
    effect, interval, raw_p = concatenation_reference(differences, groups, 4013, 755)
    actual = statistics.clustered_comparison(differences, groups, draws=4013, seed=755)
    assert effect == 0.5
    assert actual["difference_m"] == effect
    np.testing.assert_allclose(actual["ci95"], interval, rtol=0, atol=1e-14)
    assert actual["approximate_centered_bootstrap_p"] == raw_p
    assert actual["source_groups"] == 3
    assert actual["target_pairs"] == 8
    assert actual["draws"] == 4013


def test_pair_order_does_not_change_cluster_resampling():
    differences = np.asarray([-4, 1, 7, 2, 8, -3], dtype=float)
    groups = np.asarray(["z", "a", "a", "q", "z", "z"])
    order = [4, 0, 5, 3, 1, 2]
    expected = statistics.clustered_comparison(differences, groups, draws=311, seed=18)
    actual = statistics.clustered_comparison(differences[order], groups[order], draws=311, seed=18)
    assert actual == expected


def test_two_sided_test_and_interval_respect_contrast_reversal():
    differences = np.asarray([-4, 1, 7, 2, 8, -3], dtype=float)
    groups = ["z", "a", "a", "q", "z", "z"]
    forward = statistics.clustered_comparison(differences, groups, draws=2507, seed=9)
    reverse = statistics.clustered_comparison(-differences, groups, draws=2507, seed=9)
    assert reverse["difference_m"] == -forward["difference_m"]
    np.testing.assert_allclose(reverse["ci95"], -np.asarray(forward["ci95"])[::-1])
    assert reverse["approximate_centered_bootstrap_p"] == forward["approximate_centered_bootstrap_p"]


def test_zero_observed_difference_has_two_sided_p_one_when_variation_exists():
    result = statistics.clustered_comparison([-1, 1], ["a", "b"], draws=199, seed=3)
    assert result["difference_m"] == 0
    assert result["approximate_centered_bootstrap_p"] == 1


def test_monte_carlo_tail_never_reports_zero():
    result = statistics.clustered_comparison([100, 101, 102], ["a", "b", "c"], draws=37, seed=6)
    assert result["approximate_centered_bootstrap_p"] == 1 / 38


@pytest.mark.parametrize("differences,groups", [([], []), ([1], ["a"]), ([1, np.nan], ["a", "b"]), ([1, np.inf], ["a", "b"])])
def test_invalid_observations_are_rejected(differences, groups):
    with pytest.raises(ValueError):
        statistics.clustered_comparison(differences, groups, draws=29)


def test_degenerate_cluster_variation_is_not_given_a_small_p_value():
    # Nonzero constant group means leave no cluster variation to estimate.
    result = statistics.clustered_comparison([2, 2, 2], ["a", "b", "b"], draws=199)
    assert result["difference_m"] == 2
    assert result["ci95"] is None
    assert result["approximate_centered_bootstrap_p"] is None
    assert result["inference_status"] == "not_estimable_zero_empirical_cluster_variation"


def test_holm_adjustment_has_running_maximum_and_restores_input_order():
    # Sorted values .01,.02,.021,.20 => .04,.06,.06,.20.
    values = [0.021, 0.01, 0.20, 0.02]
    assert statistics.holm_adjust(values) == pytest.approx([0.06, 0.04, 0.20, 0.06])


def test_holm_uses_all_twelve_tests_even_when_most_are_unfavorable():
    values = [0.001] + [0.9] * 11
    assert statistics.holm_adjust(values) == pytest.approx([0.012] + [1.0] * 11)


@pytest.mark.parametrize("values", [[-0.01], [1.01], [np.nan], [np.inf]])
def test_holm_rejects_invalid_p_values(values):
    with pytest.raises(ValueError):
        statistics.holm_adjust(values)


def fabricated_suite():
    """Every requested method/seed/mask on three entirely invented targets."""
    gaps = [0, 5, 10, 20]
    scenarios = np.repeat(["invented-a", "invented-b", "invented-c"], 4)
    targets = np.repeat(["11", "22", "33"], 4)
    group_ids = np.repeat(["source-a", "source-b", "source-c"], 4)
    arrays = dict(target=np.zeros((12, 1)), scenario_ids=scenarios,
                  target_ids=targets, group_ids=group_ids,
                  gap_steps=np.tile(gaps, 3))
    rows = []
    method_numbers = {}
    for method_number, model in enumerate(statistics.MAIN_MODELS):
        method_numbers[model] = method_number
        for seed in ([0] if model in {"cv", "ca"} else [0, 1, 2]):
            for row in range(12):
                target_number = row // 4
                cv_error = 1.0 + target_number
                # Unequal seed errors ensure the mean is not seed zero.
                difference = (10 * method_number + 0.25 * method_number * (target_number + 1)
                              + [0, 3, 9][seed])
                error = cv_error if model == "cv" else cv_error + difference
                rows.append(dict(model=model, seed=seed, row_index=row,
                                 scenario_id=scenarios[row], target_id=targets[row],
                                 group_id=group_ids[row], gap_seconds=gaps[row % 4] / 10,
                                 ade_point=error, gap_end_error=error / 2))
    return pd.DataFrame(rows), arrays, method_numbers


def run_fabricated_main(tmp_path, monkeypatch, frame=None, arrays=None):
    complete, expected, _ = fabricated_suite()
    frame = complete if frame is None else frame
    arrays = expected if arrays is None else arrays
    result_dir = tmp_path / "invented-results"
    result_dir.mkdir()
    frame.to_csv(result_dir / "predictions.csv", index=False)
    primary = statistics.strict_primary_contrast(complete.to_dict("records"))
    (result_dir / "summary.json").write_text(json.dumps({"primary_paired_contrast": primary}))
    output = tmp_path / "invented-analysis.json"
    monkeypatch.setattr(statistics, "load_data", lambda _: arrays)
    monkeypatch.setattr(sys, "argv", ["final_statistics.py", "--results", str(result_dir),
                                    "--output", str(output), "--external-data", str(tmp_path / "invented.npz")])
    statistics.main()
    return json.loads(output.read_text())


def test_full_matrix_averages_seed_errors_and_preserves_all_twelve_tests(tmp_path, monkeypatch):
    result = run_fabricated_main(tmp_path, monkeypatch)
    _, _, method_numbers = fabricated_suite()
    assert len(result["exploratory_family"]) == 12
    for item in result["exploratory_family"]:
        number = method_numbers[item["model"]]
        # Mean target index is 2, and mean seed offset is 4.
        assert item["difference_m"] == 10 * number + 0.5 * number + 4
        assert item["target_pairs"] == 3
        assert item["source_groups"] == 3
        assert item["seed_count"] == 3
    raw = [item["approximate_centered_bootstrap_p"] for item in result["exploratory_family"]]
    adjusted = [item["holm_adjusted_approximate_p"] for item in result["exploratory_family"]]
    assert adjusted == pytest.approx(statistics.holm_adjust(raw))


@pytest.mark.parametrize("corruption", ["duplicate_seed", "missing_row", "missing_whole_target", "wrong_group", "wrong_target", "extra_seed", "nonfinite_seed_error"])
def test_incomplete_or_inconsistent_full_matrix_is_rejected(tmp_path, monkeypatch, corruption):
    frame, arrays, _ = fabricated_suite()
    neural = (frame.model == "target_gru") & (frame.seed == 0)
    position = frame.index[neural][2]
    if corruption == "duplicate_seed":
        # Seed.nunique() remains three: only a true duplicate-key check rejects it.
        frame = pd.concat([frame, frame.loc[[position]]], ignore_index=True)
    elif corruption == "missing_row":
        frame = frame.drop(position)
    elif corruption == "missing_whole_target":
        # Pairwise cohort intersections would silently accept the reduced sample.
        frame = frame[frame.scenario_id != "invented-b"]
    elif corruption == "wrong_group":
        frame.loc[position, "group_id"] = "unrelated-group"
    elif corruption == "wrong_target":
        frame.loc[position, "target_id"] = "999"
    elif corruption == "nonfinite_seed_error":
        # groupby.mean() would otherwise skip this seed while seed.nunique()==3.
        frame.loc[position, "ade_point"] = np.nan
    else:
        additional = frame.loc[[position]].copy()
        additional["seed"] = 3
        frame = pd.concat([frame, additional], ignore_index=True)
    with pytest.raises(ValueError):
        run_fabricated_main(tmp_path, monkeypatch, frame=frame, arrays=arrays)


def test_nonestimable_contrast_stays_in_full_multiplicity_family(tmp_path, monkeypatch):
    frame, arrays, _ = fabricated_suite()
    cv = frame[frame.model == "cv"].set_index("row_index").ade_point
    selected = frame.model == "target_gru"
    frame.loc[selected, "ade_point"] = frame.loc[selected, "row_index"].map(cv) + 2
    result = run_fabricated_main(tmp_path, monkeypatch, frame=frame, arrays=arrays)
    family = result["exploratory_family"]
    unestimable = next(item for item in family if item["model"] == "target_gru")
    assert len(family) == 12
    assert unestimable["difference_m"] == 2
    assert unestimable["ci95"] is None
    assert unestimable["approximate_centered_bootstrap_p"] is None
    assert unestimable["holm_adjusted_approximate_p"] is None
    conservative_inputs = [1.0 if item["approximate_centered_bootstrap_p"] is None
                           else item["approximate_centered_bootstrap_p"] for item in family]
    for item, expected in zip(family, statistics.holm_adjust(conservative_inputs)):
        if item["model"] != "target_gru":
            assert item["holm_adjusted_approximate_p"] == expected
