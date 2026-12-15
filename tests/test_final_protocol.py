"""Independent final-protocol checks; these never forecast external examples."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_final_experiments as final
from is755_motion.models import MODEL_NAMES
from tests.test_models import make_batch


def small_arrays(gaps=(0, 5, 10, 20)):
    batches = [make_batch(gap=gap) for gap in gaps]
    arrays = {key: torch.cat([batch[key] for batch in batches]).numpy()
              for key in batches[0]}
    count = len(gaps)
    arrays.update(scenario_ids=np.repeat("training-only-scene", count),
                  target_ids=np.repeat(31, count), group_ids=np.repeat("source-a", count),
                  split=np.repeat("val", count), sample_weight=np.repeat(4., count),
                  speed_at_index20=np.repeat(np.sqrt(4.25), count))
    return arrays


class PrescribedForecast(nn.Module):
    def __init__(self, paths, logits, *, ranked=True):
        super().__init__()
        self.paths = torch.as_tensor(paths, dtype=torch.float32)
        self.logits = torch.as_tensor(logits, dtype=torch.float32)
        self.ranked_modes = ranked

    def forward(self, batch):
        count = len(batch["target"])
        paths = self.paths[None].expand(count, -1, -1, -1)
        result = {"trajectories": paths,
                  "logits": self.logits[None].expand(count, -1),
                  "reconstruction": batch["reconstruction"].clone()}
        if not self.ranked_modes:
            result["point_trajectory"] = paths.mean(1)
        return result


def prescribed_paths():
    paths = np.zeros((6, 30, 2), dtype=np.float32)
    paths[1, :15, 0] = 2
    paths[2, 15:, 0] = 2
    paths[3, :, 1] = 3
    paths[4, :, 0] = np.linspace(0, 1, 30)
    paths[5, :, 0] = 4
    paths[5, ::2, 1] = 2
    return paths


def evaluate_prescribed(*, ranked):
    arrays = small_arrays((10,))
    arrays["future"][:] = 0
    paths = prescribed_paths()
    logits = np.array([0., -1., 2., -2., 1., .5]) if ranked else np.zeros(6)
    model = PrescribedForecast(paths, logits, ranked=ranked)
    loader = DataLoader(final.FinalDataset(arrays, [0], "test-head", 2), batch_size=1)
    return final.evaluate(model, loader, arrays, torch.device("cpu"), "test-head", 2)[0], paths, logits


def test_final_method_scope_is_fourteen_methods_twelve_trainable():
    assert len(MODEL_NAMES) == len(set(MODEL_NAMES)) == 14
    assert len(set(MODEL_NAMES) - set(final.KINEMATIC)) == 12
    assert {"conditional_vae", "trajectory_diffusion", "tcn_scene", "graph_attention", "latent_attention"} <= set(MODEL_NAMES)


def test_sample_seed_tracks_identity_not_order_batch_or_ablation():
    arrays = small_arrays()
    first = final.FinalDataset(arrays, np.arange(4), "conditional_vae", 2)
    order = np.array([3, 0, 2, 1])
    reordered = final.FinalDataset(arrays, order, "conditional_vae", 2, "no_context")
    assert torch.equal(reordered.sample_seeds, first.sample_seeds[order])
    assert len(set(first.sample_seeds.tolist())) == 4
    for row, gap in enumerate((0, 5, 10, 20)):
        identity = f"conditional_vae:2:training-only-scene:31:{gap}"
        expected = int(hashlib.sha256(identity.encode()).hexdigest()[:15], 16)
        assert first[row]["sample_seed"].item() == expected
        singleton = final.FinalDataset(arrays, [row], "conditional_vae", 2)
        assert singleton[0]["sample_seed"] == first[row]["sample_seed"]
    changed_fit = final.FinalDataset(arrays, np.arange(4), "conditional_vae", 1)
    changed_method = final.FinalDataset(arrays, np.arange(4), "trajectory_diffusion", 2)
    assert not torch.equal(first.sample_seeds, changed_fit.sample_seeds)
    assert not torch.equal(first.sample_seeds, changed_method.sample_seeds)


@pytest.mark.parametrize("ranked", [False, True])
def test_metrics_use_complete_paths_and_declared_point_selection(ranked):
    row, paths, logits = evaluate_prescribed(ranked=ranked)
    weights = np.exp(logits - logits.max())
    weights /= weights.sum()
    selected = paths[logits.argmax()] if ranked else paths[0]
    point = selected if ranked else paths.mean(0)
    path_errors = np.linalg.norm(paths, axis=-1)
    flat = paths.reshape(6, -1) / np.sqrt(30)
    expected_energy = (weights * np.linalg.norm(flat, axis=1)).sum()
    expected_energy -= .5 * (weights[:, None] * weights[None] *
                             np.linalg.norm(flat[:, None] - flat[None], axis=-1)).sum()
    assert row["modes"] == 6
    assert row["ade_point"] == pytest.approx(np.linalg.norm(point, axis=-1).mean(), abs=1e-6)
    assert row["fde_point"] == pytest.approx(np.linalg.norm(point[-1]), abs=1e-6)
    assert row["ade_selected"] == pytest.approx(np.linalg.norm(selected, axis=-1).mean(), abs=1e-6)
    assert row["fde_selected"] == pytest.approx(np.linalg.norm(selected[-1]), abs=1e-6)
    assert row["minade6"] == pytest.approx(path_errors.mean(-1).min())
    assert row["minfde6"] == pytest.approx(path_errors[:, -1].min())
    assert row["mean_sample_ade"] == pytest.approx(path_errors.mean(), abs=1e-6)
    assert row["energy_score"] == pytest.approx(expected_energy, abs=1e-6)
    assert row["selected_rule"] == ("highest_logit" if ranked else "first_fixed_sample")
    assert row["forecast_rule"] == ("highest_logit" if ranked else "mean_of_six_unranked_samples")


def test_unranked_mean_first_sample_and_uniform_energy_ignore_logits_and_point_field():
    expected, paths, _ = evaluate_prescribed(ranked=False)
    arrays = small_arrays((10,))
    arrays["future"][:] = 0
    class MisleadingFields(PrescribedForecast):
        def forward(self, batch):
            out = super().forward(batch)
            out["point_trajectory"] = torch.full_like(out["point_trajectory"], 1000.)
            return out
    model = MisleadingFields(paths, [-20., 0., -10., 20., 1., 2.], ranked=False)
    loader = DataLoader(final.FinalDataset(arrays, [0], "unranked-head", 2), batch_size=1)
    actual = final.evaluate(model, loader, arrays, torch.device("cpu"), "unranked-head", 2)[0]
    for field in final.FINAL_METRICS:
        assert actual[field] == pytest.approx(expected[field], abs=1e-6)


def test_kinematic_k1_and_zero_gap_are_explicit():
    arrays = small_arrays()
    loader = DataLoader(final.FinalDataset(arrays, range(4), "cv", 0), batch_size=2)
    rows = final.evaluate(None, loader, arrays, torch.device("cpu"), "cv", 0)
    assert all(row["modes"] == 1 for row in rows)
    assert all(row["ade_point"] == pytest.approx(0, abs=2e-6) for row in rows)
    assert np.isnan(rows[0]["gap_end_error"])
    assert np.isnan(rows[0]["gap_mean_error"])
    assert all(row["gap_end_error"] == pytest.approx(0, abs=2e-6) for row in rows[1:])
    assert final.aggregate(rows[:1], ["model"])[0]["gap_end_error"] is None


def test_summary_counts_unique_target_masks_and_weights_without_seed_inflation():
    rows = []
    for seed in (0, 1, 2):
        for scenario, value, weight in (("a", 1., 1.), ("b", 5., 3.)):
            row = dict(model="learned_gru", seed=seed, scenario_id=scenario, target_id="7",
                       group_id="shared-source", gap_seconds=1., sample_weight=weight)
            row.update({metric: value for metric in final.FINAL_METRICS})
            rows.append(row)
    plain = final.aggregate(rows, ["model", "gap_seconds"])[0]
    weighted = final.aggregate(rows, ["model", "gap_seconds"], weighted=True)[0]
    assert (plain["examples"], plain["evaluations_including_seeds"], plain["source_groups"], plain["seed_count"]) == (2, 6, 1, 3)
    assert plain["ade_point"] == 3.
    assert weighted["ade_point"] == 4.


def test_primary_contrast_averages_matching_seeds_then_resamples_whole_sources():
    rows = []
    for scenario, delta in (("a", -2.), ("b", 4.)):
        for model in ("learned_gru", "distance_gru"):
            for seed in (0, 1, 2):
                rows.append(dict(scenario_id=scenario, target_id="1", group_id="same-source",
                                 model=model, seed=seed, gap_seconds=1.,
                                 gap_end_error=10. + seed + (delta if model == "learned_gru" else 0.)))
    result = final.paired_bootstrap(rows)
    assert result["difference"] == 1.
    assert result["source_group_clusters"] == 1
    assert result["ci95"] == [1., 1.]
    assert result["seeds_per_model"] == {"learned_gru": 3, "distance_gru": 3}
    with pytest.raises(ValueError, match="identical fitted seed"):
        final.paired_bootstrap(rows[1:])


@pytest.fixture(scope="module")
def final_arrays():
    paths = [ROOT / "data/processed" / f"womd_final_{cohort}.npz" for cohort in ("train", "external")]
    if not all(path.exists() for path in paths):
        pytest.skip("Registered final datasets are not available in this checkout")
    return {cohort: final.load_data(path) for cohort, path in zip(("train", "external"), paths)}


def test_registered_data_counts_and_cross_file_identity_boundaries(final_arrays):
    fit, external = final_arrays["train"], final_arrays["external"]
    expected_digests = {"train": "6fd03034b51a82c1c3d7d4fead1d6cf63298cbc7eab33f4c0308e634d3751a1e",
                        "external": "2be5114b175575a84c8c90eca1375cf919e45323abd385331cb91a659f7f8a42"}
    for cohort, expected in expected_digests.items():
        assert final.sha(ROOT / f"data/processed/womd_final_{cohort}.npz") == expected
    assert Counter(fit["split"]) == {"train": 7132, "val": 1872}
    assert Counter(external["split"]) == {"test": 2244}
    for identity in ("scenario_ids", "group_ids"):
        assert set(fit[identity]).isdisjoint(set(external[identity]))
        assert set(fit[identity][fit["split"] == "train"]).isdisjoint(set(fit[identity][fit["split"] == "val"]))
    assert len(set(external["group_ids"])) == 284
    assert len(set(fit["group_ids"][fit["split"] == "train"])) == 901
    assert len(set(fit["group_ids"][fit["split"] == "val"])) == 239


@pytest.mark.parametrize("cohort", ["train", "external"])
def test_registered_data_complete_masks_weights_and_common_observed_motion(final_arrays, cohort):
    arrays = final_arrays[cohort]
    manifest = json.loads((ROOT / f"data/processed/womd_final_{cohort}.manifest.json").read_text())
    keys = list(zip(arrays["scenario_ids"], arrays["target_ids"], arrays["gap_steps"]))
    assert len(keys) == len(set(keys)) == manifest["examples"]
    groups = {}
    for index, (scenario, target, gap) in enumerate(keys):
        groups.setdefault((scenario, target), []).append(index)
    for indices in groups.values():
        assert set(arrays["gap_steps"][indices]) == {0, 5, 10, 20}
        assert len(indices) == 4
        for field in ("group_ids", "split", "sample_weight", "sampling_probability", "moving_at_index20", "speed_at_index20"):
            assert len(set(arrays[field][indices])) == 1
    assert np.all(arrays["target_valid"][:, 20])
    np.testing.assert_allclose(np.linalg.norm(arrays["target"][:, 20, 2:4], axis=-1), arrays["speed_at_index20"], rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(arrays["moving_at_index20"], arrays["speed_at_index20"] >= 1.)
    assert np.isfinite(arrays["sample_weight"]).all() and (arrays["sample_weight"] >= 1).all()
    np.testing.assert_allclose(arrays["sample_weight"] * arrays["sampling_probability"], 1., rtol=1e-6)
    for gap in (0, 5, 10, 20):
        assert arrays["sample_weight"][arrays["gap_steps"] == gap].sum() == pytest.approx(manifest["all_eligible_targets"])
    assert not arrays["target"][~arrays["target_valid"]].any()
    assert not arrays["neighbors"][~arrays["neighbors_valid"]].any()


def sealed_run(tmp_path, *, model="target_gru", seed=0):
    """A local metadata fixture, never used to make forecasts."""
    directory = tmp_path / "runs" / f"{model}_seed{seed}_none"
    directory.mkdir(parents=True)
    config = dict(model=model, seed=seed, ablation="none", data_sha256="fit-digest",
                  epochs=18, batch_size=128, hidden=48, learning_rate=.001,
                  device="cpu", threads=2, torch_version=str(torch.__version__),
                  code_sha256=final.current_code_hashes())
    fingerprint = final.training_fingerprint(config)
    saved = dict(model=model, seed=seed, ablation="none", data_sha256="fit-digest",
                 hidden=48, modes=6, epoch=7, validation_score=.5,
                 training_fingerprint=fingerprint, state_dict={})
    torch.save(saved, directory / "best.pt")
    (directory / "training.csv").write_text("epoch,val_score\n7,0.5\n")
    (directory / "validation_predictions.csv").write_text("model,seed\ntarget_gru,0\n")
    complete = dict(model=model, seed=seed, ablation="none", data_sha256="fit-digest",
                    selected_epoch=7, epochs_budget=18, validation_score=.5,
                    training_fingerprint=fingerprint, checkpoint_sha256=final.sha(directory / "best.pt"),
                    output_sha256={name: final.sha(directory / name)
                                   for name in ("training.csv", "validation_predictions.csv")})
    (directory / "config.json").write_text(json.dumps(config))
    (directory / "complete.json").write_text(json.dumps(complete))
    return directory, config, complete


def test_completed_run_seal_accepts_identical_config_and_ignores_output_location(tmp_path):
    directory, config, complete = sealed_run(tmp_path)
    copied = dict(config, output="another-location", phase="train", models=["target_gru"])
    found, actual = final.verify_completed_run(directory, copied)
    assert found == complete and actual == config


@pytest.mark.parametrize("field,value", [("hidden", 96), ("batch_size", 64), ("epochs", 1),
                                       ("learning_rate", .002), ("device", "mps"), ("threads", 1),
                                       ("seed", 1), ("model", "learned_gru"), ("ablation", "no_maps"),
                                       ("data_sha256", "other"), ("torch_version", "other"),
                                       ("code_sha256", {"changed": "hash"})])
def test_resume_rejects_changed_frozen_training_settings(tmp_path, field, value):
    directory, config, _ = sealed_run(tmp_path)
    with pytest.raises(ValueError, match="configuration"):
        final.verify_completed_run(directory, dict(config, **{field: value}))


@pytest.mark.parametrize("filename", ["best.pt", "training.csv", "validation_predictions.csv"])
def test_resume_rejects_changed_or_missing_checkpoint_and_outputs(tmp_path, filename):
    directory, _, _ = sealed_run(tmp_path)
    with (directory / filename).open("ab") as stream:
        stream.write(b"unexpected-content")
    with pytest.raises(ValueError, match="checksum"):
        final.verify_completed_run(directory)
    (directory / filename).unlink()
    with pytest.raises(FileNotFoundError):
        final.verify_completed_run(directory)


def test_resume_rejects_checkpoint_identity_even_when_checksum_is_updated(tmp_path):
    directory, _, complete = sealed_run(tmp_path)
    saved = torch.load(directory / "best.pt", weights_only=True)
    saved["seed"] = 1
    torch.save(saved, directory / "best.pt")
    complete["checkpoint_sha256"] = final.sha(directory / "best.pt")
    (directory / "complete.json").write_text(json.dumps(complete))
    with pytest.raises(ValueError, match="provenance"):
        final.verify_completed_run(directory)


def complete_prediction_rows(arrays, models=("cv", "learned_gru"), seeds=(0, 1, 2)):
    return [dict(model=model, seed=seed, row_index=index,
                 scenario_id=str(arrays["scenario_ids"][index]), target_id=str(arrays["target_ids"][index]),
                 group_id=str(arrays["group_ids"][index]), gap_seconds=float(arrays["gap_steps"][index]) / 10)
            for model in models for seed in ([seeds[0]] if model in final.KINEMATIC else seeds)
            for index in range(len(arrays["target"]))]


def test_prediction_matrix_requires_each_model_seed_target_mask_exactly_once():
    arrays = small_arrays()
    rows = complete_prediction_rows(arrays)
    final.assert_prediction_matrix(rows, arrays, ("cv", "learned_gru"), (0, 1, 2))
    with pytest.raises(ValueError, match="Incomplete"):
        final.assert_prediction_matrix(rows[:-1], arrays, ("cv", "learned_gru"), (0, 1, 2))
    with pytest.raises(ValueError, match="Duplicate"):
        final.assert_prediction_matrix(rows + rows[:1], arrays, ("cv", "learned_gru"), (0, 1, 2))
    rows[0]["target_id"] = "different-target"
    with pytest.raises(ValueError, match="identity"):
        final.assert_prediction_matrix(rows, arrays, ("cv", "learned_gru"), (0, 1, 2))


def test_strict_primary_rejects_unmatched_target_model_keys():
    rows = [dict(model=model, seed=seed, gap_seconds=1., scenario_id="a", target_id="1",
                 group_id="g", gap_end_error=1.)
            for model in ("learned_gru", "distance_gru") for seed in (0, 1, 2)]
    orphan = dict(rows[0], scenario_id="unmatched")
    with pytest.raises(ValueError, match="unmatched"):
        final.strict_primary_contrast(rows + [orphan])


@pytest.mark.parametrize("models,seeds,ablation", [(["learned_gru"], [0, 1, 2], "none"),
                                                 (list(MODEL_NAMES), [0], "none"),
                                                 (list(MODEL_NAMES), [0, 1, 2], "no_neighbors")])
def test_main_external_preflight_rejects_partial_or_secondary_protocol(tmp_path, models, seeds, ablation, final_arrays):
    args = SimpleNamespace(selection_file=None, output=tmp_path, models=models, seeds=seeds, ablation=ablation,
                           data=ROOT / "data/processed/womd_final_train.npz",
                           external_data=ROOT / "data/processed/womd_final_external.npz")
    with pytest.raises(ValueError, match="complete frozen"):
        final.preflight_external(args, final_arrays["train"], final.sha(args.data))


def test_evaluation_preflight_fails_before_any_external_data_read(monkeypatch, tmp_path, final_arrays):
    reads = []
    def read_data(path):
        reads.append(Path(path))
        if Path(path).name == "never-open-external.npz":
            raise AssertionError("External data was opened before preflight completed")
        return final_arrays["train"]
    monkeypatch.setattr(final, "load_data", read_data)
    fit = ROOT / "data/processed/womd_final_train.npz"
    monkeypatch.setattr(sys, "argv", ["runner", "--phase", "evaluate", "--data", str(fit),
                                     "--external-data", "never-open-external.npz", "--output", str(tmp_path)])
    with pytest.raises((ValueError, FileNotFoundError)):
        final.main()
    assert reads == [fit]


def test_code_seal_covers_shared_runner_dependencies():
    hashes = final.current_code_hashes()
    assert {"scripts/run_final_experiments.py", "scripts/run_final_suite.py", "scripts/run_experiments.py"} <= hashes.keys()


def mock_sealed_suite(tmp_path, monkeypatch):
    args = SimpleNamespace(selection_file=None, output=tmp_path, models=list(MODEL_NAMES), seeds=[0, 1, 2], ablation="none",
                           data=ROOT / "data/processed/womd_final_train.npz",
                           external_data=ROOT / "data/processed/womd_final_external.npz")
    fit_digest = final.sha(args.data)
    records = [dict(model=model, seed=seed, training_fingerprint=f"{model}:{seed}:config",
                    checkpoint_sha256=f"{model}:{seed}:checkpoint")
               for model in MODEL_NAMES if model not in final.KINEMATIC for seed in (0, 1, 2)]
    proof = dict(fits=[dict(record) for record in records], external_scores_opened=False)
    (tmp_path / "training_complete.json").write_text(json.dumps(proof))
    calls = []
    def verify(directory, expected_config=None):
        model, tail = directory.name.rsplit("_seed", 1)
        seed = int(tail.split("_", 1)[0])
        calls.append((model, seed))
        complete = next(record for record in records if record["model"] == model and record["seed"] == seed)
        config = dict(model=model, seed=seed, ablation="none", epochs=18, batch_size=128, hidden=48,
                      learning_rate=.001, device="cpu", threads=2, data_sha256=fit_digest,
                      code_sha256=final.current_code_hashes())
        return complete, config
    monkeypatch.setattr(final, "verify_completed_run", verify)
    return args, fit_digest, proof, calls, verify


def test_external_preflight_verifies_all_thirty_six_fits_and_binds_suite_proof(tmp_path, monkeypatch, final_arrays):
    args, fit_digest, proof, calls, _ = mock_sealed_suite(tmp_path, monkeypatch)
    assert len(final.preflight_external(args, final_arrays["train"], fit_digest)) == 36
    assert len(set(calls)) == 36
    proof["fits"][0] = dict(proof["fits"][0], checkpoint_sha256="stale-checkpoint")
    (tmp_path / "training_complete.json").write_text(json.dumps(proof))
    with pytest.raises(ValueError, match="proof"):
        final.preflight_external(args, final_arrays["train"], fit_digest)


def test_missing_last_fit_is_detected_before_any_external_data_load(tmp_path, monkeypatch, final_arrays):
    args, _, proof, calls, verify = mock_sealed_suite(tmp_path, monkeypatch)
    last = proof["fits"][-1]
    def missing_last(directory, expected_config=None):
        result = verify(directory, expected_config)
        if calls[-1] == (last["model"], last["seed"]):
            raise FileNotFoundError("last frozen fit missing")
        return result
    monkeypatch.setattr(final, "verify_completed_run", missing_last)
    reads = []
    def load_only_fit(path):
        reads.append(Path(path))
        assert Path(path) == args.data, "External NPZ loaded before every fit passed preflight"
        return final_arrays["train"]
    monkeypatch.setattr(final, "load_data", load_only_fit)
    monkeypatch.setattr(sys, "argv", ["runner", "--phase", "evaluate", "--data", str(args.data),
                                     "--external-data", str(args.external_data), "--output", str(tmp_path)])
    with pytest.raises(FileNotFoundError, match="last frozen fit"):
        final.main()
    assert len(calls) == 36 and reads == [args.data]


def test_external_preflight_rejects_unapproved_dataset_bytes(tmp_path, final_arrays):
    fit = ROOT / "data/processed/womd_final_train.npz"
    args = SimpleNamespace(selection_file=None, output=tmp_path, models=list(MODEL_NAMES), seeds=[0, 1, 2], ablation="none",
                           data=fit, external_data=ROOT / "data/processed/womd_final_external.npz")
    with pytest.raises(ValueError, match="audited frozen"):
        final.preflight_external(args, final_arrays["train"], "unapproved-digest")
