"""Behavioral tests of information boundaries, physical time, and metric meaning."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

from is755_motion.models import build_model, constant_acceleration, constant_velocity, training_loss


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("experiment_runner", ROOT / "scripts/run_experiments.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def make_batch(gap=10, count=3):
    """A physical linear target with nonuniform times and three available agents."""
    last = 40 - gap
    times = torch.cumsum(torch.linspace(.07, .13, 71), 0)
    times -= times[last].clone()
    velocity = torch.tensor([2., -.5])
    target = torch.zeros(1, 41, 6)
    valid = torch.zeros(1, 41, dtype=torch.bool)
    valid[:, last-20:last+1] = True
    target[0, last-20:last+1, :2] = times[last-20:last+1, None] * velocity
    target[0, last-20:last+1, 2:4] = velocity
    target[0, last-20:last+1, 5] = 1
    neighbors = torch.zeros(1, 41, count, 6)
    if count:
        neighbors[..., 0] = torch.arange(count).float() * 3 + 4
        neighbors[..., 2] = 2
        neighbors[..., 5] = 1
    neighbor_valid = torch.ones(1, 41, count, dtype=torch.bool)
    neighbor_valid[:, :last-20] = False
    reconstruction = torch.zeros(1, 20, 2)
    reconstruction[:, :gap] = times[last+1:41, None] * velocity
    return dict(target=target, target_valid=valid, neighbors=neighbors,
                neighbors_valid=neighbor_valid, maps=torch.zeros(1, 4, 4),
                map_valid=torch.ones(1, 4, dtype=torch.bool),
                reconstruction=reconstruction,
                reconstruction_valid=(torch.arange(20)[None] < gap),
                future=times[41:71][None, :, None] * velocity,
                gap_steps=torch.tensor([gap]), anchor_velocity=velocity[None],
                relative_times=times[None])


def clone_batch(batch):
    return {key: value.clone() for key, value in batch.items()}


class ModelBehaviorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(755)

    def test_cv_uses_actual_times_and_one_mode(self):
        batch = make_batch()
        out = constant_velocity(batch)
        torch.testing.assert_close(out["reconstruction"][:, :10], batch["reconstruction"][:, :10])
        torch.testing.assert_close(out["trajectories"][:, 0], batch["future"])
        self.assertEqual(out["trajectories"].shape, (1, 1, 30, 2))

    def test_ca_recovers_acceleration_with_irregular_timestamps(self):
        batch = make_batch()
        times = batch["relative_times"][0]
        velocity, acceleration = torch.tensor([2., -.5]), torch.tensor([.4, -.2])
        observed = batch["target_valid"][0]
        batch["target"][0, observed, :2] = velocity * times[:41][observed, None] + .5 * acceleration * times[:41][observed, None].square()
        batch["target"][0, observed, 2:4] = velocity + acceleration * times[:41][observed, None]
        expected = velocity * times[41:71, None] + .5 * acceleration * times[41:71, None].square()
        torch.testing.assert_close(constant_acceleration(batch)["trajectories"][0, 0], expected, atol=2e-5, rtol=2e-5)

    def test_neural_physical_backbone_uses_actual_time(self):
        batch = make_batch()
        model = build_model("learned_gru", hidden=8).eval()
        with torch.no_grad():
            model.acceleration[-1].weight.zero_()
            model.acceleration[-1].bias.zero_()
            model.future_decoder[-1].weight.zero_()
            model.future_decoder[-1].bias.zero_()
            out = model(batch)
        torch.testing.assert_close(out["reconstruction"][:, :10], batch["reconstruction"][:, :10], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out["trajectories"][:, 0], batch["future"], atol=1e-5, rtol=1e-5)

    def test_labels_and_hidden_target_values_never_enter_forward(self):
        for name in ("learned_gru", "transformer"):
            with self.subTest(name=name), torch.no_grad():
                batch = make_batch()
                changed = clone_batch(batch)
                changed["future"] += 9000
                changed["reconstruction"] -= 7000
                changed["target"][~changed["target_valid"]] = 12345
                model = build_model(name, hidden=8).eval()
                left, right = model(batch), model(changed)
                for key in left:
                    torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)

    def test_later_neighbor_states_cannot_change_earlier_reconstruction(self):
        for name in ("equal_gru", "distance_gru", "learned_gru", "transformer"):
            with self.subTest(name=name), torch.no_grad():
                batch = make_batch()
                changed = clone_batch(batch)
                # First five hidden estimates use time slots31-35. Change only36+.
                changed["neighbors"][:, 36:, :, :4] += 800
                model = build_model(name, hidden=8).eval()
                left, right = model(batch), model(changed)
                torch.testing.assert_close(left["reconstruction"][:, :5], right["reconstruction"][:, :5], rtol=0, atol=0)
                torch.testing.assert_close(left["attention"][:, :36], right["attention"][:, :36], rtol=0, atol=0)

    def test_invalid_neighbor_values_have_no_influence_and_weights_normalize(self):
        for name in ("equal_gru", "distance_gru", "learned_gru"):
            with self.subTest(name=name), torch.no_grad():
                batch = make_batch()
                batch["neighbors_valid"][:, :, 1] = False
                changed = clone_batch(batch)
                changed["neighbors"][~changed["neighbors_valid"]] = 12345
                model = build_model(name, hidden=8).eval()
                left, right = model(batch), model(changed)
                torch.testing.assert_close(left["trajectories"], right["trajectories"], rtol=0, atol=0)
                self.assertTrue((left["attention"][:, :, 1] == 0).all())
                has_neighbors = batch["neighbors_valid"].any(-1)
                torch.testing.assert_close(left["attention"].sum(-1)[has_neighbors], torch.ones_like(left["attention"].sum(-1)[has_neighbors]))

    def test_no_neighbors_and_all_missing_context_are_finite(self):
        for count in (0, 3):
            for name in ("target_gru", "equal_gru", "distance_gru", "learned_gru", "transformer"):
                with self.subTest(count=count, name=name), torch.no_grad():
                    batch = make_batch(count=count)
                    batch["neighbors_valid"].zero_()
                    batch["map_valid"].zero_()
                    out = build_model(name, hidden=8).eval()(batch)
                    self.assertEqual(out["trajectories"].shape, (1, 6, 30, 2))
                    self.assertTrue(all(torch.isfinite(value).all() for value in out.values()))
                    self.assertTrue((out["attention"] == 0).all())

    def test_target_history_control_ignores_map_and_neighbor_inputs(self):
        batch = make_batch()
        changed = clone_batch(batch)
        changed["neighbors"] += 700
        changed["neighbors_valid"].zero_()
        changed["maps"] += 900
        changed["map_valid"].zero_()
        model = build_model("target_gru", hidden=8).eval()
        with torch.no_grad():
            a, b = model(batch), model(changed)
        for key in a:
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)

    def test_weighting_ablation_parameter_shapes_match(self):
        models = [build_model(name, hidden=8) for name in ("equal_gru", "distance_gru", "learned_gru")]
        parameter_shapes = [{k: tuple(v.shape) for k, v in model.state_dict().items()} for model in models]
        self.assertEqual(parameter_shapes[0], parameter_shapes[1])
        self.assertEqual(parameter_shapes[1], parameter_shapes[2])

    def test_loss_and_backward_allow_zero_gap(self):
        for gap in (0, 20):
            with self.subTest(gap=gap):
                batch = make_batch(gap=gap)
                model = build_model("learned_gru", hidden=8)
                loss, components = training_loss(model(batch), batch)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
                if gap == 0:
                    self.assertEqual(float(components["gap_mse"]), 0.)


class ExperimentSemanticsTests(unittest.TestCase):
    def test_metrics_distinguish_top_probability_and_oracle_mode(self):
        batch = make_batch()
        arrays = {key: value.numpy() for key, value in batch.items()}
        arrays.update(scenario_ids=np.array(["test-scene"]), target_ids=np.array([7]), split=np.array(["test"]))
        loader = DataLoader(runner.MotionDataset(arrays, np.array([0])), batch_size=1)

        class FixedPrediction(torch.nn.Module):
            def forward(self, b):
                paths = b["future"][:, None].repeat(1, 6, 1, 1)
                paths[:, 0, :, 0] += 3
                return dict(trajectories=paths, logits=torch.tensor([[9., 0., 0., 0., 0., 0.]]),
                            reconstruction=b["reconstruction"].clone())

        rows = runner.evaluate(FixedPrediction(), loader, arrays, "cpu", "fixed", 0)
        self.assertAlmostEqual(rows[0]["ade_top1"], 3.)
        self.assertAlmostEqual(rows[0]["fde_top1"], 3.)
        self.assertAlmostEqual(rows[0]["minade6"], 0.)
        self.assertAlmostEqual(rows[0]["minfde6"], 0.)
        self.assertEqual(rows[0]["modes"], 6)
        cv = runner.evaluate(None, loader, arrays, "cpu", "cv", 0)[0]
        self.assertEqual(cv["modes"], 1)
        self.assertAlmostEqual(cv["ade_top1"], cv["minade6"])

    def test_loader_rejects_source_group_leakage_and_malformed_timestamps(self):
        with np.load(ROOT / "data/processed/synthetic.npz", allow_pickle=False) as source:
            original = {key: source[key] for key in source.files}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mutated.npz"
            changed = {key: value.copy() for key, value in original.items()}
            train = np.flatnonzero(changed["split"] == "train")[0]
            test = np.flatnonzero(changed["split"] == "test")[0]
            changed["group_ids"][test] = changed["group_ids"][train]
            np.savez_compressed(path, **changed)
            with self.assertRaisesRegex(ValueError, "[Gg]roup|leakage"):
                runner.load_data(path)
            changed = {key: value.copy() for key, value in original.items()}
            changed["relative_times"][0, 31] = changed["relative_times"][0, 30]
            np.savez_compressed(path, **changed)
            with self.assertRaisesRegex(ValueError, "[Tt]ime"):
                runner.load_data(path)


if __name__ == "__main__":
    unittest.main()
