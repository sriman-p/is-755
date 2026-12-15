"""Independent checks of generative training and label-free sampling contracts."""
from __future__ import annotations

import types
import unittest
from unittest import mock

import torch
from torch import nn
from torch.nn import functional as F

from is755_motion.advanced import CausalTemporalBlock, RelativeGraphAttentionLayer
from is755_motion.generative import ConditionalVAE, TrajectoryDiffusion, fixed_noise
from is755_motion.models import build_model
from tests.test_models import clone_batch, make_batch


NAMES = ("conditional_vae", "trajectory_diffusion")


def example_batch():
    examples = []
    for row, gap in enumerate((0, 5, 10, 20)):
        item = make_batch(gap=gap)
        item["neighbors"][..., :2] += row * .37
        item["maps"][..., 0] += row * .23
        item["sample_seed"] = torch.tensor([1061 + row * 101])
        examples.append(item)
    return {key: torch.cat([item[key] for item in examples]) for key in examples[0]}


def slice_batch(batch, rows):
    return {key: value[rows] for key, value in batch.items()}


class ConstantEncoder(nn.Module):
    """A label-free observation encoder for controlled objective arithmetic."""

    def __init__(self, hidden=8):
        super().__init__()
        self.hidden = hidden

    def forward(self, batch):
        reference = batch["target"]
        b = len(reference)
        return {"decoder_context": reference.new_zeros(b, self.hidden * 3 + 4),
                "baseline_trajectory": reference.new_zeros(b, 30, 2),
                "reconstruction": reference.new_zeros(b, 20, 2)}


class ConstantOutput(nn.Module):
    def __init__(self, values):
        super().__init__()
        self.register_buffer("values", torch.as_tensor(values, dtype=torch.float32))

    def forward(self, inputs):
        return self.values.expand(*inputs.shape[:-1], -1)


class GenerativeBehaviorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(755)

    def test_noise_bank_is_per_example_and_independent_of_global_rng(self):
        batch = example_batch()
        bank = fixed_noise(batch, (6, 16), salt=17)
        torch.manual_seed(921)
        torch.randn(1000)
        torch.testing.assert_close(bank, fixed_noise(batch, (6, 16), salt=17), rtol=0, atol=0)
        order = torch.tensor([2, 0, 3, 1])
        torch.testing.assert_close(bank[order], fixed_noise(slice_batch(batch, order), (6, 16), salt=17), rtol=0, atol=0)
        for row in range(len(batch["target"])):
            torch.testing.assert_close(bank[row:row+1], fixed_noise(slice_batch(batch, slice(row, row+1)), (6, 16), salt=17), rtol=0, atol=0)
        self.assertFalse(torch.equal(bank[0], bank[1]))
        self.assertFalse(torch.equal(bank[0, 0], bank[0, 1]))

    def test_forward_is_label_free_in_training_and_evaluation_modes(self):
        original = make_batch()
        original["sample_seed"] = torch.tensor([1907])
        changed = clone_batch(original)
        changed["target"][~changed["target_valid"]] = 12345
        changed["future"] += 7000
        changed["reconstruction"] -= 9000
        changed["reconstruction_valid"] = ~changed["reconstruction_valid"]
        unlabeled = {key: value for key, value in original.items()
                     if key not in ("future", "reconstruction", "reconstruction_valid")}
        for name in NAMES:
            for training in (False, True):
                with self.subTest(name=name, training=training), torch.no_grad():
                    model = build_model(name, hidden=8).train(training)
                    left, right, no_labels = model(original), model(changed), model(unlabeled)
                    for field in left:
                        torch.testing.assert_close(left[field], right[field], rtol=0, atol=0)
                        torch.testing.assert_close(left[field], no_labels[field], rtol=0, atol=0)

    def test_cvae_forward_uses_prior_and_never_calls_posterior(self):
        model = ConditionalVAE(hidden=8).eval()
        batch = make_batch()
        batch["sample_seed"] = torch.tensor([31])
        captured = {}
        def prior_hook(module, inputs, output):
            captured["prior"] = output.detach()
        def decoder_hook(module, inputs):
            captured["decoder"] = inputs[0].detach()
        def forbidden_posterior(module, inputs):
            raise AssertionError("Prediction called the supervised posterior")
        handles = [model.prior.register_forward_hook(prior_hook),
                   model.decoder.register_forward_pre_hook(decoder_hook),
                   model.posterior.register_forward_pre_hook(forbidden_posterior)]
        try:
            with torch.no_grad():
                model(batch)
        finally:
            for handle in handles:
                handle.remove()
        mu, logvar = model.gaussian(captured["prior"])
        expected = mu[:, None] + torch.exp(.5 * logvar[:, None]) * fixed_noise(batch, (6, 16), salt=75501)
        self.assertEqual(model.latent, 16)
        torch.testing.assert_close(captured["decoder"][..., -16:], expected, rtol=0, atol=0)

    def test_six_unranked_samples_and_point_mean_have_declared_semantics(self):
        batch = make_batch()
        for name in NAMES:
            with self.subTest(name=name), torch.no_grad():
                model = build_model(name, hidden=8).eval()
                result = model(batch)
                self.assertFalse(model.ranked_modes)
                self.assertEqual(result["trajectories"].shape, (1, 6, 30, 2))
                self.assertTrue(torch.equal(result["logits"], torch.zeros(1, 6)))
                torch.testing.assert_close(result["point_trajectory"], result["trajectories"].mean(1), rtol=0, atol=0)

    def test_predictions_preserve_example_identity_across_batch_size_and_order(self):
        batch = example_batch()
        order = torch.tensor([2, 0, 3, 1])
        for name in NAMES:
            with self.subTest(name=name), torch.no_grad():
                model = build_model(name, hidden=8).eval()
                full, reordered = model(batch), model(slice_batch(batch, order))
                singleton = [model(slice_batch(batch, slice(row, row+1))) for row in range(4)]
                for field in ("trajectories", "point_trajectory", "reconstruction"):
                    # Float32 GEMM shapes can change last-bit arithmetic; the
                    # underlying stochastic bank is tested bitwise above.
                    torch.testing.assert_close(full[field][order], reordered[field], rtol=2e-5, atol=2e-4)
                    torch.testing.assert_close(full[field], torch.cat([item[field] for item in singleton]), rtol=2e-5, atol=2e-4)

    def test_future_neighbors_cannot_change_earlier_gap_reconstruction(self):
        original = make_batch()
        changed = clone_batch(original)
        changed["neighbors"][:, 36:, :, :4] += 800
        changed["neighbors_valid"][:, 36:] = ~changed["neighbors_valid"][:, 36:]
        for name in NAMES:
            with self.subTest(name=name), torch.no_grad():
                model = build_model(name, hidden=8).eval()
                left, right = model(original), model(changed)
                torch.testing.assert_close(left["reconstruction"][:, :5], right["reconstruction"][:, :5], rtol=0, atol=0)
                torch.testing.assert_close(left["attention"][:, :36], right["attention"][:, :36], rtol=0, atol=0)

    def test_masked_context_values_and_neighbor_order_do_not_change_forecasts(self):
        original = make_batch()
        original["neighbors_valid"][:, :, 1] = False
        original["map_valid"][:, 2:] = False
        changed = clone_batch(original)
        changed["neighbors"][~changed["neighbors_valid"]] = 12345
        changed["maps"][~changed["map_valid"]] = 12345
        order = torch.tensor([2, 0, 1])
        permuted = clone_batch(original)
        permuted["neighbors"] = permuted["neighbors"][:, :, order]
        permuted["neighbors_valid"] = permuted["neighbors_valid"][:, :, order]
        for name in NAMES:
            with self.subTest(name=name), torch.no_grad():
                model = build_model(name, hidden=8).eval()
                left, right, reordered = model(original), model(changed), model(permuted)
                for field in left:
                    torch.testing.assert_close(left[field], right[field], rtol=0, atol=0)
                for field in ("trajectories", "point_trajectory", "reconstruction"):
                    torch.testing.assert_close(left[field], reordered[field], rtol=2e-5, atol=2e-4)
                torch.testing.assert_close(left["attention"][:, :, order], reordered["attention"], rtol=1e-5, atol=1e-5)

    def test_empty_neighbor_and_map_modalities_are_finite(self):
        for count in (0, 3):
            for name in NAMES:
                with self.subTest(name=name, count=count), torch.no_grad():
                    batch = make_batch(count=count)
                    batch["neighbors_valid"].zero_()
                    batch["map_valid"].zero_()
                    if count == 0:
                        batch["maps"] = batch["maps"][:, :0]
                        batch["map_valid"] = batch["map_valid"][:, :0]
                    result = build_model(name, hidden=8).eval()(batch)
                    self.assertTrue(all(torch.isfinite(value).all() for value in result.values()))
                    self.assertTrue((result["attention"] == 0).all())
                    self.assertTrue((result["neighbor_attention_mass"] == 0).all())

    def test_cvae_objective_has_coordinate_mse_latent_mean_kl_and_beta_anneal(self):
        model = ConditionalVAE(hidden=8)
        model.encoder = ConstantEncoder()
        model.prior = ConstantOutput(torch.zeros(32))
        model.posterior = ConstantOutput(torch.cat((torch.full((16,), 2.), torch.zeros(16))))
        model.decoder = ConstantOutput(torch.zeros(60))
        batch = make_batch()
        batch["future"].fill_(20.)
        batch["reconstruction"].fill_(1.)
        model.set_training_progress(5, 20)
        loss, parts = model.training_objective(batch)
        self.assertAlmostEqual(float(parts["future_normalized_mse"]), 4., places=6)
        self.assertAlmostEqual(float(parts["kl_per_dimension"]), 2., places=6)
        self.assertAlmostEqual(float(parts["gap_mse"]), 2., places=6)
        self.assertAlmostEqual(float(loss), 6.02, places=5)
        for epoch, beta in ((0, 0.), (1, .002), (5, .01), (20, .01)):
            model.set_training_progress(epoch, 20)
            self.assertAlmostEqual(model.beta, beta)

    def test_diffusion_training_noises_normalized_residual_at_sampled_level(self):
        model = TrajectoryDiffusion(hidden=8)
        model.encoder = ConstantEncoder()
        batch = make_batch()
        batch["future"].fill_(20.)
        batch["reconstruction"].fill_(1.)
        captured = {}
        def epsilon(this, x, condition, t):
            captured.update(x=x.detach(), t=t.detach())
            return torch.zeros_like(x)
        model.epsilon = types.MethodType(epsilon, model)
        with mock.patch("torch.randint", return_value=torch.tensor([3])), mock.patch("torch.randn_like", side_effect=lambda x: torch.full_like(x, .25)):
            loss, parts = model.training_objective(batch)
        ab = model.alpha_bar[3]
        expected = torch.full((1, 60), 2. * torch.sqrt(ab) + .25 * torch.sqrt(1 - ab))
        torch.testing.assert_close(captured["x"], expected)
        self.assertEqual(captured["t"].tolist(), [3])
        self.assertAlmostEqual(float(parts["epsilon_mse"]), .25 ** 2, places=6)
        self.assertAlmostEqual(float(loss), 2. + .25 ** 2, places=6)

    def test_diffusion_full_ddim_chain_recovers_known_clean_residual(self):
        model = TrajectoryDiffusion(hidden=8).eval()
        model.encoder = ConstantEncoder()
        batch = make_batch()
        batch["sample_seed"] = torch.tensor([2141])
        clean = torch.linspace(-.25, .25, 60)[None].expand(6, -1)
        levels, first_inputs = [], []
        def oracle_epsilon(this, x, condition, t):
            levels.append(int(t[0]))
            if len(levels) == 1:
                first_inputs.append(x.detach().clone())
            ab = this.alpha_bar[t, None]
            return (x - torch.sqrt(ab) * clean) / torch.sqrt(1 - ab)
        model.epsilon = types.MethodType(oracle_epsilon, model)
        with torch.no_grad():
            result = model(batch)
        self.assertEqual(levels, list(range(31, -1, -1)))
        self.assertEqual(model.steps, 32)
        self.assertLessEqual(float(model.alpha_bar[-1]), 1e-3)
        self.assertTrue((model.alpha_bar[1:] < model.alpha_bar[:-1]).all())
        torch.testing.assert_close(first_inputs[0], fixed_noise(batch, (6, 60), salt=75502).reshape(6, 60), rtol=0, atol=0)
        torch.testing.assert_close(result["trajectories"], 10. * clean.reshape(1, 6, 30, 2), rtol=1e-4, atol=1e-4)

    def test_diffusion_residual_clamp_is_fixed_and_bounds_final_residual(self):
        model = TrajectoryDiffusion(hidden=8).eval()
        model.encoder = ConstantEncoder()
        model.epsilon = types.MethodType(lambda this, x, condition, t: torch.zeros_like(x), model)
        with torch.no_grad():
            residual_m = model(make_batch())["trajectories"]
        self.assertLessEqual(float(residual_m.abs().max()), 80.)
        self.assertTrue((residual_m.abs() == 80.).any())

    def test_objectives_use_labels_and_have_nonzero_finite_mechanism_gradients(self):
        batch = example_batch()
        changed = clone_batch(batch)
        changed["future"] += 10.
        for name in NAMES:
            with self.subTest(name=name):
                model = build_model(name, hidden=8)
                torch.manual_seed(31)
                loss, parts = model.training_objective(batch)
                torch.manual_seed(31)
                changed_loss, _ = model.training_objective(changed)
                self.assertNotAlmostEqual(float(loss.detach()), float(changed_loss.detach()), places=6)
                loss.backward()
                self.assertTrue(all(torch.isfinite(value) for value in parts.values()))
                self.assertTrue(all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters()))
                modules = [model.encoder.acceleration[-1], model.encoder.motion_tokens[0]]
                modules += ([model.prior[-1], model.posterior[-1], model.decoder[-1]] if name == "conditional_vae"
                            else [model.context_projection[1], model.denoiser[-1]])
                for module in modules:
                    self.assertIsNotNone(module.weight.grad)
                    self.assertGreater(float(module.weight.grad.abs().sum()), 0.)

    def test_training_objectives_allow_zero_and_maximum_gap(self):
        for name in NAMES:
            for gap in (0, 20):
                with self.subTest(name=name, gap=gap):
                    model = build_model(name, hidden=8)
                    loss, parts = model.training_objective(make_batch(gap=gap))
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    self.assertTrue(all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters()))
                    if gap == 0:
                        self.assertEqual(float(parts["gap_mse"]), 0.)

    def test_checkpoint_roundtrip_preserves_sampled_predictions(self):
        batch = example_batch()
        for name in NAMES:
            with self.subTest(name=name), torch.no_grad():
                first, restored = build_model(name, hidden=8).eval(), build_model(name, hidden=8).eval()
                restored.load_state_dict(first.state_dict())
                left, right = first(batch), restored(batch)
                for field in left:
                    torch.testing.assert_close(left[field], right[field], rtol=0, atol=0)


class IndependentEncoderMechanismTests(unittest.TestCase):
    def test_tcn_optimized_fir_matches_left_padded_dilated_conv(self):
        torch.manual_seed(755)
        for dilation in (1, 2, 4, 8):
            with self.subTest(dilation=dilation):
                block = CausalTemporalBlock(hidden=8, dilation=dilation)
                values = torch.randn(2, 8, 41, requires_grad=True)
                temporal = block.temporal(F.pad(values, (2 * dilation, 0)))
                update = block.channels(F.silu(temporal)).transpose(1, 2)
                expected = block.norm(values.transpose(1, 2) + F.silu(update)).transpose(1, 2)
                actual = block(values)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                actual.square().mean().backward()
                self.assertGreater(float(block.temporal.weight.grad.abs().sum()), 0.)

    def test_graph_layer_updates_neighbor_from_other_agents(self):
        torch.manual_seed(755)
        layer = RelativeGraphAttentionLayer(hidden=8)
        nodes = torch.randn(1, 4, 8, requires_grad=True)
        states = torch.randn(1, 4, 4)
        updated, weights = layer(nodes, states, torch.ones(1, 4, dtype=torch.bool))
        derivative, = torch.autograd.grad(updated[0, 1, 0], nodes)
        self.assertGreater(float(derivative[0, 2].abs().sum()), 0.)
        self.assertEqual(weights.shape, (1, 4, 4, 4))
        torch.testing.assert_close(weights.sum(-1), torch.ones(1, 4, 4))


if __name__ == "__main__":
    unittest.main()
