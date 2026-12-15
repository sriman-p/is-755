"""Information-boundary tests shared by three distinct advanced encoders."""
from __future__ import annotations

import unittest

import torch
from torch import nn

from is755_motion.advanced import (CausalTemporalConvolution, GraphInteractionForecaster,
                                   LatentBottleneckForecaster, RelativeGraphAttentionLayer)
from is755_motion.models import build_model, training_loss
from tests.test_models import clone_batch, make_batch


NAMES = ("tcn_scene", "graph_attention", "latent_attention")


class AdvancedBehaviorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(755)

    def test_encoders_are_distinct_and_have_no_recurrent_neural_cells(self):
        models = {name: build_model(name, hidden=8) for name in NAMES}
        self.assertIsInstance(models["tcn_scene"].agent_encoder, CausalTemporalConvolution)
        self.assertTrue(any(isinstance(module, nn.Conv1d) for module in models["tcn_scene"].modules()))
        self.assertIsInstance(models["graph_attention"], GraphInteractionForecaster)
        self.assertEqual(sum(isinstance(module, RelativeGraphAttentionLayer) for module in models["graph_attention"].modules()), 2)
        self.assertIsInstance(models["latent_attention"], LatentBottleneckForecaster)
        self.assertEqual(models["latent_attention"].latent_queries.shape, (8, 8))
        for name, model in models.items():
            with self.subTest(name=name):
                self.assertFalse(any(isinstance(module, (nn.GRU, nn.GRUCell, nn.LSTM, nn.LSTMCell, nn.RNN, nn.RNNCell)) for module in model.modules()))

    def test_future_decoder_and_classifier_dimensions_are_aligned(self):
        reference = build_model("learned_gru", hidden=8)
        for name in NAMES:
            with self.subTest(name=name):
                model = build_model(name, hidden=8)
                self.assertEqual(model.future_decoder[0].weight.shape, reference.future_decoder[0].weight.shape)
                self.assertEqual(model.future_decoder[-1].weight.shape, reference.future_decoder[-1].weight.shape)
                self.assertEqual(model.mode_classifier.weight.shape, reference.mode_classifier.weight.shape)

    def test_future_neighbor_tokens_and_validity_cannot_change_earlier_gap(self):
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

    def test_labels_and_hidden_target_states_never_enter_forward(self):
        original = make_batch()
        changed = clone_batch(original)
        changed["target"][~changed["target_valid"]] = 12345
        changed["future"] += 7000
        changed["reconstruction"] -= 9000
        for name in NAMES:
            with self.subTest(name=name), torch.no_grad():
                model = build_model(name, hidden=8).eval()
                left, right = model(original), model(changed)
                for field in left:
                    torch.testing.assert_close(left[field], right[field], rtol=0, atol=0)

    def test_unavailable_agent_and_map_values_do_not_change_outputs(self):
        original = make_batch()
        original["neighbors_valid"][:, :, 1] = False
        original["map_valid"][:, 2:] = False
        changed = clone_batch(original)
        changed["neighbors"][~changed["neighbors_valid"]] = 12345
        changed["maps"][~changed["map_valid"]] = 12345
        for name in NAMES:
            with self.subTest(name=name), torch.no_grad():
                model = build_model(name, hidden=8).eval()
                left, right = model(original), model(changed)
                for field in left:
                    torch.testing.assert_close(left[field], right[field], rtol=0, atol=0)

    def test_neighbor_order_is_irrelevant(self):
        original = make_batch()
        changed = clone_batch(original)
        order = torch.tensor([2, 0, 1])
        changed["neighbors"] = changed["neighbors"][:, :, order]
        changed["neighbors_valid"] = changed["neighbors_valid"][:, :, order]
        for name in NAMES:
            with self.subTest(name=name), torch.no_grad():
                model = build_model(name, hidden=8).eval()
                left, right = model(original), model(changed)
                torch.testing.assert_close(left["trajectories"], right["trajectories"], rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(left["reconstruction"], right["reconstruction"], rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(left["attention"][:, :, order], right["attention"], rtol=1e-5, atol=1e-5)

    def test_missing_or_empty_context_is_finite(self):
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
                    self.assertEqual(result["trajectories"].shape, (1, 6, 30, 2))
                    self.assertTrue(all(torch.isfinite(value).all() for value in result.values()))
                    self.assertTrue((result["attention"] == 0).all())
                    self.assertTrue((result["neighbor_attention_mass"] == 0).all())

    def test_expanded_neighbor_and_map_caps_are_supported(self):
        batch = make_batch(count=16)
        batch["maps"] = torch.zeros(1, 64, 4)
        batch["map_valid"] = torch.ones(1, 64, dtype=torch.bool)
        for name in NAMES:
            with self.subTest(name=name), torch.no_grad():
                result = build_model(name, hidden=8).eval()(batch)
                self.assertEqual(result["attention"].shape, (1, 41, 16))
                self.assertTrue(all(torch.isfinite(value).all() for value in result.values()))
                conditional = result["attention"][:, 30:].sum(-1)
                torch.testing.assert_close(conditional, torch.ones_like(conditional))

    def test_irregular_time_physical_backbone_for_mixed_gap_batch(self):
        examples = [make_batch(gap=gap) for gap in (0, 5, 10, 20)]
        batch = {field: torch.cat([example[field] for example in examples]) for field in examples[0]}
        for name in NAMES:
            with self.subTest(name=name), torch.no_grad():
                model = build_model(name, hidden=8).eval()
                model.acceleration[-1].weight.zero_()
                model.acceleration[-1].bias.zero_()
                model.future_decoder[-1].weight.zero_()
                model.future_decoder[-1].bias.zero_()
                result = model(batch)
                for row, gap in enumerate((0, 5, 10, 20)):
                    torch.testing.assert_close(result["reconstruction"][row, :gap], batch["reconstruction"][row, :gap], rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(result["trajectories"][:, 0], batch["future"], rtol=1e-5, atol=1e-5)

    def test_loss_backward_is_finite_for_zero_and_maximum_gap(self):
        for name in NAMES:
            for gap in (0, 20):
                with self.subTest(name=name, gap=gap):
                    model = build_model(name, hidden=8)
                    batch = make_batch(gap=gap)
                    loss, _ = training_loss(model(batch), batch)
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    self.assertTrue(all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters()))


if __name__ == "__main__":
    unittest.main()
