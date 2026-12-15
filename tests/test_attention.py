"""Behavioral checks of the GRU-free scene model's information boundaries."""
from __future__ import annotations

import unittest

import torch
from torch import nn

from is755_motion.models import build_model, training_loss
from tests.test_models import clone_batch, make_batch


class SceneAttentionBehaviorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(755)
        self.model = build_model("scene_attention", hidden=8).eval()

    def test_scene_model_has_attention_and_no_recurrent_neural_cells(self):
        self.assertFalse(any(isinstance(module, (nn.GRU, nn.GRUCell, nn.LSTM, nn.LSTMCell, nn.RNN, nn.RNNCell)) for module in self.model.modules()))
        self.assertTrue(any(isinstance(module, nn.TransformerEncoderLayer) for module in self.model.modules()))
        self.assertTrue(any(isinstance(module, nn.MultiheadAttention) for module in self.model.modules()))

    def test_future_decoder_dimensions_match_gru_comparator(self):
        comparator = build_model("learned_gru", hidden=8)
        self.assertEqual(self.model.future_decoder[0].weight.shape, comparator.future_decoder[0].weight.shape)
        self.assertEqual(self.model.future_decoder[-1].weight.shape, comparator.future_decoder[-1].weight.shape)
        self.assertEqual(self.model.mode_classifier.weight.shape, comparator.mode_classifier.weight.shape)

    def test_future_neighbor_values_and_validity_cannot_change_earlier_gap(self):
        original = make_batch()
        changed = clone_batch(original)
        changed["neighbors"][:, 36:, :, :4] += 800
        changed["neighbors_valid"][:, 36:] = ~changed["neighbors_valid"][:, 36:]
        with torch.no_grad():
            left, right = self.model(original), self.model(changed)
        torch.testing.assert_close(left["reconstruction"][:, :5], right["reconstruction"][:, :5], rtol=0, atol=0)
        torch.testing.assert_close(left["attention"][:, :36], right["attention"][:, :36], rtol=0, atol=0)
        torch.testing.assert_close(left["neighbor_attention_mass"][:, :36], right["neighbor_attention_mass"][:, :36], rtol=0, atol=0)

    def test_labels_and_hidden_target_states_do_not_enter_predictions(self):
        original = make_batch()
        changed = clone_batch(original)
        changed["target"][~changed["target_valid"]] = 12345
        changed["future"] += 7000
        changed["reconstruction"] -= 9000
        with torch.no_grad():
            left, right = self.model(original), self.model(changed)
        for field in left:
            torch.testing.assert_close(left[field], right[field], rtol=0, atol=0)

    def test_neighbor_order_is_irrelevant(self):
        original = make_batch()
        changed = clone_batch(original)
        order = torch.tensor([2, 0, 1])
        changed["neighbors"] = changed["neighbors"][:, :, order]
        changed["neighbors_valid"] = changed["neighbors_valid"][:, :, order]
        with torch.no_grad():
            left, right = self.model(original), self.model(changed)
        torch.testing.assert_close(left["trajectories"], right["trajectories"], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(left["reconstruction"], right["reconstruction"], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(left["attention"][:, :, order], right["attention"], rtol=1e-5, atol=1e-5)

    def test_unavailable_agent_and_map_values_do_not_change_outputs(self):
        original = make_batch()
        original["neighbors_valid"][:, :, 1] = False
        original["map_valid"][:, 2:] = False
        changed = clone_batch(original)
        changed["neighbors"][~changed["neighbors_valid"]] = 12345
        changed["maps"][~changed["map_valid"]] = 12345
        with torch.no_grad():
            left, right = self.model(original), self.model(changed)
        for field in left:
            torch.testing.assert_close(left[field], right[field], rtol=0, atol=0)

    def test_empty_modalities_are_finite_and_neighbor_weights_are_zero(self):
        for count in (0, 3):
            with self.subTest(count=count), torch.no_grad():
                batch = make_batch(count=count)
                batch["neighbors_valid"].zero_()
                batch["map_valid"].zero_()
                result = self.model(batch)
                self.assertEqual(result["trajectories"].shape, (1, 6, 30, 2))
                self.assertTrue(all(torch.isfinite(value).all() for value in result.values()))
                self.assertTrue((result["attention"] == 0).all())
                self.assertTrue((result["neighbor_attention_mass"] == 0).all())

    def test_conditional_neighbor_weights_and_total_mass_are_distinct(self):
        with torch.no_grad():
            result = self.model(make_batch())
        # Reconstruction starts at31 for the1s gap. Earlier array slots are zero
        # by contract; cutoff30 is also retained for inspection.
        conditional = result["attention"][:, 30:].sum(-1)
        torch.testing.assert_close(conditional, torch.ones_like(conditional))
        mass = result["neighbor_attention_mass"][:, 30:]
        self.assertTrue(((mass > 0) & (mass < 1)).all())

    def test_irregular_time_physical_backbone_and_backward(self):
        with torch.no_grad():
            self.model.acceleration[-1].weight.zero_()
            self.model.acceleration[-1].bias.zero_()
            self.model.future_decoder[-1].weight.zero_()
            self.model.future_decoder[-1].bias.zero_()
        batch = make_batch()
        result = self.model(batch)
        torch.testing.assert_close(result["reconstruction"][:, :10], batch["reconstruction"][:, :10], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(result["trajectories"][:, 0], batch["future"], rtol=1e-5, atol=1e-5)
        for gap in (0, 20):
            with self.subTest(gap=gap):
                self.model.zero_grad(set_to_none=True)
                batch = make_batch(gap=gap)
                loss, _ = training_loss(self.model(batch), batch)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertTrue(all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in self.model.parameters()))


if __name__ == "__main__":
    unittest.main()
