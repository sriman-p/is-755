"""A compact GRU-free scene-attention research model.

Each state/time token is encoded independently. Learned temporal attention is
normalized over prefix sums only, so a neighbor token at a later time cannot
change an earlier prefix representation. At each missing target step a target
query attends scene-encoded observed history, currently available neighbor
prefixes, and static lane tokens. A learned acceleration updates a physical state; this
state, rather than a recurrent neural cell, connects successive missing steps.

This deliberately compact implementation is inspired by attention-based motion
forecasting. It is not a reproduction of Wayformer, AgentFormer, or Scene Informer.
"""
from __future__ import annotations

import torch
from torch import nn

from .models import _last_observation, _times


class SceneAttention(nn.Module):
    def __init__(self, hidden=48, modes=6):
        super().__init__()
        if hidden % 4:
            raise ValueError("hidden must be divisible by four")
        self.name, self.hidden, self.modes = "scene_attention", hidden, modes
        self.motion_tokens = nn.Sequential(nn.Linear(7, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
        self.temporal_score = nn.Linear(hidden, 1)
        self.map_tokens = nn.Sequential(nn.Linear(4, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
        self.relative_neighbor = nn.Sequential(nn.Linear(4, hidden), nn.Tanh())
        self.query_state = nn.Sequential(nn.Linear(5, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.token_types = nn.Parameter(torch.randn(3, hidden) * .02)
        scene_layer = nn.TransformerEncoderLayer(hidden, 4, hidden * 2, dropout=0., batch_first=True, norm_first=True)
        self.scene_encoder = nn.TransformerEncoder(scene_layer, 1, enable_nested_tensor=False)
        self.cross_attention = nn.MultiheadAttention(hidden, num_heads=4, dropout=0., batch_first=True)
        self.attention_norm = nn.LayerNorm(hidden)
        self.feedforward = nn.Sequential(nn.Linear(hidden, hidden * 2), nn.GELU(), nn.Linear(hidden * 2, hidden))
        self.output_norm = nn.LayerNorm(hidden)
        self.acceleration = nn.Sequential(nn.Linear(hidden + 5, hidden), nn.SiLU(), nn.Linear(hidden, 2))
        # Match the GRU family's decoder/head dimensions (3h+4 -> 2h -> K*30*2).
        # Encoder architecture and total parameter counts still differ.
        self.future_decoder = nn.Sequential(nn.Linear(hidden * 3 + 4, hidden * 2), nn.SiLU(), nn.Linear(hidden * 2, modes * 30 * 2))
        self.mode_classifier = nn.Linear(hidden * 3 + 4, modes)
        nn.init.normal_(self.acceleration[-1].weight, std=.01)
        nn.init.zeros_(self.acceleration[-1].bias)
        nn.init.normal_(self.future_decoder[-1].weight, std=.01)
        nn.init.zeros_(self.future_decoder[-1].bias)

    def _prefix_motion(self, states, valid, times):
        """Independent tokens and prefix-only normalizers, never a global softmax."""
        time_feature = times[:, :, None, None].expand(*states.shape[:-1], 1)
        encoded = self.motion_tokens(torch.cat((states * valid[..., None], time_feature), -1))
        # Bounding pointwise scores permits stable cumulative sums without a
        # future-dependent maximum, which would silently violate prefix causality.
        weights = torch.exp(5 * torch.tanh(self.temporal_score(encoded).squeeze(-1) / 5)) * valid.to(encoded.dtype)
        numerator = (encoded * weights[..., None]).cumsum(1)
        denominator = weights.cumsum(1).clamp_min(1e-8)
        return numerator / denominator[..., None]

    def _scene_query(self, target_history, neighbor_history, current_neighbors,
                     neighbor_valid, map_tokens, map_valid, position, velocity, age):
        batch_size, count, _ = neighbor_history.shape
        state = torch.cat((position, velocity, age), -1)
        query = self.query_state(state) + target_history
        relative = torch.cat((current_neighbors[..., :2] - position[:, None],
                              current_neighbors[..., 2:4] - velocity[:, None]), -1)
        neighbor_tokens = neighbor_history + self.relative_neighbor(relative) + self.token_types[1]
        scene = torch.cat((target_history[:, None] + self.token_types[0], neighbor_tokens,
                           map_tokens + self.token_types[2]), 1)
        available = torch.cat((torch.ones(batch_size, 1, dtype=torch.bool, device=position.device),
                               neighbor_valid, map_valid), 1)
        # Recomputed at each t from only prefix summaries and static map tokens.
        # A full41-time scene encoding here would leak later neighbor evidence.
        scene = self.scene_encoder(scene, src_key_padding_mask=~available)
        context, raw_weights = self.cross_attention(query[:, None], scene, scene,
                                                    key_padding_mask=~available,
                                                    need_weights=True, average_attn_weights=True)
        context = self.attention_norm(query + context[:, 0])
        context = self.output_norm(context + self.feedforward(context))
        # These refer to contextualized neighbor tokens, rather than causal
        # influence: scene self-attention has already mixed information across
        # target/neighbor/map tokens. Report both raw mass and conditional weights.
        neighbor_weights = raw_weights[:, 0, 1:1+count] * neighbor_valid.to(position.dtype)
        neighbor_mass = neighbor_weights.sum(-1)
        neighbor_weights = neighbor_weights / neighbor_weights.sum(-1, keepdim=True).clamp_min(1e-8)
        return context, neighbor_weights, neighbor_mass, state

    def forward(self, batch):
        target, target_valid = batch["target"], batch["target_valid"].bool()
        neighbors, neighbor_valid = batch["neighbors"], batch["neighbors_valid"].bool()
        batch_size, steps, count, _ = neighbors.shape
        if steps != 41 or target.shape[1] != 41:
            raise ValueError("The frozen protocol expects 41 input time slots.")
        last, anchor = _last_observation(batch)
        times = _times(batch)
        anchor_time = times.gather(1, last[:, None])
        relative_time = times - anchor_time
        target_prefix = self._prefix_motion(target[:, :, None], target_valid[:, :, None], relative_time[:, :41])
        target_history = target_prefix[torch.arange(batch_size, device=target.device), last, 0]
        neighbor_prefix = self._prefix_motion(neighbors, neighbor_valid, relative_time[:, :41])
        encoded_maps = self.map_tokens(batch["maps"] * batch["map_valid"][..., None])
        map_valid = batch["map_valid"].bool()
        map_weights = map_valid.to(target.dtype)
        map_context = (encoded_maps * map_weights[..., None]).sum(1) / map_weights.sum(1, keepdim=True).clamp_min(1)
        position, velocity = anchor[:, :2], anchor[:, 2:4]
        reconstruction = target.new_zeros(batch_size, 20, 2)
        attention = target.new_zeros(batch_size, 41, count)
        attention_mass = target.new_zeros(batch_size, 41)
        arange = torch.arange(batch_size, device=target.device)
        context = target_history
        # The longest missing segment starts at index 21. All target histories
        # have ended by the time their own first missing step is processed.
        for t in range(21, 41):
            in_gap = t > last
            age = relative_time[:, t:t+1]
            context, neighbor_weights, neighbor_mass, state = self._scene_query(
                target_history, neighbor_prefix[:, t], neighbors[:, t], neighbor_valid[:, t],
                encoded_maps, map_valid, position, velocity, age)
            acceleration = self.acceleration(torch.cat((context, state), -1))
            dt = (times[:, t] - times[:, t-1])[:, None]
            candidate_position = position + velocity * dt + acceleration * .5 * dt.square()
            candidate_velocity = velocity + acceleration * dt
            position = torch.where(in_gap[:, None], candidate_position, position)
            velocity = torch.where(in_gap[:, None], candidate_velocity, velocity)
            index = (t-last-1).clamp(0, 19)
            previous = reconstruction[arange, index]
            reconstruction = reconstruction.scatter(1, index[:, None, None].expand(-1, 1, 2),
                torch.where(in_gap[:, None], position, previous)[:, None])
            attention[:, t] = neighbor_weights * (in_gap | (t == last))[:, None]
            attention_mass[:, t] = neighbor_mass * (in_gap | (t == last))
        decoder_input = torch.cat((context, target_history, map_context, position, velocity), -1)
        residual = self.future_decoder(decoder_input).reshape(batch_size, self.modes, 30, 2)
        future_time = times[:, 41:71] - times[:, 40:41]
        trajectories = (position[:, None, None] + velocity[:, None, None] * future_time[:, None, :, None]
                        + residual * future_time[:, None, :, None])
        return {"reconstruction": reconstruction, "trajectories": trajectories,
                "logits": self.mode_classifier(decoder_input), "attention": attention,
                "neighbor_attention_mass": attention_mass,
                "decoder_context": decoder_input,
                "baseline_trajectory": position[:, None] + velocity[:, None] * future_time[..., None]}
