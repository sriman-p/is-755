"""Three compact, distinct encoders for causal missing-observation forecasting.

``tcn_scene`` uses a depthwise-separable dilated causal temporal convolutional
network for each agent, followed by target-query social/map attention.
``graph_attention`` uses two layers of directed, relative-state multihead graph
message passing over the target and currently observed neighbors.
``latent_attention`` compresses causal agent summaries and static map tokens
through eight learned latent queries, a latent self-attention block, and a
target-query readout (a compact Perceiver-style bottleneck).

All are small research comparators, not reproductions of published autonomous-
driving systems. Temporal pooling in the graph/latent models is prefix attention
pooling, not temporal Transformer self-attention. Shared rollout and output-head
dimensions make the task comparable; encoder parameter counts are not matched.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .models import _last_observation, _times


class PrefixAttentionPool(nn.Module):
    """Pointwise state/time tokens, normalized over their observed prefixes only."""

    def __init__(self, hidden):
        super().__init__()
        self.tokens = nn.Sequential(nn.Linear(8, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
        self.score = nn.Linear(hidden, 1)

    def forward(self, states, valid, times):
        time_feature = times[:, :, None, None].expand(*states.shape[:-1], 1)
        validity = valid[..., None].to(states.dtype)
        features = torch.cat((states * validity, time_feature * validity, validity), -1)
        tokens = self.tokens(features)
        # A global softmax/max here would leak future tokens through its
        # normalizer. Bounded pointwise scores make prefix sums stable instead.
        weights = torch.exp(5 * torch.tanh(self.score(tokens).squeeze(-1) / 5)) * valid.to(tokens.dtype)
        return (tokens * weights[..., None]).cumsum(1) / weights.cumsum(1).clamp_min(1e-8)[..., None]


class CausalTemporalBlock(nn.Module):
    """Depthwise causal temporal convolution plus pointwise channel mixing.

    LayerNorm acts on channels independently at each time, never across time.
    This matters: normalization over a whole sequence would leak future states.
    """

    def __init__(self, hidden, dilation):
        super().__init__()
        self.dilation = dilation
        self.padding = 2 * dilation
        self.temporal = nn.Conv1d(hidden, hidden, 3, dilation=dilation, groups=hidden)
        self.channels = nn.Conv1d(hidden, hidden, 1)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, inputs):
        # Explicit three-tap depthwise FIR is mathematically the same Conv1d
        # cross-correlation. It avoids an unusually slow grouped-convolution
        # CPU kernel on the local ARM runtime; all convolution parameters and
        # their gradients are retained. The channel projection is a 1x1 conv.
        padded = F.pad(inputs, (self.padding, 0))
        temporal = self.temporal.bias[None, :, None]
        for tap in range(3):
            start = tap * self.dilation
            temporal = temporal + padded[:, :, start:start+inputs.shape[-1]] * self.temporal.weight[None, :, 0, tap, None]
        update = F.linear(F.silu(temporal).transpose(1, 2), self.channels.weight[:, :, 0], self.channels.bias)
        return self.norm(inputs.transpose(1, 2) + F.silu(update)).transpose(1, 2)


class CausalTemporalConvolution(nn.Module):
    """Four causal dilations 1/2/4/8; a 31-state receptive field covers history."""

    def __init__(self, hidden):
        super().__init__()
        self.input_projection = nn.Linear(8, hidden)
        self.blocks = nn.Sequential(*(CausalTemporalBlock(hidden, dilation) for dilation in (1, 2, 4, 8)))

    def forward(self, states, valid, times):
        batch, steps, agents, _ = states.shape
        if agents == 0:
            return states.new_zeros(batch, steps, 0, self.input_projection.out_features)
        time_feature = times[:, :, None, None].expand(batch, steps, agents, 1)
        validity = valid[..., None].to(states.dtype)
        features = torch.cat((states * validity, time_feature * validity, validity), -1)
        encoded = self.input_projection(features).permute(0, 2, 3, 1).reshape(batch * agents, -1, steps)
        encoded = self.blocks(encoded)
        return encoded.reshape(batch, agents, -1, steps).permute(0, 3, 1, 2)


class AdvancedForecaster(nn.Module):
    """Shared causal physical rollout and dimension-matched six-mode heads."""

    def __init__(self, name, hidden=48, modes=6):
        super().__init__()
        if hidden % 4:
            raise ValueError("hidden must be divisible by four")
        self.name, self.hidden, self.modes = name, hidden, modes
        self.agent_encoder = PrefixAttentionPool(hidden)
        self.map_encoder = nn.Sequential(nn.Linear(4, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
        self.query_state = nn.Sequential(nn.Linear(5, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.acceleration = nn.Sequential(nn.Linear(hidden + 5, hidden), nn.SiLU(), nn.Linear(hidden, 2))
        self.future_decoder = nn.Sequential(nn.Linear(hidden * 3 + 4, hidden * 2), nn.SiLU(), nn.Linear(hidden * 2, modes * 30 * 2))
        self.mode_classifier = nn.Linear(hidden * 3 + 4, modes)
        nn.init.normal_(self.acceleration[-1].weight, std=.01)
        nn.init.zeros_(self.acceleration[-1].bias)
        nn.init.normal_(self.future_decoder[-1].weight, std=.01)
        nn.init.zeros_(self.future_decoder[-1].bias)

    @staticmethod
    def conditional_weights(raw_neighbors, valid):
        raw = raw_neighbors * valid.to(raw_neighbors.dtype)
        mass = raw.sum(-1)
        return raw / mass[:, None].clamp_min(1e-8), mass

    def scene_context(self, target_history, neighbor_history, neighbor_state,
                      neighbor_valid, map_tokens, map_valid, map_context, state):
        raise NotImplementedError

    def forward(self, batch):
        target, target_valid = batch["target"], batch["target_valid"].bool()
        neighbors, neighbor_valid = batch["neighbors"], batch["neighbors_valid"].bool()
        batch_size, steps, count, _ = neighbors.shape
        if steps != 41 or target.shape[1] != 41:
            raise ValueError("The frozen protocol expects 41 input time slots.")
        last, anchor = _last_observation(batch)
        times = _times(batch)
        relative_times = times - times.gather(1, last[:, None])
        # Per-agent temporal encoding never mixes agents or sees a future state.
        all_states = torch.cat((target[:, :, None], neighbors), 2)
        all_valid = torch.cat((target_valid[:, :, None], neighbor_valid), 2)
        agent_prefix = self.agent_encoder(all_states, all_valid, relative_times[:, :41])
        arange = torch.arange(batch_size, device=target.device)
        target_history = agent_prefix[arange, last, 0]
        neighbor_prefix = agent_prefix[:, :, 1:]
        map_valid = batch["map_valid"].bool()
        maps = self.map_encoder(batch["maps"] * map_valid[..., None])
        map_weights = map_valid.to(target.dtype)
        map_context = (maps * map_weights[..., None]).sum(1) / map_weights.sum(1, keepdim=True).clamp_min(1)
        position, velocity = anchor[:, :2], anchor[:, 2:4]
        reconstruction = target.new_zeros(batch_size, 20, 2)
        attention = target.new_zeros(batch_size, 41, count)
        attention_mass = target.new_zeros(batch_size, 41)
        context = target_history
        for t in range(21, 41):
            in_gap = t > last
            state = torch.cat((position, velocity, relative_times[:, t:t+1]), -1)
            # Current neighbor states are used only if currently available. A
            # cached prefix alone never resurrects an absent neighbor token.
            neighbor_state = neighbors[:, t, :, :4] * neighbor_valid[:, t, :, None]
            context, weights, mass = self.scene_context(
                target_history, neighbor_prefix[:, t], neighbor_state,
                neighbor_valid[:, t], maps, map_valid, map_context, state)
            acceleration = self.acceleration(torch.cat((context, state), -1))
            dt = (times[:, t] - times[:, t-1])[:, None]
            candidate_position = position + velocity * dt + acceleration * .5 * dt.square()
            candidate_velocity = velocity + acceleration * dt
            position = torch.where(in_gap[:, None], candidate_position, position)
            velocity = torch.where(in_gap[:, None], candidate_velocity, velocity)
            index = (t - last - 1).clamp(0, 19)
            previous = reconstruction[arange, index]
            reconstruction = reconstruction.scatter(1, index[:, None, None].expand(-1, 1, 2),
                torch.where(in_gap[:, None], position, previous)[:, None])
            keep_attention = in_gap | (t == last)
            attention[:, t] = weights * keep_attention[:, None]
            attention_mass[:, t] = mass * keep_attention
        decoder_input = torch.cat((context, target_history, map_context, position, velocity), -1)
        residual = self.future_decoder(decoder_input).reshape(batch_size, self.modes, 30, 2)
        future_time = times[:, 41:71] - times[:, 40:41]
        trajectories = (position[:, None, None] + velocity[:, None, None] * future_time[:, None, :, None]
                        + residual * future_time[:, None, :, None])
        return {"reconstruction": reconstruction, "trajectories": trajectories,
                "logits": self.mode_classifier(decoder_input), "attention": attention,
                "neighbor_attention_mass": attention_mass}


class TemporalConvolutionScene(AdvancedForecaster):
    """Dilated TCN temporal features and direct target-query scene attention."""

    attention_semantics = "Target-query multihead attention on causal neighbor tokens; normalized conditionally among neighbors."

    def __init__(self, hidden=48, modes=6):
        super().__init__("tcn_scene", hidden, modes)
        self.agent_encoder = CausalTemporalConvolution(hidden)
        self.relative_neighbor = nn.Linear(4, hidden)
        self.token_types = nn.Parameter(torch.randn(3, hidden) * .02)
        self.social_attention = nn.MultiheadAttention(hidden, 4, dropout=0., batch_first=True)
        self.attention_norm = nn.LayerNorm(hidden)
        self.feedforward = nn.Sequential(nn.Linear(hidden, hidden * 2), nn.GELU(), nn.Linear(hidden * 2, hidden))
        self.output_norm = nn.LayerNorm(hidden)

    def scene_context(self, target_history, neighbor_history, neighbor_state,
                      neighbor_valid, map_tokens, map_valid, map_context, state):
        count = neighbor_history.shape[1]
        query = target_history + self.query_state(state)
        relative = neighbor_state - state[:, None, :4]
        scene = torch.cat((target_history[:, None] + self.token_types[0],
                           neighbor_history + self.relative_neighbor(relative) + self.token_types[1],
                           map_tokens + self.token_types[2]), 1)
        available = torch.cat((torch.ones(len(query), 1, dtype=torch.bool, device=query.device), neighbor_valid, map_valid), 1)
        context, raw = self.social_attention(query[:, None], scene, scene, key_padding_mask=~available,
                                             need_weights=True, average_attn_weights=True)
        context = self.attention_norm(query + context[:, 0])
        context = self.output_norm(context + self.feedforward(context))
        weights, mass = self.conditional_weights(raw[:, 0, 1:1+count], neighbor_valid)
        return context, weights, mass


class RelativeGraphAttentionLayer(nn.Module):
    """Directed multihead messages with learned position/velocity edge features."""

    def __init__(self, hidden, heads=4):
        super().__init__()
        self.heads, self.width = heads, hidden // heads
        self.q = nn.Linear(hidden, hidden)
        self.k = nn.Linear(hidden, hidden)
        self.v = nn.Linear(hidden, hidden)
        self.edge_bias = nn.Sequential(nn.Linear(4, hidden), nn.LeakyReLU(.2), nn.Linear(hidden, heads))
        self.edge_value = nn.Linear(4, hidden)
        self.output = nn.Linear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.feedforward = nn.Sequential(nn.Linear(hidden, hidden * 2), nn.GELU(), nn.Linear(hidden * 2, hidden))
        self.output_norm = nn.LayerNorm(hidden)

    def forward(self, nodes, states, valid):
        batch, count, hidden = nodes.shape
        def heads(projection):
            return projection(nodes).reshape(batch, count, self.heads, self.width).transpose(1, 2)
        queries, keys, values = heads(self.q), heads(self.k), heads(self.v)
        relative = states[:, None, :, :] - states[:, :, None, :]
        scores = torch.matmul(queries, keys.transpose(-2, -1)) / math.sqrt(self.width)
        scores = scores + self.edge_bias(relative).permute(0, 3, 1, 2)
        # Every graph has its target node, so this masked softmax cannot have an
        # empty source row. Invalid query nodes are zeroed before the next layer.
        scores = scores.masked_fill(~valid[:, None, None], -1e4)
        weights = torch.softmax(scores, -1) * valid[:, None, None].to(scores.dtype)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        edge_values = self.edge_value(relative).reshape(batch, count, count, self.heads, self.width).permute(0, 3, 1, 2, 4)
        messages = torch.matmul(weights, values) + (weights[..., None] * edge_values).sum(-2)
        messages = messages.transpose(1, 2).reshape(batch, count, hidden)
        updated = self.norm(nodes + self.output(messages))
        updated = self.output_norm(updated + self.feedforward(updated))
        return updated * valid[..., None], weights


class GraphInteractionForecaster(AdvancedForecaster):
    """Two-hop learned graph interactions on causal per-agent history summaries."""

    attention_semantics = "Last graph layer target-to-neighbor source weights averaged over heads; earlier graph messages also mix evidence."

    def __init__(self, hidden=48, modes=6):
        super().__init__("graph_attention", hidden, modes)
        self.current_state = nn.Linear(4, hidden)
        self.graph_layers = nn.ModuleList([RelativeGraphAttentionLayer(hidden), RelativeGraphAttentionLayer(hidden)])
        self.map_fusion = nn.Linear(hidden, hidden, bias=False)
        self.final_norm = nn.LayerNorm(hidden)

    def scene_context(self, target_history, neighbor_history, neighbor_state,
                      neighbor_valid, map_tokens, map_valid, map_context, state):
        current_states = torch.cat((state[:, None, :4], neighbor_state), 1)
        target_node = target_history + self.query_state(state)
        nodes = torch.cat((target_node[:, None], neighbor_history), 1) + self.current_state(current_states)
        valid = torch.cat((torch.ones(len(state), 1, dtype=torch.bool, device=state.device), neighbor_valid), 1)
        nodes = nodes * valid[..., None]
        raw = None
        for layer in self.graph_layers:
            nodes, raw = layer(nodes, current_states, valid)
        context = self.final_norm(nodes[:, 0] + self.map_fusion(map_context))
        weights, mass = self.conditional_weights(raw[:, :, 0, 1:].mean(1), neighbor_valid)
        return context, weights, mass


class LatentBottleneckForecaster(AdvancedForecaster):
    """Eight learned latent queries compress causal agent/map inputs before readout."""

    attention_semantics = "Input-compression cross-attention averaged over eight latent queries, normalized among neighbors; not a causal attribution of the final readout."

    def __init__(self, hidden=48, modes=6, latents=8):
        super().__init__("latent_attention", hidden, modes)
        self.latent_queries = nn.Parameter(torch.randn(latents, hidden) * .02)
        self.token_types = nn.Parameter(torch.randn(3, hidden) * .02)
        self.relative_neighbor = nn.Linear(4, hidden)
        self.input_cross_attention = nn.MultiheadAttention(hidden, 4, dropout=0., batch_first=True)
        self.latent_norm = nn.LayerNorm(hidden)
        layer = nn.TransformerEncoderLayer(hidden, 4, hidden * 2, dropout=0., batch_first=True, norm_first=True)
        self.latent_encoder = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.output_cross_attention = nn.MultiheadAttention(hidden, 4, dropout=0., batch_first=True)
        self.output_norm = nn.LayerNorm(hidden)

    def scene_context(self, target_history, neighbor_history, neighbor_state,
                      neighbor_valid, map_tokens, map_valid, map_context, state):
        batch, count, _ = neighbor_history.shape
        query = target_history + self.query_state(state)
        relative = neighbor_state - state[:, None, :4]
        inputs = torch.cat((target_history[:, None] + self.token_types[0],
                            neighbor_history + self.relative_neighbor(relative) + self.token_types[1],
                            map_tokens + self.token_types[2]), 1)
        available = torch.cat((torch.ones(batch, 1, dtype=torch.bool, device=state.device), neighbor_valid, map_valid), 1)
        latent_queries = self.latent_queries[None].expand(batch, -1, -1)
        compressed, raw = self.input_cross_attention(latent_queries, inputs, inputs, key_padding_mask=~available,
                                                    need_weights=True, average_attn_weights=True)
        latents = self.latent_norm(latent_queries + compressed)
        latents = self.latent_encoder(latents)
        readout, _ = self.output_cross_attention(query[:, None], latents, latents, need_weights=False)
        context = self.output_norm(query + readout[:, 0])
        weights, mass = self.conditional_weights(raw[:, :, 1:1+count].mean(1), neighbor_valid)
        return context, weights, mass


ADVANCED_MODELS = {"tcn_scene": TemporalConvolutionScene,
                   "graph_attention": GraphInteractionForecaster,
                   "latent_attention": LatentBottleneckForecaster}


def build_advanced_model(name, hidden=48, modes=6):
    return ADVANCED_MODELS[name](hidden=hidden, modes=modes)
