"""Causal, compact motion models for controlled neighbor-weighting experiments.

All positions are in meters and velocities in meters/second in the target's
last-observed local frame. Ground-truth reconstruction/future arrays are never
read by a model. The Transformer comparator changes the history encoder only;
it is a compact hybrid, not a reproduction of AgentFormer or Scene Informer.
"""
from __future__ import annotations

import torch
from torch import nn

MODEL_NAMES = ("cv", "ca", "target_gru", "target_map_gru", "equal_gru", "distance_gru", "learned_gru", "transformer", "scene_attention", "tcn_scene", "graph_attention", "latent_attention", "conditional_vae", "trajectory_diffusion")


def _last_observation(batch):
    valid = batch["target_valid"].bool()
    times = torch.arange(valid.shape[1], device=valid.device)[None]
    last = times.masked_fill(~valid, -1).max(1).values
    if (last < 0).any():
        raise ValueError("Every target needs an observed history.")
    state = batch["target"][torch.arange(len(last), device=last.device), last]
    return last, state


def _times(batch):
    if "relative_times" in batch:
        return batch["relative_times"].to(batch["target"].dtype)
    return torch.arange(71, device=batch["target"].device, dtype=batch["target"].dtype)[None].expand(len(batch["target"]), -1) * .1


def _kinematic(batch, acceleration=None):
    last, state = _last_observation(batch)
    device, dtype = state.device, state.dtype
    times = _times(batch)
    anchor_time = times.gather(1, last[:, None])
    gap_index = (last[:, None] + torch.arange(1, 21, device=device)[None]).clamp_max(70)
    gt = times.gather(1, gap_index) - anchor_time
    ft = times[:, 41:71] - anchor_time
    if acceleration is None:
        acceleration = state.new_zeros(len(last), 2)
    reconstruction = state[:, None, :2] + state[:, None, 2:4] * gt[..., None] + .5 * acceleration[:, None] * gt[..., None].square()
    trajectories = state[:, None, :2] + state[:, None, 2:4] * ft[..., None] + .5 * acceleration[:, None] * ft[..., None].square()
    return {"reconstruction": reconstruction, "trajectories": trajectories[:, None],
            "logits": torch.zeros(len(last), 1, device=device, dtype=dtype),
            "attention": torch.zeros(len(last), 41, batch["neighbors"].shape[2], device=device)}


def constant_velocity(batch):
    """A single deterministic path, with the same observation cutoff as all models."""
    return _kinematic(batch)


def constant_acceleration(batch):
    """Unclipped velocity/time least-squares slope over final five observed states."""
    last, _ = _last_observation(batch)
    indexes = last[:, None] - torch.arange(4, -1, -1, device=last.device)[None]
    times = _times(batch).gather(1, indexes)
    velocities = batch["target"].gather(1, indexes[..., None].expand(-1, -1, 6))[..., 2:4]
    centered_times = times - times.mean(1, keepdim=True)
    centered_velocity = velocities - velocities.mean(1, keepdim=True)
    acceleration = (centered_times[..., None] * centered_velocity).sum(1) / centered_times.square().sum(1, keepdim=True).clamp_min(1e-8)
    return _kinematic(batch, acceleration)


class MotionModel(nn.Module):
    def __init__(self, name="learned_gru", hidden=48, modes=6):
        super().__init__()
        if name not in MODEL_NAMES or name in ("cv", "ca"):
            raise ValueError(f"Unknown trainable model: {name}")
        if hidden % 4:
            raise ValueError("hidden must be divisible by four")
        self.name, self.hidden, self.modes = name, hidden, modes
        self.use_neighbors = name not in ("target_gru", "target_map_gru")
        self.rule = "learned" if name in ("learned_gru", "transformer") else name.split("_")[0]
        self.target_cell = nn.GRUCell(6 + hidden * 2, hidden)
        self.neighbor_cell = nn.GRUCell(6, hidden)
        self.map_encoder = nn.Sequential(nn.Linear(4, hidden), nn.Tanh(), nn.Linear(hidden, hidden))
        self.neighbor_value = nn.Linear(hidden + 4, hidden)
        self.attention_score = nn.Sequential(nn.Linear(hidden * 2 + 4, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.acceleration = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.Tanh(), nn.Linear(hidden, 2))
        self.future_decoder = nn.Sequential(nn.Linear(hidden * 3 + 4, hidden * 2), nn.Tanh(), nn.Linear(hidden * 2, modes * 30 * 2))
        self.mode_classifier = nn.Linear(hidden * 3 + 4, modes)
        if name == "transformer":
            self.history_projection = nn.Linear(6, hidden)
            self.time_embedding = nn.Parameter(torch.randn(41, hidden) * .02)
            layer = nn.TransformerEncoderLayer(hidden, 4, hidden * 2, dropout=0.0, batch_first=True, norm_first=True)
            self.history_transformer = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
            self.history_fusion = nn.Linear(hidden * 3, hidden)
        # Begin close to a useful physical extrapolator; do not use truth to roll out.
        nn.init.normal_(self.acceleration[-1].weight, std=.01)
        nn.init.zeros_(self.acceleration[-1].bias)
        nn.init.normal_(self.future_decoder[-1].weight, std=.01)
        nn.init.zeros_(self.future_decoder[-1].bias)

    def _context(self, hidden, neighbor_hidden, neighbors, valid, position, velocity):
        relative = torch.cat((neighbors[..., :2] - position[:, None], neighbors[..., 2:4] - velocity[:, None]), -1)
        if not self.use_neighbors or neighbors.shape[1] == 0:
            return torch.zeros_like(hidden), torch.zeros_like(valid, dtype=hidden.dtype)
        if self.rule == "equal":
            weight = valid.to(hidden.dtype)
        elif self.rule == "distance":
            weight = valid.to(hidden.dtype) / (1 + relative[..., :2].norm(dim=-1))
        else:
            query = hidden[:, None].expand_as(neighbor_hidden)
            score = self.attention_score(torch.cat((query, neighbor_hidden, relative), -1)).squeeze(-1)
            # A masked softmax followed by renormalization handles zero valid agents.
            weight = torch.softmax(score.masked_fill(~valid, -1e4), -1) * valid.to(hidden.dtype)
        weight = weight / weight.sum(-1, keepdim=True).clamp_min(1e-8)
        value = torch.tanh(self.neighbor_value(torch.cat((neighbor_hidden, relative), -1)))
        return (value * weight[..., None]).sum(1), weight

    def forward(self, batch):
        target, target_valid = batch["target"], batch["target_valid"].bool()
        neighbors, neighbor_valid = batch["neighbors"], batch["neighbors_valid"].bool()
        batch_size, steps, count, _ = neighbors.shape
        if steps != 41 or target.shape[1] != 41:
            raise ValueError("The frozen protocol expects 41 input time slots.")
        last, initial = _last_observation(batch)
        hidden = target.new_zeros(batch_size, self.hidden)
        neighbor_hidden = target.new_zeros(batch_size, count, self.hidden)
        position, velocity = initial[:, :2], initial[:, 2:4]
        heading = initial[:, 4:6]
        map_values = self.map_encoder(batch["maps"])
        map_valid = batch["map_valid"].to(target.dtype)
        map_context = (map_values * map_valid[..., None]).sum(1) / map_valid.sum(1, keepdim=True).clamp_min(1)
        if self.name == "target_gru":
            map_context = torch.zeros_like(map_context)
        reconstruction = target.new_zeros(batch_size, 20, 2)
        attention = []
        history = None
        if self.name == "transformer":
            encoded = self.history_projection(target * target_valid[..., None]) + self.time_embedding[None]
            padding = ~target_valid.clone()
            padding[:, 0] = False  # zero sentinel avoids all-masked early causal rows
            causal = torch.ones(steps, steps, device=target.device, dtype=torch.bool).triu(1)
            history = self.history_transformer(encoded, mask=causal, src_key_padding_mask=padding)
        context = torch.zeros_like(hidden)
        arange = torch.arange(batch_size, device=target.device)
        first = last - 20
        times = _times(batch)
        for t in range(steps):
            nvalid = neighbor_valid[:, t]
            neighbor_input = neighbors[:, t] * nvalid[..., None]
            if count:
                candidate = self.neighbor_cell(neighbor_input.reshape(-1, 6), neighbor_hidden.reshape(-1, self.hidden)).reshape(batch_size, count, self.hidden)
                neighbor_hidden = torch.where(nvalid[..., None], candidate, neighbor_hidden)
            observed = target_valid[:, t]
            position = torch.where(observed[:, None], target[:, t, :2], position)
            velocity = torch.where(observed[:, None], target[:, t, 2:4], velocity)
            heading = torch.where(observed[:, None], target[:, t, 4:6], heading)
            context, weight = self._context(hidden, neighbor_hidden, neighbors[:, t], nvalid, position, velocity)
            active = (t >= first) & (t <= last)
            state = torch.cat((position, velocity, heading), -1)
            updated = self.target_cell(torch.cat((state, context, map_context), -1), hidden)
            if history is not None:
                updated = torch.tanh(self.history_fusion(torch.cat((history[:, t], context, map_context), -1)))
            hidden = torch.where(active[:, None], updated, hidden)
            in_gap = t > last
            # Dynamic attention is recomputed using the previous estimated target
            # state and only the neighbors valid at this time step.
            acceleration = self.acceleration(torch.cat((hidden, context, map_context), -1))
            dt = (times[:, t] - times[:, max(0, t-1)])[:, None]
            next_position = position + velocity * dt + acceleration * .5 * dt.square()
            next_velocity = velocity + acceleration * dt
            position = torch.where(in_gap[:, None], next_position, position)
            velocity = torch.where(in_gap[:, None], next_velocity, velocity)
            predicted_state = torch.cat((position, velocity, heading), -1)
            rollout_hidden = self.target_cell(torch.cat((predicted_state, context, map_context), -1), hidden)
            hidden = torch.where(in_gap[:, None], rollout_hidden, hidden)
            index = (t - last - 1).clamp(0, 19)
            old = reconstruction[arange, index]
            reconstruction = reconstruction.scatter(1, index[:, None, None].expand(-1, 1, 2), torch.where(in_gap[:, None], position, old)[:, None])
            attention.append(weight)
        decoder_input = torch.cat((hidden, context, map_context, position, velocity), -1)
        residual = self.future_decoder(decoder_input).reshape(batch_size, self.modes, 30, 2)
        future_time = times[:, 41:71] - times[:, 40:41]
        trajectories = position[:, None, None] + velocity[:, None, None] * future_time[:, None, :, None] + residual * future_time[:, None, :, None]
        return {"reconstruction": reconstruction, "trajectories": trajectories,
                "logits": self.mode_classifier(decoder_input), "attention": torch.stack(attention, 1)}


def build_model(name, hidden=48, modes=6):
    if name in ("conditional_vae", "trajectory_diffusion"):
        from .generative import ConditionalVAE, TrajectoryDiffusion
        cls = ConditionalVAE if name == "conditional_vae" else TrajectoryDiffusion
        return cls(hidden=hidden, modes=modes)
    if name in ("tcn_scene", "graph_attention", "latent_attention"):
        from .advanced import build_advanced_model
        return build_advanced_model(name, hidden=hidden, modes=modes)
    if name == "scene_attention":
        from .attention import SceneAttention
        return SceneAttention(hidden=hidden, modes=modes)
    return MotionModel(name, hidden, modes)


def training_loss(output, batch):
    """Winner-take-all future regression + mode CE + causal gap reconstruction."""
    errors = (output["trajectories"] - batch["future"][:, None]).square().sum(-1).mean(-1)
    winner = errors.detach().argmin(1)
    regression = errors.gather(1, winner[:, None]).mean()
    classification = nn.functional.cross_entropy(output["logits"], winner)
    gap_errors = (output["reconstruction"] - batch["reconstruction"]).square().sum(-1)
    gap_mask = batch["reconstruction_valid"].to(gap_errors.dtype)
    reconstruction = (gap_errors * gap_mask).sum() / gap_mask.sum().clamp_min(1)
    total = regression + .1 * classification + reconstruction
    return total, {"future_mse": regression.detach(), "mode_ce": classification.detach(), "gap_mse": reconstruction.detach()}
