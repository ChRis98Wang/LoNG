"""Recurrent actor, asymmetric critics, privileged terrain reconstruction, and 2D Risk Field."""

import itertools
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.distributions import Independent, Normal
from torch.nn import functional as F


def mirror_action(x: Tensor) -> Tensor:
    """FL FR RL RR, each with outward-axis roll followed by two pitch joints."""
    legs = x.unflatten(-1, (2, 2, 3)).flip(-2)
    return torch.cat((-legs[..., :1], legs[..., 1:]), dim=-1).flatten(-3)


def mirror_obs(obs: dict[str, Tensor]) -> dict[str, Tensor]:
    """Reflect the entire actor history, including pseudovectors and gait clocks."""
    v, w, g, q, dq, wheel, last = obs["proprio"].split((3, 3, 3, 12, 12, 2, 12), -1)

    def polar(x):
        return torch.cat((x[..., :1], -x[..., 1:2], x[..., 2:]), -1)

    goal = obs["goal"]
    return {
        "proprio": torch.cat((polar(v), -polar(w), polar(g), mirror_action(q),
                              mirror_action(dq), wheel.flip(-1), mirror_action(last)), -1),
        "goal": torch.cat((polar(goal[..., :3]), goal[..., 3:4], -goal[..., 4:]), -1),
        "phase": obs["phase"].unflatten(-1, (2, 2, 2)).flip(-2).flatten(-3),
        "timing": obs["timing"],
        "grid": obs["grid"].flip(-1),
    }


class SRUCell(nn.Module):
    """Spatially enhanced recurrent unit from LoNG supplement, Eq. S2."""

    def __init__(self, inputs: int, hidden: int):
        super().__init__()
        self.gates = nn.Linear(inputs + hidden, 4 * hidden)
        self.transform = nn.Linear(inputs, hidden)
        self.residual = nn.Linear(inputs, hidden, bias=False)
        self.norm = nn.LayerNorm(hidden)

    def _step(self, x, state, transformed=None):
        h, c = state
        i, f, o, g = self.gates(torch.cat((x, h), -1)).chunk(4, -1)
        i, f = i.sigmoid(), f.sigmoid()
        keep = i * (1 - (1 - f).square()) + (1 - i) * f.square()
        retained, write = keep * c, 1 - keep
        if transformed is None:
            transformed = self.transform(x)
        c = retained + write * torch.tanh(transformed * g)
        h = o.sigmoid() * c.tanh()
        return h, c

    def forward(self, x, state):
        h, c = self._step(x, state)
        return self.norm(h) + self.residual(x), (h, c)

    def sequence(self, seq, state, done):
        """Only the gate and state update depend on the preceding control tick."""
        h, c = state.unbind(0)
        hidden = []
        for x, transformed, ended in zip(seq, self.transform(seq), done[..., None], strict=True):
            h, c = self._step(x, (h, c), transformed)
            # Retain this transition's output. Reset before consuming the next.
            hidden.append(h)
            h = h.masked_fill(ended, 0)
            c = c.masked_fill(ended, 0)
        features = self.norm(torch.stack(hidden)) + self.residual(seq)
        return features, torch.stack((h, c))


class GridEncoder(nn.Module):
    """x increases along the first grid axis, y along the second."""

    def __init__(self, channels, embedding):
        super().__init__()
        self.position = nn.Parameter(torch.zeros(1, 4, 40, 30))
        width = min(32, max(8, embedding // 8))
        self.mid_channels = 2 * width
        self.shallow = nn.Sequential(
            nn.Conv2d(channels + 4, width, 3, 2, 1), nn.ELU(),
            nn.Conv2d(width, self.mid_channels, 3, 2, 1), nn.ELU(),
        )
        self.deep = nn.Sequential(
            nn.Conv2d(self.mid_channels, 3 * width, 3, 2, 1), nn.ELU(),
            nn.Conv2d(3 * width, width, 1), nn.Flatten(),
            nn.Linear(width * 5 * 4, embedding), nn.LayerNorm(embedding),
        )
        self.skip = nn.Linear(channels * 40 * 30, embedding, bias=False)

    def forward(self, grid):
        x = torch.cat((grid, self.position.expand(len(grid), -1, -1, -1)), 1)
        mid = self.shallow(x)
        return self.deep(mid) + self.skip(grid.flatten(1)), mid


def head(widths):
    layers = []
    for n, m in itertools.pairwise(widths):
        layers.extend((nn.Linear(n, m), nn.ELU()))
    return nn.Sequential(*layers[:-1])


def unroll(cell, seq, state, done):
    """Reset after the transition tagged done. The next input belongs to a new episode."""
    h, c = state.unbind(0)
    features = []
    for x, ended in zip(seq, done):
        if isinstance(cell, nn.LSTMCell):
            h, c = cell(x, (h, c))
            y = h
        else:
            y, (h, c) = cell(x, (h, c))
        features.append(y)
        h = h.masked_fill(ended[:, None], 0)
        c = c.masked_fill(ended[:, None], 0)
    return torch.stack(features), torch.stack((h, c))


class Critic(nn.Module):
    def __init__(self, hidden, navigation):
        super().__init__()
        self.navigation = navigation
        emb = hidden // 2
        self.encoder = GridEncoder(3 if navigation else 1, emb)
        if navigation:
            self.wide = nn.Sequential(
                nn.Conv2d(1, 8, 3, 2, 1), nn.ELU(),
                nn.Conv2d(8, 16, 3, 2, 1), nn.ELU(), nn.Flatten(),
                nn.Linear(16 * 8 * 8, hidden // 4), nn.ELU(),
            )
        n = emb + 47 + 5 + 8 + 4 * 36 + (hidden // 4 + 1 if navigation else 4)
        self.cell = SRUCell(n, hidden) if navigation else nn.LSTMCell(n, hidden)
        self.value_head = head([hidden, hidden // 2, hidden // 4, hidden // 8, 1])

    def forward(self, obs, state, done):
        local = obs["terrain"]
        inputs = [obs.get("clean_proprio", obs["proprio"]), obs.get("clean_goal", obs["goal"]),
                  obs["phase"], obs["feet"].flatten(1)]
        if self.navigation:
            local = torch.cat((local, obs.get("clean_grid", obs["grid"])), 1)
            inputs.extend((self.wide(obs["wide"]), obs["remaining"]))
        else:
            inputs.append(obs["contact"])
        inputs.append(self.encoder(local)[0])
        seq = torch.cat(inputs, -1).unflatten(0, done.shape)
        if self.navigation and len(seq) > 1:
            y, state = self.cell.sequence(seq, state, done)
        else:
            y, state = unroll(self.cell, seq, state, done)
        return self.value_head(y), state


class Decoder(nn.Module):
    def __init__(self, hidden, channels):
        super().__init__()
        self.memory = nn.Linear(hidden, 27 * 20)
        self.shallow = nn.Conv2d(channels, 1, 1)

    def forward(self, y, mid):
        skip = F.interpolate(self.shallow(mid), (40, 30), mode="bilinear", align_corners=False)
        skip = skip[:, 0, :27, 5:25].unflatten(0, y.shape[:2])
        return self.memory(y).unflatten(-1, (27, 20)) + skip


class RiskFieldHead(nn.Module):
    """Predict point occupancy from actor features and sample detached foot coverage."""

    def __init__(self, hidden: int, channels: int, residual_scale: float = 0.15):
        super().__init__()
        self.frequency_hz = 1.65
        self.enabled = True
        self.legacy_pooling = False
        self.residual_scale = float(residual_scale)
        self.memory = nn.Linear(hidden, 27 * 20)
        self.shallow = nn.Conv2d(channels, 1, 1)
        self.residual = nn.Linear(12, 12)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        from .isaac.world import specification
        self.register_buffer("home",torch.tensor(specification()[1]),persistent=False)

    def foot_grid(self,proprio,phase):
        """Estimate near-term foot locations, with no simulator contact or future pose."""
        from .odometry import foot_centres, rotation
        up = -F.normalize(proprio[:,6:9],dim=-1)
        tilt = torch.stack((torch.atan2(up[:,1],up[:,2]),-up[:,0].clamp(-1,1).asin(),up[:,0]*0),1)
        rot = rotation(tilt)
        feet = foot_centres(proprio[:,9:21]+self.home) @ rot.transpose(1,2)
        sine,cosine = phase.reshape(-1,4,2).unbind(-1)
        cycle = (torch.atan2(sine,cosine)/(2*torch.pi)).remainder(1.)
        # Only extrapolate the last fraction of swing, for at most 120 ms.
        lead = ((1-cycle)/self.frequency_hz).clamp_max(.12)*(cycle>.60)
        velocity = (proprio[:,:3].unsqueeze(1) @ rot.transpose(1,2))
        x,y = (feet[:,:,:2]+velocity[:,:,:2]*lead[:,:,None]).unbind(-1)
        # 27x20 crop of the 5 cm grid. grid_sample takes column before row.
        return torch.stack(((y*20+9.5)/9.5-1,(x*20+7.5)/13-1),-1).unsqueeze(2)

    def predict_logits(self, y: Tensor, mid: Tensor) -> Tensor:
        skip = F.interpolate(self.shallow(mid), (40, 30), mode="bilinear", align_corners=False)
        skip = skip[:, 0, :27, 5:25].unflatten(0, y.shape[:2])
        return self.memory(y).unflatten(-1, (27, 20)) + skip

    def footprint_fields(self, prob: Tensor) -> tuple[Tensor, Tensor]:
        """Approximate occupied area fractions on the 5 cm grid, once per footprint.

        At each grid centre, the 22 mm front sphere projects entirely into
        its own cell. A level rear wheel spans ±70 mm along x and ±15 mm
        across y, overlapping three rows by 45, 50 and 45 mm. Fractional
        coverage stays informative in narrow gaps. It is not a contact test.
        """
        if self.legacy_pooling:
            return (F.max_pool2d(prob, (3, 3), stride=1, padding=(1, 1)),
                    F.max_pool2d(prob, (5, 3), stride=1, padding=(2, 1)))
        rows = F.pad(prob, (0, 0, 1, 1), mode="replicate")
        rear = (45 * (rows[..., :-2, :] + rows[..., 2:, :]) + 50 * prob) / 140
        return prob, rear

    def _sample(self, field: Tensor, grid: Tensor) -> Tensor:
        # Use a dimensionless two-cell contrast in [-1,1]. Previous models
        # used per-metre differences, then clamped the features at +/-2.
        padded = F.pad(field, (1, 1, 1, 1), mode="replicate")
        scale = 10.0 if self.legacy_pooling else 1.0
        gx = (padded[..., 2:, 1:-1] - padded[..., :-2, 1:-1]) * scale
        gy = (padded[..., 1:-1, 2:] - padded[..., 1:-1, :-2]) * scale
        features = torch.cat((field, gx, gy), dim=1)
        return F.grid_sample(
            features, grid, mode="bilinear", padding_mode="border", align_corners=True
        ).squeeze(-1).transpose(1, 2)

    def forward(self, y: Tensor, mid: Tensor, proprio: Tensor, phase: Tensor) -> tuple[Tensor, Tensor]:
        logits = self.predict_logits(y, mid)
        t_dim, b_dim = logits.shape[:2]
        n_flat = t_dim * b_dim
        prob = logits.detach().sigmoid().reshape(n_flat, 1, 27, 20)
        p_front, p_rear = self.footprint_fields(prob)
        grid = self.foot_grid(proprio, phase)
        samp_f = self._sample(p_front, grid[:, :2])
        samp_r = self._sample(p_rear, grid[:, 2:])
        feat12 = torch.cat((samp_f, samp_r), dim=1).reshape(t_dim, b_dim, 12)
        delta_action = self.residual_scale * self.residual(feat12.clamp(-2,2)).tanh()
        return logits, delta_action


class Output(NamedTuple):
    mean: Tensor
    dist: Independent
    value: Tensor
    state: Tensor


class LoNG(nn.Module):
    """State layout: actor, mirrored actor, stability and navigation (h,c pairs)."""

    def __init__(self, hidden: int = 512, initial_std: float = 1.0,
                 use_risk_field: bool = False, risk_residual_scale: float = 0.15):
        super().__init__()
        if hidden < 16 or initial_std <= 0:
            raise ValueError("hidden must be >=16 and initial_std must be positive")
        self.hidden = hidden
        self.encoder = GridEncoder(2, hidden // 2)
        self.cell = SRUCell(hidden // 2 + 47 + 5 + 8 + 2, hidden)
        self.policy_head = head([hidden, hidden, hidden // 2, hidden // 4, 12])
        nn.init.orthogonal_(self.policy_head[-1].weight, gain=0.02)
        nn.init.zeros_(self.policy_head[-1].bias)
        self.log_std = nn.Parameter(torch.full((12,), float(initial_std)).log())
        self.decoder = Decoder(hidden, self.encoder.mid_channels)
        self.risk_field = (
            RiskFieldHead(hidden, self.encoder.mid_channels, residual_scale=risk_residual_scale)
            if use_risk_field else None
        )
        self._seq_risk_logits: Tensor | None = None
        self.stability = Critic(hidden, navigation=False)
        self.navigation = Critic(hidden, navigation=True)

    def initial_state(self, num_envs: int):
        return self.log_std.new_zeros((8, num_envs, self.hidden))

    def _actor(self, obs, state, done, *, memory_only=False):
        emb, mid = self.encoder(obs["grid"])
        seq = torch.cat((obs["proprio"], obs["goal"], obs["phase"], obs["timing"], emb), -1)
        y, state = unroll(self.cell, seq.unflatten(0, done.shape), state, done)
        if memory_only:
            return state
        mean, risk_logits = self._action(y, mid, obs)
        return mean, state, y, mid, risk_logits

    def _action(self, y, mid, obs):
        mean = self.policy_head(y)
        risk_logits = None
        if self.risk_field is not None and self.risk_field.enabled:
            risk_logits, delta_action = self.risk_field(y, mid, obs["proprio"], obs["phase"])
            mean = mean + delta_action
        return mean, risk_logits

    def _paired_features(self, obs, state, done):
        """Share kernel launches, never memory, between both actor histories."""
        fields = ("proprio", "goal", "phase", "timing")
        mirror = mirror_obs(obs)
        emb, mid = self.encoder(torch.cat((obs["grid"], mirror["grid"])))
        # Encoder order [side,T,B]; unroll order [T,side*B]. Keep the main
        # shallow map contiguous for the auxiliary reconstruction decoder.
        small = torch.cat([torch.cat([o[k] for k in fields], -1) for o in (obs, mirror)])
        seq = torch.cat((small, emb), -1).unflatten(0, (2, *done.shape)).transpose(0, 1).flatten(1, 2)
        initial = torch.cat((state[:2], state[2:4]), 1)
        y, recurrent = self.cell.sequence(seq, initial, done.repeat(1, 2))
        return y.chunk(2, 1), mid.chunk(2), recurrent.chunk(2, 1), mirror

    def act(self, obs, state):
        """Deterministic deployment. Only the first two state rows are needed and returned."""
        done = state.new_zeros((1, state.size(1)), dtype=torch.bool)
        mean, new, _, _, _ = self._actor(obs, state[:2], done)
        return mean[0], new

    def _critics(self, obs, state, done):
        vs, ss = self.stability(obs, state[4:6], done)
        vn, sn = self.navigation(obs, state[6:8], done)
        return torch.cat((vs, vn), -1), torch.cat((ss, sn))

    def values(self, obs, state):
        done = state.new_zeros((1, state.size(1)), dtype=torch.bool)
        return self._critics(obs, state, done)[0][0]

    def _output(self, mean, values, state):
        dist = Independent(Normal(mean, self.log_std.clamp(-6, 2).exp(), validate_args=False), 1)
        return Output(mean, dist, values, state)

    def forward(self, obs, state):
        """Collect one transition. Caller masks state on reset after bootstrapping."""
        done = state.new_zeros((1, state.size(1)), dtype=torch.bool)
        if state.is_cuda:
            (y, _), (mid, _), (policy_state, mirror_state), _ = self._paired_features(obs, state, done)
            mean, _ = self._action(y, mid, obs)
        else:
            # Small CPU rollouts retain the single-actor summation order.
            mean, policy_state, _, _, _ = self._actor(obs, state[:2], done)
            mirror_state = self._actor(mirror_obs(obs), state[2:4], done, memory_only=True)
        values, critic_state = self._critics(obs, state, done)
        return self._output(mean[0], values[0], torch.cat((policy_state, mirror_state, critic_state)))

    def sequence(self, obs, state, done):
        """Batch spatial encoders over time and environments, unroll only the cells."""
        flat = {k: v.flatten(0, 1) for k, v in obs.items()}
        (y, other), (mid, other_mid), (policy_state, mirror_state), mirror = self._paired_features(flat, state, done)
        mean, self._seq_risk_logits = self._action(y, mid, flat)
        reflected, _ = self._action(other, other_mid, mirror)
        values, critic_state = self._critics(flat, state, done)
        out = self._output(mean, values, torch.cat((policy_state, mirror_state, critic_state)))
        return out, self.decoder(y, mid), reflected
