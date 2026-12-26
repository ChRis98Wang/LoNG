"""LoNG SRU actor, two recurrent critics, reconstruction and Q1 foothold risk residual."""

from typing import NamedTuple

import torch
from torch import nn
from torch.distributions import Independent, Normal

from long_t1.model import Decoder, GridEncoder, SRUCell, head, unroll

from .planner import Footholds
from .sensors import ACTOR_KEYS

ACTOR_VECTOR = 87
CRITIC_KEYS = frozenset(("critic", "feet", "terrain", "wide", "remaining"))


class Output(NamedTuple):
    mean: torch.Tensor
    dist: Independent
    value: torch.Tensor
    state: torch.Tensor


class Sequence(NamedTuple):
    output: Output
    reconstruction: torch.Tensor
    mirrored_mean: torch.Tensor
    risk_logits: torch.Tensor | None


class Critic(nn.Module):
    """Short stability LSTM or long navigation SRU, both asymmetric to the actor."""

    def __init__(self, hidden, navigation):
        super().__init__()
        self.navigation = navigation
        embed = hidden // 2
        self.local = GridEncoder(3 if navigation else 1, embed)
        if navigation:
            self.wide = nn.Sequential(
                nn.Conv2d(1, 8, 3, stride=2, padding=1), nn.ELU(),
                nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ELU(), nn.Flatten(),
                nn.Linear(16 * 8 * 8, hidden // 4), nn.ELU(),
            )
        width = ACTOR_VECTOR + 12 + 2 * 9 + embed
        if navigation:
            width += hidden // 4 + 1
        self.cell = SRUCell(width, hidden) if navigation else nn.LSTMCell(width, hidden)
        self.value_head = head([hidden, hidden // 2, hidden // 4, hidden // 8, 1])

    def forward(self, actor_grid, vector, truth, state, done):
        local = truth["terrain"]
        inputs = [vector, truth["critic"], truth["feet"].flatten(1)]
        if self.navigation:
            local = torch.cat((local, actor_grid), dim=1)
            inputs.extend((self.wide(truth["wide"]), truth["remaining"]))
        inputs.append(self.local(local)[0])
        y, next_state = unroll(self.cell, torch.cat(inputs, -1).unflatten(0, done.shape), state, done)
        return self.value_head(y), next_state


class RiskField(nn.Module):
    """Sole-area risk is detached on the actuator residual path, as in LoNG."""

    def __init__(self, hidden, channels, residual_scale):
        super().__init__()
        self.decoder = Decoder(hidden, channels)
        self.residual = nn.Linear(30, 12)
        self.scale = residual_scale
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def correction(self, plan, q):
        offsets = (plan.target - plan.current) * 5
        movement = (plan.path[:, 1:] - plan.path[:, :1]) * 5
        features = torch.cat((
            plan.risk.flatten(1), (plan.joints - q).flatten(1), plan.valid.float(),
            offsets.flatten(1), movement.flatten(1),
        ), dim=-1)
        return self.scale * self.residual(features).tanh()


class LoNGQ1(nn.Module):
    """Eight state rows hold actor, reflected actor, stability and navigation (h,c) pairs."""

    def __init__(self, spec, hidden=64, initial_std=.36, risk_enabled=True, risk_scale=.15):
        super().__init__()
        if hidden < 16 or initial_std <= 0 or not 0. < risk_scale <= 1.:
            raise ValueError("use hidden >=16, positive action std and risk scale in (0,1]")
        self.hidden = hidden
        self.encoder = GridEncoder(2, hidden // 2)
        self.cell = SRUCell(hidden // 2 + ACTOR_VECTOR, hidden)
        self.policy_head = head([hidden, hidden, hidden // 2, hidden // 4, 22])
        nn.init.orthogonal_(self.policy_head[-1].weight, gain=.02)
        nn.init.zeros_(self.policy_head[-1].bias)
        self.log_std = nn.Parameter(torch.full((22,), float(initial_std)).log())
        self.decoder = Decoder(hidden, self.encoder.mid_channels)
        self.risk_field = RiskField(hidden, self.encoder.mid_channels, risk_scale) if risk_enabled else None
        self.footholds = Footholds(spec)
        self.stability = Critic(hidden, navigation=False)
        self.navigation = Critic(hidden, navigation=True)
        self.register_buffer("home", torch.tensor(spec.nominal, dtype=torch.float32))
        paired = []
        for name in spec.joints:
            if name.startswith("left_"):
                other = "right_" + name[len("left_"):]
            elif name.startswith("right_"):
                other = "left_" + name[len("right_"):]
            else:
                other = name
            paired.append(spec.joints.index(other))
        self.register_buffer("mirror_ids", torch.tensor(paired, dtype=torch.long))
        signs = [-1. if ("roll" in name or "yaw" in name) else 1. for name in spec.joints]
        self.register_buffer("mirror_sign", torch.tensor(signs))

    def initial_state(self, batch, actor_only=False):
        return self.log_std.new_zeros((2 if actor_only else 8, batch, self.hidden))

    def mirror_action(self, action):
        return action[..., self.mirror_ids] * self.mirror_sign

    def mirror_sensors(self, sensors):
        gait = sensors["gait"]
        mirrored_gait = torch.cat((torch.where(gait[..., 2:] >= .999, gait[..., :2], -gait[..., :2]),
                                  gait[..., 2:]), -1)
        return {
            "imu": sensors["imu"] * gait.new_tensor([-1, 1, -1, 1, -1, 1]),
            "q": self.mirror_action(sensors["q"]),
            "dq": self.mirror_action(sensors["dq"]),
            "action": self.mirror_action(sensors["action"]),
            "command": sensors["command"] * gait.new_tensor([1, -1, -1]),
            "goal": sensors["goal"] * gait.new_tensor([1, -1]),
            "gait": mirrored_gait,
            "timing": sensors["timing"],
            "motion": sensors["motion"] * gait.new_tensor([1, -1, 1]),
            "grid": sensors["grid"].flip(-1),
            "plan_grid": sensors["plan_grid"].flip(-1),
        }

    @staticmethod
    def _check(sensors, truth=None):
        if set(sensors) != ACTOR_KEYS:
            raise ValueError("actor may only receive prepared fields from the public Q1 sensor contract")
        if truth is not None and set(truth) != CRITIC_KEYS:
            raise ValueError("privileged critic inputs are separate from the actor")

    def _vector(self, sensors):
        timing = sensors["timing"]
        time = torch.cat((timing[..., :1].clamp_max(.5) * 4, timing[..., 1:]), -1)
        return torch.cat((
            sensors["imu"], sensors["q"] - self.home, .15 * sensors["dq"], sensors["action"],
            sensors["command"], sensors["goal"].clamp(-3., 3.), sensors["gait"], time, sensors["motion"],
        ), -1)

    def _actor(self, sensors, state, done, *, memory_only=False, need_plan=True):
        embedding, mid = self.encoder(sensors["grid"])
        seq = torch.cat((self._vector(sensors), embedding), -1).unflatten(0, done.shape)
        memory, state = unroll(self.cell, seq, state, done)
        if memory_only:
            return state
        mean = self.policy_head(memory)
        logits, plan = None, None
        if self.risk_field is not None:
            logits = self.risk_field.decoder(memory, mid)
            plan = self.footholds(sensors, logits.flatten(0, 1))
            corrections = self.risk_field.correction(plan, self.footholds.legs.angles(sensors["q"]))
            delta = mean.new_zeros((len(corrections), 22))
            delta[:, self.footholds.legs.leg_ids.flatten()] = corrections
            mean = mean + delta.unflatten(0, done.shape)
        elif need_plan:
            neutral = mean.new_zeros((sensors["q"].shape[0], 27, 20))
            plan = self.footholds(sensors, neutral)
        return mean, state, memory, mid, logits, plan

    def _critic_values(self, sensors, truth, state, done):
        vec = self._vector(sensors)
        grid = sensors["grid"]
        short, short_state = self.stability(grid, vec, truth, state[4:6], done)
        long, long_state = self.navigation(grid, vec, truth, state[6:8], done)
        return torch.cat((short, long), dim=-1), torch.cat((short_state, long_state))

    def _one_tick(self, state):
        return torch.zeros((1, state.shape[1]), device=state.device, dtype=torch.bool)

    def _output(self, mean, values, state):
        std = self.log_std.clamp(-6., 2.).exp()
        dist = Independent(Normal(mean, std, validate_args=False), 1)
        return Output(mean, dist, values, state)

    def act(self, sensors, state):
        """Actor-only deterministic forward, no oracle labels or value-network access."""
        self._check(sensors)
        mean, state, _, _, _, plan = self._actor(sensors, state[:2], self._one_tick(state))
        return mean[0], state, plan

    def values(self, sensors, truth, state):
        self._check(sensors, truth)
        return self._critic_values(sensors, truth, state, self._one_tick(state))[0][0]

    def forward(self, sensors, truth, state):
        self._check(sensors, truth)
        done = self._one_tick(state)
        mean, actor_state, _, _, _, plan = self._actor(sensors, state[:2], done)
        mirrored_state = self._actor(self.mirror_sensors(sensors), state[2:4], done, memory_only=True)
        values, critics_state = self._critic_values(sensors, truth, state, done)
        return self._output(mean[0], values[0], torch.cat((actor_state, mirrored_state, critics_state))), plan

    def sequence(self, sensors, truth, state, done):
        self._check(sensors, truth)
        flat_actor = {key: value.flatten(0, 1) for key, value in sensors.items()}
        flat_truth = {key: value.flatten(0, 1) for key, value in truth.items()}
        mean, actor_state, memory, mid, logits, _ = self._actor(flat_actor, state[:2], done, need_plan=False)
        reflected, reflected_state, _, _, _, _ = self._actor(
            self.mirror_sensors(flat_actor), state[2:4], done, need_plan=False,
        )
        values, critic_state = self._critic_values(flat_actor, flat_truth, state, done)
        state = torch.cat((actor_state, reflected_state, critic_state))
        output = self._output(mean, values, state)
        return Sequence(output, self.decoder(memory, mid), reflected, logits)
