"""Sensor-only swing targets. No simulated foot pose, contact or map labels."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .angles import safe_atan2
from .isaac.world import specification
from .leg_servo import leg_correction
from .odometry import foot_centres, rotation
from .placement import PlacementHead, swing_gate

# [attempted, index, confidence, x_odo, y_odo] per foot. Refusal is a decision.
LOCK_WIDTH = 4 * 5


def _rotate(xy, yaw):
    x, y = xy.unbind(-1)
    c, s = yaw.cos()[:, None], yaw.sin()[:, None]
    return torch.stack((c * x - s * y, s * x + c * y), -1)


def mirror_route(route):
    """Reflect the *same* rollout command, including leg and grid ordering."""
    r = route.reshape(-1, 2, 2, 5).flip(2).reshape(-1, 4, 5)
    active, index, confidence, x, y = r.unbind(-1)
    reflected_index = index + 4 - 2 * index.remainder(5)
    return torch.stack((active, active * reflected_index, confidence, x, -y), -1)


class LockedPlacementHead(PlacementHead):
    """One proposal per encoded swing, with 50 Hz proprioceptive feedback."""

    def __init__(self, hidden, method, scale, spatial, whole_leg=False):
        super().__init__(hidden, method, scale)
        self.precision_stage = None
        self.whole_leg = whole_leg
        if method not in ("probability", "clearance") or hidden < LOCK_WIDTH:
            raise ValueError("Swing lock needs probability/clearance and hidden >= 20")
        self.register_buffer(
            "home",
            torch.tensor(specification()[1], dtype=torch.float32),
            persistent=False,
        )
        # One shared local classifier for all legs. The existing recurrent head
        # still provides an independent context-dependent logit for each point.
        self.register_buffer(
            "scale", self.home.new_tensor(scale).repeat(4), persistent=False
        )
        if whole_leg:
            self.register_buffer(
                "home_z", foot_centres(self.home)[0, :, 2], persistent=False
            )
        self.local = None
        if spatial:
            self.local = nn.Sequential(
                nn.Conv2d(2, 8, 3, padding=1), nn.ELU(), nn.Conv2d(8, 1, 1)
            )
            nn.init.zeros_(self.local[-1].bias)
            nn.init.normal_(self.local[-1].weight, std=0.002)

    def scores(self, y, obs):
        raw = self.predict(y).reshape(-1, 4, 25)
        if self.local is not None:
            height, confidence = obs["foothold_map"].unbind(-1)
            evidence = torch.stack(
                ((height * 10).clamp(-2, 2) * confidence, confidence), -2
            )
            raw = raw + self.local(evidence.reshape(-1, 2, 5, 5)).reshape(-1, 4, 25)
        return raw

    @torch.no_grad()
    def acquire(self, previous, raw, phase, nominal, pose, evidence=None, request=None, goal=None):
        """Freeze one target or refusal, including wrap to early support."""
        sine, cosine = phase.reshape(-1, 4, 2).unbind(-1)
        p = (safe_atan2(sine, cosine) / math.tau).remainder(1.0)
        moving = sine.square() + cosine.square() > 1e-8
        # Pre-arm just before nominal lift (0.60). Do not acquire on wrap.
        window = moving & (p >= (0.53 if self.whole_leg else 0.55))
        keep = (previous[..., 0] > 0) & (window | (moving & (p < 0.15)))
        if self.precision_stage:
            from .isaac.precision_control import placement_zone

            # Finish swings already locked across the brake boundary.
            window = window & placement_zone(goal)[:, None]
            if self.precision_stage == "park" or (self.precision_stage == "place" and request is None):
                window = torch.zeros_like(window)
        if self.local is not None:
            # Unknown candidates are ineligible, not clear terrain. Leave
            # raw logits intact for the dense geometric training objective.
            blocked = 20.0 if self.method == "probability" else -20.0
            unknown = evidence[..., 1] <= 0
            if self.whole_leg:
                # Evidence gates the 25 clearance values, never auxiliary channels.
                raw = torch.cat(
                    (raw[..., :25].masked_fill(unknown, blocked), raw[..., 25:]), -1
                )
            else:
                raw = raw.masked_fill(unknown, blocked)
        if self.precision_stage in ("park", "place"):
            index = torch.zeros_like(p, dtype=torch.long)
            confidence = torch.zeros_like(p)
            offset = torch.zeros_like(nominal)
        else:
            offset, confidence, index = self.select(raw)
        if self.whole_leg and request is not None and self.precision_stage in (None, "place"):
            # Optional explicit motion command. A late command cannot retarget
            # a leg whose current swing already has a target or a refusal.
            requested, enabled = request.unbind(-1)
            slot = requested.long().clamp(0, 24)
            use = (enabled > 0.5) & (requested == slot)
            if self.precision_stage == "place":
                window = window & use
            index = torch.where(use, slot, index)
            confidence = torch.where(use, 1.0, confidence)
            offset = torch.where(use[..., None], self.grid.offsets[slot], offset)
        target = pose[:, None, :2] + _rotate(nominal + offset, pose[:, 2])
        proposal = torch.cat(
            (torch.stack((window.float(), index.float(), confidence), -1), target), -1
        )
        return torch.where(
            keep[..., None], previous, torch.where(window[..., None], proposal, 0.0)
        )

    def feedback(self, route, obs, base_mean):
        """Transport a fixed point to the current yaw frame. Bound the FK servo."""
        if self.precision_stage == "park":
            return torch.zeros_like(base_mean).reshape(-1, 12), route.new_zeros((*route.shape[:2], 6))
        pose, proprio = obs["odom_pose"], obs["proprio"]
        target = _rotate(route[..., 3:] - pose[:, None, :2], -pose[:, 2])
        up = -F.normalize(proprio[:, 6:9], dim=-1)
        tilt = torch.stack(
            (
                safe_atan2(up[:, 1], up[:, 2]),
                -up[:, 0].clamp(-1, 1).asin(),
                torch.zeros_like(up[:, 0]),
            ),
            -1,
        )
        rot = rotation(tilt).transpose(1, 2)
        measured = foot_centres(self.home + proprio[:, 9:21]) @ rot
        # The policy commands positions, not increments. Cancel the XY error
        # of its nominal command, retaining a smaller measured-error feedback.
        q_nom = self.home + self.scale * base_mean.reshape(-1, 12).clamp(-1, 1)
        nominal = foot_centres(q_nom) @ rot
        if self.whole_leg:
            delta, weight = leg_correction(
                target,
                measured,
                nominal,
                rot,
                obs["phase"],
                route[..., 0] * route[..., 2],
                base_mean.reshape(-1, 12),
                self.home,
                self.home_z,
                self.scale,
                self.adjust,
            )
            decision = torch.cat((route[..., :3], weight[..., None], target), -1)
            return delta, decision
        feedforward = (target - nominal[..., :2]).clamp(-0.08, 0.08)
        feedback = (target - measured[..., :2]).clamp(-0.08, 0.08)
        weight = swing_gate(obs["phase"])
        gain = self.inverse + 2.0 * self.adjust.tanh()
        change = (gain * (feedforward + 0.30 * feedback).unsqueeze(-2)).sum(-1)
        action = 0.50 * (change / 0.50).tanh() * (weight * route[..., 2])[..., None]
        decision = torch.cat((route[..., :3], weight[..., None], target), -1)
        return action.flatten(1), decision

    def plan(self, y, obs, state, done, *, replay=None):
        """Batched PPO reuses frozen routes. Inference acquires one tick at a time."""
        if self.precision_stage in ("park", "place"):
            raw = y.new_empty((done.numel(), 4, 0))
        else:
            raw = self.scores(y, obs)
        nominal = None
        if replay is not None:
            route = replay.detach().reshape(-1, 4, 5)
        else:
            nominal = self.grid(obs["proprio"], obs["goal"])[:, :, 12]
            previous = state[-1, :, :LOCK_WIDTH].reshape(-1, 4, 5)
            request = obs.get("step_request") if self.whole_leg else None
            if torch.jit.is_tracing() or done.shape[0] == 1:
                route = self.acquire(
                    previous,
                    raw,
                    obs["phase"],
                    nominal,
                    obs["odom_pose"],
                    obs.get("foothold_map"),
                    request,
                    obs["goal"],
                )
            else:
                # Sequential reference for rollout-parity tests without a saved route.
                routes = []
                for t, ended in enumerate(done):
                    j = slice(t * done.size(1), (t + 1) * done.size(1))
                    current = self.acquire(
                        previous,
                        raw[j],
                        obs["phase"][j],
                        nominal[j],
                        obs["odom_pose"][j],
                        obs["foothold_map"][j] if self.local else None,
                        request[j] if request is not None else None,
                        obs["goal"][j],
                    )
                    routes.append(current)
                    previous = current.masked_fill(ended[:, None, None], 0)
                route = torch.cat(routes)
        last = route.reshape(*done.shape, LOCK_WIDTH)[-1].masked_fill(
            done[-1, :, None], 0
        )
        padding = state[-1, :, LOCK_WIDTH:]
        packed = torch.cat((last, torch.zeros_like(padding)), -1).unsqueeze(0)
        return raw.reshape(*done.shape, 4, raw.shape[-1]), packed, route, nominal

    def execute(self, y, obs, state, done, base_mean, *, replay=None):
        """Legacy residual checkpoints only."""
        raw, packed, route, nominal = self.plan(y, obs, state, done, replay=replay)
        delta, decision = self.feedback(route, obs, base_mean)
        return (
            raw,
            delta.reshape(*done.shape, 12),
            packed,
            route,
            decision,
            nominal,
        )
