"""Latch pre-action proposals for reward on all lanes, trace a configurable subset."""

import math

import torch

from ..odometry import foot_centres
from ..placement import swing_gate
from .env import rotate
from .task import DT
from .world import LEGS

# All XY are lane coordinates. A proposal is a model output, not a servo target.
# The actual command is a joint position. FK freezes the measured pre-action
# root pose and is only a proxy for the foot position implied by that command.
_DECISION = (
    "index",
    "confidence",
    "phase_weight",
    "nominal_x",
    "nominal_y",
    "candidate_x",
    "candidate_y",
    "q_roll",
    "q_pitch",
    "q_knee",
    "fk_x",
    "fk_y",
)
_RELEASE = ("release_tick", "moving", "reference_valid", "reference_x", "reference_y")
_IMPACT = ("impact_tick", "actual_x", "actual_y")
# Min. 4 ticks per debounced step, 22 s * 50 Hz in L0. Longer custom
# episodes keep the first 300 events per foot and explicitly report overflow.
_CAP = 300


class PlacementTrace:
    def __init__(self, n, device, *, score_policy=False):
        self.score_policy = score_policy
        self.choice = None
        self.n = n
        self.proposal = None
        self.commanded = None
        self.release = torch.zeros(n, 4, len(_RELEASE) + len(_DECISION), device=device)
        self.impact = torch.zeros(n, 4, len(_IMPACT) + len(_DECISION), device=device)
        self.count = torch.zeros(n, 4, device=device, dtype=torch.long)
        self.envs = torch.arange(n, device=device)[:, None]
        self.feet = torch.arange(4, device=device)
        width = self.release.shape[-1] + self.impact.shape[-1] + 2
        self.data = torch.zeros(n, 4, _CAP + 1, width, device=device)

    def reset(self, ids):
        # Discard unfinished swings too. Do not touch surviving lanes.
        reset = (self.envs == ids.reshape(1, -1)).any(1, keepdim=True)
        self.count.masked_fill_(reset, 0)
        self.release.masked_fill_(reset[..., None], 0)
        self.impact.masked_fill_(reset[..., None], 0)

    @torch.no_grad()
    def propose(self, head, obs, raw):
        n = len(raw) if self.score_policy else self.n
        offset, gate, index = head.select(raw[:n])
        if index is None:  # continuous direct output
            index = torch.full_like(gate, -1)
        self.record(head.grid, obs, offset, gate, index, swing_gate(obs["phase"][:n]))

    @torch.no_grad()
    def record(self, grid, obs, offset, gate, index, phase_weight=None):
        """Cache the selected offset without a second field query or grid expansion."""
        n = len(gate) if self.score_policy else self.n
        nominal = grid.nominal(obs["proprio"][:n], obs["goal"][:n])
        weight = torch.ones_like(gate[:n]) if phase_weight is None else phase_weight[:n]
        self.proposal = (index[:n], gate[:n], weight, nominal, nominal + offset[:n])

    @torch.no_grad()
    def command(self, root, origin, target):
        """Capture post-clamp, post-delay, post-bias PD targets before physics."""
        self.commanded = self.choice = None
        if self.proposal is None:
            return
        index, gate, weight, nominal, candidate = self.proposal
        self.proposal = None
        q = target[: self.n]
        n = len(candidate)
        quat = root[:n, 3:]
        xy = (root[:n, :2] - origin[:n, :2])[:, None]
        x, y, z, w = quat.unbind(-1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        c, s = yaw.cos(), yaw.sin()
        rotation = torch.stack((c, s, -s, c), dim=-1).reshape(-1, 2, 2)
        proposed = xy + candidate @ rotation
        if self.score_policy:
            # Use simulated pose only to score the outcome, never to change an action.
            self.choice = (proposed, gate > 0)
        if not self.n:
            return
        batch = slice(0, self.n)
        xy, quat, rotation = xy[batch], quat[batch], rotation[batch]
        fk = xy + rotate(quat[:, None, :].expand(-1, 4, -1), foot_centres(q))[..., :2]
        self.commanded = torch.cat(
            (
                torch.stack((index[batch], gate[batch], weight[batch]), dim=-1),
                xy + nominal[batch] @ rotation,
                proposed[batch],
                q.reshape(-1, 4, 3),
                fk,
            ),
            dim=-1,
        )

    @torch.no_grad()
    def observe(self, ticks, first, impact, landed, moving, valid, reference, feet, swing_hit, touch_hit):
        if self.commanded is None:
            return
        n = self.n
        tick = ticks[:n, None].expand(-1, 4)
        release = torch.cat(
            (
                torch.stack((tick, moving[:n, None].expand(-1, 4), valid[:n]), -1),
                reference[:n],
                self.commanded,
            ),
            -1,
        )
        hit = torch.cat((tick[..., None], feet[:n, :, :2], self.commanded), -1)
        self.commanded = None
        torch.where(first[:n, :, None], release, self.release, out=self.release)
        torch.where(impact[:n, :, None], hit, self.impact, out=self.impact)
        pair = torch.cat(
            (
                self.release,
                self.impact,
                torch.stack((swing_hit[:n], touch_hit[:n]), -1),
            ),
            -1,
        )
        # Inactive feet write to a scratch slot. No per-tick host reads.
        accepted = landed[:n] & (self.release[..., 0] > 0) & (self.impact[..., 0] > self.release[..., 0])
        slot = torch.where(accepted, self.count.clamp_max(_CAP), _CAP)
        self.data[self.envs, self.feet, slot] = pair
        self.count += accepted
        self.release.masked_fill_(landed[:n, :, None], 0)
        self.impact.masked_fill_(landed[:n, :, None], 0)

    def attach(self, rows):
        for row in rows:
            i = row["env"]
            if i >= self.n:
                continue
            counts = self.count[i].tolist()
            row["trace_overflow"] = sum(max(0, k - _CAP) for k in counts)
            pairs = []
            for leg, count in enumerate(counts):
                if count:
                    for k, values in enumerate(self.data[i, leg, : min(count, _CAP)].tolist()):
                        pairs.append(_decode(LEGS[leg], k + 1, values))
            row["placement_trace"] = sorted(pairs, key=lambda v: v["impact_tick"])


def _decode(leg, sequence, values):
    data = iter(values)

    def point():
        return [next(data), next(data)]

    def decision():
        index, confidence, phase = next(data), next(data), next(data)
        nominal, candidate = point(), point()
        # For grid methods argmin returns index 0 when all candidates were masked.
        # For direct, keep the continuous prediction even when the gate is off.
        return {
            "index": int(index) if index >= 0 and confidence > 0 else None,
            "confidence": confidence,
            "phase_weight": phase,
            "nominal_xy_m": nominal,
            "candidate_xy_m": candidate if index < 0 or confidence > 0 else None,
            "commanded_q_rad": [next(data) for _ in range(3)],
            "commanded_fk_xy_m": point(),
        }

    release = int(next(data))
    moving, valid, reference = bool(next(data)), bool(next(data)), point()
    pre = decision()
    impact, actual = int(next(data)), point()
    last = decision()
    result = {
        "foot": leg,
        "swing": sequence,
        "prediction_tick": release - 1,
        "release_tick": release,
        "impact_tick": impact,
        "confirmation_tick": impact + 1,
        "prediction_s": (release - 1) * DT,
        "moving": moving,
        "reference_xy_m": reference if valid else None,
        "at_release": pre,
        "before_impact": last,
        "actual_xy_m": actual,
        "swing_collision": bool(next(data)),
        "impact_collision": bool(next(data)),
        "impact_fk_error_m": math.dist(last["commanded_fk_xy_m"], actual),
    }
    if pre["confidence"] > 0:
        result["candidate_error_m"] = math.dist(pre["candidate_xy_m"], actual)
        if last["confidence"] > 0:
            result["candidate_shift_m"] = math.dist(pre["candidate_xy_m"], last["candidate_xy_m"])
    return result
