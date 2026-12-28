"""Latch pre-action proposals for reward on all lanes, trace a configurable subset."""

import math

import torch

from ..odometry import foot_centres
from ..placement import swing_gate
from .env import rotate
from .placement_tracking import LockedChoice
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
        self.freeze_world = False  # V19 only. The actor still uses its own odometry.
        self._lock_active = self._lock_xy = None
        self.choice = None
        self.n = n
        self.proposal = None
        self.commanded = None
        self.release = torch.zeros(n, 4, len(_RELEASE) + len(_DECISION), device=device)
        self.impact = torch.zeros(n, 4, len(_IMPACT) + len(_DECISION), device=device)
        # Match and controller-onset timestamps preceding the scored decision.
        # Match == 0 denotes legacy scoring, -1 missed, -2 no command due.
        self.lock = torch.zeros(n, 4, 2 + len(_DECISION), device=device)
        self.onset = torch.zeros(n, 4, device=device)
        self.count = torch.zeros(n, 4, device=device, dtype=torch.long)
        self.envs = torch.arange(n, device=device)[:, None]
        self.feet = torch.arange(4, device=device)
        width = self.release.shape[-1] + self.impact.shape[-1] + self.lock.shape[-1] + 2
        self.data = torch.zeros(n, 4, _CAP + 1, width, device=device)

    def reset(self, ids):
        # Discard unfinished swings too. Do not touch surviving lanes.
        if self._lock_active is not None:
            self._lock_active[ids] = False
            self._lock_xy[ids] = 0
        reset = (self.envs == ids.reshape(1, -1)).any(1, keepdim=True)
        self.count.masked_fill_(reset, 0)
        self.release.masked_fill_(reset[..., None], 0)
        self.impact.masked_fill_(reset[..., None], 0)
        self.lock.masked_fill_(reset[..., None], 0)
        self.onset.masked_fill_(reset, 0)

    @torch.no_grad()
    def propose(self, head, obs, raw):
        n = len(raw) if self.score_policy else self.n
        offset, gate, index = head.select(raw[:n])
        if index is None:  # continuous direct output
            index = torch.full_like(gate, -1)
        nominal = head.grid(obs["proprio"][:n], obs["goal"][:n])[:, :, 12]
        weight = (torch.ones_like(gate) if hasattr(head, "_pff_routes")
                  else swing_gate(obs["phase"][:n]))
        self.proposal = (index, gate, weight, nominal, nominal + offset)

    @torch.no_grad()
    def propose_lock(self, obs, decision, nominal):
        """Record the actual controller lock, without re-running the selector.

        The controller already transported the XY target to the current yaw
        frame. No privileged observation is needed at this boundary.
        """
        n = len(decision) if self.score_policy else self.n
        active, index, confidence, weight, x, y = decision[:n].unbind(-1)
        attempt = active > 0
        self.proposal = (
            index.clamp_min(0),
            confidence.masked_fill(~attempt, 0),
            weight,
            nominal[:n],
            torch.stack((x, y), -1),
            attempt,
        )

    @torch.no_grad()
    def command(self, root, origin, target):
        """Capture post-clamp, post-delay, post-bias PD targets before physics."""
        self.commanded = self.choice = None
        if self.proposal is None:
            return
        index, gate, weight, nominal, candidate, *attempt = self.proposal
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
            point = proposed
            if self.freeze_world and attempt:
                # All environments, even when n=0 sampled traces. Anchor at
                # acquisition, before odometry can drift ahead of liftoff.
                active = attempt[0]
                if self._lock_active is None:
                    self._lock_active = torch.zeros_like(active)
                    self._lock_xy = torch.zeros_like(proposed)
                onset = active & ~self._lock_active
                self._lock_xy = torch.where(onset[..., None], proposed, self._lock_xy)
                self._lock_active = active
                point = self._lock_xy
            self.choice = LockedChoice(point, gate > 0, attempt[0]) if attempt else (point, gate > 0)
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
    def observe(self, ticks, first, impact, landed, moving, valid, reference, feet, swing_hit, touch_hit,
                *, match=None):
        if self.commanded is None:
            return
        n = self.n
        tick = ticks[:n, None].expand(-1, 4)
        scoped = moving[:n] if moving.ndim == 2 else moving[:n, None].expand(-1, 4)
        if match is not None:
            active = self.choice.active[:n]
            self.onset = torch.where(active & (self.onset == 0), tick, self.onset).masked_fill(~active, 0)
            # A fresh physical release invalidates even a one-tick false release.
            self.lock[..., 0].masked_fill_(first[:n], -1)
            if moving.ndim == 2:
                self.lock[..., 0].masked_fill_(first[:n] & ~scoped, -2)
                # A late acquisition can make an initially idle leg eligible.
                self.release[..., 1].masked_fill_(match[:n], 1)
            snapshot = torch.cat((tick[..., None], self.onset[..., None], self.commanded), -1)
            if self.freeze_world:
                # Keep the current projection in at_release and before_impact
                # so candidate_shift_m can still expose transport error.
                col = 2 + _DECISION.index("candidate_x")
                snapshot[..., col:col + 2] = self.choice.point[:n]
            torch.where(match[:n, :, None], snapshot, self.lock, out=self.lock)
        release = torch.cat(
            (
                torch.stack((tick, scoped, valid[:n]), -1),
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
                self.lock,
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
        self.lock.masked_fill_(landed[:n, :, None], 0)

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
    match, onset = int(next(data)), int(next(data))
    locked = decision()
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
    if match:
        # Trace ticks label post-physics samples. Decisions consumed on that
        # transition are recorded at tick-1, just like the legacy proposal.
        when = match - 1 if match > 0 else None
        prediction = onset - 1 if match > 0 else None
        deferred = match > release
        status = "deferred" if deferred else "at_release"
        if match < 0:
            status = "uncommanded" if match == -2 else "missed"
        elif locked["confidence"] <= 0:
            status = "refused"
        result.update(
            lock_status=status,
            deferred=deferred,
            lock_tick=when,
            lock_s=when * DT if when is not None else None,
            prediction_tick=prediction,
            prediction_s=prediction * DT if prediction is not None else None,
            at_lock=locked if match > 0 else None,
        )
    scored = result.get("at_lock", pre)
    if scored is not None and scored["confidence"] > 0:
        result["candidate_error_m"] = math.dist(scored["candidate_xy_m"], actual)
        if last["confidence"] > 0:
            result["candidate_shift_m"] = math.dist(scored["candidate_xy_m"], last["candidate_xy_m"])
    return result
