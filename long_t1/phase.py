"""Batched gait clock. All phases and offsets are in cycles, ordered FL FR RL RR."""

from dataclasses import dataclass
import math
from typing import NamedTuple

import torch
from torch import Tensor

LegValues = tuple[float, float, float, float]


def _four(values, name: str) -> LegValues:
    if len(values) != 4 or not all(math.isfinite(x) for x in values):
        raise ValueError(f"{name} must contain four finite values in FL FR RL RR order")
    return tuple(float(x) for x in values)


@dataclass(frozen=True)
class PhaseConfig:
    frequency_hz: float = 1.65
    duty: float | LegValues = 0.60
    encode_duty: bool = False
    offsets: LegValues = (0.0, 0.5, 0.5, 0.0)
    hind_shift: float = 0.0
    right_shift: float = 0.0
    trim: LegValues = (0.0, 0.0, 0.0, 0.0)
    transition: float = 0.04
    ramp_s: float = 0.12
    sync_gain: float = 0.0
    sync_window: float = 0.12
    sync_limit: float = 0.01

    def __post_init__(self):
        # TOML arrays arrive as lists. Store immutable copies.
        for name in ("offsets", "trim"):
            object.__setattr__(self, name, _four(getattr(self, name), name))
        if not isinstance(self.duty, (int, float)):
            object.__setattr__(self, "duty", _four(self.duty, "duty"))
        if not all(math.isfinite(v) for v in (
            self.frequency_hz, self.hind_shift, self.right_shift, self.transition,
            self.ramp_s, self.sync_gain, self.sync_window, self.sync_limit,
        )):
            raise ValueError("Phase parameters must be finite")
        if self.frequency_hz <= 0 or self.ramp_s < 0:
            raise ValueError("frequency_hz must be positive and ramp_s nonnegative")
        if self.transition <= 0 or any(
            not 2 * self.transition < d < 1 - 2 * self.transition for d in self.duties
        ):
            raise ValueError("Both stance and swing must be longer than 2 * transition")
        if not (0 <= self.sync_gain <= 1 and 0 < self.sync_window < 0.5
                and 0 <= self.sync_limit < 0.5):
            raise ValueError("Invalid sync_gain, sync_window or sync_limit")

    @property
    def duties(self) -> LegValues:
        return self.duty if isinstance(self.duty, tuple) else (self.duty,) * 4

    @property
    def leg_offsets(self) -> LegValues:
        """Positive adjustments advance the selected legs relative to the common clock."""
        h, r = self.hind_shift, self.right_shift
        return tuple((base + group + fine) % 1.0 for base, group, fine in
                     zip(self.offsets, (0.0, r, h, h + r), self.trim))


class PhaseSignals(NamedTuple):
    features: Tensor  # [B,8] amplitude-scaled (sin,cos) per leg
    stance: Tensor    # [B,4] target probability, 1 at rest
    swing: Tensor     # [B,4] unit clearance envelope, 0 at rest
    phase: Tensor     # [B,4] 0 = touchdown, duty = liftoff
    activity: Tensor  # [B] ramped motion gate


def _wrap(x: Tensor) -> Tensor:
    return (x + 0.5).remainder(1.0) - 0.5


class PhaseClock:
    """A single oscillator per robot keeps all inter-leg timings phase-locked."""

    def __init__(self, num_envs: int, cfg: PhaseConfig = PhaseConfig(),
                 dt: float = 0.02, device: torch.device | str = "cpu"):
        self.cfg = cfg
        self._step = dt * cfg.frequency_hz
        if num_envs < 1 or not 0 < self._step < 0.5:
            raise ValueError("Need positive num_envs, dt and more than two steps per cycle")
        self._ramp = dt / max(dt, cfg.ramp_s)
        self._base = torch.zeros(num_envs, device=device, dtype=torch.float32)
        self._activity = torch.zeros_like(self._base)
        self._offsets = self._base.new_tensor(cfg.leg_offsets)
        self._duty = self._base.new_tensor(cfg.duties)
        self._previous = torch.zeros(num_envs, 4, dtype=torch.bool, device=device)
        self._known = torch.zeros_like(self._previous)

    @torch.no_grad()
    def reset(self, env_ids=None, phase=0.0, activity=0.0):
        """Reset selected environments. Seeds may be scalar or one per selected row."""
        ids = slice(None)
        if env_ids is not None:
            ids = torch.as_tensor(env_ids, device=self._base.device)
            if ids.numel() == 0:
                return
            if ids.dtype != torch.bool:
                if ids.is_floating_point():
                    raise ValueError("env_ids must be integer indices or a boolean mask")
                ids = ids.long()
        seed = torch.as_tensor(phase, device=self._base.device, dtype=self._base.dtype)
        gate = torch.as_tensor(activity, device=self._base.device, dtype=self._base.dtype)
        self._base[ids] = seed.remainder(1.0)
        self._activity[ids] = gate.clamp(0, 1)
        self._known[ids] = False
        self._previous[ids] = False

    def _sync(self, contact: Tensor, advance: Tensor):
        """Use only rising edges near predicted touchdown, preserving the leg offsets."""
        readings = torch.as_tensor(contact, device=self._base.device)
        if readings.shape != self._previous.shape:
            raise ValueError("contact must have shape [num_envs, 4]")
        valid = torch.isfinite(readings)
        loaded = readings > 0.5
        rising = valid & self._known & loaded & ~self._previous
        self._known = valid
        self._previous = loaded
        error = _wrap(-self._base[:, None] - self._offsets)
        good = rising & (error.abs() <= self.cfg.sync_window) & (self._activity[:, None] > 0.5)
        correction = (error * good).sum(-1) / good.sum(-1).clamp_min(1)
        # Even a large residual cannot reverse time or reset the gait on an impact.
        bound = (advance * 0.5).clamp_max(self.cfg.sync_limit)
        self._base += (correction * self.cfg.sync_gain).clamp(-bound, bound)

    def _next_activity(self, moving):
        target = torch.as_tensor(moving, device=self._base.device, dtype=self._base.dtype)
        if target.ndim == 0:
            target = target.expand_as(self._base)
        if target.shape != self._base.shape:
            raise ValueError("moving must be scalar or have shape [num_envs]")
        target = target.clamp(0, 1)
        delta = target - self._activity
        return torch.where(
            delta.abs() <= self._ramp + 1e-6, target,
            self._activity + self._ramp * delta.sign(),
        )

    @torch.no_grad()
    def preview(self, moving) -> PhaseSignals:
        """Next target before contact, without advancing or consuming a measurement."""
        activity = self._next_activity(moving)
        return self._signals(self._base + self._step * activity, activity)

    @torch.no_grad()
    def step(self, moving, contact=None) -> PhaseSignals:
        """Advance once. Contact, when available, is the reading at the new time."""
        self._activity = self._next_activity(moving)
        advance = self._step * self._activity
        self._base += advance
        if self.cfg.sync_gain:
            if contact is None:
                self._known.zero_()
            else:
                self._sync(contact, advance)
        self._base.remainder_(1.0)
        return self.observe()

    @torch.no_grad()
    def observe(self) -> PhaseSignals:
        """Read the current schedule without advancing the clock."""
        return self._signals(self._base, self._activity)

    def _signals(self, base, activity):
        p = (base[:, None] + self._offsets).remainder(1.0)
        gate = activity[:, None]
        # At the nominal 60% duty cycle the original observation is unchanged.
        # Otherwise rescale stance and swing separately so the actor can see a
        # change in duty even with the optional IK action bias disabled.
        encoded = p
        if self.cfg.encode_duty and self.cfg.duties != (0.60,) * 4:
            d = self._duty
            encoded = torch.where(p < d, .60*p/d, .60 + .40*(p-d)/(1-d))
        angle = math.tau * encoded
        features = torch.stack((angle.sin(), angle.cos()), dim=-1).flatten(1) * gate
        # Signed circular distance to the nearer stance boundary. Smoothstep is
        # periodic at p=0 and has zero slope at each edge of the transition band.
        distance = self._duty / 2 - _wrap(p - self._duty / 2).abs()
        z = (0.5 + distance / (2 * self.cfg.transition)).clamp(0, 1)
        stance = 1 - gate * (1 - z.square() * (3 - 2 * z))
        u = ((p - self._duty) / (1 - self._duty)).clamp(0, 1)
        swing = gate * (4 * u * (1 - u)).square()
        return PhaseSignals(features, stance, swing, p, activity.clone())
