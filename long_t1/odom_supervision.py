"""Simulation-only odometry supervision, disjoint from the policy optimizer."""

import math

import torch

from .gru_odom import HORIZONS, _poses, _relative, odom_loss
from .odom_runtime import SCHEMA, rotate_xy

LONG_HORIZONS = (200, 300, 400)  # 4, 6 and 8 seconds at 50 Hz, validation only.


def local_increment(before, after):
    delta = after - before
    da = delta[:, 2]
    return torch.cat(
        (
            rotate_xy(delta[:, :2], -before[:, 2]),
            torch.atan2(da.sin(), da.cos())[:, None],
        ),
        -1,
    )


class OdomSupervisor:
    """Gather labels before automatic resets. Keep whole lanes out of gradient updates."""

    def __init__(self, runtime, saved=None, lr=None):
        self.runtime = runtime
        self.n = runtime.hidden.shape[1]
        if self.n < 2:
            raise ValueError(
                "Need at least one training and one validation environment"
            )
        self.split = self.n - max(1, self.n // 8)
        self.last_pose = runtime.hidden.new_zeros(self.n, 3)
        self.first = torch.ones(self.n, dtype=torch.bool, device=self.last_pose.device)
        self.lr = lr if lr is not None else (saved or {}).get("lr", 3e-4)
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("Expected positive odometer learning rate")
        self.optimizer = torch.optim.Adam(runtime.model.parameters(), lr=self.lr)
        self.updates = 0
        if saved:
            self.updates = saved["updates"]
            self.optimizer.load_state_dict(saved["optimizer"])
            for group in self.optimizer.param_groups:
                group["lr"] = self.lr
        self.samples = []
        self.start = None
        self._history = None

    @torch.no_grad()
    def _long_drift(self, base, pred, target, reset):
        """Score windows ending in this chunk using the pre-update estimates of each chunk."""
        steps = len(reset)
        increments = torch.cat((base, pred, target), dim=1).float()
        if self._history is not None:
            old, starts = self._history
            increments = torch.cat((old, increments))
            reset = torch.cat((starts, reset))
        # Copy only the holdout tail. Do not retain a rollout or its autograd graph.
        tail = 1 - max(LONG_HORIZONS)
        self._history = increments[tail:].clone(), reset[tail:].clone()
        poses = _poses(increments)
        episode = reset.int().cumsum(0)
        values = {}
        for h in LONG_HORIZONS:
            # Reset at the first increment is allowed. Count each end time only once.
            valid = (episode[h - 1 :] == episode[: max(0, len(reset) - h + 1)])[-steps:]
            # FMN rows include t0 itself, which has no motion label.
            if self.runtime.replaces_step:
                valid = valid & ~reset[: max(0, len(reset) - h + 1)][-steps:]
            count = valid.sum()
            values[f"odo_n_{h}"] = count
            xy, yaw = _relative(poses, h)
            translations = xy[-steps:].chunk(3, 1)
            headings = yaw[-steps:].chunk(3, 1)
            for i, name in enumerate(("base", "gru")):
                distance = (translations[i] - translations[2]).norm(dim=-1)
                angle = headings[i] - headings[2]
                angle = torch.atan2(angle.sin(), angle.cos()).abs()
                values[f"odo_{name}_xy_{h}_m"] = (
                    distance * valid
                ).sum() / count.clamp_min(1)
                values[f"odo_{name}_yaw_{h}_rad"] = (
                    angle * valid
                ).sum() / count.clamp_min(1)
        return values

    def metadata(self, joint=False):
        return {"schema": SCHEMA, "gain": self.runtime.gain, "joint": joint}

    def checkpoint(self):
        return {
            "model": self.runtime.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "lr": self.lr,
            "updates": self.updates,
        }

    @torch.no_grad()
    def begin(self):
        if not self.samples:
            self.start = self.runtime.hidden.detach().clone()

    @torch.no_grad()
    def observe(self, pos, yaw, reset_ids):
        current = torch.cat((pos[:, :2], yaw[:, None]), -1).detach()
        if reset_ids is not None:
            self.last_pose[reset_ids] = current[reset_ids]
            self.first[reset_ids] = True
            return
        if self.start is None:
            raise RuntimeError("begin() must precede collection")
        label = local_increment(self.last_pose, current)
        self.samples.append((self.runtime.last_features, label, self.first.clone()))
        self.first.zero_()
        self.last_pose = current

    def update(self):
        # Join successive PPO chunks for a 2 s target even at rollout length 64.
        if len(self.samples) < max(HORIZONS):
            return {"odo_buffer_steps": len(self.samples)}
        x, target, reset = (torch.stack(col) for col in zip(*self.samples, strict=True))
        self.samples.clear()
        residual, hidden = self.runtime.model(x, self.start, reset)
        if self.runtime.defer_shadow and self.runtime.gain == 0:
            # The recurrent replay already ran the full sensor sequence. Carry
            # its pre-update state across chunks, including resets after the
            # final sample. No gradients cross an optimizer step.
            self.runtime.hidden = hidden.detach().masked_fill(
                self.first[None, :, None], 0
            )
        self.start = None
        base = x[..., -3:]
        pred = base + residual
        k = self.split
        loss, _ = odom_loss(pred[:, :k], target[:, :k], reset[:, :k])
        with torch.no_grad():
            # Compare the same pre-update trajectories at gain 0 and 1, even in shadow mode.
            reference = target[:, k:], reset[:, k:]
            _, raw = odom_loss(base[:, k:], *reference)
            _, gru = odom_loss(pred[:, k:], *reference)
            drift = self._long_drift(base[:, k:], pred[:, k:], *reference)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            self.runtime.model.parameters(), 1.0, error_if_nonfinite=True
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite odometry loss")
        self.optimizer.step()
        self.updates += 1
        values = {"odo_loss": loss.detach(), "odo_grad": norm, **drift}
        for h in HORIZONS:
            values[f"odo_n_{h}"] = raw[f"n_{h}"]
            for name, group in (("base", raw), ("gru", gru)):
                for key in (f"xy_{h}_m", f"yaw_{h}_rad"):
                    values[f"odo_{name}_{key}"] = group[key]
        result = dict(
            zip(values, torch.stack(list(values.values())).tolist(), strict=True)
        )
        for h in HORIZONS + LONG_HORIZONS:
            if not result[f"odo_n_{h}"]:
                for name in ("base", "gru"):
                    for key in (f"xy_{h}_m", f"yaw_{h}_rad"):
                        result[f"odo_{name}_{key}"] = None
        return {
            **result,
            "odo_gain": self.runtime.gain,
            "odo_updates": self.updates,
            "odo_steps": len(x),
            "odo_holdout_envs": self.n - k,
        }
