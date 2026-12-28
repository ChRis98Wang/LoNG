"""T1 adapter for the Forget-Me-Not stones side odometer.

The simulator supplies labels here only. No simulator pose, analytic velocity or
height feature is passed into the 47-channel T1 sensor and clock adapter.
"""

import math

import torch
import torch.distributed as dist

from .fmn_odom import fmn_loss
from .gru_odom import HORIZONS, odom_loss
from .odom_runtime import FMN_SCHEMA
from .odom_supervision import LONG_HORIZONS, OdomSupervisor, local_increment
from .parallel import sync_gradients, world_size

# amazon-far/forget-me-not b67573a, configs/stones/fgn.yaml
STEPS, EPOCHS, BATCHES = 512, 4, 32


def scheduled_lr(step):
    u = min(step / (6000 * EPOCHS * BATCHES - 1), 1.0)
    return 1.0e-5 + (4.0e-4 - 1.0e-5) * (1 + math.cos(math.pi * u)) / 2


def _transition_weights(reset, order, batches, world):
    """One vector reduction per epoch, including lanes with no transitions."""
    if world == 1:
        return (None,) * batches
    # All observations are valid. LT uses the same T*B denominator on each
    # rank. Inc excludes t0 and resets, so scale its gradient before averaging.
    counts = (~reset[1:]).sum(0)[order]
    local = torch.stack([part.sum() for part in counts.tensor_split(batches)])
    total = local.clone()
    dist.all_reduce(total)
    return (world * local / total.clamp_min(1)).unbind()


def _reduce_validation(values):
    """Combine holdout errors by actual valid segments at each horizon."""
    keys = [
        (
            f"odo_n_{h}",
            f"odo_base_xy_{h}_m",
            f"odo_base_yaw_{h}_rad",
            f"odo_gru_xy_{h}_m",
            f"odo_gru_yaw_{h}_rad",
        )
        for h in HORIZONS + LONG_HORIZONS
        if f"odo_n_{h}" in values
    ]
    rows = torch.stack([torch.stack([values[k] for k in row]) for row in keys])
    rows[:, 1:] *= rows[:, :1]
    dist.all_reduce(rows)
    rows[:, 1:] /= rows[:, :1].clamp_min(1)
    for row, result in zip(keys, rows, strict=True):
        values.update(zip(row, result.unbind(), strict=True))


class FmnSupervisor(OdomSupervisor):
    """Whole-sequence updates with detached initial state and reserved lanes."""

    def __init__(self, runtime, saved=None, *, smoke=False):
        if runtime.schema != FMN_SCHEMA:
            raise ValueError("Expected a Forget-Me-Not odometer")
        super().__init__(runtime, saved, lr=scheduled_lr(0))
        # cuDNN RNNs need training reserves on the path used by backward.
        runtime.model.train()
        self.home = self.last_pose.clone()
        self.smoke = smoke
        self.steps = 64 if smoke else STEPS
        self.rng = torch.Generator(device=self.home.device)
        self.rng.manual_seed(torch.initial_seed() % (2**63) + 8191)

    def metadata(self, joint=True):
        return {"schema": FMN_SCHEMA, "gain": self.runtime.gain, "joint": joint}

    @torch.no_grad()
    def begin(self):
        if not self.samples:
            # The first row is the observation *before* the next physics step.
            rt = self.runtime
            h = rt.hidden if rt.defer_shadow and rt.gain == 0 else rt.before
            self.start = h.detach().clone()

    @torch.no_grad()
    def observe(self, pos, yaw, reset_ids):
        pose = torch.cat((pos[:, :2], yaw[:, None]), -1)
        rt = self.runtime
        if reset_ids is not None:
            # Replace only terminal lanes with t0. The pending row of every
            # survivor remains intact. No terminal-to-reset labels are fitted.
            ids = reset_ids
            self.last_pose[ids] = pose[ids]
            self.home[ids] = pose[ids]
            if not hasattr(self, "pending"):
                self.pending = (
                    torch.zeros_like(rt.last_features),
                    torch.zeros_like(pose),
                    torch.zeros_like(pose),
                    torch.zeros_like(pose),
                )
            self.pending[0][ids] = rt.last_features[ids]
            for column in self.pending[1:]:
                column[ids] = 0
            self.first[ids] = True
            return
        if self.start is None or not hasattr(self, "pending"):
            raise RuntimeError("reset and begin() must precede FMN collection")
        self.samples.append((*self.pending, self.first.clone()))
        self.pending = (
            rt.last_features.detach().clone(),
            rt.last_analytic.detach().clone(),
            local_increment(self.last_pose, pose),
            local_increment(pose, self.home),
        )
        self.first.zero_()
        self.last_pose = pose

    @torch.no_grad()
    def _validate(self, x, base, target, reset, start):
        # Score the actual post-update parameters used by the next checkpoint.
        # Chunk envs to bound peak temporary memory, never split time.
        k = self.split
        shadow = self.runtime.defer_shadow and self.runtime.gain == 0
        predictions = []
        for offset in range(0 if shadow else k, self.n, 64):
            ids = slice(offset, offset + 64)
            step, final = self.runtime.model(x[:, ids], start[:, ids], reset[:, ids])
            if shadow:
                self.runtime.hidden[:, ids].copy_(final)
            predictions.append(step[..., :3].contiguous())
        if shadow:
            self.runtime.hidden.masked_fill_(self.first[None, :, None], 0)
        pred = torch.cat(predictions, 1)[:, -(self.n - k) :]
        base, target, reset = base[:, k:], target[:, k:], reset[:, k:]
        # Keep the old dashboard's relative-motion errors as diagnostics only.
        # These rolling windows do NOT contribute to FMN's training loss.
        _, raw = odom_loss(base, target, reset, ~reset)
        _, net = odom_loss(pred, target, reset, ~reset)
        values = self._long_drift(base, pred, target, reset)
        for h in HORIZONS:
            if h > len(reset):
                continue
            values[f"odo_n_{h}"] = raw[f"n_{h}"]
            for name, group in (("base", raw), ("gru", net)):
                for key in (f"xy_{h}_m", f"yaw_{h}_rad"):
                    values[f"odo_{name}_{key}"] = group[key]
        return values

    def update(self):
        if len(self.samples) < self.steps:
            return {"odo_buffer_steps": len(self.samples)}
        if len(self.samples) != self.steps:
            raise ValueError("Precision FMN expects 64-step PPO rollouts")
        x, base, target, anchor, reset = (
            torch.stack(v).detach() for v in zip(*self.samples, strict=True)
        )
        self.samples.clear()
        start, self.start = self.start.detach(), None
        k = self.split
        batches = 1 if self.smoke else min(k, BATCHES)
        world = world_size()
        stats = []
        for _ in range(1 if self.smoke else EPOCHS):
            order = torch.randperm(k, device=x.device, generator=self.rng)
            weights = _transition_weights(reset[:, :k], order, batches, world)
            for ids, weight in zip(order.tensor_split(batches), weights, strict=True):
                pred, _ = self.runtime.model(x[:, ids], start[:, ids], reset[:, ids])
                loss, terms = fmn_loss(
                    pred,
                    target[:, ids],
                    reset[:, ids],
                    anchor=anchor[:, ids],
                    transition_weight=weight,
                )
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                report = torch.stack(
                    (loss.detach(), terms["odo_sum"], terms["odo_inc"])
                )
                if world > 1:
                    # Clip the global mean once. Report the same loss and make
                    # the same finite-loss decision on every worker.
                    sync_gradients(self.runtime.model.parameters())
                    dist.all_reduce(report)
                    report.div_(world)
                norm = torch.nn.utils.clip_grad_norm_(
                    self.runtime.model.parameters(), 3.0, error_if_nonfinite=True
                )
                if not torch.isfinite(report[0]):
                    raise FloatingPointError("Nonfinite FMN loss")
                self.lr = scheduled_lr(self.updates)
                for group in self.optimizer.param_groups:
                    group["lr"] = self.lr
                self.optimizer.step()
                self.updates += 1
                stats.append(torch.cat((report, norm.detach().reshape(1))))
        values = self._validate(x, base, target, reset, start)
        if world > 1:
            _reduce_validation(values)
        means = torch.stack(stats).mean(0)
        values.update(
            zip(("odo_loss", "odo_sum", "odo_inc", "odo_grad"), means.unbind())
        )
        result = dict(
            zip(values, torch.stack(list(values.values())).tolist(), strict=True)
        )
        for h in HORIZONS + LONG_HORIZONS:
            if not result.get(f"odo_n_{h}"):
                for name in ("base", "gru"):
                    for key in (f"xy_{h}_m", f"yaw_{h}_rad"):
                        result[f"odo_{name}_{key}"] = None
        return dict(
            result,
            odo_gain=self.runtime.gain,
            odo_steps=len(x),
            odo_lr=self.lr,
            odo_updates=self.updates,
            odo_holdout_envs=world * (self.n - k),
            odo_optimizer_steps=len(stats),
            odo_buffer_steps=0,
        )
