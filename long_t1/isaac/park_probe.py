"""Frozen Park diagnostics. All simulator-side measurements stay off policy."""

import json
import math
from pathlib import Path

import torch

from .park_course import BRAKE_SECONDS, ParkCourse
from .precision_control import BRAKE_CONTROL, BRAKE_M, parking_control
from .task import DT


def probe_config(cfg, mode, dr, version, gain, goals):
    """Read the original controller and odometer without requesting a takeover."""
    reward = cfg.get("park_reward")
    saved_gain = cfg.get("gru_odom", {}).get("gain")
    if (
        mode not in ("mean", "sample")
        or dr not in ("clean", "checkpoint")
        or version is not None
        or gain is not None
        or reward not in ("park-v3", "park-v4")
        or cfg.get("park_control") != (BRAKE_CONTROL if reward == "park-v4" else None)
        or saved_gain not in (0, 1)
    ):
        raise ValueError(
            "Park probe requires the original Park v3/v4 controller and gain"
        )
    if goals is None and (dr, mode) != ("clean", "mean"):
        raise ValueError("Supply the clean mean episode record to pair the Brake goals")
    return reward[-2:], saved_gain


class ProbeCourse(ParkCourse):
    """Replay the clean arm's targets inside Manager reset, before observation 0."""

    def __init__(self, levels, reference, seed, iteration):
        super().__init__(levels)
        self.phase = "brake"
        self.pairs = None
        if reference is None:
            return
        data = json.loads(Path(reference).read_text(encoding="utf-8"))
        rows = sorted(data["episodes"], key=lambda r: r["env"])
        if (
            data["seed"] != seed
            or data["iteration"] != iteration
            or data["summary"]["park_probe"] != "mean"
            or data["isaac"]["evaluation_dr"] != "clean"
            or [r["env"] for r in rows] != list(range(len(levels)))
        ):
            raise ValueError("Invalid clean Brake reference")
        pairs = [(r["goal_x_m"], r["goal_yaw_rad"]) for r in rows]
        for r, (x, yaw) in zip(rows, pairs, strict=True):
            if (
                r["park_phase"] != "brake"
                or not 0.64999 <= x <= 1.65001
                or not abs(yaw) <= 0.08001
                or not math.isclose(r["goal_y_m"], x * math.tan(yaw), abs_tol=1e-6)
            ):
                raise ValueError("Reference must use regular Brake targets")
        self.pairs = pairs

    def brake_goals(self, rnd_x, yaw):
        # The caller has consumed the ordinary draws. Keep the remaining RNG
        # stream intact, even though physics DR and goal sampling share it.
        if self.pairs is not None:
            if len(rnd_x) != len(self.pairs):
                raise RuntimeError(
                    "Expected a full first reset for paired Brake trials"
                )
            pairs, self.pairs = self.pairs, None
            return rnd_x.new_tensor(pairs).unbind(-1)
        return super().brake_goals(rnd_x, yaw)


class BrakeProbe:
    """Record the *same pre-action instant* for estimated and physical distances."""

    def __init__(self, log_std, mode, n, seed):
        self.generator = torch.Generator(device=log_std.device).manual_seed(
            seed ^ 0x51D3
        )
        self.std = log_std.detach().clamp(-6, 2).exp() if mode == "sample" else None
        self.active = torch.ones(n, device=log_std.device, dtype=torch.bool)
        self.est_min = log_std.new_full((n,), float("inf"))
        self.first_lock = log_std.new_full((n,), -1)
        self.counts = log_std.new_zeros((n, 4))
        self.remaining = None
        self.tick = 0

    def action(self, mean):
        if self.std is None:
            return mean
        noise = torch.randn(
            mean.shape, device=mean.device, dtype=mean.dtype, generator=self.generator
        )
        return mean + noise * self.std

    def observe(self, task, goal):
        d = task.distance
        est = goal[:, 2].expm1()
        tol = task.task["pos_tol_m"]
        stop, _ = parking_control(
            goal, task.parked, tol, task.task["yaw_tol_rad"], task.park_control
        )
        self.first_lock = torch.where(
            self.active & stop & (self.first_lock < 0), d, self.first_lock
        )
        self.est_min = torch.where(self.active, self.est_min.minimum(est), self.est_min)
        self.counts += self.active[:, None] & torch.stack(
            (est <= BRAKE_M, d <= BRAKE_M, stop, stop & (d > tol)), -1
        )
        if self.tick == round((BRAKE_SECONDS - 2) / DT):
            self.remaining = d.clone()
        self.tick += 1

    def finish(self, results):
        rows = torch.cat(
            (self.counts, self.est_min[:, None], self.first_lock[:, None]), -1
        ).tolist()
        remains = (
            self.remaining.tolist()
            if self.remaining is not None
            else [None] * len(rows)
        )
        for i, (row, values) in enumerate(zip(results, rows, strict=True)):
            estimated, actual, locks, outside, minimum, first = values
            row.update(
                estimated_min_m=minimum,
                est_brake_ticks=int(estimated),
                true_brake_ticks=int(actual),
                lock_ticks=int(locks),
                lock_outside_ticks=int(outside),
                first_lock_true_m=first if first >= 0 else None,
                last_2s_progress_m=(
                    remains[i] - row["distance_m"]
                    if row["reason"] == "timeout"
                    and row["duration_s"] == BRAKE_SECONDS
                    and remains[i] is not None
                    else None
                ),
            )
