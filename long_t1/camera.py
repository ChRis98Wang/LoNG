"""Headless MuJoCo terrain raycasting for the fixed T1 ToF mount."""

from __future__ import annotations

from collections import deque

import mujoco as mj
import numpy as np

from .tof import ToFGrid


class CameraBatch:
    """Sample once per five 20 ms policy ticks and compensate at each step.

    MuJoCo geom group 0 is terrain. Assign all robot geoms to another group.
    The supplied capture state must already have current forward kinematics.
    Delay is in policy ticks. Noise is additive to the radial range, in metres.
    Positive pitch tilts the centre ray down from the robot's forward axis.
    """

    def __init__(
        self, n: int, *, width=288, height=190, xyz=(0.286, 0.0, -0.014),
        pitch_deg=7.5, fov_x=87.0, fov_y=58.0, body_name="BASELINK",
        nominal_height=0.40, min_depth=0.1, max_depth=5.0, max_age=0.30,
        noise_std=0.0, drop_prob=0.0, delay_steps=0, seed=0,
    ):
        if not (0 < fov_x < 180 and 0 < fov_y < 180):
            raise ValueError("camera FOVs must lie between 0 and 180 degrees")
        if not 0 <= drop_prob <= 1 or not np.isfinite(noise_std) or noise_std < 0:
            raise ValueError("drop_prob must be in [0,1] and noise_std nonnegative")
        if not isinstance(delay_steps, int) or delay_steps < 0:
            raise ValueError("delay_steps must be a nonnegative integer")
        self.offset = np.asarray(xyz, dtype=np.float64)
        if self.offset.shape != (3,) or not np.isfinite(self.offset).all() or not np.isfinite(pitch_deg):
            raise ValueError("provide a finite camera offset xyz and pitch_deg")
        self.n, self.body_name = n, body_name
        self.noise_std, self.drop_prob, self.delay = noise_std, drop_prob, delay_steps
        self.rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(n)]
        s, c = np.sin(np.deg2rad(pitch_deg)), np.cos(np.deg2rad(pitch_deg))
        # Columns are optical right/down/forward in the BASELINK frame.
        self.base_from_optical = np.array([[0, -s, c], [-1, 0, 0], [0, -c, -s]])
        self.sensor = ToFGrid(
            n, height, width, width / (2 * np.tan(np.deg2rad(fov_x / 2))),
            height / (2 * np.tan(np.deg2rad(fov_y / 2))), (width - 1) / 2, (height - 1) / 2,
            nominal_height=nominal_height, min_depth=min_depth, max_depth=max_depth,
            max_age=max_age, depth_mode="radial",
        )
        self.rays = self.sensor.rays.numpy().reshape(-1, 3).astype(np.float64)
        self._groups = np.zeros(mj.mjNGROUP, dtype=np.uint8)
        self._groups[0] = 1
        self._ids = np.empty(len(self.rays), dtype=np.int32)
        self._ranges = np.empty(len(self.rays), dtype=np.float64)
        self._depth = np.zeros((n, height, width), dtype=np.float32)
        self._poses = np.zeros((n, 4, 4), dtype=np.float32)
        self._stamp = np.full(n, -np.inf)
        self._last = np.full(n, -1, dtype=np.int64)
        self._queue = [deque() for _ in range(n)]

    def _capture(self, i, model, data):
        body = data.body(self.body_name)
        rotation = body.xmat.reshape(3, 3)
        pose = np.eye(4)
        pose[:3, :3] = rotation @ self.base_from_optical
        pose[:3, 3] = body.xpos + rotation @ self.offset
        directions = self.rays @ pose[:3, :3].T
        mj.mj_multiRay(
            model, data, pose[:3, 3].copy(), directions.ravel(), self._groups,
            True, -1, self._ids, self._ranges, None, len(self.rays), self.sensor.max_depth,
        )
        depth = self._ranges.astype(np.float32)
        if self.noise_std:
            hit = self._ids >= 0
            depth[hit] += self.rng[i].normal(0, self.noise_std, size=hit.sum())
        return depth.reshape(self._depth.shape[1:]), pose

    def reset(self, mask=None):
        """Flush delayed packets for selected episodes before counters restart."""
        selected = np.ones(self.n, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        if selected.shape != (self.n,):
            raise ValueError("reset expects one boolean per environment")
        self._last[selected] = -1
        self._stamp[selected] = -np.inf
        for i in np.flatnonzero(selected):
            self._queue[i].clear()
        self.sensor.reset(selected)

    def step(self, models, datas, counters, world_from_body):
        """Return CPU grid and timing tensors for the current episode ticks."""
        ticks = np.asarray(counters)
        if (ticks.shape != (self.n,) or ticks.dtype.kind not in "iu"
                or len(models) != self.n or len(datas) != self.n):
            raise ValueError("models, datas and integer counters must match the batch size")
        if np.any(ticks < 0) or np.any(ticks < self._last):
            raise ValueError("call reset(mask) before restarting episode counters")
        deliver = np.zeros(self.n, dtype=bool)
        for i, tick in enumerate(ticks):
            t = int(tick)
            pending = self._queue[i]
            if t % 5 == 0 and t != self._last[i]:
                if not self.drop_prob or self.rng[i].random() >= self.drop_prob:
                    depth, pose = self._capture(i, models[i], datas[i])
                    pending.append((t, depth, pose))
            self._last[i] = t
            while pending and pending[0][0] + self.delay <= t:
                stamp, self._depth[i], self._poses[i] = pending.popleft()
                self._stamp[i] = stamp * 0.02
                deliver[i] = True
        if deliver.any():
            self.sensor.push(self._depth, self._poses, self._stamp, deliver)
        return self.sensor.observe(world_from_body, ticks * 0.02)
