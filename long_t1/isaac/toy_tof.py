"""V25 visual-DR-enabled TensorToF subclass aligned with TensorToF 4x4 camera & ToFGrid.push."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor

from .mdp.toy_dr import (
    V25VisualDRCfg,
    apply_v25_depth_corruption_np,
    sample_v25_visual_dr,
)
from .tof import DepthSource, TensorToF


def _rpy_to_rotmat(rpy: Tensor) -> Tensor:
    """Convert [N, 3] roll-pitch-yaw radians to [N, 3, 3] rotation matrices (ZYX)."""
    cr, cp, cy = torch.cos(rpy[:, 0]), torch.cos(rpy[:, 1]), torch.cos(rpy[:, 2])
    sr, sp, sy = torch.sin(rpy[:, 0]), torch.sin(rpy[:, 1]), torch.sin(rpy[:, 2])
    r00 = cy * cp
    r01 = cy * sp * sr - sy * cr
    r02 = cy * sp * cr + sy * sr
    r10 = sy * cp
    r11 = sy * sp * sr + cy * cr
    r12 = sy * sp * cr - cy * sr
    r20 = -sp
    r21 = cp * sr
    r22 = cp * cr
    return torch.stack((r00, r01, r02, r10, r11, r12, r20, r21, r22), dim=-1).view(-1, 3, 3)


class V25TensorToF(TensorToF):
    """Extends TensorToF with per-environment V25 depth corruption, extrinsic jitter, and 40-120 ms delay."""

    def __init__(
        self,
        cfg: dict[str, Any],
        num_envs: int,
        device: str,
        v25_cfg: V25VisualDRCfg = V25VisualDRCfg(),
        layout_seed: int = 2026,
        progressive_dr: bool = True,
    ) -> None:
        super().__init__(cfg=cfg, num_envs=num_envs, device=device)
        self.v25_cfg = v25_cfg
        self.layout_seed = int(layout_seed)
        self.progressive_dr = bool(progressive_dr)
        self._num_envs = int(num_envs)
        self._device = torch.device(device)
        self._rng = np.random.default_rng(self.layout_seed)
        self._env_steps = np.zeros(num_envs, dtype=np.int64)
        self._v25_params: dict[str, np.ndarray] = sample_v25_visual_dr(
            env_ids=np.arange(num_envs),
            toy_count=4,
            layout_seed=self.layout_seed,
            env_control_steps=self._env_steps,
            cfg=self.v25_cfg,
            progressive_dr=self.progressive_dr,
        )
        self._per_env_queue: list[list[tuple[int, int, Tensor, Tensor]]] = [[] for _ in range(num_envs)]

    def restart(self) -> None:
        super().restart()
        for q in self._per_env_queue:
            q.clear()

    def reset_v25(self, ids: Tensor, toy_count: int) -> None:
        self.reset(ids)
        id_np = ids.detach().cpu().numpy().astype(np.int64)
        sampled = sample_v25_visual_dr(
            env_ids=id_np,
            toy_count=toy_count,
            layout_seed=self.layout_seed,
            env_control_steps=self._env_steps[id_np],
            cfg=self.v25_cfg,
            progressive_dr=self.progressive_dr,
        )
        for k, v in sampled.items():
            self._v25_params[k][id_np] = v
        for eid in id_np:
            self._per_env_queue[int(eid)].clear()

    @torch.no_grad()
    def update(
        self,
        pos: Tensor,
        quat: Tensor,
        boxes: Tensor,
        *,
        source: DepthSource | None = None,
    ) -> tuple[Tensor, Tensor]:
        if pos.shape != (self.n, 3) or quat.shape != (self.n, 4):
            raise ValueError("expected pos [N,3] and quat [N,4] (wxyz)")
        if boxes.ndim != 3 or boxes.shape[0] != self.n or boxes.shape[2] != 5:
            raise ValueError("expected boxes [N,K,5]")

        self._env_steps += 1
        self._tick += 1
        self._now.fill_(self._tick * 0.02)

        if self._tick % 5 == 0:
            if source is not None:
                depth, camera = source()
                depth = depth.clone()
                camera = camera.clone()
            else:
                depth, camera = self._analytic_depth(pos.float(), quat.float(), boxes.float())

            corrupted_np = apply_v25_depth_corruption_np(
                depth.detach().cpu().numpy(),
                self._v25_params,
                self._rng,
                depth_min=self.v25_cfg.depth_min_m,
                depth_max=self.v25_cfg.depth_max_m,
            )
            corrupted = torch.from_numpy(corrupted_np).to(device=self._device, dtype=depth.dtype)

            ext_xyz = torch.from_numpy(self._v25_params["extrinsic_xyz_m"]).to(self._device, dtype=camera.dtype)
            ext_rpy = torch.from_numpy(self._v25_params["extrinsic_rpy_rad"]).to(self._device, dtype=camera.dtype)
            camera[:, :3, 3] = camera[:, :3, 3] + ext_xyz
            camera[:, :3, :3] = camera[:, :3, :3] @ _rpy_to_rotmat(ext_rpy)

            delays = self._v25_params["delay_steps"]
            for i in range(self._num_envs):
                ready = self._tick + int(delays[i])
                self._per_env_queue[i].append((ready, self._tick, corrupted[i], camera[i]))

        valid = torch.zeros(self.n, dtype=torch.bool, device=self._device)
        depth_batch: Tensor | None = None
        cam_batch: Tensor | None = None
        capture_step = self._tick

        for i in range(self._num_envs):
            q = self._per_env_queue[i]
            latest = None
            while q and q[0][0] <= self._tick:
                latest = q.pop(0)
            if latest is not None:
                _, step_i, d_i, c_i = latest
                if depth_batch is None:
                    depth_batch = torch.zeros((self.n, *d_i.shape), device=self._device, dtype=d_i.dtype)
                    cam_batch = torch.eye(4, device=self._device, dtype=c_i.dtype).unsqueeze(0).repeat(self.n, 1, 1)
                depth_batch[i] = d_i
                cam_batch[i] = c_i
                valid[i] = True
                capture_step = step_i

        if depth_batch is not None and cam_batch is not None:
            stamp = self._now.new_full((), capture_step * 0.02)
            self.sensor.push(depth_batch, cam_batch, stamp, valid)

        grid, timing = self._project(pos.float(), quat.float())
        self._fresh.copy_(timing[:, 1])
        return grid, timing
