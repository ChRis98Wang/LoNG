"""Time-stamped, single-frame depth reprojection for the T1 policy."""

from __future__ import annotations

import math

import torch
from torch import Tensor


class ToFGrid:
    """Reproject the latest ToF frame into a moving, gravity-aligned body frame.

    Optical axes are right, down, forward. Body axes are forward, left, up.
    The intrinsics refer to the *supplied* rectified image, with integer pixel
    centres. Use axial depth (optical Z) or radial depth (Euclidean range) in m.
    Times are seconds on the same monotonic clock, scalar or per environment.
    Poses are [B,4,4] rigid transforms for column vectors.

    Depth, fixed rays and capture pose encode the latest world point cloud
    without storing three floats per pixel. No previous grids are accumulated.
    The caller serializes push/reset/observe and supplies interpolated poses.
    """

    def __init__(
        self, num_envs: int, height: int, width: int,
        fx: float, fy: float, cx: float, cy: float, *,
        device: str | torch.device = "cpu", depth_mode: str = "axial",
        nominal_height: float = 0.40, min_depth: float = 0.1,
        max_depth: float = 5.0, max_age: float = 0.30,
    ):
        if min(num_envs, height, width) < 1:
            raise ValueError("num_envs, height and width must be positive")
        if not all(map(math.isfinite, (fx, fy, cx, cy, nominal_height,
                                       min_depth, max_depth, max_age))):
            raise ValueError("ToF parameters must be finite")
        if fx <= 0 or fy <= 0 or not 0 <= min_depth < max_depth or max_age <= 0:
            raise ValueError("invalid focal length, depth interval or max_age")
        if depth_mode not in ("axial", "radial"):
            raise ValueError("depth_mode must be axial or radial")

        self.device = torch.device(device)
        self.n = num_envs
        self.nominal_height = nominal_height
        self.min_depth, self.max_depth, self.max_age = min_depth, max_depth, max_age
        v, u = torch.meshgrid(
            torch.arange(height, device=device, dtype=torch.float32),
            torch.arange(width, device=device, dtype=torch.float32), indexing="ij",
        )
        self.rays = torch.stack(((u - cx) / fx, (v - cy) / fy, torch.ones_like(u)), -1)
        if depth_mode == "radial":
            self.rays /= torch.linalg.vector_norm(self.rays, dim=-1, keepdim=True)
        self._depth = torch.zeros(num_envs, height, width, device=device, dtype=torch.float32)
        self._camera = torch.eye(4, device=device, dtype=torch.float32).repeat(num_envs, 1, 1)
        self._stamp = torch.full((num_envs,), -torch.inf, device=device, dtype=torch.float64)
        self._since = self._stamp.clone()
        self._pending = torch.zeros(num_envs, device=device, dtype=torch.bool)
        # Bound temporary allocations even when full-resolution images are used.
        self._chunk = max(1, (1 << 20) // (height * width))

    def _batch(self, x, dtype) -> Tensor:
        x = torch.as_tensor(x, device=self.device, dtype=dtype)
        if x.ndim == 0:
            return x.expand(self.n)
        if x.shape != (self.n,):
            raise ValueError(f"expected scalar or [{self.n}]")
        return x

    def _pose(self, x) -> Tensor:
        x = torch.as_tensor(x, device=self.device, dtype=torch.float32)
        if x.shape != self._camera.shape:
            raise ValueError(f"expected pose [{self.n},4,4]")
        return x

    @torch.no_grad()
    def reset(self, mask=None, now=None) -> None:
        """Forget selected frames. Pass reset time to reject late old-episode packets."""
        selected = self._batch(True if mask is None else mask, torch.bool)
        cutoff = self._batch(-torch.inf if now is None else now, torch.float64)
        self._since = torch.where(selected, cutoff, self._since)
        self._stamp.masked_fill_(selected, -torch.inf)
        self._pending.logical_and_(~selected)

    @torch.no_grad()
    def push(self, depth, world_from_camera, capture_time, mask=None) -> Tensor:
        """Ingest [B,H,W] or [B,1,H,W] metres. Return accepted environments.

        Set mask=False for missing packets. A received all-invalid image is
        still a new frame and correctly renders a completely unknown grid.
        Duplicate or out-of-order packets never overwrite a newer capture.
        """
        depth = torch.as_tensor(depth, device=self.device, dtype=torch.float32)
        if depth.ndim == 4 and depth.size(1) == 1:
            depth = depth[:, 0]
        if depth.shape != self._depth.shape:
            raise ValueError(f"expected depth {list(self._depth.shape)} or a singleton channel")
        camera = self._pose(world_from_camera)
        t = self._batch(capture_time, torch.float64)
        accept = self._batch(True if mask is None else mask, torch.bool)
        accept = accept & torch.isfinite(t) & (t > self._stamp) & (t >= self._since)
        accept &= torch.isfinite(camera).all(dim=(1, 2))
        for i in range(0, self.n, self._chunk):
            s = slice(i, i + self._chunk)
            d = depth[s]
            good = (d > 0) & (d >= self.min_depth) & (d <= self.max_depth)
            clean = d.masked_fill(~good, 0.0)
            self._depth[s].copy_(torch.where(accept[s, None, None], clean, self._depth[s]))
        self._camera = torch.where(accept[:, None, None], camera, self._camera)
        self._stamp = torch.where(accept, t, self._stamp)
        self._pending |= accept
        return accept

    @torch.no_grad()
    def observe(self, world_from_body, now) -> tuple[Tensor, Tensor]:
        """Return [B,2,40,30] height/validity and [B,2] age in s/new flag.

        Call once per policy tick. Invalid, future or stale observations give
        an unknown grid and timing [max_age,0]. The second return's new flag
        is set only on the first usable tick following each accepted frame.
        """
        body = self._pose(world_from_body)
        age = self._batch(now, torch.float64) - self._stamp
        usable = (age >= 0) & (age <= self.max_age) & torch.isfinite(body).all(dim=(1, 2))
        timing = torch.stack((age.masked_fill(~usable, self.max_age).float(),
                              (usable & self._pending).float()), dim=1)
        self._pending &= ~usable

        # Invert only the current yaw-aligned body pose. Camera pitch/roll
        # remain the ones measured at exposure, even while the robot rotates.
        inv_rot = body[:, :3, :3].transpose(1, 2)
        rot = inv_rot @ self._camera[:, :3, :3]
        trans = inv_rot @ (self._camera[:, :3, 3:] - body[:, :3, 3:])
        heights = self._depth.new_full((self.n, 40 * 30), -torch.inf)
        for i in range(0, self.n, self._chunk):
            s = slice(i, i + self._chunk)
            d = self._depth[s].flatten(1)
            rays = self.rays.view(-1, 3).expand(len(d), -1, -1)
            points = torch.bmm(rays, rot[s].transpose(1, 2))
            points.mul_(d.unsqueeze(-1)).add_(trans[s].transpose(1, 2))
            x, y, z = points.unbind(-1)
            # x in [-0.4,1.6), y in [-0.75,0.75), 5 cm cells.
            ix = torch.floor(x * 20 + 8).long()
            iy = torch.floor(y * 20 + 15).long()
            valid = usable[s, None] & (d > 0) & torch.isfinite(z)
            valid &= (ix >= 0) & (ix < 40) & (iy >= 0) & (iy < 30)
            cell = (ix * 30 + iy).masked_fill_(~valid, 0)
            values = (z + self.nominal_height).masked_fill_(~valid, -torch.inf)
            heights[s].scatter_reduce_(1, cell, values, reduce="amax")
        known = torch.isfinite(heights)
        heights.masked_fill_(~known, 0.0)
        return torch.stack((heights, known.float()), 1).view(self.n, 2, 40, 30), timing
