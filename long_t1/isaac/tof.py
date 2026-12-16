"""Batched ToF for T1 training, with no simulator imports or per-env host reads.

All poses and terrain coordinates are relative to the same environment origin.
Only the floor and static, axis-aligned boxes are visible to this sensor.
"""

import math
from collections import deque
from collections.abc import Callable

import torch
from torch import Tensor

from ..tof import ToFGrid

DepthSource = Callable[[], tuple[Tensor, Tensor]]


def _rotation(quat: Tensor) -> Tensor:
    """World from body. Invalid rotations invalidate the exposure, not other rows."""
    w, x, y, z = (quat / quat.norm(dim=-1, keepdim=True)).unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).view(-1, 3, 3)


def _ranges(origin: Tensor, direction: Tensor, boxes: Tensor) -> Tensor:
    """First t > 0 along origin + t * direction, or infinity for a miss.

    The optical rays have z=1 for axial depth or unit norm for radial depth.
    An orthogonal camera transform preserves this parameterization.
    """
    dz = direction[..., 2]
    floor = -origin[:, 2:3] / dz
    floor.masked_fill_((dz.abs() < 1e-8) | (floor <= 0), torch.inf)
    if boxes.shape[1] == 0:
        return floor

    # Intersect all three slabs. Parallel rays on a boundary stay inside that
    # slab. Avoid both 0*inf and false hits on an outside parallel ray.
    xy, half, top = boxes.split((2, 2, 1), -1)
    low = torch.cat((xy - half, torch.zeros_like(top)), -1) - origin[:, None]
    high = torch.cat((xy + half, top), -1) - origin[:, None]
    parallel = direction.abs() < 1e-8
    inv = direction.masked_fill(parallel, 1).reciprocal().unsqueeze(2)
    outside = (parallel.unsqueeze(2) & ((low > 0) | (high < 0)).unsqueeze(1)).any(-1)
    t0, t1 = low.unsqueeze(1) * inv, high.unsqueeze(1) * inv
    enter = torch.minimum(t0, t1).masked_fill_(parallel.unsqueeze(2), -torch.inf).amax(-1)
    leave = torch.maximum(t0, t1).masked_fill_(parallel.unsqueeze(2), torch.inf).amin(-1)
    distance = torch.where(enter >= 0, enter, leave)
    hit = (top[..., 0] > 0).unsqueeze(1) & ~outside & (leave >= enter) & (leave > 0)
    return torch.minimum(floor, distance.masked_fill_(~hit, torch.inf).amin(-1))


class TensorToF:
    """Head-mounted tof_main at 10 Hz on a shared 50 Hz policy clock.

    The configured noise and valid interval are in metres along optical Z
    (axial, default) or along the ray (radial).

    Call update once per new state, including the initial state (tick 0).
    Reset only clears selected rows. Those rows await the next global exposure.
    observe can be called again at that tick after a partial reset. It preserves
    the fresh flag for surviving rows and never captures or delivers packets.
    """

    _budget = 1 << 21  # Bound temporary [batch, rays, boxes, xyz] storage.

    def __init__(self, cfg: dict, num_envs: int, device: str):
        isaac = cfg.get("isaac", {})
        if isaac.get("camera_name", "tof_main") != "tof_main":
            raise ValueError("only the head-mounted tof_main is supported")
        self.depth_mode = isaac.get("depth_mode", "axial")
        c = cfg["camera"]
        self.n = num_envs
        self.device = torch.device(device)
        self.width, self.height = c["width"], c["height"]
        fx, fy = c["fov_x"], c["fov_y"]
        self.delay = c.get("delay_steps", 0)
        self.noise, self.drop = c.get("noise_std", 0.0), c.get("drop_prob", 0.0)
        if not (0 < fx < 180 and 0 < fy < 180):
            raise ValueError("camera FOVs must be in (0, 180)")
        if not isinstance(self.delay, int) or self.delay < 0:
            raise ValueError("delay_steps must be a nonnegative integer")
        if not (0 <= self.drop <= 1 and math.isfinite(self.noise) and self.noise >= 0):
            raise ValueError("invalid drop probability or noise")
        if len(c["xyz"]) != 3 or not all(map(math.isfinite, [*c["xyz"], c["pitch_deg"]])):
            raise ValueError("camera xyz and pitch must be finite")
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(cfg.get("train", {}).get("seed", 0) + 1)
        self.offset = torch.tensor(c["xyz"], device=device, dtype=torch.float32)
        pitch = math.radians(c["pitch_deg"])
        s, co = math.sin(pitch), math.cos(pitch)
        self.optical = torch.tensor(
            [[0, -s, co], [-1, 0, 0], [0, -co, -s]], device=device, dtype=torch.float32
        )
        self.sensor = ToFGrid(
            self.n,
            self.height,
            self.width,
            self.width / (2 * math.tan(math.radians(fx / 2))),
            self.height / (2 * math.tan(math.radians(fy / 2))),
            (self.width - 1) / 2,
            (self.height - 1) / 2,
            device=device,
            nominal_height=c["nominal_height"],
            min_depth=c["min_depth"],
            max_depth=c["max_depth"],
            max_age=c["max_age"],
            depth_mode=self.depth_mode,
        )
        self.rays = self.sensor.rays.view(-1, 3)
        self._tick = -1
        self._now = torch.zeros((), device=device, dtype=torch.float64)
        self._fresh = torch.zeros(self.n, device=device, dtype=torch.float32)
        self._queue = deque()

    def restart(self):
        """Reset the global exposure clock only for an explicit full environment reset."""
        self._tick = -1
        self._now.zero_()
        self._queue.clear()

    @torch.inference_mode()
    def reset(self, ids: Tensor) -> None:
        """Discard pending packets, including those made in inference-mode rollouts."""
        mask = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        mask.index_fill_(0, ids, True)
        self.sensor.reset(mask, now=self._now)
        self._fresh.index_fill_(0, ids, 0)
        for _, _, _, valid in self._queue:
            valid.index_fill_(0, ids, False)

    def _analytic_depth(self, pos: Tensor, quat: Tensor, boxes: Tensor) -> tuple[Tensor, Tensor]:
        """Independent reference for testing the ray-cast camera without Isaac Lab."""
        rotation = _rotation(quat)
        camera = torch.eye(4, device=self.device, dtype=torch.float32).repeat(self.n, 1, 1)
        camera[:, :3, :3] = rotation @ self.optical
        camera[:, :3, 3] = pos + rotation @ self.offset
        depth = self.rays.new_empty(self.n, len(self.rays))
        chunk = max(1, self._budget // (len(self.rays) * max(1, boxes.shape[1])))
        for start in range(0, self.n, chunk):
            sl = slice(start, start + chunk)
            directions = self.rays @ camera[sl, :3, :3].transpose(1, 2)
            distance = _ranges(camera[sl, :3, 3], directions, boxes[sl])
            depth[sl] = distance
        return depth.view(self.n, self.height, self.width), camera

    def _capture(self, pos: Tensor, quat: Tensor, boxes: Tensor, source: DepthSource | None):
        if source is None:
            depth, camera = self._analytic_depth(pos, quat, boxes)
        else:
            depth, camera = source()
            # The native camera reuses its output buffers. Snapshot the exposure
            # before adding noise or delaying delivery to the controller.
            depth, camera = depth.clone(), camera.clone()
        if self.noise:
            noise = torch.randn(depth.shape, device=self.device, dtype=depth.dtype, generator=self.rng)
            depth.add_(noise, alpha=self.noise)
        valid = torch.rand(self.n, device=self.device, generator=self.rng) >= self.drop
        self._queue.append((self._tick, depth, camera, valid))

    def _project(self, pos: Tensor, quat: Tensor) -> tuple[Tensor, Tensor]:
        # Use only current yaw here, but the complete exposure orientation above.
        rotation = _rotation(quat)
        yaw = torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0])
        c, s = yaw.cos(), yaw.sin()
        body = torch.eye(4, device=self.device, dtype=torch.float32).repeat(self.n, 1, 1)
        body[:, 0, 0], body[:, 1, 1] = c, c
        body[:, 0, 1], body[:, 1, 0] = -s, s
        body[:, :3, 3] = pos
        return self.sensor.observe(body, self._now)

    @torch.no_grad()
    def update(
        self, pos: Tensor, quat: Tensor, boxes: Tensor, *, source: DepthSource | None = None
    ) -> tuple[Tensor, Tensor]:
        """pos [N,3], quat [N,4] wxyz, boxes [N,K,5] x,y,hx,hy,top (0 = padding)."""
        if pos.shape != (self.n, 3) or quat.shape != (self.n, 4):
            raise ValueError("expected pos [N,3] and quat [N,4] (wxyz)")
        if boxes.ndim != 3 or boxes.shape[0] != self.n or boxes.shape[2] != 5:
            raise ValueError("expected boxes [N,K,5]")
        self._tick += 1
        self._now.fill_(self._tick * 0.02)
        if self._tick % 5 == 0:
            self._capture(pos.float(), quat.float(), boxes.float(), source)
        if self._queue and self._queue[0][0] + self.delay <= self._tick:
            step, depth, camera, valid = self._queue.popleft()
            stamp = self._now.new_full((), step * 0.02)
            self.sensor.push(depth, camera, stamp, valid)
        grid, timing = self._project(pos, quat)
        self._fresh.copy_(timing[:, 1])
        return grid, timing

    @torch.no_grad()
    def observe(self, pos: Tensor, quat: Tensor) -> tuple[Tensor, Tensor]:
        """Reproject at this tick without advancing the simulated sensor."""
        grid, timing = self._project(pos, quat)
        timing[:, 1] = self._fresh
        return grid, timing
