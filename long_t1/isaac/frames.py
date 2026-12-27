"""One 10 Hz optical-Z stream. Rasterize at exposure, move only 1200 bins at 50 Hz."""

import torch
from torch.nn import functional as F

from ..odometry import rotation
from ..spatial import SpatialMemory
from .tof import TensorToF


class FrameBuffer:
    """Fixed 5 cm lattice for the policy, decoder, critic, and batched inference."""

    def __init__(self, n, device, max_age):
        x, y = torch.meshgrid(torch.arange(40, device=device), torch.arange(30, device=device), indexing="ij")
        self.xy = torch.stack((x.flatten() - 7.5, y.flatten() - 14.5), -1) * 0.05
        self._identity = torch.arange(1200, device=device)
        self.grid = torch.zeros(n, 2, 40, 30, device=device)
        self.pose = torch.eye(4, device=device).repeat(n, 1, 1)
        self.stamp = torch.full((n,), -torch.inf, device=device, dtype=torch.float64)
        self.fresh = torch.zeros(n, dtype=torch.bool, device=device)
        self.max_age = max_age

    def reset(self, ids):
        self.stamp[ids] = -torch.inf
        self.fresh[ids] = False
        self.grid[ids] = 0

    def push(self, grid, pose, time, mask):
        take = mask & (time > self.stamp)
        self.grid = torch.where(take[:, None, None, None], grid, self.grid)
        self.pose = torch.where(take[:, None, None], pose, self.pose)
        self.stamp = torch.where(take, time, self.stamp)
        self.fresh |= take

    def observe(self, body, now):
        age = now - self.stamp
        ok = (age >= 0) & (age <= self.max_age)
        timing = torch.stack((age.masked_fill(~ok, self.max_age).float(), (ok & self.fresh).float()), -1)
        self.fresh.zero_()
        # Always warp the original exposure, never a previously warped grid.
        offset = self.pose[:, :2, 3] - body[:, :2, 3]
        xy = (self.xy @ self.pose[:, :2, :2].transpose(1, 2) + offset[:, None]) @ body[:, :2, :2]
        ix, iy = (xy * 20).floor().long().unbind(-1)
        ix, iy = ix + 8, iy + 15
        h, valid = self.grid.flatten(2).unbind(1)
        h = h + (self.pose[:, 2, 3] - body[:, 2, 3])[:, None]
        chosen = (valid > 0) & ok[:, None] & (ix >= 0) & (ix < 40) & (iy >= 0) & (iy < 30)
        # A miss contributes -inf anywhere. Spread neutral writes across bins
        # instead of sending all unknown pixels to one contended atomic.
        idx = torch.where(chosen, ix * 30 + iy, self._identity)
        out = torch.full_like(h, -torch.inf)
        out.scatter_reduce_(1, idx, h.masked_fill(~chosen, -torch.inf), reduce="amax")
        known = torch.isfinite(out)
        return torch.stack((out.masked_fill(~known, 0), known.float()), 1).view(-1, 2, 40, 30), timing


class HeadToF(TensorToF):
    """Keep the original single head raycaster. Only the critic sees clean optical poses."""

    def __init__(self, cfg, n, device, corrupt=True):
        super().__init__(cfg, n, device)
        self.pitch_deg = cfg["camera"]["pitch_deg"]
        self.visual = cfg.get(
            "visual_dr_t1v2", cfg.get("toy", {}).get("domain_randomization", {}).get("visual", {})
        )
        self.corrupt = corrupt
        # Possible delivery ticks come from static configuration, never a GPU
        # readback. The actual choice stays per robot and per reset as before.
        self._delays = {0}
        if corrupt:
            if "heavy" in self.visual:
                self._delays = {
                    round(ms / 20) for level in ("light", "heavy") for ms in self.visual[level]["delay_ms"]
                }
            else:
                lo, hi = self.visual["delay_range_s"]
                self._delays = set(range(round(lo / 0.02), round(hi / 0.02) + 1))
        self.max_lag = max(self._delays)
        self._has_unreset = True  # A row not yet randomized starts with zero delay.
        self.actor = FrameBuffer(n, device, self.sensor.max_age)
        self.memory = None
        if cfg.get("foothold_control") == "spatial":
            self.memory = SpatialMemory(
                n, device, ttl_s=cfg.get("spatial_ttl_s", 6.0), max_age=self.sensor.max_age
            )
        self.critic = FrameBuffer(n, device, self.sensor.max_age)
        self.lag = torch.zeros(n, dtype=torch.long, device=device)
        self.params = torch.zeros(n, 11, device=device)
        self.jitter = torch.eye(3, device=device).repeat(n, 1, 1)
        self.total_steps = 0
        self.pending = []
        # Opt in only for the one-lane player. No raw image copies in training.
        self.play_depth = None
        self._rand = lambda *shape: torch.rand(shape, device=self.device, generator=self.rng)
        self.sensor._chunk = 128 if self.device.type == "cuda" else 16

    def restart(self):
        super().restart()
        self.pending.clear()

    def reset(self, ids, heavy=0.3):
        super().reset(ids)
        if len(ids) == self.n:
            self._has_unreset = False
        self.actor.reset(ids)
        if self.play_depth is not None:
            self.play_depth.reset()
        if self.memory is not None:
            self.memory.reset(ids, now=self._now)
        self.critic.reset(ids)
        for *_, valid in self.pending:
            valid[ids] = False
        if not self.corrupt:
            return
        cfg = self.visual
        n = len(ids)
        u = self._rand(n, 11)
        p = u * 2 - 1
        if "heavy" in cfg:
            high = u[:, 10] < heavy
            ramp = min(1.0, self.total_steps / max(1, cfg["ramp_control_steps"]))
            p[:, :3] *= cfg["extrinsic_xyz_m"]
            p[:, 3:6] *= torch.deg2rad(p.new_tensor(cfg["extrinsic_rpy_deg"]))
            for category, mask, factor in [("light", ~high, 1.0), ("heavy", high, ramp)]:
                profile = cfg[category]
                params = p.new_tensor(
                    [
                        profile[k]
                        for k in ("depth_scale_err", "range_noise_max_m", "drop_prob_max", "hole_area_max")
                    ]
                )
                values = torch.cat((2 * u[:, 6:7] - 1, u[:, 7:10]), 1) * params * factor
                p[:, 6:10] = torch.where(mask[:, None], values, p[:, 6:10])
                delays = p.new_tensor(profile["delay_ms"])
                delay = delays[(self._rand(n) * len(delays)).long()]
                self.lag[ids] = torch.where(mask, (delay / 20).round().long(), self.lag[ids])
        else:
            p[:, :3] *= p.new_tensor(cfg["pos_noise_xyz"])
            p[:, 3:6] = 0
            lo, hi = cfg["pitch_deg_range"]
            p[:, 4] = torch.deg2rad(lo + u[:, 4] * (hi - lo) - self.pitch_deg)
            p[:, 6] *= cfg["global_offset_noise"]
            p[:, 7] = u[:, 7] * cfg["gaussian_noise_c_range"]
            p[:, 8:10] = 0
            lo, hi = cfg["delay_range_s"]
            self.lag[ids] = torch.randint(
                round(lo / 0.02), round(hi / 0.02) + 1, (n,), generator=self.rng, device=self.device
            )
        self.params[ids] = p
        self.jitter[ids] = self.optical.T @ rotation(p[:, 3:6]) @ self.optical

    def corrupt_frame(self, depth, camera):
        p = self.params
        cfg = self.visual
        cam = camera.clone()
        cam[:, :3, 3] += (camera[:, :3, :3] @ self.optical.T @ p[:, :3, None]).squeeze(-1)
        cam[:, :3, :3] = camera[:, :3, :3] @ self.jitter
        valid = torch.isfinite(depth) & (depth >= self.sensor.min_depth) & (depth <= self.sensor.max_depth)
        z = depth.masked_fill(~valid, 0.0)
        noise = torch.randn(z.shape, device=z.device, generator=self.rng)
        if "heavy" in cfg:
            z = z * (1 + p[:, 6, None, None] + noise * p[:, 7, None, None] / 6)
            valid &= self._rand(*z.shape) >= p[:, 8, None, None]
            size = p[:, 9].sqrt()[:, None, None]
            y = torch.arange(self.height, device=z.device)[None, :, None] / self.height
            x = torch.arange(self.width, device=z.device)[None, None, :] / self.width
            start = self._rand(self.n, 2, 1, 1) * (1 - size[:, None])
            valid &= ~(
                (x >= start[:, 0]) & (x < start[:, 0] + size) & (y >= start[:, 1]) & (y < start[:, 1] + size)
            )
        else:
            if cfg["enable_edge_noise"]:
                r = cfg["edge_dilation_radius"]
                edge = F.max_pool2d(z[:, None], 3, 1, 1) + F.max_pool2d(-z[:, None], 3, 1, 1)
                edge = F.max_pool2d(edge, 2 * r + 1, 1, r)[:, 0] > cfg["edge_gradient_threshold"]
                valid &= ~(edge & (self._rand(*z.shape) < cfg["edge_noise_probability"]))
            if cfg["enable_hole_noise"]:
                k = max(1, cfg["hole_scale"])
                holes = F.interpolate(
                    self._rand(self.n, 1, self.height // k, self.width // k),
                    z.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
                valid &= ~(
                    (holes[:, 0] > cfg["hole_threshold"])
                    & (self._rand(self.n, 1, 1) < cfg["hole_probability"])
                )
            z = z + p[:, 6, None, None] + noise * z * p[:, 7, None, None]
        return z.masked_fill(~valid, 0), cam

    def recall(self, body, now, grid, timing, **schedule):
        """Share precisely the same odometric preprocessor in sim and replay."""
        if self.memory is None:
            return grid
        return self.memory.fuse(
            self.actor.grid, self.actor.pose, self.actor.stamp, body, now, grid, timing, **schedule
        )

    def raster(self, depth, camera, body, stamp):
        self.sensor.reset()
        self.sensor.push(depth, camera, stamp)
        return self.sensor.observe(body, stamp)[0]

    @torch.no_grad()
    def sample(self, source, body, camera, truth):
        self._tick += 1
        self.total_steps += 1
        self._now.fill_(self._tick * 0.02)
        view = None
        if self._tick % 5 == 0:
            depth, extrinsic = source()
            valid = torch.ones_like(self.lag, dtype=torch.bool)
            clean = self.raster(depth, extrinsic, truth, self._now)
            self.critic.push(clean, truth, self._now, valid)
            # Already in the current yaw frame. The critic does not use timing.
            self.critic.fresh.zero_()
            if self.corrupt:
                depth, camera = self.corrupt_frame(depth, camera)
            grid = self.raster(depth, camera, body, self._now)
            if self.memory is not None:
                # The current view and a future delayed write use identical
                # odometric cell indices. Cache only the pending packet's pair.
                view = self.memory.crop_address(body)
            if self.play_depth is not None:
                self.play_depth.capture(self._tick, depth)
            self.pending.append((self._tick, grid, body, view, valid))
        else:
            clean = self.critic.observe(truth, self._now)[0]

        deliveries = 0
        address = None
        for tick, grid, pose, indices, valid in self.pending:
            delay = self._tick - tick
            if delay in self._delays or (delay == 0 and self._has_unreset):
                self.actor.push(grid, pose, tick * 0.02, valid & (self.lag == delay))
                address = indices
                deliveries += 1
        self.pending = [packet for packet in self.pending if self._tick - packet[0] < self.max_lag]
        grid, timing = self.actor.observe(body, self._now)
        # Multiple exposures can mature together for delay sets like {0, 5}.
        # Fall back to the per-row actor pose in that case, never the latest pose.
        fused = self.recall(
            body, self._now, grid, timing, delivery=deliveries > 0,
            exposure_address=address if deliveries == 1 else None, view_address=view,
        )
        return fused, timing, clean
