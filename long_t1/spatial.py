"""Short-term local terrain recall using only the head ToF and leg odometry."""

import math

import torch
from torch import Tensor


class SpatialMemory:
    """One bounded, odometry-aligned height cache per robot, outside the policy.

    Write the exposure grid once, in its estimated capture pose. Query it directly
    in the current yaw frame at every control tick. Neither the displayed crop nor
    a previous query is ever used to refresh memory. A 4 m modulo-addressed square
    is larger than the diagonal of an exposure. Exact integer cell tags prevent
    wraparound from copying a previously seen obstacle into a different location.

    Input and output grids follow FrameBuffer: [N, 2, 40, 30], 5 cm cells, height
    relative to the nominal floor and a support channel. Current observations
    have support 1, recalled observations decay linearly to 0 at expiry. Support
    is age-based evidence, not a calibrated probability of safety or collision.
    """

    SIDE = 80
    CELLS_PER_M = 20

    def __init__(self, n: int, device, ttl_s: float = 6.0, max_age: float = 0.30):
        if n < 1 or not (math.isfinite(ttl_s) and 0 < max_age <= ttl_s):
            raise ValueError("Expected n >= 1 and 0 < max_age <= ttl_s < infinity")
        self.n, self.ttl_s, self.max_age = n, ttl_s, max_age
        x, y = torch.meshgrid(
            torch.arange(40, device=device),
            torch.arange(30, device=device),
            indexing="ij",
        )
        centres = (
            torch.stack((x.flatten() - 7.5, y.flatten() - 14.5), -1) / self.CELLS_PER_M
        )
        self._xy = centres[None].expand(n, -1, -1)
        # Discard masked writes in a small set of unreachable slots. Using many
        # sinks avoids a single heavily contended GPU atomic for empty frames.
        self._sink = self.SIDE**2 + torch.arange(1200, device=device) % 64
        shape = (n, self.SIDE**2 + 64)
        self._tag = torch.zeros(shape, device=device, dtype=torch.int64)
        self._z = torch.zeros(shape, device=device)
        self._time = torch.full(shape, -torch.inf, device=device, dtype=torch.float64)
        self._since = torch.full((n,), -torch.inf, device=device, dtype=torch.float64)
        self._packet = self._since.clone()
        self._last_valid = self._since.clone()

    @torch.no_grad()
    def reset(self, ids, now=None):
        """Invalidate only selected rows. An optional cutoff rejects late old packets."""
        self._time[ids] = -torch.inf
        self._packet[ids] = -torch.inf
        self._last_valid[ids] = -torch.inf
        self._since[ids] = -torch.inf if now is None else now

    def _address(self, pose, xy):
        # Both capture and current poses are yaw-only transforms from leg odometry.
        world = torch.baddbmm(pose[:, None, :2, 3], xy, pose[:, :2, :2].transpose(1, 2))
        ix, iy = world.mul_(self.CELLS_PER_M).floor_().long().unbind(-1)
        slot = (ix % self.SIDE) * self.SIDE + iy % self.SIDE
        tag = (ix << 32) | (iy & 0xFFFFFFFF)
        return slot, tag

    def crop_address(self, pose):
        """The same immutable index pair serves a view now and its delayed write."""
        return self._address(pose, self._xy)

    @torch.no_grad()
    def query(self, body: Tensor, now, xy: Tensor) -> tuple[Tensor, Tensor]:
        """Sample local XY metres [N,...,2], including behind the policy crop.

        Return height in metres and support, both [N,...]. Unknown, expired and
        unavailable samples are (0, 0). An observed flat floor has positive support.
        """
        if xy.ndim < 2 or xy.size(0) != self.n or xy.size(-1) != 2:
            raise ValueError("Expected body-local xy [N,...,2]")
        points = xy.reshape(self.n, -1, 2)
        mask = torch.isfinite(points).all(-1)
        height, support = self._read(body, now, self._address(body, points), mask)
        return height.reshape(xy.shape[:-1]), support.reshape(xy.shape[:-1])

    def _read(self, body, now, address, point_mask=None):
        slot, tag = address
        now_col = now[..., None] if isinstance(now, Tensor) else now
        age = now_col - self._time.gather(1, slot)
        lag = now - self._last_valid
        height = self._z.gather(1, slot) - body[:, 2, 3:4]
        valid = (self._tag.gather(1, slot) == tag) & (age >= 0) & (age < self.ttl_s)
        valid &= (
            (lag >= 0) & (lag <= self.max_age) & torch.isfinite(body).all((1, 2))
        )[:, None]
        if point_mask is not None:
            valid &= point_mask
        valid &= torch.isfinite(height)
        support = 1.0 - age.float() / self.ttl_s
        return height.masked_fill_(~valid, 0), support.masked_fill_(~valid, 0)

    def _insert(self, take, exposure, pose, stamp, address):
        self._packet.copy_(torch.where(take, stamp, self._packet))
        # CPU can compact the delivered rows cheaply. A CUDA nonzero() would
        # synchronize, so GPU uses a fixed shape and the per-row sink slots.
        rows = None
        if take.device.type == "cpu":
            rows = take.nonzero().flatten()
            if not rows.numel():
                return
            exposure = exposure.index_select(0, rows)
            stamp = stamp.index_select(0, rows)
            pose = pose.index_select(0, rows)
            take = take.index_select(0, rows)
        h, seen = exposure.flatten(2).unbind(1)
        z = h + pose[:, 2, 3:4]
        write = take[:, None] & (seen > 0) & torch.isfinite(seen) & torch.isfinite(z)
        if address is None:
            slot, tag = self._address(pose, self._xy[: pose.size(0)])
        elif rows is not None:
            slot, tag = (a.index_select(0, rows) for a in address)
        else:
            slot, tag = address
        slot = torch.where(write, slot, self._sink)
        z.masked_fill_(~write, 0)
        if rows is None:
            self._last_valid.copy_(torch.where(write.any(1), stamp, self._last_valid))
            heights, tags, times = self._z, self._tag, self._time
        else:
            self._last_valid[rows] = torch.where(
                write.any(1), stamp, self._last_valid[rows]
            )
            slot += rows[:, None] * self._z.size(1)
            heights, tags, times = (
                a.view(1, -1) for a in (self._z, self._tag, self._time)
            )
        # Ignore all old heights at touched cells. Duplicate bins from a
        # single exposure have identical tags and stamps, and retain max Z.
        slot = slot.reshape(heights.size(0), -1)
        heights.scatter_reduce_(
            1, slot, z.reshape_as(slot), reduce="amax", include_self=False
        )
        tags.scatter_(1, slot, tag.masked_fill(~write, 0).reshape_as(slot))
        times.scatter_(1, slot, stamp[:, None].expand_as(z).reshape_as(slot))

    @torch.no_grad()
    def fuse(
        self,
        exposure: Tensor,
        pose: Tensor,
        stamp: Tensor,
        body: Tensor,
        now,
        grid: Tensor,
        timing: Tensor,
        *,
        delivery=True,
        exposure_address=None,
        view_address=None,
    ) -> Tensor:
        """Insert fresh original actor bins, then fill holes in its current view.

        Call after FrameBuffer.observe. Pass buffer.grid, buffer.pose, buffer.stamp,
        current odometry pose, time, and the two outputs of observe, respectively.
        Packet stamps and 'now' share a monotonic seconds clock. The sensor timing
        features remain unchanged and reflect only the physical camera.
        The simulated packet scheduler can exclude impossible delivery ticks
        and reuse the indices computed at exposure. Neither flag is data-driven.
        """
        stamp = stamp.to(dtype=self._time.dtype)
        lag = now - stamp
        usable = (lag >= 0) & (lag <= self.max_age) & (stamp >= self._since)
        usable &= torch.isfinite(pose).all((1, 2))
        fresh = timing[:, 1] > 0
        take = fresh & usable & (stamp > self._packet)
        if delivery:
            self._insert(take, exposure, pose, stamp, exposure_address)
        if view_address is None:
            view_address = self.crop_address(body)
        memory_z, support = self._read(body, now, view_address)
        current, mask = grid.flatten(2).unbind(1)
        live = (
            usable
            & (take | (~fresh & (stamp == self._packet)))
            & torch.isfinite(body).all((1, 2))
        )
        known = (
            live[:, None] & (mask > 0) & torch.isfinite(mask) & torch.isfinite(current)
        )
        return torch.stack(
            (torch.where(known, current, memory_z), support.masked_fill_(known, 1.0)), 1
        ).view_as(grid)
