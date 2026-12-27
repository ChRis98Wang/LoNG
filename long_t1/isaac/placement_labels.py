"""Training-only T1 candidate labels from static toy geometry and the present pose.

The lookup tables use lane coordinates. Foot order is FL, FR, RL, RR. The
policy does not need these tables or the simulator measurements at inference.
"""

import numpy as np
import torch
from torch import Tensor

_STEP = 0.0025
_LIMIT = 0.08
_JITTER = 0.01
_FRONT_RADIUS = 0.022
_WHEEL_RADIUS = 0.070
_HALF_WIDTH = 0.015


def _intersection_probability(gap):
    """Area of the intersecting set under uniform, independent +/-10 mm XY errors.

    Integrate over an 8x8 window of 2.5 mm cells. Anti-alias each cell
    using the signed distance at its centre (interpolated from the corners).
    Taking the union before integration avoids counting overlaps twice.
    """
    centre = (gap[:-1, :-1] + gap[1:, :-1] + gap[:-1, 1:] + gap[1:, 1:]) * 0.25
    area = np.clip(0.5 - centre / _STEP, 0, 1)
    half = round(_JITTER / _STEP)
    width = 2 * half
    # A summed-area table computes every window without copying 64 samples per query.
    integral = np.zeros_like(gap, dtype=np.float64)
    np.cumsum(area, axis=1, dtype=np.float64, out=integral[1:, 1:])
    np.cumsum(integral, axis=0, out=integral)
    strip = integral[width:] - integral[:-width]
    result = np.zeros_like(gap)
    result[half:-half, half:-half] = (strip[:, width:] - strip[:, :-width]) / width**2
    return result


def _rasterize(boxes, origin, shape, wheel, swing):
    """Rasterize only the neighbourhood of each solid AABB at construction."""
    radius = _WHEEL_RADIUS if wheel else _FRONT_RADIUS
    gap = np.full(shape, _LIMIT, dtype=np.float32)
    ceiling = np.full(shape, -np.inf, dtype=np.float32) if swing else None
    for cx, cy, hx, hy, top in boxes:
        # At floor contact the foot centre is one radius above the floor.
        # Low toys intersect a smaller chord of the sphere or wheel.
        reach = np.sqrt(max(0.0, radius**2 - max(radius - top, 0.0) ** 2))
        centre = np.array([cx, cy])
        extent = np.array([hx, hy]) + radius + _LIMIT
        x0, y0 = np.floor((centre - extent - origin) / _STEP).astype(int)
        x1, y1 = np.ceil((centre + extent - origin) / _STEP).astype(int) + 1
        x = origin[0] + np.arange(x0, x1)[:, None] * _STEP
        y = origin[1] + np.arange(y0, y1)[None, :] * _STEP
        dx, dy = np.abs(x - cx) - hx, np.abs(y - cy) - hy
        if ceiling is not None:
            # Highest centre z that intersects a toy at this xy. The wheel
            # is a disc in XZ times an interval along the lane Y axis.
            radial2 = np.maximum(dx, 0) ** 2
            if wheel:
                radial2 = np.where(dy <= _HALF_WIDTH, radial2, np.inf)
            else:
                radial2 = radial2 + np.maximum(dy, 0) ** 2
            z = np.where(radial2 <= radius**2, top + np.sqrt(np.maximum(radius**2 - radial2, 0)), -np.inf)
            patch = ceiling[x0:x1, y0:y1]
            np.maximum(patch, z, out=patch)
        # Signed horizontal distance to the floor-contact collision region:
        # rounded rectangle for a front sphere, rectangle for a rear wheel.
        if wheel:
            dx, dy = dx - reach, dy - _HALF_WIDTH
        distance = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0)
        if not wheel:
            distance -= reach
        patch = gap[x0:x1, y0:y1]
        np.minimum(patch, distance, out=patch)
    return gap.clip(-_LIMIT, _LIMIT), ceiling


class PlacementLabels:
    """Batched analytic footprint supervision with a shared static raster per lane.

    Channels are landing intersection probability and signed XY clearance in
    metres, clipped to +/-80 mm. Inside overlapping obstacles the minimum
    per-box distance measures the deepest individual penetration. For swing,
    channel 2 also accounts for collisions on a nominal lifted trajectory.
    With whole_leg=True use the V19 three-channel yaw-aligned leg envelope
    including front shanks, rear axle housings and shanks. Its probability
    models uniform normal error and its path channel includes the endpoint.
    These are geometric proxies, not observed contact forces or future events.
    """

    def __init__(self, boxes: Tensor, device, method: str, *, whole_leg=False):
        if method not in {"probability", "clearance", "direct", "swing"}:
            raise ValueError(f"Unknown placement method {method!r}")
        if boxes.device.type != "cpu" or boxes.ndim != 3 or boxes.size(-1) != 5:
            raise ValueError("Expected CPU lane boxes [levels, toys, 5]")
        lanes = boxes.detach().numpy().astype(np.float64)
        lanes = [lane[lane[:, 4] > 0] for lane in lanes]
        self.leg_geometry = None
        if whole_leg:
            from .leg_geometry import LegGeometry

            self.leg_geometry = LegGeometry(lanes, device)
            # Match the existing three-channel empty-lane fast path.
            self.ceilings = self.leg_geometry.fields
            return
        # Lane-local bounds keep storage independent of world spacing and env count.
        # The outside border is guaranteed to have zero occupancy and maximum gap.
        pad = _WHEEL_RADIUS + _LIMIT + _JITTER + 2 * _STEP
        lower = np.zeros((len(lanes), 2))
        upper = np.zeros_like(lower)
        for i, lane in enumerate(lanes):
            if len(lane):
                lower[i] = (lane[:, :2] - lane[:, 2:4]).min(0)
                upper[i] = (lane[:, :2] + lane[:, 2:4]).max(0)
        origins = np.floor((lower - pad) / _STEP) * _STEP
        shape = tuple(np.ceil((upper + pad - origins) / _STEP).astype(int).max(0) + 1)
        self.nx, self.ny = map(int, shape)
        dims = (len(lanes), 2, *shape)
        fields = np.empty((*dims, 2), dtype=np.float16)
        ceilings = np.empty(dims, dtype=np.float16) if method == "swing" else None
        for i, lane in enumerate(lanes):
            for wheel in (0, 1):
                gap, ceiling = _rasterize(lane, origins[i], shape, wheel, ceilings is not None)
                fields[i, wheel, ..., 0] = _intersection_probability(gap)
                fields[i, wheel, ..., 1] = gap
                if ceilings is not None:
                    ceilings[i, wheel] = ceiling
        # Fetch each adjacent pair of fp16 labels with one four-byte load.
        # view(dtype) reinterprets the bits, it does not round the labels to ints.
        self.fields = torch.from_numpy(fields).view(torch.int32).reshape(-1).to(device)
        self.origins = torch.as_tensor(origins, device=device, dtype=torch.float32)
        self.kinds = torch.tensor([0, 0, 1, 1], device=device, dtype=torch.int32).view(1, 4, 1)
        self.corners = torch.tensor([0, 1, self.ny, self.ny + 1], device=device, dtype=torch.int32)
        self.ceilings = None
        if ceilings is not None:
            self.ceilings = torch.from_numpy(ceilings.reshape(-1)).to(device)
            self.radii = torch.tensor([_FRONT_RADIUS] * 2 + [_WHEEL_RADIUS] * 2, device=device).view(1, 4, 1, 1)
            self.times = torch.arange(1, 8, device=device, dtype=torch.float32) / 8
            self.lift = 4 * 0.065 * self.times * (1 - self.times)

    def _landing(self, base, x, y):
        # Bilinear interpolation in a single map. Keep interpolation in fp32.
        x, y = x.clamp(0, self.nx - 1), y.clamp(0, self.ny - 1)
        ix, iy = x.int().clamp_max_(self.nx - 2), y.int().clamp_max_(self.ny - 2)
        start = base + ix * self.ny + iy
        indices = start[..., None] + self.corners
        packed = self.fields.index_select(0, indices.flatten())
        values = packed.view(torch.float16).view(*indices.shape, 2).float()
        left, right = torch.lerp(
            values[..., ::2, :], values[..., 1::2, :], (y - iy)[..., None, None]
        ).unbind(-2)
        result = torch.lerp(left, right, (x - ix)[..., None])
        # +/-0.08 round outward in fp16.
        result[..., 1].clamp_(-_LIMIT, _LIMIT)
        return result

    @torch.no_grad()
    def __call__(self, levels: Tensor, pos: Tensor, yaw: Tensor, feet: Tensor, candidates: Tensor) -> Tensor:
        """Map horizontal body-frame candidates [N,4,K,2] into lane coordinates."""
        if self.leg_geometry is not None:
            return self.leg_geometry(levels, pos, yaw, feet, candidates)
        origin = self.origins[levels]
        base = (2 * levels.int()[:, None, None] + self.kinds) * (self.nx * self.ny)
        u, v = candidates.float().unbind(-1)
        c, s = yaw.float().cos()[:, None, None], yaw.float().sin()[:, None, None]
        px, py = (pos[:, :2].float() - origin).unbind(-1)
        x = (px[:, None, None] + c * u - s * v) / _STEP
        y = (py[:, None, None] + s * u + c * v) / _STEP
        labels = self._landing(base, x, y)
        if self.ceilings is None:
            return labels

        # Seven interior samples from the measured centre to the candidate.
        # Nearest lookup avoids blending through a vertical wheel sidewall.
        # It rounds each axis by <=1.25 mm and may miss between-sample contacts.
        start = (feet[:, :, :2].float() - origin[:, None, :]) / _STEP
        ix = torch.lerp(start[:, :, 0, None, None], x[..., None], self.times).round_().int()
        iy = torch.lerp(start[:, :, 1, None, None], y[..., None], self.times).round_().int()
        sz = torch.lerp(feet[:, :, 2, None, None].float(), self.radii, self.times) + self.lift
        indices = base[..., None] + ix.clamp_(0, self.nx - 1) * self.ny + iy.clamp_(0, self.ny - 1)
        ceiling = self.ceilings.index_select(0, indices.flatten()).view_as(indices)
        hit = (sz <= ceiling).any(dim=-1)
        risk = torch.where(hit, 1.0, labels[..., 0])
        return torch.cat((labels, risk[..., None]), dim=-1)
