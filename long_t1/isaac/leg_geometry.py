"""Training-only V19 swept T1 proxy. All positions and distances in metres.

The hull follows the measured foot centre and the current body yaw. Its shape
uses home-pose cylinder sections from t1.xml, held fixed relative to the foot.
This approximates a nominal swing, not IK, link-pose prediction or force.
"""

import numpy as np
import torch

_XY = 0.004
_DZ = 0.005
_LIMIT = 0.08
_JITTER = 0.010


def _sections():
    """Lower envelopes as horizontal discs (x, y, bottom z, radius) in mm.

    z is measured from the sole plane. Discs represent overlapping slices,
    not extra physics shapes. Near corners this can over- or underestimate
    the actual cylinder by several mm. Front +X is forward, +Y is left.
    """
    # Ball radius 22. The 30 x 100 mm (radius x length) tilted shank
    # cylinder first touches at x=-33.25, z=40.05 behind the ball centre.
    front = [
        (0, 0, 0, 12),
        (0, 0, 5, 19),
        (0, 0, 15, 22),
        (-33, 0, 40, 6),
        (-24, 0, 55, 20),
        (-35, 0, 60, 13),
        (-22, 0, 65, 27),
    ]
    for side in (-1, 1):
        front.extend(
            [
                (-30, side * 13, 45, 10),
                (-27, side * 15, 50, 14),
                (-21, side * 12, 60, 19),
            ]
        )
    # Wheel radius 70, width 30. Horizontal reach increases with toy height.
    wheel = [(0, 0, 0, 15)]
    for x, z in ((15, 0), (30, 5), (42, 15), (50, 30), (55, 45)):
        wheel.extend([(-x, 0, z, 15), (x, 0, z, 15)])

    def rear(inward):
        # The axle housing is a separate 40 x 50 mm cylinder on KNEE_Link.
        # Its centre is 58.415 mm inboard. Both wheel and axle are centred
        # 70 mm above the floor. The main shank starts higher (124.26 mm).
        y = inward * 58.415
        axle = [(0, y + dy, 30, 10) for dy in (-15, 0, 15)]
        for sign in (-1, 1):
            axle.extend([(sign * 10, y, 35, 21), (sign * 15, y, 45, 25)])
        shank = [
            (x, inward * 43.415, z, r)
            for x, z, r in (
                (-81, 125, 12),
                (-100, 145, 20),
                (-130, 175, 20),
                (-160, 205, 20),
                (-187, 235, 20),
            )
        ]
        return wheel + axle + shank

    shapes = [front, front, rear(-1), rear(1)]
    # A negative radius keeps padded cells out of all minimum reductions.
    return (
        np.array(
            [s + [(0, 0, 0, -1000)] * (len(shapes[-1]) - len(s)) for s in shapes],
            dtype=np.float32,
        )
        / 1000
    )


def _link_probes():
    """Cylinder surfaces in the KNEE_Link frames for the proximity reward."""
    from xml.etree import ElementTree as ET

    from .world import ASSET, LEGS

    xml = ET.parse(ASSET.with_suffix(".xml"))
    probes = []
    # Four lower legs and then two rear axle housings. Include both cap centres.
    for leg, index in [(k, 0) for k in LEGS] + [(k, 1) for k in LEGS[2:]]:
        node = xml.find(
            f".//body[@name='{leg}_KNEE_Link']/geom[@name='{leg}_knee_{index}']"
        )
        if node is None or node.get("type") != "cylinder":
            raise ValueError(f"Missing T1 cylinder for {leg} knee {index}")
        radius, half = np.fromstring(node.get("size"), sep=" ")
        centre = np.fromstring(node.get("pos"), sep=" ")
        q = np.fromstring(node.get("quat", "1 0 0 0"), sep=" ")
        q /= np.linalg.norm(q)
        angle, z = np.meshgrid(np.arange(16) * (np.pi / 8), np.linspace(-half, half, 7))
        points = np.stack(
            (radius * np.cos(angle), radius * np.sin(angle), z), -1
        ).reshape(-1, 3)
        points = np.vstack((points, (0, 0, half), (0, 0, -half)))
        v = np.cross(q[1:], points)
        probes.append(centre + points + 2 * (q[0] * v + np.cross(q[1:], v)))
    return np.array(probes, dtype=np.float32)


def _atlas(lanes):
    """Signed XY distance to the nearest toy that reaches each z slice.

    Rasterize each box once at its top, then propagate minima downward. A
    final empty layer handles all heights above the tallest toy. Neither
    table size nor construction depends on the number of parallel actors.
    """
    pad = _LIMIT + 0.03 + 2 * _XY
    lower = np.zeros((len(lanes), 2))
    upper = lower.copy()
    highest = 0.0
    for i, lane in enumerate(lanes):
        if len(lane):
            lower[i] = (lane[:, :2] - lane[:, 2:4]).min(0)
            upper[i] = (lane[:, :2] + lane[:, 2:4]).max(0)
            highest = max(highest, float(lane[:, 4].max()))
    origins = np.floor((lower - pad) / _XY) * _XY
    nx, ny = np.ceil(((upper + pad - origins) / _XY).max(0)).astype(int) + 1
    nz = int(np.floor(highest / _DZ + 1e-6)) + 2
    grid = np.empty((len(lanes), nz, nx, ny), dtype=np.float16)
    for i, lane in enumerate(lanes):
        layer = np.full((nz, nx, ny), pad, np.float32)
        for cx, cy, hx, hy, top in lane:
            x, y = (np.array([cx, cy]) - origins[i]) / _XY
            sx, sy = (np.array([hx, hy]) + pad) / _XY
            a, b = max(0, int(x - sx)), min(nx, int(x + sx) + 2)
            c, d = max(0, int(y - sy)), min(ny, int(y + sy) + 2)
            dx = np.abs(np.arange(a, b)[:, None] - x) * _XY - hx
            dy = np.abs(np.arange(c, d)[None, :] - y) * _XY - hy
            distance = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0))
            distance += np.minimum(np.maximum(dx, dy), 0)
            patch = layer[int(np.floor(top / _DZ + 1e-6)), a:b, c:d]
            np.minimum(patch, distance, out=patch)
        for z in range(nz - 2, -1, -1):
            np.minimum(layer[z], layer[z + 1], out=layer[z])
        grid[i] = layer
    return origins, grid


class LegGeometry:
    """A shared height-sliced atlas queried by every foot in parallel."""

    def __init__(self, lanes, device):
        origins, grid = _atlas(lanes)
        if grid.size >= 2**31:
            raise ValueError("T1 geometry atlas exceeds int32 index range")
        _, self.nz, self.nx, self.ny = grid.shape
        self.origins = torch.tensor(origins, device=device, dtype=torch.float32)
        self.fields = torch.from_numpy(grid).flatten().to(device)
        self.sections = torch.from_numpy(_sections()).to(device)
        self.probes = torch.from_numpy(_link_probes()).to(device)
        self.drops = 0.010 * torch.arange(5, device=device, dtype=torch.float32)
        self.radii = torch.tensor([0.022, 0.022, 0.07, 0.07], device=device)
        self.times = torch.arange(1, 9, device=device, dtype=torch.float32) / 8
        self.lift = 4 * 0.065 * self.times * (1 - self.times)

    @torch.no_grad()
    def link_clearance(self, levels, centres, rotation):
        """Measured post-action poses, expressed in the unshifted layout frame.

        Probe each surface against nested height slices down to the 40 mm
        warning distance. This is a dense reward approximation only. Measured
        contact forces alone decide collisions and termination.
        """
        local = centres[:, :, None] + self.probes @ rotation.transpose(-1, -2)
        x, y = (local[..., :2] - self.origins[levels, None, None]).unbind(-1)
        ix = (x / _XY).round_().clamp_(0, self.nx - 1).int()
        iy = (y / _XY).round_().clamp_(0, self.ny - 1).int()
        iz = (
            ((local[..., 2:3] - self.drops) / _DZ).round_().clamp_(0, self.nz - 1).int()
        )
        offset = (levels.int()[:, None, None, None] * self.nz + iz) * self.nx * self.ny
        index = offset + (ix * self.ny + iy)[..., None]
        xy = (
            self.fields.index_select(0, index.flatten())
            .view_as(index)
            .float()
            .clamp_min_(0)
        )
        d = (xy.square_() + self.drops.square()).amin((-1, -2)).sqrt()
        return torch.cat((d[:, :2], torch.minimum(d[:, 2:4], d[:, 4:])), -1)

    @torch.no_grad()
    def __call__(self, levels, pos, yaw, feet, candidates):
        """First seven samples interpolate from the actual centres, last is landing.

        A common vertical translation relative to sole height moves each leg's
        entire proxy. Source contacts at t=0 are excluded. The nearest-voxel
        query rounds XY by up to 2 mm per axis and Z by up to 2.5 mm.
        """
        origin = self.origins[levels]
        px, py = (pos[:, :2].float() - origin).unbind(-1)
        fx, fy = (feet[..., :2].float() - origin[:, None]).unbind(-1)
        u, v = candidates.float().unbind(-1)
        c, s = yaw.float().cos()[:, None, None], yaw.float().sin()[:, None, None]
        x = px[:, None, None] + c * u - s * v
        y = py[:, None, None] + s * u + c * v
        x = torch.lerp(fx[..., None, None], x[..., None], self.times)
        y = torch.lerp(fy[..., None, None], y[..., None], self.times)
        z = (feet[..., 2].float() - self.radii)[..., None] * (
            1 - self.times
        ) + self.lift
        dx, dy, bottom, radius = self.sections.unbind(-1)
        # Z is shared by all K candidates. Work scales with the fixed proxy
        # size, never the number of toys in the lane.
        iz = (
            ((z[..., None] + bottom[:, None]) / _DZ)
            .round_()
            .clamp_(0, self.nz - 1)
            .int()
        )
        base = (levels.int()[:, None, None, None] * self.nz + iz) * self.nx * self.ny

        def axis(path, offset, count):
            coords = path[..., None] + offset[:, :, None, None]
            return coords.div_(_XY).round_().clamp_(0, count - 1).int()

        index = axis(x, c * dx - s * dy, self.nx)
        index.mul_(self.ny).add_(base[:, :, None])
        index.add_(axis(y, s * dx + c * dy, self.ny))
        distance = self.fields.index_select(0, index.flatten()).view_as(index)
        gap = (distance - radius[:, None, None]).amin(-1).clamp_(-_LIMIT, _LIMIT)
        # Uniform +/-10 mm normal error at the nearest boundary. Use maximum
        # risk over time, not a product assuming independent path samples.
        risk = (0.5 - gap / (2 * _JITTER)).clamp_(0, 1)
        return torch.stack((risk[..., -1], gap[..., -1], risk.amax(-1)), -1)
