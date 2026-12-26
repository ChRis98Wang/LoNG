"""Q1 static leg geometry, projected sole area, and bounded inverse kinematics."""

from dataclasses import asdict, dataclass
from xml.etree import ElementTree

import numpy as np
import torch
from torch import nn

from q1_core.course import clip_rectangle, shoelace

SIDES = ("left", "right")
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
SOFT_MARGIN = 0.015


def _xml_vector(node, key, default):
    return tuple(map(float, node.get(key, default).split()))


def _quat_rotation(wxyz):
    w, x, y, z = np.asarray(wxyz) / np.linalg.norm(wxyz)
    return np.asarray([
        [1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)],
        [2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x)],
        [2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)],
    ]).tolist()


@dataclass(frozen=True)
class RobotSpec:
    """Static model fields only. Joint vectors follow q1_core.JOINTS."""

    joints: tuple
    nominal: list
    action_scale: list
    position_limits: list
    leg_ids: list
    links: list
    link_rotation: list
    joint_axis: list
    joint_limits: list
    sole: list
    sole_center: list

    @classmethod
    def from_xml(cls, xml_bytes, joints, nominal, action_scale, sole, sole_center=None):
        root = ElementTree.fromstring(xml_bytes)
        bodies = {b.get("name"): b for b in root.findall(".//body")}
        ids, links, rotations, axes, limits = [], [], [], [], []
        for side in SIDES:
            side_ids, side_links, side_rotations, side_axes, side_limits = [], [], [], [], []
            for leg in LEG:
                body = bodies[f"{side}_{leg}_link"]
                joint = body.find(f"joint[@name='{side}_{leg}_joint']")
                if joint is None or _xml_vector(joint, "pos", "0 0 0") != (0., 0., 0.):
                    raise ValueError("Q1 leg kinematics require one hinge at each link origin")
                if any(key in body.attrib for key in ("euler", "axisangle", "xyaxes", "zaxis")):
                    raise ValueError("Q1 static link orientation must be represented as a quaternion")
                side_ids.append(joints.index(joint.get("name")))
                side_links.append(_xml_vector(body, "pos", "0 0 0"))
                side_rotations.append(_quat_rotation(_xml_vector(body, "quat", "1 0 0 0")))
                side_axes.append(_xml_vector(joint, "axis", "0 0 1"))
                side_limits.append(_xml_vector(joint, "range", ""))
            ids.append(side_ids)
            links.append(side_links)
            rotations.append(side_rotations)
            axes.append(side_axes)
            limits.append(side_limits)
        sole = np.asarray(sole, dtype=np.float32)
        if sole.ndim != 2 or sole.shape[1] != 3 or len(sole) < 3 or not np.isfinite(sole).all():
            raise ValueError("expected ordered vertices of the planar Q1 load-bearing sole")
        if np.ptp(sole[:, 2]) > 1e-5 or shoelace(sole[:, :2]) <= 0:
            raise ValueError("Q1 sole polygon must have finite positive area and a common z")
        if sole_center is None:
            center = [*polygon_center(sole[:, :2]), sole[0, 2]]
        else:
            center = np.asarray(sole_center, dtype=np.float32)
            if center.shape != (3,) or not np.isfinite(center).all() or abs(center[2] - sole[0, 2]) > 1e-5:
                raise ValueError("specified sole center must be in the Q1 contact plane")
        if len(joints) != 22 or len(nominal) != 22 or len(action_scale) != 22 or min(action_scale) <= 0:
            raise ValueError("expected 22 Q1 joint residual centers and scales")
        limits_by_name = {node.get("name"): _xml_vector(node, "range", "")
                          for node in root.findall(".//joint") if node.get("name") in joints}
        position_limits = [limits_by_name[name] for name in joints]
        if any(len(pair) != 2 or pair[0] >= pair[1] for pair in position_limits):
            raise ValueError("expected valid joint ranges in the Q1 position controller")
        return cls(
            tuple(joints), list(map(float, nominal)), list(map(float, action_scale)),
            position_limits, ids, links, rotations, axes, limits,
            sole.tolist(), list(map(float, center)),
        )

    def dictionary(self):
        return asdict(self)


def polygon_center(xy):
    following = np.roll(xy, -1, axis=0)
    cross = xy[:, 0] * following[:, 1] - xy[:, 1] * following[:, 0]
    return ((xy + following) * cross[:, None]).sum(0) / (3 * cross.sum())


def sole_quadrature(vertices, resolution=0.014):
    """Area of each clipped square and its centroid over the actual sole polygon."""
    xy = np.asarray(vertices, dtype=np.float64)[:, :2]
    low, high = xy.min(axis=0), xy.max(axis=0)
    xs = np.linspace(low[0], high[0], int(np.ceil((high[0] - low[0]) / resolution)) + 1)
    ys = np.linspace(low[1], high[1], int(np.ceil((high[1] - low[1]) / resolution)) + 1)
    centers, weights = [], []
    for x0, x1 in zip(xs[:-1], xs[1:]):
        for y0, y1 in zip(ys[:-1], ys[1:]):
            clipped = clip_rectangle(xy, (x0, x1, y0, y1))
            area = shoelace(clipped)
            if area > 1e-12:
                centers.append(polygon_center(clipped))
                weights.append(area)
    return np.asarray(centers, np.float32), np.asarray(weights, np.float32)


def level_rotation(gravity):
    """Heading from pelvis rotation from projected gravity, with yaw removed."""
    up = -torch.nn.functional.normalize(gravity, dim=-1)
    roll = torch.atan2(up[..., 1], up[..., 2])
    pitch = torch.atan2(-up[..., 0], torch.linalg.vector_norm(up[..., 1:], dim=-1))
    cr, sr = roll.cos(), roll.sin()
    cp, sp = pitch.cos(), pitch.sin()
    zero = torch.zeros_like(cr)
    return torch.stack((cp, sp*sr, sp*cr, zero, cr, -sr, -sp, cp*sr, cp*cr), -1).unflatten(-1, (3, 3))


def yaw_rotation(yaw):
    c, s = yaw.cos(), yaw.sin()
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, zero, s, c, zero, zero, zero, one), -1).unflatten(-1, (3, 3))


def _hinge(axis, angle):
    x, y, z = axis.unbind(-1)
    zero = torch.zeros_like(x)
    cross = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).unflatten(-1, (3, 3))
    sine, cosine = angle.sin()[..., None, None], angle.cos()[..., None, None]
    eye = torch.eye(3, device=angle.device, dtype=angle.dtype)
    outer = axis[..., :, None] * axis[..., None, :]
    return cosine * eye + (1 - cosine) * outer + sine * cross


def _rotate(rotation, point):
    return (rotation @ point[..., None]).squeeze(-1)


class Legs(nn.Module):
    """Six hinges for each leg. Batched leading axes preceding [L/R, six joints]."""

    def __init__(self, spec):
        super().__init__()
        for name in ("links", "link_rotation", "joint_axis", "joint_limits", "sole", "sole_center"):
            self.register_buffer(name, torch.tensor(getattr(spec, name), dtype=torch.float32))
        self.register_buffer("leg_ids", torch.tensor(spec.leg_ids, dtype=torch.long))

    def angles(self, q):
        return q[..., self.leg_ids]

    def forward(self, angles, *, jacobian=False):
        """Sole center and rotation in pelvis axes. Optionally return the 6x6 Jacobian."""
        point = angles.new_zeros((*angles.shape[:-1], 3))
        rotation = torch.eye(3, device=angles.device, dtype=angles.dtype).expand(
            *angles.shape[:-1], 3, 3,
        )
        origins, axes = [], []
        for j in range(6):
            point = point + _rotate(rotation, self.links[:, j])
            rotation = rotation @ self.link_rotation[:, j]
            if jacobian:
                origins.append(point)
                axes.append(_rotate(rotation, self.joint_axis[:, j]))
            rotation = rotation @ _hinge(self.joint_axis[:, j], angles[..., j])
        center = point + _rotate(rotation, self.sole_center)
        if not jacobian:
            return center, rotation
        axis = torch.stack(axes, -1)
        offsets = center[..., None] - torch.stack(origins, -1)
        linear = torch.linalg.cross(axis, offsets, dim=-2)
        return center, rotation, torch.cat((linear, axis), dim=-2)

    def solve(self, seed, target, desired_rotation, *, iterations=7, travel=None,
              lower_action=None, upper_action=None, position_tolerance=.009, angle_tolerance=.09):
        """Damped Jacobian IK with hard joint bounds and final Cartesian verification."""
        limit_lo, limit_hi = self.joint_limits.unbind(-1)
        lower, upper = limit_lo + SOFT_MARGIN, limit_hi - SOFT_MARGIN
        if lower_action is not None and upper_action is not None:
            lower, upper = torch.maximum(lower, lower_action), torch.minimum(upper, upper_action)
        if travel is not None:
            lower, upper = torch.maximum(lower, seed - travel), torch.minimum(upper, seed + travel)
        admissible = (lower <= upper).all(-1)
        angles = seed.clamp(min=lower, max=upper)
        damping = torch.eye(6, device=seed.device, dtype=seed.dtype) * 0.00025
        for _ in range(iterations):
            point, rot, jac = self.forward(angles, jacobian=True)
            desired = desired_rotation.expand_as(rot)
            orientation = torch.linalg.cross(rot, desired, dim=-2).sum(-1) * 0.5
            error = torch.cat((target - point, orientation * 0.16), -1)
            jac = torch.cat((jac[..., :3, :], jac[..., 3:, :] * 0.16), -2)
            transpose = jac.transpose(-2, -1)
            correction = transpose @ torch.linalg.solve(jac @ transpose + damping, error[..., None])
            angles = (angles + correction.squeeze(-1).clamp(-0.24, 0.24)).clamp(min=lower, max=upper)
        point, rotation = self.forward(angles)
        pos_ok = torch.linalg.vector_norm(point - target, dim=-1) <= position_tolerance
        alignment = (rotation * desired_rotation).sum((-2, -1))
        angle_ok = alignment >= (1 + 2 * np.cos(angle_tolerance))
        inside = ((angles >= lower) & (angles <= upper)).all(-1)
        return angles, admissible & pos_ok & angle_ok & inside
