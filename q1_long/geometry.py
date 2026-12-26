"""Q1 static model geometry and forward kinematics for causal odometry."""

from dataclasses import asdict, dataclass
from xml.etree import ElementTree

import numpy as np
import torch
from torch import nn

from q1_core.course import shoelace, sole_quadrature as sole_quadrature

SIDES = ("left", "right")
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")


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
    def from_xml(cls, xml_bytes, joints, nominal, action_scale, sole, sole_center):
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
        center = np.asarray(sole_center, dtype=np.float32)
        if (shoelace(sole[:, :2]) <= 0 or np.ptp(sole[:, 2]) > 1e-5
                or center.shape != (3,) or not np.isfinite(center).all()
                or abs(center[2] - sole[0, 2]) > 1e-5):
            raise ValueError("Q1 sole geometry and its center must share the contact plane")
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


def level_rotation(gravity):
    """Heading from pelvis rotation from projected gravity, with yaw removed."""
    up = -torch.nn.functional.normalize(gravity, dim=-1)
    roll = torch.atan2(up[..., 1], up[..., 2])
    pitch = torch.atan2(-up[..., 0], torch.linalg.vector_norm(up[..., 1:], dim=-1))
    cr, sr = roll.cos(), roll.sin()
    cp, sp = pitch.cos(), pitch.sin()
    zero = torch.zeros_like(cr)
    return torch.stack((cp, sp*sr, sp*cr, zero, cr, -sr, -sp, cp*sr, cp*cr), -1).unflatten(-1, (3, 3))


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
        for name in ("links", "link_rotation", "joint_axis", "sole_center"):
            self.register_buffer(name, torch.tensor(getattr(spec, name), dtype=torch.float32))
        self.register_buffer("leg_ids", torch.tensor(spec.leg_ids, dtype=torch.long))

    def angles(self, q):
        return q[..., self.leg_ids]

    def forward(self, angles):
        """Return measured sole centers and rotations in pelvis axes."""
        point = angles.new_zeros((*angles.shape[:-1], 3))
        rotation = torch.eye(3, device=angles.device, dtype=angles.dtype).expand(
            *angles.shape[:-1], 3, 3,
        )
        for j in range(6):
            point = point + _rotate(rotation, self.links[:, j])
            rotation = rotation @ self.link_rotation[:, j]
            rotation = rotation @ _hinge(self.joint_axis[:, j], angles[..., j])
        center = point + _rotate(rotation, self.sole_center)
        return center, rotation
