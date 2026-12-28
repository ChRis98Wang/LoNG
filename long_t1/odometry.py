"""Sensor-only dead reckoning for T1. No simulator state or contact sensors."""

import math
from functools import lru_cache

import torch
from torch.nn.functional import normalize

from .isaac.task import DT, goal_features


@lru_cache(maxsize=8)
def _constants(device, dtype):
    return torch.tensor(
        [
            [0.215, 0.215, 0.235, 0.235],
            [0.21228, 0.21228, 0.245, 0.245],
            [0.1734, 0.1734, -0.1732, -0.1732],
            [-0.021555, -0.021555, 0.0, 0.0],
            [0.06, -0.06, 0.057, -0.057],
            [0.10615, -0.10615, 0.077065, -0.077365],
        ],
        device=device,
        dtype=dtype,
    ).unbind()


def foot_centres(q):
    """T1-V2 sphere and wheel centres from FL,FR,RL,RR encoders, in body metres."""
    roll, pitch, knee = q.reshape(-1, 4, 3).unbind(-1)
    a, b, x0, dx, y0, lateral = _constants(q.device, q.dtype)
    angle = pitch + knee
    x = x0 - a * pitch.sin() + dx * angle.cos() - b * angle.sin()
    z = -a * pitch.cos() - dx * angle.sin() - b * angle.cos()
    return torch.stack(
        (x, y0 + lateral * roll.cos() - z * roll.sin(), lateral * roll.sin() + z * roll.cos()), -1
    )


def rotation(rpy):
    """World from body in the local odometry frame (ZYX)."""
    cr, cp, cy = rpy.cos().unbind(-1)
    sr, sp, sy = rpy.sin().unbind(-1)
    return torch.stack(
        (
            cy * cp,
            cy * sp * sr - sy * cr,
            cy * sp * cr + sy * sr,
            sy * cp,
            sy * sp * sr + cy * cr,
            sy * sp * cr - cy * sr,
            -sp,
            cp * sr,
            cp * cr,
        ),
        -1,
    ).reshape(-1, 3, 3)


class LegOdometry:
    """Short-range no-slip estimate. The command is relative to the starting heading."""

    def __init__(self, n, home, camera):
        self.corrector = None
        self.home = home
        self.pose = home.new_zeros(n, 3)
        self.rpy = home.new_zeros(n, 3)
        self.speed = home.new_zeros(n, 3)
        self.last = home.new_zeros(n, 4, 3)
        self.ready = torch.zeros(n, device=home.device, dtype=torch.bool)
        self.xyz = home.new_tensor(camera["xyz"])
        s, c = math.sin(math.radians(camera["pitch_deg"])), math.cos(math.radians(camera["pitch_deg"]))
        self.optical = home.new_tensor([[0.0, -s, c], [-1.0, 0.0, 0.0], [0.0, -c, -s]])
        self.z_axis = home.new_tensor([0.0, 0.0, 1.0])
        self.radius = home.new_tensor([0.022, 0.022, 0.07, 0.07])
        self.h0 = camera["nominal_height"]

    def reset(self, ids):
        self.pose[ids] = 0
        self.pose[ids, 2] = self.h0
        self.rpy[ids] = 0
        self.speed[ids] = 0
        self.ready[ids] = False
        if self.corrector is not None:
            self.corrector.reset(ids)

    def snapshot(self):
        """Estimated lane pose [x, y, yaw] before the current sample, never simulator truth."""
        return torch.cat((self.pose[:, :2], self.rpy[:, 2:]), -1)

    def increment(self, previous):
        delta = self.snapshot() - previous
        c, s = previous[:, 2].cos(), previous[:, 2].sin()
        dx, dy, dyaw = delta.unbind(-1)
        return torch.stack((c * dx + s * dy, c * dy - s * dx, dyaw), -1)

    def frames(self):
        body = torch.eye(4, device=self.pose.device).repeat(len(self.pose), 1, 1)
        body[:, :3, 3] = self.pose
        body[:, :3, :3] = rotation(self.rpy * self.z_axis)
        tilt = rotation(self.rpy)
        camera = body.clone()
        camera[:, :3, :3] = tilt @ self.optical
        camera[:, :3, 3] += tilt @ self.xyz
        return body, camera

    def measure(self, inputs, stance, command, ids=None, *, clock_phase=None, raw_action=None):
        """Inputs are gyro, projected gravity, q-home, .05*dq, .05*wheel speed, last action.

        FMN also takes FL/FR phase seeds and the raw prior action. Analytic odometry
        and legacy residual checkpoints retain their original sensor layout.
        """
        gyro, g, q, dq, wheel, _ = inputs.split([3, 3, 12, 12, 2, 12], -1)
        up = -normalize(g, dim=-1)
        feet = foot_centres(q + self.home)
        roll = torch.atan2(up[:, 1], up[:, 2])
        pitch = torch.asin(-up[:, 0].clamp(-1, 1))
        yaw_rate = (gyro[:, 1] * roll.sin() + gyro[:, 2] * roll.cos()) / pitch.cos().clamp_min(0.3)
        # A partial reset must not advance surviving environments a second time.
        active = self.ready.clone()
        if ids is not None:
            active.zero_()
        yaw = self.rpy[:, 2] + active * yaw_rate * DT
        angle = torch.stack((roll, pitch, yaw), -1)
        rot = rotation(angle)
        velocity = (feet - self.last) / DT + torch.linalg.cross(gyro[:, None, :], feet)
        spin = dq[:, 6:].reshape(-1, 2, 3)[:, :, 1:].sum(-1) + wheel
        velocity[:, 2:, 0] -= 0.07 * spin / 0.05
        z = (feet * up[:, None]).sum(-1) - self.radius
        weights = (0.05 + stance) * torch.exp(-(z - z.amin(1, keepdim=True)) / 0.035)
        est = -(velocity * weights[:, :, None]).sum(1) / weights.sum(1, keepdim=True)
        speed = torch.lerp(self.speed, est.clamp(-2, 2), 0.35) * active[:, None]
        chosen = slice(None) if ids is None else ids
        self.speed[chosen] = speed[chosen]
        self.last[chosen] = feet[chosen]
        displacement = torch.bmm(rot, speed.unsqueeze(-1)).squeeze(-1) * DT
        # A reset observation must never advance a surviving row's GRU a second time.
        if self.corrector is not None and ids is not None and self.corrector.replaces_step:
            self.corrector.prime(ids, inputs, clock_phase, raw_action)
        if self.corrector is not None and ids is None:
            correction = self.corrector.correct(
                inputs, stance, self.rpy[:, 2], displacement,
                active * yaw_rate * DT, active, clock_phase=clock_phase, raw_action=raw_action,
            )
            if correction is not None:
                dxy, dyaw = correction
                if self.corrector.replaces_step:
                    # FMN supplies the full planar motion. Keep continuous yaw
                    # for increment(), and retain the sensor-derived tilt and z.
                    displacement[:, :2] = dxy
                    angle[:, 2] = self.rpy[:, 2] + dyaw
                else:
                    displacement[:, :2] += dxy
                    angle[:, 2] += dyaw
        self.rpy[chosen] = angle[chosen]
        self.ready[chosen] = True
        self.pose += displacement
        body, camera = self.frames()
        xy = ((command[:, :2] - self.pose[:, :2])[:, None] @ body[:, :2, :2]).squeeze(1)
        goal = goal_features(xy, command[:, 2] - self.rpy[:, 2])
        return torch.cat((self.speed, inputs), -1), goal, body, camera
