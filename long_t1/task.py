"""T1 task coordinates, 7-terrain curriculum, and reward channels with universal Trot gait."""
from dataclasses import dataclass, field

import numpy as np

from .terrain import SCENES

DT = 0.02
BUDGET_S = dict(flat=8, post=14, l_wall=20, u_wall=30, stairs=20, mixed=28, toy=22)


@dataclass
class Curriculum:
    window: int
    promote: float
    demote: float
    level: int = 0
    results: list = field(default_factory=list)

    def __post_init__(self):
        if self.window < 1 or not 0 <= self.demote < self.promote <= 1:
            raise ValueError("invalid completion-rate curriculum")

    def record(self, scene, success):
        if scene != SCENES[self.level]:
            return
        self.results.append(bool(success))
        if len(self.results) >= self.window:
            rate = sum(self.results) / len(self.results)
            self.level = min(len(SCENES) - 1, max(0, self.level +
                             int(rate >= self.promote) - int(rate < self.demote)))
            self.results.clear()


def goal_features(delta_xy, heading):
    """Gravity-aligned, body-local metres and signed final-heading error, Eq. S1."""
    d2 = np.sum(delta_xy**2, axis=-1)
    return np.column_stack((delta_xy / np.sqrt(d2[:, None] + 0.01),
                            np.log1p(np.sqrt(d2)), np.cos(heading), np.sin(heading)))


def lift_bias(swing, height):
    """Optional sagittal IK displacement relative to the standing pose, in radians."""
    a = np.array([.215, .215, .235, .235])
    b = np.array([np.hypot(.021555, .21228)] * 2 + [.245, .245])
    x = np.array([.0066, .0066, -.0068, -.0068])
    z = np.array([.378, .378, .330, .330])

    def angles(down):
        knee = -np.arccos(np.clip((x*x + down*down - a*a - b*b) / (2*a*b), -.999, .999))
        pitch = np.arctan2(-x, down) - np.arctan2(b * np.sin(knee), a + b * np.cos(knee))
        return np.stack((np.zeros_like(pitch), pitch, knee), axis=-1)

    return (angles(z - swing * height) - angles(z)).reshape(len(swing), 12)


def reward(*, robot, distance, heading, speed, tilt, angular, force, slip, gap,
           phase, action, previous, older, gate, near, failed, standing):
    """Dense gait/contact shaping, universal Trot constraint, and gated goal kernels."""
    desired = phase.stance.numpy()
    contacts = (force > 5).astype(float)
    match_error = np.abs(contacts - desired).mean(1)
    target = robot["clearance_m"] * phase.swing.numpy()
    miss = np.maximum(target - gap, 0).clip(max=.10).mean(1)
    accel = np.square(action - 2 * previous + older).sum(1)
    size = np.square(action).sum(1)

    moving = (1.0 - standing) * (speed > 0.08).astype(float)
    diag_sync = 1.0 - 0.5 * (np.abs(contacts[:, 0] - contacts[:, 3]) + np.abs(contacts[:, 1] - contacts[:, 2]))
    bound_or_pace = 0.5 * (
        (1.0 - np.abs(contacts[:, 0] - contacts[:, 1])) * (1.0 - np.abs(contacts[:, 2] - contacts[:, 3]))
        * np.abs(contacts[:, 0] - contacts[:, 2])
        + (1.0 - np.abs(contacts[:, 0] - contacts[:, 2])) * (1.0 - np.abs(contacts[:, 1] - contacts[:, 3]))
        * np.abs(contacts[:, 0] - contacts[:, 1])
    )
    trot_weight = float(robot.get("trot_support_weight", 0.35))
    anti_bp_weight = float(robot.get("anti_bound_pace_weight", 0.45))

    stability = (1.0 - 3.0 * tilt - .045 * np.square(angular).sum(1)
                 - robot["contact_weight"] * match_error
                 - robot["clearance_weight"] * miss / .05
                 + trot_weight * moving * diag_sync
                 - anti_bp_weight * moving * bound_or_pace
                 - .6 * slip.mean(1) - .001 * np.maximum(force - 125, 0).sum(1)
                 - .01 * accel - .005 * size - 50 * failed)

    def kernel(error, scale):
        return 1.0 / (1.0 + np.square(error / scale))

    position = .5 * kernel(distance, 2.5) + 10.0 * kernel(distance, .25)
    yaw = .25 * kernel(heading, 1.5) + 7.5 * kernel(heading, .1)
    navigation = (gate * position + near * yaw +
                  2 * standing * kernel(speed, .12) - 100 * failed
                  - .05 * accel - .005 * size)
    return DT * np.column_stack((stability, navigation)), match_error
