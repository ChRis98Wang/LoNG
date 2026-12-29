"""Body-frame T1 gait features for the direct actor, independent of simulator state."""

import math

import torch
from torch import nn

from .angles import safe_atan2
from .isaac.precision_control import BRAKE_M

SCHEMA = "trot-v1"
WIDTH = 16  # requested planar twist + stop bit + four XYZ stroke features
CRUISE_MPS = 0.25
TURN_RAD_S = 0.4
DUTY = 0.60
LIFT_M = 0.030


def motion_request(distance, heading, pos_tol, yaw_tol, *, inside=None):
    """Signed yaw and planar speed in SI units. Translation stops on circle entry."""
    # Aim the deceleration curve 4 cm inside the circle. At the edge we
    # still request a small closing speed, then immediately allow a hold.
    fraction = ((distance - pos_tol + 0.04) / (BRAKE_M - pos_tol + 0.04)).clamp(0, 1)
    if inside is None:
        inside = distance <= pos_tol
    hold = inside & (heading.abs() <= yaw_tol)
    speed = (CRUISE_MPS * fraction.sqrt()).masked_fill(inside, 0.0)
    yaw_rate = (2 * heading).clamp(-TURN_RAD_S, TURN_RAD_S).masked_fill(hold, 0.0)
    return speed, yaw_rate, hold


def stroke(phase):
    """Position in units of stance travel, and lift in units of peak height.

    LoNG phase zero = touchdown. Match stance velocity at BOTH swing ends
    with the precision trot's quintic blend in a translating body frame.
    """
    t = ((phase - DUTY) / (1 - DUTY)).clamp(0, 1)
    blend = t.pow(3) * (10.0 + t * (6.0 * t - 15.0))
    along = 0.5 + (blend - phase) / DUTY
    lift = (4 * t * (1 - t)).square()
    return along, lift


class ClockGait(nn.Module):
    """Read the same eight phase channels as the SRU. No second oscillator."""

    width = WIDTH

    def __init__(self, frequency_hz, pos_tol, yaw_tol):
        super().__init__()
        if not (
            0 < frequency_hz < math.inf
            and 0 < pos_tol < BRAKE_M
            and 0 < yaw_tol < math.pi
        ):
            raise ValueError("Invalid gait cadence or goal tolerances")
        self.hz, self.pos_tol, self.yaw_tol = frequency_hz, pos_tol, yaw_tol
        # Symmetrized T1 home foot centres in body metres. Yaw gives
        # v_i = (vx - omega*y_i, vy + omega*x_i) at each leg.
        self.register_buffer(
            "x", torch.tensor([0.18, 0.18, -0.18, -0.18]), persistent=False
        )
        self.register_buffer(
            "y",
            torch.tensor([0.16615, -0.16615, 0.134215, -0.134215]),
            persistent=False,
        )

    @torch.no_grad()
    def forward(self, goal, phase_features):
        dx, dy, log_distance, cosine, sine = goal.unbind(-1)
        speed, yaw, hold = motion_request(
            log_distance.exp() - 1,
            safe_atan2(sine, cosine),
            self.pos_tol,
            self.yaw_tol,
            # Do not lose the last bit at the 14 cm boundary in exp(x)-1.
            inside=log_distance <= math.log1p(self.pos_tol),
        )
        scale = speed / (dx.square() + dy.square()).clamp_min(1e-8).sqrt()
        vx, vy = dx * scale, dy * scale
        command = torch.stack(
            (vx / CRUISE_MPS, vy / CRUISE_MPS, yaw / TURN_RAD_S, hold.float()), -1
        )

        sn, cs = phase_features.unflatten(-1, (4, 2)).unbind(-1)
        phase = (safe_atan2(sn, cs) / math.tau).remainder(1.0)
        activity = (sn.square() + cs.square()).sqrt().clamp_max(1)
        along, lift = stroke(phase)
        gate = activity.masked_fill(hold[..., None], 0.0)
        # Nominal stance travel in units of 5 cm. Shorten it during the
        # activity ramp, without dividing by a vanishing clock amplitude.
        travel = along * gate * (DUTY / self.hz / 0.05)
        x = travel * (vx[..., None] - yaw[..., None] * self.y)
        y = travel * (vy[..., None] + yaw[..., None] * self.x)
        feet = torch.stack((x, y, lift * gate), -1).flatten(-2)
        return torch.cat((command, feet), -1)
