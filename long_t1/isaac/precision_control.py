"""V20 control primitives. Only parking_rate uses simulator measurements."""

import math

import torch

from ..angles import safe_atan2
from .task import DT

# Leave the last 40 cm for braking, heading corrections and settling the feet.
BRAKE_M = 0.40


def placement_zone(goal):
    """Use the actor's encoded relative goal. No simulator or contact input."""
    return goal[:, 2] > math.log1p(BRAKE_M)


BRAKE_CONTROL = "brake-v4"
APPROACH_CONTROL = "brake-v5"
PARK_CONTROLS = {"park-v3": None, "park-v4": BRAKE_CONTROL, "park-v5": APPROACH_CONTROL}
# PhaseClock blends stance with four-foot support. Below 0.5 no leg
# can cross its binary swing threshold, even at peak swing.
MIN_STEP_ACTIVITY = 0.60


def _errors(goal):
    # The action and the clock must use the very same pre-action sensor sample.
    return goal[:, 2].expm1(), safe_atan2(goal[:, 4], goal[:, 3]).abs()


def _entry(distance, yaw_error, pos_tol_m, yaw_tol_rad, control):
    if control in (BRAKE_CONTROL, APPROACH_CONTROL):
        return distance <= pos_tol_m, yaw_error <= yaw_tol_rad
    if control is not None:
        raise ValueError(f"Unknown parking controller: {control}")
    # Use the same scalar precision as the legacy torch.where threshold.
    limit = distance.new_full((), 0.70)
    return distance <= limit * pos_tol_m, yaw_error <= limit * yaw_tol_rad


def parking_entry(goal, pos_tol_m, yaw_tol_rad, control=None):
    """Entry conditions only, independent of the previous latch state."""
    return _entry(*_errors(goal), pos_tol_m, yaw_tol_rad, control)


def brake_activity(distance, tolerance):
    """Fraction of cruise speed for the last 40 cm. Zero inside the goal."""
    return ((distance - tolerance) / (BRAKE_M - tolerance)).clamp(0.0, 1.0).sqrt()


def parking_control(goal, parked, pos_tol_m, yaw_tol_rad, control=None):
    """Select the next clock target from actor-visible goal features only.

    With v4, the phase slew limiter smooths entry and exit. Keep correcting
    heading in the position circle when necessary. Do not latch the robot
    outside the region, where it cannot complete a two-second hold.
    """
    distance, yaw_error = _errors(goal)
    if control is not None:
        position, heading = _entry(distance, yaw_error, pos_tol_m, yaw_tol_rad, control)
        translation = brake_activity(distance, pos_tol_m)
        turn = ((yaw_error - yaw_tol_rad) / yaw_tol_rad).clamp(0.0, 1.0)
        stop = position & heading
        activity = torch.maximum(translation, 0.35 * turn)
        if control == APPROACH_CONTROL:
            # Keep a stepping pattern until capture, including yaw-only correction.
            # This is a cadence request, not a lower bound on translational speed.
            activity = activity.clamp_min(MIN_STEP_ACTIVITY).masked_fill(stop, 0.0)
        return stop, activity

    # Checkpoints predating v4 keep their original latch, hysteresis and floor.
    limit = torch.where(parked, 0.95, 0.70)
    stop = (distance <= limit * pos_tol_m) & (yaw_error <= limit * yaw_tol_rad)
    inner = 0.70 * pos_tol_m
    u = ((distance - inner) / (BRAKE_M - inner)).clamp(0, 1)
    activity = 0.35 + 0.65 * u.square() * (3 - 2 * u)
    return stop, activity.masked_fill(stop, 0.0)


def filter_residual(previous, requested, activity):
    """Reduce PD target jitter without forcing a held posture back to home.

    Apply after sampling, so PPO replays the original action and log probability.
    Pass the filtered residual to proprioception and the next controller tick.
    """
    return torch.lerp(previous, requested, (0.15 + 0.85 * activity)[:, None])


def parking_rate(previous_distance, distance, speed, yaw_rate, tolerance):
    """Reward-only terminal refinement, per second. No bonus for waiting.

    The staged objective already rewards approach, heading and uninterrupted
    dwell. Inside the target, encourage moving toward the center and penalize
    residual motion. Outside, preserve the approach velocity objective.
    """
    # Centering is a potential difference. Repeated entry and exit cancel.
    prior = (previous_distance / tolerance).clamp_max(1.0)
    radius = (distance / tolerance).clamp_max(1.0)
    centering = (prior.square() - radius.square()) / DT
    motion = (speed / 0.15).square() + (yaw_rate / 0.30).square()
    return 0.20 * centering - 0.20 * motion.clamp_max(2.0) * (1.0 - radius)


class StepRequests:
    """One random adjacent lattice command per eligible leg swing.

    Only the place stage instantiates this stream. Park never draws commands.
    Reset observations are at zero phase activity; resetting one lane must not
    consume draws or change the stored request for any surviving lane.
    """

    def __init__(self, n, device, seed):
        self.rng = torch.Generator(device=device).manual_seed(seed + 19001)
        self.grid = torch.tensor([6, 7, 8, 11, 13, 16, 17, 18], device=device)
        self.requested = torch.full((n, 4), 12, device=device)
        self.armed = torch.zeros_like(self.requested, dtype=torch.bool)

    def reset(self, ids):
        self.armed[ids] = False
        self.requested[ids] = 12

    def step(self, phase, goal):
        sine, cosine = phase.reshape(-1, 4, 2).unbind(-1)
        p = (safe_atan2(sine, cosine) / math.tau).remainder(1.0)
        window = (p >= 0.53) & (sine.square() + cosine.square() > 1e-8)
        enabled = window & placement_zone(goal)[:, None]
        slots = torch.randint(8, window.shape, generator=self.rng, device=phase.device)
        self.requested = torch.where(
            enabled & ~self.armed, self.grid[slots], self.requested
        )
        # A brief range crossing must not issue a second order in the same swing.
        self.armed = (self.armed & window) | enabled
        return torch.stack(
            (self.requested.masked_fill(~enabled, 12), enabled), -1
        ).float()
