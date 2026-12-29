"""Park-only navigation shaping. Lane-frame truth stays on the reward side."""

from ..clock_gait import CRUISE_MPS, motion_request
from .precision_control import APPROACH_CONTROL, BRAKE_CONTROL, brake_activity
from .task import DT


def park_rate(state, gamma_nav: float, *, walking=None, control=None, clock_gait=False):
    """Return [N] reward per second. The manager integrates each channel once.

    The shared stability critic still scores gait, body motion, clearance,
    slip and impacts. Keep those costs and the base action penalties separate.
    """
    s = state
    d = s.distance
    goal = s.goals[:, :2]
    delta = goal - s.pos[:, :2]
    # The controller sees estimates. Only this reward uses true lane errors.
    # Use the active lane mask even on late resets.
    if control not in (None, BRAKE_CONTROL, APPROACH_CONTROL):
        raise ValueError(f"Unknown parking controller: {control}")
    aligned_brake = control in (BRAKE_CONTROL, APPROACH_CONTROL)
    inner = s.task["pos_tol_m"] * (1.0 if aligned_brake else 0.70)
    if aligned_brake and walking is not None:
        inner = d.new_full(d.shape, inner).masked_fill(walking, 0.70 * inner)
    remaining = (d - inner).clamp(0.0, 4.0)
    if clock_gait:
        # Same command law as the direct actor, evaluated on truth for scoring.
        desired, turn_target, _ = motion_request(
            d, s.heading, s.task["pos_tol_m"], s.task["yaw_tol_rad"]
        )
        approach = desired / CRUISE_MPS
    else:
        approach = brake_activity(d, inner)
        desired = CRUISE_MPS * approach
    target_v = delta * (desired / d.clamp_min(1e-5))[:, None]
    # The target can be off the lane center. Measure perpendicular distance
    # to the commanded line, not world Y. Heading is final yaw, not bearing.
    cross = goal[:, 0] * s.pos[:, 1] - goal[:, 1] * s.pos[:, 0]
    lateral = cross / goal.norm(dim=1).clamp_min(1e-5)
    velocity_error = (s.planar_velocity - target_v).square().sum(-1)
    yaw_error = (s.heading / (s.task["yaw_tol_rad"] + 0.20 * approach)).square()
    quality = (
        1.0 + velocity_error / 0.12**2 + (lateral / 0.15).square() + yaw_error
    ).reciprocal()

    # A forward metre earns at most six; retreat pays the full six back.
    # Bound the *potential*, not the negative step: clipping retreats lets
    # a fast backward jump buy another slow, well-tracked approach.
    previous = (s.previous_distance - inner).clamp(0.0, 4.0)
    progress = (previous - remaining) / DT
    # With v5, pay controlled recovery after drift or a push. A forward
    # metre earns at most the cost of retreating that metre. The bound is
    # for undiscounted progress only. The centre of the circle pays nothing.
    if control == APPROACH_CONTROL:
        advance = progress
    else:
        best = getattr(s, "park_best", s.previous_distance).minimum(s.previous_distance)
        advance = ((best - inner).clamp(0.0, 4.0) - remaining) / DT
    forward = advance.clamp(0.0, CRUISE_MPS).masked_fill(s.failed, 0.0)
    rate = 6.0 * progress.clamp_max(0.0) + (2.0 + 4.0 * quality) * forward
    rate -= 0.25 * approach * (1.0 - forward / 0.12).clamp_min(0.0)
    if clock_gait:
        # Velocity and lateral errors still matter with zero net progress.
        rate -= 0.65 * velocity_error / (0.16**2 + velocity_error)
        rate -= 0.35 * (lateral / 0.15).square().clamp_max(2.0) * approach
        rate -= 0.35 * yaw_error / (1.0 + yaw_error)
    else:
        rate -= 0.35 * yaw_error.clamp_max(1.0)
    # Penalize only excess speed while braking. At rest the yaw-rate and
    # residual-speed costs encourage margin inside the strict hold limits.
    excess = ((s.speed - desired).clamp_min(0.0) / (0.10 if aligned_brake else 0.15)).square()
    yaw_rate_error = s.angular[:, 2] - turn_target if clock_gait else s.angular[:, 2]
    turning = (yaw_rate_error / 0.30).square()
    if aligned_brake:
        # In the arrival band both sliding and turning can break a streak.
        # Prefer a margin inside the limits, but allow turning to correct yaw.
        aligned = s.heading.abs() <= s.task["yaw_tol_rad"]
        turning = (yaw_rate_error / 0.20).square().where(aligned, turning)
    rate -= (1.0 - approach) * (
        1.2 * excess.clamp_max(2.0) + 0.5 * turning.clamp_max(2.0)
    )

    # Use the environment's exact streak, including failed and timed-out
    # ticks. Discounted partial credit cancels on a break, even at tick 99.
    incomplete = s.failed | ((s.episode_length_buf >= s.limit) & ~s.settled)
    credited = s.hold.masked_fill(incomplete, 0)
    if aligned_brake:
        # Concave potential raises the first-tick signal without increasing
        # the final credit or rewarding repeated short stops.
        # Its slope stays positive even after discounting at tick 99.
        current = credited / s.hold_ticks
        prior = s.prior_hold / s.hold_ticks
        hold_delta = gamma_nav * current * (1.5 - 0.5 * current) - prior * (
            1.5 - 0.5 * prior
        )
    else:
        hold_delta = (gamma_nav * credited - s.prior_hold) / s.hold_ticks
    parking = rate + (3.0 * hold_delta + s.success.float()) / DT
    if walking is None:
        return parking

    # Walk: symmetric signed displacement instead of only paying at a new
    # record. A backward step can be recovered, a closed loop earns <= 0.
    # Use a capped positive slope and the full negative slope. Tracking,
    # lateral deviation and heading contribute costs only, even at rest.
    signed = progress.clamp_max(CRUISE_MPS)
    signed = signed.masked_fill(s.failed & (signed > 0), 0.0)
    walk = 4.0 * signed - 0.65 * velocity_error / (0.16**2 + velocity_error)
    walk -= 0.35 * (lateral / 0.15).square().clamp_max(2.0)
    walk -= 0.30 * yaw_error.clamp_max(2.0)
    return parking.where(~walking, walk)
