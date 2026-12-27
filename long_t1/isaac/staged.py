"""Staged T1 training. No privileged observation enters the deployed policy."""
import math

from .task import DT

FLOOR_HIT_N = 5.0
BASE_HIT_N = 5.0


def staged(cfg):
    return cfg.get("toy", {}).get("curriculum", {}).get("staged", False)


def configure(cfg):
    """Only applied when building a new training config. Resumes keep their schedule."""
    if staged(cfg):
        cfg["robot"].update(trot_support_weight=0.35, anti_bound_pace_weight=0.25)
        # Use actual goal-distance progress below, not an additional x-only bonus.
        cfg["toy"]["reward"]["progress_per_m"] = 0.0
        cfg["train"]["adaptive_kl"] = True
    return cfg


def tune_lr(train, optimizer, metrics):
    """React after the rollout, never replay or step a rejected batch."""
    if not train.get("adaptive_kl", False):
        return
    lr = optimizer.param_groups[0]["lr"]
    ceiling = train.setdefault("lr_ceiling", float(train["lr"]))
    if not math.isfinite(ceiling) or ceiling <= 0:
        raise ValueError("expected a positive LR ceiling")
    if metrics["kl_stop"] and metrics["effective_epochs"] < 1.0:
        lr *= 0.65
    elif not metrics["kl_stop"] and metrics["approx_kl"] < metrics["target_kl"] / 3:
        lr *= 1.04
    lr = max(ceiling * 0.05, min(lr, ceiling))
    for group in optimizer.param_groups:
        group["lr"] = lr
    train["lr"] = metrics["next_lr"] = lr


def distance_gate(pos_x, target_x, *, toy):
    # Original 3.27 m toy goals retain x >= 3.12 m exactly.
    return pos_x >= (target_x - 0.15 if toy else 3.12)


def nonfoot_failure(floor, residual, others, base_link, peak_limit):
    """Keep base strikes, hard non-foot impacts and floor contact as failures.

    The floor filter and residual are [env, substep, link, xyz]. A light shank
    brush has a contact cost even when the task allows the episode to continue.
    """
    floor_hit = (floor[:, 0, others].norm(dim=-1) > FLOOR_HIT_N).any(-1)
    body_hit = residual[:, :, base_link].norm(dim=-1).amax(1) > BASE_HIT_N
    hard_hit = residual[:, :, others].norm(dim=-1).amax((1, 2)) > peak_limit
    return floor_hit | body_hit | hard_hit


def approach_rate(previous, distance, delta, planar_velocity, heading, yaw_rate,
                  hold, prior_hold, success, tolerance, cruise=0.25):
    """Return navigation reward/second, added to the base regularization.

    Delta and velocity are in the same lane frame and are reward-only.
    No stationary reward far from goal, no extra payout for resetting a hold.
    """
    direction = delta / distance.clamp_min(1e-5)[:, None]
    speed = planar_velocity.norm(dim=1)
    radial = (direction * planar_velocity).sum(-1)
    # Reach cruise speed outside the braking band. Come to rest inside the circle.
    approach = ((distance - 0.65 * tolerance) / 0.25).clamp(0.0, 1.0)
    desired = cruise * approach
    velocity_error = (planar_velocity - desired[:, None] * direction).square().sum(-1)
    tracking = (1 + velocity_error / 0.15**2).reciprocal()
    stationary = (1 + (desired / 0.15).square()).reciprocal()
    progress = (previous - distance) / DT
    rate = 4.0 * progress + 1.4 * approach * (tracking - stationary - 0.15)
    rate -= 0.5 * (radial - cruise - 0.10).clamp_min(0).square().clamp_max(1.0)
    rate -= 0.35 * (heading / 0.35).square().clamp_max(2.0)
    envelope = (1.0 - approach)
    # Penalize overshoot and residual turning, also after contact disqualification.
    rate -= envelope * (
        1.2 * (speed / 0.20).square().clamp_max(3.0)
        + 0.6 * (yaw_rate / 0.35).square().clamp_max(2.0)
        + 0.5 * (heading / 0.12).square().clamp_max(2.0)
    )
    # A broken streak returns its accumulated credit. Avoid rewarding repeated entries.
    rate += 1.5 * (hold - prior_hold).float()
    return rate + success.float() / DT


def step_rate(state):
    # A partial hold at timeout does not earn a completion reward.
    credited = state.hold.masked_fill((state.episode_length_buf >= state.limit) & ~state.settled, 0)
    return approach_rate(
        state.previous_distance, state.distance, state.goals[:, :2] - state.pos[:, :2],
        state.planar_velocity, state.heading, state.angular[:, 2],
        credited, state.prior_hold, state.success, state.task["pos_tol_m"],
    )
