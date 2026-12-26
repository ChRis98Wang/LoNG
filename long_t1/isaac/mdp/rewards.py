"""LoNG reward rates. Isaac Lab applies the control timestep to the scalar total."""

from ..foothold import trot_rate
from ..task import reward_rates
from .state import task_state


def _rates(env):
    s = task_state(env).transition()
    if getattr(s, "reward_tick", -1) != s.last_tick:
        s.reward_tick = s.last_tick
        gate = s.arrived | (env.episode_length_buf >= s.limit - s.hold_ticks)
        near, standing = s.near, s.stopped
        if s.precision is not None:
            passed = s.precision.passed(s.levels)
            gate = gate & passed
            near = near & passed
            standing = standing & passed
        s.rates, _ = reward_rates(
            robot=s.robot_cfg,
            distance=s.distance,
            heading=s.heading,
            speed=s.speed,
            tilt=s.tilt,
            angular=s.angular,
            force=s.force,
            slip=s.slip,
            gap=s.gap,
            phase=s.phase,
            action=s._actions,
            previous=s.prev,
            older=s.older,
            gate=gate,
            near=near,
            failed=s.failed,
            standing=standing,
        )
        if s.precision is not None:
            s.rates[:, 0] += trot_rate(s.force, s.phase, s.robot_cfg)
            s.rates[:, 1] += s.precision.reward / env.step_dt
        elif s.experimental:
            s.rates[:, 0] += trot_rate(s.force, s.phase, s.robot_cfg) - s.signals.step_pen / env.step_dt
            s.rates[:, 1] += (s.signals.bonus + s.signals.route) / env.step_dt
    return s.rates


def _channel(env, name: str, index: int):
    # Isaac Lab skips terms with zero weight. Their columns stay zero.
    rate = _rates(env)[:, index]
    weight = env.reward_manager.get_term_cfg(name).weight
    env.extras["reward_channels"][:, index] = rate * (weight * env.step_dt)
    return rate


def stability(env):
    return _channel(env, "stability", 0)


def navigation(env):
    return _channel(env, "navigation", 1)
