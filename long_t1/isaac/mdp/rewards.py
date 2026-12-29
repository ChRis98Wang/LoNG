"""LoNG reward rates. Isaac Lab applies the control timestep to the scalar total."""

from ..foothold import trot_rate
from ..mixed import collision_scale
from ..park_reward import park_rate
from ..precision_control import parking_rate
from ..staged import step_rate
from ..task import reward_rates
from .state import task_state


def _rates(env):
    s = task_state(env).transition()
    if getattr(s, "reward_tick", -1) != s.last_tick:
        s.reward_tick = s.last_tick
        gate = s.arrived | (env.episode_length_buf >= s.limit - s.hold_ticks)
        # Keep signed progress useful after a collision, but do not pay for
        # loitering at a goal that can no longer yield a qualified finish.
        eligible = s.signals.eligible if s.experimental else True
        if getattr(s, "staged", False):
            # The staged profile supplies its own approach and dwell terms.
            eligible = False
        precision = getattr(s, "precision_stage", None)
        gait = precision == "park" and bool(env.cfg.settings.get("clock_gait"))
        s.rates, _ = reward_rates(
            # Lower clearance applies only to empty Park. Keep Place and toy
            # stages on their existing robot profile, including rear wheels.
            robot=dict(s.robot_cfg, clearance_m=env.cfg.settings["park_clearance_m"]) if gait else s.robot_cfg,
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
            gate=gate & eligible,
            near=s.near & eligible,
            failed=s.failed,
            standing=s.stopped & eligible,
        )
        walking = None
        if (
            getattr(s, "staged", False)
            and precision == "park"
            and env.cfg.settings.get("park_reward") in ("park-v2", "park-v3", "park-v4", "park-v5")
        ):
            # Replace both historical approach terms, never stack them.
            course = getattr(s, "park_course", None)
            walking = course.lanes == 0 if course is not None else None
            s.rates[:, 1] += park_rate(
                s, env.cfg.settings["ppo"]["gamma"][1],
                walking=walking, control=getattr(s, "park_control", None), clock_gait=gait,
            )
            s.park_best = s.park_best.minimum(s.previous_distance).minimum(s.distance)
        elif getattr(s, "staged", False):
            s.rates[:, 1] += step_rate(s)
            if precision:
                s.rates[:, 1] += parking_rate(
                    s.previous_distance, s.distance, s.speed, s.angular[:, 2], s.task["pos_tol_m"]
                )
        if s.experimental:
            penalty = s.signals.step_pen
            mixed = getattr(s, "mixed", False)
            if mixed:
                # Relax only the training penalty. Contact accounting, the
                # zero-collision finish criterion and promotion remain strict.
                scale = collision_scale(getattr(s.curriculum, "mix_iteration", 1))
                penalty = penalty * s.toy_rows * scale
            s.rates[:, 0] += trot_rate(s.force, s.phase, s.robot_cfg, clock_gait=gait) - penalty / env.step_dt
            # Never encourage sprinting to the distant walk reference to cash a stop bonus.
            bonus = s.signals.bonus if walking is None else s.signals.bonus.masked_fill(walking, 0.0)
            s.rates[:, 1] += (bonus + s.signals.route) / env.step_dt
            if getattr(s, "placement", None) is not None:
                placement = s.placement.reward
                if mixed:
                    placement = placement * s.toy_rows
                s.rates[:, 0] += placement / env.step_dt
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
