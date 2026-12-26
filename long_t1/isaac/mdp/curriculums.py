"""Summarize only completed episodes before the reset event chooses a lane."""

import torch

from ..task import DT
from .state import indices, task_state


def terrain_level(env, env_ids):
    state = task_state(env)
    ids = indices(env, env_ids)
    # Explicit Gym resets need not follow a timeout or a failure. Only charge
    # completed rows to the curriculum, once, even for repeated manual resets.
    ended = ids[env.reset_buf[ids]] if state.pending_transition else ids[:0]
    state.auto_reset = ended.numel() > 0
    state.pending_transition = False
    if state.auto_reset:
        env.extras["episodes"] = episode_records(state, ended)
    else:
        env.extras.pop("final_obs", None)
        env.extras["episodes"] = []
    return float(state.curriculum.level)


def episode_records(state, ids):
    fields = ()
    if state.experimental:
        t = state.signals
        drift = (state.odom.pose[ids, :2] - state.pos[ids, :2]).norm(dim=-1)
        fields = (t.events[ids], t.peak[ids], t.reached[ids], t.clean[ids], drift)
    if state.precision is not None:
        fields = (*fields, *state.precision.summary(ids))
    summary = torch.stack(
        (
            ids,
            state.levels[ids],
            state.success[ids],
            state.failed[ids],
            state.captured[ids],
            state.episode_length_buf[ids],
            state.distance[ids],
            state.heading[ids].abs(),
            *state.stats[ids].unbind(-1),
            *fields,
        ),
        -1,
    )
    rows = []
    for i, j, ok, bad, cap, ticks, d, yaw, slip, mae, tilt, peak, *toy in summary.tolist():
        name = state.scenes[int(j)]
        rows.append(
            dict(
                env=int(i),
                scene=name,
                reason="failure" if bad else ("success" if ok else "timeout"),
                captured=bool(cap),
                duration_s=ticks * DT,
                distance_m=d,
                yaw_error_rad=yaw,
                slip_m_s=slip / ticks,
                phase_mae=mae / ticks,
                tilt=tilt / ticks,
                peak_sampled_n=peak,
                warmup=state.warmup,
            )
        )
        reached, clean = False, False
        if toy:
            events, force, reached, clean, drift, *steps = toy
            if steps:
                from ..precision import episode

                episode(rows[-1], int(j), steps)
            rows[-1]["odom_error_m"] = drift
            if name.startswith("toy"):
                rows[-1].update(
                    toy_events=int(events),
                    toy_peak_n=force,
                    reached=bool(reached),
                    light_touch_ok=bool(clean),
                    zero_collision=bool(reached and not bad and not events),
                )
        if state.scene_name in ("curriculum", "stones") and int(j) == state.curriculum.level:
            state.record(name, bool(ok), bool(reached), bool(clean))
    return rows
