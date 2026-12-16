"""Summarize only completed episodes before the reset event chooses a lane."""

import torch

from ...terrain import SCENES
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
        ),
        -1,
    )
    rows = []
    for i, j, ok, bad, cap, ticks, d, yaw, slip, mae, tilt, peak in summary.tolist():
        name = SCENES[int(j)]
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
        if state.scene_name == "curriculum":
            state.curriculum.record(name, bool(ok))
    return rows
