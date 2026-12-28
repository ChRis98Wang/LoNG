"""Summarize only completed episodes before the reset event chooses a lane."""

import torch

from ..park_course import PHASES, record_walk
from ..placement_tracking import LOCK_KEYS, REAR_KEYS, TRACK_KEYS
from ..task import DT
from ..toy_world import TOY_COUNTS, TOY_SCENES, scene_stage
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
        fields = (t.events[ids], t.peak[ids], t.reached[ids], t.clean[ids], state.settled[ids], drift)
    if getattr(state, "placement", None) is not None:
        fields += state.placement.totals()[ids].unbind(-1)
    # Copy two extra counts only for the opt-in qualification rule.
    threshold = getattr(state, "rear_clean_min", None)
    if threshold is not None:
        fields += (state.placement.rear[ids, 0], state.placement.rear[ids, -1])
    layouts = getattr(state, "layouts", None)
    if layouts is not None:
        fields += (layouts.variants[ids], layouts.shift[ids, 0], layouts.shift[ids, 1])
    # Snapshot the actual gain used since each episode's reset. Other lanes
    # may already have adopted a different gain in the same PPO rollout.
    episode_gain = None
    corrector = None
    course = getattr(state, "park_course", None)
    if course is not None or getattr(state, "mixed", False):
        corrector = getattr(getattr(state, "odom", None), "corrector", None)
        episode_gain = getattr(corrector, "episode_gain", None)
        if episode_gain is not None:
            fields += (episode_gain[ids],)
    if course is not None:
        fields += (course.lanes[ids], state.pos[ids, 0], state.pos[ids, 1])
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
            {
                "env": int(i),
                "scene": name,
                "reason": "failure" if bad else ("success" if ok else "timeout"),
                "captured": bool(cap),
                "duration_s": ticks * DT,
                "distance_m": d,
                "yaw_error_rad": yaw,
                "slip_m_s": slip / ticks,
                "phase_mae": mae / ticks,
                "tilt": tilt / ticks,
                "peak_sampled_n": peak,
                "warmup": state.warmup,
            }
        )
        if course is not None:
            phase_id, x, y = toy[-3:]
            toy = toy[:-3]
            if phase_id < 0:
                raise RuntimeError("Park lane ended without a reset")
            phase = PHASES[int(phase_id)]
            rows[-1].update(
                park_phase=phase, precision_short_goal=phase != "full", park_end_x_m=x, park_end_y_m=y
            )
        if episode_gain is not None:
            rows[-1]["odo_episode_gain"] = float(toy.pop())
        elif getattr(corrector, "replaces_step", False):
            rows[-1]["odo_episode_gain"] = corrector.gain
        if layouts is not None:
            variant, dx, dy = toy[-3:]
            toy = toy[:-3]
            if variant >= 0:
                rows[-1].update(layout_variant=int(variant), layout_dx_m=dx, layout_dy_m=dy)
        settled, clean = False, False
        if toy:
            events, force, reached, clean, settled, drift, *counts = toy
            if threshold is not None:
                from ..course_progress import precision_pass
                moving, hits = counts[-2:]
                counts = counts[:-2]
                if scene_stage(name) == "toys":
                    rows[-1]["precision_qualified"] = precision_pass(ok and clean, moving, hits, threshold)
            if counts:
                rows[-1].update(zip(TRACK_KEYS, counts, strict=True))
            rows[-1]["odom_error_m"] = drift
            if name.startswith("toy"):
                rows[-1].update(
                    toy_events=int(events),
                    toy_peak_n=force,
                    reached=bool(reached),
                    settled=bool(settled),
                    light_touch_ok=bool(ok and clean),
                    zero_collision=bool(ok and not events),
                )
        if name.startswith("toy_"):
            rows[-1].update(
                stage=rows[-1].get("park_phase", scene_stage(name)),
                toy_count=TOY_COUNTS[TOY_SCENES.index(name)] if name in TOY_SCENES else 0,
            )
        if (state.scene_name == "curriculum" and int(j) == state.curriculum.level
                and not getattr(state, "defer_curriculum", False)):
            # Only count completed rows from the active stage. Surviving rows retain
            # their previous lane, deadline, goal and scoring until their own reset.
            if scene_stage(name) == "walk":
                state.curriculum.record(bool(rows[-1]["reached"] and not bad), not bad)
            else:
                qualified = rows[-1].get("precision_qualified", clean)
                state.record(name, bool(ok), bool(settled), bool(qualified))
    if getattr(state, "toy_audit", None) is not None:
        for row, detail in zip(rows, state.toy_audit.records(state, ids), strict=True):
            row.update(detail)
            if row.get("park_phase") == "walk":
                record_walk(row)
    if getattr(state, "placement_trace", None) is not None:
        if state.placement_trace.score_policy:
            samples = [state.placement.selected, state.placement.rear]
            if state.locked:
                samples.append(state.placement.lock_counts)
            timed = getattr(state, "precision_stage", None) in ("place", "memory", "field")
            if timed:
                samples.append(state.placement.clock_stats)
            packed = torch.cat([x[ids] for x in samples], -1)
            for row, (n, err, hits, *rest) in zip(rows, packed.tolist(), strict=True):
                if timed:
                    row.update(clock_clean_count=int(rest[-2]), clock_error_sum=rest[-1])
                    rest = rest[:-2]
                row.update(selected_tracked=int(n), selected_error_sum_m=err, selected_hits_2cm=int(hits))
                row.update(zip(REAR_KEYS, rest[:len(REAR_KEYS)], strict=True))
                if state.locked:
                    row.update(zip(LOCK_KEYS, map(int, rest[len(REAR_KEYS):]), strict=True))
        state.placement_trace.attach(rows)
    return rows
