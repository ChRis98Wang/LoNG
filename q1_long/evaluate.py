"""Evaluate LoNG Q1 by held-out layouts through its actor-only inference path."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from q1_core import Q1Env

from .runtime import ActorRuntime, commanded_angle_targets, load_checkpoint, make_spec, plan_row
from .sensors import DT
from .task import LandingTask, SCENES


def _summary(records):
    total = len(records)
    successful = sum(row["success"] for row in records)
    settled = sum(row["settled"] for row in records)
    result = {
        "episodes": total,
        "successful": successful, "success_rate": successful / total,
        "settled": settled, "settled_rate": settled / total,
        "fallen": sum(row["fell"] for row in records),
        "timed_out": sum(row["truncated"] for row in records),
        "mean_progress_m": float(np.mean([row["progress_m"] for row in records])),
        "mean_goal_distance_m": float(np.mean([row["goal_distance_m"] for row in records])),
    }
    for side in ("left", "right"):
        touches = sum(row[f"{side}_touchdowns"] for row in records)
        planned = sum(row[f"{side}_planned_touchdowns"] for row in records)
        errors = sum((row[f"{side}_mean_landing_error_m"] or 0.) * row[f"{side}_planned_touchdowns"]
                     for row in records)
        coverage = sum((row[f"{side}_mean_support_fraction"] or 0.) * row[f"{side}_touchdowns"]
                       for row in records)
        steps = sum(row["steps"] for row in records)
        plan_ticks = sum(row[f"{side}_plan_rate"] * row["steps"] for row in records)
        result[f"{side}_touchdowns"] = touches
        result[f"{side}_illegal"] = sum(row[f"{side}_illegal"] for row in records)
        result[f"{side}_planned_touchdowns"] = planned
        result[f"{side}_mean_landing_error_m"] = errors / planned if planned else None
        result[f"{side}_mean_support_fraction"] = coverage / touches if touches else None
        result[f"{side}_plan_rate"] = plan_ticks / max(1, steps)
    return result


def _trace(step, raw, action, plan, new_info, env, task, spec, prepared):
    values = {
        "tick": step, "time_s": step * DT, "pose_world": env.pose.tolist(), "action": action.tolist(),
        "joint_target_rad": commanded_angle_targets(spec, action).tolist(),
        "plan": plan_row(plan), "depth_age_s": float(raw["age"][0]),
        "depth_valid": bool(raw["valid"][0]), "mapped_fraction": float(prepared["grid"][1].mean()),
        "goal_error_m": float(new_info["goal_error_m"]), "double_support": bool(new_info["double_support"]),
        "settled": bool(new_info["settled"]), "success": bool(new_info["success"] and task._legal_completion()),
        "touchdowns": task.last_touchdowns,
    }
    for name in ("imu", "q", "dq", "command", "goal", "gait"):
        values[name] = raw[name].tolist()
    for name in ("contact", "heel", "toe", "slip"):
        values[name] = np.asarray(new_info[name]).tolist()
    return values


def evaluate(checkpoint, model_path, *, level="all", episodes=1, seed=2029, dr_mode="full",
             max_steps=None, device="cpu", stand=False, trace=None, sensor_record=None,
             record_steps=48):
    data, model, spec, camera = load_checkpoint(checkpoint, device)
    if spec.dictionary() != make_spec(model_path).dictionary():
        raise ValueError("evaluation model geometry is incompatible with the checkpoint")
    if episodes < 1 or record_steps < 1 or (max_steps is not None and max_steps < 1):
        raise ValueError("episodes, record_steps and optional max_steps must be positive")
    if dr_mode not in ("full", "clean", "checkpoint"):
        raise ValueError("expected clean, full or checkpoint randomization mode")
    dr = data["settings"]["dr"] if dr_mode == "checkpoint" else dr_mode == "full"
    limit = max_steps if max_steps is not None else data["settings"]["max_steps"]
    levels = range(len(SCENES)) if level == "all" else (int(level),)
    runtime = ActorRuntime(model, spec, camera)
    records, raw_record = [], defaultdict(list)
    if trace is not None:
        trace = Path(trace)
        trace.parent.mkdir(parents=True, exist_ok=True)
    handle = trace.open("x", encoding="utf-8") if trace is not None else None
    try:
        for level_id in levels:
            for ordinal in range(episodes):
                episode_seed = seed + 100_003 * level_id + ordinal
                env = Q1Env(model_path, task="long", seed=episode_seed, level=level_id,
                            dr=dr, max_steps=limit, camera=camera)
                raw, info = env.reset(stand=stand)
                task = LandingTask(spec, level_id)
                task.reset(env, raw, info)
                runtime.reset()
                for tick in range(limit):
                    if sensor_record is not None and len(raw_record["reset"]) < record_steps:
                        for name, value in raw.items():
                            raw_record[name].append(value.copy())
                        raw_record["reset"].append(tick == 0)
                    action, plan, prepared = runtime.step(raw)
                    task.observe_plan(plan, raw, env)
                    new_raw, reward, terminated, truncated, info = env.step(action)
                    task.advance(env, reward, info)
                    if handle is not None:
                        row = _trace(tick, raw, action, plan, info, env, task, spec, prepared)
                        row.update(level=level_id, seed=episode_seed)
                        handle.write(json.dumps(row, allow_nan=False) + "\n")
                    raw = new_raw
                    if terminated or truncated:
                        record = task.result(info, terminated, truncated)
                        record["seed"] = episode_seed
                        records.append(record)
                        break
    finally:
        if handle is not None:
            handle.close()
    if sensor_record is not None:
        path = Path(sensor_record)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            np.savez_compressed(stream, **{name: np.asarray(value) for name, value in raw_record.items()})
    by_scene = {SCENES[level_id]: _summary([row for row in records if row["level"] == level_id])
                for level_id in levels}
    return {
        "checkpoint_iteration": data["iteration"], "train_seed": data["settings"]["seed"],
        "evaluation_seed": seed, "dr_mode": dr_mode, "summary": _summary(records),
        "by_scene": by_scene, "episodes": records,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--level", choices=("0", "1", "2", "3", "all"), default="all")
    parser.add_argument("--episodes", type=int, default=1, help="episodes per selected level")
    parser.add_argument("--seed", type=int, default=2029)
    parser.add_argument("--dr-mode", choices=("clean", "full", "checkpoint"), default="full")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--stand", action="store_true", help="hold the starting pose for a stand trial")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--trace", type=Path, help="write per-control-tick action and contact diagnostics")
    parser.add_argument("--sensor-record", type=Path, help="write an actor-only NPZ for shadow replay")
    parser.add_argument("--record-steps", type=int, default=48)
    config = parser.parse_args(argv)
    opts = vars(config).copy()
    output, threads = opts.pop("output"), opts.pop("threads")
    torch.set_num_threads(threads)
    opts["model_path"] = opts.pop("model")
    report = evaluate(**opts)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps(report["summary"], indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    main()
