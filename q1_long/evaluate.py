"""Evaluate LoNG Q1 on held-out layouts through its sensor-only actor."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from q1_core import Q1Env
from q1_core.registry import TASKS, task_spec

from .runtime import ActorRuntime, checkpoint_identity, commanded_angle_targets, load_checkpoint, make_spec, risk_row
from .sensors import DT
from .task import NavigationTask, default_max_steps, episode_seed, list_tasks


def _mean_metric(records, name):
    values = [row[name] for row in records if row.get(name) is not None]
    return float(np.mean(values)) if values else None


def _summary(records):
    total = len(records)
    successful = sum(row["success"] for row in records)
    settled = sum(row["settled"] for row in records)
    collisions = sum(row["collisions"] for row in records)
    collision_free = sum(row["collisions"] == 0 for row in records)
    return {
        "episodes": total,
        "successful": successful, "success_rate": successful / total,
        "settled": settled, "settled_rate": settled / total,
        "fallen": sum(row["fell"] for row in records),
        "timed_out": sum(row["truncated"] for row in records),
        "collisions": collisions, "mean_collisions": collisions / total,
        "collision_free": collision_free, "collision_free_rate": collision_free / total,
        "support_assists": sum(row["support_assists"] for row in records),
        "mean_progress_m": _mean_metric(records, "progress_m"),
        "mean_route_progress": _mean_metric(records, "route_progress"),
        "mean_goal_distance_m": _mean_metric(records, "goal_distance_m"),
        "mean_tracking_score": _mean_metric(records, "tracking_score"),
        "mean_command_progress": _mean_metric(records, "command_progress"),
        "left_touchdowns": sum(row["left_touchdowns"] for row in records),
        "right_touchdowns": sum(row["right_touchdowns"] for row in records),
    }


def _trace(step, raw, action, risk, info, env, spec, prepared):
    velocity_task = env.spec.mode == "velocity" and not info["stand"]
    values = {
        "tick": step, "time_s": step * DT, "pose_world": env.pose.tolist(), "action": action.tolist(),
        "joint_target_rad": commanded_angle_targets(spec, action).tolist(),
        "terrain_risk": risk_row(risk), "depth_age_s": float(raw["age"][0]),
        "depth_valid": bool(raw["valid"][0]), "mapped_fraction": float(prepared["grid"][1].mean()),
        "task": env.task_id, "level": env.level, "stage": info["stage"],
        "goal_error_m": None if velocity_task else float(info["goal_error_m"]),
        "route_progress": None if velocity_task else float(info["route_progress"]),
        "double_support": bool(info["double_support"]),
        "settled": bool(info["settled"]), "success": bool(info["success"]),
        "collision": bool(info["collision"]), "collisions": int(info["collisions"]),
        "support_assists": int(info["support_assists"]), "fell": bool(info["fell"]),
        "termination": info["termination"], "previous_action": raw["action"].tolist(),
        "gates_passed": info["gates_passed"], "gates_total": info["gates_total"],
        "obstacle_force_n": float(info["obstacle_force"]), "gait_metrics": info["metrics"],
        "task_metrics": info["task_metrics"],
    }
    if velocity_task:
        values.update(command_progress=float(info["route_progress"]), tracking_score=float(info["tracking_score"]))
    for name in ("imu", "q", "dq", "command", "goal", "gait"):
        values[name] = raw[name].tolist()
    for name in ("contact", "heel", "toe", "slip", "touchdown"):
        values[name] = np.asarray(info[name]).tolist()
    return values


def _selection(data, task, level):
    trained_task = data["settings"]["task"]
    if task == "all":
        if level == "all":
            raise ValueError("--task all requires one difficulty level. The default is level 0.")
        levels = (0 if level is None else int(level),)
        tasks = tuple(TASKS["long"])
    else:
        task = trained_task if task is None else task
        spec = task_spec("long", task)
        if level == "all" or (level is None and task == "legacy"):
            levels = spec.levels
        elif level is None:
            levels = (data["curriculum"]["level"] if task == trained_task else spec.levels[0],)
        else:
            levels = (int(level),)
        tasks = (task,)
    for task in tasks:
        valid = task_spec("long", task).levels
        if any(level not in valid for level in levels):
            raise ValueError(f"task {task} supports difficulty levels {valid}")
    return tasks, levels


def evaluate(checkpoint, model_path, *, task=None, level=None, episodes=1, seed=2029, dr_mode="full",
             max_steps=None, device="cpu", stand=False, trace=None, sensor_record=None,
             record_steps=48):
    if episodes < 1 or record_steps < 1 or (max_steps is not None and max_steps < 1):
        raise ValueError("episodes, record_steps and optional max_steps must be positive")
    if seed < 0:
        raise ValueError("evaluation seed must be nonnegative")
    if dr_mode not in ("full", "clean", "checkpoint"):
        raise ValueError("expected clean, full or checkpoint randomization mode")
    data, model, spec, camera = load_checkpoint(checkpoint, device)
    if spec.dictionary() != make_spec(model_path).dictionary():
        raise ValueError("evaluation model geometry is incompatible with the checkpoint")
    identity = checkpoint_identity(data)
    trained_task = data["settings"]["task"]
    dr = data["settings"]["dr"] if dr_mode == "checkpoint" else dr_mode == "full"
    tasks, levels = _selection(data, task, level)
    runtime = ActorRuntime(model, spec, camera)
    records, raw_record = [], defaultdict(list)
    if trace is not None:
        trace = Path(trace)
        trace.parent.mkdir(parents=True, exist_ok=True)
    handle = trace.open("x", encoding="utf-8") if trace is not None else None
    try:
        for task_id in tasks:
            horizon = data["settings"]["max_steps"] if task_id == trained_task else default_max_steps(task_id)
            limit = max_steps if max_steps is not None else horizon
            for level_id in levels:
                for ordinal in range(episodes):
                    layout_seed = episode_seed(seed, "evaluation", task_id, level_id, ordinal)
                    env = Q1Env(
                        model_path, task="long", task_id=task_id, seed=layout_seed, level=level_id,
                        dr=dr, max_steps=limit, camera=camera,
                    )
                    raw, info = env.reset(stand=stand)
                    navigation = NavigationTask(env, info)
                    runtime.reset()
                    for tick in range(limit):
                        if sensor_record is not None and len(raw_record["reset"]) < record_steps:
                            for name, value in raw.items():
                                raw_record[name].append(value.copy())
                            raw_record["reset"].append(tick == 0)
                        action, risk, prepared = runtime.step(raw)
                        new_raw, reward, terminated, truncated, info = env.step(action)
                        rewards = navigation.advance(env, reward, info)
                        if handle is not None:
                            row = _trace(tick, raw, action, risk, info, env, spec, prepared)
                            row.update(stability_reward=float(rewards[0]), navigation_reward=float(rewards[1]))
                            row.update(seed=layout_seed, seed_split="evaluation", episode=ordinal, **identity)
                            handle.write(json.dumps(row, allow_nan=False) + "\n")
                        raw = new_raw
                        if terminated or truncated:
                            record = navigation.result(info, terminated, truncated)
                            record.update(seed=layout_seed, seed_split="evaluation", episode=ordinal)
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
    by_task = {}
    for task_id in tasks:
        task_rows = [row for row in records if row["task"] == task_id]
        by_task[task_id] = _summary(task_rows)
        by_task[task_id]["by_level"] = {
            str(level_id): _summary([row for row in task_rows if row["level"] == level_id])
            for level_id in levels
        }
    scene_rows = defaultdict(list)
    for record in records:
        scene_rows[record["scene"]].append(record)
    return {
        **identity, "checkpoint_iteration": data["iteration"], "checkpoint_task": trained_task,
        "risk_weight": data["settings"]["risk_weight"], "risk_scale": data["settings"]["risk_scale"],
        "train_seed": data["settings"]["seed"], "evaluation_seed": seed, "seed_split": "evaluation",
        "dr_mode": dr_mode, "summary": _summary(records), "by_task": by_task,
        "by_scene": {scene: _summary(rows) for scene, rows in scene_rows.items()},
        "episodes": records,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--task", choices=(*TASKS["long"], "all"))
    parser.add_argument("--list-tasks", action="store_true", help="show task names and levels")
    parser.add_argument("--level", help="one difficulty or all levels of a single task")
    parser.add_argument("--episodes", type=int, default=1, help="episodes per task and level")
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
    if config.list_tasks:
        return list_tasks()
    if config.model is None or config.checkpoint is None:
        parser.error("--model and --checkpoint are required for evaluation")
    if config.threads < 1:
        parser.error("--threads must be positive")
    opts = vars(config).copy()
    opts.pop("list_tasks")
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
