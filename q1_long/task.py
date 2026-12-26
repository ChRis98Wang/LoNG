"""LoNG objective split, local hazard labels, and task-specific curricula."""

from collections import deque
from dataclasses import dataclass
from zlib import crc32

import numpy as np

from q1_core.course import landing_fraction
from q1_core.registry import TASKS, task_spec

from .sensors import DT, HEIGHT_CENTER, RISK_X, RISK_Y, lattice, rotate_yaw

LOCAL_XY = lattice()
WIDE_XY = (np.stack(np.meshgrid(*(np.arange(32, dtype=np.float32),) * 2, indexing="ij"), -1)
           - 15.5) * .2


def default_max_steps(task):
    return 1200 if task == "legacy" else 2000


def list_tasks():
    """Print and return the registered LoNG task catalog."""
    rows = [
        {"task": spec.id, "title": spec.title, "mode": spec.mode, "levels": list(spec.levels)}
        for spec in TASKS["long"].values()
    ]
    for row in rows:
        levels = ",".join(map(str, row["levels"]))
        print(f"{row['task']}\t{levels}\t{row['mode']}\t{row['title']}")
    return rows


def episode_seed(seed, split, task, level, episode, *, worker=0, generation=0):
    """Keep scenario draws paired across policies and disjoint across train/evaluation splits."""
    namespace = {"train": 0, "evaluation": 1}[split]
    if min(seed, level, episode, worker, generation) < 0:
        raise ValueError("seeds and stream indices must be nonnegative")
    key = (namespace, crc32(task.encode("utf-8")), level, episode, worker, generation)
    return int(np.random.SeedSequence(seed, spawn_key=key).generate_state(1, dtype=np.uint64)[0])


def height_grid(terrain, pose, lattice_xy):
    xyz = np.concatenate((lattice_xy, np.zeros((*lattice_xy.shape[:-1], 1))), axis=-1)
    world_xy = rotate_yaw(xyz, pose[3])[..., :2] + pose[:2]
    return np.asarray(terrain.height(world_xy[..., 0], world_xy[..., 1]), dtype=np.float32)


def targets(env, info, remaining, use_risk=True):
    """Keep critic inputs and hazard supervision separate from the observation path."""
    pose = np.asarray(env.pose)
    local_surface = height_grid(env.terrain, pose, LOCAL_XY)
    wide_surface = height_grid(env.terrain, pose, WIDE_XY)
    foot = np.column_stack((
        info["feet"], info["contact"], info["heel"], info["toe"],
        info["slip"], info["touchdown"], info["foot_yaw"],
    ))
    truth = {
        "critic": np.asarray(info["critic"], dtype=np.float32).copy(),
        "feet": foot.astype(np.float32),
        "terrain": (local_surface - pose[2] + HEIGHT_CENTER)[None].astype(np.float32),
        "wide": (wide_surface - pose[2] + HEIGHT_CENTER)[None].astype(np.float32),
        "remaining": np.array([remaining], dtype=np.float32),
    }
    if not use_risk:
        return truth, None
    border = np.pad(local_surface, 1, mode="edge")
    neighbors = (
        border[:-2, 1:-1], border[2:, 1:-1],
        border[1:-1, :-2], border[1:-1, 2:],
    )
    contrast = np.maximum.reduce([np.abs(local_surface - other) for other in neighbors])
    feet_z = info["foot_world"][:, 2]
    support_z = feet_z[info["contact"]].mean() if info["contact"].any() else feet_z.min()
    rise = (local_surface - support_z - .12) / .20
    drop = (support_z - local_surface - .14) / .20
    hazard = np.maximum.reduce(((contrast - .02) / .09, rise, drop))
    return truth, np.clip(hazard[RISK_X, RISK_Y], 0., 1.).astype(np.float32)


@dataclass
class Curriculum:
    """Promote each task by its own recent traversals and settled successes."""

    task: str
    level: int = 0
    window: int = 32
    settled_threshold: float = .75
    success_threshold: float = .65

    def __post_init__(self):
        self.spec = task_spec("long", self.task)
        if self.level not in self.spec.levels or self.window < 2:
            raise ValueError("invalid LoNG curriculum level or window")
        if not 0. <= self.settled_threshold <= 1. or not 0. <= self.success_threshold <= 1.:
            raise ValueError("curriculum thresholds must be probabilities")
        self.recent = deque(maxlen=self.window)

    def report(self, row):
        if row["stand"] or row["task"] != self.task or row["level"] != self.level:
            return False
        self.recent.append((float(row["settled"]), float(row["success"])))
        if len(self.recent) < self.window:
            return False
        settled, success = np.mean(self.recent, axis=0)
        old = self.level
        if settled >= self.settled_threshold and success >= self.success_threshold:
            self.level = min(self.level + 1, self.spec.max_level)
        elif success < .20:
            self.level = max(self.level - 1, self.spec.levels[0])
        if self.level != old:
            self.recent.clear()
        return self.level != old

    def state(self):
        return {
            "task": self.task, "level": self.level, "window": self.window, "recent": list(self.recent),
            "settled_threshold": self.settled_threshold, "success_threshold": self.success_threshold,
        }

    @classmethod
    def restore(cls, state):
        params = {key: value for key, value in state.items() if key != "recent"}
        curriculum = cls(**params)
        curriculum.recent.extend(state["recent"])
        return curriculum


class NavigationTask:
    """Split route and safety outcomes from short-horizon locomotion shaping."""

    def __init__(self, env, info):
        self.spec = env.spec
        self.level = env.level
        self.stand = bool(info["stand"])
        self.origin = np.asarray(env.pose[:2]).copy()
        self.has_goal = self.stand or self.spec.mode != "velocity"
        path = np.atleast_2d(env.final_goal)
        if self.has_goal and not self.stand and not self.spec.classic:
            path = np.asarray(env.terrain.waypoints)
        starts = np.vstack((self.origin, path))
        self.starts = starts[:-1]
        self.segments = np.diff(starts, axis=0)
        self.length_squared = np.square(self.segments).sum(axis=1)
        self.route_length = float(np.sqrt(self.length_squared).sum())
        self.goal_error = float(info["goal_error_m"]) if self.has_goal else None
        self.route_progress = float(info["route_progress"])
        self.route_deviation = 0.
        self.peak_height = float(env.terrain.height(*self.origin))
        self.reward_sum = np.zeros(2, dtype=np.float64)
        self.touches = np.zeros(2, dtype=np.int32)
        self.area_sum = np.zeros(2)
        self.min_area = np.ones(2)
        self.gait_metrics = {}
        self.task_metrics = {}
        self.steps = 0

    def advance(self, env, base_reward, info):
        self.steps += 1
        pose = np.asarray(env.pose)
        if self.has_goal:
            offsets = pose[:2] - self.starts
            projection = (offsets * self.segments).sum(axis=1) / self.length_squared.clip(min=1e-9)
            from_route = offsets - projection.clip(0., 1.)[:, None] * self.segments
            self.route_deviation = max(self.route_deviation, float(np.linalg.norm(from_route, axis=1).min()))
            self.goal_error = float(info["goal_error_m"])
        self.peak_height = max(self.peak_height, float(env.terrain.height(*pose[:2])))
        self.route_progress = max(self.route_progress, float(info["route_progress"]))
        self.touches += info["touchdown"]
        # Report measured touchdown coverage independently of reward and success.
        for side in np.flatnonzero(info["touchdown"]):
            fraction = landing_fraction(env.terrain, info, side)
            self.area_sum[side] += fraction
            self.min_area[side] = min(self.min_area[side], fraction)
        navigation = float(info["task_reward"]) + 2. * info["success"] - .5 * info["fell"]
        stability = float(base_reward) - navigation - 1.3 * DT * info["metrics"]["progress"]
        reward = np.array([stability, navigation], dtype=np.float32)
        self.reward_sum += reward
        for totals, values in ((self.gait_metrics, info["metrics"]), (self.task_metrics, info["task_metrics"])):
            for name, value in values.items():
                totals[name] = totals.get(name, 0.) + value
        return reward

    def result(self, info, terminated, truncated):
        divisor = max(1, self.steps)
        row = {
            "task": self.spec.id, "mode": self.spec.mode, "scene": self.spec.scene,
            "level": self.level, "steps": self.steps, "stand": self.stand,
            "settled": bool(info["settled"]), "success": bool(info["success"]),
            "fell": bool(info["fell"]), "terminated": bool(terminated), "truncated": bool(truncated),
            "termination": info["termination"], "goal_distance_m": self.goal_error,
            "progress_m": self.route_progress * self.route_length if self.has_goal else None,
            "route_progress": self.route_progress if self.has_goal else None,
            "max_cross_track_m": self.route_deviation if self.has_goal else None,
            "max_terrain_height_m": self.peak_height, "gait_cycles": info["gait_cycles"].tolist(),
            "collisions": int(info["collisions"]), "support_assists": int(info["support_assists"]),
            "gates_passed": info["gates_passed"], "gates_total": info["gates_total"],
            "stage": info["stage"], "left_touchdowns": int(self.touches[0]),
            "right_touchdowns": int(self.touches[1]),
            "return_stability": float(self.reward_sum[0]), "return_navigation": float(self.reward_sum[1]),
            "gait": {name: total / divisor for name, total in self.gait_metrics.items()},
            "task_metrics": {name: total / divisor for name, total in self.task_metrics.items()},
        }
        for i, side in enumerate(("left", "right")):
            count = int(self.touches[i])
            row[f"{side}_mean_support_fraction"] = float(self.area_sum[i] / count) if count else None
            row[f"{side}_min_support_fraction"] = float(self.min_area[i]) if count else None
        if self.spec.mode == "velocity" and not self.stand:
            row.update(tracking_score=float(info["tracking_score"]), command_progress=self.route_progress,
                       tracking_by_command=info["moves"])
        return row
