"""Q1 task objectives and privileged terrain/contact measurements."""

from collections import deque
from dataclasses import dataclass

import numpy as np
from q1_core.course import support_fraction as exact_support

from .planner import TOE_RADIUS, TOE_XYZ
from .sensors import DT, HEIGHT_CENTER, RISK_X, RISK_Y, lattice, phase_state, rotate_yaw

LOCAL_XY = lattice()
WIDE_XY = (np.stack(np.meshgrid(*(np.arange(32, dtype=np.float32),) * 2, indexing="ij"), -1)
           - 15.5) * .2
SCENES = ("flat", "wide_stones", "narrow_stones", "stairs")


def world_xy(relative, pose):
    points = np.asarray(relative)
    xyz = np.concatenate((points, np.zeros((*points.shape[:-1], 1))), axis=-1)
    return rotate_yaw(xyz, pose[3])[..., :2] + pose[:2]


def height_grid(terrain, pose, lattice_xy):
    world = world_xy(lattice_xy, pose)
    return np.asarray(terrain.height(world[..., 0], world[..., 1]), dtype=np.float32)


def targets(env, info, remaining, use_risk=True):
    """Create the critic and auxiliary supervision dictionary. Keep it off the actor path."""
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
    hazard = None
    if use_risk:
        # A cell adjacent to a 3 cm step edge or in a deep gap is hazardous. Upper
        # stair treads can be legal away from the riser if the whole sole matches.
        border = np.pad(local_surface, 1, mode="edge")
        neigh = (
            border[:-2, 1:-1], border[2:, 1:-1],
            border[1:-1, :-2], border[1:-1, 2:],
        )
        contrast = np.maximum.reduce([np.abs(local_surface - other) for other in neigh])
        hazard = ((contrast > .03) | (local_surface < -.30))[RISK_X, RISK_Y].astype(np.float32)
    return truth, hazard


@dataclass
class Curriculum:
    """Require both settled and fully legal completions before promotion."""

    level: int = 0
    window: int = 32
    settled_threshold: float = .75
    success_threshold: float = .65

    def __post_init__(self):
        if not 0 <= self.level < len(SCENES) or self.window < 2:
            raise ValueError("invalid Q1 curriculum level or window")
        self.recent = deque(maxlen=self.window)

    def report(self, row):
        if row["stand"] or row["level"] != self.level:
            return False
        self.recent.append((float(row["settled"]), float(row["success"])))
        if len(self.recent) < self.window:
            return False
        settled, success = np.mean(self.recent, axis=0)
        old = self.level
        if settled >= self.settled_threshold and success >= self.success_threshold:
            self.level = min(self.level + 1, len(SCENES) - 1)
        elif success < .20:
            self.level = max(0, self.level - 1)
        if self.level != old:
            self.recent.clear()
        return self.level != old

    def state(self):
        return {"level": self.level, "window": self.window, "recent": list(self.recent)}

    @classmethod
    def restore(cls, state):
        curriculum = cls(state["level"], state["window"])
        curriculum.recent.extend(state["recent"])
        return curriculum


class LandingTask:
    """Score measured touchdowns and the one-way goal separately from gait stability."""

    def __init__(self, spec, level):
        self.spec = spec
        self.level = level
        center = np.asarray(spec.sole_center, dtype=np.float64)
        self.sole = np.asarray(spec.sole, dtype=np.float64) - center
        self.toe = np.asarray(TOE_XYZ, dtype=np.float64) - center

    def reset(self, env, sensors, info):
        pose = np.asarray(env.pose).copy()
        self.origin = pose[:2].copy()
        self.goal = self.origin.copy() if info["stand"] else np.asarray(env.terrain.goal).copy()
        delta = self.goal - self.origin
        self.route_axis = delta / max(np.linalg.norm(delta), 1e-6)
        self.last_dist = float(np.linalg.norm(delta))
        self.route_deviation = 0.
        self.peak_progress = 0.
        self.peak_height = 0.
        self.previous_guard = 0.
        self.plan_world = np.full((2, 3), np.nan)
        self.plan_step = np.full(2, -100, dtype=np.int32)
        self.touches = np.zeros(2, dtype=np.int32)
        self.illegal = np.zeros(2, dtype=np.int32)
        self.planned_touch = np.zeros(2, dtype=np.int32)
        self.errors = np.zeros(2, dtype=np.float64)
        self.area_sum = np.zeros(2, dtype=np.float64)
        self.min_area = np.ones(2, dtype=np.float64)
        self.plan_steps = np.zeros(2, dtype=np.int32)
        self.reward_sum = np.zeros(2, dtype=np.float64)
        self.gait_metrics = {}
        self.stand = bool(info["stand"])
        self.steps = 0
        self.last_touchdowns = []

    def observe_plan(self, plan, sensors, env, batch=0):
        if plan is None:
            return
        valid = plan.valid[batch].detach().cpu().numpy()
        self.plan_steps += valid
        pose = np.asarray(env.pose)
        _, stance = phase_state(sensors["gait"])
        target = plan.target[batch].detach().cpu().numpy()
        selected = valid & (~stance)
        self.plan_world[selected, :2] = world_xy(target[selected, :2], pose)
        self.plan_world[selected, 2] = target[selected, 2] + pose[2]
        self.plan_step[selected] = self.steps

    def _measure(self, env, info, side):
        # These positions correspond to the first load-bearing physics substep.
        center = np.asarray(info["landing_world"][side], dtype=np.float64)
        foot = np.asarray(info["landing_rotation"][side], dtype=np.float64)
        vertices = center + self.sole @ foot.T
        toe = center + self.toe @ foot.T
        surface = float(info["landing_surface"][side])
        coverage = exact_support(env.terrain, vertices[:, :2], surface)
        toe_clear = float(toe[2] - TOE_RADIUS - env.terrain.height(toe[0], toe[1]))
        sole_close = abs(vertices[:, 2].min() - surface) <= .027
        legal = coverage >= 1. - 1e-5 and toe_clear >= -.008 and sole_close and foot[2, 2] >= .80
        desired_age = int(self.steps - self.plan_step[side])
        tracked = desired_age <= 12 and np.isfinite(self.plan_world[side]).all()
        error = float(np.linalg.norm(center[:2] - self.plan_world[side, :2])) if tracked else None
        self.touches[side] += 1
        self.illegal[side] += not legal
        self.area_sum[side] += coverage
        self.min_area[side] = min(self.min_area[side], coverage)
        if tracked:
            self.planned_touch[side] += 1
            self.errors[side] += error
        self.plan_step[side] = -100
        self.plan_world[side] = np.nan
        event = {
            "foot": ("left", "right")[side], "center": center.tolist(),
            "area_fraction": coverage, "toe_clearance_m": toe_clear, "legal": bool(legal),
            "surface_m": surface,
            "error_m": error, "planned": bool(tracked), "substep": int(info["landing_substep"][side]),
        }
        return event

    def advance(self, env, base_reward, info):
        self.steps += 1
        pose = np.asarray(env.pose)
        offset = pose[:2] - self.origin
        dist = float(np.linalg.norm(pose[:2] - self.goal))
        forward = float(offset @ self.route_axis)
        cross = abs(float(offset[0] * self.route_axis[1] - offset[1] * self.route_axis[0]))
        guard = max(0., cross - .14)
        progress = np.clip(self.last_dist - dist, -.05, .05)
        route = np.clip(self.previous_guard - guard, -.05, .05)
        self.route_deviation = max(self.route_deviation, cross)
        self.peak_progress = max(self.peak_progress, forward)
        self.peak_height = max(self.peak_height, float(env.terrain.height(*pose[:2])))
        self.last_dist, self.previous_guard = dist, guard
        # Keep the shared velocity tracking on the short horizon. Pay route
        # progress and stable arrival once, in the long navigation objective.
        short = float(base_reward) - 1.3 * DT * info["metrics"]["progress"] - 2. * info["success"]
        long = float(1.6 * progress + .75 * route)
        self.last_touchdowns = []
        for side in np.flatnonzero(info["touchdown"]):
            event = self._measure(env, info, side)
            self.last_touchdowns.append(event)
            short -= .25 * (not event["legal"]) + .12 * (1. - event["area_fraction"])
            if event["error_m"] is not None:
                long += .11 * np.exp(-event["error_m"] / .035) - .08
        if info["fell"]:
            long -= .5
        if info["success"]:
            long += 2. if self._legal_completion() else .10
        reward = np.array([short, long], dtype=np.float32)
        self.reward_sum += reward
        for name, value in info["metrics"].items():
            self.gait_metrics[name] = self.gait_metrics.get(name, 0.) + value
        return reward

    def _legal_completion(self):
        return self.illegal.sum() == 0 and (self.stand or (self.touches > 0).all())

    def result(self, info, terminated, truncated):
        settled = bool(info["settled"])
        success = bool(info["success"] and self._legal_completion())
        record = {
            "scene": SCENES[self.level], "level": self.level, "steps": self.steps,
            "stand": self.stand, "settled": settled, "success": success, "fell": bool(info["fell"]),
            "legal_completion": bool(self._legal_completion()),
            "terminated": bool(terminated), "truncated": bool(truncated),
            "goal_distance_m": self.last_dist, "progress_m": self.peak_progress,
            "max_cross_track_m": self.route_deviation, "max_terrain_height_m": self.peak_height,
            "return_stability": float(self.reward_sum[0]), "return_navigation": float(self.reward_sum[1]),
        }
        record["gait"] = {name: total / max(1, self.steps) for name, total in self.gait_metrics.items()}
        for i, side in enumerate(("left", "right")):
            record[f"{side}_touchdowns"] = int(self.touches[i])
            record[f"{side}_illegal"] = int(self.illegal[i])
            record[f"{side}_planned_touchdowns"] = int(self.planned_touch[i])
            record[f"{side}_mean_landing_error_m"] = float(self.errors[i]/self.planned_touch[i]) if self.planned_touch[i] else None
            record[f"{side}_mean_support_fraction"] = float(self.area_sum[i]/self.touches[i]) if self.touches[i] else None
            record[f"{side}_min_support_fraction"] = float(self.min_area[i]) if self.touches[i] else None
            record[f"{side}_plan_rate"] = float(self.plan_steps[i] / max(1, self.steps))
        return record
