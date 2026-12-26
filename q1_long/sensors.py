"""Causal, sensor-only Q1 local height grids, shared by train, evaluation and shadow."""

from collections import deque

import numpy as np
import torch

from .geometry import Legs, level_rotation

DT = 0.02
LOCAL_ORIGIN = (-0.4, -0.75)
LOCAL_SHAPE = (40, 30)
LOCAL_STEP = 0.05
PLAN_SHAPE = (100, 75)
PLAN_STEP = 0.02
RISK_X = slice(0, 27)
RISK_Y = slice(5, 25)
HEIGHT_CENTER = 0.36
FRAME_LIFE = 1.20
MAX_DEPTH_AGE = 0.30

ACTOR_KEYS = frozenset((
    "imu", "q", "dq", "action", "command", "goal", "gait", "timing", "motion", "grid", "plan_grid",
))


def lattice(shape=LOCAL_SHAPE, step=LOCAL_STEP):
    axes = [origin + (np.arange(n, dtype=np.float32) + 0.5) * step
            for origin, n in zip(LOCAL_ORIGIN, shape)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)


def phase_state(gait):
    phase = np.arctan2(gait[0], gait[1]) / (2 * np.pi) % 1.0
    cycles = (phase + np.array([0., .5])) % 1
    return cycles, cycles < gait[2]


def rotate_yaw(xyz, yaw):
    cosine, sine = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[cosine, -sine, 0.], [sine, cosine, 0.], [0., 0., 1.]])
    return xyz @ rotation.T


class SensorGrid:
    """Compensate delayed depth with stance/FK odometry and retain recent blind-zone cells."""

    def __init__(self, camera, spec, *, legs=None):
        self.camera = camera
        self.legs = legs if legs is not None else Legs(spec)
        self.rays = np.asarray(camera.rays(), dtype=np.float32)
        self.offset = np.asarray(camera.offset, dtype=np.float32)
        self.reset()

    def reset(self):
        self.tick = 0
        self.pose = np.zeros(4, dtype=np.float64)
        self.last_motion = np.zeros(3, dtype=np.float32)
        self.last_foot = None
        self.poses = deque(maxlen=24)
        self.clouds = deque(maxlen=14)
        self.last_frame = -np.inf

    @torch.no_grad()
    def _advance(self, obs, now):
        q = torch.as_tensor(obs["q"])
        gravity = obs["imu"][3:]
        level = level_rotation(torch.as_tensor(gravity)).numpy()
        center, _ = self.legs(self.legs.angles(q))
        feet = center.numpy() @ level.T
        _, stance = phase_state(obs["gait"])
        if self.last_foot is not None:
            _, prior_stance, _ = self.last_foot
            pitch_cos_sq = max(0.36, 1 - float(level[2, 0]) ** 2)
            yaw_rate = (level[2, 1:] @ obs["imu"][1:3]) / pitch_cos_sq
            yaw = self.pose[3] + np.clip(yaw_rate, -4., 4.) * DT
            last_feet, _, last_yaw = self.last_foot
            stable = prior_stance & stance
            if stable.any():
                change = rotate_yaw(last_feet[stable], last_yaw) - rotate_yaw(feet[stable], yaw)
                delta = np.clip(change.mean(0), [-.024, -.024, -.013], [.024, .024, .013])
            else:
                delta = rotate_yaw(self.last_motion, yaw) * (DT * 0.75)
            self.pose[:3] += delta
            self.pose[3] = yaw
            self.last_motion[:] = rotate_yaw(delta / DT, -yaw)
        self.last_foot = (feet, stance, self.pose[3])
        self.poses.append((now, self.pose.copy(), gravity.copy()))

    def _exposure_pose(self, stamp):
        if stamp < self.poses[0][0] - 1e-5:
            return None
        times = [row[0] for row in self.poses]
        index = int(np.searchsorted(times, stamp, side="right"))
        if index == 0:
            return self.poses[0][1:]
        if index == len(times):
            return self.poses[-1][1:]
        t0, pose0, gravity0 = self.poses[index - 1]
        t1, pose1, gravity1 = self.poses[index]
        fraction = (stamp - t0) / (t1 - t0)
        return pose0 + fraction * (pose1 - pose0), gravity0 + fraction * (gravity1 - gravity0)

    def _ingest(self, obs, now):
        age = float(obs["age"][0])
        if obs["valid"][0] != 1 or age > MAX_DEPTH_AGE:
            return
        stamp = now - age
        if stamp <= self.last_frame + DT * .25:
            return
        exposed = self._exposure_pose(stamp)
        if exposed is None:
            return
        self.last_frame = stamp
        pose, gravity = exposed
        depth = obs["depth"]
        valid_pixels = depth > 0
        if not valid_pixels.any():
            return
        raw = self.rays[valid_pixels] * depth[valid_pixels, None] + self.offset
        level = level_rotation(torch.as_tensor(gravity)).numpy()
        xyz = rotate_yaw(raw @ level.T, pose[3]) + pose[:3]
        # Thin dense exposures on a 1 cm world lattice without mixing separate planes.
        voxel = np.floor(xyz / 0.01).astype(np.int32)
        _, keep = np.unique(voxel, axis=0, return_index=True)
        self.clouds.append((stamp, xyz[keep].astype(np.float32)))

    @staticmethod
    def _cells(cloud, shape, step):
        index = np.floor((cloud[:, :2] - LOCAL_ORIGIN) / step).astype(np.int32)
        good = ((index >= 0) & (index < shape)).all(-1)
        index = index[good]
        flat = index[:, 0] * shape[1] + index[:, 1]
        heights = np.full(shape[0] * shape[1], -np.inf, dtype=np.float32)
        np.maximum.at(heights, flat, cloud[good, 2])
        return heights

    def _grids(self, now):
        while self.clouds and self.clouds[0][0] < now - FRAME_LIFE:
            self.clouds.popleft()
        local = np.full(np.prod(LOCAL_SHAPE), -np.inf, dtype=np.float32)
        detailed = np.full(np.prod(PLAN_SHAPE), -np.inf, dtype=np.float32)
        for _, xyz in self.clouds:
            cloud = rotate_yaw(xyz - self.pose[:3], -self.pose[3])
            cloud = cloud[(cloud[:, 2] > -1.25) & (cloud[:, 2] < 0.30)]
            for dest, shape, step in ((local, LOCAL_SHAPE, LOCAL_STEP), (detailed, PLAN_SHAPE, PLAN_STEP)):
                cells = self._cells(cloud, shape, step)
                updated = np.isfinite(cells)
                dest[updated] = cells[updated]  # Latest exposure wins where it observes a surface.
        grids = []
        for height, shape in ((local, LOCAL_SHAPE), (detailed, PLAN_SHAPE)):
            known = np.isfinite(height)
            height = np.where(known, height + HEIGHT_CENTER, 0.)
            grids.append(np.stack((height, known), axis=0).reshape(2, *shape).astype(np.float32))
        return grids

    def observe(self, obs):
        """Accept only the public Q1 sensor contract. Training labels are supplied elsewhere."""
        from q1_core import gait_frequency, validate_actor

        validate_actor(obs, self.camera)
        obs = {name: np.asarray(value, dtype=np.float32) for name, value in obs.items()}
        gravity_norm = np.linalg.norm(obs["imu"][3:])
        gait = obs["gait"]
        gait_norm = np.linalg.norm(gait[:2])
        if not (.80 <= gravity_norm <= 1.20 and .95 <= gait_norm <= 1.05 and .5 <= gait[2] <= 1.):
            raise ValueError("invalid projected gravity or gait clock in the Q1 sensor packet")
        now = self.tick * DT
        self._advance(obs, now)
        self._ingest(obs, now)
        grid, plan_grid = self._grids(now)
        usable = float(now - self.last_frame <= MAX_DEPTH_AGE)
        if not usable:
            plan_grid[:] = 0.
        self.tick += 1
        output = {name: obs[name].copy() for name in ("imu", "q", "dq", "action", "command", "goal", "gait")}
        output["timing"] = np.array(
            [obs["age"][0], obs["valid"][0], usable, gait_frequency(obs["command"])],
            dtype=np.float32,
        )
        output["motion"] = self.last_motion.copy()
        output["grid"] = grid
        output["plan_grid"] = plan_grid
        return output
