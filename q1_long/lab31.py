"""Tensor-only sensor and recurrent PPO adapter for the native Isaac Lab Q1 task."""

import math

import torch

from q1_core import ACTOR_SHAPES

from .geometry import Legs, level_rotation
from .model import CRITIC_KEYS
from .ppo import PPOConfig, update
from .runtime import make_model, make_spec
from .sensors import DT, FRAME_LIFE, HEIGHT_CENTER, LOCAL_ORIGIN, LOCAL_SHAPE, LOCAL_STEP, MAX_DEPTH_AGE

POSE_HISTORY = 24
FRAME_HISTORY = 14
POLICY_FIELDS = ("imu", "q", "dq", "action", "command", "goal", "gait")


def _rotate_yaw(xyz, yaw):
    x, y, z = xyz.unbind(-1)
    cosine, sine = yaw.cos(), yaw.sin()
    return torch.stack((cosine * x - sine * y, sine * x + cosine * y, z), dim=-1)


class BatchedSensorGrid:
    """Reproject recent depth frames using measured stance and joint odometry."""

    def __init__(self, camera, spec, num_envs, device):
        if num_envs < 1:
            raise ValueError("LoNG needs at least one environment")
        self.num_envs = num_envs
        self.legs = Legs(spec).to(device)
        self._ids = torch.arange(num_envs, device=device)
        self.device = self._ids.device
        self._field_shapes = dict(ACTOR_SHAPES, depth=(camera.height, camera.width))
        rays = torch.as_tensor(camera.rays(), dtype=torch.float32, device=device)
        self._rays = rays.flatten(0, 1)
        self._offset = rays.new_tensor(camera.offset)
        self._origin = rays.new_tensor(LOCAL_ORIGIN)
        self._max_delta = rays.new_tensor((.024, .024, .013))
        self._phase_offsets = rays.new_tensor((0., .5))
        self._tick = torch.zeros_like(self._ids)
        self._slot = torch.zeros_like(self._ids)
        self._motion = rays.new_zeros((num_envs, 3))
        self._pose = rays.new_zeros((num_envs, 4))
        self._feet = rays.new_zeros((num_envs, 2, 3))
        self._stance = torch.zeros((num_envs, 2), dtype=torch.bool, device=device)
        self._pose_history = rays.new_zeros((num_envs, POSE_HISTORY, 7))
        self._frame_stamp = rays.new_full((num_envs, FRAME_HISTORY), -torch.inf)
        self._last_frame = rays.new_full((num_envs,), -torch.inf)
        self._points = rays.new_zeros((num_envs, FRAME_HISTORY, len(self._rays), 3))

    def reset(self, mask=None):
        """Reset the selected environments. Old cloud storage is masked by exposure stamps."""
        if mask is None:
            mask = torch.ones_like(self._ids, dtype=torch.bool)
        if mask.shape != self._ids.shape or mask.dtype != torch.bool or mask.device != self.device:
            raise ValueError("LoNG reset expects a device-local boolean mask for all environments")
        self._tick.masked_fill_(mask, 0)
        self._slot.masked_fill_(mask, 0)
        self._motion.masked_fill_(mask[:, None], 0.)
        self._pose.masked_fill_(mask[:, None], 0.)
        self._frame_stamp.masked_fill_(mask[:, None], -torch.inf)
        self._last_frame.masked_fill_(mask, -torch.inf)

    def _advance(self, raw, rows, ids, tick):
        gravity = raw["imu"][:, 3:]
        level = level_rotation(gravity)
        feet, _ = self.legs(self.legs.angles(raw["q"]))
        feet = feet @ level.transpose(-2, -1)
        gait = raw["gait"]
        phase = torch.atan2(gait[:, :1], gait[:, 1:2]) / (2 * math.pi)
        stance = (phase + self._phase_offsets).remainder(1.) < gait[:, 2:]

        pose = self._pose[rows]
        previous = tick > 0
        stable = self._stance[rows] & stance
        pitch_cos_sq = (1. - level[:, 2, 0].square()).clamp_min(.36)
        yaw_rate = (level[:, 2, 1:] * raw["imu"][:, 1:3]).sum(-1) / pitch_cos_sq
        yaw = pose[:, 3] + (yaw_rate.clamp(-4., 4.) * DT).masked_fill(~previous, 0.)
        difference = _rotate_yaw(self._feet[rows], pose[:, 3:]) - _rotate_yaw(feet, yaw[:, None])
        planted = stable.sum(1, keepdim=True)
        measured = (difference * stable[..., None]).sum(1) / planted.clamp_min(1)
        measured = measured.clamp(-self._max_delta, self._max_delta)
        fallback = _rotate_yaw(self._motion[rows], yaw) * (DT * .75)
        delta = torch.where(planted > 0, measured, fallback).masked_fill(~previous[:, None], 0.)
        pose = torch.cat((pose[:, :3] + delta, yaw[:, None]), dim=-1)
        motion = _rotate_yaw(delta / DT, -yaw)
        self._pose[rows] = pose
        self._motion[rows] = motion
        self._feet[rows] = feet
        self._stance[rows] = stance
        self._pose_history[ids, tick.remainder(POSE_HISTORY)] = torch.cat((pose, gravity), dim=-1)
        return pose, motion

    def _ingest(self, raw, rows, ids, tick):
        age = raw["age"][:, 0]
        age_ticks = age / DT
        stamp = tick - age_ticks
        previous_stamp = self._last_frame[rows]
        depth = raw["depth"].flatten(1)
        valid = depth.isfinite() & (depth > 0.)
        accept = ((raw["valid"][:, 0] == 1.) & age.isfinite() & (age >= 0.)
                  & (age <= MAX_DEPTH_AGE) & (stamp >= -5e-4)
                  & (stamp > previous_stamp + .25) & valid.any(1))

        # Observation ticks are uniform, so delayed exposure poses can be gathered directly.
        exposure = torch.where(accept, stamp.clamp_min(0.), tick)
        low = exposure.floor().long()
        high = (low + 1).minimum(tick)
        before = self._pose_history[ids, low.remainder(POSE_HISTORY)]
        after = self._pose_history[ids, high.remainder(POSE_HISTORY)]
        sample = torch.lerp(before, after, (exposure - low)[:, None])
        points = depth.masked_fill(~valid, 0.)[..., None] * self._rays + self._offset
        points = points @ level_rotation(sample[:, 4:]).transpose(-2, -1)
        points = _rotate_yaw(points, sample[:, 3:4]) + sample[:, None, :3]
        points[..., 2].masked_fill_(~valid, -torch.inf)

        slot = self._slot[rows]
        self._points[ids, slot] = torch.where(accept[:, None, None], points, self._points[ids, slot])
        self._frame_stamp[ids, slot] = torch.where(accept, exposure, self._frame_stamp[ids, slot])
        self._last_frame[rows] = torch.where(accept, exposure, previous_stamp)
        self._slot[rows] = (slot + accept).remainder(FRAME_HISTORY)

    def _raster(self, rows, pose, tick):
        stamps = self._frame_stamp[rows]
        cloud = _rotate_yaw(self._points[rows] - pose[:, None, None, :3], -pose[:, 3, None, None])
        z = cloud[..., 2]
        x, y = ((cloud[..., :2] - self._origin) / LOCAL_STEP).floor().long().unbind(-1)
        nx, ny = LOCAL_SHAPE
        cells = nx * ny
        unexpired = stamps >= tick[:, None] - FRAME_LIFE / DT
        visible = (unexpired[..., None] & (x >= 0) & (x < nx) & (y >= 0) & (y < ny)
                   & (z > -1.25) & (z < .30))
        flat = (x * ny + y).masked_fill_(~visible, cells)
        # First max height per exposure; then the newest exposure wins each cell.
        heights = cloud.new_full((*stamps.shape, cells + 1), -torch.inf)
        heights.scatter_reduce_(2, flat, z.masked_fill(~visible, -torch.inf), reduce="amax")
        heights = heights[..., :cells]
        ranks = torch.where(heights.isfinite(), stamps[..., None], -torch.inf)
        height = heights.gather(1, ranks.argmax(1, keepdim=True)).squeeze(1)
        known = height.isfinite()
        height = (height + HEIGHT_CENTER).masked_fill_(~known, 0.)
        return torch.stack((height, known), dim=1).unflatten(-1, LOCAL_SHAPE)

    @torch.no_grad()
    def observe(self, raw, env_ids=None):
        """Prepare the sensor-only policy input for a full batch or a terminal subset."""
        ids = self._ids if env_ids is None else env_ids
        rows = slice(None) if env_ids is None else env_ids
        if set(raw) != set(self._field_shapes):
            raise ValueError("LoNG requires exactly the public Q1 policy sensor fields")
        for key, shape in self._field_shapes.items():
            value = raw[key]
            if value.shape != (len(ids), *shape) or value.dtype != torch.float32 or value.device != self.device:
                raise ValueError(f"invalid batched Q1 sensor field {key}")
        tick = self._tick[rows]
        pose, motion = self._advance(raw, rows, ids, tick)
        self._ingest(raw, rows, ids, tick)
        grid = self._raster(rows, pose, tick)
        usable = (tick - self._last_frame[rows]) * DT <= MAX_DEPTH_AGE
        frequency = (1.10 + .95 * raw["command"][:, :2].norm(dim=-1)).clamp(1.18, 1.62)
        timing = torch.cat((raw["age"], raw["valid"], usable[:, None], frequency[:, None]), dim=-1)
        self._tick[rows] = tick + 1
        sensors = {key: raw[key].clone() for key in POLICY_FIELDS}
        sensors.update(timing=timing, motion=motion, grid=grid)
        return sensors


def _critic(obs):
    return {key: obs["critic"][key].clone() for key in CRITIC_KEYS}


class Agent:
    """Keep the native batch rollout and the original LoNG optimization separate."""

    def __init__(self, model_path, camera, num_envs, device, lr=3e-4, epochs=2):
        if not math.isfinite(lr) or lr <= 0 or epochs < 1:
            raise ValueError("LoNG needs a finite positive learning rate and at least one PPO epoch")
        self.spec = make_spec(model_path)
        self.camera = camera
        self.config = PPOConfig(epochs=epochs, minibatches=2)
        self.settings = dict(hidden=64, initial_std=.36, risk_weight=self.config.risk_field, risk_scale=.15)
        self.model = make_model(self.spec, self.settings, device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.sensor_grid = BatchedSensorGrid(camera, self.spec, num_envs, device)
        self._state = self.model.initial_state(num_envs)
        self._rows = []
        self._pending = None
        self._next = None
        self._next_policy = None

    def _reset_episodes(self, reset):
        self.sensor_grid.reset(reset)
        self._state = self._state.masked_fill(reset[None, :, None], 0.)

    @torch.no_grad()
    def act(self, obs, reset, training):
        if self._pending is not None:
            raise RuntimeError("call record for the previous LoNG action")
        if self._next is not None and obs["policy"] is not self._next_policy:
            # An explicit reset can replace the observations between rollouts.
            # Only the replaced rows may advance their odometry a second time.
            ids = reset.nonzero().flatten()
            if ids.numel():
                self._reset_episodes(reset)
                raw = {key: value[ids] for key, value in obs["policy"].items()}
                for key, value in self.sensor_grid.observe(raw, ids).items():
                    self._next[0][key][ids] = value
        self._next_policy = None
        if self._next is None:
            self._reset_episodes(reset)
            sensors = self.sensor_grid.observe(obs["policy"])
        else:
            sensors = self._next[0]
            self._next = None
        initial = self._state
        if not training:
            mean, state, _ = self.model.act(sensors, initial[:2])
            self._state = torch.cat((state, torch.zeros_like(initial[2:])))
            return mean.clamp(-1., 1.)

        truth = _critic(obs)
        out, _ = self.model(sensors, truth, initial)
        action = out.dist.sample()
        self._state = out.state
        self._pending = {
            "sensors": sensors, "truth": truth, "hazard": obs["critic"]["hazard"].clone(),
            "initial_state": initial, "action": action, "old_mean": out.mean,
            "old_std": out.dist.base_dist.scale[0].clone(), "logp": out.dist.log_prob(action),
            "value": out.value,
        }
        return action.clamp(-1., 1.)

    @torch.no_grad()
    def record(self, rewards, terminated, truncated, final_obs, next_obs):
        if self._pending is None:
            raise RuntimeError("call act in training mode before recording a LoNG step")
        timeout = truncated & ~terminated
        terminal_value = torch.zeros_like(rewards)
        if final_obs is not None:
            ids = timeout.nonzero().flatten()
            if ids.numel():
                policy = {key: field[ids] for key, field in final_obs["policy"].items()}
                sensors = self.sensor_grid.observe(policy, ids)
                truth = {key: final_obs["critic"][key][ids] for key in CRITIC_KEYS}
                terminal_value[ids] = self.model.values(sensors, truth, self._state[:, ids])
        self._reset_episodes(terminated | truncated)
        self._next_policy = next_obs["policy"]
        self._next = self.sensor_grid.observe(self._next_policy), _critic(next_obs)
        self._pending.update(
            reward=rewards.clone(), terminated=terminated.clone(), truncated=truncated.clone(),
            terminal_value=terminal_value, missing_final=timeout if final_obs is None else None,
        )
        self._rows.append(self._pending)
        self._pending = None

    def _rollout(self):
        rows = self._rows
        batch = {key: torch.stack([row[key] for row in rows]) for key in (
            "action", "logp", "value", "reward", "terminated", "truncated", "old_mean", "hazard",
        )}
        for group in ("sensors", "truth"):
            batch[group] = {key: torch.stack([row[group][key] for row in rows]) for key in rows[0][group]}
        batch["initial_state"] = rows[0]["initial_state"]
        batch["old_std"] = rows[0]["old_std"]
        with torch.no_grad():
            next_sensors, next_truth = self._next
            last_value = self.model.values(next_sensors, next_truth, self._state)
        following = torch.cat((batch["value"][1:], last_value.unsqueeze(0)))
        terminals = torch.stack([row["terminal_value"] for row in rows])
        batch["next_value"] = torch.where(batch["truncated"][..., None], terminals, following)
        return batch

    def update(self):
        if self._pending is not None or not self._rows or self._next is None:
            raise RuntimeError("record every LoNG decision before a PPO update")
        missing = [row["missing_final"] for row in self._rows if row["missing_final"] is not None]
        if missing and torch.stack(missing).any():
            raise ValueError("LoNG requires the pre-reset final observation to bootstrap timeouts")
        batch = self._rollout()
        metrics = update(self.model, self.optimizer, batch, self.config)
        gradients = [parameter.grad.detach().norm() for parameter in self.model.parameters() if parameter.grad is not None]
        metrics["gradient_norm"] = torch.stack(gradients).norm()
        self._rows.clear()
        return {key: float(value) for key, value in metrics.items() if value is not None}

    def state_dict(self):
        """Save portable training weights and optimizer state."""
        return {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict()}

    def load_state_dict(self, state):
        """Restore a checkpoint at a fresh environment reset."""
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.sensor_grid.reset()
        self._state = self.model.initial_state(self.sensor_grid.num_envs)
        self._rows.clear()
        self._pending = None
        self._next = None
        self._next_policy = None
