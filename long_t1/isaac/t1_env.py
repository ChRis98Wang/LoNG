"""Single-head ToF navigation with a phase-conditioned T1, Isaac Lab 3.0 direct workflow."""

from __future__ import annotations

import torch
from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import matrix_from_quat

from ..phase import PhaseClock, PhaseConfig
from ..task import BUDGET_S, Curriculum
from ..terrain import SCENES
from .camera import mesh_scene, validate_mount
from .env import rotate
from .t1_env_cfg import T1EnvCfg
from .task import (
    DT,
    goal_features,
    ground_clearance,
    lift_bias,
    reward,
    sample_goals,
    terrain_targets,
)
from .tof import TensorToF
from .world import FEET, WHEELS, courses, specification


class T1Env(DirectRLEnv):
    """Isaac Lab owns simulation stepping, decimation, episode clocks and reset dispatch."""

    cfg: T1EnvCfg

    def _setup_scene(self):
        # Colliders are declared on T1SceneCfg. The camera requires one static,
        # non-colliding ray mesh in world coordinates, after clones have been laid out.
        settings = self.cfg.settings
        validate_mount(self.scene.env_prim_paths[0], settings["camera"])
        offsets, boxes, count = courses(settings["task"]["scene"], settings["isaac"]["layout_seed"])
        mesh_scene(self.scene.env_origins, offsets, boxes, count)
        self.offsets = offsets.to(self.device)
        self._courses = boxes.to(self.device)

    def __init__(self, cfg: T1EnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._robot = self.scene["robot"]
        self._contact_sensor = self.scene["contact_sensor"]
        self._tof_main = self.scene["tof_main"]
        self._depth_key = cfg.scene.tof_main.data_types[0]
        self._interpolate = cfg.settings["isaac"]["physics_hz"] != 500
        if self._interpolate and self._physics_handles_decimation:
            raise RuntimeError("200 Hz interpolation requires physics substep callbacks")
        device, n = self.device, self.num_envs
        names, home, limits = specification()
        self.home = self._courses.new_tensor(home)
        self.lo, self.hi = self._courses.new_tensor(limits).T
        legs, _ = self._robot.find_joints(names, preserve_order=True)
        wheels, _ = self._robot.find_joints(WHEELS, preserve_order=True)
        feet, _ = self._robot.find_bodies(FEET, preserve_order=True)
        soles, _ = self._contact_sensor.find_sensors(FEET, preserve_order=True)
        sensors = self._contact_sensor.sensor_names
        if "BASELINK" not in sensors or len(self._robot.joint_names) != 14:
            raise RuntimeError(f"Unexpected T1 articulation or contact sensor names {sensors}")
        others = [i for i, name in enumerate(sensors) if name not in FEET]
        self.legs, self.wheels, self.feet, self.soles, self.others = (
            torch.tensor(ids, device=device, dtype=torch.long) for ids in (legs, wheels, feet, soles, others)
        )
        self.origin = self.scene.env_origins.clone()
        self._command = self._robot.data.default_joint_pos.torch.clone()
        self._target = self._command[:, self.legs].clone()
        self._obs = None
        self._reset_ids = None
        self._record_pending = False

        settings = cfg.settings
        self.robot_cfg, self.task = settings["robot"], settings["task"]
        self.scene_name = self.task["scene"]
        self.warmup = settings["isaac"]["warmup"]
        self.h0 = settings["camera"]["nominal_height"]
        self.curriculum = Curriculum(self.task["window"], self.task["promote"], self.task["demote"])
        self.clock = PhaseClock(n, PhaseConfig(**settings["phase"]), dt=DT, device=device)
        self.camera = TensorToF(settings, n, device)
        self.camera.rng.manual_seed(cfg.seed + 1)
        self.rng = torch.Generator(device=device).manual_seed(cfg.seed)
        self.scale = self.home.new_tensor(self.robot_cfg["action_scale"]).repeat(4)
        if (
            self.scale.shape != (12,)
            or not (self.scale > 0).all()
            or not 0 <= self.robot_cfg["lift_bias_m"] <= 0.12
        ):
            raise ValueError("invalid joint scales or lift height")
        self.hold_ticks = round(self.task["hold_s"] / DT)
        if self.hold_ticks < 1:
            raise ValueError("hold_s must be at least one policy step")
        self.budgets = torch.tensor([round(BUDGET_S[k] / DT) for k in SCENES], device=device)
        self.levels, self.hold, self.limit = torch.zeros(3, n, dtype=torch.long, device=device)
        self.arrived, self.captured = torch.zeros(2, n, dtype=torch.bool, device=device)
        self._actions = torch.zeros(n, 12, device=device)
        self.prev = torch.zeros_like(self._actions)
        self.older = torch.zeros_like(self._actions)
        self.stats = torch.zeros(n, 4, device=device)
        self.goals = torch.zeros(n, 3, device=device)
        self.down = self.home.new_tensor([0.0, 0.0, -1.0]).expand(n, 3)
        self.centres = torch.zeros(n, 4, 3, device=device)
        self.centres[:, 2, 1], self.centres[:, 3, 1] = -0.025, 0.025
        self.radius = self.home.new_tensor([0.022, 0.022, 0.07, 0.07]).view(1, 4, 1)

    def reset(self, seed: int | None = None, options: dict | None = None):
        """Restart the shared camera clock and RNG streams on explicit Gym resets only."""
        self._obs = None
        self._record_pending = False
        self.extras.clear()
        self.camera.restart()
        if seed is not None:
            self.rng.manual_seed(seed)
            self.camera.rng.manual_seed(seed + 1)
        return super().reset(seed=seed, options=options)

    def _pre_physics_step(self, actions: torch.Tensor):
        self.extras.pop("final_obs", None)
        self.extras["episodes"] = []
        self._actions = actions.detach().clamp(-1, 1)
        goal = self._obs["goal"]
        self._moving = (goal[:, 2].expm1() > self.task["pos_tol_m"]) | (
            torch.atan2(goal[:, 4], goal[:, 3]).abs() > self.task["yaw_tol_rad"]
        )
        command = self.home + self._actions * self.scale
        if self.robot_cfg["lift_bias_m"]:
            command += lift_bias(self.clock.preview(self._moving).swing, self.robot_cfg["lift_bias_m"])
        self._start = self._target
        self._target = command.clamp(self.lo, self.hi)
        self._substep = 0

    def _apply_action(self):
        # 200 Hz target interpolation on integer multiples of 200 Hz. At
        # 500 Hz the 50 Hz control target is held for all ten physics steps.
        fraction = (self._substep // (self.cfg.decimation // 4) + 1) * 0.25 if self._interpolate else 1.0
        self._command[:, self.legs] = torch.lerp(self._start, self._target, fraction)
        self._robot.actuators.target_command.set_position_index(value=self._command)
        self._substep += 1

    def _read_tof(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Read the mounted sensor once per exposure. Save its optical pose with the pixels."""
        data = self._tof_main.data
        depth = data.output[self._depth_key].torch[..., 0]
        camera = torch.eye(4, device=self.device).repeat(self.num_envs, 1, 1)
        camera[:, :3, 3] = data.pos_w.torch - self.origin
        camera[:, :3, :3] = matrix_from_quat(data.quat_w_ros.torch)
        return depth, camera

    def _reset_idx(self, env_ids: torch.Tensor):
        ids = env_ids.long()
        if self._record_pending:
            self.extras["episodes"] = self._records(ids)
            self._record_pending = False
        super()._reset_idx(env_ids)
        level = self.curriculum.level if self.scene_name == "curriculum" else SCENES.index(self.scene_name)
        self.levels[ids] = level
        self.origin[ids] = self.scene.env_origins[ids] + self.offsets[level]
        self.boxes = self._courses[self.levels]
        if self.scene_name == "flat":
            self.boxes = self.boxes[:, :0]

        data = self._robot.data
        pose = data.default_root_pose.torch[ids].clone()
        pose[:, :3] += self.origin[ids]
        self._command[ids] = data.default_joint_pos.torch[ids]
        self._target[ids] = self.home
        self._robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        self._robot.write_root_velocity_to_sim_index(
            root_velocity=data.default_root_vel.torch[ids], env_ids=env_ids
        )
        self._robot.write_joint_position_to_sim_index(position=self._command[ids], env_ids=env_ids)
        self._robot.write_joint_velocity_to_sim_index(
            velocity=data.default_joint_vel.torch[ids], env_ids=env_ids
        )
        if self._obs is not None:
            # Refresh body poses after a teleport, without taking a physics step.
            self.sim.forward()

        self.camera.reset(ids)
        self.clock.reset(ids, phase=self.robot_cfg["initial_phase"])
        self.goals[ids] = sample_goals(self.levels[ids], generator=self.rng, warmup=self.warmup)
        self.limit[ids] = self.budgets[self.levels[ids]]
        self.hold[ids] = 0
        self.stats[ids] = self.older[ids] = self.prev[ids] = self._actions[ids] = 0.0
        self.arrived[ids] = self.captured[ids] = False
        self._reset_ids = ids

    def _get_observations(self) -> dict:
        # DirectRLEnv may ask for both the terminal observation and the
        # post-reset one at the same policy tick. Never advance the camera twice.
        if self._reset_ids is not None:
            ids = self._reset_ids
            obs = self._observe(reset_ids=ids, advance=self._obs is None)
            if self._obs is not None and ids.numel() < self.num_envs:
                mask = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
                mask[ids] = True
                for key, value in obs.items():
                    rows = mask.view(-1, *([1] * (value.ndim - 1)))
                    obs[key] = torch.where(rows, value, self._obs[key])
            self._obs = obs
            self._reset_ids = None
        return {
            "policy": {key: self._obs[key] for key in self.cfg.observation_space},
            "critic": {key: self._obs[key] for key in self.cfg.state_space},
        }

    def _observe(self, reset_ids=None, advance=True):
        data = self._robot.data
        root = data.root_link_pose_w.torch
        pos, quat = root[:, :3] - self.origin, root[:, 3:]
        x, y, z, w = quat.unbind(-1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        c, s = yaw.cos(), yaw.sin()
        delta = self.goals[:, :2] - pos[:, :2]
        dx, dy = delta.unbind(-1)
        xy = torch.stack((c * dx + s * dy, -s * dx + c * dy), -1)
        self.distance = delta.norm(dim=-1)
        h = self.goals[:, 2] - yaw
        self.heading = torch.atan2(h.sin(), h.cos())
        gravity = rotate(quat, self.down, inverse=True)
        self.tilt = 1.0 + gravity[:, 2]
        self.outside = (pos[:, 0].abs() > 6.0) | (pos[:, 1].abs() > 4.0)
        vel = data.root_link_vel_w.torch
        self.speed = vel[:, :2].norm(dim=-1)
        self.angular = rotate(quat, vel[:, 3:], inverse=True)
        linear = rotate(quat, vel[:, :3], inverse=True)

        # Sensor and articulation ordering are independent. Net normal force
        # approximates the load. Rolling speed uses the velocity of the bottom
        # point, including the wheel link's angular velocity and lateral offset.
        contact = self._contact_sensor.data.net_normal_forces_w.torch.clone()
        if reset_ids is not None:
            contact[reset_ids] = 0.0
        normals = contact[:, self.soles]
        self.force = normals.norm(dim=-1)
        self.bad = (contact[:, self.others].norm(dim=-1) > 5).any(-1)
        pose = data.body_link_pose_w.torch[:, self.feet]
        foot_vel = data.body_link_vel_w.torch[:, self.feet]
        offset = rotate(pose[..., 3:], self.centres)
        feet = pose[..., :3] + offset - self.origin[:, None]
        unit = normals / self.force[..., None].clamp_min(1.0e-6)
        vc = foot_vel[..., :3] + torch.linalg.cross(foot_vel[..., 3:], offset - unit * self.radius)
        tangential = vc - (vc * unit).sum(-1, keepdim=True) * unit
        self.slip = tangential.norm(dim=-1) * (self.force > 5)
        self.height, self.gap = ground_clearance(self.boxes, pos, feet)

        q = data.joint_pos.torch[:, self.legs]
        v = data.joint_vel.torch
        clean = torch.cat(
            (
                linear,
                self.angular,
                gravity,
                q - self.home,
                0.05 * v[:, self.legs],
                0.05 * v[:, self.wheels],
                self._actions,
            ),
            -1,
        )
        noisy = clean.clone()
        noisy[:, :35] += (
            torch.randn((self.num_envs, 35), generator=self.rng, device=self.device)
            * self.robot_cfg["proprio_noise"]
        )
        xy_n = (
            xy
            + torch.randn(xy.shape, device=self.device, generator=self.rng) * self.robot_cfg["goal_noise_m"]
        )
        # Convert XYZW -> WXYZ exactly once, just at the sensor boundary.
        qw = quat.roll(1, dims=-1)
        grid, timing = (
            self.camera.update(pos, qw, self.boxes, source=self._read_tof)
            if advance
            else self.camera.observe(pos, qw)
        )
        return dict(
            proprio=noisy,
            clean_proprio=clean,
            goal=goal_features(xy_n, self.heading),
            clean_goal=goal_features(xy, self.heading),
            phase=self.clock.observe().features,
            grid=grid,
            timing=timing,
            contact=self.force / 100,
            remaining=(1.0 - self.episode_length_buf / self.limit).clamp_min(0)[:, None],
            **terrain_targets(self.boxes, pos, yaw, feet, self.h0),
        )

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._obs = self._observe()
        self._phase = self.clock.step(self._moving, self.force > 5)
        self._obs["phase"] = self._phase.features
        self._near = self.distance <= self.task["pos_tol_m"]
        failed = self.bad | (self.tilt > 0.5) | (self.height < 0.21) | self.outside
        pose = self._near & (self.heading.abs() <= self.task["yaw_tol_rad"]) & ~failed
        self.arrived |= self._near
        self.captured |= pose
        self._stopped = pose & (self.speed < 0.15) & (self.angular[:, 2].abs() < 0.3)
        self.hold = torch.where(self._stopped, self.hold + 1, 0)
        self._success = self.hold >= self.hold_ticks
        truncated = (self._success | (self.episode_length_buf >= self.limit)) & ~failed
        return failed, truncated

    def _get_rewards(self) -> torch.Tensor:
        gate = self.arrived | (self.episode_length_buf >= self.limit - self.hold_ticks)
        rewards, error = reward(
            robot=self.robot_cfg,
            distance=self.distance,
            heading=self.heading,
            speed=self.speed,
            tilt=self.tilt,
            angular=self.angular,
            force=self.force,
            slip=self.slip,
            gap=self.gap,
            phase=self._phase,
            action=self._actions,
            previous=self.prev,
            older=self.older,
            gate=gate,
            near=self._near,
            failed=self.reset_terminated,
            standing=self._stopped,
        )
        self.older, self.prev = self.prev, self._actions
        self.stats[:, :3] += torch.stack((self.slip.mean(-1), error, self.tilt), -1)
        self.stats[:, 3] = torch.maximum(self.stats[:, 3], self.force.amax(-1))
        self.extras["reward_channels"] = rewards
        self._record_pending = True
        return rewards.sum(-1)

    def _records(self, ids: torch.Tensor) -> list[dict]:
        summary = torch.stack(
            (
                ids,
                self.levels[ids],
                self._success[ids],
                self.reset_terminated[ids],
                self.captured[ids],
                self.episode_length_buf[ids],
                self.distance[ids],
                self.heading[ids].abs(),
                *self.stats[ids].unbind(-1),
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
                    warmup=self.warmup,
                )
            )
            if self.scene_name == "curriculum":
                self.curriculum.record(name, bool(ok))
        return rows
