"""Per-environment sensor snapshots shared across Isaac Lab manager terms."""

from __future__ import annotations

import math

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.math import matrix_from_quat

from ...odometry import LegOdometry, rotation
from ...phase import PhaseClock, PhaseConfig
from ...rollout_timing import section
from ...task import BUDGET_S, Curriculum
from ...terrain import SCENES
from ..camera import validate_mount
from ..env import rotate
from ..foothold import HeightIndex, ToySignals
from ..frames import HeadToF
from ..precision_control import StepRequests
from ..staged import distance_gate, nonfoot_failure, staged
from ..task import DT, goal_features, ground_clearance, sample_goals, terrain_targets
from ..tof import TensorToF
from ..toy_world import TOY_COUNTS
from ..world import FEET, LEGS, WHEELS, courses, specification


def task_state(env: ManagerBasedRLEnv) -> T1State:
    """The navigation command owns one state per scene, never a global cache."""
    return env.command_manager.get_term("goal").state


def indices(env, env_ids) -> torch.Tensor:
    if env_ids is None or isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device)[env_ids if env_ids is not None else slice(None)]
    return env_ids.long()


class T1State:
    """Cache a single physical transition for all observation, reward and termination queries."""

    scenes = SCENES
    mixed = False
    knee_trial = None
    leg_trial = None
    precision_stage = None

    def courses(self, settings):
        self.scene_name = settings["task"]["scene"]
        t = settings["task"]
        self.curriculum = Curriculum(t["window"], t["promote"], t["demote"])
        self.budgets = torch.tensor([round(BUDGET_S[k] / DT) for k in self.scenes], device=self.device)
        return courses(self.scene_name, settings["isaac"]["layout_seed"])[:2]

    def sample(self, ids):
        levels = self.levels[ids]
        goals = sample_goals(levels, generator=self.rng, warmup=self.warmup)
        if "toy" in self.scenes:
            toy = levels == self.scenes.index("toy")
            goals[:, 0] = torch.where(toy, 3.35, goals[:, 0])
            goals[:, 2] = torch.where(toy, torch.atan2(goals[:, 1], goals[:, 0]), goals[:, 2])
        return goals

    def dr_probabilities(self):
        return 1.0, 0.0

    def record(self, name, ok, reached, clean):
        self.curriculum.record(name, ok and (name != "toy" or clean))

    def __init__(self, env: ManagerBasedRLEnv):
        self.env = env
        self.device, self.num_envs = env.device, env.num_envs
        cfg = env.cfg
        settings = cfg.settings
        self.leg_trial = settings.get("leg_trial")
        self.precision_stage = settings.get("precision_stage")
        self.park_control = settings.get("park_control")
        self.step_requests = None
        if self.precision_stage:
            self.parked = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
            if self.precision_stage == "place":
                self.step_requests = StepRequests(self.num_envs, self.device, cfg.seed)
        elif self.leg_trial == "precision":
            # The command stream has its own RNG, independent of layout and DR.
            self._command_rng = torch.Generator(device=self.device).manual_seed(cfg.seed + 19001)
            self._command_grid = torch.tensor([6, 7, 8, 11, 13, 16, 17, 18], device=self.device)
            self._requested = torch.full((self.num_envs, 4), 12, device=self.device)
            self._armed = torch.zeros_like(self._requested, dtype=torch.bool)
        self.scene = env.scene
        validate_mount(self.scene.env_prim_paths[0], settings["camera"])
        self.staged = staged(settings)
        self.experimental = "toy_special" in settings or "toy" in settings
        self.risk = "toy" in settings
        self.pff = "pff" in settings
        self.locked = settings.get("foothold_control") in ("locked", "spatial")
        self.rear_clean_min = settings.get("toy", {}).get("curriculum", {}).get("rear_clean_min")
        self.placement = None
        self.placement_trace = None
        self.hazard_target = self.risk and settings["ppo"].get("risk_field", 0.25) > 0
        self.layouts = None
        offsets, boxes = self.courses(settings)
        if "placement" in settings or self.pff:
            import os

            from ...placement import Lattice
            from ..placement_labels import PlacementLabels
            from ..placement_trace import PlacementTrace
            from ..placement_tracking import PlacementTracker

            self.lattice = Lattice().to(self.device)
            if self.pff:
                from ..pff_labels import PFFLabels

                self.labeler = PFFLabels(boxes, self.device, PhaseConfig(**settings["phase"]))
                self.has_toys = (boxes[..., 4] > 0).any(1).to(self.device)
            else:
                self.labeler = PlacementLabels(
                    boxes, self.device, settings["placement"]["method"],
                    whole_leg=self.leg_trial in ("geometry", "field"),
                )
            self.placement = PlacementTracker(self.num_envs, self.device, precision=self.rear_clean_min is not None)
            trace_n = min(self.num_envs, int(os.getenv("LONG_TRACE_ENVS", "2")))
            if trace_n > 0 or self.staged:
                self.placement_trace = PlacementTrace(max(0, trace_n), self.device, score_policy=self.staged)
                self.placement_trace.record_outcomes = self.leg_trial == "field"
                self.placement_trace.freeze_world = bool(self.leg_trial)
        self.offsets = offsets.to(self.device)
        self._courses = boxes.to(self.device)
        self._robot = self.scene["robot"]
        self._contact_sensor = self.scene["contact_sensor"]
        self._tof_main = self.scene["tof_main"]
        self._depth_key = cfg.scene.tof_main.data_types[0]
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
        self.base_link = sensors.index("BASELINK")
        if self.leg_trial:
            members = [[i for i, name in enumerate(sensors) if name.startswith(leg + "_")] for leg in LEGS]
            if any(len(group) != 4 for group in members):
                raise RuntimeError(f"Expected four sensed links per leg, got {sensors}")
            self.leg_indices = torch.tensor(members, device=device)
        if self.leg_trial in ("geometry", "field"):
            knees, _ = self._robot.find_bodies([leg + "_KNEE_Link" for leg in LEGS], preserve_order=True)
            self.knee_links = torch.tensor([*knees, *knees[2:]], device=device)
        others = [i for i, name in enumerate(sensors) if name not in FEET]
        self.legs, self.wheels, self.feet, self.soles, self.others = (
            torch.tensor(ids, device=device, dtype=torch.long) for ids in (legs, wheels, feet, soles, others)
        )
        self.origin = self.scene.env_origins.clone()
        self._obs = None
        self._reset_ids = None
        self.last_tick = -1
        self.pending_transition = False
        self.auto_reset = False
        self.episode_length_buf = env.episode_length_buf
        self.robot_cfg, self.task = settings["robot"], settings["task"]
        self.warmup = settings["isaac"]["warmup"]
        self.h0 = settings["camera"]["nominal_height"]
        self.clock = PhaseClock(n, PhaseConfig(**settings["phase"]), dt=DT, device=device)
        self.corrupt = cfg.observations.policy.enable_corruption
        self.rng = torch.Generator(device=device).manual_seed(cfg.seed)
        self.dr = None
        if self.experimental:
            if settings["phase"]["sync_gain"] or settings["isaac"]["depth_mode"] != "axial":
                raise ValueError("Sensor-only T1 requires open-loop phase and optical-Z ToF")
            self.index = HeightIndex(boxes, device)
            self.odom = LegOdometry(n, self.home, settings["camera"])
            self.odom_supervisor = None
            self.play_navigation = None
            self.camera = HeadToF(settings, n, device, self.corrupt)
            reward = settings.get("toy_special", {})
            if self.risk:
                toy = settings["toy"]
                reward = dict(toy["reward"], strict_zero_collision=toy["curriculum"]["strict_zero_collision"])
            self.signals = ToySignals(n, device, reward)
            if self.corrupt:
                from .perturb import Randomizer

                self.dr = Randomizer(self, settings)
        else:
            self.camera = TensorToF(settings, n, device)
        if not self.corrupt:
            self.camera.drop = self.camera.noise = 0.0
        self.camera.rng.manual_seed(cfg.seed + 1)
        self.toy_audit = None
        if "toy" in settings:
            from ..toy_audit import ToyAudit

            self.toy_audit = ToyAudit(
                n, device, self, knee_ab=settings["isaac"].get("knee_ab", False)
            )
            self.knee_trial = self.toy_audit.knee
        self.hold_ticks = round(self.task["hold_s"] / DT)
        if self.hold_ticks < 1:
            raise ValueError("hold_s must be at least one policy step")
        self.levels, self.hold, self.limit = torch.zeros(3, n, dtype=torch.long, device=device)
        self.geometry_rows = self.levels if self.layouts is None else self.layouts.rows
        self.arrived, self.captured = torch.zeros(2, n, dtype=torch.bool, device=device)
        self._actions = torch.zeros(n, 12, device=device)
        self._odo_action = torch.zeros_like(self._actions)
        self.park_best = torch.full((n,), float("inf"), device=device)
        self.prev = torch.zeros_like(self._actions)
        self.older = torch.zeros_like(self._actions)
        self.stats = torch.zeros(n, 4, device=device)
        self.goals = torch.zeros(n, 3, device=device)
        self.down = self.home.new_tensor([0.0, 0.0, -1.0]).expand(n, 3)
        self.centres = torch.zeros(n, 4, 3, device=device)
        self.centres[:, 2, 1], self.centres[:, 3, 1] = -0.025, 0.025
        self.radius = self.home.new_tensor([0.022, 0.022, 0.07, 0.07]).view(1, 4, 1)

        # The observation manager probes all terms for their shapes before
        # the first reset. Never take an exposure during this dry run.
        self.limit.fill_(1)
        self.boxes = self._courses[self.geometry_rows]
        self._obs = self._observe(advance=False)

    def _read_tof(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Read the mounted sensor once per exposure. Save its optical pose with the pixels."""
        data = self._tof_main.data
        depth = data.output[self._depth_key].torch[..., 0]
        camera = torch.eye(4, device=self.device).repeat(self.num_envs, 1, 1)
        camera[:, :3, 3] = data.pos_w.torch - self.origin
        camera[:, :3, :3] = matrix_from_quat(data.quat_w_ros.torch)
        return depth, camera

    def observation(self, key: str) -> torch.Tensor:
        # Same-step auto reset requests terminal observations before querying
        # the new episode. Surviving rows must keep the same measurement noise.
        if self._reset_ids is not None:
            ids = self._reset_ids
            obs = self._observe(reset_ids=ids, advance=self._obs is None)
            if self._obs is not None and ids.numel() < self.num_envs:
                for field, value in obs.items():
                    combined = self._obs[field].clone()
                    combined[ids] = value[ids]
                    obs[field] = combined
            self._obs = obs
            self._reset_ids = None
        return self._obs[key]

    def _step_command(self, features, reset_ids, goal=None):
        """Request one noncentral offset per swing, in the actor's local lattice."""
        if self.precision_stage:
            # Shape probes and reset rows have zero activity. Never consume
            # a random draw on behalf of a different lane's reset.
            if self.step_requests is None or goal is None:
                return features.new_zeros((self.num_envs, 4, 2))
            return self.step_requests.step(features, goal)
        sine, cosine = features.reshape(-1, 4, 2).unbind(-1)
        phase = (torch.atan2(sine, cosine) / math.tau).remainder(1)
        window = (phase >= 0.53) & (sine.square() + cosine.square() > 1e-8)
        if reset_ids is not None:
            self._armed[reset_ids] = False
            self._requested[reset_ids] = 12
        slots = torch.randint(8, window.shape, generator=self._command_rng, device=self.device)
        self._requested = torch.where(window & ~self._armed, self._command_grid[slots], self._requested)
        self._armed = window
        index = self._requested.float()
        return torch.stack((index, torch.ones_like(index)), -1)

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
        self.planar_velocity = vel[:, :2]
        self.speed = self.planar_velocity.norm(dim=-1)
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
        # Empty stages only promote towards toys. Once toys enter the batch,
        # use the full mixed-lane path even for surviving empty episodes.
        empty_stage = self.staged and self.curriculum.stage_name in ("walk", "brake", "full")
        self.active_boxes = self.boxes[:, :0] if empty_stage else self.boxes
        self.height, self.gap = ground_clearance(self.active_boxes, pos, feet)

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
        self.pos, self.foot_pos = pos, feet
        if self.toy_audit is not None:
            self.toy_audit.contacts.pose(
                self.episode_length_buf, pos, quat, self.height, vel, self.angular[:, 2], reset_ids
            )
        extra = {}
        clock = self.clock.observe()
        if self.leg_trial == "precision" and (reset_ids is not None or not advance):
            extra["step_request"] = self._step_command(clock.features, reset_ids)
        if self.experimental:
            ids = reset_ids if advance or reset_ids is not None else self.levels[:0]
            sensors, command = clean[:, 3:], self.goals
            if self.dr is not None and (advance or reset_ids is not None):
                sensors = self.dr.read(sensors, ids)
                command = command + self.dr.goal_bias
            if self.pff:
                before = self.odom.snapshot()
            noisy, actor_goal, body, camera = self.odom.measure(
                sensors, clock.stance, command, ids, clock_phase=clock.phase[:, :2], raw_action=self._odo_action
            )
            if self.odom_supervisor is not None:
                # The FMN target uses twist yaw, not the Euler heading used by
                # the goal and the physical success test. Truth stays off-policy.
                label_yaw = yaw
                if self.odom_supervisor.runtime.replaces_step:
                    alpha = 2 * torch.atan2(z, w)
                    label_yaw = torch.atan2(alpha.sin(), alpha.cos())
                self.odom_supervisor.observe(pos, label_yaw, ids)
            if self.play_navigation is not None:
                actor_goal = self.play_navigation.goal(self.odom, command, actor_goal, pos, ids)
            if self.locked:
                extra["odom_pose"] = self.odom.snapshot()
            if self.pff:
                extra["estimated_step"] = self.odom.increment(before)
        elif self.corrupt:
            noisy = clean.clone()
            noisy[:, :35] += (
                torch.randn((self.num_envs, 35), generator=self.rng, device=self.device)
                * self.robot_cfg["proprio_noise"]
            )
            xy_n = (
                xy
                + torch.randn(xy.shape, device=self.device, generator=self.rng)
                * self.robot_cfg["goal_noise_m"]
            )
        else:
            noisy, xy_n = clean, xy
        if advance and self.experimental:
            truth = body.clone()
            truth[:, :3, 3] = pos
            truth[:, :3, :3] = rotation(torch.stack((yaw * 0, yaw * 0, yaw), -1))
            with section("tof"):
                grid, timing, extra["clean_grid"] = self.camera.sample(self._read_tof, body, camera, truth)
        elif advance:
            # Convert Isaac Lab XYZW to WXYZ only at the ToF projection boundary.
            grid, timing = self.camera.update(pos, quat.roll(1, dims=-1), self.boxes, source=self._read_tof)
        else:
            # A reset row waits for the next global exposure. There is no need
            # to reproject the entire 288 x 190 image batch for a second time.
            grid = pos.new_zeros(self.num_envs, 2, 40, 30)
            timing = pos.new_zeros(self.num_envs, 2)
            timing[:, 0] = self.camera.sensor.max_age
        if not self.experimental:
            actor_goal = goal_features(xy_n, self.heading)
        elif not advance:
            extra["clean_grid"] = grid
        with section("terrain"):
            targets = terrain_targets(
                self.active_boxes, pos, yaw, feet, self.h0,
                lookup=self.lookup if self.experimental and not empty_stage else None,
            )
        if self.placement is not None:
            candidates = self.lattice(noisy, actor_goal)
            if self.camera.memory is not None:
                # The candidate positions depend on proprioception and goal only.
                # Never reuse the simulator's lane geometry for this observation.
                extra["foothold_map"] = (
                    torch.stack(self.camera.memory.query(body, self.camera._now, candidates), -1)
                    if advance else torch.zeros_like(candidates)
                )
            # Bootstrap does not require targets from an unsupervised selector.
            self.placement.precision = bool(self.leg_trial) or (self.rear_clean_min is not None and not empty_stage)
            label_pos, label_feet = pos, feet
            if self.layouts is not None and not empty_stage:
                label_pos, label_feet = self.layouts.label_inputs(pos, feet)
            if empty_stage:
                # Analytic empty-plane labels skip the landing, swing and
                # support-path gathers. No sync/readback on the control path.
                channels = 2 if self.labeler.ceilings is None else 3
                labels = candidates.new_zeros((*candidates.shape[:-1], channels))
                labels[..., 1] = 0.08
                if self.pff:
                    extra["pff_labels"] = candidates.new_zeros((self.num_envs, 250))
                    extra["pff_valid"] = candidates.new_zeros((self.num_envs, 1))
                else:
                    extra["placement_labels"] = labels
            elif self.pff:
                labels, extra["pff_labels"] = self.labeler.both(
                    self.geometry_rows, label_pos, yaw, label_feet, candidates, noisy[:, :2]
                )
                extra["pff_valid"] = self.has_toys[self.geometry_rows, None].float()
            else:
                labels = self.labeler(self.geometry_rows, label_pos, yaw, label_feet, candidates)
                extra["placement_labels"] = labels
            # On an empty plane every offset is safe. The unique minimum
            # displacement is the centre. Retain the same reward and traces.
            if empty_stage:
                self.placement_valid = torch.ones_like(candidates[..., 12, 0], dtype=torch.bool)
                ref = candidates[..., 12, :]
            else:
                if self.leg_trial in ("geometry", "field"):
                    # Never score an obstructed swing as an available reference.
                    from ...leg_field import geometric_reference
                    index, self.placement_valid = geometric_reference(self.lattice, labels)
                else:
                    index, self.placement_valid = self.lattice.reference_index(labels)
                ref = candidates.gather(2, index[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
            dx, dy = ref.unbind(-1)
            self.placement_target = pos[:, None, :2] + torch.stack(
                (c[:, None] * dx - s[:, None] * dy, s[:, None] * dx + c[:, None] * dy), -1
            )
        if self.hazard_target:
            extra["hazard"] = targets["terrain"] + (pos[:, 2] - self.h0)[:, None, None, None]
        return dict(
            proprio=noisy,
            clean_proprio=clean,
            goal=actor_goal,
            clean_goal=goal_features(xy, self.heading),
            phase=clock.features,
            grid=grid,
            timing=timing,
            contact=self.force / 100,
            remaining=(1.0 - self.episode_length_buf / self.limit).clamp_min(0)[:, None],
            **targets,
            **extra,
        )

    def lookup(self, xy):
        if self.layouts is not None:
            xy = self.layouts.query_xy(xy)
        return self.index.height(self.geometry_rows, xy)

    def transition(self):
        """Advance contact phase, camera and goal dwell once per policy tick."""
        if self.last_tick == self.env.common_step_counter:
            return self
        self.last_tick = self.env.common_step_counter
        self.pending_transition = True
        if self.toy_audit is not None:
            actor_goal = self._obs["goal"]
            previous_hold = self.hold
        if self.staged:
            self.previous_distance, self.prior_hold = self.distance, self.hold
        self._obs = self._observe()
        clock_target = self.clock_target if self.precision_stage else self.moving
        self.phase = self.clock.step(clock_target, None if self.experimental else self.force > 5)
        self._obs["phase"] = self.phase.features
        if self.leg_trial == "precision":
            self._obs["step_request"] = self._step_command(self.phase.features, None, self._obs["goal"])
        self.near = self.distance <= self.task["pos_tol_m"]
        self.failed = (self.tilt > 0.5) | (self.height < 0.21) | self.outside
        if not self.staged:
            self.failed |= self.bad
        if self.experimental:
            mask = torch.ones_like(self.near) if self.risk else self.levels == self.scenes.index("toy")
            self.near &= ~mask | distance_gate(self.pos[:, 0], self.goals[:, 0], toy=self.toy_audit is not None)
            self.failed |= mask & (self.pos[:, 1].abs() > 0.55)
            contact = self._contact_sensor.data
            # The only external shapes in a toy lane are the floor and the toys.
            net = contact.net_normal_forces_w_history.torch
            floor = contact.normal_force_matrix_w_history.torch.sum(3)
            residual = net - floor
            impact = residual.norm(dim=-1)
            if self.staged:
                self.bad = nonfoot_failure(
                    floor, residual, self.others, self.base_link,
                    self.signals.cfg.get("light_touch_max_peak_n", 60.0),
                )
                if self.knee_trial is not None:
                    self.bad = self.knee_trial.filter_failure(self, floor, impact)
                self.failed |= self.bad
            if self.mixed:
                # Body/floor termination above still applies to all rows. Only
                # a toy lane can produce an actual toy hit. Keep the navigation
                # mask intact so empty lanes retain arrival and hold statistics.
                self.toy_rows = self.levels < len(TOY_COUNTS)
                impact.masked_fill_(~self.toy_rows[:, None, None], 0.0)
            load = impact.amax((1, 2))
            if self.placement is not None:
                leg_load = (impact.amax(1)[:, self.leg_indices].amax(-1) if self.leg_trial
                            else impact[:, :, self.soles].amax(1))
                # Score all four feet in the walk zone, regardless of lock
                # success. A lock issued there can still own its final swing
                # across the braking boundary (see PlacementTracker).
                scope = self.step_zone[:, None].expand(-1, 4) if self.precision_stage else self.moving
                self.placement.update(
                    self.foot_pos, self.force, self.placement_target, self.placement_valid,
                    leg_load, scope,
                    touchdown_phase=self.phase if self.precision_stage in ("place", "memory", "field") else None,
                    trace=self.placement_trace, ticks=self.episode_length_buf,
                    choice=self.placement_trace.choice if self.placement_trace is not None else None,
                )
            if self.signals.cfg.get("terminate_on_toy_contact", False):
                self.failed |= mask & (load > self.signals.cfg["collision_force_threshold_n"])
            link_gap = None
            if self.leg_trial in ("geometry", "field"):
                pose = self._robot.data.body_link_pose_w.torch[:, self.knee_links]
                origin = self.origin if self.layouts is None else self.origin + self.layouts.shift
                link_gap = self.labeler.leg_geometry.link_clearance(
                    self.geometry_rows, pose[..., :3] - origin[:, None], matrix_from_quat(pose[..., 3:])
                )
            self.signals.update(
                mask, load, self.foot_pos, self.active_boxes, self.pos, self.goals, self.near, self.failed,
                link_gap=link_gap,
            )
        pose = self.near & (self.heading.abs() <= self.task["yaw_tol_rad"]) & ~self.failed
        self.arrived |= self.near
        self.captured |= pose
        self.stopped = pose & (self.speed < 0.15) & (self.angular[:, 2].abs() < 0.3)
        self.hold = torch.where(self.stopped, self.hold + 1, 0)
        self.settled = self.hold >= self.hold_ticks
        self.success = self.settled
        if self.experimental:
            self.signals.finish(self.settled)
            self.failed |= self.settled & mask & ~self.signals.clean
            self.success = self.settled & ~self.failed
            if self.toy_audit is not None:
                self.toy_audit.observe(self, actor_goal, previous_hold, pose, net, floor, load, impact)
        error = ((self.force > 5).float() - self.phase.stance).abs().mean(-1)
        self.stats[:, :3] += torch.stack((self.slip.mean(-1), error, self.tilt), -1)
        self.stats[:, 3] = torch.maximum(self.stats[:, 3], self.force.amax(-1))
        return self
