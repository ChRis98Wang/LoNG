"""Device-resident T1 observations, action interpolation and episode accounting."""
import torch
from ..phase import PhaseClock, PhaseConfig
from ..task import BUDGET_S, Curriculum
from ..terrain import SCENES
from .task import (DT, goal_features, ground_clearance, lift_bias, reward,
                   sample_goals, terrain_targets)
from .tof import TensorToF


def rotate(q, vec, inverse=False):
    """Apply Isaac Lab 3's xyzw quaternion to one vector per link."""
    xyz = -q[..., :3] if inverse else q[..., :3]
    t = 2 * torch.linalg.cross(xyz, vec)
    return vec + q[..., 3:] * t + torch.linalg.cross(xyz, t)


class IsaacT1Env:
    def __init__(self, cfg, world, seed):
        self.world = world
        self.device, self.n = device, n = cfg["train"]["device"], cfg["train"]["num_envs"]
        self.robot, self.task = r, t = cfg["robot"], cfg["task"]
        self.scene = t["scene"]
        self.warmup = cfg["isaac"]["warmup"]
        if self.warmup and self.scene != "flat":
            raise ValueError("--warmup requires --scene flat. Use --no-warmup for curriculum.")
        self.h0 = cfg["camera"]["nominal_height"]
        self.curriculum = Curriculum(t["window"], t["promote"], t["demote"])
        self.clock = PhaseClock(n, PhaseConfig(**cfg["phase"]), dt=DT, device=device)
        self.camera = TensorToF(cfg, n, device)
        self.camera.rng.manual_seed(seed+1)
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.scale = world.home.new_tensor(r["action_scale"]).repeat(4)
        if self.scale.shape != (12,) or not (self.scale > 0).all() or not 0 <= r["lift_bias_m"] <= .12:
            raise ValueError("invalid joint scales or lift height")
        self.hold_ticks = round(t["hold_s"] / DT)
        if self.hold_ticks < 1:
            raise ValueError("hold_s must be at least one policy step")
        self.budgets = torch.tensor([round(BUDGET_S[k]/DT) for k in SCENES], device=device)
        self.levels, self.ticks, self.hold, self.limit = torch.zeros(4, n, dtype=torch.long, device=device)
        self.arrived, self.captured = torch.zeros(2, n, dtype=torch.bool, device=device)
        self.prev = torch.zeros(n, 12, device=device)
        self.older = torch.zeros_like(self.prev)
        self.stats = torch.zeros(n, 4, device=device)
        self.goals = torch.zeros(n, 3, device=device)
        self.down = world.home.new_tensor([0., 0., -1.]).expand(n, 3)
        self.centres = torch.zeros(n, 4, 3, device=device)
        self.centres[:, 2, 1], self.centres[:, 3, 1] = -.025, .025
        self.radius = world.home.new_tensor([.022, .022, .07, .07]).view(1, 4, 1)

    def reset(self, mask=None):
        ids = (torch.arange(self.n, device=self.device) if mask is None
               else mask.nonzero(as_tuple=True)[0])
        level = self.curriculum.level if self.scene == "curriculum" else SCENES.index(self.scene)
        self.levels[ids] = level
        self.world.reset(ids, self.levels[ids])
        self.boxes = self.world.boxes[self.levels]
        if self.scene == "flat":
            self.boxes = self.boxes[:, :0]
        self.camera.reset(ids)
        self.clock.reset(ids, phase=self.robot["initial_phase"])
        self.goals[ids] = sample_goals(self.levels[ids], generator=self.rng, warmup=self.warmup)
        self.limit[ids] = self.budgets[self.levels[ids]]
        self.ticks[ids] = self.hold[ids] = 0
        self.stats[ids] = self.older[ids] = self.prev[ids] = 0.
        self.arrived[ids] = self.captured[ids] = False
        obs = self._observe(reset_ids=ids, advance=mask is None)
        if mask is not None:
            for key in obs:
                obs[key] = torch.where(mask.view(-1, *([1]*(obs[key].ndim-1))), obs[key], self.obs[key])
        self.obs = obs
        return obs

    def _observe(self, reset_ids=None, advance=True):
        world = self.world
        data = world.robot.data
        root = data.root_link_pose_w.torch
        pos, quat = root[:, :3] - world.origin, root[:, 3:]
        x, y, z, w = quat.unbind(-1)
        yaw = torch.atan2(2*(w*z + x*y), 1-2*(y*y+z*z))
        c, s = yaw.cos(), yaw.sin()
        delta = self.goals[:, :2] - pos[:, :2]
        dx, dy = delta.unbind(-1)
        xy = torch.stack((c*dx+s*dy, -s*dx+c*dy), -1)
        self.distance = delta.norm(dim=-1)
        h = self.goals[:, 2] - yaw
        self.heading = torch.atan2(h.sin(), h.cos())
        gravity = rotate(quat, self.down, inverse=True)
        self.tilt = 1. + gravity[:, 2]
        self.outside = (pos[:, 0].abs() > 6.) | (pos[:, 1].abs() > 4.)
        vel = data.root_link_vel_w.torch
        self.speed = vel[:, :2].norm(dim=-1)
        self.angular = rotate(quat, vel[:, 3:], inverse=True)
        linear = rotate(quat, vel[:, :3], inverse=True)

        # Sensor and articulation ordering are independent. Net normal force
        # approximates the load. Rolling speed uses the velocity of the bottom
        # point, including the wheel link's angular velocity and lateral offset.
        contact = world.contacts.data.net_normal_forces_w.torch.clone()
        if reset_ids is not None:
            contact[reset_ids] = 0.
        normals = contact[:, world.soles]
        self.force = normals.norm(dim=-1)
        self.bad = (contact[:, world.others].norm(dim=-1) > 5).any(-1)
        pose = data.body_link_pose_w.torch[:, world.feet]
        foot_vel = data.body_link_vel_w.torch[:, world.feet]
        offset = rotate(pose[..., 3:], self.centres)
        feet = pose[..., :3] + offset - world.origin[:, None]
        unit = normals / self.force[..., None].clamp_min(1.e-6)
        vc = foot_vel[..., :3] + torch.linalg.cross(foot_vel[..., 3:], offset-unit*self.radius)
        tangential = vc - (vc * unit).sum(-1, keepdim=True) * unit
        self.slip = tangential.norm(dim=-1) * (self.force > 5)
        self.height, self.gap = ground_clearance(self.boxes, pos, feet)

        q = data.joint_pos.torch[:, world.legs]
        v = data.joint_vel.torch
        clean = torch.cat((linear, self.angular, gravity, q-world.home, .05*v[:, world.legs],
                           .05*v[:, world.wheels], self.prev), -1)
        noisy = clean.clone()
        noisy[:, :35] += torch.randn((self.n, 35), generator=self.rng, device=self.device) * self.robot["proprio_noise"]
        xy_n = xy + torch.randn(xy.shape, device=self.device, generator=self.rng) * self.robot["goal_noise_m"]
        # Convert XYZW -> WXYZ exactly once, just at the sensor boundary.
        qw = quat.roll(1, dims=-1)
        grid, timing = (self.camera.update(pos, qw, self.boxes) if advance
                        else self.camera.observe(pos, qw))
        return dict(proprio=noisy, clean_proprio=clean, goal=goal_features(xy_n, self.heading),
                    clean_goal=goal_features(xy, self.heading), phase=self.clock.observe().features,
                    grid=grid, timing=timing, contact=self.force/100,
                    remaining=(1.-self.ticks/self.limit).clamp_min(0)[:, None],
                    **terrain_targets(self.boxes, pos, yaw, feet, self.h0))

    def step(self, raw):
        a = raw.detach().clamp(-1, 1)
        goal = self.obs["goal"]
        moving = ((goal[:, 2].expm1() > self.task["pos_tol_m"]) |
                  (torch.atan2(goal[:, 4], goal[:, 3]).abs() > self.task["yaw_tol_rad"]))
        command = self.world.home + a * self.scale
        if self.robot["lift_bias_m"]:
            command += lift_bias(self.clock.preview(moving).swing, self.robot["lift_bias_m"])
        self.world.advance(command.clamp(self.world.lo, self.world.hi))
        self.ticks += 1
        older, previous = self.older, self.prev
        self.older, self.prev = previous, a
        self.obs = self._observe()
        phase = self.clock.step(moving, self.force > 5)
        self.obs["phase"] = phase.features
        near = self.distance <= self.task["pos_tol_m"]
        failed = self.bad | (self.tilt > .5) | (self.height < .21) | self.outside
        pose = near & (self.heading.abs() <= self.task["yaw_tol_rad"]) & ~failed
        self.arrived |= near
        self.captured |= pose
        stopped = pose & (self.speed < .15) & (self.angular[:, 2].abs() < .3)
        self.hold = torch.where(stopped, self.hold + 1, 0)
        gate = self.arrived | (self.ticks >= self.limit-self.hold_ticks)
        rewards, error = reward(robot=self.robot, distance=self.distance, heading=self.heading,
                                speed=self.speed, tilt=self.tilt, angular=self.angular,
                                force=self.force, slip=self.slip, gap=self.gap, phase=phase,
                                action=a, previous=previous, older=older, gate=gate, near=near,
                                failed=failed, standing=stopped)
        success = self.hold >= self.hold_ticks
        trunc = (success | (self.ticks >= self.limit)) & ~failed
        self.stats[:, :3] += torch.stack((self.slip.mean(-1), error, self.tilt), -1)
        self.stats[:, 3] = torch.maximum(self.stats[:, 3], self.force.amax(-1))
        return self.obs, rewards, failed, trunc, self._records(failed, trunc, success)

    def _records(self, failed, trunc, success):
        ids = (failed | trunc).nonzero(as_tuple=True)[0]
        if ids.numel() == 0:
            return []
        summary = torch.stack((ids, self.levels[ids], success[ids], failed[ids],
                               self.captured[ids], self.ticks[ids], self.distance[ids],
                               self.heading[ids].abs(), *self.stats[ids].unbind(-1)), -1)
        rows = []
        for i, j, ok, bad, cap, ticks, d, yaw, slip, mae, tilt, peak in summary.tolist():
            name = SCENES[int(j)]
            rows.append(dict(env=int(i), scene=name, reason="failure" if bad else
                             ("success" if ok else "timeout"), captured=bool(cap),
                             duration_s=ticks*DT, distance_m=d, yaw_error_rad=yaw,
                             slip_m_s=slip/ticks, phase_mae=mae/ticks, tilt=tilt/ticks,
                             peak_sampled_n=peak, warmup=self.warmup))
            if self.scene == "curriculum":
                self.curriculum.record(name, bool(ok))
        return rows
