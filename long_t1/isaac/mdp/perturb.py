"""Batched reset-time Newton randomization. Always start from the unmodified model."""

import math

import torch
from isaaclab_newton.envs.mdp.events import RigidBodyMaterialWriter


class Randomizer:
    def __init__(self, state, settings):
        self.r = state._robot
        self.robot_cfg = state.robot_cfg
        self.rng = state.rng
        self.cfg = settings.get("domain_rand") or settings["toy"]["domain_randomization"]["physical"]
        self.pure = "domain_rand" in settings
        self.dt = state.env.step_dt
        self.mass = self.r.data.body_mass.torch.clone()
        self.com = self.r.data.body_com_pos_b.torch.clone()
        self.inertia = self.r.data.body_inertia.torch.clone().reshape(*self.mass.shape, 9)
        self.base = self.r.body_names.index("BASELINK")
        self.material = RigidBodyMaterialWriter(state.env.sim, self.r, slice(None))
        self.wheels = state.wheels
        self.legs = state.legs
        self.joints = [int(i) for i in self.legs.tolist()]
        self.kp = state.robot_cfg["kp"]
        self.kd = state.robot_cfg["kd"]
        z = self.mass.new_zeros
        n = state.num_envs
        self.bias = z(n, 12)
        self.lag = z(n, 1)
        self.feedback = z(n, 32)
        self.prev = z(n, 32)
        self.ready = torch.zeros(n, device=self.mass.device, dtype=torch.bool)
        self.offset = z(n, 32)
        self.noise = z(n, 32)
        self.goal_bias = z(n, 3)
        self.push = z(n, 6)
        self.next_push = z(n)
        self.friction = z(n, 1)
        self.restitution = z(n, 1)

    def reset(self, ids, q, v, physical_prob=1.0):
        n = len(ids)
        if not n:
            return
        cfg = self.cfg
        device = self.mass.device

        def rand(*shape):
            return torch.rand(n, *shape, device=device, generator=self.rng)

        full = rand(1) < physical_prob
        strength = torch.where(full, 1.0, cfg.get("weak_scale", 0.2))

        def sample(key, other, width=1, center=1.0):
            a, b = cfg[key if self.pure else other]
            return center + strength * (a - center + (b - a) * rand(width))

        def sym(radius, width):
            return (rand(width) * 2 - 1) * radius * strength

        self.ready[ids] = False
        self.friction[ids] = sample("friction_range", "sliding_friction", center=0.9)
        if self.pure:
            self.restitution[ids] = sample("restitution_range", "", center=0.0)
        mask = torch.zeros_like(self.ready)
        mask[ids] = True
        self.material.write_mask(
            self.friction.expand(-1, self.material.num_shapes),
            self.restitution.expand(-1, self.material.num_shapes),
            mask,
        )
        scale = sample("link_mass_range", "link_mass_scale", self.mass.shape[1])
        scale[:, self.base] = 1.0
        masses = self.mass[ids] * scale
        masses[:, self.base] += sample("added_mass_range", "base_added_mass_kg", center=0.0)[:, 0]
        self.r.set_masses_index(masses=masses, env_ids=ids)
        iscale = scale if self.pure else sample("", "link_inertia_scale", scale.shape[1])
        self.r.set_inertias_index(inertias=self.inertia[ids] * iscale[:, :, None], env_ids=ids)
        com = self.com[ids].clone()
        com[:, self.base] += sample("com_xyz_range", "base_com_offset_m", 3, 0.0)
        self.r.set_coms_index(coms=com, env_ids=ids)
        joint = dict(joint_ids=self.joints, env_ids=ids)
        kp = self.kp * sample("stiffness_multiplier_range", "kp_scale", 12)
        kd = self.kd * sample("damping_multiplier_range", "kd_scale", 12)
        if not self.pure:
            kd += sample("", "joint_damping", 12, 0.0)
            self.r.write_joint_armature_to_sim_index(
                armature=0.002 * sample("", "armature_scale", 12), **joint
            )
            self.r.write_joint_friction_coefficient_to_sim_index(
                joint_friction_coeff=sample("", "joint_friction", 12, 0.0), **joint
            )
        self.r.write_joint_stiffness_to_sim_index(stiffness=kp, **joint)
        self.r.write_joint_damping_to_sim_index(damping=kd, **joint)
        limits = cfg.get("effort_limit_nm", 32.0) * sample("motor_strength_range", "motor_strength_scale", 12)
        self.r.write_joint_effort_limit_to_sim_index(limits=limits, **joint)
        if self.pure:
            self.lag[ids] = sample("action_latency_range", "", center=0.0) / self.dt
            if cfg["randomize_observation_delay"]:
                for sl, key in [(slice(0, 6), "imu"), (slice(6, 32), "joint")]:
                    unit = cfg["observation_delay_step"]
                    self.feedback[ids, sl] = (
                        (sample(key + "_observation_delay_range", "", center=0.0) / unit).round()
                        * unit
                        / self.dt
                    )
            self.next_push[ids] = (
                rand(1)[:, 0] * (cfg["push_interval_s"] - cfg["min_push_interval_s"])
                + cfg["min_push_interval_s"]
            )
            self.push[ids, :2] = sym(cfg["max_push_vel_xy"], 2)
            self.goal_bias[ids, :2] = sym(self.robot_cfg["goal_noise_m"], 2)
            self.noise[ids, :6] = self.robot_cfg["proprio_noise"]
            self.noise[ids, 6:18] = 0.005
            self.noise[ids, 18:] = 0.005
        else:
            for field, key in [(self.lag, "action_delay_ms"), (self.feedback, "feedback_delay_ms")]:
                values = q.new_tensor(cfg[key])
                field[ids] = values[(rand(1) * len(values)).long()] * full / (1000 * self.dt)
            self.bias[ids] = sample("", "pd_pos_bias_rad", 12, 0.0)
            q[:, self.legs] += sample("", "init_joint_offset_rad", 12, 0.0)
            v[:, self.wheels] = sample("", "init_wheel_vel_rad_s", 2, 0.0)
            self.offset[ids, :3] = sym(cfg["gyro_bias_rad_s"], 3)
            self.offset[ids, 3:5] = sym(cfg["gravity_xy_bias"], 2)
            self.offset[ids, 6:18] = sym(cfg["joint_pos_bias_rad"], 12)
            self.noise[ids, :3] = strength * cfg["gyro_noise_rad_s"]
            self.noise[ids, 3:5] = strength * cfg["gravity_xy_noise"]
            self.noise[ids, 6:18] = strength * cfg["joint_pos_noise_rad"]
            self.noise[ids, 18:] = strength * cfg["joint_vel_noise_rad_s"] * 0.05
            self.goal_bias[ids, :2] = sym(cfg["waypoint_xy_bias_m"], 2)
            self.goal_bias[ids, 2:] = sym(math.radians(cfg["waypoint_yaw_bias_deg"]), 1)
            self.next_push[ids] = sample("", "push_first_s", center=1.0)[:, 0]
            # Equivalent linear impulse, not a sustained external force.
            impulse = cfg["push_duration_s"] / masses.sum(1, keepdim=True)
            self.push[ids, :2] = sym(cfg["push_force_xy_n"], 2) * impulse
            self.push[ids, 2:3] = sample("", "push_force_z_n", center=0.0) * impulse

    def disturb(self, seconds):
        ids = (seconds >= self.next_push).nonzero().flatten()
        if ids.numel():
            velocity = self.r.data.root_com_vel_w.torch[ids] + self.push[ids]
            self.r.write_root_com_velocity_to_sim_index(root_velocity=velocity, env_ids=ids)
            self.next_push[ids] += self.cfg["push_interval_s"]
            self.push[ids, :2] = -self.push[ids, :2]

    def read(self, sensors, ids):
        current = (
            sensors[:, :32]
            + self.offset
            + torch.randn(self.noise.shape, device=self.noise.device, generator=self.rng) * self.noise
        )
        blended = torch.lerp(current, self.prev, self.feedback * self.ready[:, None])
        chosen = slice(None) if ids is None else ids
        self.prev[chosen] = current[chosen]
        self.ready[chosen] = True
        return torch.cat((blended, sensors[:, 32:]), 1)
