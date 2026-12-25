"""T1-V2 aligned physical, observation-delay, and 5-stage depth DR (exact match to QD1AMPCfg / LeggedRobot)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class T1V2PhysicalDRCfg:
    """Physical DR aligned 1:1 with QD1AMPCfg.domain_rand."""

    randomize_friction: bool = True
    friction_range: tuple[float, float] = (0.5, 2.0)
    randomize_restitution: bool = True
    restitution_range: tuple[float, float] = (0.0, 0.0)

    randomize_base_mass: bool = True
    added_mass_range: tuple[float, float] = (0.0, 3.0)
    randomize_link_mass: bool = True
    link_mass_range: tuple[float, float] = (0.8, 1.2)
    randomize_com_pos: bool = True
    com_x_pos_range: tuple[float, float] = (-0.05, 0.05)
    com_y_pos_range: tuple[float, float] = (-0.05, 0.05)
    com_z_pos_range: tuple[float, float] = (-0.05, 0.05)

    push_robots: bool = True
    push_interval_s: float = 5.0
    min_push_interval_s: float = 3.0
    max_push_vel_xy: float = 1.5

    randomize_gains: bool = True
    stiffness_multiplier_range: tuple[float, float] = (0.8, 1.2)
    damping_multiplier_range: tuple[float, float] = (0.8, 1.2)
    randomize_motor_strength: bool = True
    motor_strength_range: tuple[float, float] = (0.8, 1.2)
    randomize_action_latency: bool = True
    latency_range: tuple[float, float] = (0.00, 0.005)

    randomize_observation_delay: bool = True
    joint_observation_delay_range: tuple[float, float] = (0.002, 0.008)
    imu_observation_delay_range: tuple[float, float] = (0.002, 0.008)
    observation_delay_step: float = 0.001
    sim_dt: float = 0.002


@dataclass(frozen=True)
class T1V2DepthDRCfg:
    """5-stage ToF / Depth noise & delay pipeline aligned 1:1 with QD1AMPCfg.depth & LeggedRobot."""

    position: tuple[float, float, float] = (0.285, 0.0, -0.015)
    camera_pos_x_range: tuple[float, float] = (-0.01, 0.01)
    camera_pos_y_range: tuple[float, float] = (-0.01, 0.01)
    camera_pos_z_range: tuple[float, float] = (-0.01, 0.01)
    y_angle_deg: tuple[float, float] = (3.0, 11.5)
    x_angle_deg: tuple[float, float] = (0.0, 0.0)
    z_angle_deg: tuple[float, float] = (0.0, 0.0)
    horizontal_fov_deg: float = 82.0

    randomize_delay: bool = True
    delay_range_s: tuple[float, float] = (0.04, 0.12)
    delay_step_s: float = 0.02
    capture_interval: int = 1
    update_interval: int = 5
    control_dt: float = 0.02

    near_clip: float = 0.0
    far_clip: float = 2.0
    global_offset_noise: float = 0.02
    gaussian_noise_c_range: float = 0.05

    enable_edge_noise: bool = True
    edge_gradient_threshold: float = 0.08
    edge_dilation_radius: int = 1
    edge_noise_probability: float = 0.85
    edge_noise_mode: str = "max_depth"  # "max_depth", "zero_depth", "shuffle"

    enable_hole_noise: bool = True
    hole_probability: float = 0.50
    hole_scale: int = 8
    hole_threshold: float = 0.58
    hole_temporal_speed: float = 0.10

    enable_depth_gaussian_blur: bool = False
    depth_gaussian_blur_kernel_size: int = 3
    depth_gaussian_blur_sigma: float = 1.5


def sample_t1v2_physical_dr_np(
    num_envs: int,
    rng: np.random.Generator,
    cfg: T1V2PhysicalDRCfg = T1V2PhysicalDRCfg(),
    num_links: int = 16,
    num_dofs: int = 12,
) -> dict[str, np.ndarray]:
    u = rng.uniform
    n_joint_bins = int(round((cfg.joint_observation_delay_range[1] - cfg.joint_observation_delay_range[0]) / cfg.observation_delay_step)) + 1
    n_imu_bins = int(round((cfg.imu_observation_delay_range[1] - cfg.imu_observation_delay_range[0]) / cfg.observation_delay_step)) + 1

    joint_delay_s = cfg.joint_observation_delay_range[0] + rng.integers(0, n_joint_bins, size=num_envs) * cfg.observation_delay_step
    imu_delay_s = cfg.imu_observation_delay_range[0] + rng.integers(0, n_imu_bins, size=num_envs) * cfg.observation_delay_step

    return {
        "friction": u(*cfg.friction_range, size=num_envs).astype(np.float32),
        "restitution": u(*cfg.restitution_range, size=num_envs).astype(np.float32),
        "added_mass_kg": u(*cfg.added_mass_range, size=num_envs).astype(np.float32),
        "link_mass_scale": u(*cfg.link_mass_range, size=(num_envs, num_links)).astype(np.float32),
        "com_offset_xyz_m": np.stack([
            u(*cfg.com_x_pos_range, size=num_envs),
            u(*cfg.com_y_pos_range, size=num_envs),
            u(*cfg.com_z_pos_range, size=num_envs),
        ], axis=-1).astype(np.float32),
        "kp_scale": u(*cfg.stiffness_multiplier_range, size=(num_envs, num_dofs)).astype(np.float32),
        "kd_scale": u(*cfg.damping_multiplier_range, size=(num_envs, num_dofs)).astype(np.float32),
        "motor_strength": u(*cfg.motor_strength_range, size=(num_envs, num_dofs)).astype(np.float32),
        "action_latency_s": u(*cfg.latency_range, size=num_envs).astype(np.float32),
        "joint_obs_delay_s": joint_delay_s.astype(np.float32),
        "imu_obs_delay_s": imu_delay_s.astype(np.float32),
    }


def interpolate_obs_delay_np(history: np.ndarray, delays_s: np.ndarray, write_idx: int, sim_dt: float = 0.002) -> np.ndarray:
    num_envs, hist_len, _ = history.shape
    delay_steps = np.clip(delays_s / sim_dt, 0.0, float(hist_len - 1))
    recent_lag = np.floor(delay_steps).astype(np.int64)
    older_lag = np.ceil(delay_steps).astype(np.int64)
    alpha = (delay_steps - recent_lag)[:, None]

    rows = np.arange(num_envs)
    recent_idx = (write_idx - recent_lag) % hist_len
    older_idx = (write_idx - older_lag) % hist_len
    recent = history[rows, recent_idx]
    older = history[rows, older_idx]
    return (recent + (older - recent) * alpha).astype(np.float32)


def sample_t1v2_depth_dr_np(
    num_envs: int,
    rng: np.random.Generator,
    cfg: T1V2DepthDRCfg = T1V2DepthDRCfg(),
) -> dict[str, np.ndarray]:
    u = rng.uniform
    n_delay_bins = int(round((cfg.delay_range_s[1] - cfg.delay_range_s[0]) / cfg.delay_step_s)) + 1
    min_delay_steps = int(round(cfg.delay_range_s[0] / cfg.control_dt))
    stride_steps = int(round(cfg.delay_step_s / cfg.control_dt))
    delay_steps = min_delay_steps + rng.integers(0, n_delay_bins, size=num_envs) * stride_steps

    return {
        "cam_pos_offset_xyz": np.stack([
            u(*cfg.camera_pos_x_range, size=num_envs),
            u(*cfg.camera_pos_y_range, size=num_envs),
            u(*cfg.camera_pos_z_range, size=num_envs),
        ], axis=-1).astype(np.float32),
        "cam_pitch_deg": u(*cfg.y_angle_deg, size=num_envs).astype(np.float32),
        "delay_steps": delay_steps.astype(np.int64),
        "noise_offset": u(-cfg.global_offset_noise, cfg.global_offset_noise, size=num_envs).astype(np.float32),
        "noise_c0": u(-cfg.gaussian_noise_c_range, cfg.gaussian_noise_c_range, size=num_envs).astype(np.float32),
        "noise_c1": u(-cfg.gaussian_noise_c_range, cfg.gaussian_noise_c_range, size=num_envs).astype(np.float32),
        "noise_c2": u(-cfg.gaussian_noise_c_range, cfg.gaussian_noise_c_range, size=num_envs).astype(np.float32),
    }


def apply_t1v2_depth_pipeline_np(
    depth_m: np.ndarray,
    params: dict[str, np.ndarray],
    rng: np.random.Generator,
    cfg: T1V2DepthDRCfg = T1V2DepthDRCfg(),
    prev_hole_field: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    out = np.asarray(depth_m, dtype=np.float32).copy()
    batch, height, width = out.shape

    if cfg.global_offset_noise > 0.0:
        out = out + params["noise_offset"][:, None, None]

    if cfg.gaussian_noise_c_range > 0.0:
        c0 = params["noise_c0"][:, None, None]
        c1 = params["noise_c1"][:, None, None]
        c2 = params["noise_c2"][:, None, None]
        std = np.abs(c0 + c1 * out + c2 * (out ** 2))
        out = out + rng.standard_normal(out.shape).astype(np.float32) * std

    zero_edge_mask = None
    if cfg.enable_edge_noise:
        padded = np.pad(out, ((0, 0), (1, 1), (1, 1)), mode="edge")
        smooth = (
            padded[:, :-2, :-2] + padded[:, :-2, 1:-1] + padded[:, :-2, 2:]
            + padded[:, 1:-1, :-2] + padded[:, 1:-1, 1:-1] + padded[:, 1:-1, 2:]
            + padded[:, 2:, :-2] + padded[:, 2:, 1:-1] + padded[:, 2:, 2:]
        ) / 9.0
        grad = np.zeros_like(smooth)
        dx = np.abs(smooth[:, :, 1:] - smooth[:, :, :-1])
        dy = np.abs(smooth[:, 1:, :] - smooth[:, :-1, :])
        grad[:, :, 1:] += dx
        grad[:, :, :-1] += dx
        grad[:, 1:, :] += dy
        grad[:, :-1, :] += dy
        edge_mask = grad >= cfg.edge_gradient_threshold
        r = max(0, int(cfg.edge_dilation_radius))
        if r > 0:
            ep = np.pad(edge_mask, ((0, 0), (r, r), (r, r)), mode="constant", constant_values=False)
            dil = np.zeros_like(edge_mask)
            for di in range(2 * r + 1):
                for dj in range(2 * r + 1):
                    dil |= ep[:, di:di + height, dj:dj + width]
            edge_mask = dil
        edge_mask &= rng.random(out.shape) < cfg.edge_noise_probability
        if cfg.edge_noise_mode == "zero_depth":
            out = np.where(edge_mask, 0.0, out)
            zero_edge_mask = edge_mask
        elif cfg.edge_noise_mode == "shuffle":
            p_shuf = np.pad(out, ((0, 0), (1, 1), (1, 1)), mode="edge")
            neigh = np.stack([
                p_shuf[:, 1:-1, :-2],
                p_shuf[:, 1:-1, 2:],
                p_shuf[:, :-2, 1:-1],
                p_shuf[:, 2:, 1:-1],
            ], axis=1)
            choice = rng.integers(0, 4, size=out.shape)
            b_idx = np.arange(batch)[:, None, None]
            h_idx = np.arange(height)[None, :, None]
            w_idx = np.arange(width)[None, None, :]
            shuffled = neigh[b_idx, choice, h_idx, w_idx]
            out = np.where(edge_mask, shuffled, out)
        else:
            out = np.where(edge_mask, cfg.far_clip, out)

    scale = max(2, int(cfg.hole_scale))
    grid_h = max(2, (height + scale - 1) // scale)
    grid_w = max(2, (width + scale - 1) // scale)
    rand_field = rng.random((batch, grid_h, grid_w)).astype(np.float32)
    if prev_hole_field is not None and prev_hole_field.shape == rand_field.shape:
        speed = float(np.clip(cfg.hole_temporal_speed, 0.0, 1.0))
        hole_field = prev_hole_field * (1.0 - speed) + rand_field * speed
    else:
        hole_field = rand_field

    if cfg.enable_hole_noise:
        ys = np.linspace(0, grid_h - 1, height, dtype=np.float32)
        xs = np.linspace(0, grid_w - 1, width, dtype=np.float32)
        y0 = np.floor(ys).astype(np.int64)
        x0 = np.floor(xs).astype(np.int64)
        y1 = np.minimum(y0 + 1, grid_h - 1)
        x1 = np.minimum(x0 + 1, grid_w - 1)
        wy = (ys - y0)[None, :, None]
        wx = (xs - x0)[None, None, :]
        top = hole_field[:, y0[:, None], x0[None, :]] * (1.0 - wx) + hole_field[:, y0[:, None], x1[None, :]] * wx
        bot = hole_field[:, y1[:, None], x0[None, :]] * (1.0 - wx) + hole_field[:, y1[:, None], x1[None, :]] * wx
        up = top * (1.0 - wy) + bot * wy
        hole_mask = (up >= cfg.hole_threshold) & (rng.random(out.shape) < cfg.hole_probability)
        out = np.where(hole_mask, cfg.far_clip, out)

    if cfg.enable_depth_gaussian_blur:
        k = max(1, int(cfg.depth_gaussian_blur_kernel_size))
        if k % 2 == 0:
            k += 1
        if k > 1:
            sigma = max(float(cfg.depth_gaussian_blur_sigma), 1e-6)
            coords = np.arange(k, dtype=np.float32) - (k - 1) / 2.0
            k1d = np.exp(-0.5 * (coords / sigma) ** 2)
            k1d /= k1d.sum()
            k2d = np.outer(k1d, k1d)
            pad = k // 2
            pb = np.pad(out, ((0, 0), (pad, pad), (pad, pad)), mode="edge")
            blurred = np.zeros_like(out)
            for di in range(k):
                for dj in range(k):
                    blurred += k2d[di, dj] * pb[:, di:di + height, dj:dj + width]
            out = blurred

    np.clip(out, cfg.near_clip, cfg.far_clip, out=out)
    if zero_edge_mask is not None:
        out = np.where(zero_edge_mask, 0.0, out)
    return out.astype(np.float32), hole_field.astype(np.float32)
