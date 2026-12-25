"""Comprehensive unit tests for T1-V2 aligned DR, Risk Field wiring, and Pure LoNG 7-terrain + Universal Trot."""

from __future__ import annotations

import unittest

import numpy as np

from long_t1.isaac.mdp.t1v2_dr_aligned import (
    T1V2DepthDRCfg,
    T1V2PhysicalDRCfg,
    apply_t1v2_depth_pipeline_np,
    interpolate_obs_delay_np,
    sample_t1v2_depth_dr_np,
    sample_t1v2_physical_dr_np,
)
from long_t1.pure_toy_trot_task import (
    PureMultiTerrainCurriculum,
    compute_pure_long_rewards_np,
    compute_trot_support_patterns_np,
)
from long_t1.pure_toy_trot_terrain import PURE_BUDGET_S, PURE_SCENES, pure_layout, pure_sample_goal
from long_t1.risk_wiring import build_soft_risk_target_from_height_np


class TestT1V2AlignedDR(unittest.TestCase):
    def test_physical_and_obs_delay_ranges(self) -> None:
        rng = np.random.default_rng(2026)
        cfg = T1V2PhysicalDRCfg()
        dr = sample_t1v2_physical_dr_np(256, rng, cfg)
        self.assertTrue(np.all((dr["friction"] >= 0.5) & (dr["friction"] <= 2.0)))
        self.assertTrue(np.all(dr["restitution"] == 0.0))
        self.assertTrue(np.all((dr["added_mass_kg"] >= 0.0) & (dr["added_mass_kg"] <= 3.0)))
        self.assertTrue(np.all((dr["link_mass_scale"] >= 0.8) & (dr["link_mass_scale"] <= 1.2)))
        self.assertTrue(np.all(np.abs(dr["com_offset_xyz_m"]) <= 0.05 + 1e-6))
        self.assertTrue(np.all((dr["kp_scale"] >= 0.8) & (dr["kp_scale"] <= 1.2)))
        self.assertTrue(np.all((dr["kd_scale"] >= 0.8) & (dr["kd_scale"] <= 1.2)))
        self.assertTrue(np.all((dr["motor_strength"] >= 0.8) & (dr["motor_strength"] <= 1.2)))
        self.assertTrue(np.all((dr["action_latency_s"] >= 0.0) & (dr["action_latency_s"] <= 0.005)))
        self.assertTrue(np.all((dr["joint_obs_delay_s"] >= 0.002 - 1e-6) & (dr["joint_obs_delay_s"] <= 0.008 + 1e-6)))
        self.assertTrue(np.all((dr["imu_obs_delay_s"] >= 0.002 - 1e-6) & (dr["imu_obs_delay_s"] <= 0.008 + 1e-6)))

        hist = np.zeros((2, 6, 3), dtype=np.float32)
        hist[:, 4, :] = 10.0
        hist[:, 3, :] = 20.0
        hist[:, 2, :] = 30.0
        interp = interpolate_obs_delay_np(hist, np.array([0.003, 0.002], dtype=np.float32), write_idx=4, sim_dt=0.002)
        np.testing.assert_allclose(interp[0], 25.0, atol=1e-4)
        np.testing.assert_allclose(interp[1], 20.0, atol=1e-4)

    def test_5stage_depth_pipeline(self) -> None:
        rng = np.random.default_rng(7)
        cfg = T1V2DepthDRCfg()
        params = sample_t1v2_depth_dr_np(8, rng, cfg)
        self.assertTrue(np.all((params["delay_steps"] >= 2) & (params["delay_steps"] <= 6)))
        self.assertTrue(np.all((params["cam_pitch_deg"] >= 3.0) & (params["cam_pitch_deg"] <= 11.5)))

        depth = np.full((8, 32, 32), 1.0, dtype=np.float32)
        depth[:, :, 16:] = 1.6
        out1, hf1 = apply_t1v2_depth_pipeline_np(depth, params, rng, cfg)
        out2, hf2 = apply_t1v2_depth_pipeline_np(depth, params, rng, cfg, prev_hole_field=hf1)
        self.assertEqual(out1.shape, depth.shape)
        self.assertTrue(np.all((out1 >= cfg.near_clip) & (out1 <= cfg.far_clip)))
        self.assertTrue(np.any(out1 == cfg.far_clip))
        self.assertFalse(np.allclose(hf1, hf2))
        cfg_shuf = T1V2DepthDRCfg(edge_noise_mode="shuffle", enable_depth_gaussian_blur=True)
        out_shuf, _ = apply_t1v2_depth_pipeline_np(depth, params, rng, cfg_shuf)
        self.assertEqual(out_shuf.shape, depth.shape)
        self.assertTrue(np.all((out_shuf >= cfg_shuf.near_clip) & (out_shuf <= cfg_shuf.far_clip)))


class TestPureLongMultiTerrainAndUniversalTrot(unittest.TestCase):
    def test_all_7_terrains_generate_and_sample_goals(self) -> None:
        self.assertEqual(PURE_SCENES, ("flat", "post", "l_wall", "u_wall", "stairs", "mixed", "toy"))
        rng = np.random.default_rng(42)
        for scene in PURE_SCENES:
            boxes = pure_layout(scene, seed=2026)
            goal = pure_sample_goal(scene, rng)
            self.assertEqual(boxes.ndim, 2)
            self.assertEqual(boxes.shape[1], 5)
            self.assertEqual(goal.shape, (3,))
            self.assertIn(scene, PURE_BUDGET_S)
            if scene == "toy":
                self.assertEqual(len(boxes), 32)

    def test_trot_gait_enforced_on_every_terrain_and_toy_special_gated(self) -> None:
        trot_force = np.array([[40.0, 0.0, 0.0, 40.0], [40.0, 0.0, 0.0, 40.0]], dtype=np.float32)
        bound_force = np.array([[40.0, 40.0, 0.0, 0.0], [40.0, 40.0, 0.0, 0.0]], dtype=np.float32)
        pat_trot = compute_trot_support_patterns_np(trot_force)
        pat_bound = compute_trot_support_patterns_np(bound_force)
        self.assertTrue(np.all(pat_trot["trot_support"]))
        self.assertTrue(np.all(pat_bound["bound_support"]))

        common = dict(
            distance=np.array([1.0, 1.0], dtype=np.float32),
            heading=np.zeros(2, dtype=np.float32),
            speed=np.array([0.6, 0.6], dtype=np.float32),
            tilt=np.zeros(2, dtype=np.float32),
            angular=np.zeros((2, 3), dtype=np.float32),
            slip=np.zeros((2, 4), dtype=np.float32),
            gap=np.full((2, 4), 0.06, dtype=np.float32),
            phase_stance=np.array([[1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]], dtype=np.float32),
            phase_swing=np.array([[0.0, 1.0, 1.0, 0.0], [0.0, 1.0, 1.0, 0.0]], dtype=np.float32),
            action=np.zeros((2, 12), dtype=np.float32),
            previous=np.zeros((2, 12), dtype=np.float32),
            older=np.zeros((2, 12), dtype=np.float32),
            gate=np.ones(2, dtype=np.float32),
            near=np.zeros(2, dtype=np.float32),
            failed=np.zeros(2, dtype=np.float32),
            standing=np.zeros(2, dtype=np.float32),
            is_toy_terrain=np.array([False, True]),
            toy_edt_risk=np.array([1.0, 1.0], dtype=np.float32),
            toy_route_guard=np.array([-0.12, -0.12], dtype=np.float32),
            toy_collision_event=np.array([1.0, 1.0], dtype=np.float32),
        )
        rew_trot, _ = compute_pure_long_rewards_np(force=trot_force, **common)
        rew_bound, _ = compute_pure_long_rewards_np(force=bound_force, **common)
        self.assertGreater(rew_trot[0, 0], rew_bound[0, 0])
        self.assertGreater(rew_trot[1, 0], rew_bound[1, 0])
        self.assertGreater(rew_trot[0, 0], rew_trot[1, 0])
        self.assertGreater(rew_trot[0, 1], rew_trot[1, 1])

    def test_curriculum_pass_rules_all_7_scenes(self) -> None:
        cur = PureMultiTerrainCurriculum(window=4, promote=0.75, demote=0.25)
        for _ in range(4):
            cur.record("flat", arrived=True)
        self.assertEqual(PURE_SCENES[cur.level], "post")

        cur.level = PURE_SCENES.index("toy")
        cur.results.clear()
        cur.record("toy", arrived=True, collision_events=4, peak_force_n=90.0)
        self.assertFalse(cur.results[-1])
        cur.record("toy", arrived=True, collision_events=1, peak_force_n=25.0)
        self.assertTrue(cur.results[-1])

    def test_soft_risk_target_shape_and_decay(self) -> None:
        h = np.zeros((2, 40, 30), dtype=np.float32)
        h[0, 20, 15] = 0.05
        soft = build_soft_risk_target_from_height_np(h, edge_threshold_m=0.015)
        self.assertEqual(soft.shape, (2, 40, 30))
        self.assertAlmostEqual(float(soft[0, 20, 15]), 1.0, places=5)
        self.assertAlmostEqual(float(soft[0, 20, 16]), 0.55, places=5)
        self.assertAlmostEqual(float(soft[0, 20, 17]), 0.20, places=5)
        self.assertAlmostEqual(float(soft[0, 0, 0]), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
