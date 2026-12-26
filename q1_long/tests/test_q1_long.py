import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import mujoco
import numpy as np
import torch

from q1_core import Camera, Q1Env, SOLE_POINTS, gait_frequency
from q1_core.course import Terrain, shoelace, support_fraction
from q1_long.evaluate import evaluate
from q1_long.geometry import Legs, sole_quadrature
from q1_long.planner import Footholds
from q1_long.ppo import PPOConfig, gae, update
from q1_long.runtime import ActorRuntime, make_model, make_spec, save_checkpoint, stack
from q1_long.sensors import HEIGHT_CENTER, SensorGrid
from q1_long.shadow import Shadow, replay
from q1_long.task import Curriculum, LandingTask, targets
from q1_long.train import World, collect


class CoreMath(unittest.TestCase):
    def test_separate_horizons_and_truncation_bootstrap(self):
        rewards = torch.tensor([[[0., 0.]], [[0., 0.]]])
        values = torch.zeros_like(rewards)
        after = torch.tensor([[[1., 1.]], [[0., 0.]]])
        ends = torch.tensor([[False], [True]])
        timeout = torch.tensor([[True], [False]])
        advantages, _ = gae(rewards, values, after, ends, timeout)
        torch.testing.assert_close(advantages[0, 0], torch.tensor([.95, .997]))
        torch.testing.assert_close(advantages[1], torch.zeros(1, 2))

    def test_measured_area_and_partial_support(self):
        polygon = SOLE_POINTS[:, :2]
        _, weights = sole_quadrature(SOLE_POINTS)
        area = shoelace(polygon)
        self.assertAlmostEqual(float(weights.sum()), area, delta=1e-9)
        self.assertAlmostEqual(area, 0.0088017301945, places=11)
        terrain = Terrain(np.array([[-.2, .1, 0., .1, .035]]), np.zeros(2))
        covered = support_fraction(terrain, polygon, .035)
        self.assertGreater(covered, .49)
        self.assertLess(covered, .51)

    def test_curriculum_requires_settled_and_legal_completion(self):
        cur = Curriculum(level=0, window=4)
        for flag in (True, True, False, False):
            cur.report({"stand": False, "level": 0, "settled": True, "success": flag})
        self.assertEqual(cur.level, 0)
        for _ in range(4):
            cur.report({"stand": False, "level": 0, "settled": True, "success": True})
        self.assertEqual(cur.level, 1)
        self.assertEqual(Curriculum.restore(cur.state()).level, 1)


@unittest.skipUnless(os.environ.get("Q1_MODEL"), "set Q1_MODEL to the verified external robot XML")
class MujocoIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(15)
        cls.model_path = Path(os.environ["Q1_MODEL"])
        cls.spec = make_spec(cls.model_path)
        cls.camera = Camera(width=64, height=44)
        cls.settings = {
            "seed": 19, "hidden": 32, "risk_weight": .25, "initial_std": .36,
            "risk_scale": .15, "dr": True, "max_steps": 4, "level": "2",
        }

    def test_real_kinematics_and_sensor_only_actor(self):
        env = Q1Env(self.model_path, task="long", seed=29, dr=False, camera=self.camera)
        raw, info = env.reset(stand=False)
        runtime = ActorRuntime(make_model(self.spec, self.settings, "cpu"), self.spec, self.camera)
        prepared = runtime.sensor_grid.observe(raw)
        sensors = stack([prepared], "cpu")
        oracle, _ = targets(env, info, 1.)
        truth = stack([oracle], "cpu")
        actor = runtime.model
        full, plan = actor(sensors, truth, actor.initial_state(1))
        modified = {key: value + .3 for key, value in truth.items()}
        full_again, _ = actor(sensors, modified, actor.initial_state(1))
        with torch.no_grad():
            deterministic, _, _ = actor.act(sensors, actor.initial_state(1, actor_only=True))
        torch.testing.assert_close(full.mean, deterministic, rtol=0, atol=0)
        torch.testing.assert_close(full.mean, full_again.mean, rtol=0, atol=0)
        self.assertFalse(torch.equal(full.value, full_again.value))
        np.testing.assert_allclose(plan.current.cpu().numpy()[0], info["feet"], atol=1e-6)
        self.assertEqual(tuple(full.mean.shape), (1, 22))
        self.assertEqual(tuple(full.value.shape), (1, 2))
        with self.assertRaises(ValueError):
            runtime.step(dict(raw, contact=np.ones(2)))
        with self.assertRaises(ValueError):
            actor.act(dict(sensors, terrain=truth["terrain"]), actor.initial_state(1, actor_only=True))
        mirrored = actor.mirror_sensors(actor.mirror_sensors(sensors))
        for key, actual in mirrored.items():
            torch.testing.assert_close(actual, sensors[key])

    def test_full_sole_support_and_bounded_ik(self):
        env = Q1Env(self.model_path, task="long", seed=29, dr=False, camera=self.camera)
        raw, _ = env.reset(stand=False)
        prepared = SensorGrid(self.camera, self.spec).observe(raw)
        planner = Footholds(self.spec)
        sensors = stack([prepared], "cpu")
        sensors["command"] = torch.tensor([[.30, 0., 0.]])
        sensors["goal"] = torch.tensor([[1.8, 0.]])
        sensors["gait"] = torch.tensor([[0., 1., .6]])
        sensors["plan_grid"][:, 0].fill_(HEIGHT_CENTER - env.pose[2])
        sensors["plan_grid"][:, 1].fill_(1.)
        flat_risk = torch.zeros(1, 27, 20)
        plan = planner(sensors, flat_risk)
        self.assertTrue(bool(plan.valid.all()))
        self.assertTrue(bool((plan.joints >= planner.action_lo).all()))
        self.assertTrue(bool((plan.joints <= planner.action_hi).all()))
        # Keep only cells along the candidate centers. A center test would incorrectly accept them.
        sensors["plan_grid"][:, 1].fill_(0.)
        sensors["plan_grid"][:, 1, :, 33] = 1.
        sensors["plan_grid"][:, 1, :, 42] = 1.
        invalid = planner(sensors, flat_risk)
        self.assertFalse(bool(invalid.valid.any()))
        angles = planner.legs.angles(sensors["q"])
        _, reachable = planner.legs.solve(angles, torch.full((1, 2, 3), 2.), torch.eye(3))
        self.assertFalse(bool(reachable.any()))

    def test_raycast_and_temporal_plan(self):
        """Script joint and pelvis states, then use production raycast and actor-only planning."""
        cam = Camera()
        env = Q1Env(self.model_path, task="long", camera=cam, seed=29, level=0, dr=False)
        raw, info = env.reset(stand=False)
        legs, planner = Legs(self.spec), Footholds(self.spec)
        history = SensorGrid(cam, self.spec)
        angles = legs.angles(torch.as_tensor(raw["q"]))
        initial_feet = info["feet"].copy()
        speed, duty = .26, .60
        freq = gait_frequency(np.array([speed, 0., 0.]))
        z = env.pose[2] - .018
        front = initial_feet[:, 0].copy()
        old_front, next_front = front.copy(), front.copy()
        previous_stance = np.ones(2, dtype=bool)
        valid_ticks = np.zeros(2, dtype=int)
        joint_ticks = 0
        for tick in range(83):
            time = tick * .02
            x = speed * time
            phase = (time * freq + .25) % 1.
            cycles = (phase + np.array([0., .5])) % 1.
            stance = cycles < duty
            swing = np.clip((cycles - duty) / (1. - duty), 0., 1.)
            start = previous_stance & ~stance
            next_front[start] = x + speed * (1. - cycles[start]) / freq + .045
            old_front[start] = front[start]
            landed = ~previous_stance & stance
            front[landed] = next_front[landed]
            eased = swing[~stance] ** 2 * (3. - 2. * swing[~stance])
            front[~stance] = (1. - eased) * old_front[~stance] + eased * next_front[~stance]
            target = initial_feet.copy()
            target[:, 0] = front - x
            target[:, 2] = .042 * np.sin(np.pi * swing) - z
            angles, _ = legs.solve(angles, torch.as_tensor(target), torch.eye(3), iterations=10)
            env.data.qpos[0], env.data.qpos[2] = x, z
            env.data.qpos[7:19] = angles.flatten().numpy()
            env.tick = tick
            mujoco.mj_forward(env.model, env.data)
            raw = env._observe()
            raw["gait"] = np.array([np.sin(2*np.pi*phase), np.cos(2*np.pi*phase), duty], dtype=np.float32)
            raw["command"] = np.array([speed, 0., 0.], dtype=np.float32)
            raw["goal"] = np.array([1.8 - x, 0.], dtype=np.float32)
            sensors = stack([history.observe(raw)], "cpu")
            plan = planner(sensors, torch.zeros(1, 27, 20))
            valid = plan.valid.numpy()[0]
            valid_ticks += valid
            joint_ticks += bool(valid.all())
            previous_stance = stance
        self.assertGreater(valid_ticks.min(), 25)
        self.assertGreater(joint_ticks, 20)
        self.assertAlmostEqual(history.pose[0], env.pose[0], delta=.02)

    def test_partial_sole_at_real_touchdown_is_illegal(self):
        env = Q1Env(self.model_path, task="long", seed=15, level=1, dr=False, camera=self.camera)
        raw, info = env.reset(stand=False)
        task = LandingTask(self.spec, 1)
        task.reset(env, raw, info)
        gap_center = (env.terrain.boxes[0, 1] + env.terrain.boxes[1, 0]) / 2
        env.data.qpos[0] = gap_center - info["feet"][0, 0]
        env.gait.prev[:] = False
        mujoco.mj_forward(env.model, env.data)
        _, reward, _, _, info = env.step(np.zeros(22, dtype=np.float32))
        task.advance(env, reward, info)
        self.assertEqual(len(task.last_touchdowns), 2)
        for event in task.last_touchdowns:
            self.assertEqual(event["substep"], 0)
            self.assertFalse(event["legal"])
            self.assertGreater(event["area_fraction"], .25)
            self.assertLess(event["area_fraction"], .98)

    def test_rollout_checkpoint_eval_and_shadow(self):
        env = Q1Env(self.model_path, task="long", seed=15, level=2, dr=True,
                    max_steps=2, camera=self.camera)
        world = World(env, self.spec, self.camera, True)
        world.reset(2)
        net = make_model(self.spec, self.settings, "cpu")
        optimizer = torch.optim.Adam(net.parameters(), lr=3e-4)
        batch, state, rows = collect([world], net, net.initial_state(1), 2, fixed_level=2)
        self.assertEqual(tuple(batch["action"].shape), (2, 1, 22))
        self.assertEqual(tuple(batch["reward"].shape), (2, 1, 2))
        self.assertTrue(bool(batch["truncated"][1, 0]))
        self.assertEqual(world.ticks, 0)
        self.assertEqual(len(rows), 1)
        torch.testing.assert_close(state, net.initial_state(1), rtol=0, atol=0)
        ppo = PPOConfig(epochs=1, minibatches=1)
        summary = update(net, optimizer, batch, ppo)
        self.assertEqual(summary["optimizer_steps"], 1)
        self.assertGreater(summary["risk_grad_norm"], 0.)
        self.assertAlmostEqual(summary["first_exact_kl"], 0., delta=1e-6)

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "q1.pt"
            trace, recording = root / "trace.jsonl", root / "sensor.npz"
            save_checkpoint(checkpoint, net, self.spec, self.camera, self.settings,
                            optimizer, Curriculum(level=2), 1)
            report = evaluate(
                checkpoint, self.model_path, level="0", seed=101, episodes=2,
                dr_mode="full", max_steps=3, trace=trace, sensor_record=recording,
            )
            self.assertEqual(report["summary"]["episodes"], 2)
            shadow = Shadow.load(checkpoint)
            rows = []
            self.assertEqual(replay(shadow, recording, rows.append), 6)
            evaluated = [json.loads(line) for line in trace.read_text().splitlines()]
            np.testing.assert_array_equal([x["action"] for x in rows], [x["action"] for x in evaluated])
            self.assertEqual([i for i, row in enumerate(rows) if row["reset"]], [0, 3])


if __name__ == "__main__":
    unittest.main()
