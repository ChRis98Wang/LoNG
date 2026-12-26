from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from q1_core import Camera, Q1Env, SOLE_POINTS
from q1_core.course import Terrain, shoelace, support_fraction
from q1_core.registry import INPUT_VERSION, TASKS, task_spec
from q1_long import evaluate, shadow, train
from q1_long.geometry import Legs, sole_quadrature
from q1_long.model import RiskField
from q1_long.ppo import PPOConfig, gae, update
from q1_long.runtime import CHECKPOINT, ActorRuntime, load_checkpoint, make_model, make_spec, stack
from q1_long.task import Curriculum, NavigationTask, episode_seed, targets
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

    def test_risk_is_detached_and_only_uses_visible_fresh_cells(self):
        logits = torch.full((1, 2, 27, 20), 6., requires_grad=True)
        grid = torch.zeros(2, 2, 40, 30)
        grid[:, 1, 4:14, 15:25] = 1.
        sensors = {"grid": grid, "timing": torch.tensor([[0., 1., 1., 1.5], [.31, 0., 0., 1.5]])}
        risk = RiskField.observe(logits, sensors)
        expected = torch.zeros(2, 4)
        expected[0, 0] = torch.sigmoid(torch.tensor(6.))
        torch.testing.assert_close(risk.regions, expected)
        self.assertEqual(risk.visible.sum().item(), 100)
        self.assertFalse(risk.regions.requires_grad)
        self.assertFalse(risk.probability[~risk.visible].any())

    def test_curriculum_uses_only_active_task_traversals(self):
        cur = Curriculum(task="stairs_down", level=0, window=4)
        row = {"task": "stairs_down", "stand": False, "level": 0, "settled": True, "success": True}
        for _ in range(4):
            cur.report(dict(row, task="stairs_up"))
            cur.report(dict(row, stand=True))
            cur.report(dict(row, level=1))
        self.assertEqual(len(cur.recent), 0)
        for flag in (True, True, False, False):
            cur.report(dict(row, success=flag))
        self.assertEqual(cur.level, 0)
        for _ in range(4):
            cur.report(row)
        self.assertEqual(cur.level, 1)
        self.assertEqual(Curriculum.restore(cur.state()).state(), cur.state())
        for _ in range(4):
            cur.report(dict(row, level=1, settled=False, success=False))
        self.assertEqual(cur.level, 0)

    def test_seed_pairing_and_independent_splits(self):
        args = (19, "evaluation", "gaps", 3, 4)
        self.assertEqual(episode_seed(*args), episode_seed(*args))
        alternatives = [
            episode_seed(19, "train", "gaps", 3, 4), episode_seed(19, "evaluation", "stones", 3, 4),
            episode_seed(19, "evaluation", "gaps", 2, 4), episode_seed(19, "evaluation", "gaps", 3, 5),
            episode_seed(*args, worker=1), episode_seed(*args, generation=1),
        ]
        self.assertEqual(len(set(alternatives + [episode_seed(*args)])), 7)

    def test_success_and_collision_follow_core_without_touchdown_constraints(self):
        terrain = SimpleNamespace(waypoints=np.array([[1., 0.]]), height=lambda *_: 0.)
        env = SimpleNamespace(spec=task_spec("long", "flat"), level=0, pose=np.array([0., 0., .4, 0.]),
                              final_goal=np.array([1., 0.]), terrain=terrain)
        info = {"stand": False, "goal_error_m": 1., "route_progress": 0.}
        navigation = NavigationTask(env, info)
        info.update(task_reward=-.3, success=True, settled=True, fell=False, collisions=1,
                    support_assists=0, termination="success", stage="stop", gates_passed=0, gates_total=0,
                    gait_cycles=np.array([1, 1]), touchdown=np.array([False, False]),
                    metrics={"progress": 0.}, task_metrics={"collision": -.3})
        reward = navigation.advance(env, 2.2, info)
        np.testing.assert_allclose(reward, [.5, 1.7])
        record = navigation.result(info, terminated=True, truncated=False)
        self.assertTrue(record["success"])
        self.assertEqual(record["left_touchdowns"], 0)
        self.assertEqual(record["collisions"], 1)
        env.terrain = Terrain(np.array([[-.2, .1, 0., .1, .035]]), np.zeros(2))
        env.terrain.waypoints = np.array([[1., 0.]])
        other = NavigationTask(env, info)
        info.update(touchdown=np.array([True, False]),
                    landing_world=np.array([[0., 0., .035], [0., 0., 0.]]),
                    landing_rotation=np.repeat(np.eye(3)[None], 2, axis=0),
                    landing_surface=np.array([.035, 0.]))
        np.testing.assert_array_equal(other.advance(env, 2.2, info), reward)
        edge = other.result(info, True, False)
        self.assertTrue(edge["success"])
        self.assertAlmostEqual(edge["left_mean_support_fraction"], .5, delta=.01)
        self.assertIsNone(edge["right_mean_support_fraction"])

    def test_task_catalog_for_both_cli_entries(self):
        with redirect_stdout(StringIO()):
            trained = train.main(["--list-tasks"])
            evaluated = evaluate.main(["--list-tasks"])
        self.assertEqual(trained, evaluated)
        self.assertEqual([row["task"] for row in trained], list(TASKS["long"]))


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
            "risk_scale": .15, "dr": True, "max_steps": 4, "task": "stones", "level": "2",
        }

    def test_sensor_only_actor_and_exact_forward_kinematics(self):
        env = Q1Env(self.model_path, task="long", task_id="flat", seed=29, dr=False, camera=self.camera)
        raw, info = env.reset(stand=False)
        runtime = ActorRuntime(make_model(self.spec, self.settings, "cpu"), self.spec, self.camera)
        sensors = stack([runtime.sensor_grid.observe(raw)], "cpu")
        oracle, hazard = targets(env, info, 1.)
        self.assertEqual(tuple(hazard.shape), (27, 20))
        np.testing.assert_array_equal(hazard, 0.)
        truth = stack([oracle], "cpu")
        actor = runtime.model
        full, risk = actor(sensors, truth, actor.initial_state(1))
        modified = {key: value + .3 for key, value in truth.items()}
        full_again, _ = actor(sensors, modified, actor.initial_state(1))
        with torch.no_grad():
            deterministic, _, _ = actor.act(sensors, actor.initial_state(1, actor_only=True))
        torch.testing.assert_close(full.mean, deterministic, rtol=0, atol=0)
        torch.testing.assert_close(full.mean, full_again.mean, rtol=0, atol=0)
        self.assertFalse(torch.equal(full.value, full_again.value))
        self.assertGreater(risk.visible.sum().item(), 0)
        legs = Legs(self.spec)
        feet, _ = legs(legs.angles(sensors["q"]))
        np.testing.assert_allclose(feet.numpy()[0], info["feet"], atol=1e-6)
        self.assertEqual(tuple(full.mean.shape), (1, 22))
        self.assertEqual(tuple(full.value.shape), (1, 2))
        with self.assertRaises(ValueError):
            runtime.step(dict(raw, contact=np.ones(2)))
        with self.assertRaises(ValueError):
            actor.act(dict(sensors, terrain=truth["terrain"]), actor.initial_state(1, actor_only=True))
        mirrored = actor.mirror_sensors(actor.mirror_sensors(sensors))
        for key, actual in mirrored.items():
            torch.testing.assert_close(actual, sensors[key])

    def test_predictor_only_leaves_paired_actor_actions_unchanged(self):
        env = Q1Env(self.model_path, task="long", task_id="gaps", seed=29, dr=False, camera=self.camera)
        raw, _ = env.reset(stand=False)
        torch.manual_seed(113)
        no_risk = make_model(self.spec, dict(self.settings, risk_weight=0.), "cpu")
        torch.manual_seed(113)
        predictor = make_model(self.spec, dict(self.settings, risk_scale=0.), "cpu")
        with torch.no_grad():
            predictor.risk_field.adapter.weight.fill_(2.)
        baseline, no_field, _ = ActorRuntime(no_risk, self.spec, self.camera).step(raw)
        predicted, field, _ = ActorRuntime(predictor, self.spec, self.camera).step(raw)
        self.assertIsNone(no_field)
        self.assertIsNotNone(field)
        np.testing.assert_array_equal(predicted, baseline)
        predictor.risk_field.scale = .15
        actor_step, _, _ = ActorRuntime(predictor, self.spec, self.camera).step(raw)
        self.assertFalse(np.array_equal(actor_step, baseline))

    def test_rollout_updates_risk_and_preserves_final_truncation_observation(self):
        env = Q1Env(self.model_path, task="long", task_id="stones", level=2, dr=True,
                    max_steps=2, camera=self.camera)
        world = World(env, self.spec, self.camera, True, seed=19, worker=0, generation=0)
        world.reset(2)
        net = make_model(self.spec, self.settings, "cpu")
        optimizer = torch.optim.Adam(net.parameters(), lr=3e-4)
        batch, state, rows = collect([world], net, net.initial_state(1), 2, fixed_level=2)
        self.assertEqual(tuple(batch["action"].shape), (2, 1, 22))
        self.assertEqual(tuple(batch["reward"].shape), (2, 1, 2))
        self.assertEqual(tuple(batch["hazard"].shape), (2, 1, 27, 20))
        self.assertTrue(bool(batch["truncated"][1, 0]))
        self.assertEqual(world.ticks, 0)
        self.assertEqual(len(rows), 1)
        torch.testing.assert_close(state, net.initial_state(1), rtol=0, atol=0)
        with torch.no_grad():
            new_actor = stack([world.sensors], "cpu")
            new_truth = stack([world.truth], "cpu")
            self.assertFalse(torch.equal(batch["next_value"][-1], net.values(new_actor, new_truth, state)))
        summary = update(net, optimizer, batch, PPOConfig(epochs=1, minibatches=1))
        self.assertEqual(summary["optimizer_steps"], 1)
        self.assertGreater(summary["risk_grad_norm"], 0.)
        self.assertAlmostEqual(summary["first_exact_kl"], 0., delta=1e-6)

    def _train(self, out, *extra):
        return train.main([
            "--model", str(self.model_path), "--out", str(out), "--num-envs", "1", "--steps", "2",
            "--epochs", "1", "--minibatches", "1", "--smoke", *extra,
        ])

    def test_each_task_uses_train_and_eval_entrypoints_and_paired_seeds(self):
        with TemporaryDirectory() as temporary, redirect_stdout(StringIO()):
            root = Path(temporary)
            for task, definition in TASKS["long"].items():
                with self.subTest(task=task):
                    out = root / task
                    level = str(definition.max_level)
                    metrics = self._train(out, "--task", task, "--level", level, "--max-steps", "2",
                                          "--hidden", "16", "--width", "32", "--height", "22", "--no-dr")
                    checkpoint = out / "latest.pt"
                    report = evaluate.main([
                        "--model", str(self.model_path), "--checkpoint", str(checkpoint), "--task", task,
                        "--level", level, "--seed", "19", "--max-steps", "2", "--dr-mode", "clean",
                    ])
                    train_episode = json.loads((out / "episodes.jsonl").read_text())
                    evaluation_episode = report["episodes"][0]
                    self.assertEqual(metrics["task"], task)
                    self.assertEqual(metrics["transitions"], 2)
                    self.assertEqual(metrics["optimizer_steps"], 1)
                    self.assertEqual(list(report["by_task"]), [task])
                    self.assertEqual(list(report["by_task"][task]["by_level"]), [level])
                    self.assertEqual(report["actor_input_version"], INPUT_VERSION)
                    self.assertEqual(evaluation_episode["task"], task)
                    self.assertEqual(evaluation_episode["termination"], "timeout")
                    self.assertNotEqual(evaluation_episode["seed"], train_episode["seed"])
                    if task == "velocity":
                        self.assertIsNone(evaluation_episode["goal_distance_m"])
                        self.assertGreater(evaluation_episode["command_progress"], 0.)
                    else:
                        self.assertIsNotNone(evaluation_episode["goal_distance_m"])
            all_tasks = evaluate.main([
                "--model", str(self.model_path), "--checkpoint", str(root / "mixed" / "latest.pt"),
                "--task", "all", "--max-steps", "1", "--dr-mode", "clean",
            ])
            self.assertEqual(list(all_tasks["by_task"]), list(TASKS["long"]))
            self.assertEqual(all_tasks["summary"]["episodes"], len(TASKS["long"]))
            self.assertEqual({row["level"] for row in all_tasks["episodes"]}, {0})

    def test_v2_resume_and_shadow_replay_match_eval(self):
        for weight in ("0", ".25"):
            with self.subTest(risk_weight=weight), TemporaryDirectory() as temporary, redirect_stdout(StringIO()):
                root = Path(temporary)
                out = root / "train"
                self._train(out, "--task", "furniture", "--level", "curriculum", "--max-steps", "2",
                            "--hidden", "16", "--width", "32", "--height", "22", "--risk-weight", weight,
                            "--no-dr")
                checkpoint = out / "latest.pt"
                self._train(out, "--resume", str(checkpoint))
                data, net, _, _ = load_checkpoint(checkpoint)
                self.assertEqual(data["schema"], CHECKPOINT)
                self.assertEqual(data["iteration"], 2)
                self.assertEqual(data["curriculum"]["task"], "furniture")
                self.assertEqual(len(data["curriculum"]["recent"]), 2)
                if weight == "0":
                    self.assertIsNone(net.risk_field)
                else:
                    self.assertGreater(net.risk_field.adapter.weight.count_nonzero().item(), 0)
                training = [json.loads(line) for line in (out / "episodes.jsonl").read_text().splitlines()]
                self.assertNotEqual(training[0]["seed"], training[1]["seed"])
                trace = root / "trace.jsonl"
                recording = root / "sensor.npz"
                predictions = root / "predictions.jsonl"
                report = evaluate.evaluate(checkpoint, self.model_path, episodes=2, seed=101, max_steps=2,
                                           trace=trace, sensor_record=recording)
                self.assertEqual(report["summary"]["episodes"], 2)
                replay_count = shadow.main([
                    "--checkpoint", str(checkpoint), "--input", str(recording), "--out", str(predictions),
                ])
                self.assertEqual(replay_count, 4)
                evaluated = [json.loads(line) for line in trace.read_text().splitlines()]
                replayed = [json.loads(line) for line in predictions.read_text().splitlines()]
                np.testing.assert_array_equal([row["action"] for row in replayed],
                                              [row["action"] for row in evaluated])
                self.assertEqual([row["terrain_risk"] for row in replayed],
                                 [row["terrain_risk"] for row in evaluated])
                self.assertEqual([i for i, row in enumerate(replayed) if row["reset"]], [0, 2])


if __name__ == "__main__":
    unittest.main()
