from copy import deepcopy
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from q1_core import ACTOR_SHAPES, JOINTS, Camera
from q1_long.lab31 import Agent, BatchedSensorGrid
from q1_long.sensors import ACTOR_KEYS, SensorGrid


def geometry():
    links = torch.zeros(2, 6, 3)
    links[:, 1, 2] = -.30
    axis = torch.zeros(2, 6, 3)
    axis[..., 1] = 1.
    return SimpleNamespace(
        joints=JOINTS, nominal=[0.] * 22, leg_ids=[list(range(6)), list(range(6, 12))],
        links=links.tolist(), link_rotation=torch.eye(3).expand(2, 6, 3, 3).tolist(),
        joint_axis=axis.tolist(), sole_center=[0., 0., -.05],
    )


def packet(camera, n, depths, ages):
    raw = {name: torch.zeros(n, *shape) for name, shape in ACTOR_SHAPES.items() if shape is not None}
    raw["depth"] = torch.tensor(depths)[:, None, None].expand(n, camera.height, camera.width).clone()
    raw["age"][:, 0] = torch.tensor(ages)
    raw["valid"][:, 0] = raw["depth"].flatten(1).any(1)
    raw["imu"][:, 5] = -1.
    raw["gait"][:] = torch.tensor([0., 1., 1.])
    return raw


def observation(camera, n, terrain=0.):
    truth = {
        "critic": torch.full((n, 12), terrain), "feet": torch.zeros(n, 2, 9),
        "terrain": torch.full((n, 1, 40, 30), terrain), "wide": torch.full((n, 1, 32, 32), terrain),
        "remaining": torch.ones(n, 1), "hazard": torch.full((n, 27, 20), .75),
        "delta": torch.zeros(n, 3), "fmn": torch.zeros(n, 45),
    }
    return {"policy": packet(camera, n, [.64] * n, [0.] * n), "critic": truth}


class Lab31Tests(unittest.TestCase):
    def setUp(self):
        self.camera = Camera(width=1, height=1, offset=(0., 0., 0.), pitch=math.pi / 4)
        self.spec = geometry()

    def test_grid_matches_reference_with_delay_motion_and_selective_reset(self):
        grid = BatchedSensorGrid(self.camera, self.spec, 2, "cpu")
        reference = [SensorGrid(self.camera, self.spec) for _ in range(2)]
        for tick in range(65):
            if tick == 4:
                grid.reset(torch.tensor([False, True]))
                reference[1].reset()
            depth = [.64, .66] if tick in (0, 1, 2, 4) else [0., 0.]
            ages = {0: [0., 0.], 1: [.02, .02], 2: [.01, .015], 4: [.32, .02]}
            raw = packet(self.camera, 2, depth, ages.get(tick, [.025, .025]))
            raw["q"][0, [0, 6]] = .004 * min(tick, 4)
            raw["imu"][0, 2] = .018 * min(tick, 4)
            raw["command"][0, :2] = torch.tensor([.42, .1])
            actual = grid.observe(raw)
            self.assertEqual(set(actual), ACTOR_KEYS)
            for i, single in enumerate(reference):
                expected = single.observe({key: value[i].numpy() for key, value in raw.items()})
                for key, value in expected.items():
                    torch.testing.assert_close(actual[key][i], torch.as_tensor(value), atol=2e-6, rtol=1e-6)
        self.assertFalse(actual["grid"].any())

    def test_latest_exposure_wins_even_when_it_is_lower(self):
        grid = BatchedSensorGrid(self.camera, self.spec, 2, "cpu")
        initial = grid.observe(packet(self.camera, 2, [.64, .64], [0., 0.]))
        later = grid.observe(packet(self.camera, 2, [.66, .66], [0., .02]))
        self.assertEqual(int(later["grid"][:, 1].sum()), 2)
        self.assertLess(float(later["grid"][0, 0].sum()), float(initial["grid"][0, 0].sum()))
        torch.testing.assert_close(later["grid"][1], initial["grid"][1])
        with self.assertRaisesRegex(ValueError, "public Q1"):
            grid.observe(dict(packet(self.camera, 2, [.64, .64], [0., 0.]), terrain=torch.zeros(2)))

    def test_dual_horizon_update_uses_final_observation_and_keeps_running_state(self):
        torch.manual_seed(13)
        with patch("q1_long.lab31.make_spec", return_value=self.spec):
            agent = Agent("unused.xml", self.camera, 2, "cpu", epochs=1)
        initial = observation(self.camera, 2)
        first = torch.ones(2, dtype=torch.bool)
        empty = torch.zeros_like(first)
        action = agent.act(initial, first, training=True)
        self.assertEqual(action.shape, (2, 22))
        self.assertLessEqual(float(action.abs().max()), 1.)
        self.assertEqual(agent._pending["value"].shape, (2, 2))
        final = observation(self.camera, 2, .8)
        reset = torch.tensor([False, True])
        final_ids = torch.tensor([1])
        after = observation(self.camera, 2, -.2)
        backup = deepcopy(agent.sensor_grid)
        final_policy = {key: value[final_ids] for key, value in final["policy"].items()}
        final_sensors = backup.observe(final_policy, final_ids)
        with torch.no_grad():
            final_truth = {key: final["critic"][key][final_ids] for key in agent._pending["truth"]}
            expected = agent.model.values(final_sensors, final_truth, agent._state[:, final_ids])
        reward = torch.tensor([[.1, -.2], [-.4, .5]])
        agent.record(reward, empty, reset, final, after)
        self.assertFalse(agent._state[:, 1].any())
        self.assertTrue(agent._state[:, 0].any())

        agent.act(after, reset, training=True)
        agent.record(-reward, empty, empty, None, after)
        batch = agent._rollout()
        self.assertEqual(batch["action"].shape, (2, 2, 22))
        self.assertEqual(batch["reward"].shape, (2, 2, 2))
        torch.testing.assert_close(batch["next_value"][0, 1:2], expected)
        torch.testing.assert_close(batch["next_value"][0, 0], batch["value"][1, 0])
        state = agent._state.clone()
        metrics = agent.update()
        self.assertTrue(math.isfinite(metrics["loss"]))
        self.assertGreater(metrics["gradient_norm"], 0.)
        self.assertGreater(metrics["risk_grad_norm"], 0.)
        self.assertLess(metrics["first_exact_kl"], 1e-6)
        torch.testing.assert_close(agent._state, state)
        self.assertFalse(agent._rows)

        saved = deepcopy(agent.state_dict())
        self.assertTrue(saved["optimizer"]["state"])
        fresh = agent.act({"policy": initial["policy"]}, first, training=False)
        agent.load_state_dict(saved)
        self.assertFalse(agent._state.any())
        torch.testing.assert_close(fresh, agent.act({"policy": initial["policy"]}, first, training=False))
        self.assertEqual(fresh.shape, (2, 22))


if __name__ == "__main__":
    unittest.main()
