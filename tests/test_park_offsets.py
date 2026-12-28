"""Keep the pre-control range minimum separate from same-tick Park errors."""

from types import SimpleNamespace

import pytest
import torch
from test_toy_audit import Trace

from long_t1.isaac.task import goal_features


def observe(t, before, after):
    t.actor_goal = goal_features(torch.tensor([[r, 0.0] for r in before]), t.heading)
    t._obs = {"goal": goal_features(torch.tensor([[r, 0.0] for r in after]), t.heading)}
    pre, post = t.actor_goal.clone(), t._obs["goal"].clone()
    t.tick()
    assert torch.equal(pre, t.actor_goal)
    assert torch.equal(post, t._obs["goal"])


def test_nearest_tick_can_be_terminal_and_estimate_can_cross_only_after_action():
    t = Trace()
    t.precision_stage = "park"
    t.goals[0, :2] = torch.tensor([0.30, 0.40])
    t.dr = SimpleNamespace(goal_bias=torch.tensor([[0.006, 0.008, -0.01]]))
    t.pos[0, :2] = 0.0
    t.odom.pose[0, :2] = 0.0
    observe(t, [0.55], [0.51])
    t.pos[0, :2] = torch.tensor([0.18, 0.24])
    t.odom.pose[0, :2] = torch.tensor([0.24, 0.32])
    observe(t, [0.51], [0.11])
    (row,) = t.rows()
    assert row["closest"]["tick"] == 2
    assert row["min_distance_m"] == pytest.approx(0.2)
    assert row["closest"]["actor_pre_distance_m"] == pytest.approx(0.51)
    assert row["park_est_min_m"] == pytest.approx(0.51)
    assert row["park_est_at_closest_m"] == pytest.approx(0.11)
    assert row["park_odom_along_at_closest_m"] == pytest.approx(0.10)
    assert row["park_goal_bias_along_m"] == pytest.approx(0.01)


def test_first_equal_minimum_and_independent_partial_reset():
    t = Trace(2)
    t.precision_stage = "park"
    t.pos[:, 0] -= 0.1
    t.odom.pose[:, 0] -= 0.2
    observe(t, [0.10, 0.12], [0.20, 0.20])
    t.audit.reset(torch.tensor([1]))
    t.pos[1, 0] -= 0.1
    t.odom.pose[:, 0] -= 0.2
    observe(t, [0.20, 0.55], [0.40, 0.40])
    first, second = t.rows()
    assert first["closest"]["tick"] == 1
    assert first["park_est_min_m"] == pytest.approx(0.10)
    assert first["park_est_at_closest_m"] == pytest.approx(0.20)
    assert first["park_odom_along_at_closest_m"] == pytest.approx(-0.10, abs=1e-6)
    assert first["park_goal_bias_along_m"] == 0.0
    assert second["closest"]["tick"] == 2
    assert second["park_est_min_m"] == pytest.approx(0.55)
    assert second["park_est_at_closest_m"] == pytest.approx(0.40)
    assert second["park_odom_along_at_closest_m"] == pytest.approx(-0.20, abs=1e-6)


def test_nonpark_and_missing_post_observation_do_not_invent_offsets():
    t = Trace()
    t.tick()
    assert "park_est_min_m" not in t.rows()[0]
    t.audit.reset(t.ids)
    t.precision_stage = "park"
    t.tick()
    (row,) = t.rows()
    assert row["park_est_min_m"] == pytest.approx(0.5)
    assert "park_est_at_closest_m" not in row
    assert "park_odom_along_at_closest_m" not in row


@pytest.mark.parametrize("controller, scale", [(None, 0.70), ("brake-v4", 1.0), ("brake-v5", 1.0)])
def test_saved_entry_scale_matches_controller(controller, scale):
    t = Trace()
    t.precision_stage = "park"
    t.park_control = controller
    observe(t, [0.13], [0.14])
    (row,) = t.rows()
    assert row["park_entry_scale"] == scale
    assert row["closest"]["actor_pre_distance_ok"] == (scale == 1.0)
