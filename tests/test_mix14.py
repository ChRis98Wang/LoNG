"""Mixed task isolation, GRU handover and pre-reset geometry regression tests."""

from dataclasses import asdict

import pytest
import torch

from long_t1.gru_odom import ResidualOdomGRU
from long_t1.isaac.mixed import WALK, collision_scale, mixed_levels, mixed_metrics
from long_t1.isaac.mixed_odom import Handover
from long_t1.odom_runtime import OdomRuntime
from long_t1.placement import PlacementHead
from long_t1.ppo import risk_field_loss


@pytest.mark.parametrize(
    ("it", "toy", "stop", "scale"),
    [
        (1, 26, 0, 0.25),
        (500, 26, 0, 0.25),
        (501, 51, 51, 0.4),
        (1000, 51, 51, 0.4),
        (1001, 128, 51, 0.65),
        (2001, 179, 51, 0.85),
        (4001, 218, 26, 1.0),
    ],
)
def test_slot_schedule(it, toy, stop, scale):
    ids = torch.arange(256)
    levels = mixed_levels(ids, 256, it, 3)
    assert (levels == 3).sum() == toy
    assert (levels > WALK).sum() == stop
    assert (levels[-32:] == 3).any()
    assert collision_scale(it) == scale
    torch.testing.assert_close(levels[::5], mixed_levels(ids[::5], 256, it, 3))


def test_empty_success_never_inflates_toy_metrics():
    rows = [
        {"stage": "walk", "reached": True},
        {"stage": "brake", "settled": True},
        {"stage": "full", "settled": False},
        {
            "stage": "toys",
            "reason": "timeout",
            "settled": False,
            "zero_collision": False,
            "reached": False,
        },
    ]
    metrics = {}
    assert (
        mixed_metrics(metrics, rows, torch.tensor([0, 12, 13, 14]), 1100) == rows[-1:]
    )
    assert metrics["all_episodes"] == 4 and metrics["episodes"] == 1
    assert metrics["stop_settle_rate"] == metrics["active_stop"] == 0.5
    assert metrics["toy_zero_rate"] == metrics["toy_reach_rate"] == 0.0
    assert metrics["active_toy"] == 0.25 and metrics["mix_toy"] == 0.5
    m = {}
    assert not mixed_metrics(m, rows[:3], torch.tensor([12, 13, 14]), 1)
    assert "toy_reach_rate" not in m and not m["episodes"]


@pytest.mark.parametrize("method", ["risk", "clearance", "probability", "swing"])
def test_aux_loss_uses_only_actual_toy_frames(method):
    mask = torch.tensor([[True, False, False], [False, False, True]])
    if method == "risk":
        raw = torch.randn(2, 3, 27, 20, requires_grad=True)
        labels = torch.rand(2, 3, 1, 40, 30) * 0.04
        fn = risk_field_loss
    else:
        raw = torch.randn(2, 3, 4, 50 if method == "swing" else 25, requires_grad=True)
        labels = torch.rand(2, 3, 4, 25, 3)
        labels[..., 1] *= 0.08
        fn = PlacementHead(32, method, [0.25, 0.25, 0.25]).auxiliary_loss
    loss, info = fn(raw, labels, mask=mask)
    control, stats = fn(raw[mask].unsqueeze(0), labels[mask].unsqueeze(0))
    torch.testing.assert_close(loss, control)
    torch.testing.assert_close(info, stats)
    loss.backward()
    assert raw.grad[mask].abs().sum() > 0 and not raw.grad[~mask].any()
    raw.grad.zero_()
    empty, _ = fn(raw, labels, mask=torch.zeros_like(mask))
    assert empty == 0 and torch.isfinite(empty)
    empty.backward()
    assert not raw.grad.any()


def test_closed_loop_requires_offline_improvement_and_actual_trials():
    runtime = OdomRuntime(ResidualOdomGRU(), 32, 0)
    runtime.defer_shadow = True
    g = Handover()
    g.bind(runtime)
    ids = torch.arange(32)
    runtime.reset(ids)
    cfg = {"gru_odom": {"gain": 0}}
    for i in range(3):
        data = {"odo_n_100": 4096, "odo_base_xy_100_m": 0.05, "odo_gru_xy_100_m": 0.032}
        g.finish(runtime, data, [], 4, cfg)
        assert data["odo_gate_passed"] == (i == 2)
    assert g.target == 0.25 and runtime.gain == 0 and not runtime.defer_shadow
    assert not runtime.episode_gain.any()
    a, b = g.arms.index(0), g.arms.index(1)
    runtime.reset(ids)
    assert runtime.episode_gain[a] == 0 and runtime.episode_gain[b] == 0.25

    def row(j, gain, passed=True):
        return {
            "env": j,
            "odo_episode_gain": gain,
            "reason": "success" if passed else "timeout",
            "reached": passed,
            "zero_collision": passed,
            "toy_events": 0,
            "toy_count": 4,
        }

    g.finish(runtime, {}, [row(a, 0), row(b, 0)] * 256, 4, cfg)
    assert g.probe.episodes == 0 and g.gain == 0
    g.finish(runtime, {}, [row(b, 0.25)] * 255, 4, cfg)
    assert asdict(Handover.restore(cfg)) == asdict(g) and g.gain == 0
    g.finish(runtime, {}, [row(b, 0.25)], 4, cfg)
    assert g.gain == runtime.gain == cfg["gru_odom"]["gain"] == 0.25
    assert runtime.episode_gain[b] == 0.25
    runtime.reset(torch.tensor([b]))
    assert runtime.episode_gain[b] == 0.5
    g.finish(runtime, {}, [row(a, 0), row(b, 0.5, False)] * 256, 4, cfg)
    assert not g.trial and runtime.gain == 0 and g.windows == 0
    assert runtime.episode_gain[b] == 0.5
    runtime.reset(ids)
    assert not runtime.episode_gain.any()


def test_short_horizon_and_wrong_tier_do_not_unlock():
    g = Handover()
    m = {"odo_n_100": 100, "odo_base_xy_100_m": 0.05, "odo_gru_xy_100_m": 0.01}
    g.advance(m, [], [0, 1], 4)
    assert not g.trial and not g.windows
    g.trial = True
    g.advance({}, [{"toy_count": 4}], [0, 1], 6)
    assert g.reference.episodes == g.probe.episodes == 0
    g.advance(
        {"odo_n_100": 4096, "odo_base_xy_100_m": 0.03, "odo_gru_xy_100_m": 0.06},
        [],
        [0, 1],
        6,
    )
    assert not g.trial and not g.gain


def test_preflight_detects_missing_geometry_and_wrong_scene():
    from types import SimpleNamespace

    from long_t1.isaac.mixed import verify_initial_mix

    levels = torch.tensor([0, WALK])
    task = SimpleNamespace(
        levels=levels.clone(),
        reset_levels=lambda ids: levels[ids],
        boxes=torch.zeros(2, 192, 5),
    )
    with pytest.raises(RuntimeError):
        verify_initial_mix(task)
    task.boxes[0, :8, 4] = 0.04
    assert verify_initial_mix(task) == 1
    task.levels[1] = 0
    with pytest.raises(RuntimeError):
        verify_initial_mix(task)
