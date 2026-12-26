"""Landing-event accounting, routing, supervision and native Newton scene test."""

from pathlib import Path
import pytest
import torch

from long_t1.isaac.precision import SCENES, STAGES, Touchdown, StoneCurriculum, courses, episode, aggregate
from long_t1.run import setup, load_config, make_model


def test_each_leg_credits_one_touch_and_requires_top_force():
    _, boxes, _ = courses("stones_0", 2026)
    boxes = boxes[:1]
    tracker = Touchdown(1, "cpu")
    levels = torch.zeros(1, dtype=torch.long)
    off = torch.zeros(1, 4)
    on = off + 50.0
    centre = tracker.targets(boxes)
    feet = torch.cat((centre[:, :, :2], (centre[:, :, 4] + tracker.radii)[:, :, None]), 2)

    def step(load, top, phase=off):
        tracker.update(levels, boxes, feet, load, phase, torch.zeros(1), top)

    step(on, on)
    assert tracker.hits.sum() == 0
    step(off, off)
    step(off, off)
    step(on, off)
    assert tracker.hits.sum() == 0
    step(off, off)
    step(off, off)
    step(on, on)
    step(on, on)
    assert tracker.hits.tolist() == [[1, 1, 1, 1]]
    assert tracker.passed(levels).item()
    assert tracker.next_row.tolist() == [[1, 1, 1, 1]]
    row = {}
    episode(row, 0, [v.item() for v in tracker.summary(torch.tensor([0]))])
    assert aggregate([row])["stone_coverage"] == 0.5
    tracker.reset(torch.tensor([0]))
    assert not tracker.passed(levels).item() and not tracker.next_row.any()
    step(off, off)
    step(off, off)
    step(on, on, off + 0.5)
    assert not tracker.passed(levels).item()


def test_stone_lane_seed_and_promotion():
    _, boxes, n = courses("stones", 47)
    assert n == 6
    for i, name in enumerate(SCENES):
        assert (boxes[i, :, 4] > 0).sum() == 2 * STAGES[i][0]
        torch.testing.assert_close(boxes[i], courses(name, 47)[1][i])
    c = StoneCurriculum(2, 0.65, 0.2)
    c.record("stones_0", True)
    c.record("stones_0", True)
    c.record("stones_0", False)
    assert c.level == 1 and not c.results


def test_native_stones_supervision_is_not_an_actor_input():
    pytest.importorskip("isaaclab")
    from long_t1.isaac.precision_train import launch_precision
    from long_t1.isaac.pure_toy_trot_train import _deep_merge, _load_settings

    setup("cpu", 1, 47)
    cfg = _deep_merge(
        load_config(), _load_settings(Path(__file__).resolve().parents[1] / "configs/t1_precision.toml")
    )
    cfg.update(precision=True)
    cfg["train"].update(device="cpu", num_envs=2, hidden=32)
    cfg["task"]["scene"] = "stones"
    model = make_model(cfg, "cpu")
    with launch_precision(cfg, 47) as env:
        obs, _ = env.reset()
        policy = obs["policy"]
        assert "landing" not in policy
        assert obs["critic"]["landing"][..., 2].sum() > 0
        state = model.initial_state(2)
        actor, _ = model.act(policy, state)
        full = {**policy, **obs["critic"]}
        full["landing"] = torch.full_like(full["landing"], float("nan"))
        torch.testing.assert_close(actor, model.act(full, state)[0])
        s = env.command_manager.get_term("goal").state
        s.limit[:] = 1
        _, reward, _, truncated, info = env.step(actor.detach())
        assert truncated.all() and len(info["episodes"]) == 2
        assert aggregate(info["episodes"])["landing_error_mm"] is None
        torch.testing.assert_close(reward, info["reward_channels"].sum(-1))
        assert not s.precision.hits.any()
        assert s.curriculum.results == [False, False]
