"""Real CPU MuJoCo dynamics, with the GUI deliberately disabled."""

from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from long_t1.isaac import play, toy_train
from long_t1.mujoco_play import advance, world
from long_t1.run import make_model


def test_physics_layout_and_timing():
    m, boxes = world("toy_l0_4", 3029, 400, (3.27, 0, 0))
    assert boxes.shape == (4, 5)
    assert m.nu == 12
    for i, (x, y, hx, hy, h) in enumerate(boxes):
        toy = m.geom(f"toy_{i}")
        np.testing.assert_allclose(toy.pos, [x, y, h / 2])
        np.testing.assert_allclose(toy.size, [hx, hy, h / 2])
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, 0)
    target = d.ctrl.copy() + 0.01
    advance(m, d, target)
    assert d.time == pytest.approx(0.02)
    np.testing.assert_allclose(d.ctrl, target)
    assert np.isfinite(d.qpos).all()
    with pytest.raises(ValueError):
        world("toy_empty_walk", 1, 500, (1, 0, 0))


@pytest.mark.parametrize("spatial", [False, True])
def test_native_loop(monkeypatch, spatial):
    from long_t1 import mujoco_play as sim

    args = play.parse(
        [
            "--dashboard",
            "--checkpoint",
            "x",
            "--backend",
            "mujoco",
            "--scene",
            "toy_l0_4",
            "--uwb",
            "sim",
            "--episodes",
            "2",
            "--no-window",
            "--video",
            "unused.mp4",
        ]
    )
    assert args.device == "cpu" and args.dr_mode == "clean"
    cfg = toy_train.build_long_cfg_from_toy_yaml(
        toy_train.load_settings(Path(__file__).parents[1] / "configs/toy_isaac.yaml")
    )
    cfg["actor_schema"] = "t1-odo-z-v1"
    if spatial:
        toy_train.configure_placement(cfg, "clearance")
        toy_train.configure_control(cfg, "spatial")
    actor = make_model(cfg, "cpu").eval()
    for p in actor.parameters():
        p.data.zero_()
    seen = []

    def inspect_frame(renderer, cam, d, c, *unused):
        assert c.prediction[0] == ("clearance" if spatial else "risk")
        assert c.depth.shape == (190, 288)
        assert c.nav.tick == c.tick
        seen.append((c.tick, d.time, c.capture, c.nav.fix.xy))

    monkeypatch.setitem(sim.TOY_BUDGET_S, args.scene, 0.16)
    monkeypatch.setattr(sim, "compose", inspect_frame)
    monkeypatch.setattr(
        mj, "Renderer", lambda *a, **kw: __import__("contextlib").nullcontext()
    )
    sim.simulate(
        actor,
        {"config": cfg, "iteration": 0},
        args,
        play.navigation(args),
        lambda _: True,
        False,
    )
    assert len(seen) == 8
    for i in [0, 4]:
        assert seen[i] == (0, 0, 0, None)
        assert seen[i + 3][1:3] == pytest.approx((0.12, 0.1))
        assert seen[i + 3][3] is not None


def test_mujoco_toy_contact_persists_for_next_frame():
    import torch

    from long_t1.mujoco_audit import ContactAudit

    goal = (3.27, 0, 0)
    model, boxes = world("toy_l0_4", 2026, 400, goal)
    d = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, d, 0)
    mj.mj_forward(model, d)
    # Put FL directly into the first real box, without mocking solver forces.
    d.qpos[:2] += boxes[0, :2] - d.site("sole_FL").xpos[:2]
    mj.mj_forward(model, d)
    audit = ContactAudit(model, boxes, goal, "cpu")
    target = d.ctrl.copy()
    audit.command(d, target)
    advance(model, d, target, audit)
    audit.finish(d, torch.tensor([True]))
    audit.command(d, target)
    assert 0 in audit.touched
    stats = audit.summary()
    assert 1 in stats["contacted_toy_ids"]
    assert stats["toy_events_mj"] == 1
    assert stats["peak_toy_normal_n"] > 0.5
    audit.start_interval()
    assert not audit.touched and audit.summary()["toy_events_mj"] == 1
