"""Random shapes use two physical boxes but one toy ID per footprint."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest
import torch
from PIL import ImageDraw

from long_t1 import mujoco_play as sim
from long_t1.isaac import play, toy_train
from long_t1.mujoco_audit import ContactAudit
from long_t1.run import make_model
from long_t1.toy_overlay import render_course

GOAL = (3.27, 0.0, 0.0)


@pytest.mark.parametrize(
    ("scene", "count"), [("toy_empty_full", 0), ("toy_l0_4", 4), ("toy_l11_96", 96)]
)
def test_box_geometry_and_ids_are_identical_to_training(scene, count):
    from long_t1.isaac.toy_shapes import fixed_parts

    model, boxes = sim.world(scene, 2026, 400, GOAL, random_shapes=True, variant=1)
    expected = fixed_parts(scene, 2026, 1)
    assert boxes.shape == (2 * count, 5)
    np.testing.assert_array_equal(boxes, expected[: 2 * count])
    audit = ContactAudit(model, boxes, GOAL, "cpu", parts_per_toy=2)
    assert audit.summary()["toy_count"] == count
    for i, (x, y, hx, hy, h) in enumerate(boxes):
        geom = model.geom(f"toy_{i}")
        np.testing.assert_allclose(geom.pos, [x, y, h / 2])
        np.testing.assert_allclose(geom.size, [hx, hy, h / 2])
        assert audit.toy[geom.id] == i // 2
    assert render_course(expected, GOAL, None, None, parts_per_toy=2).size == (800, 190)


def test_second_part_contacts_the_same_toy():
    model, boxes = sim.world("toy_l0_4", 2026, 400, GOAL, random_shapes=True)
    d = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, d, 0)
    mj.mj_forward(model, d)
    # Put FL onto the second piece of the second toy and use real solver contacts.
    d.qpos[:2] += boxes[3, :2] - d.site("sole_FL").xpos[:2]
    mj.mj_forward(model, d)
    audit = ContactAudit(model, boxes, GOAL, "cpu", parts_per_toy=2)
    target = d.ctrl.copy()
    audit.command(d, target)
    sim.advance(model, d, target, audit)
    audit.finish(d, torch.tensor([True]))
    assert 1 in audit.touched
    assert 2 in audit.summary()["contacted_toy_ids"]
    assert audit.summary()["toy_events_mj"] == 1
    assert audit.course(d, (480, 430)).size == (480, 430)


def test_overlay_groups_both_pieces(monkeypatch):
    labels = []
    draw = ImageDraw.ImageDraw.text

    def capture(self, xy, text, *args, **kwargs):
        labels.append(text)
        return draw(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", capture)
    boxes = np.array([[1.0, 0, 0.04, 0.09, 0.03], [1.08, -0.05, 0.04, 0.04, 0.03]])
    marked = render_course(boxes, GOAL, None, None, touching={0}, parts_per_toy=2)
    assert "TOYS  1" in labels and "TOUCH  1" in labels and labels.count("1") == 1
    assert "2" not in labels
    assert ((np.asarray(marked)[30:] == [255, 53, 92]).all(2)).any()
    with pytest.raises(ValueError):
        render_course(boxes[:1], GOAL, None, None, parts_per_toy=2)


@pytest.mark.parametrize(
    ("saved", "override", "pinned", "variants"),
    [
        (True, None, None, [0, 1]),
        (False, True, 0, [0, 0]),
        (True, False, None, [None, None]),
    ],
)
def test_rollout_layout_selection_and_tof(
    saved, override, pinned, variants, monkeypatch, capsys
):
    args = play.parse(
        [
            "--dashboard",
            "--checkpoint",
            "test.pt",
            "--backend",
            "mujoco",
            "--scene",
            "toy_l0_4",
            "--uwb",
            "off",
            "--episodes",
            "2",
            "--no-window",
            "--video",
            "unused.mp4",
        ]
    )
    args.random_shapes = override
    args.layout_variant = pinned
    args.video = None
    cfg = toy_train.build_long_cfg_from_toy_yaml(
        toy_train.load_settings(Path(__file__).parents[1] / "configs/toy_isaac.yaml")
    )
    cfg["actor_schema"] = "t1-odo-z-v1"
    cfg["toy"]["scene"]["random_shapes"] = saved
    cfg["isaac"]["layout_seed"] = 2026
    actor = make_model(cfg, "cpu").eval()
    for p in actor.parameters():
        p.data.zero_()
    monkeypatch.setitem(sim.TOY_BUDGET_S, args.scene, 0.02)
    seen = []
    compose = sim.compose

    def inspect(renderer, cam, d, c, *rest):
        assert c.audit.toy_count == 4
        assert c.depth.shape == (190, 288)
        np.testing.assert_array_equal(c.audit.boxes, c.boxes[0].numpy())
        seen.append((c.audit.boxes.copy(), c.depth.copy()))
        return compose(renderer, cam, d, c, *rest)

    monkeypatch.setattr(sim, "compose", inspect)
    sim.simulate(
        actor,
        {"config": cfg, "iteration": 0},
        args,
        play.navigation(args),
        lambda _: True,
        False,
    )
    rows = [
        json.loads(line)
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("{")
    ]
    assert [row["layout_variant"] for row in rows] == variants
    for row in rows:
        assert row["layout_seed"] == 2026 and row["toy_count"] == 4
        assert row["random_shapes"] == (variants[0] is not None)
    assert seen[0][0].shape == ((4, 5) if variants[0] is None else (8, 5))
    same = variants[0] == variants[1]
    assert np.array_equal(seen[0][0], seen[1][0]) == same
    assert np.array_equal(seen[0][1], seen[1][1]) == same
