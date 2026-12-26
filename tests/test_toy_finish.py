"""Success, first entry and contact quality are separate outcomes."""

from types import SimpleNamespace

import pytest
import torch

from long_t1.isaac.foothold import ToySignals


@pytest.mark.parametrize("strict, light_bonus", [(True, 0), (False, 2)])
def test_clean_bonus_requires_dwell_including_final_contact(strict, light_bonus):
    cfg = {"strict_zero_collision": strict, "zero_collision_bonus": 20.0, "light_touch_bonus": 2.0}
    t = ToySignals(4, "cpu", cfg)
    active = torch.ones(4, dtype=torch.bool)
    boxes = torch.tensor([[[1.0, 0.0, 0.04, 0.04, 0.05]]]).expand(4, -1, -1)
    goal = torch.tensor([[3.27, 0.0, 0.0]]).expand(4, -1)
    feet = torch.zeros(4, 4, 3)

    def advance(load, settled):
        t.update(active, torch.tensor(load), feet, boxes, goal, goal, active, ~active)
        t.finish(torch.tensor(settled))

    advance([0.0, 0.0, 0.0, 0.0], [False] * 4)
    assert t.reached.all() and not t.bonus.any() and not t.clean.any()
    # Brush-and-timeout, damaging impact, light touch, clean finish.
    advance([0.0, 65.0, 5.0, 0.0], [False, True, True, True])
    assert t.clean.tolist() == [False, False, not strict, True]
    assert t.bonus.tolist() == [0.0, 0.0, light_bonus, 20.0 if strict else 2.0]
    t.finish(active)
    assert not t.bonus[1:].any()
    t.reset(torch.tensor([3]))
    assert not t.paid[3] and not t.eligible[3]


def test_timeout_never_counts_as_success_or_promotes():
    pytest.importorskip("isaaclab")
    from long_t1.isaac.mdp.curriculums import episode_records
    from long_t1.isaac.mdp.toy_curriculums import ToyCurriculum
    from long_t1.isaac.mdp.toy_state import T1ToyState

    z = torch.zeros(4)
    no = z.bool()
    c = ToyCurriculum(min_window_episodes=2, consecutive_promote=2)
    s = SimpleNamespace(
        curriculum=c,
        experimental=True,
        scene_name="curriculum",
        scenes=["toy_l0_4"],
        signals=SimpleNamespace(events=z, peak=z, reached=~no, clean=~no, peak_x_m=torch.arange(4.0)),
        pos=torch.zeros(4, 3),
        odom=SimpleNamespace(pose=torch.zeros(4, 3)),
        levels=z.long(),
        settled=no,
        success=no,
        failed=no,
        captured=~no,
        episode_length_buf=z + 1100,
        distance=z,
        heading=z,
        stats=torch.zeros(4, 4),
        warmup=False,
    )
    s.record = lambda *args: T1ToyState.record(s, *args)
    rows = episode_records(s, torch.arange(4))
    assert all(r["reached"] and not r["zero_collision"] and not r["light_touch_ok"] for r in rows)
    assert [r["passed_1m"] for r in rows] == [False, True, True, True]
    assert rows[2]["peak_x_m"] == 2.0 and rows[2]["final_x_m"] == 0.0
    assert c.level == 0
    s.settled = ~no
    s.success = ~no
    rows = episode_records(s, torch.arange(4))
    assert all(r["zero_collision"] and r["settled"] for r in rows)
    assert c.level == 1


def test_back_wheels_have_axial_clearance_and_ignore_padding():
    t = ToySignals(1, "cpu", {})
    boxes = torch.tensor([[[0.0, 0.0, 0.05, 0.05, 0.06], [0.0, 0.0, 0.0, 0.0, 0.0]]])
    feet = torch.tensor([[[0.0, 0.1, 0.022], [0.0, 0.0, 0.1], [0.0, 0.1, 0.07], [0.09, 0.0, 0.07]]])
    torch.testing.assert_close(t.clearance(feet, boxes), torch.tensor([[0.028, 0.018, 0.035, 0.0]]))
    assert t.clearance(feet, boxes[:, 1:]).isinf().all()
    assert t.clearance(feet, boxes[:, :0]).isinf().all()


def test_peak_progress_includes_retreat_and_resets_per_row():
    t = ToySignals(3, "cpu", {})
    active = torch.ones(3, dtype=torch.bool)
    feet, boxes = torch.zeros(3, 4, 3), torch.zeros(3, 0, 5)
    goal = torch.tensor([[3.27, 0.0, 0.0]]).expand(3, -1)
    base = torch.zeros_like(goal)
    for x in ([1.2, -0.3, 0.4], [0.1, -0.5, 3.24]):
        base[:, 0] = torch.tensor(x)
        t.update(active, torch.zeros(3), feet, boxes, base, goal, ~active, ~active)
    torch.testing.assert_close(t.peak_x_m, torch.tensor([1.2, 0.0, 3.24]))
    torch.testing.assert_close(t.previous_x, torch.tensor([0.1, 0.0, 3.12]))
    t.reset(torch.tensor([0]))
    torch.testing.assert_close(t.peak_x_m, torch.tensor([0.0, 0.0, 3.24]))
