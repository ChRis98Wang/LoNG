"""Short braking practice must never qualify a regular Park window."""

import pytest
import test_toy_stages as stages
import torch
from test_park_course import episode

from long_t1.isaac.park_course import ParkCourse
from long_t1.isaac.precision_course import WINDOW

terms = stages.terms


def test_brake_draw_has_uniform_conditional_ranges():
    c = ParkCourse(torch.zeros(4), brake_drill=True)
    rnd = torch.arange(4000, dtype=torch.float64) / 4000
    yaw = torch.ones_like(rnd)
    yaw[::2] = -1
    x, heading = c.brake_goals(rnd, yaw)
    drill = x < 0.55
    assert drill.sum() == 1000
    assert x.min() > 0.14  # Park's position tolerance.
    for mask, low, span, limit in [
        (drill, 0.20, 0.25, 0.025),
        (~drill, 0.65, 1.00, 0.08),
    ]:
        size = int(mask.sum())
        expected = low + span * torch.arange(size, dtype=rnd.dtype) / size
        torch.testing.assert_close(x[mask], expected)
        torch.testing.assert_close(heading[mask], yaw[mask] * limit)


@pytest.mark.parametrize("enabled", [False, True])
def test_reset_preserves_draw_order_and_rng(terms, enabled):
    s = stages.make(terms, scene="toy_empty_full")
    course = s.park_course = ParkCourse(s.levels, brake_drill=enabled)
    reference = torch.Generator().set_state(s.rng.get_state())
    for phase in ("walk", "brake", "brake"):
        course.phase = phase
        ids = torch.arange(65)
        yaw = torch.rand(len(ids), generator=reference) * 2 - 1
        if phase == "walk":
            x, yaw = torch.full_like(yaw, 1.80), yaw * 0.025
        else:
            rnd = torch.rand(len(ids), generator=reference)
            x, yaw = (
                course.brake_goals(rnd, yaw) if enabled else (0.65 + rnd, yaw * 0.08)
            )
        assert torch.equal(s.sample(ids), torch.stack((x, x * yaw.tan(), yaw), -1))
        assert torch.equal(s.rng.get_state(), reference.get_state())


def test_short_drills_are_logged_but_never_qualify_or_inflate_main_metrics():
    c = ParkCourse(torch.zeros(4), brake_drill=True)
    c.phase = "brake"
    stale = episode("walk", goal_x_m=1.8)
    short = episode(
        "brake",
        goal_x_m=0.3,
        reached=True,
        settled=True,
        reason="success",
        pose_ticks=100,
        longest_hold_s=2.0,
    )
    failed = episode("brake", goal_x_m=0.45, reason="failure")
    regular = episode("brake", goal_x_m=0.65)
    records = [stale, short, failed, regular]
    m = {}
    assert c.update(records, m) == [regular]
    assert [r["park_drill"] for r in records] == [False, True, True, False]
    assert m["park_drill_episodes"] == 2 and m["park_drill_settled"] == 1
    assert m["park_excluded_episodes"] == 1 and m["park_stage_episodes"] == 1
    assert m["park_pose_ticks"] == m["park_hold_s"] == 0
    for _ in range(2):
        assert c.update([short] * WINDOW, m) == []
        assert c.phase == "brake" and not c.streak and m["park_stage_episodes"] == 1
    parked = dict(short, goal_x_m=0.9)
    for _ in range(2):
        c.update([parked] * WINDOW, m)
    assert c.phase == "full"
    full = episode("full", goal_x_m=3.27)
    assert c.update([short, parked, full], m) == [full]
    assert short["park_drill"] and not full["park_drill"]
    assert m["park_excluded_episodes"] == 2
    assert m["park_drill_episodes"] == m["park_drill_settled"] == 0


def test_legacy_rows_remain_unchanged_without_drills():
    c = ParkCourse(torch.zeros(4))
    c.phase = "brake"
    r, m = episode("brake"), {}
    assert c.update([r], m) == [r]
    assert "park_drill" not in r and "park_drill_episodes" not in m
