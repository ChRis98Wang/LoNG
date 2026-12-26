"""Synthetic toy transitions, without an Isaac Lab installation."""

from types import SimpleNamespace

import pytest
import torch
from long_t1.isaac.task import DT, goal_features
from long_t1.isaac.toy_audit import ToyAudit


class Trace:
    def __init__(self, n=1):
        self.audit = ToyAudit(n, "cpu")
        self.ids = torch.arange(n)
        self.episode_length_buf = torch.zeros(n, dtype=torch.long)
        self.limit = torch.full_like(self.ids, 1100)
        self.hold_ticks = 100
        self.hold = torch.zeros_like(self.limit)
        self.task = {"pos_tol_m": 0.14, "yaw_tol_rad": 0.10}
        self.goals = torch.tensor([[3.27, 0.0, 0.0]]).repeat(n, 1)
        self.pos = self.goals.clone()
        self.odom = SimpleNamespace(pose=self.pos.clone())
        self.moving = torch.ones(n, dtype=torch.bool)
        self.signals = SimpleNamespace(
            foot_clearance=torch.full((n, 4), 0.5),
            eligible=self.moving.clone(),
            reached=~self.moving,
            clean=~self.moving,
            cfg={"collision_force_threshold_n": 0.5, "terminate_on_toy_contact": False},
        )
        self.heading, self.speed, self.tilt = torch.zeros(3, n)
        self.angular = torch.zeros(n, 3)
        self.height = torch.full((n,), 0.4)
        self.outside, self.bad = torch.zeros(2, n, dtype=torch.bool)
        self.net, self.floor = torch.zeros(2, n, 8, 4, 3)
        self.actor_goal = goal_features(torch.tensor([[0.3, 0.4]]).repeat(n, 1), self.heading - 0.2)

    def tick(self):
        self.episode_length_buf += 1
        previous = self.hold
        self.distance = (self.goals[:, :2] - self.pos[:, :2]).norm(dim=-1)
        self.near = (self.distance <= 0.14) & (self.pos[:, 0] >= 3.12)
        load = (self.net - self.floor).norm(dim=-1).amax((1, 2))
        self.failed = (
            self.bad
            | self.outside
            | (self.tilt > 0.5)
            | (self.height < 0.21)
            | (self.pos[:, 1].abs() > 0.55)
            | ((load > 0.5) & self.signals.cfg["terminate_on_toy_contact"])
        )
        self.signals.reached |= self.near & ~self.failed
        pose = self.near & (self.heading.abs() <= 0.1) & ~self.failed
        self.stopped = pose & (self.speed < 0.15) & (self.angular[:, 2].abs() < 0.3)
        self.hold = torch.where(self.stopped, previous + 1, 0)
        self.settled = self.hold >= self.hold_ticks
        self.signals.clean = self.settled & self.signals.eligible
        self.failed |= self.settled & ~self.signals.clean
        self.audit.observe(self, self.actor_goal, previous, pose, self.net, self.floor, load)

    def rows(self):
        return list(self.audit.records(self, self.ids))


def test_entry_capture_and_interrupted_hold_are_separate():
    t = Trace()
    t.pos[:, 0] = 3.0
    t.heading[:] = 0.2
    t.tick()
    t.pos[:, 0] = 3.15
    t.tick()  # Entry without capture. The actor still sees a displaced waypoint.
    t.heading.zero_()
    t.tick()
    t.pos[:, 0] = 3.26
    t.tick()
    t.speed[:] = 0.15
    t.angular[:, 2] = -0.30
    t.tick()  # Equality breaks both strict speed gates, but counts as just one break.
    t.speed.zero_()
    t.angular.zero_()
    t.moving.zero_()
    t.tick()
    t.pos[:, 0] = 3.0
    t.tick()
    (row,) = t.rows()
    assert row["first_entry"]["tick"] == 2
    assert row["first_entry"]["remaining_s"] == pytest.approx(1098 * DT)
    assert row["first_entry"]["actor_pre_distance_m"] == pytest.approx(0.5)
    assert row["first_entry"]["actor_pre_yaw_rad"] == pytest.approx(-0.2)
    assert row["first_entry"]["odom_error_m"] == pytest.approx(0.12)
    assert row["first_capture"]["tick"] == 3
    assert row["closest"]["tick"] == 4
    assert row["min_distance_m"] == pytest.approx(0.01, abs=1e-6)
    assert row["pose_ticks"] == 4
    assert row["moving_in_pose_ticks"] == 3
    assert row["longest_hold_s"] == pytest.approx(2 * DT)
    assert row["hold_breaks"] == 2
    assert row["hold_break_causes"] == {
        "position": 1,
        "heading": 0,
        "speed": 1,
        "yaw_rate": 1,
        "failure": 0,
    }
    assert row["blocked_ticks_after_entry"] == {
        "position": 1,
        "heading": 1,
        "speed": 1,
        "yaw_rate": 1,
        "failure": 0,
    }


def test_contact_history_peaks_and_overlapping_terminal_causes():
    t = Trace(2)
    t.signals.cfg["terminate_on_toy_contact"] = True
    t.net[0, 0, 2] = torch.tensor([3.0, 4.0, 0.0])
    t.floor[0, 0, 2] = torch.tensor([3.0, 3.5, 0.0])
    t.pos[1, 0] = 0.0
    t.tick()  # At exactly 0.5 N the residual cannot trigger an event.
    t.net.zero_()
    t.floor.zero_()
    t.net[0, 2, 3, 0] = 2.0
    t.floor[0, 2, 3, 0] = -2.0
    t.pos[0, 1] = 0.6
    t.bad[0] = True
    t.tilt[0] = 0.51
    t.height[0] = 0.2
    t.pos[1, 0] = 3.27
    t.bad[1] = True
    t.tick()
    failed, terminal_pass = t.rows()
    assert set(failed["failure_causes"]) == {
        "nonfoot_contact",
        "tilt",
        "low_base",
        "lane_exit",
        "toy_contact",
    }
    assert failed["net_peak_n"] == pytest.approx(5.0)
    assert failed["floor_peak_n"] == pytest.approx(4.6097722)
    assert failed["residual_peak_n"] == pytest.approx(4.0)
    assert failed["toy_over_threshold_ticks"] == 1
    assert failed["hold_break_causes"]["failure"] == 1
    assert terminal_pass["min_distance_m"] == 0
    assert terminal_pass["first_entry"] is terminal_pass["first_capture"] is None


def test_disqualified_finish_does_not_erase_completed_hold():
    t = Trace()
    t.signals.eligible.zero_()
    t.episode_length_buf[:] = 1000
    for _ in range(100):
        t.tick()
    (row,) = t.rows()
    assert row["first_entry"]["eligible"] is False
    assert row["first_capture"]["remaining_s"] == pytest.approx(99 * DT)
    assert row["ineligible_pose_ticks"] == 100
    assert row["longest_hold_s"] == pytest.approx(2.0)
    assert row["failure_causes"] == ["unqualified_finish"]
    assert row["blocked_ticks_after_entry"]["failure"] == 0
    assert row["hold_breaks"] == 0


def test_partial_reset_keeps_other_episode_and_clears_only_ended_row():
    t = Trace(2)
    t.signals.foot_clearance[:, 2] = 0
    t.net[:, 1, 1, 2] = 10.0
    t.tick()
    t.bad[0] = True
    t.tick()
    t.signals.foot_clearance.fill_(0.5)
    t.audit.reset(t.ids[:1])
    t.episode_length_buf[0] = 0
    t.signals.reached[0] = False
    t.bad.zero_()
    t.pos[0, 0] = 1.0
    t.net.zero_()
    t.tick()
    reset, ongoing = t.rows()
    assert reset["first_entry"] is reset["first_capture"] is None
    assert reset["closest"]["tick"] == 1
    assert reset["min_distance_m"] == pytest.approx(2.27)
    assert reset["audit_peak_x_m"] == 1.0
    assert reset["min_foot_toy_gap_m"] == 0.5 and ongoing["min_foot_toy_gap_m"] == 0
    assert reset["failure_causes"] == []
    assert not any(reset["hold_break_causes"].values())
    assert not any(reset["blocked_ticks_after_entry"].values())
    assert reset["net_peak_n"] == reset["longest_hold_s"] == reset["pose_ticks"] == 0
    assert ongoing["net_peak_n"] == 10
    assert ongoing["pose_ticks"] == 3
    assert ongoing["longest_hold_s"] == pytest.approx(3 * DT)


def test_report_checks_goal_and_keeps_terminal_contacts_distinct(capsys):
    from scripts.audit_toy import check_goal, report

    t = Trace()
    t.tick()
    (row,) = t.rows()
    row.update(
        goal=t.goals[0].tolist(),
        scene="toy_l0_4",
        reason="timeout",
        reached=True,
        captured=True,
        settled=False,
        distance_m=0.0,
        toy_events=0,
    )
    assert check_goal(row)
    report([row])
    assert "目标或距离核对异常 0" in capsys.readouterr().out
    row["goal"][1] += 0.5
    assert not check_goal(row)
