"""Strict-lane vetoes, measured post-impact recovery and the frozen-policy CLI."""

import math
from types import SimpleNamespace as NS

import pytest
import torch

from long_t1.isaac.contact_audit import ContactAudit
from long_t1.isaac.foothold import ToySignals
from long_t1.isaac.knee_trial import BLOCKS, KneeTrial
from long_t1.isaac.staged import nonfoot_failure


def make():
    names = [
        "BASELINK",
        "FL_KNEE_Link",
        "FR_KNEE_Link",
        "RR_KNEE_Link",
        "RL_KNEE_Link",
        "RL_HIP_Link",
        "FL_FOOT_Link",
    ]
    s = NS(
        staged=True,
        scene_name="toy_l0_4",
        num_envs=1,
        device="cpu",
        _contact_sensor=NS(sensor_names=names),
        signals=ToySignals(1, "cpu", {}),
        pos=torch.tensor([[0.0, 0.0, 0.4]]),
        captured=torch.tensor([False]),
        distance=torch.tensor([3.27]),
        episode_length_buf=torch.tensor([0]),
    )
    pairs = torch.full((1, 8, len(names)), -1, dtype=torch.int32)
    trace = ContactAudit(
        s,
        pairs=NS(
            history=lambda: pairs,
            describe=lambda i, env: (
                f"/World/envs/env_{env}/Obstacle_0_{i}/geometry/mesh"
            ),
            toy_owners=lambda: torch.tensor([-1, 0, 1]),
        ),
    )
    trial = KneeTrial(s, trace)
    pose(s, trace, reset=True)
    return s, trial


def pose(s, trace, *, degrees=0, height=0.4, reset=False):
    angle = math.radians(degrees) / 2
    trace.pose(
        s.episode_length_buf,
        s.pos,
        torch.tensor([[math.sin(angle), 0.0, 0.0, math.cos(angle)]]),
        torch.tensor([height]),
        torch.zeros(1, 6),
        torch.zeros(1),
        slice(None) if reset else None,
    )


def step(s, trial, *, hits=(), floor_force=0.0, degrees=0, height=0.4, failed=False):
    c = trial.trace
    s.episode_length_buf += 1
    pose(s, c, degrees=degrees, height=height)
    floor = torch.zeros(1, 8, len(c.names), 3)
    floor[0, 0, 3, 2] = floor_force
    residual = torch.zeros_like(floor)
    pairs = c.pairs.history()
    pairs.fill_(-1)
    for h, body, newtons, shape in hits:
        residual[0, h, body, 1] = newtons
        pairs[0, h, body] = shape
    s.failed = torch.tensor([failed])
    s.bad = nonfoot_failure(floor, residual, c.nonfeet, c.base, c.hard_n)
    impact = residual.norm(dim=-1)
    load = impact.amax((1, 2))
    s.bad = trial.filter_failure(s, floor, impact)
    s.failed |= s.bad
    s.signals.update(
        torch.tensor([True]),
        load,
        torch.zeros(1, 4, 3),
        torch.zeros(1, 0, 5),
        s.pos,
        torch.tensor([[3.27, 0.0, 0.0]]),
        torch.tensor([True]),
        s.failed,
    )
    c.observe(s.episode_length_buf, residual + floor, floor, impact, load)
    trial.observe(s, load)
    trial.finish(s, torch.tensor([0]))
    return trial.rows[0]


HIT = (6, 3, 80.0, 1)


@pytest.mark.parametrize(
    "reason,extra,kwargs",
    [
        ("unconfirmed", [(0, 3, 61.0, -1)], {}),
        ("unconfirmed", [(0, 3, 61.0, -2)], {}),
        ("unconfirmed", [(1, 2, 61.0, 0)], {}),
        ("unconfirmed", [(2, 1, 61.0, 2)], {}),
        ("floor", [], {"floor_force": 5.01}),
        ("base", [(5, 0, 5.01, 1)], {}),
        ("other_link", [(2, 5, 60.1, 1)], {}),
        ("posture", [], {"degrees": 15.1}),
        ("posture", [], {"height": 0.259}),
        ("other_failure", [], {"failed": True}),
        ("strict_toy", [], {}),
    ],
)
def test_fail_closed(reason, extra, kwargs):
    s, trial = make()
    if reason == "strict_toy":
        s.signals.cfg["terminate_on_toy_contact"] = True
    row = step(s, trial, hits=[HIT, *extra], **kwargs)
    assert s.failed.item() and s.bad.item()
    assert row["knee_recovery"] is None
    assert row["knee_blocked"] == reason
    assert BLOCKS[trial.block.item()] == reason


def test_unstable_before_contact_cannot_be_excused_by_next_sample():
    s, t = make()
    step(s, t, degrees=16)
    assert step(s, t, hits=[HIT])["knee_blocked"] == "posture"


def test_release_is_paired_and_extra_cost_does_not_erase_event_or_strict_cutoff():
    s, t = make()
    r = step(s, t, hits=[HIT, (7, 1, 100.0, 1)], floor_force=5.0)
    a = r["knee_baseline"]
    assert not s.failed.item() and not s.signals.eligible.item()
    assert s.signals.reached.item() and not a["reached"]
    assert len(a["nonfoot_triggers"]) == 2 and a["toy_peak_n"] == 100
    assert r["knee_recovery"]["first"]["link"] == "FL_KNEE_Link"
    assert r["knee_recovery"]["cost"] == pytest.approx(0.25 + 0.2 * math.log(100 / 60))
    assert s.signals.events.item() == 1
    assert s.signals.step_pen.item() == pytest.approx(
        0.25 + 0.2 * math.log(101) + 0.01 + r["knee_recovery"]["cost"]
    )
    r = step(s, t, hits=[(1, 6, 70.0, 1)])
    assert not s.bad.item()
    assert r["knee_baseline"] == a and r["knee_recovery"]["peak_n"] == 100
    for _ in range(14):
        r = step(s, t)
    assert not r["knee_recovery"]["recovered"]
    s.pos[0, 0] = 0.31
    r = step(s, t)
    assert r["knee_recovery"]["recovery_s"] == pytest.approx(0.32)
    assert r["knee_recovery"]["advanced"]
    s.pos[0, 0] = -0.05
    r = step(s, t, hits=[HIT], failed=True)
    assert s.failed.item() and r["knee_recovery"]["bouts"] == 2
    assert r["knee_recovery"]["end_dx_m"] == pytest.approx(-0.05)
    assert r["knee_recovery"]["max_dx_m"] == pytest.approx(0.31)
    assert r["knee_baseline"] == a


def test_push_and_late_clearance():
    s, t = make()
    step(s, t, hits=[HIT])
    for _ in range(8):
        r = step(s, t, hits=[(4, 3, 2.0, 1)])
    assert not r["knee_recovery"]["sustained"]
    r = step(s, t, hits=[(4, 3, 2.0, 1)])
    assert r["knee_recovery"]["sustained"] and r["knee_recovery"]["bouts"] == 1
    for _ in range(77):
        step(s, t, degrees=19)
    for _ in range(15):
        r = step(s, t)
    assert not r["knee_recovery"]["recovered"]
    assert r["knee_recovery"]["longest_push_s"] == pytest.approx(0.2)


def test_hard_limit_is_strict_and_no_toy_course_is_never_accepted():
    s, t = make()
    r = step(s, t, hits=[(0, 2, 60.0, 1)])
    assert r["knee_recovery"] is None and not s.bad.item()
    s.scene_name = "curriculum"
    with pytest.raises(ValueError, match="fixed"):
        KneeTrial(s, t.trace)


def test_guard_rejects_rolling_checkpoint_before_simulator(tmp_path):
    from long_t1.isaac.evaluate import evaluate

    path = tmp_path / "latest.pt"
    torch.save({"config": {}, "iteration": 2720}, path)
    with pytest.raises(ValueError, match="Expected iteration 2710, loaded 2720"):
        evaluate(path, scene="toy_l0_4", knee_ab=True, expected_iteration=2710)


def test_sustained_force_does_not_pay_the_same_impulse_at_50_hz():
    s, t = make()
    for _ in range(12):
        r = step(s, t, hits=[HIT])
    assert r["knee_recovery"]["cost"] == pytest.approx(0.25 + 0.2 * math.log(80 / 60))
    r = step(s, t, hits=[(7, 3, 120.0, 1)])
    assert r["knee_recovery"]["cost"] == pytest.approx(0.25 + 0.2 * math.log(120 / 60))
    for _ in range(5):
        step(s, t)
    r = step(s, t, hits=[HIT])
    assert r["knee_recovery"]["cost"] == pytest.approx(
        0.5 + 0.2 * math.log(120 * 80 / 60**2)
    )


def test_probe_reports_old_cutoff_not_later_goal_or_timeout(capsys):
    from scripts.audit_toy import knee_report

    s, t = make()
    r = step(s, t, hits=[HIT])
    row = dict(
        env=1,
        iteration=2710,
        goal=[3.27, 0.0, 0.0],
        scene=s.scene_name,
        reason="timeout",
        reached=True,
        settled=False,
        failure_causes=[],
        nonfoot_triggers=[],
        **r,
    )
    stats = knee_report([row])
    assert stats["released"] == 1 and stats["paired"] == 1
    assert stats["baseline"]["failure"] == 1 and stats["baseline"]["reached"] == 0
    assert stats["treatment"]["timeout"] == 1 and stats["treatment"]["reached"] == 1
    assert "RR_KNEE_Link" in capsys.readouterr().out
