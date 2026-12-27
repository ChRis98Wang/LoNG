"""Boundary, time alignment and reset checks for the T1 terminal force trace."""

import json
import math
from types import SimpleNamespace as NS

import pytest
import torch

from long_t1.isaac.contact_audit import ContactAudit, contact_metrics
from long_t1.isaac.staged import nonfoot_failure


def start(n=2, pairs=None, staged=True):
    state = NS(
        num_envs=n,
        device="cpu",
        staged=staged,
        signals=NS(cfg={}),
        # Intentionally permute sensor and articulation order.
        _contact_sensor=NS(sensor_names=["FL_FOOT_Link", "RR_KNEE_Link", "BASELINK"]),
    )
    return ContactAudit(state, pairs=pairs)


def pose(trace, ticks, reset_ids=None, roll_deg=0.0):
    a = math.radians(roll_deg) / 2
    n = len(ticks)
    trace.pose(
        torch.tensor(ticks),
        torch.ones(n, 3),
        torch.tensor([[math.sin(a), 0, 0, math.cos(a)]] * n),
        torch.full((n,), 0.35),
        torch.zeros(n, 6),
        torch.zeros(n),
        reset_ids,
    )


def push(trace, ticks, net, floor, mask=None):
    impact = (net - floor).norm(dim=-1)
    if mask is not None:
        impact[mask] = 0
    trace.observe(torch.tensor(ticks), net, floor, impact, impact.amax((1, 2)))


@pytest.mark.parametrize("steps", [4, 8, 10, 20])
def test_nonfoot_decomposition_matches_termination_and_precedes_peak(
    steps, monkeypatch
):
    monkeypatch.delenv("LONG_CONTACT_PAIRS", raising=False)
    trace = start()
    pose(trace, [0, 0], slice(None))
    pose(trace, [1, 1], roll_deg=-15)
    net = torch.zeros(2, steps, 3, 3)
    floor = torch.zeros_like(net)
    floor[0, 1, 1, 1] = 99  # earlier floor impulse alone is not a termination
    floor[0, 0, 1, 1] = 5
    floor[1, 0, 1, 1] = 6
    net.copy_(floor)
    net[0, steps - 1, 2, 0] = 5
    net[0, steps - 2, 2, 0] = 6
    net[0, 0, 2, 0] = 60  # strict >60
    net[0, 1, 1, 0] = 61  # world normal vectors must be subtracted before taking norms
    net[0, 0, 1, 0] = 90
    net[1, 0, 0, 2] = 250  # sole never counts as a nonfoot
    expected = nonfoot_failure(floor, net - floor, torch.tensor([1, 2]), 2, 60)
    assert expected.all()
    push(trace, [1, 1], net, floor)
    a, b = [
        trace.details(row, True, True) for row in trace.pack(torch.arange(2)).numpy()
    ]
    json.dumps([a, b], allow_nan=False)
    assert [e["rule"] for e in a["nonfoot_triggers"]] == [
        "base_residual",
        "hard_residual",
    ]
    base, knee = a["nonfoot_triggers"]
    assert base["link"] == "BASELINK" and base["substep"] == 2
    assert base["force_n"] == 6 and base["peak_n"] == 60
    assert base["time_s"] == pytest.approx(0.04 / steps)
    assert base["peak_time_s"] == pytest.approx(0.02)
    assert knee["object"] == "nonfloor_residual" and knee["force_n"] == 61
    assert knee["residual_normal_w_n"] == [61, 0, 0]
    assert [e["rule"] for e in b["nonfoot_triggers"]] == ["floor"]
    assert b["nonfoot_triggers"][0]["object"] == "floor"
    assert a["first_toy_contact"]["substep"] == 1
    assert b["first_toy_contact"]["link"] == "FL_FOOT_Link"
    assert a["failure_pose_trace"][-1]["roll_deg"] == pytest.approx(-15)
    assert a["failure_pose_trace"][-1]["tilt_deg"] == pytest.approx(15)


def test_partial_reset_ring_first_hit_and_masked_empty_lanes():
    partners = torch.full((2, 8, 3), -1, dtype=torch.int32)
    pairs = NS(
        history=lambda: partners,
        describe=lambda shape, env: (
            f"/World/envs/env_{env}/Obstacle_0_{shape}/geometry/mesh"
        ),
    )
    trace = start(pairs=pairs)
    pose(trace, [0, 0], slice(None))
    floor = torch.zeros(2, 8, 3, 3)
    net = torch.zeros_like(floor)
    net[:, 6, 1, 1] = 9
    for i in range(1, 8):
        partners[:, 6, 1] = i
        pose(trace, [i, i])
        push(trace, [i, i], net, floor)
    ids = torch.tensor([0])
    trace.reset(ids)
    pose(trace, [0, 7], ids)
    pose(trace, [1, 8])
    partners[:, 6, 1] = -2
    net[:, 6, 1, 1] = 80
    push(trace, [1, 8], net, floor, mask=ids)
    rows = trace.pack(torch.tensor([1, 0])).numpy()
    b, a = [trace.details(r, True, True) for r in rows]
    assert a["first_toy_contact"] is None
    assert [s["tick"] for s in a["failure_pose_trace"]] == [0, 1]
    assert [s["tick"] for s in b["failure_pose_trace"]] == [3, 6, 7, 8]
    onset = b["first_toy_contact"]
    assert onset["object"] == "toy" and "/env_1/Obstacle_0_1/" in onset["partner_path"]
    assert (
        onset["tick"] == 1
        and onset["force_n"] == 9
        and onset["time_s"] == pytest.approx(0.005)
    )
    assert b["nonfoot_triggers"][0]["multiple_partners"]
    assert b["nonfoot_triggers"][0]["object"] == "nonfloor_residual"
    assert b["nonfoot_triggers"][0]["time_s"] == pytest.approx(0.145)


def test_rates_once_per_affected_episode():
    events = [
        {"rule": "floor", "peak_n": 9},
        {"rule": "floor", "peak_n": 7},
        {"rule": "base_residual", "peak_n": 16},
    ]
    rows = [
        {
            "nonfoot_triggers": events,
            "failure_causes": ["nonfoot_contact", "lane_exit"],
            "toy_events": 3,
        },
        {"nonfoot_triggers": [], "failure_causes": [], "toy_events": 0},
    ]
    result = contact_metrics(rows)
    assert (
        result["nonfoot_floor_rate"]
        == result["nonfoot_base_rate"]
        == result["nonfoot_rate"]
        == 0.5
    )
    assert result["lane_exit_rate"] == result["toy_hit_rate"] == 0.5
    assert result["nonfoot_peak_n"] == 16 and result["nonfoot_hard_rate"] == 0
    assert contact_metrics([]) == contact_metrics([{}]) == {}


def test_threshold_partner_is_distinct_from_later_peak():
    partners = torch.full((1, 8, 3), -1, dtype=torch.int32)
    partners[0, 6, 1] = 4
    partners[0, 1, 1] = 9
    pairs = NS(
        history=lambda: partners,
        describe=lambda shape, env: (
            f"/World/envs/env_{env}/Obstacle_0_{shape}/geometry/mesh"
        ),
    )
    trace = start(n=1, pairs=pairs)
    pose(trace, [1])
    net = torch.zeros(1, 8, 3, 3)
    net[0, 6, 1, 0] = 61
    net[0, 1, 1, 0] = 81
    push(trace, [1], net, torch.zeros_like(net))
    row = trace.details(trace.pack(torch.tensor([0]))[0].numpy(), True, True)
    (event,) = row["nonfoot_triggers"]
    assert event["force_n"] == 61 and "Obstacle_0_4/" in event["partner_path"]
    assert event["peak_n"] == 81 and "Obstacle_0_9/" in event["peak_partner_path"]
    assert event["time_s"] < event["peak_time_s"]
