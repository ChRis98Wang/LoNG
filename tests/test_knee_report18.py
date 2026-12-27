"""First-episode matching and denominators for the V18 stop/continue probe."""

import pytest

from scripts.knee_report import compare


def baseline(i):
    event = {
        "rule": "hard_residual",
        "object": "toy",
        "link": "RR_KNEE_Link",
        "time_s": 3.0075,
        "tick": 151,
        "substep": 3,
        "partner_path": f"/World/envs/env_{i}/Obstacle_0_1/geometry/mesh",
    }
    return {
        "env": i,
        "iteration": 2510,
        "scene": "toy_l0_4",
        "goal": [3.27, 0.01, 0.03],
        "layout_variant": 1,
        "layout_dx_m": 0.03,
        "layout_dy_m": -0.02,
        "reason": "failure",
        "reached": False,
        "settled": False,
        "nonfoot_triggers": [event],
        "failure_causes": ["nonfoot_contact"],
    }


def treatment(a):
    recovery = {
        "first": a["nonfoot_triggers"][0].copy(),
        "recovered": True,
        "recovery_s": 0.46,
        "observed_s": 8.4,
        "advanced": True,
        "max_dx_m": 1.1,
        "end_dx_m": 1.0,
        "sustained": False,
        "longest_push_s": 0.04,
        "bouts": 1,
        "peak_n": 100.0,
        "cost": 0.6,
    }
    return {
        **a,
        "knee_recovery": recovery,
        "nonfoot_triggers": [],
        "reason": "failure",
        "failure_causes": ["unqualified_finish"],
        "reached": True,
        "settled": True,
    }


def test_report_one_per_env_including_multiple_hits_and_blocked(capsys):
    a, b, c, d, e = [baseline(i) for i in range(5)]
    a["nonfoot_triggers"].append({**a["nonfoot_triggers"][0], "link": "FR_KNEE_Link"})
    c["nonfoot_triggers"][0]["object"] = "nonfloor_residual"
    d.update(reason="timeout", nonfoot_triggers=[], failure_causes=[])
    recovered, lane = treatment(a), treatment(e)
    lane["knee_recovery"].update(
        recovered=False,
        recovery_s=None,
        observed_s=0.65,
        max_dx_m=0.1,
        end_dx_m=-0.02,
        advanced=False,
        sustained=True,
        longest_push_s=0.3,
        bouts=2,
        peak_n=280.0,
    )
    lane.update(
        reached=False,
        settled=False,
        failure_causes=["lane_exit", "tilt"],
        failure_pose_trace=[{"base_y_m": -0.57}],
    )
    result = compare(
        [a, b, c, d, e],
        [
            d,
            lane,
            {**b, "knee_blocked": "posture"},
            recovered,
            {**c, "knee_blocked": "unconfirmed"},
        ],
    )
    assert result["paired"] == 5 and result["confirmed"] == 3
    assert result["released"] == 2
    assert result["blocked"] == {"posture": 1, "unconfirmed": 1}
    assert result["baseline"]["timeout"] == 1
    assert result["treatment"]["failure"] == 4
    assert result["continued"]["settled"] == 1 and not result["continued"]["success"]
    assert result["recovery"] == {
        "recovered": 1,
        "advanced": 1,
        "sustained": 1,
        "both": 1,
        "repeated": 1,
        "short": 1,
        "lane": {"-Y": 1},
        "causes": {"tilt": 1, "lane_exit": 1, "unqualified_finish": 1},
    }
    text = capsys.readouterr().out
    assert "姿态未达标 1" in text and "对象未确认 1" in text
    assert "190.0 / 280.0" in text and "0.460" in text
    assert "RR_KNEE_Link  2  1 / 1 / 1  0 / 1" in text and "FR_KNEE_Link" not in text


@pytest.mark.parametrize(
    "key",
    ["scene", "iteration", "goal", "layout_variant", "layout_dx_m", "layout_dy_m"],
)
def test_mismatched_first_episode_cannot_count_as_release(key):
    a = baseline(1)
    b = treatment(a)
    b[key] = 99
    result = compare([a], [b])
    assert result["paired"] == result["released"] == 0
    assert result["excluded"] == {key: 1}


@pytest.mark.parametrize(
    "key,value",
    [
        ("link", "FL_KNEE_Link"),
        ("object", "nonfloor_residual"),
        ("time_s", 3.01),
        ("rule", "floor"),
        ("substep", 4),
        ("partner_path", "other"),
    ],
)
def test_skip_nonmatching_contact(key, value):
    a = baseline(1)
    b = treatment(a)
    b["knee_recovery"]["first"][key] = value
    result = compare([a], [b])
    assert result["excluded"] == {"首次膝撞不一致": 1}
    assert not result["released"] and not result["blocked"]


def test_fixed_scenes_without_layout_are_valid_and_duplicate_env_is_excluded():
    a, b, c = [baseline(i) for i in range(3)]
    for k in ("layout_variant", "layout_dx_m", "layout_dy_m"):
        del a[k]
    result = compare([a, b, c], [treatment(a), treatment(b), treatment(b)])
    assert result["paired"] == result["released"] == 1
    assert result["excluded"] == {"环境重复": 1, "缺少环境或单侧记录": 1}
    assert compare([], [])["paired"] == 0


def test_shapes_count_only_earliest_confirmed_impact_per_episode():
    row = baseline(4)
    row["first_toy_contact"] = {"tick": 123}
    first = row["nonfoot_triggers"][0]
    first.update(
        robot_shape_path="/World/envs/env_4/Robot/RR_KNEE_Link/RR_knee_1",
        same_leg_foot_contact=False,
    )
    row["nonfoot_triggers"].append(dict(first, time_s=3.0125))
    out = compare([row], [treatment(row)])
    assert out["shapes"] == {
        "RR_knee_1": {
            "episodes": 1,
            "measured": 1,
            "timed": 1,
            "earlier": 1,
            "foot_quiet": 1,
        }
    }
