"""Geometry, schedule, reset and scoring contracts, including CPU-only CI."""

import sys
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

from long_t1.isaac.toy_world import (
    ALL_TOY_SCENES,
    BOOTSTRAP_SCENES,
    TOY_COUNTS,
    TOY_SCENES,
    course_key,
    toy_courses,
)


@pytest.fixture
def terms(monkeypatch):
    # Load the actual manager terms in isolation. mdp.__init__ otherwise registers
    # all Isaac Lab managers, which is not available on CPU-only unit-test hosts.
    package = "long_t1.isaac._test_stage_mdp"
    mdp = ModuleType(package)
    mdp.__path__ = [str(Path(__file__).resolve().parents[1] / "long_t1" / "isaac" / "mdp")]
    state = ModuleType(package + ".state")
    state.T1State = object
    state.indices = state.task_state = None  # Only exercise episode_records below.
    monkeypatch.setitem(sys.modules, package, mdp)
    monkeypatch.setitem(sys.modules, state.__name__, state)
    try:
        # Course telemetry imports this tier table by its canonical path at L0.
        monkeypatch.setitem(sys.modules, "long_t1.isaac.mdp.toy_dr", import_module(package + ".toy_dr"))
        yield SimpleNamespace(
            State=import_module(package + ".toy_state").T1ToyState,
            records=import_module(package + ".curriculums").episode_records,
            cls=import_module(package + ".toy_curriculums").StagedToyCurriculum,
        )
    finally:
        for name in ("toy_state", "toy_dr", "curriculums", "toy_curriculums"):
            sys.modules.pop(package + "." + name, None)


def make(terms, *, scene="curriculum", staged=True, **overrides):
    cfg = SimpleNamespace(scene_name=scene, toy_start_level=0, layout_seed=2026, progressive_dr=True)
    s = terms.State()
    s.env = SimpleNamespace(cfg=cfg)
    s.rng = torch.Generator().manual_seed(12)
    s.device = "cpu"
    c = {
        "staged": staged,
        "stage_window_episodes": 2,
        "min_window_episodes": 4,
        "consecutive_windows_promote": 2,
        "consecutive_windows_demote": 2,
        "demote_rate_threshold": 0.20,
        "progressive_timeout": True,
        **overrides,
    }
    s.offsets, s.boxes = s.courses({"toy": {"curriculum": c}})
    s.levels = torch.full((128,), s.curriculum.level if scene == "curriculum" else 0)
    return s


def test_empty_lanes_are_clear_for_physics_rays_and_labels():
    y, boxes, n = toy_courses(course_key("curriculum", True), 2026)
    legacy_y, legacy, _ = toy_courses("curriculum", 2026)
    assert n == len(ALL_TOY_SCENES)
    np.testing.assert_array_equal(y[:12], legacy_y)
    np.testing.assert_array_equal(boxes[:12], legacy)
    assert not boxes[12:].any()
    assert np.all(y[12:] - y[11] >= 16)
    assert np.all(np.abs(y) < n * 8 - 6)
    for level, name in enumerate(ALL_TOY_SCENES):
        _, single, num = toy_courses(course_key(name, True), 2026)
        assert num == 1
        np.testing.assert_array_equal(single[0], boxes[level])


def test_no_silent_advancement_and_checkpoint_restores_mid_window(terms):
    s = make(terms)
    c = s.curriculum
    assert c.stage_name == "walk" and c.toy_count == 0
    for _ in range(40):
        c.record(False, True)  # Surviving in-place does not pass.
    assert c.stage_name == "walk"
    c.record(True, True)
    c.record(True, True)
    c.record(False, False)
    c.record(True, True)
    assert c.stage_name == "walk" and not c._promote_streak
    for _ in range(3):
        c.record(True, True)
    saved = asdict(c)
    restored = make(terms).curriculum
    for key, value in saved.items():
        setattr(restored, key, value)
    assert restored.record(True, True) == 13
    for _ in range(12):
        restored.record(False, False)
    assert restored.stage_name == "brake"
    for name in ("full", "toys"):
        for _ in range(4):
            restored.record(True, True)
        assert restored.stage_name == name
    assert restored.level == 0 and restored.toy_count == 4
    for _ in range(8):
        restored.record(True, True)
    assert restored.level == 1
    for _ in range(16):
        restored.record(False, False)
    assert restored.level == 0 and not restored._window_total
    legacy = make(terms, staged=False).curriculum
    assert legacy.level == 0 and "start_stage" not in asdict(legacy)


@pytest.mark.parametrize(
    "scene,low,high,seconds,toys",
    [
        (BOOTSTRAP_SCENES[0], 0.65, 1.05, 10, 0),
        (BOOTSTRAP_SCENES[1], 0.85, 1.85, 14, 0),
        (BOOTSTRAP_SCENES[2], 3.27, 3.27, 22, 0),
        (TOY_SCENES[0], 3.27, 3.27, 22, TOY_COUNTS[0]),
        (TOY_SCENES[-1], 3.27, 3.27, 18, TOY_COUNTS[-1]),
    ],
)
def test_fixed_scene_preserves_goal_pose_geometry_and_time(terms, scene, low, high, seconds, toys):
    s = make(terms, scene=scene)
    x, y, yaw = s.sample(torch.arange(128)).unbind(-1)
    assert torch.all((x >= low) & (x <= high))
    assert torch.all(y.abs() <= 0.4)
    torch.testing.assert_close(torch.atan2(y, x), yaw)
    assert s.budgets.tolist() == [50 * seconds]
    assert s.curriculum.toy_count == toys == s.boxes[0, :, 4].count_nonzero()
    assert s.curriculum.scene_name == scene


def test_only_finished_active_episode_can_promote(terms):
    s = make(terms, consecutive_windows_promote=1, stage_window_episodes=1)
    s.levels = torch.tensor([12, 12, 13])
    s.experimental = True
    s.warmup = False
    z = torch.zeros(3)
    s.failed = z.bool()
    s.failed[0] = True
    s.captured = s.settled = s.success = z.bool()
    s.episode_length_buf = z + 100
    s.distance = s.heading = z
    s.stats = torch.zeros(3, 4)
    s.pos = torch.zeros(3, 3)
    s.odom = SimpleNamespace(pose=s.pos)
    s.signals = SimpleNamespace(events=z, peak=z, reached=~z.bool(), clean=z.bool(), peak_x_m=z)
    (failed,) = terms.records(s, torch.tensor([0]))
    assert failed["reached"] and s.curriculum.stage_name == "walk"
    reached, stale = terms.records(s, torch.tensor([1, 0]))
    assert reached["stage"] == stale["stage"] == "walk"
    assert reached["reason"] == "timeout" and not reached["settled"]
    assert s.curriculum.stage_name == "brake" and not s.curriculum._window_total
    (timeout,) = terms.records(s, torch.tensor([2]))
    assert s.curriculum.stage_name == "brake" and timeout["toy_count"] == 0


def test_invalid_promotion_settings_and_explicit_skip(terms):
    with pytest.raises(ValueError):
        terms.cls(start_stage="invalid")
    with pytest.raises(ValueError):
        terms.cls(full_settle_rate=0)
    assert terms.cls(start_stage="toys", start_level=5).toy_count == TOY_COUNTS[5]


def test_rear_qualification_is_an_extra_promotion_condition(terms, monkeypatch):
    from long_t1.isaac.course_progress import progress
    from long_t1.isaac.placement_tracking import PlacementTracker

    s = make(terms, start_stage="toys", min_window_episodes=2, consecutive_windows_promote=1)
    s.experimental = True
    s.warmup = False
    s.rear_clean_min = 0.2
    s.placement = PlacementTracker(2, "cpu", precision=True)
    s.placement.rear[:, 0] = 5
    z = torch.zeros(2)
    s.failed = z.bool()
    s.captured = s.settled = s.success = ~s.failed
    s.episode_length_buf = z + 100
    s.distance = s.heading = z
    s.stats = torch.zeros(2, 4)
    s.pos = torch.zeros(2, 3)
    s.odom = SimpleNamespace(pose=s.pos)
    s.signals = SimpleNamespace(events=z, peak=z, reached=~z.bool(), clean=~z.bool())
    monkeypatch.setitem(sys.modules, "long_t1.isaac.mdp.toy_dr", sys.modules[terms.cls.__module__.rsplit(".", 1)[0] + ".toy_dr"])
    (r,) = terms.records(s, torch.tensor([0]))
    assert r["reason"] == "success" and r["zero_collision"] and not r["precision_qualified"]
    stats = progress(s.curriculum, False)
    assert stats["curriculum_window_total"] == 1 and stats["curriculum_primary"] == 1
    assert stats["curriculum_qualified"] == 0 and stats["curriculum_qualified_min"] == 0.5
    terms.records(s, torch.tensor([1]))
    assert s.curriculum.level == 0
    s.placement.rear[1, -1] = 1
    rejected, accepted = terms.records(s, torch.arange(2))
    assert accepted["precision_qualified"] and not rejected["precision_qualified"]
    assert s.curriculum.level == 1


def test_fresh_curriculum_parking_budget_not_a_pass(terms):
    from long_t1.isaac.course_progress import progress

    state = make(terms, profile="fresh12", brake_limit=4, full_limit=8)
    c = state.curriculum
    for _ in range(12):
        c.record(False, True)
    assert c.stage_name == "walk" and c.forced_total == 0
    for _ in range(4):
        c.record(True, True)
    assert c.stage_name == "brake" and c.stage_episodes == 0
    for _ in range(3):
        c.record(False, False)
    assert progress(c, False)["curriculum_stage_episodes"] == 3
    assert progress(c, False)["curriculum_stage_limit"] == 4
    c.record(False, False)
    assert c.stage_name == "full" and c.forced_total == 1 and c.stage_episodes == 0
    assert not c._window_total and not c._promote_streak
    for _ in range(4):
        c.record(True, True)
    assert c.stage_name == "toys" and c.toy_count == 4 and c.forced_total == 1
    for _ in range(36):
        c.record(False, False)
    assert c.level == 0 and c.forced_total == 1 and c.stage_limit == 0
    for _ in range(8):
        c.record(True, True)
    assert c.level == 1 and c.stage_episodes == 0
    assert "brake_limit" not in asdict(make(terms).curriculum)


@pytest.mark.parametrize(
    "variant", ["risk", "probability", "clearance", "swing", "locked", "spatial"]
)
@pytest.mark.parametrize("smoke", [False, True], ids=["walk", "toy-smoke"])
def test_fresh_gru_and_ppo_from_zero(terms, tmp_path, monkeypatch, variant, smoke):
    """Real sensor integrator, GRU and PPO. Replace only the Isaac Lab plant."""
    import json
    from contextlib import contextmanager

    from long_t1.isaac import toy_train
    from long_t1.odom_runtime import attach_odom
    from long_t1.odometry import LegOdometry

    locked = variant in ("locked", "spatial")

    class TestPlant:
        def __init__(self, cfg):
            self.cfg = SimpleNamespace(settings=cfg)
            t = self.task = terms.State()
            t.device, t.num_envs = "cpu", 2
            t.env = SimpleNamespace(
                cfg=SimpleNamespace(
                    scene_name="curriculum",
                    toy_start_level=0,
                    layout_seed=2026,
                    progressive_dr=True,
                )
            )
            t.offsets, t._courses = t.courses(cfg)
            assert (
                t.curriculum.stage_name == ("toys" if smoke or t.mixed else "walk")
                and t.curriculum.full_limit == 32768
            )
            t.levels = torch.zeros(2, dtype=torch.long)
            assert t.layouts.counts[0] == 8
            t.placement_trace = None
            t.camera = SimpleNamespace(total_steps=0)
            t.odom = LegOdometry(2, torch.zeros(12), cfg["camera"])
            self.command_manager = SimpleNamespace(
                get_term=lambda key: SimpleNamespace(state=t)
            )
            self.pos = torch.zeros(2, 3)

        def observe(self, ids=None):
            odom = self.task.odom
            data = torch.zeros(2, 44)
            data[:, 5] = -1
            target = torch.tensor([[3.27, 0.0, 0.0]]).expand(2, 3)
            p, g, *_ = odom.measure(data, torch.ones(2, 4), target, ids)
            self.task.odom_supervisor.observe(self.pos, torch.zeros(2), ids)
            policy = {
                "proprio": p,
                "goal": g,
                "phase": torch.tensor([[-1.0, 0.0] * 4]).expand(2, 8),
                "timing": torch.zeros(2, 2),
                "grid": torch.zeros(2, 2, 40, 30),
            }
            critic = {
                "clean_proprio": p,
                "clean_goal": g,
                "clean_grid": policy["grid"],
                "contact": torch.zeros(2, 4),
                "wide": torch.zeros(2, 1, 32, 32),
                "remaining": torch.ones(2, 1),
                "feet": torch.zeros(2, 4, 36),
                "terrain": torch.zeros(2, 1, 40, 30),
            }
            if locked:
                policy["odom_pose"] = odom.snapshot()
            if variant == "spatial":
                policy["foothold_map"] = torch.zeros(2, 4, 25, 2)
            if variant == "risk":
                critic["hazard"] = torch.zeros_like(critic["terrain"])
            else:
                labels = torch.zeros(2, 4, 25, 3 if variant == "swing" else 2)
                labels[..., 1] = 0.08
                critic["placement_labels"] = labels
            return {"policy": policy, "critic": critic}

        def reset(self):
            ids = torch.arange(2)
            self.task.odom.reset(ids)
            if self.task.mixed:
                t = self.task
                t.levels[:] = t.reset_levels(ids)
                t.boxes = t._courses[t.layouts.rows]
                t.layouts.place(ids, t.levels, torch.Generator(), torch.zeros(2, 3),
                                torch.zeros(2, 3), t.offsets, t.boxes, t._courses)
            return self.observe(ids), {}

        def step(self, action):
            # Opposite motion in the held-out row distinguishes its error and
            # would reverse the learned correction if it leaked into the loss.
            self.pos[:, 0] += torch.tensor([0.001, -0.003])
            done = torch.zeros(2, dtype=torch.bool)
            return (
                self.observe(),
                None,
                done,
                done,
                {"episodes": [], "reward_channels": torch.randn(2, 2)},
            )

    @contextmanager
    def launch(cfg, seed):
        yield TestPlant(cfg)

    original = toy_train.build_long_cfg_from_toy_yaml

    def tiny(raw):
        cfg = original(raw)
        cfg["train"]["hidden"] = 32
        return cfg

    monkeypatch.setattr(toy_train, "build_long_cfg_from_toy_yaml", tiny)
    monkeypatch.setattr(toy_train.toy_register, "launch_toy", launch)
    args = [
        "--fresh-course",
        "--device",
        "cpu",
        "--out",
        str(tmp_path),
        "--iterations",
        "3" if smoke else "2",
        "--num-envs",
        "2",
        "--epochs",
        "1",
        "--minibatches",
        "1",
    ]
    if smoke:
        args += ["--smoke", "--train-odom", "--odom-gain", "0"]
    if variant != "risk":
        args += ["--foothold-method", "clearance" if locked else variant]
    if locked:
        args += ["--foothold-control", variant, "--rear-clean-min", "0.2"]
    if variant == "spatial":
        args += ["--spatial-ttl-s", "8"]
    for extra in [
        ["--resume", "nonexistent.pt"],
        ["--no-train-odom"],
        ["--odom-gain", "1"],
        ["--start-stage", "toys"],
    ]:
        with pytest.raises(SystemExit):
            toy_train.main(args + extra)
    toy_train.main(args)
    with pytest.raises(SystemExit):
        toy_train.main(args)
    ck = torch.load(tmp_path / "latest.pt", map_location="cpu", weights_only=True)
    assert ck["iteration"] == (3 if smoke else 2) and ck["gru_odom"]["updates"] == 1
    assert ck["config"]["gru_odom"]["gain"] == 0 and ck["optimizer"]["state"]
    assert ck["config"]["gru_odom"]["joint"] and ck["gru_odom"]["optimizer"]["state"]
    odom = LegOdometry(2, torch.zeros(12), ck["config"]["camera"])
    runtime = attach_odom(odom, ck)
    assert runtime.gain == 0 and runtime.model.head[-1].bias[0] > 0
    torch.testing.assert_close(runtime.model.state_dict(), ck["gru_odom"]["model"])
    rows = [
        json.loads(line)
        for line in (tmp_path / "metrics.jsonl").read_text().splitlines()
    ]
    assert rows[-1]["random_shapes"] and rows[-1]["toy_count"] == (4 if smoke else 0)
    if smoke:
        from scripts.train_fresh12 import Job, verify_smoke

        assert verify_smoke(Job(args, tmp_path / "worker.log", "0", tmp_path))
    else:
        assert rows[-1]["geometry_loss_coefficient"] == 0
        assert [r["odo_updates"] for r in rows] == [0, 1]
    assert all(r["odo_gain"] == 0 for r in rows)
    assert rows[1]["odo_holdout_envs"] == 1 and rows[1]["odo_n_100"] == 29
    assert rows[1]["odo_base_xy_100_m"] == pytest.approx(0.30, abs=1e-6)
    assert rows[1]["odo_gru_xy_100_m"] == rows[1]["odo_base_xy_100_m"]


    if not smoke:
        # Reuse actual weights, GRU optimizer, PPO moments and global iteration.
        from scripts.train_mixed14 import verify_smoke

        out = tmp_path / "mix" / variant
        source = tmp_path / "latest.pt"
        toy_train.main(["--mixed-course", "--out", str(out), "--resume", str(source),
                        "--device", "cpu", "--smoke", "--iterations", "50000"])
        verify_smoke(out, (2, 1))
        assert torch.load(source, map_location="cpu", weights_only=True)["iteration"] == 2
        data = torch.load(out / "latest.pt", map_location="cpu", weights_only=True)
        assert data["config"]["mix_from"]["iteration"] == 2
        assert data["config"]["mixed_smoke"] and data["curriculum"]["level"] == 0
        assert data["config"]["odo_handover"]["valid"] == 29
        assert data["gru_odom"]["optimizer"]["state"][0]["step"].item() == 2
        assert data["optimizer"]["state"][0]["step"].item() > ck["optimizer"]["state"][0]["step"].item()
        mixed_rows = [json.loads(line) for line in (out/"metrics.jsonl").read_text().splitlines()]
        assert all(r["active_toy"] == r["geometry_sample_fraction"] == .5 for r in mixed_rows)


def test_park_reset_latches_lane_goals_deadlines_and_disturbances(terms):
    from long_t1.isaac.park_course import ParkCourse

    s = make(terms, scene="toy_empty_full")
    s.limit = s.budgets[s.levels].clone()
    s.dr = SimpleNamespace(next_push=torch.ones(128))
    ids = torch.arange(128)
    assert (s.sample(ids)[:, 0] == 3.27).all()  # normal play
    c = s.park_course = ParkCourse(s.levels)
    c.reset(s, ids)
    x, _, yaw = s.sample(ids).unbind(-1)
    assert (x == 1.8).all() and yaw.abs().max() <= 0.025
    assert s.dr_probabilities() == (0.0, 0.0)
    assert (s.limit == 250).all() and s.dr.next_push.isinf().all()
    c.phase = "brake"
    s.dr.next_push[1:] = 1.0
    c.reset(s, ids[1:])
    x, _, yaw = s.sample(ids[1:]).unbind(-1)
    assert x.min() >= 0.65 and x.max() <= 1.65 and yaw.abs().max() <= 0.08
    assert s.dr_probabilities() == (0.10, 0.15)
    assert (s.limit[1:] == 700).all() and s.dr.next_push[1:].isfinite().all()
    c.phase = "full"
    s.limit[2:] = s.budgets[s.levels[2:]]
    c.reset(s, ids[2:])
    assert (s.sample(ids[2:])[:, 0] == 3.27).all()
    assert s.dr_probabilities() == (0.20, 0.30)
    assert c.lanes[:3].tolist() == [0, 1, 2]
    assert s.limit[:3].tolist() == [250, 700, 1100]
