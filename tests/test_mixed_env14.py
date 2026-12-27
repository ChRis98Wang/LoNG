"""CPU checks of mixed Manager resets, task signals and toy-only advancement."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from long_t1.isaac.foothold import ToySignals
from long_t1.isaac.layout_bank import EpisodeLayouts


@pytest.fixture
def terms(monkeypatch):
    # Load actual MDP terms without registering Isaac Lab assets on CPU CI.
    path = "long_t1.isaac._mixed_env_test"
    module = ModuleType(path)
    module.__path__ = [
        str(Path(__file__).resolve().parents[1] / "long_t1" / "isaac" / "mdp")
    ]
    monkeypatch.setitem(sys.modules, path, module)
    for name, attrs in (
        ("isaaclab.envs", {"ManagerBasedRLEnv": object}),
        ("isaaclab.utils.math", {"matrix_from_quat": None}),
        ("long_t1.isaac.camera", {"validate_mount": None}),
    ):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attrs))
    try:
        yield SimpleNamespace(
            state=import_module(path + ".toy_state").T1ToyState,
            reset=import_module(path + ".events").reset_robot,
            records=import_module(path + ".curriculums").episode_records,
            rewards=import_module(path + ".rewards"),
        )
    finally:
        for name in list(sys.modules):
            if name.startswith(path + "."):
                sys.modules.pop(name)


def make(terms, n=64, scene="curriculum"):
    s = terms.state.__new__(terms.state)
    s.num_envs, s.device = n, "cpu"
    s.env = SimpleNamespace(
        cfg=SimpleNamespace(
            scene_name=scene, toy_start_level=0, layout_seed=99, progressive_dr=True
        ),
        num_envs=n,
        device="cpu",
        step_dt=0.02,
        common_step_counter=1,
        command_manager=SimpleNamespace(get_term=lambda key: SimpleNamespace(state=s)),
        sim=Mock(),
    )
    cfg = {
        "profile": "mixed14",
        "staged": True,
        "start_stage": "toys",
        "min_window_episodes": 2,
        "consecutive_windows_promote": 1,
        "consecutive_windows_demote": 2,
        "demote_rate_threshold": 0.20,
        "progressive_timeout": True,
        "brake_limit": 16384,
        "full_limit": 32768,
    }
    s.rng = torch.Generator().manual_seed(965)
    s.offsets, s._courses = s.courses(
        {"toy": {"curriculum": cfg, "scene": {"random_shapes": True}}}
    )
    s.levels, s.limit, s.hold = torch.zeros(3, n, dtype=torch.long)
    s.origin = torch.zeros(n, 3)
    s.boxes = s._courses[s.layouts.rows]
    s.arrived, s.captured = torch.zeros(2, n, dtype=torch.bool)
    s.stats = torch.zeros(n, 4)
    s.experimental = s.risk = s.staged = True
    s.warmup = False
    s.placement = s.toy_audit = None
    s.signals = ToySignals(n, "cpu", {"strict_zero_collision": True})
    s.odom, s.camera, s.dr, s.clock = Mock(), Mock(), Mock(), Mock()
    s.robot_cfg = {"initial_phase": 0.0}
    return s


@pytest.mark.parametrize("pin", [-1, 8])
def test_mixed_layout_bank(pin):
    ids = torch.arange(15)
    bank = EpisodeLayouts(15, "cpu", "staged_curriculum", pin)
    rng = torch.Generator().manual_seed(55)
    bank.reset(ids, ids, rng)
    assert bank.variants[12:].tolist() == [-1] * 3
    assert not bank.shift[12:].any()
    before = bank.variants.clone()
    bank.reset(ids, ids, rng)
    if pin >= 0:
        assert (bank.variants[:12] == pin).all() and not bank.shift.any()
    else:
        assert (bank.variants[:12] != before[:12]).all()
        assert bank.shift[:12, 0].unique().numel() == 12


def test_mixed_reset_goal_dr_and_surviving_rows(terms):
    s = make(terms)
    ids = torch.arange(s.num_envs)
    robot = Mock()
    for key, width in (
        ("default_joint_pos", 14),
        ("default_joint_vel", 14),
        ("default_root_pose", 7),
        ("default_root_vel", 6),
    ):
        setattr(robot.data, key, SimpleNamespace(torch=torch.zeros(s.num_envs, width)))

    class Scene(dict):
        env_origins = torch.zeros(s.num_envs, 3)

    s.env.scene = Scene(robot=robot)
    s.auto_reset = False
    s.curriculum.mix_iteration = 900
    goals = s.sample(ids)  # command before event, levels still zero
    terms.reset(s.env, ids)
    walk, park, toy = s.levels == 12, (s.levels == 13) | (s.levels == 14), s.levels < 12
    assert walk.any() and park.any() and toy.any()
    torch.testing.assert_close(s.limit, s.budgets[s.levels])
    assert torch.all((s.boxes[..., 4] > 0).sum(1) == toy.long() * 8)
    assert torch.all((s.layouts.variants >= 0) == toy)
    assert not s.layouts.shift[~toy].any()
    for goal in [goals, s.sample(ids), s.sample(slice(None))]:
        x, y, yaw = goal.unbind(-1)
        assert ((x[walk] >= 0.65) & (x[walk] <= 1.05)).all()
        assert ((x[s.levels == 13] >= 0.85) & (x[s.levels == 13] <= 1.85)).all()
        assert (x[toy | (s.levels == 14)] == 3.27).all()
        torch.testing.assert_close(torch.atan2(y, x), yaw)
    phy = s.dr.reset.call_args.args[-1]
    vis = s.camera.reset.call_args.args[-1]
    assert phy.shape == (len(ids), 1) and vis.shape == ids.shape
    assert not phy[walk].any() and not vis[walk].any()
    assert (phy[toy] == 0.20).all() and (vis[toy] == 0.30).all()
    assert (phy[s.levels == 13] == 0.10).all() and (vis[s.levels == 13] == 0.15).all()
    tensors = (s.levels, s.limit, s.boxes, s.origin, s.layouts.rows, s.layouts.shift)
    before = [t.clone() for t in tensors]
    s.auto_reset = True
    s.curriculum.mix_iteration = 4100
    s.curriculum.level = 11
    changed = ids[::2]
    terms.reset(s.env, changed)
    assert (s.levels[changed] == 11).any()
    for was, now in zip(before, tensors, strict=True):
        torch.testing.assert_close(was[1::2], now[1::2])
    assert (s.limit[s.levels == 11] == 900).all()
    assert (s.boxes[s.levels == 11, :, 4] > 0).all()
    assert not make(terms, scene="toy_empty_walk").mixed


def test_mixed_counts_only_current_toy_episodes_and_latched_gain(terms):
    s = make(terms, 5)
    s.levels[:] = torch.tensor([12, 13, 0, 1, 0])
    ids = torch.arange(5)
    s.layouts.reset(ids, s.levels, s.rng)
    s.success = s.captured = s.settled = torch.ones(5, dtype=torch.bool)
    s.failed = ~s.success
    s.distance = s.heading = torch.zeros(5)
    s.pos = s.odom.pose = torch.zeros(5, 3)
    s.odom.corrector.episode_gain = torch.tensor([0.0, 0.0, 0.25, 0.5, 0.75])
    s.episode_length_buf = torch.full((5,), 100)
    s.signals.clean[:] = s.signals.reached[:] = True
    out = terms.records(s, ids[:4])
    assert [r["toy_count"] for r in out] == [0, 0, 4, 6]
    assert [r["odo_episode_gain"] for r in out] == [0.0, 0.0, 0.25, 0.5]
    assert "layout_variant" in out[2] and "layout_variant" not in out[1]
    assert s.curriculum.level == 0 and s.curriculum._window_total == 1
    terms.records(s, ids[4:])
    assert s.curriculum.level == 1 and s.curriculum._window_total == 0


def test_mixed_collision_cost_does_not_relax_success(terms, monkeypatch):
    from long_t1.isaac.mixed import collision_scale

    s = make(terms, 2)
    s.curriculum.mix_iteration = 900
    s.levels[:] = torch.tensor([0, 12])
    s._observe = dict
    s.toy_audit = Mock()
    s._obs = {"goal": torch.zeros(2, 5)}
    s.last_tick = 0
    s.distance = s.heading = s.speed = s.tilt = torch.zeros(2)
    s.pos = s.goals = torch.tensor([[3.27, 0.0, 0.0], [0.8, 0.0, 0.0]])
    s.hold_ticks = 100
    s.hold[:] = 99
    s.task = {"pos_tol_m": 0.14, "yaw_tol_rad": 0.1}
    s.force = s.slip = s.gap = torch.zeros(2, 4)
    s.angular = torch.zeros(2, 3)
    s.height = torch.ones(2)
    s.outside = s.moving = torch.zeros(2, dtype=torch.bool)
    s.others, s.base_link = [0], 0
    s.foot_pos = torch.zeros(2, 4, 3)
    s.active_boxes = s.boxes[:, :0]
    s._contact_sensor = Mock()
    net = torch.zeros(2, 1, 5, 3)
    net[:, :, 1, 2] = 10
    s._contact_sensor.data.net_normal_forces_w_history.torch = net
    s._contact_sensor.data.normal_force_matrix_w_history.torch = torch.zeros_like(
        net
    ).unsqueeze(3)
    s.episode_length_buf = s.env.episode_length_buf = torch.ones(2, dtype=torch.long)
    s.clock.step.return_value.stance = torch.zeros(2, 4)
    s.transition()
    assert s.signals.events.tolist() == [1, 0]
    assert s.success.tolist() == [False, True]
    assert s.failed.tolist() == [True, False]
    s._actions = s.prev = s.older = torch.zeros(2, 12)
    s.placement = SimpleNamespace(reward=torch.tensor([-0.01, -0.01]))
    monkeypatch.setattr(
        terms.rewards, "reward_rates", lambda **kw: (torch.zeros(2, 2), None)
    )
    monkeypatch.setattr(terms.rewards, "trot_rate", lambda *args: 0.0)
    monkeypatch.setattr(terms.rewards, "step_rate", lambda s: 0.0)
    rate = terms.rewards._rates(s.env)
    expected = (-s.signals.step_pen[0] * collision_scale(900) - 0.01) / s.env.step_dt
    torch.testing.assert_close(rate[0, 0], expected)
    assert rate[1, 0] == 0
