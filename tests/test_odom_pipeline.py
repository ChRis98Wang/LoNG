"""Offline integration of the sensor path, Manager reset order and frozen-policy runner."""

import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from long_t1.isaac import toy_train, train_odom
from long_t1.odom_runtime import SCHEMA, attach_odom
from long_t1.odom_supervision import OdomSupervisor, local_increment
from long_t1.odometry import LegOdometry
from long_t1.run import load_config, make_model


def _odom(n):
    return LegOdometry(n, torch.zeros(12), load_config()["camera"])


def _measurement(odom, ids=None):
    n = len(odom.pose)
    sensors = torch.zeros(n, 44)
    sensors[:, 5] = -1
    command = torch.tensor([[3.27, 0.0, 0.0]]).expand(n, 3)
    return odom.measure(sensors, torch.ones(n, 4), command, ids)


def test_previous_yaw_frame_gain_and_partial_reset():
    before = torch.tensor([[0.0, 0.0, math.pi - 0.01]])
    after = torch.tensor([[-1.0, 0.0, -math.pi + 0.01]])
    expected = torch.tensor([[math.cos(0.01), math.sin(0.01), 0.02]])
    torch.testing.assert_close(local_increment(before, after), expected)
    baseline, corrected = _odom(2), _odom(2)
    runtime = attach_odom(corrected, {"config": {}}, create=True)
    with torch.no_grad():
        # A known 1 cm local x correction at unit gain.
        runtime.model.head[-1].bias[0] = math.atanh(0.5)
    for odom in (baseline, corrected):
        _measurement(odom, torch.arange(2))
        odom.rpy[:, 2] = math.pi / 2
    torch.testing.assert_close(
        _measurement(baseline), _measurement(corrected), atol=0, rtol=0
    )
    runtime.gain = 0.5
    _measurement(corrected)
    torch.testing.assert_close(corrected.pose[:, :2], torch.tensor([[0.0, 0.005]] * 2))
    hidden = runtime.hidden.clone()
    pose = corrected.snapshot()
    ids = torch.tensor([1])
    corrected.reset(ids)
    _measurement(corrected, ids)
    assert (
        torch.equal(runtime.hidden[:, 0], hidden[:, 0])
        and not runtime.hidden[:, 1].any()
    )
    assert (
        torch.equal(corrected.snapshot()[0], pose[0])
        and not corrected.snapshot()[1].any()
    )


def _two_chunks(validation_step):
    n = 16
    odom = _odom(n)
    runtime = attach_odom(odom, {"config": {}}, create=True)
    trainer = OdomSupervisor(runtime)
    pos = torch.zeros(n, 3)
    yaw = torch.zeros(n)
    for tick in range(128):
        if tick in (0, 5, 64, 67):
            # A holdout lane resets at the rollout boundary. The other remains valid.
            ids = (
                torch.arange(n)
                if tick == 0
                else torch.tensor([14 if tick == 64 else 3])
            )
            odom.reset(ids)
            _measurement(odom, ids)
            pos[ids, 0] = 0
            trainer.observe(pos, yaw, ids)
        if tick % 64 == 0:
            trainer.begin()
        _measurement(odom)
        pos[:14, 0] += 0.001
        pos[14:, 0] += validation_step
        trainer.observe(pos, yaw, None)
        if tick == 63:
            assert trainer.update()["odo_buffer_steps"] == 64
            assert trainer.updates == 0
    return trainer.update(), trainer.checkpoint()


def test_holdout_and_reset_safe_across_64_plus_64():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(50)
        metrics, original = _two_chunks(0.001)
        other, changed = _two_chunks(0.005)
    assert metrics["odo_updates"] == 1 and metrics["odo_steps"] == 128
    assert metrics["odo_holdout_envs"] == 2
    assert metrics["odo_n_100"] == 29
    assert metrics["odo_n_50"] == 2 * (64 - 50 + 1) + 128 - 50 + 1
    assert metrics["odo_base_xy_100_m"] == pytest.approx(0.1, abs=1e-6)
    assert metrics["odo_gru_xy_100_m"] == metrics["odo_base_xy_100_m"]
    assert other["odo_base_xy_100_m"] == pytest.approx(0.5, abs=1e-6)
    assert metrics["odo_grad"] > 0 and metrics["odo_loss"] == other["odo_loss"]
    # Changing only the held-out labels must leave Adam moments and weights untouched.
    torch.testing.assert_close(original, changed, atol=0, rtol=0)


class _Manager:
    """Expose fixed proprioception and synthetic ground truth moving by 1 mm/tick."""

    def __init__(self, n):
        self.n = n
        self.task = SimpleNamespace(
            odom=_odom(n), camera=SimpleNamespace(), placement_trace=None
        )
        self.command_manager = SimpleNamespace(
            get_term=lambda _: SimpleNamespace(state=self.task)
        )
        self.pos = torch.zeros(n, 3)
        self.tick = 0

    def observation(self, ids=None):
        if ids is not None:
            self.task.odom.reset(ids)
            self.pos[ids] = 0
        proprio, goal, *_ = _measurement(self.task.odom, ids)
        self.task.odom_supervisor.observe(self.pos, torch.zeros(self.n), ids)
        return {
            "policy": {
                "proprio": proprio,
                "goal": goal,
                "phase": torch.tensor([[-1.0, 0.0] * 4]).expand(self.n, 8),
                "timing": torch.zeros(self.n, 2),
                "grid": torch.zeros(self.n, 2, 40, 30),
                "foothold_map": torch.zeros(self.n, 4, 25, 2),
                "odom_pose": self.task.odom.snapshot(),
            }
        }

    def reset(self):
        return self.observation(torch.arange(self.n)), {}

    def step(self, actions):
        assert not actions.requires_grad and torch.isfinite(actions).all()
        self.tick += 1
        self.pos[:, 0] += 0.001
        obs = self.observation()
        term = torch.zeros(self.n, dtype=torch.bool)
        trunc = torch.zeros_like(term)
        rows = []
        if self.tick % 100 in (19, 87):
            ended = 0 if self.tick % 100 == 19 else 1
            (term if ended == 0 else trunc)[ended] = True
            rows.append(
                {
                    "reason": "failure" if ended == 0 else "timeout",
                    "reached": False,
                    "settled": False,
                    "odom_error_m": 0.01,
                }
            )
            obs = self.observation(torch.tensor([ended]))
        return obs, None, term, trunc, {"episodes": rows}


def _checkpoint():
    config_path = Path(__file__).resolve().parents[1] / "configs" / "toy_isaac.yaml"
    cfg = toy_train.build_long_cfg_from_toy_yaml(toy_train.load_settings(config_path))
    toy_train.configure_placement(cfg, "clearance")
    toy_train.configure_control(cfg, "spatial")
    cfg["actor_schema"] = "t1-odo-z-v1"
    cfg["train"].update(hidden=32, steps=64, num_envs=512)
    actor = make_model(cfg, "cpu")
    return {
        "model": actor.state_dict(),
        "config": cfg,
        "iteration": 10264,
        "optimizer": {"moments": torch.tensor([1.0, 2.0])},
        "curriculum": {"level": 14},
    }


def _args(out, iters, ramp):
    return train_odom.parser().parse_args(
        [
            "--checkpoint",
            "unused.pt",
            "--out",
            str(out),
            "--device",
            "cpu",
            "--num-envs",
            "3",
            "--steps",
            "100",
            "--iterations",
            str(iters),
            "--ramp-iters",
            str(ramp),
        ]
    )


def _run(checkpoint, args):
    cfg = train_odom.settings(checkpoint, args)
    assert (
        cfg["toy"]["scene"]["name"] == "toy_empty_full"
        and cfg["train"]["num_envs"] == 3
    )
    actor = make_model(cfg, "cpu")
    actor.load_state_dict(checkpoint["model"])
    args.out.mkdir()
    env = _Manager(args.num_envs)
    train_odom.run(env, args, checkpoint, actor)
    assert not actor.training and all(
        p.grad is None and not p.requires_grad for p in actor.parameters()
    )
    torch.testing.assert_close(actor.state_dict(), checkpoint["model"], atol=0, rtol=0)
    saved = torch.load(args.out / "latest.pt", weights_only=True)
    metrics = [
        json.loads(line)
        for line in (args.out / "odometry.jsonl").read_text().splitlines()
    ]
    assert all(row["actor_frozen"] and row["failure_rate"] == 0.5 for row in metrics)
    assert all(
        row["episodes"] == 2 and row["actor_iteration"] == checkpoint["iteration"]
        for row in metrics
    )
    return saved, metrics


def test_frozen_spatial_and_optimizer_resume(tmp_path):
    checkpoint = _checkpoint()
    original = copy.deepcopy(checkpoint)
    shadow, metrics = _run(checkpoint, _args(tmp_path / "shadow", 1, 0))
    assert metrics[0]["odo_gain"] == 0.0 and metrics[0]["odo_updates"] == 1
    assert shadow["config"]["gru_odom"] == {
        "schema": SCHEMA,
        "gain": 0.0,
        "joint": False,
    }
    # Adam restores both the actual first-step moments and its step counter.
    runtime = attach_odom(_odom(3), shadow)
    trainer = OdomSupervisor(runtime, shadow["gru_odom"])
    torch.testing.assert_close(trainer.checkpoint(), shadow["gru_odom"], atol=0, rtol=0)
    assert any(v["exp_avg"].abs().sum() > 0 for v in trainer.optimizer.state.values())
    ramp, metrics = _run(shadow, _args(tmp_path / "ramp", 2, 2))
    assert [r["odo_gain"] for r in metrics] == [0.5, 1.0]
    assert (
        ramp["gru_odom"]["updates"] == 3 and ramp["config"]["gru_odom"]["gain"] == 1.0
    )
    assert all(s["step"] == 3 for s in ramp["gru_odom"]["optimizer"]["state"].values())
    assert checkpoint["config"] == original["config"]
    for saved in (checkpoint, shadow, ramp):
        cfg = saved["config"].copy()
        cfg.pop("gru_odom", None)
        assert cfg == original["config"]
        for key in ("iteration", "model", "optimizer", "curriculum"):
            torch.testing.assert_close(saved[key], original[key], atol=0, rtol=0)


def test_protect_config_and_ramp_preconditions(tmp_path):
    checkpoint = _checkpoint()
    args = _args(tmp_path, 1, 1)
    with pytest.raises(ValueError, match="shadow"):
        train_odom.settings(checkpoint, args)
    args.ramp_iters = 0
    args.steps = 64
    with pytest.raises(ValueError):
        train_odom.settings(checkpoint, args)
    with pytest.raises(ValueError):
        attach_odom(_odom(2), checkpoint, gain=1.0)
    with pytest.raises(ValueError):
        attach_odom(_odom(2), {"config": {}, "gru_odom": {}})
    with pytest.raises(ValueError):
        attach_odom(_odom(2), {"config": {}}, gain=1.5, create=True)
