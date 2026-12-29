"""No deployment path, altered rollout probability, or nonzero teacher tail."""

from itertools import pairwise

import pytest
import torch
from test_clock_gait import GaitLanes, config

from long_t1 import clock_ik
from long_t1.ik_guidance import ik_schedule, imitation_loss, prepare, weight_at
from long_t1.isaac import precision_train as cli
from long_t1.isaac.toy_train import build_ppo_config
from long_t1.ppo import update
from long_t1.run import make_model
from long_t1.train import collect


def test_exact_end_and_early_full():
    plan = ik_schedule()
    values = [
        weight_at(plan, i, "walk" if i <= 240 else "brake") for i in range(1, 603)
    ]
    assert values[:100] == [0.5] * 100
    assert all(a > b for a, b in pairwise(values[99:600]))
    assert values[349] == pytest.approx(0.25)
    assert values[599:] == [0.0] * 3
    assert weight_at(plan, 18, "full") == 0.0
    assert weight_at(plan, 50000, "brake") == 0.0
    assert [weight_at(ik_schedule(smoke=True), i, "walk") for i in (1, 2, 3)] == [
        0.5,
        0.25,
        0.0,
    ]


def test_leg_mask_stops_invalid_gradients():
    mean = torch.ones(2, 12, requires_grad=True)
    ref = torch.zeros_like(mean, requires_grad=True)
    mask = torch.tensor([[True, False, True, True], [False] * 4])
    loss = imitation_loss(mean, ref, mask)
    loss.backward()
    assert ref.grad is None and torch.isfinite(loss)
    assert torch.equal(mean.grad.view(2, 4, 3).abs().sum(-1).gt(0), mask)
    assert imitation_loss(mean, ref, torch.zeros_like(mask)).item() == 0.0


def test_clock_ik_only_applies_to_park(capsys):
    base = ["--root", "unused", "--clock-ik"]
    for extra in ([], ["--stage", "place", "--clock-gait"]):
        with pytest.raises(SystemExit):
            cli.parse(base + extra)
    cfg = cli.settings(cli.parse(base + ["--clock-gait"]))
    assert cfg["clock_ik"] == ik_schedule()
    assert cfg["park_practice"] == config()["park_practice"]
    assert "clock_ik" not in config()
    cli.main(
        base + ["--clock-gait", "--through", "field", "--gpus", "1,3", "--dry-run"]
    )
    commands = capsys.readouterr().out.splitlines()
    assert len(commands) == 6 and all("--clock-gait" in line for line in commands)
    assert ["--clock-ik" in line for line in commands] == [True] + [False] * 5


def test_active_or_unknown_teacher_cannot_transfer(monkeypatch):
    import test_precision_course20 as fixture

    monkeypatch.setattr(fixture, "settings", config)
    parent = fixture.parent_for("park")
    parent["config"]["clock_ik"] = ik_schedule()
    cfg = config("place")
    model = make_model(cfg, "cpu")
    with pytest.raises(ValueError, match="clock IK is off"):
        cli.transfer(cfg, model, parent)
    parent["config"]["clock_ik_weight"] = 1e-10
    with pytest.raises(ValueError, match="clock IK is off"):
        cli.transfer(cfg, model, parent)
    parent["config"]["clock_ik_weight"] = 0.0
    cli.transfer(cfg, model, parent)
    assert "clock_ik" not in cfg


def test_rollout_actions_unchanged_and_off_update_bitwise_identical(monkeypatch):
    def run(ik=None):
        torch.manual_seed(7)
        cfg = config()
        if ik is not None:
            cfg["clock_ik"] = ik_schedule()
        model = make_model(cfg, "cpu")
        env, snap = GaitLanes(), {}
        args, *_ = collect(
            env,
            model,
            model.initial_state(2),
            env.observation(),
            8,
            "cpu",
            policy_snapshot=snap,
        )
        if ik is not None:
            labels = prepare(model, args[0], weight_at(cfg["clock_ik"], ik, "brake"))
            if labels is not None:
                assert not labels[1].requires_grad and labels[1].abs().sum() > 0
                snap["clock_ik"] = labels
        metrics = update(
            model,
            torch.optim.SGD(model.parameters(), lr=0.01),
            *args,
            **snap,
            cfg=build_ppo_config(cfg),
        )
        return model.state_dict(), metrics, args[2], args[3]

    plain, baseline, actions, logp = run()
    active, metrics, guided_actions, guided_logp = run(1)
    assert torch.equal(guided_actions, actions) and torch.equal(guided_logp, logp)
    assert metrics["clock_ik_loss"] > 0 and 0 < metrics["clock_ik_valid_fraction"] <= 1
    assert metrics["loss"] == pytest.approx(
        baseline["loss"] + 0.5 * metrics["clock_ik_loss"]
    )
    assert not torch.equal(
        plain["policy_head.0.weight"], active["policy_head.0.weight"]
    )

    def forbidden(*args):
        pytest.fail("IK was evaluated after cutoff")

    monkeypatch.setattr(clock_ik, "ik_targets", forbidden)
    off, tail, _, _ = run(600)
    assert not any(k.startswith("clock_ik") for k in tail)
    assert baseline["loss"] == tail["loss"]
    assert plain.keys() == off.keys()
    for key in plain:
        assert torch.equal(plain[key], off[key]), key
