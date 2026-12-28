"""Exercise the actual frozen policies, supervision, transitions and early exits."""

from copy import deepcopy

import pytest
import torch
from test_actor_head import Impacts
from test_precision_course20 import parent_for, settings
from test_warmup_gate import good_stats

from long_t1.isaac import precision_train as cli
from long_t1.isaac import precision_warmup as warm
from long_t1.isaac.precision_control import StepRequests
from long_t1.isaac.warmup_gate import Gate, verified
from long_t1.run import make_model


def setup_pair(stage):
    parent = parent_for("place" if stage == "geometry" else "memory")
    controller = make_model(parent["config"], "cpu").eval().requires_grad_(False)
    controller.load_state_dict(parent["model"])
    if stage == "predict":
        controller.placement.predict.bias.fill_(3)
        controller.placement.path.bias.fill_(-4)
        parent["model"] = controller.state_dict()
    config = settings(stage)
    config["train"].update(device="cpu", num_envs=2, minibatches=1)
    model = make_model(config, "cpu")
    cli.transfer(config, model, parent)
    return config, controller, model


def clone_state(model):
    return {k: v.clone() for k, v in model.state_dict().items()}


def changed(model, before):
    return {k for k, v in model.state_dict().items() if not torch.equal(v, before[k])}


@pytest.mark.parametrize("stage", ["geometry", "predict"])
def test_frozen_rollout_provenance_updates_only_training_lanes(stage):
    torch.manual_seed(53)
    cfg, controller, model = setup_pair(stage)
    frozen = clone_state(controller)
    env = Impacts()
    requests = StepRequests(2, "cpu", 1) if stage == "geometry" else None
    data, *_ = warm.rollout(
        env,
        controller,
        env.observation(),
        controller.initial_actor_state(2),
        requests,
        8,
    )
    assert not any(x.requires_grad for x in data.values())
    before = clone_state(model)
    fit = warm.Supervision(cfg, model)
    # Poison only the held-out labels with other valid outcomes. This must
    # change the metrics, but never gradients, support or parameters.
    revised = deepcopy(data)
    if stage == "geometry":
        revised["geometry"][:, 0, ..., 1] = -0.01
        revised["geometry"][:, 0, ..., 2] = 1
    else:
        assert (data["event"][:, 1] >= 0).sum() == 4
        assert (data["lead"][:, 1] == 1).sum() == 1
        for k in ("event", "lead"):
            valid = revised[k][:, 0] >= 0
            revised[k][:, 0][valid] = 0
    copy = deepcopy(model)
    other = warm.Supervision(cfg, copy)
    torch.manual_seed(17)
    row = fit.update(data, 1)
    torch.manual_seed(17)
    row2 = other.update(revised, 1)
    assert not changed(controller, frozen)
    assert not changed(copy, model.state_dict())
    assert row != row2 and row["warmup_holdout_envs"] == 1
    diff = changed(model, before)
    assert diff and all(n.startswith("placement.") for n in diff)
    if stage == "geometry":
        assert {
            "placement.path.weight",
            "placement.predict.weight",
            "placement.local.2.weight",
        } <= diff
        assert row2["warmup_geometry_positive"] > row["warmup_geometry_positive"]
    else:
        assert int(model.placement.support.sum()) == 4
        assert {
            "placement.event.weight",
            "placement.context.weight",
            "placement.lead.weight",
        } <= diff
        assert all(
            n.startswith(
                (
                    "placement.event",
                    "placement.context",
                    "placement.lead",
                    "placement.support",
                )
            )
            for n in diff
        )


def test_predict_adam_skips_empty_minibatches_per_unqualified_head():
    cfg, controller, model = setup_pair("predict")
    env = Impacts()
    data, *_ = warm.rollout(
        env, controller, env.observation(), controller.initial_actor_state(2), None, 8
    )
    fit = warm.Supervision(cfg, model)
    fit.update(data, 1)  # Populate both heads' Adam moments before masking labels.
    fit.batches = 8  # One tick per batch, independent of the random permutation.
    for iteration, empty in enumerate(
        ((), ("event",), ("lead",), ("event", "lead")), 2
    ):
        batch = {**data, **{k: torch.full_like(data[k], -1) for k in empty}}
        before = clone_state(model)
        steps = {p: int(state["step"]) for p, state in fit.optimizer.state.items()}
        row = fit.update(batch, iteration)
        diff = changed(model, before)
        for kind, params in fit.groups.items():
            valid = (batch[kind][:, fit.train] >= 0).any(dim=(1, 2))
            assert row[f"warmup_{kind}_optimizer_steps"] == int(valid.sum())
            assert not fit.gates[kind].passed
            assert (f"placement.{kind}.weight" in diff) == bool(valid.any())
            for p in params:
                assert int(fit.optimizer.state[p]["step"]) - steps[p] == int(
                    valid.sum()
                )
        if "event" in empty:
            assert not any(
                k.startswith(("placement.context", "placement.support")) for k in diff
            )


def test_predict_independent_latch_stops_updates_and_counts():
    cfg, controller, model = setup_pair("predict")
    env = Impacts()
    data, *_ = warm.rollout(
        env, controller, env.observation(), controller.initial_actor_state(2), None, 8
    )
    fit = warm.Supervision(cfg, model)
    fit.update(data, 1)
    gate = Gate("event")
    good = good_stats("event")
    for i in range(1, 176):
        gate.update(good, i)
    assert verified("event", gate.snapshot())
    fit.gates["event"] = gate
    before = clone_state(model)
    metrics = fit.update(data, 176)
    assert metrics["warmup_event_passed"] == 1 and not fit.passed
    assert changed(model, before) == {"placement.lead.weight", "placement.lead.bias"}
    assert "warmup_event_loss" not in metrics


def test_predict_no_executed_routes_no_support_or_event_pass():
    cfg, controller, model = setup_pair("predict")
    controller.placement.path.bias.fill_(20)
    env = Impacts()
    data, *_ = warm.rollout(
        env, controller, env.observation(), controller.initial_actor_state(2), None, 8
    )
    fit = warm.Supervision(cfg, model)
    stats = fit.update(data, 150)
    assert stats["warmup_event_train_count"] == 0
    assert fit.gates["event"].updates == 0 and not fit.passed
    assert "warmup_event_brier" not in stats
    assert model.placement.support.sum() == 0


@pytest.mark.parametrize("kind", ["geometry", "event", "lead"])
def test_six_cards_recheck_every_gate_including_first_window(kind):
    parent = parent_for("predict")
    cfg = settings("field")
    gate = parent["config"]["warmup_gates"][kind]
    gate["consecutive"][0]["positive"] = 0
    with pytest.raises(ValueError, match=kind):
        cli.transfer(cfg, make_model(cfg, "cpu"), parent)


@pytest.mark.parametrize("stage,wrong", [("memory", "place"), ("field", "memory")])
def test_cannot_skip_warmups(stage, wrong):
    cfg = settings(stage)
    with pytest.raises(ValueError, match="compatible"):
        cli.transfer(cfg, make_model(cfg, "cpu"), parent_for(wrong))


def test_field_gain_replay_and_ranking():
    parent = parent_for("predict")
    cfg = settings("field")
    m = make_model(cfg, "cpu")
    cli.transfer(cfg, m, parent)
    h = m.placement
    assert h.field_gain == 0 and cfg["field_ramp"] == 200
    raw = torch.zeros(2, 4, 75)
    raw[..., :25] = 1
    raw[..., 25:] = -5
    raw[..., 62] = 5
    assert h.select(raw)[2].eq(12).all()
    y = torch.randn(1, 2, 32)
    context = torch.randn(1, 2, 72)
    with torch.no_grad():
        m.policy_head[0].weight[:, 52:].normal_(std=0.08)
        for gain in (0, 0.5, 1):
            h.field_gain = gain
            expected = torch.cat((y, context[..., :20], context[..., 20:] * gain), -1)
            torch.testing.assert_close(
                m._foot_mean(y, context), m.policy_head(expected)
            )
        assert h.select(raw)[2].ne(12).all()


def test_budget_and_smoke_are_separate_from_ppo():
    for stage, limit in [("geometry", 500), ("predict", 1000)]:
        flags = ["--root", "unused", "--stage", stage, "--iterations", "2"]
        cfg = cli.settings(cli.parse(flags))
        assert cfg["train"]["iterations"] == limit
        assert (
            cfg["toy"]["scene"]["name"] == "toy_l0_4" and not cfg["gru_odom"]["joint"]
        )
        assert cfg["isaac"]["layout_seed"] != 2026
        assert cli.settings(cli.parse(flags + ["--smoke"]))["train"]["iterations"] == 2
        with pytest.raises(SystemExit):
            cli.parse(flags + [f"--{stage}-limit", "0"])


@pytest.mark.parametrize("ready", [False, True])
def test_budget_exhaustion_cannot_publish_a_passed_file(tmp_path, monkeypatch, ready):
    import json
    from types import SimpleNamespace

    cfg, controller, model = setup_pair("geometry")
    limit = 126 if ready else 2
    cfg["train"].update(steps=8, iterations=limit)
    cfg["warmup_limit"] = limit
    env = Impacts()
    task = SimpleNamespace(
        scene_name="toy_l0_4",
        mixed=False,
        layouts=SimpleNamespace(holdout=warm.warmup_holdout(2, "cpu")),
        camera=SimpleNamespace(),
        odom=None,
    )
    env.env = SimpleNamespace(
        command_manager=SimpleNamespace(get_term=lambda _: SimpleNamespace(state=task))
    )
    env.reset = env.observation
    env.curriculum = None
    monkeypatch.setattr(warm, "record_run", lambda *a, **kw: None)
    monkeypatch.setattr(
        warm,
        "attach_odom",
        lambda *a: SimpleNamespace(model=torch.nn.Identity(), gain=0.25),
    )

    def record_save(path, config, iteration, *args, **kwargs):
        path.write_text(json.dumps({"config": config, "iteration": iteration}))

    monkeypatch.setattr(warm, "save", record_save)
    if ready:
        good = good_stats("geometry")
        monkeypatch.setattr(warm, "geometry_stats", lambda *args: good)
        warm.warmup(env, cfg, model, controller, tmp_path, {"updates": 4})
    else:
        with pytest.raises(SystemExit, match="exhausted"):
            warm.warmup(env, cfg, model, controller, tmp_path, {"updates": 4})
    rows = [
        json.loads(s) for s in (tmp_path / "metrics.jsonl").read_text().splitlines()
    ]
    assert len(rows) == (125 if ready else 2)
    assert rows[-1]["warmup_status"] == ("passed" if ready else "exhausted")
    assert (tmp_path / "passed.pt").exists() == ready
    assert (tmp_path / "latest.pt").exists()
