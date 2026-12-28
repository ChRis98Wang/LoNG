"""V19 launch contracts, empirical supervision, and full PPO replay."""

import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from long_t1.isaac import toy_train
from long_t1.isaac.mixed import WALK
from long_t1.leg_field import geometric_reference
from long_t1.play_scores import act_with_scores
from long_t1.ppo import update
from long_t1.run import make_model
from long_t1.train import collect


def settings(trial):
    yaml = Path(__file__).resolve().parents[1] / "configs/toy_isaac.yaml"
    cfg = toy_train.build_long_cfg_from_toy_yaml(toy_train.load_settings(yaml))
    toy_train.configure_placement(cfg, "clearance")
    toy_train.configure_control(cfg, "locked" if trial == "precision" else "spatial")
    cfg.update(leg_trial=trial, leg_schema="leg19-v1", actor_schema="t1-odo-z-v1")
    cfg["camera"]["max_depth"] = 6.0
    cfg["train"].update(hidden=32, device="cpu", num_envs=2, epochs=2, minibatches=2)
    return cfg


@pytest.mark.parametrize("trial", ["precision", "geometry", "field"])
def test_launch(monkeypatch, tmp_path, trial):
    cfg = {}

    class Captured(Exception):
        pass

    def intercept(source, device):
        cfg.update(source)
        raise Captured

    monkeypatch.setattr(toy_train, "make_model", intercept)
    args = [
        "--leg-trial",
        trial,
        "--out",
        str(tmp_path),
        "--device",
        "cpu",
        "--num-envs",
        "16",
    ]
    with pytest.raises(Captured):
        toy_train.main(args)
    assert cfg["leg_trial"] == trial and cfg["leg_schema"] == "leg19-v1"
    assert cfg["train"]["steps"] == 64
    assert cfg["gru_odom"]["joint"] and cfg["gru_odom"]["gain"] == 0
    if trial == "precision":
        assert cfg["toy"]["scene"]["name"] == "toy_empty_full"
        assert cfg["foothold_control"] == "locked"
    else:
        assert cfg["toy"]["curriculum"]["profile"] == "mixed14"
        assert cfg["toy"]["curriculum"]["start_stage"] == "toys"
        assert cfg["toy"]["scene"]["random_shapes"]
        assert cfg["foothold_control"] == "spatial"
    with pytest.raises(SystemExit):
        toy_train.main(args + ["--resume", "old.pt"])


class TwoLanes:
    def __init__(self):
        self.tick = 0
        self.placement_trace = SimpleNamespace(
            record_outcomes=True, propose_lock=lambda *args: None
        )

    def observation(self):
        p = 0.54 + self.tick * 0.05
        obs = {
            "proprio": torch.zeros(2, 47),
            "goal": torch.zeros(2, 5),
            "timing": torch.zeros(2, 2),
            "grid": torch.zeros(2, 2, 40, 30),
            "phase": torch.tensor(
                [[math.sin(p * math.tau), math.cos(p * math.tau)] * 4]
            ).repeat(2, 1),
            "odom_pose": torch.zeros(2, 3),
            "foothold_map": torch.zeros(2, 4, 25, 2),
            "terrain": torch.zeros(2, 1, 40, 30),
            "contact": torch.ones(2, 4),
            "wide": torch.zeros(2, 1, 32, 32),
            "remaining": torch.ones(2, 1),
            "feet": torch.zeros(2, 4, 36),
            "placement_labels": torch.zeros(2, 4, 25, 3),
        }
        obs["goal"][:, 2] = math.log1p(1.0)
        obs["proprio"][:, 8] = -1
        obs["foothold_map"][..., 1] = 1
        obs["placement_labels"][..., 1] = 0.05
        return obs

    def step(self, action):
        events = torch.zeros(2, 4, 4, dtype=torch.bool)
        if self.tick in (1, 4, 5):
            events[:, :, {1: 0, 4: 1, 5: 2}[self.tick]] = True
        events[:, 2, 3] = self.tick == 3
        self.placement_trace.leg_events = events
        self.tick += 1
        done = torch.zeros(2, dtype=torch.bool)
        return self.observation(), torch.randn(2, 2), done, done, []


@pytest.mark.parametrize("known", [True, False])
@pytest.mark.parametrize("precision", [False, True])
def test_executed_only_ppo(known, precision):
    torch.manual_seed(71)
    cfg = settings("field")
    if precision:
        cfg.update(precision_stage="field", precision_schema="precision20-v1")
    m = make_model(cfg, "cpu")
    h = m.placement
    with torch.no_grad():
        h.predict.bias.fill_(3)
        h.path.bias.fill_(-5 if known else 5)
        h.event.weight.zero_()
    env, snap = TwoLanes(), {}
    args, *_ = collect(
        env,
        m,
        m.initial_state(2),
        env.observation(),
        8,
        "cpu",
        policy_snapshot=snap,
        scene_levels=torch.tensor([0, WALK]),
    )
    assert (args[0]["_leg_targets"][:, 1] == -1).all()
    opt = torch.optim.Adam(m.parameters(), lr=2e-5)
    metrics = update(m, opt, *args, **snap, cfg=toy_train.build_ppo_config(cfg))
    assert metrics["first_kl"] < 1e-5
    assert metrics["optimizer_steps"] == 4
    assert metrics["leg_attempts"] == 4
    assert metrics["leg_accepted"] == (4 if known else 0)
    assert metrics["leg_accept_rate"] == float(known)
    if known:
        assert metrics["leg_supervised"] == h.support.sum() == 4
        assert metrics["leg_positive"] == 1
        assert metrics["leg_event_brier"] == pytest.approx(0.25)
        assert metrics["leg_predicted"] == pytest.approx(0.5)
        assert metrics["leg_positive_rate"] == pytest.approx(0.25)
        assert metrics["leg_event_loss"] > 0
        assert torch.equal(h.event.bias.reshape(4, 25) != 0, h.support != 0)
        assert h.event.bias.view(4, 25)[2].max() > 0
    else:
        assert metrics["leg_supervised"] == h.support.sum() == 0
        assert "leg_event_brier" not in metrics and "leg_event_loss" not in metrics
        assert (h.event.bias == 0).all()


@torch.no_grad()
def test_observed_risk_reranks_only_geometrically_feasible_offsets():
    h = make_model(settings("field"), "cpu").placement
    raw = torch.zeros(1, 4, 75)
    raw[..., :25] = 1
    raw[..., 25:50] = -5
    raw[..., 50:] = -5
    raw[..., 62] = 5
    assert (h.select(raw)[2] == 12).all()
    h.support.fill_(500)
    assert (h.select(raw)[2] != 12).all()
    raw[..., 25:50] = 5
    assert (h.select(raw)[1] == 0).all()
    labels = torch.zeros(2, 4, 25, 3)
    labels[..., 1] = 0.07
    labels[..., 12, 2] = 1
    assert (geometric_reference(h.grid, labels)[0] != 12).all()


@pytest.mark.parametrize("trial", ["precision", "geometry", "field"])
@torch.no_grad()
def test_play_and_privilege_isolation(trial):
    m = make_model(settings(trial), "cpu").eval()
    o = {k: v[:1] for k, v in TwoLanes().observation().items()}
    if trial == "precision":
        o.pop("foothold_map")
        o["step_request"] = torch.tensor([[[18.0, 1.0]] * 4])
    s = m.initial_actor_state(1)
    mean, state, kind, scores, _ = act_with_scores(m, o, s)
    o["placement_labels"].fill_(float("nan"))
    action, recurrent = m.act(o, s)
    torch.testing.assert_close(mean, action)
    torch.testing.assert_close(state, recurrent)
    if trial == "precision":
        assert scores is None and (state[-1, 0, :20].view(4, 5)[:, 1] == 18).all()
    else:
        assert scores.shape == (4, 25)
        assert kind == ("probability" if trial == "field" else "clearance")
