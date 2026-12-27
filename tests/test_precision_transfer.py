"""Offline invariants for opt-in precision fine-tuning."""

import pytest
import torch

from long_t1.isaac.course_progress import precision_pass, transfer_to_toys
from long_t1.isaac.placement_tracking import LockedChoice, PlacementTracker
from scripts.audit_play_checkpoints import summary


def original():
    return {
        "iteration": 12176,
        "config": {
            "toy": {"scene": {"name": "curriculum"}, "curriculum": {"staged": True}},
            "foothold_control": "spatial",
            "placement": {"method": "clearance"},
        },
        "optimizer": object(),
        "model": object(),
        "gru_odom": {"updates": 150},
        "curriculum": {
            "level": 14,
            "stage_window_episodes": 512,
            "_window_total": 350,
            "_window_reached": 300,
            "_window_light_touch": 298,
            "_promote_streak": 1,
            "_demote_streak": 0,
            "min_window_episodes": 2048,
            "consecutive_promote": 2,
        },
    }


def test_transfer():
    ck = original()
    new = transfer_to_toys(ck, 0.20)
    for key in ("model", "optimizer", "gru_odom"):
        assert ck[key] is new[key]
    assert ck["curriculum"]["_window_total"] == 350 and ck["curriculum"]["level"] == 14
    assert "toy_transfer" not in ck["config"]
    assert new["config"]["toy"]["curriculum"]["strict_zero_collision"]
    assert summary(new)[3:8] == ("玩具 L0", 4, "开", "0/2048", "0/2")
    assert "精准达标" in summary(new)[8] and "20.0%" in summary(new)[8]
    with pytest.raises(ValueError):
        transfer_to_toys(new, 0.2)
    ck["config"]["foothold_control"] = "free"
    with pytest.raises(ValueError):
        transfer_to_toys(ck, 0.2)
    assert "rear_clean_min" not in transfer_to_toys(ck)["config"]["toy"]["curriculum"]


@pytest.mark.parametrize("threshold", [0, float("nan"), -0.1, 1.1])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        transfer_to_toys(original(), threshold)


def test_refusal_and_miss_penalty():
    yes = torch.ones((1, 4), dtype=torch.bool)
    feet = torch.zeros(1, 4, 3)
    target = feet[..., :2].clone()
    target[:, 2, 0] = 0.04
    accepted = yes.clone()
    accepted[:, 3] = False
    choice = LockedChoice(target, accepted, yes)
    costs = []
    for precision in (False, True):
        t = PlacementTracker(1, "cpu", precision=precision)
        for n in [10, 10, 0, 0, 0, 10, 10]:
            t.update(
                feet,
                torch.full((1, 4), float(n)),
                target,
                yes,
                torch.zeros(1, 4),
                yes[:, 0],
                choice=choice,
            )
        costs.append(t.reward.item())
        assert t.rear[0, 0] == 2 and t.rear[0, 1] == 1 and t.rear[0, -1] == 0
    assert costs[0] - costs[1] == pytest.approx(0.04)
    assert precision_pass(True, 5, 1, 0.2)
    assert not precision_pass(True, 6, 1, 0.2)
    assert not precision_pass(True, 0, 0, 0.2)
    assert not precision_pass(False, 5, 5, 0.2)


def test_supported_leg_ticks_counts_legs_not_pixels():
    from long_t1.isaac.course_progress import supported_leg_ticks

    maps = torch.zeros(2, 1, 4, 25, 2)
    maps[..., 0] = 0.12
    maps[:, 0, :2, 0, 1] = 0.4
    maps[1, 0, 3, :, 1] = 1
    torch.testing.assert_close(supported_leg_ticks(maps), torch.tensor([1.0, 0.25]))


def test_cli_transfer_with_real_actor_and_optimizer(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from pathlib import Path

    from long_t1.isaac import toy_train as train
    from long_t1.run import make_model

    args = ["--toy-transfer", "--rear-clean-min", "0.20", "--spatial-ttl-s", "8"]
    with pytest.raises(SystemExit):
        train.main(args)
    settings = train.load_settings(Path("configs/toy_isaac.yaml"))
    cfg = train.build_long_cfg_from_toy_yaml(settings)
    cfg["train"].update(device="cpu", num_envs=2)
    cfg["actor_schema"] = "t1-odo-z-v1"
    train.configure_placement(cfg, "clearance")
    train.configure_control(cfg, "spatial")
    actor = make_model(cfg, "cpu")
    optimizer = torch.optim.Adam(actor.parameters())
    ck = original()
    del ck["gru_odom"]
    ck.update(config=cfg, model=actor.state_dict(), optimizer=optimizer.state_dict())
    source = tmp_path / "latest.pt"
    torch.save(ck, source)
    args += ["--resume", str(source), "--iterations", "500", "--device", "cpu"]
    with pytest.raises(SystemExit):
        train.main([*args, "--out", str(tmp_path)])

    class Checked(Exception):
        pass

    @contextmanager
    def verify(cfg, seed):
        assert cfg["toy"]["curriculum"]["start_stage"] == "toys"
        assert cfg["toy"]["scene"]["name"] == "curriculum"
        assert cfg["toy"]["curriculum"]["rear_clean_min"] == 0.2
        assert cfg["train"]["iterations"] == 500
        assert cfg["spatial_ttl_s"] == 8
        assert cfg["toy_transfer"]["actor_iteration"] == 12176
        raise Checked
        yield

    monkeypatch.setattr(train.toy_register, "launch_toy", verify)
    with pytest.raises(Checked):
        train.main([*args, "--out", str(tmp_path / "pilot")])


def test_memory_ttl_propagates_to_sensor():
    from pathlib import Path

    from long_t1.isaac import toy_train
    from long_t1.isaac.course_progress import set_memory_ttl
    from long_t1.isaac.frames import HeadToF

    cfg = toy_train.build_long_cfg_from_toy_yaml(
        toy_train.load_settings(Path("configs/toy_isaac.yaml"))
    )
    with pytest.raises(ValueError):
        set_memory_ttl(cfg, 8.0)
    toy_train.configure_placement(cfg, "clearance")
    toy_train.configure_control(cfg, "spatial")
    assert HeadToF(cfg, 1, "cpu", False).memory.ttl_s == 6.0
    with pytest.raises(ValueError):
        set_memory_ttl(cfg, float("inf"))
    set_memory_ttl(cfg, 8)
    assert HeadToF(cfg, 1, "cpu", False).memory.ttl_s == 8
