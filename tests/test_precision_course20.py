"""V20 gate denominators, fresh transfer and head isolation."""

from copy import deepcopy

import pytest
import torch

from long_t1.isaac import precision_train as cli
from long_t1.isaac.precision_course import STAGES, WINDOW, Readiness
from long_t1.run import make_model


def settings(stage):
    cfg = cli.settings(cli.parse(["--root", "unused", "--stage", stage]))
    cfg["train"]["hidden"] = 32
    return cfg


def episode(toys=False, **kw):
    return dict(
        {
            "scene": "toy_l0_4" if toys else "toy_empty_full",
            "stage": "toys" if toys else "full",
            "toy_count": 4 if toys else 0,
            "goal_x_m": 3.27,
            "settled": True,
            "reason": "success",
            "zero_collision": True,
            "placement_moving_touchdowns": 20,
            "selected_tracked": 18,
            "selected_hits_2cm": 15,
            "rear_moving_touchdowns": 10,
            "rear_selected_clean_hits_2cm": 6,
        },
        **kw,
    )


def stats(**kw):
    return dict(
        {
            "odo_n_100": 5000,
            "odo_base_xy_100_m": 0.045,
            "odo_gru_xy_100_m": 0.015,
            "precision_toy_frames": 256,
            "rear_evidence_fraction": 0.75,
            "leg_positive": 40,
            "leg_supervised": 80,
        },
        **kw,
    )


def test_park_uses_complete_independent_long_goal_windows():
    gate = Readiness("park")
    assert not gate.update([episode(goal_x_m=1.84)] * WINDOW, {})
    assert not gate.last
    assert not gate.update([episode()] * (WINDOW - 1), {})
    assert not gate.streak
    assert not gate.update([episode()], {})
    assert gate.streak == 1
    assert not gate.update([episode(settled=False)] * WINDOW, {})
    assert not gate.streak
    assert not gate.update([episode()] * WINDOW, {})
    assert gate.update([episode()] * WINDOW, {})
    assert not gate.update([episode()] * WINDOW, {})


def test_place_requires_real_coverage_rear_and_holdout_evidence():
    gate = Readiness("place")
    for kwargs in (
        {"selected_tracked": 16},
        {"selected_hits_2cm": 12},
        {"rear_selected_clean_hits_2cm": 5},
        {"settled": False},
    ):
        assert not gate.update([episode(**kwargs)] * WINDOW, stats())
        assert not gate.streak
    assert not gate.update([episode()] * WINDOW, {})
    assert not gate.streak
    assert not gate.update([episode()] * WINDOW, stats(odo_gru_xy_100_m=0.05))
    assert not gate.streak
    gate.update([episode()] * 256, stats(odo_n_100=100))
    log = stats()
    assert not gate.update([episode(selected_hits_2cm=14)] * 256, log)
    assert log["precision_gate_hit"] == pytest.approx(29 / 36)
    assert log["precision_gate_coverage"] == 0.9
    assert log["precision_gate_rear"] == 0.6
    assert gate.update([episode()] * WINDOW, stats())


def test_field_cannot_pass_on_empty_or_one_class():
    gate = Readiness("field")
    assert not gate.update([episode()] * WINDOW, {})
    assert not gate.last
    rows = [episode(toys=True)] * WINDOW
    for kwargs in (
        {"leg_positive": 0},
        {"leg_supervised": 40},
        {"rear_evidence_fraction": 0.05},
    ):
        assert not gate.update(rows, stats(**kwargs))
        assert not gate.streak
    assert not gate.update(rows, stats())
    assert gate.update(rows, stats())


def parent_for(stage):
    from test_warmup_gate import good_stats

    from long_t1.isaac.warmup_gate import MIN_UPDATES, Gate
    from long_t1.isaac.warmup_gate import WINDOW as GATE_WINDOW

    cfg = settings(stage)
    it = 200
    if stage not in cli.WARMUPS:
        gate = Readiness(stage)
        for _ in range(2):
            gate.update([episode(stage in ("memory", "field"))] * WINDOW, stats())
        cfg["precision_gate"] = gate.snapshot()
    else:
        cfg["warmup_iteration"] = it
    if stage in ("geometry", "memory", "predict"):
        cfg["warmup_gates"] = {}
        for kind in (
            ("geometry", "event", "lead") if stage == "predict" else ("geometry",)
        ):
            gate = Gate(kind)
            values = good_stats(kind)
            for i in range(MIN_UPDATES[kind] + GATE_WINDOW):
                gate.update(values, i + 1)
            cfg["warmup_gates"][kind] = gate.snapshot()
    model = make_model(cfg, "cpu")
    if stage == "predict":
        model.placement.support.fill_(66)
        with torch.no_grad():
            model.placement.lead.bias.fill_(-4)
    return {
        "config": cfg,
        "model": model.state_dict(),
        "iteration": it,
        "gru_odom": {"model": {"a": torch.zeros(1)}, "updates": 10},
    }


@pytest.mark.parametrize("stage", cli.STAGES[1:])
def test_strict_parent_preserves_all_existing_weights(stage):
    cfg = settings(stage)
    previous = cli.STAGES[cli.STAGES.index(stage) - 1]
    parent = parent_for(previous)
    model = make_model(cfg, "cpu")
    assert cli.transfer(cfg, model, parent) is parent["gru_odom"]
    assert model.placement.precision_stage == cli.WARMUPS.get(stage, stage)
    for name, value in parent["model"].items():
        actual = model.state_dict()[name]
        if name == "policy_head.0.weight":
            assert not actual[:, value.size(1) :].count_nonzero()
            actual = actual[:, : value.size(1)]
        torch.testing.assert_close(actual, value)
    if stage == "geometry":
        assert not model.placement.path.weight.count_nonzero()
        assert not model.placement.local[-1].weight.count_nonzero()
    if stage == "predict":
        assert not model.placement.support.count_nonzero()
        assert not model.placement.event.weight.count_nonzero()
    bad = deepcopy(parent)
    bad["model"].pop("log_std")
    with pytest.raises(ValueError, match="state change"):
        cli.transfer(cfg, model, bad)
    if previous in cli.WARMUPS:
        parent["config"]["warmup_gates"]["geometry"]["windows"] = 1
    else:
        parent["config"]["precision_gate"]["windows"] = 1
    with pytest.raises(ValueError, match="readiness|held-out"):
        cli.transfer(cfg, model, parent)


def test_no_smoke_transfer_or_skipping_or_overwrite(tmp_path):
    gate = Readiness("park", smoke=True)
    for _ in range(3):
        assert not gate.update([episode()] * WINDOW, {})
    assert not gate.snapshot()["passed"]
    cfg = settings("place")
    m = make_model(cfg, "cpu")
    src = parent_for("park")
    src["config"]["precision_smoke"] = True
    with pytest.raises(ValueError, match="compatible"):
        cli.transfer(cfg, m, src)
    with pytest.raises(ValueError, match="compatible"):
        cli.transfer(cfg, m, parent_for("memory"))
    with pytest.raises(SystemExit):
        cli.parse(["--root", "unused", "--source", "v19.pt"])
    (tmp_path / "park").mkdir()
    (tmp_path / "park" / "latest.pt").touch()
    with pytest.raises(FileExistsError):
        cli.main(["--root", str(tmp_path)])


def test_launcher_stops_at_first_unmet_gate(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cli.subprocess, "run", lambda cmd, check: calls.append(cmd))
    with pytest.raises(SystemExit, match="did not pass"):
        cli.main(["--root", str(tmp_path), "--through", "field"])
    assert len(calls) == 1
    assert "park" in calls[0] and "--source" not in calls[0]


@pytest.mark.parametrize("stage", STAGES)
def test_schedule(stage):
    cfg = settings(stage)
    spatial = stage in ("memory", "field")
    assert cfg["gru_odom"]["schema"] == "fmn-lt-gru-v1"
    assert cfg["gru_odom"]["gain"] == (1 if spatial else 0)
    assert cfg.get("park_reward") == ("park-v2" if stage == "park" else None)
    assert cfg["toy"]["scene"]["name"] == (
        "curriculum" if spatial else "toy_empty_full"
    )
    assert cfg["toy"]["scene"]["random_shapes"]
    assert cfg["train"]["num_envs"] == (544 if spatial else 608)
    assert cfg["isaac"]["camera_name"] == "tof_main"
    assert (cfg["camera"]["width"], cfg["camera"]["height"]) == (288, 190)


def test_only_active_heads_are_built():
    park, place, memory, field = [
        make_model(settings(stage), "cpu").placement for stage in STAGES
    ]
    assert not list(park.parameters())
    assert not list(place.parameters())
    assert memory.event is None
    assert field.event is not None


def test_physical_dwell_after_brush_is_distinct_from_success():
    gate = Readiness("memory")
    good = [episode(toys=True)] * (WINDOW // 2)
    disqualified = [episode(toys=True, reason="failure", zero_collision=False)] * (
        WINDOW // 2
    )
    log = stats()
    gate.update(good + disqualified, log)
    assert log["precision_gate_settle"] == 1.0
    assert log["precision_gate_clean"] == 0.5


def test_old_control_or_missing_actor_metadata_is_rejected():
    def legacy_parent(stage):
        parent = parent_for(stage)
        for key in ("actor_variant", "actor_control", "actor_condition_width"):
            parent["config"].pop(key)
        parent["model"] = make_model(parent["config"], "cpu").state_dict()
        return parent

    for stage, old in (("place", "park"), ("geometry", "place"), ("predict", "memory")):
        cfg = settings(stage)
        with pytest.raises(ValueError, match="direct target"):
            cli.transfer(cfg, make_model(cfg, "cpu"), legacy_parent(old))


def test_field_variants_start_from_identical_memory_outputs():
    parent = parent_for("predict")
    y = torch.randn(2, 32)
    previous = make_model(parent["config"], "cpu")
    previous.load_state_dict(parent["model"])
    for v in cli.VARIANTS:
        cfg = cli.settings(
            cli.parse(["--root", "unused", "--stage", "field", "--variant", v])
        )
        cfg["train"]["hidden"] = 32
        model = make_model(cfg, "cpu")
        cli.transfer(cfg, model, parent)
        x = torch.cat((y, torch.randn(2, cfg["actor_condition_width"])), -1)
        torch.testing.assert_close(
            model.policy_head(x),
            previous.policy_head(torch.nn.functional.pad(x[:, :52], (0, 52))),
        )
        assert model.placement.adjust is None
        assert (model.placement.support == 66).all()
        assert hasattr(model.placement, "lead") == (v in ("lead", "map-lead", "full"))
        if hasattr(model.placement, "lead"):
            assert (model.placement.lead.bias == -4).all()
    with pytest.raises(SystemExit):
        cli.parse(["--root", "unused", "--stage", "memory", "--variant", "lead"])


def test_only_field_child_receives_variant(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cli.subprocess, "run", lambda cmd, check: calls.append(cmd))
    cli.main(
        ["--root", str(tmp_path), "--through", "field", "--variant", "map", "--smoke"]
    )
    assert tuple(cli.parse(cmd[4:]).stage for cmd in calls) == cli.STAGES
    assert all("--variant" not in cmd for cmd in calls[:-1])
    assert cli.parse(calls[-1][4:]).variant == "map"


def test_multi_gpu_preview_and_busy_guard(tmp_path, monkeypatch, capsys):
    from scripts import train_head

    jobs = []
    monkeypatch.setattr(train_head, "launch", jobs.extend)
    for host in train_head.CARDS:
        train_head.main(["--host", host, "--root", str(tmp_path)])
    preview = capsys.readouterr().out
    assert not list(tmp_path.iterdir()) and not jobs
    assert preview.count("--variant ") == 6
    with pytest.raises(SystemExit):
        train_head.main(["--host", "2101", "--only", "full"])
    source = tmp_path / "passed.pt"
    torch.save(parent_for("predict"), source)
    # The fixture is a small network. Preserve the normal transfer checks.
    settings_fn = cli.settings

    def small(a):
        cfg = settings_fn(a)
        cfg["train"]["hidden"] = 32
        return cfg

    monkeypatch.setattr(cli, "settings", small)
    monkeypatch.setattr(
        train_head,
        "smi",
        lambda gpu, query: {2: "GPU-2", 0: "GPU-0", "GPU-2": "", "GPU-0": "1234"}[gpu],
    )
    flags = [
        "--host",
        "4004",
        "--root",
        str(tmp_path),
        "--source",
        str(source),
        "--launch",
    ]
    with pytest.raises(RuntimeError, match="busy"):
        train_head.main(flags)
    assert not jobs
    train_head.main([*flags, "--only", "target"])
    assert len(jobs) == 1 and jobs[0].gpu == "GPU-2"
    assert jobs[0].output == tmp_path / "target" / "field"


def test_place_waits_for_fresh_512_frame_validation_in_each_window():
    from long_t1.odom_runtime import FMN_SCHEMA

    gate = Readiness("place")
    for streak in range(2):
        assert not gate.update([episode()] * WINDOW, {"odo_schema": FMN_SCHEMA})
        assert gate.streak == streak
        assert gate.update([], stats(odo_schema=FMN_SCHEMA)) == (streak == 1)
        assert gate.streak == streak + 1
