"""Train one gated T1 Precision stage, or a sequence in isolated Isaac Lab processes."""

import argparse
import math
import subprocess
import sys
from pathlib import Path

from .precision_course import REQUIRED, SCHEMA, STAGES, TRIAL, qualifies


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root", type=Path, required=True, help="New outputs are ROOT/STAGE/"
    )
    p.add_argument("--stage", choices=STAGES, default="park")
    p.add_argument(
        "--through", choices=STAGES, help="Last stage, inclusive. Never skip a gate."
    )
    p.add_argument("--source", type=Path, help="Default is ROOT/PREVIOUS/passed.pt")
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--num-envs", type=int, help="Override all stages (default 608 empty, 544 toy)"
    )
    p.add_argument(
        "--iterations", type=int, default=50000, help="Per-stage limit, not a promotion"
    )
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--layout-seed", type=int, default=2026)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Short integration test. Never eligible for real training.",
    )
    a = p.parse_args(argv)
    if a.through and STAGES.index(a.through) < STAGES.index(a.stage):
        p.error("--through precedes --stage")
    if a.stage == "park" and a.source:
        p.error("Park must start from scratch")
    if min(a.iterations, a.epochs, a.minibatches) < 1 or not 0 < a.lr < math.inf:
        p.error("Invalid training parameters")
    if a.num_envs is not None and a.num_envs < 2:
        p.error("GRU supervision needs train and held-out environments")
    return a


def settings(a):
    from .course_progress import fresh_course
    from .toy_train import (
        build_long_cfg_from_toy_yaml,
        configure_control,
        configure_placement,
        load_settings,
    )

    stage = a.stage
    spatial = stage in ("memory", "field")
    package = Path(__file__).resolve().parents[1]
    path = package / "configs" / "toy_isaac.yaml"
    if not path.is_file():
        path = package.parent / "configs" / "toy_isaac.yaml"
    cfg = build_long_cfg_from_toy_yaml(load_settings(path))
    configure_placement(cfg, "clearance")
    configure_control(cfg, "spatial" if spatial else "locked")
    fresh_course(cfg, rear_clean_min=0.20 if spatial else None)
    cfg.update(
        actor_schema="t1-odo-z-v1",
        leg_trial=TRIAL[stage],
        leg_schema="leg19-v1",
        precision_stage=stage,
        precision_schema=SCHEMA,
        precision_smoke=a.smoke,
    )
    cfg["camera"]["max_depth"] = 6.0
    cfg["isaac"]["layout_seed"] = a.layout_seed
    cfg["toy"]["scene"]["layout_seed"] = a.layout_seed
    schedule = cfg["toy"]["curriculum"]
    if spatial:
        schedule.update(profile="mixed14", start_stage="toys", start_level=0)
        cfg["gru_odom"]["gain"] = 0.25
        cfg["spatial_ttl_s"] = 6.0
    else:
        cfg["toy"]["scene"]["name"] = "toy_empty_full"
        schedule["start_stage"] = "full"
    cfg["ppo"]["entropy"] = 0.003
    n = a.num_envs or (544 if spatial else 608)
    if a.smoke:
        n = min(n, 8)
        cfg["fresh_smoke"] = True
    batches = min(a.minibatches, n) if a.smoke else a.minibatches
    if n % batches:
        raise ValueError("Use a multiple of --minibatches for --num-envs")
    cfg["train"].update(
        num_envs=n,
        device=a.device,
        seed=a.seed,
        lr=a.lr,
        lr_ceiling=a.lr,
        steps=64,
        epochs=1 if a.smoke else a.epochs,
        minibatches=batches,
        iterations=min(3, a.iterations) if a.smoke else a.iterations,
    )
    return cfg


def transfer(cfg, model, parent):
    """Strict transfer. New selector layers cannot issue an untrained correction."""
    import torch

    stage = cfg["precision_stage"]
    if stage == "park":
        raise ValueError("Park has no parent")
    previous = STAGES[STAGES.index(stage) - 1]
    old = parent["config"]
    gate = old.get("precision_gate") or {}
    odom = parent.get("gru_odom") or {}
    if (
        old.get("precision_schema") != SCHEMA
        or old.get("precision_stage") != previous
        or old.get("leg_trial") != TRIAL[previous]
        or old.get("actor_schema") != cfg["actor_schema"]
        or old.get("precision_smoke") != cfg["precision_smoke"]
        or old.get("robot") != cfg["robot"]
        or old.get("phase") != cfg["phase"]
        or old.get("camera") != cfg["camera"]
        or old.get("placement") != cfg["placement"]
        or old.get("gru_odom", {}).get("schema") != cfg["gru_odom"]["schema"]
        or not odom.get("model")
        or parent.get("iteration", 0) < 1
    ):
        raise ValueError(
            f"Expected a compatible {previous} checkpoint with GRU weights"
        )
    if not cfg["precision_smoke"] and (
        gate.get("stage") != previous
        or not gate.get("passed")
        or gate.get("windows", 0) < REQUIRED
        or not qualifies(previous, gate["last"])
        or odom.get("updates", 0) < 1
    ):
        raise ValueError(f"{previous} did not pass its readiness gate")
    expected = {
        "place": {"placement.adjust"},
        "memory": {
            f"placement.{name}.{key}"
            for name in ("predict", "path", "local.0", "local.2")
            for key in ("weight", "bias")
        },
        "field": {
            "placement.support",
            "placement.event.weight",
            "placement.event.bias",
            "placement.context.weight",
            "placement.context.bias",
        },
    }[stage]
    target = model.state_dict()
    source = parent["model"]
    if source.keys() - target.keys() or target.keys() - source.keys() != expected:
        raise ValueError("Unexpected actor or critic state change")
    if not all(torch.isfinite(p).all() for p in source.values()):
        raise ValueError("Nonfinite parent weights")
    # A neutral path logit refuses new locks until the swept head has learned.
    # In field, zero support recovers exactly the memory-stage selector.
    for key in expected:
        if not key.startswith("placement.local.0."):
            target[key].zero_()
    model.load_state_dict({**target, **source}, strict=True)
    cfg["camera_ticks"] = old.get("camera_ticks", 0)
    cfg["precision_source"] = {
        "stage": previous,
        "iteration": parent["iteration"],
        "gate": gate,
    }
    return odom


def train_stage(a):
    import torch

    from ..run import make_model, setup
    from ..train import run
    from .env import PPOAdapter
    from .toy_register import launch_toy
    from .toy_train import build_ppo_config

    cfg = settings(a)
    out = a.root / a.stage
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"Refusing to overwrite {out}")
    setup(a.device, cfg["train"]["threads"], a.seed)
    model = make_model(cfg, a.device)
    initial_odom = None
    if a.stage != "park":
        previous = STAGES[STAGES.index(a.stage) - 1]
        source = a.source or a.root / previous / (
            "latest.pt" if a.smoke else "passed.pt"
        )
        parent = torch.load(source, weights_only=True, map_location="cpu")
        initial_odom = transfer(cfg, model, parent)
        cfg["precision_source"]["path"] = str(source)
        del parent
    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr)
    out.mkdir(parents=True, exist_ok=True)
    with launch_toy(cfg, a.seed) as raw:
        run(
            PPOAdapter(raw),
            cfg,
            model,
            optimizer,
            build_ppo_config(cfg),
            out,
            0,
            None,
            initial_odom=initial_odom,
        )
    if not a.smoke and not (out / "passed.pt").is_file():
        print(
            f"{a.stage} reached the iteration cap without passing. Check {out / 'metrics.jsonl'}."
        )


def main(argv=None):
    a = parse(argv)
    if not a.through:
        return train_stage(a)
    # Newton and Isaac Lab own process-global state. Release it between stages.
    stages = STAGES[STAGES.index(a.stage) : STAGES.index(a.through) + 1]
    for stage in stages:
        options = dict(
            vars(a),
            through=None,
            stage=stage,
            source=a.source if stage == a.stage else None,
        )
        cmd = [sys.executable, "-u", "-m", "long_t1.isaac.precision_train"]
        for key, value in options.items():
            if value is None or value is False:
                continue
            cmd.append("--" + key.replace("_", "-"))
            if value is not True:
                cmd.append(str(value))
        subprocess.run(cmd, check=True)
        if (
            stage != stages[-1]
            and not a.smoke
            and not (a.root / stage / "passed.pt").is_file()
        ):
            raise SystemExit(f"{stage} did not pass. No downstream stage started.")


if __name__ == "__main__":
    main()
