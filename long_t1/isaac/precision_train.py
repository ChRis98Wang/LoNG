"""Train one gated T1 Precision stage, or a sequence in isolated Isaac Lab processes."""

import argparse
import math
import os
import shlex
import subprocess
import sys
from pathlib import Path

from .precision_course import REQUIRED, SCHEMA, TRIAL, VARIANTS, qualifies

STAGES = ("park", "place", "geometry", "memory", "predict", "field")
WARMUPS = {"geometry": "memory", "predict": "field"}
WARMUP_SCHEMA = "heldout-l0-v1"


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root", type=Path, required=True, help="New outputs are ROOT/STAGE/"
    )
    p.add_argument(
        "--variant",
        choices=VARIANTS,
        help="Field actor inputs (default full). Earlier stages share target.",
    )
    p.add_argument("--stage", choices=STAGES, default="park")
    p.add_argument(
        "--through", choices=STAGES, help="Last stage, inclusive. Never skip a gate."
    )
    p.add_argument("--source", type=Path, help="Default is ROOT/PREVIOUS/passed.pt")
    p.add_argument(
        "--geometry-limit",
        type=int,
        default=500,
        help="Maximum frozen geometry rollouts",
    )
    p.add_argument(
        "--predict-limit",
        type=int,
        default=1000,
        help="Maximum joint event and K Lead rollouts",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gpus", help="One shared policy on a single host, e.g. 1,3,4,5")
    p.add_argument(
        "--brake-drill",
        action="store_true",
        help="Draw 25%% extra-close practice goals during Brake. Excluded from gates.",
    )
    p.add_argument(
        "--park-approach",
        action="store_true",
        help="Park v5. Keep the stepping rhythm through deceleration and reward controlled recovery.",
    )
    p.add_argument(
        "--clock-gait",
        action="store_true",
        help="Feed a sensor-only trot stroke into the actor. Uses v5 and the original Park gates.",
    )
    p.add_argument(
        "--clock-ik",
        action="store_true",
        help="Park only. Anneal clock IK supervision to zero by iteration 600 or Full, whichever comes first.",
    )
    p.add_argument(
        "--park-fmn",
        action="store_true",
        help="Allow a one-time FMN takeover at a Brake sequence boundary after held-out checks.",
    )
    p.add_argument("--dry-run", action="store_true", help="Print launch commands only")
    p.add_argument(
        "--num-envs", type=int, help="Environments PER GPU (default 608 empty, 544 toy)"
    )
    p.add_argument(
        "--iterations",
        type=int,
        default=50000,
        help="Per PPO stage. Warm-ups have their own limits.",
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
    if a.clock_ik and (not a.clock_gait or a.stage != "park"):
        p.error("--clock-ik requires --clock-gait and a Park start")
    if a.through and STAGES.index(a.through) < STAGES.index(a.stage):
        p.error("--through precedes --stage")
    if a.variant and (a.through or a.stage) != "field":
        p.error("--variant selects field inputs only")
    if a.brake_drill and a.stage != "park":
        p.error("--brake-drill applies only when starting at Park")
    if a.park_approach and a.stage != "park":
        p.error("--park-approach applies only when starting at Park")
    if a.park_fmn and a.stage != "park":
        p.error("--park-fmn applies only when starting at Park")
    if a.stage == "park" and a.source:
        p.error("Park must start from scratch")
    if (
        min(a.iterations, a.epochs, a.minibatches, a.geometry_limit, a.predict_limit)
        < 1
        or not 0 < a.lr < math.inf
    ):
        p.error("Invalid training parameters")
    if a.num_envs is not None and a.num_envs < 2:
        p.error("GRU supervision needs train and held-out environments")
    worker = "LOCAL_RANK" in os.environ or int(os.environ.get("WORLD_SIZE", "1")) > 1
    if worker and (a.gpus is not None or a.through or a.dry_run):
        p.error(
            "External torchrun launches one stage at a time without --gpus or --through"
        )
    if a.gpus is not None:
        ids = [x.strip() for x in a.gpus.split(",")]
        if (
            len(ids) < 2
            or any(not x.isascii() or not x.isdecimal() for x in ids)
            or len({int(x) for x in ids}) != len(ids)
        ):
            p.error("--gpus needs two or more distinct GPU indices")
        if a.device not in ("cuda", "cuda:0"):
            p.error("Use --gpus alone to select CUDA devices")
        a.gpus = ",".join(str(int(x)) for x in ids)
    return a


def settings(a):
    from ..foot_head import CONTROL, condition_width
    from ..odom_runtime import FMN_SCHEMA
    from .course_progress import fresh_course
    from .precision_control import BRAKE_CONTROL, PARK_CONTROLS
    from .toy_train import (
        build_long_cfg_from_toy_yaml,
        configure_control,
        configure_placement,
        load_settings,
    )

    stage = WARMUPS.get(a.stage, a.stage)
    variant = (
        (a.variant or "full")
        if a.stage == "field"
        else ("full" if a.stage == "predict" else "target")
    )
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
        actor_control=CONTROL,
        warmup_schema=WARMUP_SCHEMA,
        actor_variant=variant,
        actor_condition_width=condition_width(variant),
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
    cfg["gru_odom"].update(schema=FMN_SCHEMA, gain=0.0)
    cfg["park_control"] = BRAKE_CONTROL
    if a.clock_gait:
        from ..clock_gait import LIFT_M, WIDTH
        from ..clock_gait import SCHEMA as GAIT_SCHEMA

        cfg.update(
            clock_gait=GAIT_SCHEMA,
            clock_gait_width=WIDTH,
            park_control=PARK_CONTROLS["park-v5"],
        )
        if a.stage == "park":
            cfg["park_clearance_m"] = LIFT_M
            if a.clock_ik:
                from ..ik_guidance import ik_schedule

                cfg["clock_ik"] = ik_schedule(smoke=a.smoke)
    if a.stage == "park":
        from .park_course import practice_settings

        cfg["park_reward"] = "park-v5" if a.park_approach or a.clock_gait else "park-v4"
        cfg["park_control"] = PARK_CONTROLS[cfg["park_reward"]]
        if a.park_fmn:
            from .park_fmn import thresholds

            cfg["park_fmn"] = thresholds()
        cfg["park_practice"] = practice_settings()
        if a.brake_drill:
            cfg["park_practice"]["brake_drill"] = True
        # Only the initial Gaussian changes. PPO still learns its variance.
        cfg["train"]["initial_std"] = 0.16
    if spatial:
        schedule.update(profile="mixed14", start_stage="toys", start_level=0)
        cfg["gru_odom"]["gain"] = 1.0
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
    if a.stage == "field":
        cfg.update(field_gain=0.0, field_ramp=200)
    if a.stage in WARMUPS:
        # A distinct bank for each warm-up. Never validate a predictor on
        # the layouts used to fit its upstream motion policy.
        geom = a.stage == "geometry"
        limit = a.geometry_limit if geom else a.predict_limit
        seed = a.layout_seed + (10001 if geom else 20001)
        cfg.update(warmup_stage=a.stage, warmup_limit=limit)
        cfg["toy"]["scene"].update(
            name="toy_l0_4", layout_seed=seed, random_shapes=True, layout_variant=-1
        )
        cfg["isaac"]["layout_seed"] = seed
        schedule.update(profile="fresh12", start_stage="toys", start_level=0)
        cfg["gru_odom"]["joint"] = False
        cfg["train"].update(
            lr=1e-3 if geom else 3e-4,
            epochs=1,
            iterations=min(limit, a.iterations, 3) if a.smoke else limit,
        )
    return cfg


def _validate_warmups(cfg, previous, old):
    from .warmup_gate import verified

    required = {
        "geometry": ("geometry",),
        "memory": ("geometry",),
        "predict": ("geometry", "event", "lead"),
    }.get(previous, ())
    if not required:
        return
    if old.get("warmup_schema") != WARMUP_SCHEMA:
        raise ValueError(
            "Missing compatible warm-up provenance. Start at geometry with a passed Place."
        )
    gates = old.get("warmup_gates", {})
    if not cfg["precision_smoke"]:
        for name in required:
            gate = gates.get(name, {})
            if not verified(name, gate):
                raise ValueError(f"{name} warm-up did not pass its held-out gate")
            current = previous == "geometry" or (
                previous == "predict" and name != "geometry"
            )
            if current and gate["last"]["iteration"] > old.get("warmup_iteration", 0):
                raise ValueError(f"Inconsistent {name} gate timestamp")
    cfg.update(warmup_schema=WARMUP_SCHEMA, warmup_gates=dict(gates))


def transfer(cfg, model, parent):
    """Copy an entire stage. Added actor inputs are initially neutral."""
    import torch

    from ..foot_head import CONTROL, CORE, LEAD, condition_width
    from .precision_control import PARK_CONTROLS

    stage = cfg.get("warmup_stage", cfg["precision_stage"])
    if stage == "park":
        raise ValueError("Park has no parent")
    previous = STAGES[STAGES.index(stage) - 1]
    old = parent["config"]
    if old.get("clock_ik") and old.get("clock_ik_weight") != 0.0:
        raise ValueError("Parent checkpoint lacks proof that clock IK is off")
    base = WARMUPS.get(previous, previous)
    if any(cfg.get(k) != old.get(k) for k in ("clock_gait", "clock_gait_width")):
        raise ValueError("Parent clock gait mismatch. Use the same --clock-gait setting throughout.")
    if cfg.get("clock_gait") and (
        cfg["park_control"] != old.get("park_control")
        or any(cfg["task"][k] != old["task"][k] for k in ("pos_tol_m", "yaw_tol_rad"))
    ):
        raise ValueError("Clock gait requires matching parking tolerances and control")
    if old.get("gru_odom", {}).get("schema") != cfg["gru_odom"]["schema"]:
        raise ValueError(
            "Incompatible odometer. Start a fresh FMN Park, not a residual checkpoint."
        )
    gate = old.get("precision_gate") or {}
    variant = "full" if previous == "predict" else "target"

    if (
        old.get("actor_control") != CONTROL
        or old.get("actor_variant") != variant
        or old.get("actor_condition_width") != condition_width(variant)
    ):
        raise ValueError(f"Expected compatible {previous} with direct {variant} head")
    odom = parent.get("gru_odom") or {}
    if (
        (
            previous == "park"
            and (
                old.get("park_reward") not in ("park-v2", *PARK_CONTROLS)
                or old.get("park_control") != PARK_CONTROLS.get(old.get("park_reward"))
            )
        )
        or old.get("park_control") not in PARK_CONTROLS.values()
        or old.get("precision_schema") != SCHEMA
        or old.get("precision_stage") != base
        or old.get("warmup_stage") != (previous if previous in WARMUPS else None)
        or old.get("leg_trial") != TRIAL[base]
        or old.get("actor_schema") != cfg["actor_schema"]
        or old.get("precision_smoke") != cfg["precision_smoke"]
        or old.get("robot") != cfg["robot"]
        or old.get("phase") != cfg["phase"]
        or old.get("camera") != cfg["camera"]
        or old.get("placement") != cfg["placement"]
        or not odom.get("model")
        or parent.get("iteration", 0) < 1
    ):
        raise ValueError(
            f"Expected a compatible {previous} checkpoint with GRU weights"
        )
    if not cfg["precision_smoke"]:
        if odom.get("updates", 0) < 1:
            raise ValueError("Expected supervised GRU weights")
        if previous in WARMUPS:
            if parent["iteration"] != old.get("warmup_iteration"):
                raise ValueError("Inconsistent warm-up checkpoint iteration")
        elif (
            gate.get("stage") != previous
            or not gate.get("passed")
            or gate.get("windows", 0) < REQUIRED
            or not qualifies(previous, gate["last"])
        ):
            raise ValueError(f"{previous} did not pass its readiness gate")
    _validate_warmups(cfg, previous, old)
    if stage in WARMUPS and cfg["isaac"]["layout_seed"] == old["isaac"]["layout_seed"]:
        raise ValueError("Warm-up layouts must differ from parent training layouts")
    expected = set()
    if stage == "geometry":
        expected = {
            f"placement.{name}.{key}"
            for name in ("predict", "path", "local.0", "local.2")
            for key in ("weight", "bias")
        }
    if stage == "predict":
        expected = {"placement.support"} | {
            f"placement.{name}.{key}"
            for name in ("event", "context", "lead")
            for key in ("weight", "bias")
        }
    target = model.state_dict()
    source = dict(parent["model"])
    if stage == "field" and not cfg["precision_smoke"]:
        support = source.get("placement.support")
        if support is None or (support < 0).any() or not support.any():
            raise ValueError("Predict requires training-lane execution support")
    if stage == "field" and cfg["actor_variant"] not in LEAD:
        # Only lead-enabled actors retain the shared warning weights.
        for k in ("placement.lead.weight", "placement.lead.bias"):
            if k not in source:
                raise ValueError("Missing warmed K Lead head")
            del source[k]
    if source.keys() - target.keys() or target.keys() - source.keys() != expected:
        raise ValueError("Unexpected actor or critic state change")
    if not all(torch.isfinite(p).all() for p in source.values()):
        raise ValueError("Nonfinite parent weights")
    first = "policy_head.0.weight"
    width = model.condition_start + condition_width(variant)
    if source[first].shape != (model.hidden, width):
        raise ValueError("Wrong input width for parent actor")
    if stage == "field":
        # Predict used a frozen Memory actor. No trained feature columns may be lost.
        width = model.condition_start + CORE
        if source[first][:, width:].count_nonzero():
            raise ValueError("Predict checkpoint modified the frozen actor")
        source[first] = source[first][:, :width]
    source[first] = torch.nn.functional.pad(
        source[first], (0, target[first].size(1) - width)
    )
    # Only initialize genuinely new heads. Never erase warm weights or support.
    for key in expected:
        if not key.startswith("placement.local.0."):
            target[key].zero_()
    if stage == "predict":
        # Conservative trainable priors keep the rare-event logits off the 50% plateau.
        target["placement.event.bias"].fill_(math.log(0.05 / 0.95))
        target["placement.lead.bias"].fill_(math.log(0.001 / 0.999))
    model.load_state_dict({**target, **source}, strict=True)
    # Retain the controller used for acceptance, including legacy Park runs.
    if old.get("park_control"):
        cfg["park_control"] = old["park_control"]
    else:
        cfg.pop("park_control", None)
    if previous == "park":
        cfg["gru_odom"]["gain"] = old["gru_odom"]["gain"]
    cfg["camera_ticks"] = old.get("camera_ticks", 0)
    cfg["precision_source"] = {
        "stage": previous,
        "iteration": parent["iteration"],
        "gate": gate,
    }
    return odom


def train_stage(a):
    import torch

    from .. import parallel
    from ..run import make_model, setup
    from ..train import run
    from .env import PPOAdapter
    from .toy_register import launch_toy
    from .toy_train import build_ppo_config

    cfg = settings(a)
    out = a.root / a.stage
    root = parallel.rank() == 0
    if parallel.active():
        parallel.validate_workers(dict(vars(a), device=torch.device(a.device).type))
        n = cfg["train"]["num_envs"]
        cfg["distributed"] = {
            "world_size": parallel.world_size(),
            "num_envs_per_rank": n,
            "global_num_envs": n * parallel.world_size(),
            "base_seed": a.seed,
        }
        cfg["train"]["seed"] = a.seed + parallel.rank()
    occupied = root and out.exists() and (not out.is_dir() or any(out.iterdir()))
    if parallel.broadcast_state(occupied):
        raise FileExistsError(f"Refusing to overwrite {out}")
    setup(a.device, cfg["train"]["threads"], a.seed)
    model = make_model(cfg, a.device)
    controller = initial_odom = None
    if a.stage != "park":
        previous = STAGES[STAGES.index(a.stage) - 1]
        source = a.source or a.root / previous / (
            "latest.pt" if a.smoke else "passed.pt"
        )
        parent = torch.load(source, weights_only=True, map_location="cpu")
        initial_odom = transfer(cfg, model, parent)
        cfg["precision_source"]["path"] = str(source)
        if a.stage in WARMUPS:
            # Never let the heads being fitted influence their own data collection.
            controller = make_model(parent["config"], a.device)
            controller.load_state_dict(parent["model"], strict=True)
            controller.eval().requires_grad_(False)
        del parent
    # Changing input width must not advance environment/action sampling RNG.
    parallel.sync_module(model)
    parallel.sync_module(controller)
    seed = cfg["train"]["seed"]
    torch.manual_seed(seed)
    if root:
        out.mkdir(parents=True, exist_ok=True)
    with launch_toy(cfg, seed) as raw:
        if controller is not None:
            from .precision_warmup import warmup

            return warmup(PPOAdapter(raw), cfg, model, controller, out, initial_odom)
        optimizer = torch.optim.Adam(model.parameters(), lr=a.lr)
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
    if not a.smoke and not parallel.broadcast_state(
        root and (out / "passed.pt").is_file()
    ):
        raise SystemExit(
            f"{a.stage} reached the iteration cap without passing. Check {out / 'metrics.jsonl'}."
        )


def main(argv=None):
    a = parse(argv)
    if not (a.through or a.gpus or a.dry_run):
        if int(os.environ.get("WORLD_SIZE", "1")) == 1:
            return train_stage(a)
        from ..parallel import workers

        with workers(a.device) as a.device:
            return train_stage(a)
    # Newton and Isaac Lab own process-global state. Release it between stages.
    stages = STAGES[STAGES.index(a.stage) : STAGES.index(a.through or a.stage) + 1]
    for stage in stages:
        options = dict(
            vars(a),
            through=None,
            gpus=None,
            dry_run=False,
            brake_drill=a.brake_drill and stage == "park",
            park_fmn=a.park_fmn and stage == "park",
            clock_ik=a.clock_ik and stage == "park",
            park_approach=a.park_approach and stage == "park",
            variant=a.variant if stage == "field" else None,
            stage=stage,
            source=a.source if stage == a.stage else None,
        )
        cmd = [sys.executable, "-u"]
        if a.gpus:
            count = len(a.gpus.split(","))
            cmd.extend(
                [
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    f"--nproc-per-node={count}",
                ]
            )
        cmd.extend(["-m", "long_t1.isaac.precision_train"])
        for key, value in options.items():
            if value is None or value is False:
                continue
            cmd.append("--" + key.replace("_", "-"))
            if value is not True:
                cmd.append(str(value))
        if a.dry_run:
            prefix = f"CUDA_VISIBLE_DEVICES={a.gpus} " if a.gpus else ""
            print(prefix + shlex.join(cmd))
            continue
        if a.gpus:
            subprocess.run(
                cmd, check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpus)
            )
        else:
            subprocess.run(cmd, check=True)
        if (
            stage != stages[-1]
            and not a.smoke
            and not (a.root / stage / "passed.pt").is_file()
        ):
            raise SystemExit(f"{stage} did not pass. No downstream stage started.")


if __name__ == "__main__":
    main()
