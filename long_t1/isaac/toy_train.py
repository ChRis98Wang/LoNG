"""CLI entrypoint for LoNG-Toy-T1-v0 reusing real 8-arg `long_t1.train.run` on Newton MJWarp."""

from __future__ import annotations

import argparse
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import yaml

try:
    import tomllib
except ImportError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

from .. import train as long_train
from ..placement import METHODS, SCHEMA
from ..ppo import PPOConfig
from ..run import RISK_SCHEMA, load_config, make_model, setup
from . import toy_register
from .staged import configure, staged


def load_settings(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".toml":
        if tomllib is None:
            raise RuntimeError("Python 3.11+ tomllib required to read TOML configs")
        return tomllib.loads(text)
    return yaml.safe_load(text) or {}


def build_long_cfg_from_toy_yaml(
    toy_cfg: dict[str, Any], base_cfg: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Merge toy_isaac.yaml onto LoNG's native configs/t1.toml and enforce Newton MJWarp."""
    cfg = load_config(None) if base_cfg is None else base_cfg
    cfg["backend"] = "isaaclab"
    cfg["toy"] = toy_cfg
    cfg["risk_schema"] = RISK_SCHEMA
    if toy_cfg["task"]["mode"] != "fan_oneway":
        raise ValueError("This branch supports one-way traversal")
    cfg["task"]["pos_tol_m"] = 0.14

    train_src = toy_cfg.get("train", {})
    train_dst = cfg.setdefault("train", {})
    if "device" in train_src:
        train_dst["device"] = train_src["device"]
    if "num_envs" in train_src:
        train_dst["num_envs"] = int(train_src["num_envs"])
    if "rollout_steps" in train_src:
        train_dst["steps"] = int(train_src["rollout_steps"])
    if "steps" in train_src:
        train_dst["steps"] = int(train_src["steps"])
    if "iterations" in train_src:
        train_dst["iterations"] = int(train_src["iterations"])
    if "seed" in train_src:
        train_dst["seed"] = int(train_src["seed"])
    if "lr" in train_src:
        train_dst["lr"] = float(train_src["lr"])

    ppo_src = toy_cfg.get("ppo", {})
    ppo_dst = cfg.setdefault("ppo", {})
    if "gamma_stab" in ppo_src and "gamma_nav" in ppo_src:
        ppo_dst["gamma"] = [float(ppo_src["gamma_stab"]), float(ppo_src["gamma_nav"])]
    if "lam_stab" in ppo_src and "lam_nav" in ppo_src:
        ppo_dst["lam"] = [float(ppo_src["lam_stab"]), float(ppo_src["lam_nav"])]
    for k in ("clip", "value_clip", "entropy", "reconstruction", "symmetry", "max_grad_norm", "target_kl"):
        if k in ppo_src:
            ppo_dst[k] = float(ppo_src[k])
    if "epochs" in ppo_src:
        train_dst["epochs"] = int(ppo_src["epochs"])
    if "minibatches" in ppo_src:
        train_dst["minibatches"] = int(ppo_src["minibatches"])

    dec_src = toy_cfg.get("decoder", {})
    if "risk_field_loss_weight" in dec_src:
        ppo_dst["risk_field"] = float(dec_src["risk_field_loss_weight"])
    elif "risk_field" not in ppo_dst:
        ppo_dst["risk_field"] = 0.25
    if "edge_threshold_m" in dec_src:
        ppo_dst["risk_edge_threshold_m"] = float(dec_src["edge_threshold_m"])

    scene_src = toy_cfg.get("scene", {})
    isaac_dst = cfg.setdefault("isaac", {})
    isaac_dst["physics"] = "newton_mjwarp"
    if "physics_hz" in scene_src:
        isaac_dst["physics_hz"] = int(scene_src["physics_hz"])
    if "layout_seed" in scene_src:
        isaac_dst["layout_seed"] = int(scene_src["layout_seed"])
    if "camera_name" in scene_src:
        isaac_dst["camera_name"] = str(scene_src["camera_name"])
    if "depth_mode" in scene_src:
        isaac_dst["depth_mode"] = str(scene_src["depth_mode"])
    return configure(cfg)


def build_ppo_config(cfg: dict[str, Any]) -> PPOConfig:
    train = cfg["train"]
    ppo_raw = dict(cfg["ppo"])
    if "gamma" in ppo_raw and not isinstance(ppo_raw["gamma"], tuple):
        ppo_raw["gamma"] = tuple(float(v) for v in ppo_raw["gamma"])
    if "lam" in ppo_raw and not isinstance(ppo_raw["lam"], tuple):
        ppo_raw["lam"] = tuple(float(v) for v in ppo_raw["lam"])
    allowed = set(PPOConfig.__dataclass_fields__.keys())
    filtered = {k: v for k, v in ppo_raw.items() if k in allowed}
    filtered["epochs"] = int(train["epochs"])
    filtered["minibatches"] = int(train["minibatches"])
    return PPOConfig(**filtered)


def configure_placement(cfg, method, resuming=False):
    """Lock method identity on resume, including equal-shaped probability/clearance heads."""
    saved = "pff15" if "pff" in cfg else cfg.get("placement", {}).get("method")
    if resuming and method is not None and method != saved:
        raise ValueError("Cannot change foothold method on resume")
    if not resuming and method == "pff15":
        cfg["pff"] = {"schema": "t1-pff-v1", "recent": 64, "long": 136}
        cfg["train"].update(hidden=448, num_envs=128, steps=32)
        cfg["ppo"].update(risk_field=0.0, placement_weight=0.5)
    elif not resuming and method is not None:
        cfg["placement"] = {"method": method, "schema": SCHEMA}
        cfg["ppo"].update(risk_field=0.0, placement_weight=0.5)


def configure_control(cfg, mode, resuming=False):
    """The controller and the actor's explicit state are part of the checkpoint."""
    saved = cfg.get("foothold_control", "free")
    if resuming and mode is not None and mode != saved:
        raise ValueError("Cannot change foothold control on resume")
    control = mode or saved
    if control == "free":
        return
    if (control not in ("locked", "spatial") or not staged(cfg)
            or cfg.get("placement", {}).get("method") not in ("probability", "clearance")):
        raise ValueError("Use staged probability or clearance with locked/spatial control")
    cfg["foothold_control"] = control


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train LoNG-Toy-T1-v0 with a placement head or the original Risk Field"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/toy_isaac.yaml"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--foothold-method", choices=(*METHODS, "pff15"),
                        help="Choose one toy placement head. Omit to keep the original Risk baseline.")
    parser.add_argument("--foothold-control", choices=("free", "locked", "spatial"),
                        help="E/F: per-tick baseline, swing lock, or odometric map plus swing lock.")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--leg-trial", choices=("precision","geometry","field"),
                        help="V19 fresh run: empty commanded footholds, swept geometry, or geometry plus executed outcomes")
    parser.add_argument("--train-odom", action=argparse.BooleanOptionalAction, default=None,
                        help="Supervise GRU odometry on PPO trajectories. Always enabled for --fresh-course.")
    parser.add_argument("--odom-gain", type=float, help="Override fitted residual gain [0,1].")
    parser.add_argument("--spatial-ttl-s", type=float,
                        help="Spatial terrain memory lifetime on a new run or transfer. Default 6 s.")
    parser.add_argument("--mixed-course", action="store_true",
                        help="Migrate a joint checkpoint to concurrent walk, stop and toy slots. --iterations is the final iteration.")
    parser.add_argument("--fresh-course", action="store_true",
                        help="Train policy and GRU from scratch with bounded parking stages and zero correction gain.")
    parser.add_argument("--toy-transfer", action="store_true",
                        help="Start L0 from an empty-stage checkpoint in a new output directory.")
    parser.add_argument("--rear-clean-min", type=float,
                        help="With --fresh-course or --toy-transfer, require zero toy collisions and this rear clean 2 cm fraction for the qualified promotion counter.")
    parser.add_argument("--scene", type=str)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--minibatches", type=int, default=None)
    parser.add_argument("--risk-weight", type=float, default=None,
                        help="Risk loss coefficient. Zero disables both supervision and the action residual.")
    parser.add_argument("--layout-seed", type=int)
    parser.add_argument("--start-stage", choices=("walk", "brake", "full", "toys"),
                        help="Fresh curriculum start only, never rewrites a resumed curriculum.")
    parser.add_argument("--smoke", action="store_true", help="Short GPU smoke test (16 envs, 3 iterations)")
    args = parser.parse_args(argv)
    if args.leg_trial:
        if (args.resume or args.mixed_course or args.toy_transfer or args.foothold_method
                or args.foothold_control or args.risk_weight is not None or args.steps not in (None,64)
                or (args.leg_trial == "precision" and args.rear_clean_min is not None)):
            parser.error("--leg-trial starts fresh, owns the method and uses 64 steps")
        args.fresh_course = True
        args.foothold_method = "clearance"
        args.foothold_control = "locked" if args.leg_trial == "precision" else "spatial"

    if args.mixed_course:
        if not args.resume or not args.out or args.out.resolve() == args.resume.resolve().parent:
            parser.error("--mixed-course needs --resume and a separate --out")
        if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
            parser.error("Mixed training requires an empty output directory")
        if (args.scene or args.start_stage or args.fresh_course or args.toy_transfer
                or args.train_odom is not None or args.odom_gain is not None
                or args.steps not in (None, 64) or args.risk_weight is not None):
            parser.error("Mixed training owns the scene, GRU handover, geometry and 64-step rollout")
    if args.fresh_course:
        if args.resume or args.toy_transfer or args.scene or args.start_stage or not args.out:
            parser.error("--fresh-course requires --out and starts at walk without a checkpoint or scene override")
        if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
            parser.error("--fresh-course requires a new or empty output directory")
        if args.train_odom is False or args.odom_gain not in (None, 0.0):
            parser.error("--fresh-course requires GRU supervision with gain 0")
    if args.rear_clean_min is not None and not (args.toy_transfer or args.fresh_course):
        parser.error("Use --rear-clean-min with --fresh-course or --toy-transfer")
    if args.toy_transfer:
        if not args.resume or not args.out or args.out.resolve()==args.resume.resolve().parent:
            parser.error("--toy-transfer requires --resume and a separate --out")
        if args.out.exists() and any(args.out.iterdir()):
            parser.error("For transfer, choose an empty output directory")
        if args.scene or args.start_stage:
            parser.error("Transfer starts the staged curriculum at L0 automatically")
    if args.out is None:
        if args.resume:
            args.out = args.resume.parent
        elif args.foothold_method:
            args.out = Path("runs/placements") / args.foothold_method
            if args.foothold_control in ("locked", "spatial"):
                args.out = args.out.with_name(args.out.name + "-" + args.foothold_control)
        else:
            args.out = Path("runs/long_risk_gpu2")
    latest = args.out / "latest.pt"
    if latest.exists() and (args.resume is None or latest.resolve() != args.resume.resolve()):
        raise FileExistsError(f"Refusing to overwrite {latest}. Choose --resume or a new --out.")
    ckpt = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    if ckpt and ckpt["config"].get("precision_stage"):
        parser.error("V20 uses precision_train with a passed source stage")
    if args.mixed_course:
        from .mixed import migrate
        ckpt = migrate(ckpt)
        args.iterations = (50000 if args.iterations is None else args.iterations) - ckpt["iteration"]
        if args.iterations <= 0:
            parser.error("The final iteration must exceed the source iteration")
        if args.smoke:
            args.iterations = 3
            ckpt["config"]["mixed_smoke"] = True
    if args.toy_transfer:
        from .course_progress import transfer_to_toys
        ckpt = transfer_to_toys(ckpt, args.rear_clean_min)
    if ckpt is not None:
        cfg = ckpt["config"]
        if cfg.get("actor_schema") != "t1-odo-z-v1":
            raise ValueError("Legacy ground-truth inputs are incompatible. Train this task from scratch.")
        if "risk_schema" not in cfg:
            warnings.warn("Resuming with legacy pooled risk fields. Fresh runs use occupancy targets.",
                          stacklevel=2)
    else:
        raw_settings = load_settings(args.config)
        cfg = build_long_cfg_from_toy_yaml(raw_settings)
    if not args.fresh_course and (args.train_odom is not None or args.odom_gain is not None):
        if not ckpt or not ckpt.get("gru_odom") or "gru_odom" not in cfg:
            parser.error("Load a fitted train_odom checkpoint first.")
        if args.train_odom is not None:
            cfg["gru_odom"]["joint"] = args.train_odom
        if args.odom_gain is not None:
            if not 0 <= args.odom_gain <= 1:
                parser.error("Expected --odom-gain in [0,1]")
            cfg["gru_odom"]["gain"] = args.odom_gain
    mixed = cfg["toy"]["curriculum"].get("profile") == "mixed14"
    if mixed and not args.mixed_course:
        parser.error("Use --mixed-course with a new --out to preserve the odometry gate")
    configure_placement(cfg, args.foothold_method, ckpt is not None)
    configure_control(cfg, args.foothold_control, ckpt is not None)
    if args.fresh_course:
        from .course_progress import fresh_course
        fresh_course(cfg, args.rear_clean_min)
        if args.leg_trial:
            cfg.update(leg_trial=args.leg_trial, leg_schema="leg19-v1")
            cfg["train"]["steps"] = 64
            if args.leg_trial == "precision":
                cfg["toy"]["scene"]["name"] = "toy_empty_full"
                cfg["toy"]["curriculum"]["start_stage"] = "full"
            else:
                # Reuse V14's slots and GRU handover, without importing a policy.
                mixed = True
                cfg["toy"]["curriculum"].update(profile="mixed14", start_stage="toys", start_level=0)
    if args.spatial_ttl_s is not None:
        from .course_progress import set_memory_ttl
        if args.resume and not args.toy_transfer:
            parser.error("Resume keeps its spatial memory lifetime. Use a separate transfer to change it.")
        set_memory_ttl(cfg, args.spatial_ttl_s)
    if ("placement" in cfg or "pff" in cfg) and args.risk_weight is not None:
        parser.error("--risk-weight is for the original Risk baseline only")
    cfg.setdefault("isaac", {})["physics"] = "newton_mjwarp"

    cfg["actor_schema"] = "t1-odo-z-v1"
    cfg["camera"]["max_depth"] = 6.0
    cfg["task"]["pos_tol_m"] = min(0.14, cfg["task"]["pos_tol_m"])
    train = cfg["train"]
    if args.scene:
        cfg["toy"]["scene"]["name"] = args.scene
    if args.start_stage is not None:
        if ckpt or not staged(cfg) or cfg["toy"]["scene"]["name"] != "curriculum":
            parser.error("--start-stage needs a fresh staged curriculum")
        cfg["toy"]["curriculum"]["start_stage"] = args.start_stage
    if args.seed is not None:
        train["seed"] = args.seed
    if args.num_envs is not None:
        train["num_envs"] = args.num_envs
    if args.steps is not None:
        train["steps"] = args.steps
    if args.iterations is not None:
        train["iterations"] = args.iterations
    if args.device is not None:
        train["device"] = args.device
    if args.lr is not None:
        train["lr"] = args.lr
        if train.get("adaptive_kl"):
            train["lr_ceiling"] = args.lr
    if args.epochs is not None:
        train["epochs"] = args.epochs
    if args.minibatches is not None:
        train["minibatches"] = args.minibatches
    if args.risk_weight is not None:
        cfg["ppo"]["risk_field"] = float(args.risk_weight)
    if args.layout_seed is not None:
        cfg["isaac"]["layout_seed"] = args.layout_seed
        if "toy" in cfg:
            cfg["toy"]["scene"]["layout_seed"] = args.layout_seed
    if args.smoke:
        if args.fresh_course:
            # Exercise random physical lanes and geometry labels, never use this output for training.
            if args.leg_trial != "precision":
                cfg["toy"]["curriculum"]["start_stage"] = "toys"
            cfg["fresh_smoke"] = True
        train["num_envs"] = min(int(train.get("num_envs", 16)), 16)
        train["steps"] = 64 if args.fresh_course or mixed else min(int(train.get("steps", 16)), 16)
        train["iterations"] = min(int(train.get("iterations", 3)), 3)
        train["minibatches"] = min(int(train.get("minibatches", 2)), 2)

    if (args.fresh_course or mixed) and train["num_envs"] < 2:
        parser.error("GRU supervision needs at least one training and one held-out environment")
    start = int(ckpt["iteration"]) if ckpt is not None else 0
    device = str(train["device"])
    seed = int(train["seed"]) + start
    setup(device, int(train.get("threads", 1)), seed)
    ppo = build_ppo_config(cfg)
    model = make_model(cfg, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(train["lr"]))
    if ckpt is not None:
        model.load_state_dict(ckpt["model"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = float(train["lr"])

    from .env import PPOAdapter

    with toy_register.launch_toy(cfg, seed) as raw:
        env = PPOAdapter(raw)
        long_train.run(env, cfg, model, optimizer, ppo, args.out, start, ckpt)


if __name__ == "__main__":
    main()
