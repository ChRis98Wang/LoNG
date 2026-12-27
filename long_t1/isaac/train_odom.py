"""Fit residual odometry while replaying a frozen T1 policy in Isaac Lab Manager."""

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import torch

from ..experiment import EXPERIMENT_ID, _revision
from ..odom_runtime import attach_odom
from ..odom_supervision import OdomSupervisor
from ..run import make_model, setup, upgrade_tof, write_json
from .evaluate import EVAL_SCENES, evaluation_ticks
from .toy_register import launch_toy


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument(
        "--out", type=Path, required=True, help="New directory, separate from PPO"
    )
    p.add_argument("--scene", choices=EVAL_SCENES, default="toy_empty_full")
    p.add_argument(
        "--dr-mode", choices=("checkpoint", "full", "clean"), default="checkpoint"
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--iterations", type=int, default=500)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument(
        "--ramp-iters",
        type=int,
        default=0,
        help="Optional frozen-policy handover to full correction, requires a fitted checkpoint",
    )
    return p


def settings(checkpoint, args):
    cfg = copy.deepcopy(checkpoint["config"])
    if (
        cfg.get("actor_schema") != "t1-odo-z-v1"
        or "toy" not in cfg
        or cfg["backend"] != "isaaclab"
    ):
        raise ValueError("Expected a sensor-only Isaac Lab T1 toy checkpoint")
    if (
        args.steps < 100
        or args.num_envs < 2
        or min(args.iterations, args.save_every) <= 0
    ):
        raise ValueError(
            "Use >=100 steps, >=2 environments, positive iterations and save frequency"
        )
    if not 0 <= args.ramp_iters <= args.iterations:
        raise ValueError("Expected 0 <= ramp-iters <= iterations")
    if args.ramp_iters and not checkpoint.get("gru_odom", {}).get("updates"):
        raise ValueError(
            "Run the shadow phase first, then resume its checkpoint for handover"
        )
    if args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0):
        raise ValueError("Invalid odometry learning rate")
    upgrade_tof(cfg)
    cfg["train"].update(device=args.device, num_envs=args.num_envs)
    cfg["toy"]["scene"].update(name=args.scene, layout_seed=args.seed)
    cfg["isaac"].update(layout_seed=args.seed, evaluation_dr=args.dr_mode, warmup=False)
    return cfg


def save_frozen(path, checkpoint, supervisor):
    # Preserve original PPO iteration, moments, curriculum, scene and batch sizes.
    result = dict(
        checkpoint,
        config=dict(checkpoint["config"], gru_odom=supervisor.metadata()),
        gru_odom=supervisor.checkpoint(),
    )
    temp = path.with_suffix(".tmp")
    torch.save(result, temp)
    os.replace(temp, path)


@torch.no_grad()
def rollout(env, task, actor, state, obs, steps):
    rows = []
    for _ in range(steps):
        actions, state = actor.act(
            obs["policy"], state, placement_trace=task.placement_trace
        )
        obs, _, terminal, truncated, extras = env.step(actions)
        rows.extend(extras["episodes"])
        state = state.masked_fill((terminal | truncated)[None, :, None], 0)
    return state, obs, rows


def run(env, args, checkpoint, actor):
    task = env.command_manager.get_term("goal").state
    task.camera.total_steps = evaluation_ticks(
        checkpoint["config"], checkpoint["iteration"], args.dr_mode
    )
    runtime = attach_odom(task.odom, checkpoint, create=True)
    initial_gain = runtime.gain
    trainer = OdomSupervisor(runtime, checkpoint.get("gru_odom"), args.lr)
    task.odom_supervisor = trainer
    actor.eval().requires_grad_(False)
    state = (
        actor.initial_state
        if "pff" in checkpoint["config"]
        else actor.initial_actor_state
    )(args.num_envs)
    obs, _ = env.reset()
    for i in range(1, args.iterations + 1):
        if args.ramp_iters:
            runtime.gain = initial_gain + (1 - initial_gain) * min(
                1.0, i / args.ramp_iters
            )
        start = time.perf_counter()
        trainer.begin()
        state, obs, rows = rollout(env, task, actor, state, obs, args.steps)
        metrics = trainer.update()
        elapsed = time.perf_counter() - start
        metrics.update(
            iteration=i,
            actor_iteration=checkpoint["iteration"],
            scene=args.scene,
            actor_frozen=True,
            episodes=len(rows),
            seconds=round(elapsed, 4),
            samples_per_s=round(args.num_envs * args.steps / elapsed, 1),
        )
        if rows:
            for key in ("reached", "settled", "odom_error_m"):
                metrics[key] = sum(r[key] for r in rows) / len(rows)
            metrics["failure_rate"] = sum(r["reason"] == "failure" for r in rows) / len(
                rows
            )
        print(write_json(args.out / "odometry.jsonl", metrics, append=True), flush=True)
        if i % args.save_every == 0 or i == args.iterations:
            save_frozen(args.out / "latest.pt", checkpoint, trainer)


def main(argv=None):
    args = parser().parse_args(argv)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = settings(checkpoint, args)
    setup(args.device, 1, args.seed)
    model = make_model(cfg, args.device)
    model.load_state_dict(checkpoint["model"], strict=True)
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(
            "Select an empty output directory. Existing runs are left untouched."
        )
    args.out.mkdir(exist_ok=True, parents=True)
    manifest = {
        "experiment_id": EXPERIMENT_ID,
        "git": _revision(Path(__file__).resolve().parents[2]),
        "actor_iteration": checkpoint["iteration"],
        "actor_frozen": True,
        "arguments": json.loads(json.dumps(vars(args), default=str)),
    }
    write_json(args.out / "odometry_settings.json", manifest)
    with launch_toy(cfg, args.seed) as env:
        run(env, args, checkpoint, model)


if __name__ == "__main__":
    main()
