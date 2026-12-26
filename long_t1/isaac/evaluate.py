"""One independent evaluation episode per parallel Isaac Lab world."""

import argparse
import json
from pathlib import Path

import torch

from ..run import (
    add_phase_args,
    make_model,
    phase_overrides,
    setup,
    upgrade_tof,
    write_json,
)
from ..terrain import SCENES
from .launcher import launch
from .precision import SCENES as STONES, aggregate


@torch.no_grad()
def evaluate(
    checkpoint,
    *,
    episodes=8,
    scene="flat",
    device="cuda:0",
    seed=3029,
    output=None,
    layout_seed=None,
    **overrides,
):
    if episodes < 1 or scene not in SCENES + STONES:
        raise ValueError("select a fixed scene and positive episode count")
    if output and Path(output).suffix.lower() != ".json":
        raise ValueError("expected a .json result file")
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = data["config"]
    upgrade_tof(cfg)
    if cfg.get("backend") != "isaaclab":
        raise ValueError("expected an Isaac Lab checkpoint")
    cfg["train"].update(device=device, num_envs=episodes)
    cfg["task"]["scene"] = scene
    cfg["isaac"].update(layout_seed=seed if layout_seed is None else layout_seed, warmup=False)
    phase_overrides(cfg, overrides)
    setup(device, 1, seed)
    model = make_model(cfg, device).eval()
    model.load_state_dict(data["model"])
    rows = {}
    from .pure_toy_trot_register import launch_pure_toy_trot

    launcher = launch_pure_toy_trot if "toy_special" in cfg else launch
    if "precision" in cfg:
        from .precision_train import launch_precision

        launcher = launch_precision
    with launcher(cfg, seed) as env:
        obs, _ = env.reset()
        state = model.initial_state(episodes)[:2]
        initial = env.command_manager.get_command("goal").tolist()
        while len(rows) < episodes:
            action, state = model.act(obs["policy"], state)
            obs, _, term, trunc, extras = env.step(action)
            finished = extras["episodes"]
            for row in finished:
                idx = row["env"]
                if idx not in rows:
                    rows[idx] = dict(goal=initial[idx], **row)
            if finished and len(rows) < episodes:
                done = term | trunc
                state = state.masked_fill(done[None, :, None], 0.0)
    results = [rows[i] for i in range(episodes)]
    summary = {
        name + "_rate": sum(r["reason"] == name for r in results) / episodes
        for name in ("success", "failure", "timeout")
    }
    for metric, field in [
        ("capture_rate", "captured"),
        ("mean_distance_m", "distance_m"),
        ("mean_duration_s", "duration_s"),
        ("phase_mae", "phase_mae"),
        ("slip_m_s", "slip_m_s"),
        ("mean_peak_sampled_n", "peak_sampled_n"),
    ]:
        summary[metric] = sum(r[field] for r in results) / episodes
    for key in ("toy_events", "toy_peak_n", "reached", "light_touch_ok", "zero_collision", "odom_error_m"):
        if key in results[0]:
            summary[key] = sum(r[key] for r in results) / episodes
    summary.update(aggregate(results))
    if output:
        path = Path(output)
        path.parent.mkdir(exist_ok=True, parents=True)
        write_json(
            path,
            dict(
                iteration=data["iteration"],
                seed=seed,
                scene=scene,
                isaac=cfg["isaac"],
                camera=cfg["camera"],
                phase=cfg["phase"],
                summary=summary,
                initial_phase=cfg["robot"]["initial_phase"],
                episodes=results,
            ),
        )
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--seed", type=int, default=3029)
    p.add_argument("--layout-seed", type=int)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--scene", choices=SCENES + STONES, default="flat")
    p.add_argument("--output", type=Path)
    add_phase_args(p)
    print(json.dumps(evaluate(**vars(p.parse_args(argv))), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
