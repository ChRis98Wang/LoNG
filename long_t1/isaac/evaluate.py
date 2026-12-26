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
from .toy_world import TOY_SCENES
from .toy_register import launch_toy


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
    if episodes < 1 or scene not in SCENES + TOY_SCENES:
        raise ValueError("select a fixed scene and positive episode count")
    if output and Path(output).suffix.lower() != ".json":
        raise ValueError("expected a .json result file")
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = data["config"]
    upgrade_tof(cfg)
    if cfg.get("backend") != "isaaclab":
        raise ValueError("expected an Isaac Lab checkpoint")
    cfg["train"].update(device=device, num_envs=episodes)
    if "toy" in cfg:
        if scene not in TOY_SCENES:
            raise ValueError("Use a toy scene such as toy_l0_4 or toy_l11_96")
        cfg["toy"]["scene"].update(name=scene, layout_seed=seed if layout_seed is None else layout_seed)
    else:
        cfg["task"]["scene"] = scene
    cfg["isaac"].update(layout_seed=seed if layout_seed is None else layout_seed, warmup=False)
    phase_overrides(cfg, overrides)
    setup(device, 1, seed)
    model = make_model(cfg, device).eval()
    model.load_state_dict(data["model"])
    rows = {}
    launcher = launch_toy if "toy" in cfg else launch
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
    p.add_argument("--scene", choices=SCENES + TOY_SCENES, default="flat")
    p.add_argument("--output", type=Path)
    add_phase_args(p)
    print(json.dumps(evaluate(**vars(p.parse_args(argv))), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
