"""Evaluate deterministic T1 actions. Each episode starts with its own RNG stream."""
import argparse
import json
from pathlib import Path

import torch

from .env import LEGS, T1Env
from .run import (
    add_phase_args,
    make_model,
    on_device,
    phase_overrides,
    setup,
    upgrade_tof,
    write_json,
)
from .terrain import SCENES


@torch.no_grad()
def evaluate(checkpoint, episodes=8, seed=2029, scene="flat", device="cpu", *, output=None, **overrides):
    if episodes < 1 or scene not in SCENES:
        raise ValueError("positive episode count and a fixed scene required")
    if output and (Path(output).suffix.lower() != ".json" or
                   Path(output).resolve() == Path(checkpoint).resolve()):
        raise ValueError("use a separate .json file for evaluation")
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = data["config"]
    upgrade_tof(cfg)
    cfg["task"]["scene"] = scene
    phase_overrides(cfg, overrides)
    setup(device, 1, seed)
    model = make_model(cfg, device)
    model.load_state_dict(data["model"])
    model.eval()
    rows = []
    for index in range(episodes):
        env = T1Env(cfg, 1, seed + index, evaluation=True)
        obs = env.reset()
        state = model.initial_state(1)[:2]
        while True:
            visible = {k: obs[k] for k in ("grid", "timing", "phase", "goal", "proprio")}
            action, state = model.act(on_device(visible, device), state)
            obs, _, _, _, completed = env.step(action)
            if completed:
                rows.append(dict(seed=seed + index, **completed[0]))
                break
        env.close()

    def mean(key):
        return sum(r[key] for r in rows) / episodes

    stats = {why + "_rate": sum(r["reason"] == why for r in rows) / episodes
             for why in ("success", "failure", "timeout")}
    stats.update(capture_rate=mean("captured"), mean_distance_m=mean("distance_m"),
                 mean_duration_s=mean("duration_s"), phase_mae=mean("phase_mae"),
                 slip_m_s=mean("slip_m_s"), mean_peak_sampled_n=mean("peak_sampled_n"),
                 mean_tilt=mean("tilt"))
    for leg in LEGS:
        touches = sum(r["touches_" + leg] for r in rows)
        total = sum((r["touch_error_" + leg] or 0.) * r["touches_" + leg] for r in rows)
        stats["touches_" + leg] = touches
        stats["touch_error_" + leg] = total / touches if touches else None
    if output:
        path = Path(output)
        path.parent.mkdir(exist_ok=True, parents=True)
        write_json(path, dict(scene=scene, iteration=data["iteration"], phase=cfg["phase"], camera=cfg["camera"],
                              initial_phase=cfg["robot"]["initial_phase"], summary=stats, episodes=rows))
    return stats


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--device", default="cpu")
    p.add_argument("--scene", choices=SCENES, default="flat")
    p.add_argument("--seed", type=int, default=2029)
    p.add_argument("--output")
    add_phase_args(p)
    print(json.dumps(evaluate(**vars(p.parse_args(argv))), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
