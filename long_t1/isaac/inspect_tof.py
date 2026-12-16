"""Check the USD mount and every valid depth pixel against independent box intersections."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch

from ..run import load_config, setup
from ..terrain import SCENES
from .launcher import launch
from .tof import TensorToF


@torch.no_grad()
def capture(settings: dict, device: str = "cpu") -> tuple[dict, dict]:
    """Sample six static home poses in one scene without adding a second sensor."""
    from isaaclab.utils.math import matrix_from_quat

    cfg = deepcopy(settings)
    cfg["train"].update(device=device, num_envs=1)
    cfg["task"]["scene"] = "curriculum"
    cfg["isaac"]["warmup"] = False
    cfg["camera"].update(noise_std=0.0, drop_prob=0.0, delay_steps=0)
    seed = cfg["train"]["seed"]
    setup(device, 1, seed)
    frames, stats = {}, {}
    with launch(cfg, seed) as env:
        state = env.command_manager.get_term("goal").state
        reference = TensorToF(cfg, 1, device)
        for i, scene in enumerate(SCENES):
            state.curriculum.level = i
            env.reset()
            robot = env.scene["robot"].data.root_link_pose_w.torch
            pos, quat = robot[:, :3] - state.origin, robot[:, 3:]
            data = env.scene["tof_main"].data
            rotation = matrix_from_quat(quat)[0].T
            optical = rotation @ matrix_from_quat(data.quat_w_ros.torch)[0]
            offset = rotation @ (data.pos_w.torch[0] - robot[0, :3])
            torch.testing.assert_close(offset, reference.offset, atol=1.0e-5, rtol=0)
            torch.testing.assert_close(optical, reference.optical, atol=1.0e-5, rtol=0)
            expected, _ = reference._analytic_depth(pos, quat.roll(1, -1), state.boxes)
            actual = data.output[env.cfg.scene.tof_main.data_types[0]].torch[..., 0]

            def valid(depth):
                return (depth >= cfg["camera"]["min_depth"]) & (depth <= cfg["camera"]["max_depth"])

            mask = valid(actual)
            torch.testing.assert_close(mask, valid(expected))
            torch.testing.assert_close(actual[mask], expected[mask], atol=5e-5, rtol=1.0e-5)
            stats[scene] = dict(
                valid=int(mask.sum()), max_error_m=float((actual[mask] - expected[mask]).abs().max())
            )
            frames[scene] = actual.masked_fill(~mask, torch.nan)[0].cpu().numpy()
            if scene == "flat":
                points = (reference.sensor.rays * actual[0, ..., None]) @ optical.T + offset
                stats["mount"] = dict(
                    offset_m=offset.tolist(),
                    axis=optical[:, 2].tolist(),
                    first_ground_x_m=float(points[mask[0]][:, 0].min()),
                )
    return frames, stats


def plot(frames, cfg, path):
    """Draw measured depths with shared limits. No interpolation across pixels."""
    import matplotlib as mpl
    from matplotlib import pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.font_manager import fontManager

    font = next((f.name for f in fontManager.ttflist if f.name.startswith("Noto Sans CJK")), None)
    zh = font is not None
    labels = ["平地", "立柱", "L 形墙", "U 形墙", "台阶", "混合地形"] if zh else SCENES
    camera = cfg["camera"]
    near, far = camera["min_depth"], camera["max_depth"]
    axial = cfg["isaac"]["depth_mode"] == "axial"
    title = "头部主 ToF    /    Isaac Lab" if zh else "Head ToF    /    Isaac Lab"
    depth_name = ("光轴深度" if axial else "径向距离") if zh else ("Axial depth" if axial else "Range")
    missing = "灰色表示无有效回波" if zh else "Gray indicates no valid return"
    with mpl.rc_context(
        {"font.family": font or "DejaVu Sans", "text.color": "#142e45", "xtick.color": "#142e45"}
    ):
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), dpi=160)
        fig.subplots_adjust(left=0.035, right=0.965, bottom=0.185, top=0.822, wspace=0.065, hspace=0.31)
        fig.text(0.035, 0.92, title, weight="bold", fontsize=20)
        fig.text(
            0.965, 0.923, f"{camera['width']} × {camera['height']}    /    {missing}", ha="right", fontsize=12
        )
        palette = mpl.colormaps["viridis_r"].with_extremes(bad="#e2e9ed")
        for ax, name, label in zip(axes.flat, SCENES, labels, strict=True):
            img = ax.imshow(frames[name], interpolation="nearest", cmap=palette, norm=LogNorm(near, far))
            ax.set_title(label, loc="left", fontsize=13, pad=6)
            ax.set_axis_off()
        bar = fig.colorbar(img, cax=fig.add_axes([0.21, 0.086, 0.70, 0.026]), orientation="horizontal")
        ticks = [t for t in [near, 0.5, 1.0, 2.0, far] if near <= t <= far]
        ticks = sorted(set(ticks))
        bar.set_ticks(ticks, labels=[f"{t:g}" for t in ticks])
        bar.ax.minorticks_off()
        bar.outline.set_visible(False)
        fig.text(0.035, 0.087, depth_name + "  /  m", fontsize=12)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, help="Optional PNG of the six native frames")
    args = parser.parse_args()
    settings = load_config()
    frames, stats = capture(settings, args.device)
    print(json.dumps(stats, indent=2, allow_nan=False))
    if args.output:
        plot(frames, settings, args.output)


if __name__ == "__main__":
    main()
