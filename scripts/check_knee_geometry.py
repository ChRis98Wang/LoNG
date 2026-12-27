"""Compare V17 footprint labels with T1 collision shapes at two fixed poses.

These are hand-picked geometric counterexamples. No policy, time integration,
impact force, or empirical failure rate is involved. The home pose has its
feet on z=0. Only the robot and the actual L0 toy parts are in the XML scene.
"""

import argparse
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from long_t1.isaac.foothold import ToySignals
from long_t1.isaac.placement_labels import PlacementLabels
from long_t1.isaac.toy_shapes import fixed_parts
from long_t1.isaac.world import ASSET, LEGS

# Leg, layout variant, base XY in the lane frame (m). Keep home z and yaw.
CASES = (
    ("FR", 4, (2.11819727, -0.01463613)),
    ("RL", 1, (1.35712402, -0.05821539)),
)


def check_pose(leg, variant, xy, *, whole_leg=False):
    parts = fixed_parts("toy_l0_4", 2026, variant)
    parts = parts[parts[:, 4] > 0]
    root = ET.parse(ASSET.with_suffix(".xml")).getroot()
    world = root.find("worldbody")
    for i, (x, y, hx, hy, height) in enumerate(parts.astype(float)):
        ET.SubElement(
            world,
            "geom",
            type="box",
            name=f"toy_{i}",
            pos=f"{x} {y} {height / 2}",
            size=f"{hx} {hy} {height / 2}",
        )
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    data.qpos[:2] = xy
    mujoco.mj_forward(model, data)

    # Use collision centres, including the wheels' offset from the link frame.
    centres = np.stack([data.geom(f"foot_{name}").xpos for name in LEGS])
    feet = torch.tensor(centres, dtype=torch.float32)[None]
    base = torch.tensor(data.qpos[:3], dtype=torch.float32)[None]
    candidates = (feet[..., :2] - base[:, None, :2]).unsqueeze(2)
    boxes = torch.from_numpy(parts)[None]
    labels = PlacementLabels(boxes, "cpu", "swing", whole_leg=whole_leg)
    idx = LEGS.index(leg)
    probability, gap, swing = labels(
        torch.zeros(1, dtype=torch.long), base, torch.zeros(1), feet, candidates
    )[0, idx, 0].tolist()
    reward_gap = ToySignals(1, "cpu", {}).clearance(feet, boxes)[0, idx].item()

    if whole_leg:
        bodies = [data.body(f"{leg}_KNEE_Link") for leg in (*LEGS, *LEGS[2:])]
        xyz = torch.tensor(np.stack([b.xpos for b in bodies]), dtype=torch.float32)[
            None
        ]
        rot = torch.tensor(
            np.stack([b.xmat for b in bodies]), dtype=torch.float32
        ).reshape(1, 6, 3, 3)
        gap_links = labels.leg_geometry.link_clearance(
            torch.zeros(1, dtype=torch.long), xyz, rot
        )
        reward_gap = min(reward_gap, gap_links[0, idx].item())

    # Collapse multiple contact points on the same shape pair by deepest overlap.
    contacts = {}
    for contact in data.contact:
        a, b = (model.geom(g).name for g in contact.geom)
        if a.startswith("toy_"):
            a, b = b, a
        if b.startswith("toy_") and contact.dist < 0:
            pair = (a, int(b.removeprefix("toy_")))
            contacts[pair] = max(contacts.get(pair, 0.0), -1000 * contact.dist)
    return probability, gap * 1000, swing, reward_gap * 1000, contacts


@torch.no_grad()
def scan_rear(*, whole_leg=False, x_mm=None):
    """Scan rigid home-pose envelopes, without claiming the XY shifts are reachable."""
    from long_t1.placement import Lattice

    parts = torch.tensor(
        np.stack([fixed_parts("toy_l0_4", 2026, i)[:8] for i in range(8)])
    )
    labels = PlacementLabels(parts, "cpu", "clearance", whole_leg=whole_leg)
    lattice = Lattice()
    # Moving the base by -dy is equivalent to shifting the whole layout by dy.
    variant, x, dy = torch.meshgrid(
        torch.arange(8),
        torch.arange(600, 2701, 10) if x_mm is None else x_mm,
        torch.arange(-40, 41, 10),
        indexing="ij",
    )
    index = variant.flatten()
    base = torch.stack((x, -dy, torch.full_like(x, 400)), -1).reshape(-1, 3) / 1000
    candidates = (lattice.neutral[:, None, :] + lattice.offsets).expand(
        len(base), -1, -1, -1
    )
    # The comparison changes only endpoint supervision. Even when the V19
    # model returns path risk, use the same V18 selection rule and verifier.
    xy = base[:, None, :2] + lattice.neutral
    yaw = torch.zeros(len(base))
    if whole_leg:
        height = torch.tensor([0.022, 0.022, 0.070, 0.070])
        feet = torch.cat((xy, height[None, :, None].expand(len(base), -1, -1)), -1)
        # Bound temporary storage when evaluating all 15,192 poses on CPU.
        fields = torch.cat(
            [
                labels(index[sl], base[sl], yaw[sl], feet[sl], candidates[sl])[
                    :, 2:, :, :2
                ]
                for sl in (slice(i, i + 256) for i in range(0, len(base), 256))
            ]
        )
    else:
        fields = labels(index, base, yaw, xy, candidates)[:, 2:]
    prob, gap = fields.unbind(-1)
    # Same score as PlacementHead.select, with the geometric label substituted
    # for the network's prediction. Never count argmin fallback as a valid choice.
    score = ((0.025 - gap) / 0.025).clamp_min(0) + 0.15 * lattice.cost
    choice = score.masked_fill(gap < 0.010, torch.inf).argmin(-1, keepdim=True)
    safe = (prob <= 0.10) & (gap >= 0.010)
    valid = safe.gather(-1, choice).squeeze(-1)
    # T1 home cylinders RL/RR_knee_1. Axis along Y, 58.415 mm inboard
    # of the wheel centre, half-width 25 mm, radius 40 mm at z=70 mm.
    axle = base[:, None, None, :2] + candidates[:, 2:]
    axle[..., 1] += torch.tensor([-0.058415, 0.058415])[None, :, None]
    boxes = parts[index, None, None]
    dx, lateral = (
        ((axle[..., None, :] - boxes[..., :2]).abs() - boxes[..., 2:4])
        .clamp_min(0)
        .unbind(-1)
    )
    dz = (0.070 - boxes[..., 4]).clamp_min(0)
    blocked = ((lateral <= 0.025) & (dx.square() + dz.square() <= 0.040**2)).any(-1)
    missed = valid & blocked.gather(-1, choice).squeeze(-1)
    alternative = (safe & ~blocked).any(-1)
    return {
        "opportunities": valid.numel(),
        "accepted": int(valid.sum()),
        "axle_overlap": int(missed.sum()),
        "other_candidate": int((missed & alternative).sum()),
        "right_first": int((parts[:, 0, 1] < 0).sum()),
        "per_leg": [
            (int(v), int(m)) for v, m in zip(valid.sum(0), missed.sum(0), strict=True)
        ],
    }


@torch.no_grad()
def home_gain():
    """Isolate one fully gated, untrained correction using the actual action head."""
    from long_t1.isaac.world import specification
    from long_t1.odometry import foot_centres
    from long_t1.placement import PlacementHead
    from long_t1.run import load_config

    scale = torch.tensor(load_config(None)["robot"]["action_scale"])
    home = torch.tensor(specification()[1])
    head = PlacementHead(1, "clearance", scale.tolist())
    phase = torch.tensor([[0.0, 1.0] * 4])  # gate = 1
    shifts = []
    for point in ((0.06, 0.0), (0.0, 0.06)):
        idx = (head.grid.offsets - torch.tensor(point)).norm(dim=-1).argmin()
        head.predict.bias.fill_(-1.0).view(4, -1)[:, idx] = 1.0
        _, correction = head(torch.zeros(1, 1), phase)
        moved = foot_centres(home + scale.repeat(4) * correction) - foot_centres(home)
        shifts.append((moved[0, :, :2].norm(dim=-1) * 1000).tolist())
    return shifts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--leg19",
        action="store_true",
        help="Compare the V18 footprint baseline with V19 leg envelopes on the same grid",
    )
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    print(
        "T1 静态几何检查 · L0 四玩具 · 布局种子 2026 · home 姿态 · 以当前足心 XY 为候选"
    )
    for leg, variant, xy in CASES:
        p, gap, swing, reward_gap, contacts = check_pose(leg, variant, xy)
        print(f"{leg}  变体 {variant}  机身 XY {xy} m")
        print(
            f"  落足碰撞概率标签 {p:.3f}  净空标签 {gap:+.2f} mm  摆腿风险标签 {swing:.3f}  奖励净空 {reward_gap:+.2f} mm"
        )
        for (name, part), depth in contacts.items():
            print(f"  MuJoCo 形状 {name}  玩具部件 {part}  最大几何重叠 {depth:.2f} mm")
        if args.leg19:
            p, gap, swing, reward, _ = check_pose(leg, variant, xy, whole_leg=True)
            print(
                f"  V19 整腿  端点风险 {p:.3f}  净空 {gap:+.2f} mm  路径风险 {swing:.3f}  奖励净空 {reward:.2f} mm"
            )
    print("两例均为人为选取的姿态，仅检查几何覆盖，不能估算冲击力或训练失败率。")
    stats = scan_rear()
    print(
        f"静态扫描  8 个布局中首件在右侧 {stats['right_first']} 个  "
        f"合格后轮候选 {stats['accepted']}  轮轴壳相交 {stats['axle_overlap']}  "
        f"其中另有几何可选点 {stats['other_candidate']}（未检查动力学可达性）"
    )
    if args.leg19:
        leg = scan_rear(whole_leg=True)
        print("同网格后轮选点 · 8 个布局 × 211 个前进位置 × 9 个横向平移 × 2 个后轮")
        print("固定零航向、原选点评分和独立轮轴圆柱相交判据，仅更换端点标签。")
        for name, row in (("V18 足轮", stats), ("V19 整腿", leg)):
            print(
                f"{name}  合格 {row['accepted']}/{row['opportunities']}  "
                f"其中轮轴壳相交 {row['axle_overlap']}  "
                f"RL / RR 各自（合格，相交） {row['per_leg']}"
            )
        print("以上为静态几何计数，未测试动态避障或实际落足。")
    for label, shifts in zip(("向前", "横向"), home_gain(), strict=True):
        print(
            f"初始策略支路独立测试  {label}选择 60 mm  关节目标 FK 水平位移 mm（FL FR RL RR）",
            " ".join(f"{value:.1f}" for value in shifts),
        )


if __name__ == "__main__":
    main()
