"""Draw T1's main ToF from the USD optical frame and the MJCF home pose.

Run `python scripts/plot_tof.py` in the offline USD build environment. The
optional `--png path.png` also rasterizes the SVG with Inkscape. All angles
use the pinhole model, with integer pixel centres and rectified intrinsics.
"""

import argparse
import math
import subprocess
import tomllib
from html import escape
from itertools import product
from pathlib import Path

import mujoco as mj
import numpy as np
from pxr import Gf, Usd, UsdGeom

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "long_t1/assets/t1"
OUTPUT = ROOT / "docs/figures/tof_main.svg"
INK, SUB = "#142e45", "#496476"
COLD, HOT, AMBER = "#006f70", "#d0460a", "#a5530b"
FONT = "Noto Sans CJK SC, PingFang SC, Microsoft YaHei, sans-serif"


def optical_frame(config):
    """Check the diagram uses the same ROS optical axes as the training sensor."""
    stage = Usd.Stage.Open(str(ASSET.with_suffix(".usda")))
    prim = stage.GetPrimAtPath("/T1/BASELINK/tof_main")
    transform = UsdGeom.Xformable(prim).GetLocalTransformation()
    pos = np.array(transform.ExtractTranslation())
    forward = np.array(transform.TransformDir(Gf.Vec3d(0, 0, 1)))
    right = np.array(transform.TransformDir(Gf.Vec3d(1, 0, 0)))
    pitch = math.radians(config["pitch_deg"])
    np.testing.assert_allclose(pos, config["xyz"], atol=1e-6)
    np.testing.assert_allclose(forward, [math.cos(pitch), 0.0, -math.sin(pitch)], atol=1e-6)
    np.testing.assert_allclose(right, [0.0, -1.0, 0.0], atol=1e-6)
    if abs(pos[1]) > 1e-6:
        raise ValueError("Expected a centred head window")
    return pos, pitch


def coords(points):
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in points)


def hull(points):
    """Monotone chain in drawing coordinates."""

    def chain(items):
        out = []
        for p in items:
            while len(out) >= 2:
                x, y = out[-2]
                dx, dy = out[-1][0] - x, out[-1][1] - y
                if dx * (p[1] - y) > dy * (p[0] - x):
                    break
                out.pop()
            out.append(p)
        return out[:-1]

    items = sorted(set(map(tuple, np.round(points, 3))))
    return chain(items) + chain(reversed(items))


def outline(model, data, i, ordinate):
    """Project the oriented primitive into the XZ or XY plane."""
    axes = [0, ordinate]
    origin = data.geom_xpos[i, axes]
    R = data.geom_xmat[i].reshape(3, 3)[axes]
    kind, size = model.geom_type[i], model.geom_size[i]
    if kind == mj.mjtGeom.mjGEOM_BOX:
        corners = np.array(list(product((-1, 1), repeat=3)))
        return origin + (corners * size) @ R.T
    a = np.linspace(0, math.tau, 48, endpoint=False)
    disk = np.stack((np.cos(a), np.sin(a)), axis=1) * size[0]
    if kind == mj.mjtGeom.mjGEOM_SPHERE:
        return origin + disk
    if kind == mj.mjtGeom.mjGEOM_CYLINDER:
        disk = disk @ R[:, :2].T
    elif kind != mj.mjtGeom.mjGEOM_CAPSULE:
        raise ValueError(f"Unsupported primitive {kind}")
    offset = size[1] * R[:, 2]
    return origin + np.concatenate((disk - offset, disk + offset))


def draw(model, data, config, pos, pitch):
    base = data.body("BASELINK").xpos
    centre = pos + base
    lower = pitch + math.radians(config["fov_y"] / 2)
    upper = lower - 2 * pitch
    h = config["height"]
    bottom = pitch + math.atan((1 - 1 / h) * math.tan(lower - pitch))
    edge_x = centre[0] + centre[2] / math.tan(lower)
    pixel_x = centre[0] + centre[2] / math.tan(bottom)
    half = math.atan(math.tan(math.radians(config["fov_x"] / 2)) / math.cos(pitch))
    mm = np.rint(pos * 1000).astype(int)
    svg = [
        f"""<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="1510" viewBox="0 0 1240 1510">
<title>QYRO T1 头部单路 ToF 的光心位置与朝向</title>
<desc>相对 BASELINK，光心坐标为 {mm.tolist()} 毫米，朝正前方下俯 {math.degrees(pitch):g} 度。模型为平地站姿。</desc>
<defs>
  <pattern id="grid" width="66" height="66" patternUnits="userSpaceOnUse" x="360" y="726">
    <path d="M0 66V0H66" fill="none" stroke="#deeaee" stroke-width="1.4"/>
  </pattern>
  <pattern id="hatch" width="12" height="12" patternUnits="userSpaceOnUse">
    <path d="M-2 2L2 -2 M0 12L12 0 M10 14L14 10" stroke="#e6ae6c" stroke-width="2"/>
  </pattern>
  <linearGradient id="fov">
    <stop stop-color="#52c3ac" stop-opacity="0.38"/>
    <stop offset="1" stop-color="#a0e0d7" stop-opacity="0.16"/>
  </linearGradient>
  <clipPath id="side"><rect x="52" y="254" width="1136" height="472"/></clipPath>
  <clipPath id="top"><rect x="52" y="984" width="1136" height="339"/></clipPath>
</defs>
<rect width="1240" height="1510" fill="white"/>
<g font-family="{FONT}" fill="{INK}" stroke-linecap="round" stroke-linejoin="round">"""
    ]
    add = svg.append

    def label(x, y, s, size=26, color=INK, align="start", bold=False, rotation=0):
        add(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
            f'text-anchor="{align}" font-weight="{700 if bold else 400}" '
            f'transform="rotate({rotation:g} {x:.1f} {y:.1f})">{escape(s)}</text>'
        )

    def line(points, color=SUB, width=2, dash="none"):
        add(
            f'<polyline points="{coords(points)}" fill="none" stroke="{color}" '
            f'stroke-width="{width}" stroke-dasharray="{dash}"/>'
        )

    def poly(points, color, edge="none", width=1.8):
        add(f'<polygon points="{coords(points)}" fill="{color}" stroke="{edge}" stroke-width="{width}"/>')

    def dot(x, y, r, color, edge="none", width=2):
        add(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" stroke="{edge}" stroke-width="{width}"/>'
        )

    def arrow(start, end, color, width=4):
        a, b = np.array(start), np.array(end)
        f = (b - a) / np.linalg.norm(b - a)
        n = np.array([-f[1], f[0]])
        line([a, b - 12 * f], color, width)
        poly([b, b - 20 * f + 8 * n, b - 20 * f - 8 * n], color)

    def heading(y, title, subtitle, fov):
        add(f'<rect x="52" y="{y - 28}" width="7" height="31" fill="{COLD}"/>')
        label(75, y, title, 31, bold=True)
        label(185, y, subtitle, 25, SUB)
        label(1187, y, fov, 28, COLD, "end", True)

    def grid(view):
        add(
            f'<g clip-path="url(#{view})"><rect width="1240" height="1510" fill="#f7fafb"/>'
            '<rect width="1240" height="1510" fill="url(#grid)"/>'
        )

    def robot(ordinate, zero):
        def project(v):
            return np.array([360.0, zero]) + np.array(v) * [660.0, -660.0]

        # Physical primitives and the model's own visual capsules. Thin lines
        # through the actual joint origins make connections across gaps legible.
        order = ("FR", "RR", "FL", "RL") if ordinate == 1 else ("FL", "RL")
        for leg in order:
            points = [base]
            for link in ("HIP_ROLL", "HIP_PITCH", "KNEE", "FOOT"):
                points.append(data.body(f"{leg}_{link}_Link").xpos)
            points.append(data.site("sole_" + leg).xpos)
            line(project(np.array(points)[:, [0, ordinate]]), "#688398", 13)
        for i in range(model.ngeom):
            name = model.geom(i).name
            if ordinate == 2 and ("FR" in name or "RR" in name):
                continue
            color = (
                "#c1d5e2"
                if name.startswith("chassis_")
                else "#9ab5c8"
                if name.startswith("visual_")
                else INK
                if name.startswith("foot_")
                else "#66879f"
            )
            poly(hull(project(outline(model, data, i, ordinate))), color, "#34556b")
        if ordinate == 2:
            for leg in ("FL", "RL"):
                for j in ("HIP_PITCH", "KNEE"):
                    p = data.body(f"{leg}_{j}_Link").xpos
                    dot(*project(p[[0, 2]]), 8, "#e5edf2", INK, 2.5)
            r = project(data.site("sole_RL").xpos[[0, 2]])
            dot(*r, 30, "#6e879b", "#bbccd7", 2)
            dot(*r, 11, INK, "white")
        bx, by = project(base[[0, ordinate]])
        cx, cy = project(centre[[0, ordinate]])
        dot(bx, by, 11, "white", INK, 3)
        dot(bx, by, 4, INK)
        dot(cx, cy, 15, "white", HOT, 3)
        dot(cx, cy, 9, HOT)

    label(52, 78, "QYRO T1", 50, bold=True)
    label(317, 78, "头部主 ToF", 50, bold=True)
    label(1186, 76, "tof_main   /   10 Hz", 30, HOT, "end", True)
    label(53, 138, f"从机身原点向前 {mm[0]} mm，左右居中，下移 {-mm[2]} mm。", 34, SUB)
    line([(52, 172), (1188, 172)], "#d5e2e8")
    heading(224, "侧视", "+X 向前   ·   +Z 向上", f"垂直视场 {config['fov_y']:g}°")

    bx, by = 360.0, 726 - 660 * base[2]
    x, z = bx + 660 * centre[0], 726 - 660 * centre[2]
    edge, hit = bx + 660 * edge_x, bx + 660 * pixel_x
    grid("side")
    far = 1190
    top_right = (far, z - (far - x) * math.tan(upper))
    poly([(x, z), top_right, (far, 726), (edge, 726)], "url(#fov)")
    line([top_right, (x, z), (edge, 726)], COLD, 2.8)
    line([(x, z), (hit, 726)], COLD, 1.8, "6 6")
    line([(x, z), (far, z)], "#688295", 2, "9 9")
    arrow((x, z), (1156, z + (1156 - x) * math.tan(pitch)), HOT, 4.5)
    a = np.linspace(0, pitch, 24)
    line(np.stack((x + 304 * np.cos(a), z + 304 * np.sin(a)), 1), HOT, 3)
    line([(bx, by), (bx, 726)], SUB, 1.8, "6 8")
    add(f'<rect x="{bx}" y="710" width="{edge - bx:.1f}" height="16" fill="url(#hatch)"/>')
    add(f'<rect x="{hit:.1f}" y="710" width="{1188 - hit:.1f}" height="16" fill="#86d9cd"/>')
    robot(2, 726)
    add("</g>")
    line([(52, 726), (1188, 726)], INK, 2.5)
    line([(bx, by - 13), (bx, 337), (267, 337)], INK, 2)
    label(255, 345, "BASELINK", 28, INK, "end", True)
    line([(x, z - 17), (x, 337), (597, 337)], HOT, 2)
    label(610, 345, "主 ToF 光心", 30, HOT, bold=True)
    line([(bx, 381), (x, 381)], SUB, 1.8)
    for xx in (bx, x):
        line([(xx - 6, 387), (xx + 6, 375)], SUB, 2)
    label((bx + x) / 2, 368, f"{mm[0]} mm", 25, INK, "middle", True)
    label(992, z - 12, "水平线", 23, SUB, "middle")
    label(1004, z + 37, f"下俯 {math.degrees(pitch):g}°", 31, HOT, "middle", True)
    label(1047, z + 110, "光轴", 26, HOT, "middle", True, math.degrees(pitch))
    label(874, 406, f"上缘  +{math.degrees(upper):g}°", 24, COLD, "middle")
    label(703, 548, f"下缘  −{math.degrees(lower):g}°", 24, COLD, "middle", rotation=math.degrees(lower))
    label(702, 693, "近地盲区", 27, AMBER, "middle", True)
    label(1033, 693, "可见地面", 27, COLD, "middle", True)
    for leg, text in (("RL", "后轮"), ("FL", "前足")):
        p = bx + 660 * data.site("sole_" + leg).xpos[0]
        label(p, 765, text, 24, SUB, "middle")
    for xx in (bx, hit):
        line([(xx, 731), (xx, 822)], INK, 1.8)
        line([(xx - 6, 815), (xx + 6, 803)], INK, 2.5)
    line([(bx, 809), (hit, 809)], INK, 1.8)
    label((bx + hit) / 2, 797, f"最近采样点  {pixel_x:.3f} m", 27, INK, "middle", True)
    dot(hit, 726, 7, COLD, "white")
    label(
        52,
        872,
        f"视场下缘在 {edge_x:.3f} m 处触地。{config['width']} × {h} 图像的最下排像素中心略远。",
        28,
        SUB,
    )

    line([(52, 900), (1188, 900)], "#d5e2e8")
    heading(956, "俯视", "+X 向前   ·   +Y 向左", f"水平视场 {config['fov_x']:g}°")
    y = 1153
    grid("top")
    half_width = (far - x) * math.tan(half)
    edges = [(far, y - half_width), (x, y), (far, y + half_width)]
    poly(edges, "url(#fov)")
    line(edges, COLD, 3)
    line([(52, y), (1188, y)], SUB, 1.8, "9 8")
    a = np.linspace(-half, half, 64)
    line(np.stack((x + 152 * np.cos(a), y + 152 * np.sin(a)), 1), COLD, 2.5)
    arrow((x, y), (1157, y), HOT, 4.5)
    robot(1, y)
    add("</g>")
    label(945, y - 30, "朝正前方", 35, HOT, "middle", True)
    label(945, y + 56, "偏航 0°  ·  横滚 0°", 28, INK, "middle")
    line([(x, y - 17), (x, y - 95), (577, y - 95)], HOT, 2)
    label(554, y - 112, "Y = 0", 25, HOT, "middle", True)
    label(80, 1041, "左", 27, SUB)
    label(80, 1282, "右", 27, SUB)

    label(
        52,
        1390,
        f"平地站姿   /   机身原点高 {base[2] * 1000:.0f} mm   ·   光心离地 {centre[2] * 1000:.0f} mm",
        29,
        INK,
        bold=True,
    )
    label(52, 1451, "按 T1-V2 简化模型与仿真参数绘制。安装位置、角度及视场仍需实机标定。", 26, SUB)
    add("</g></svg>")
    return "\n".join(svg) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--png", type=Path)
    args = parser.parse_args()
    config = tomllib.loads((ROOT / "configs/t1.toml").read_text())["camera"]
    model = mj.MjModel.from_xml_path(str(ASSET.with_suffix(".xml")))
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, model.key("home").id)
    mj.mj_forward(model, data)
    svg = draw(model, data, config, *optical_frame(config))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(svg, encoding="utf-8")
    if args.png:
        subprocess.run(
            ["inkscape", str(OUTPUT), "--export-width=1860", "--export-filename=" + str(args.png)], check=True
        )


if __name__ == "__main__":
    main()
