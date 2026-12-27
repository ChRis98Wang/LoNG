"""Read-only articulated T1 views for simulation playback. Never fed to the actor.

Use the Isaac link origins and xyzw orientations. Geometry uses the T1-V2
collision dimensions and lateral sole offsets from long_t1/assets/t1.xml.
The display is an orthographic schematic, without renderer dependencies.
"""

import math

import numpy as np
from PIL import Image, ImageDraw

from .play_view import (
    _BG,
    _EMPTY,
    _GOLD,
    _GRAY,
    _LINE,
    _PANEL,
    _TEAL,
    _WHITE,
    SIZE,
    _label,
)

_LEGS = ("FL", "FR", "RL", "RR")
_CORNERS = np.array(
    (
        (-1, -1, -1),
        (1, -1, -1),
        (1, 1, -1),
        (-1, 1, -1),
        (-1, -1, 1),
        (1, -1, 1),
        (1, 1, 1),
        (-1, 1, 1),
    )
)
_FACES = (
    (0, 1, 2, 3),
    (0, 1, 5, 4),
    (1, 2, 6, 5),
    (2, 3, 7, 6),
    (3, 0, 4, 7),
    (4, 5, 6, 7),
)
_THETA = np.linspace(0, 2 * math.pi, 24, endpoint=False)
_RING = np.stack([np.cos(_THETA), np.zeros_like(_THETA), np.sin(_THETA)], -1)
_TOY = ("#863e48", "#ac5253", "#c56558", "#ac5253", "#c56558", "#ff9277")
_BODY = ("#446981", "#6e90ab", "#a4c5d6", "#6e90ab", "#a4c5d6", "#d2e6ef")


def _links(names, poses):
    """Skip unknown and invalid links instead of inventing a fallback pose."""
    rows = np.asarray(poses, dtype=float)
    if names is None or rows.ndim != 2 or rows.shape[1] != 7 or len(names) != len(rows):
        return {}
    frames = {}
    for name, row in zip(names, rows, strict=True):
        name = str(name).rsplit("/", 1)[-1].upper()
        if not np.isfinite(row).all():
            continue
        norm = np.linalg.norm(row[3:])
        if norm < 1e-8:
            continue
        x, y, z, w = row[3:] / norm
        rot = np.array(
            (
                (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
                (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
                (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
            )
        )
        frames[name] = (row[:3], rot)
    return frames


def _articulation(links):
    """Hip roll, lateral thigh anchor, knee, ankle, sole centre, foot axes."""
    legs = {}
    for leg in _LEGS:
        try:
            hip, axes = links[leg + "_HIP_PITCH_LINK"]
            knee, shin = links[leg + "_KNEE_LINK"]
            foot, rot = links[leg + "_FOOT_LINK"]
        except KeyError:
            continue
        side = 1 if leg[1] == "L" else -1
        front = leg[0] == "F"
        offset = 0.10615 if front else (0.03365 if side == 1 else 0.03395)
        anchor = hip + side * offset * axes[:, 1]
        ankle = foot if front else knee - 0.245 * shin[:, 2]
        centre = foot if front else foot - side * 0.025 * rot[:, 1]
        legs[leg] = (hip, anchor, knee, ankle, centre, rot)
    return legs


class _Projection:
    """Orthographic lane projection at 2x resolution for antialiasing."""

    def __init__(self, origin, top):
        self.top = top
        self.origin = np.array((origin[0], origin[1], 0.0))
        self.pixels = 490 if top else 780
        self.centre = np.array((390, 201) if top else (420, 498))
        # World +x points right, +y goes into the oblique view.
        az, el = (0, math.pi / 2) if top else (0.46, 0.34)
        a, b, c, s = math.cos(az), math.sin(az), math.cos(el), math.sin(el)
        self.basis = np.array(((a, b, 0), (b * s, -a * s, -c), (-b * c, a * c, -s)))
        self.img = Image.new("RGB", (828, 402 if top else 674), _EMPTY)
        self.d = ImageDraw.Draw(self.img)

    def point(self, p):
        return tuple(
            np.rint(
                self.centre + self.pixels * (self.basis[:2] @ (p - self.origin))
            ).astype(int)
        )

    def depth(self, p):
        return (p - self.origin) @ self.basis[2]

    def polygon(self, pts, color, outline=None):
        uv = self.centre + self.pixels * ((pts - self.origin) @ self.basis[:2].T)
        self.d.polygon([tuple(pt) for pt in uv], color, outline=outline)

    def box(self, vertices, palette):
        pts = vertices[np.asarray(_FACES)]
        order = self.depth(pts.mean(1)).argsort()[::-1]
        for face in order:
            self.polygon(pts[face], palette[face], _LINE)

    def line(self, p, q, color, width):
        self.d.line(
            (self.point(p), self.point(q)), color, max(2, round(width * self.pixels))
        )

    def ball(self, p, radius, color):
        x, y = self.point(p)
        r = round(radius * self.pixels)
        self.d.ellipse((x - r, y - r, x + r, y + r), color)

    def grid(self):
        x0, y0 = np.floor(self.origin[:2] * 10) * 0.1
        for j in range(-24, 25):
            x, y = x0 + 0.1 * j, y0 + 0.1 * j
            color = "#173349"
            self.line(
                np.array([x, y0 - 2.5, 0]), np.array([x, y0 + 2.5, 0]), color, 0.001
            )
            self.line(
                np.array([x0 - 2.5, y, 0]), np.array([x0 + 2.5, y, 0]), color, 0.001
            )

    def finish(self):
        return self.img.resize((414, self.img.height // 2), Image.Resampling.BOX)


def _cylinder(view, centre, rot, radius, half_width, side, cap):
    axis = rot[:, 1]
    if axis @ view.basis[2] > 0:
        axis = -axis
    delta = axis * half_width
    radial = _RING @ rot.T
    view.polygon(centre - delta + radius * radial, side, _LINE)
    # Project the tangent quad as well as both rims for edge-on views.
    normal = np.cross(axis, view.basis[2])
    normal *= radius / max(np.linalg.norm(normal), 1.0e-8)
    view.polygon(
        centre
        + np.array([-delta + normal, delta + normal, delta - normal, -delta - normal]),
        side,
    )
    view.polygon(centre + delta + radius * radial, cap, _LINE)
    return centre + delta, radial


def _wheel(view, centre, rot):
    face, radial = _cylinder(view, centre, rot, 0.07, 0.015, "#537390", "#13283a")
    if abs(rot[:, 1] @ view.basis[2]) < 0.1:
        return
    view.polygon(face + 0.052 * radial, "#41617d")
    for k in range(0, 24, 8):
        view.line(face, face + 0.050 * radial[k], "#bed9ec", 0.008)
    view.ball(face, 0.013, _TEAL)


def _draw_leg(view, name, parts):
    hip, anchor, knee, ankle, centre, rot = parts
    bright = name[1] == "R" or view.top
    metal, joint = ("#c7dded", _TEAL) if bright else ("#5c89ad", "#499db1")
    for p, q, width in (
        (hip, anchor, 0.054),
        (anchor, knee, 0.044),
        (knee, ankle, 0.028),
        (ankle, centre, 0.022),
    ):
        view.line(p, q, _BG, width + 0.007)
        view.line(p, q, metal, width)
    for p, r in ((anchor, 0.029), (knee, 0.025)):
        view.ball(p, r + 0.005, _BG)
        view.ball(p, r, metal)
        view.ball(p, r * 0.55, _PANEL)
        view.ball(p, r * 0.28, joint)
    if name[0] == "F":
        view.ball(centre, 0.025, _BG)
        view.ball(centre, 0.022, joint)
    else:
        _wheel(view, centre, rot)


def _body(view, base, rot):
    nose = base + rot @ (0.21, 0, 0.005)
    view.box(base + ((_CORNERS * (0.115, 0.105, 0.08)) + (0, 0, 0.006)) @ rot.T, _BODY)
    view.line(base - rot[:, 0] * 0.17, nose, "#87acc4", 0.079)
    # Rounded front chassis and a cyan forward-facing stripe.
    _cylinder(view, nose, rot, 0.075, 0.075, "#aecbdb", "#82a5c0")
    view.line(
        nose + rot @ (0.055, -0.075, 0.024),
        nose + rot @ (0.055, 0.075, 0.024),
        _TEAL,
        0.018,
    )
    if view.top:
        view.polygon(
            base
            + np.array(
                ((0.068, 0, 0.09), (-0.038, 0.035, 0.09), (-0.038, -0.035, 0.09))
            )
            @ rot.T,
            _PANEL,
        )


def _target(view, base, goal):
    if goal is None:
        return
    xy = np.asarray(goal, dtype=float).ravel()[:2]
    if xy.size != 2 or not np.isfinite(xy).all():
        return
    # Clip a distant goal marker to a directional arrow on the map border.
    delta = (xy - base[:2]) * [view.pixels, -view.pixels]
    here = np.array(view.point(view.origin))
    dist = np.linalg.norm(delta)
    if dist < 1:
        return
    tip = here + delta / max(1.0, abs(delta[0]) / 330, abs(delta[1]) / 170)
    u = delta / dist
    normal = np.array((-u[1], u[0]))
    for j in range(0, int(np.linalg.norm(tip - here)) - 18, 20):
        view.d.line((tuple(here + j * u), tuple(here + (j + 11) * u)), _GOLD, 3)
    if np.linalg.norm(tip - here) < dist - 1:
        view.d.polygon(
            [
                tuple(p)
                for p in (tip, tip - 24 * u + 12 * normal, tip - 24 * u - 12 * normal)
            ],
            _GOLD,
        )
    else:
        x, y = tip
        view.d.ellipse((x - 14, y - 14, x + 14, y + 14), outline=_GOLD, width=4)


def _project(links, legs, boxes, goal, *, top):
    base, rot = links["BASELINK"]
    view = _Projection(base, top)
    view.grid()
    # Painter's order along the camera depth axis. Filter zero-height padding.
    objects = [(view.depth(base), "body", None)]
    for leg, parts in legs.items():
        objects.append((view.depth(parts[1]), "leg", leg))
    rows = np.asarray(boxes, dtype=float)
    if rows.ndim == 2 and rows.shape[1] == 5:
        mask = np.isfinite(rows).all(1) & (rows[:, 2:] > 0).all(1)
        for x, y, hx, hy, h in rows[mask]:
            mid = np.array([x, y, h / 2])
            u, v = view.point(mid)
            margin = view.pixels * (hx + hy + h * 0.5)
            if not (
                -margin < u < view.img.width + margin
                and -margin < v < view.img.height + margin
            ):
                continue
            vertices = mid + _CORNERS * (hx, hy, h / 2)
            objects.append((view.depth(mid), "toy", vertices))
    for _, kind, item in sorted(objects, key=lambda it: it[0], reverse=True):
        if kind == "body":
            _body(view, base, rot)
        elif kind == "leg":
            _draw_leg(view, item, legs[item])
        else:
            view.box(item, _TOY)
    if top:
        _target(view, base, goal)
    return view.finish()


def compose_scene(img, names, poses, boxes, goal):
    """Append two simulator-only views to a 1440×900 playback frame.

    Poses [link,7] are xyz,xyzw. Subtract the lane origin from their xyz
    values before calling. Boxes are [x,y,half_x,half_y,height]. The ground
    plane is z=0. Out-of-view goals use an arrow in the overhead panel.
    """
    if img.size != SIZE:
        raise ValueError("expected the 1440x900 playback canvas")
    out = Image.new("RGB", (1920, 900), None)
    out.paste(_BG, (1440, 0, 1920, 900))
    out.paste(img, (0, 0))
    d = ImageDraw.Draw(out)
    _label(d, 1440, 42, "SIMULATOR ONLY", _GOLD, 17, bold=True)
    _label(d, 1896, 42, "Excluded from policy", _GRAY, 15, anchor="rm")
    for y, end, num, title, detail in (
        (84, 560, "05", "Body motion", "Oblique view"),
        (576, 850, "06", "Nearby toys", "Top view"),
    ):
        d.rounded_rectangle((1440, y, 1896, end), 16, _PANEL, _LINE)
        _label(d, 1458, y + 26, num, _TEAL, 15, bold=True)
        _label(d, 1493, y + 26, title, size=20, bold=True)
        _label(d, 1875, y + 26, detail, _GRAY, 15, anchor="rm")
    links = _links(names, poses)
    legs = _articulation(links)
    if "BASELINK" not in links:
        for y in (325, 730):
            _label(d, 1668, y, "Body poses unavailable", _GRAY, 17, anchor="mm")
        return out
    out.paste(_project(links, legs, boxes, goal, top=False), (1461, 135))
    out.paste(_project(links, legs, boxes, goal, top=True), (1461, 630))
    _label(d, 1461, 499, "FOOT / WHEEL CENTRE HEIGHT", _GRAY, 14, bold=True)
    _label(d, 1875, 499, "cm", _GRAY, 15, anchor="rm")
    for i, leg in enumerate(_LEGS):
        z = f"{legs[leg][4][2] * 100:.1f}" if leg in legs else "--"
        _label(d, 1461 + i * 106, 532, leg, _TEAL, 15, bold=True)
        _label(d, 1493 + i * 106, 532, z, _WHITE, 18, bold=True)
    _label(d, 1440, 874, "10 cm grid   /   +X right, +Y up", _GRAY, 15)
    _label(d, 1896, 874, "Goal direction", _GOLD, 15, anchor="rm")
    return out
