"""Read-only simulator geometry. Nothing here is an actor observation."""

import math

import numpy as np
from PIL import Image, ImageDraw

from .play_view import _font

INK, BG, GRID = "#071420", "#0c2232", "#203e50"
WHITE, MUTED, CYAN = "#e9f6ff", "#99b8cb", "#53ead0"
TOY, HIT, GOAL, LOCK = "#fb9d62", "#ff355c", "#ffd568", "#8fc8ff"


def render_course(
    boxes,
    goal,
    pose,
    feet,
    *,
    touching=(),
    locks=None,
    size=(800, 190),
    parts_per_toy=1,
):
    """Draw a course and a magnified foot view with identical axis orientation.

    All coordinates are in the same lane frame (metres, radians). Toy IDs in
    touching are zero-based after removing padding and grouping neighbouring
    parts into logical toys. Display labels start at 1.
    Unknown foot points and locks are omitted, never replaced by the origin.
    """
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 5)
    boxes = boxes[np.isfinite(boxes).all(1) & (boxes[:, 2:] > 0).all(1)]
    if parts_per_toy not in (1, 2) or len(boxes) % parts_per_toy:
        raise ValueError("Expected complete toy footprints")
    toys = boxes.reshape(-1, parts_per_toy, 5)
    hits = set(() if touching is None else touching).intersection(range(len(toys)))
    goal = np.asarray(goal, dtype=float).ravel()
    pose = np.asarray(pose, dtype=float).ravel()
    points = (
        np.full((4, 2), np.nan)
        if feet is None
        else np.asarray(feet, dtype=float)[:, :2]
    )
    locks = (
        np.full((4, 2), np.nan)
        if locks is None
        else np.asarray(locks, dtype=float)[:, :2]
    )
    w, h = size
    wide = w >= 2 * h
    img = Image.new("RGB", size, INK)
    d = ImageDraw.Draw(img)

    def label(x, y, s, color=WHITE, px=12, anchor="lm", bold=False):
        d.text(
            (x, y),
            s,
            color,
            font=_font(px, bold),
            anchor=anchor,
            stroke_width=1,
            stroke_fill=INK,
        )

    label(10, 15, "SIM TRUTH", CYAN, 13, bold=True)
    label(111, 15, f"TOYS  {len(toys)}", TOY, 13, bold=True)
    if touching is not None:
        label(206, 15, f"TOUCH  {len(hits)}", HIT if hits else MUTED, 13, bold=True)
    label(w - 10, 15, "+X right   /   +Y up", MUTED, 12, "rm")
    # Keep a fixed frame for the default T1 lane. Expand only for custom layouts.
    xmin, xmax, yhalf = -0.55, 3.88, 0.76
    if len(boxes):
        xmin = min(xmin, (boxes[:, 0] - boxes[:, 2]).min() - 0.10)
        xmax = max(xmax, (boxes[:, 0] + boxes[:, 2]).max() + 0.10)
        yhalf = max(yhalf, (np.abs(boxes[:, 1]) + boxes[:, 3]).max() + 0.1)
    valid_goal = len(goal) >= 2 and np.isfinite(goal[:2]).all()
    if valid_goal:
        xmin, xmax, yhalf = (
            min(xmin, goal[0] - 0.28),
            max(xmax, goal[0] + 0.28),
            max(yhalf, abs(goal[1]) + 0.25),
        )
    valid_pose = len(pose) >= 3 and np.isfinite(pose[:3]).all()
    if wide:
        split = round(0.61 * w)
        viewports = ((5, 30, split - 6, h - 5), (split, 30, w - 5, h - 5))
    else:
        split = round(0.49 * h)
        viewports = ((5, 30, w - 5, split - 5), (5, split, w - 5, h - 5))

    for zoom, (x0, y0, x1, y1) in enumerate(viewports):
        width, height = x1 - x0, y1 - y0
        canvas = Image.new("RGB", (width, height), BG)
        d = ImageDraw.Draw(canvas)
        if zoom and not valid_pose:
            label(width // 2, height // 2, "No body pose", MUTED, 14, "mm")
            img.paste(canvas, (x0, y0))
            continue
        if zoom:
            cx, cy = pose[:2]
            scale = min(width / 1.20, height / 0.98)
            grid = 0.10
        else:
            cx, cy = (xmax + xmin) / 2, 0.0
            scale = min(width / (xmax - xmin), height / (2 * yhalf))
            grid = 0.50

        def pixel(x, y, width=width, height=height, cx=cx, cy=cy, scale=scale):
            return round(width / 2 + (x - cx) * scale), round(
                height / 2 - (y - cy) * scale
            )

        for k in range(
            math.floor((cx - width / 2 / scale) / grid),
            math.ceil((cx + width / 2 / scale) / grid),
        ):
            x = pixel(k * grid, 0)[0]
            d.line((x, 0, x, height), GRID if k else "#436079")
        for k in range(
            math.floor((cy - height / 2 / scale) / grid),
            math.ceil((cy + height / 2 / scale) / grid),
        ):
            y = pixel(0, k * grid)[1]
            d.line((0, y, width, y), GRID if k else "#436079")
        if valid_goal:
            gx, gy = pixel(*goal[:2])
            radius = max(5, round(0.14 * scale))
            d.ellipse(
                (gx - radius, gy - radius, gx + radius, gy + radius),
                outline=GOAL,
                width=2,
            )
            d.ellipse((gx - 2, gy - 2, gx + 2, gy + 2), fill=GOAL)
            if not zoom:
                label(gx, gy, "GOAL", GOAL, 11, "mm", True)
        for i, parts in enumerate(toys):
            contact = i in hits
            visible = []
            for x, y, hx, hy, _ in parts:
                a, b = pixel(x - hx, y + hy)
                u, v = pixel(x + hx, y - hy)
                if u < 0 or a >= width or v < 0 or b >= height:
                    continue
                d.rectangle((a, b, u, v), HIT if contact else TOY)
                if contact:
                    d.rectangle((a - 2, b - 2, u + 2, v + 2), outline=WHITE, width=2)
                visible.append((a, b, u, v))
            if not visible:
                continue
            if not zoom and (len(toys) <= 12 or contact):
                a, b, u, _ = min(visible, key=lambda rect: rect[1])
                label((a + u) // 2, b - 8, str(i + 1), WHITE, 11, "mm", True)
            elif zoom:
                for a, b, u, v in visible:
                    if u - a >= 9 * len(str(i + 1)) and v - b >= 13:
                        label(
                            (a + u) // 2,
                            (b + v) // 2,
                            str(i + 1),
                            WHITE,
                            11,
                            "mm",
                            True,
                        )
                        break
        if valid_pose:
            x, y, theta = pose[:3]
            c, s = math.cos(theta), math.sin(theta)

            def local(dx, dy, pixel=pixel, x=x, y=y, c=c, s=s):
                return pixel(x + dx * c - dy * s, y + dx * s + dy * c)

            # Outline rather than opaque fill so obstacles under the belly remain visible.
            corners = [
                local(dx, dy)
                for dx, dy in (
                    (0.21, 0.10),
                    (0.21, -0.10),
                    (-0.21, -0.10),
                    (-0.21, 0.10),
                    (0.21, 0.10),
                )
            ]
            d.line(corners, CYAN, width=2)
            d.polygon([local(0.18, 0), local(0.035, 0.06), local(0.035, -0.06)], CYAN)
            for leg, foot, lock in zip(
                ("FL", "FR", "RL", "RR"), points, locks, strict=True
            ):
                if np.isfinite(lock).all():
                    lx, ly = pixel(*lock)
                    r = 6 if zoom else 4
                    d.line((lx - r, ly, lx + r, ly), LOCK, 2)
                    d.line((lx, ly - r, lx, ly + r), LOCK, 2)
                if not np.isfinite(foot).all():
                    continue
                fx, fy = pixel(*foot)
                r = 4 if zoom else 3
                d.ellipse((fx - r, fy - r, fx + r, fy + r), WHITE, outline=INK)
                if zoom:
                    right = fx >= width / 2
                    label(
                        fx + (7 if right else -7),
                        fy,
                        leg,
                        WHITE,
                        12,
                        "lm" if right else "rm",
                        True,
                    )
        label(
            8,
            12,
            "FEET   /   10 cm grid" if zoom else "COURSE   /   50 cm grid",
            MUTED,
            11,
        )
        if zoom:
            label(
                width - 8,
                height - 12,
                "+  Lock" if np.isfinite(locks).all(1).any() else "Foot centres",
                LOCK,
                11,
                "rm",
            )
        elif not len(boxes):
            label(width // 2, height // 2, "EMPTY COURSE", MUTED, 13, "mm", True)
        img.paste(canvas, (x0, y0))
    return img
