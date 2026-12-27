"""LoNG T1 playback canvas. Pure CPU rendering, no sensor or controller side effects."""

import math
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIZE = (1440, 900)
_BG, _PANEL, _LINE, _EMPTY = "#071420", "#0d2030", "#234053", "#07101b"
_WHITE, _GRAY, _TEAL, _BLUE, _GOLD = (
    "#eff8ff",
    "#aac1d2",
    "#53ead0",
    "#84bdff",
    "#ffc879",
)


def _palette(*colors):
    stops = np.array([tuple(bytes.fromhex(c)) for c in colors])
    ramp = np.linspace(0, len(stops) - 1, 256)
    return np.stack(
        [np.interp(ramp, np.arange(len(stops)), col) for col in stops.T], -1
    ).astype("uint8")


_DEPTH = _palette("ffdf85", "ff9a5b", "be5373", "705195", "32538c", "133352")
_HEIGHT = _palette("396dca", "205677", "228986", "6adfbc", "ffd376", "fd8462")
_RISK = _palette("185456", "20837a", "c6ae55", "ef894a", "f75460")
_CLEARANCE = _RISK[::-1]


@lru_cache(maxsize=12)
def _font(size, bold):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default(size=size)


def _label(
    draw, x, y, value, color=_WHITE, size=16, *, bold=False, anchor="lm", limit=None
):
    font = _font(size, bold)
    value = " ".join(str(value).split())
    if limit and draw.textlength(value, font=font) > limit:
        value = value[: limit // 4]
        while value and draw.textlength(value + "...", font=font) > limit:
            value = value[:-1]
        value += "..."
    draw.text((x, y), value, color, font=font, anchor=anchor)


def _empty(draw, bounds, label):
    x, y, u, v = bounds
    draw.rounded_rectangle(bounds, 8, _EMPTY)
    _label(draw, (x + u) / 2, (y + v) / 2, label, _GRAY, anchor="mm")


def _scale(img, x, y, width, colors):
    bar = Image.fromarray(np.ascontiguousarray(colors[None])).resize((width, 10))
    img.paste(bar, (x, y - 5))


@lru_cache(maxsize=1)
def _base():
    img = Image.new("RGB", SIZE, _BG)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((24, 22, 30, 60), 3, _TEAL)
    _label(d, 44, 41, "LoNG", _WHITE, 30, bold=True)
    _label(d, 156, 42, "/  T1", _TEAL, 22, bold=True)
    for idx, (x, y, w, title) in enumerate(
        (
            (24, 84, 612, "Head ToF"),
            (652, 84, 764, "Odometry & UWB"),
            (24, 576, 612, "Actor height grid"),
            (652, 576, 764, "Model prediction"),
        ),
        1,
    ):
        d.rounded_rectangle((x, y, x + w, 560 if y == 84 else 850), 16, _PANEL, _LINE)
        _label(d, x + 18, y + 26, f"0{idx}", _TEAL, 15, bold=True)
        _label(d, x + 53, y + 26, title, size=20, bold=True)
    _label(d, 42, 537, "Z  0.25 m", _GRAY, 15)
    _scale(img, 128, 537, 243, _DEPTH)
    _label(d, 381, 537, "6.0 m", _GRAY, 15)
    d.rectangle((488, 531, 501, 543), _EMPTY, _LINE)
    _label(d, 511, 537, "No return", _GRAY, 15)
    _label(d, 618, 603, "40 × 30   /   5 cm", _GRAY, 15, anchor="rm")
    _label(d, 322, 649, "HEIGHT   /   RELATIVE TO FLOOR", _GRAY, 14, bold=True)
    _scale(img, 322, 678, 290, _HEIGHT)
    for x, label, align in [
        (322, "-4 cm", "lm"),
        (380, "0", "mm"),
        (612, "+16 cm", "rm"),
    ]:
        _label(d, x, 702, label, _GRAY, 14, anchor=align)
    _label(d, 322, 789, "Dark cells have no support", _GRAY, 15)
    _label(d, 322, 818, "Right  +X forward   /   Up  +Y left", _GRAY, 15)
    return img


def _finite(x):
    return x is not None and np.isfinite(x).all()


def _heat(values, colors, lo, hi, valid):
    v = np.where(valid, values, lo)
    out = colors[np.clip((v - lo) * (255.0 / (hi - lo)), 0, 255).astype("uint8")]
    out[~valid] = tuple(bytes.fromhex(_EMPTY[1:]))
    return Image.fromarray(out)


def _xy(values):
    """Convert spatial axes (+X forward, +Y left) into rows up and columns right."""
    return np.asarray(values).T[::-1]


def _sensors(img, d, depth, grid, age, time_s):
    stamp = "288 × 190   /   10 Hz"
    if _finite(age):
        stamp += f"   /   t={time_s - age:.2f} s   /   age {age * 1000:.0f} ms"
    _label(
        d,
        618,
        111,
        stamp,
        _GOLD if _finite(age) and age > 0.30 else _GRAY,
        15,
        anchor="rm",
    )
    if depth is None:
        _empty(d, (42, 135, 617, 514), "Depth unavailable")
    else:
        z = np.asarray(depth, dtype=float)
        if z.shape != (190, 288):
            raise ValueError("expected axial ToF [190,288] in metres")
        valid = np.isfinite(z) & (z >= 0.25) & (z <= 6)
        if valid.any():
            img.paste(
                _heat(z, _DEPTH, 0.25, 6, valid).resize(
                    (576, 380), Image.Resampling.NEAREST
                ),
                (42, 135),
            )
        else:
            _empty(d, (42, 135, 617, 514), "No valid depth samples")
    if grid is None:
        _empty(d, (42, 634, 297, 825), "Grid unavailable")
        return
    grid = np.asarray(grid, dtype=float)
    if grid.shape != (2, 40, 30):
        raise ValueError("expected actor height and support [2,40,30]")
    heights, support = map(_xy, grid)
    valid = np.isfinite(heights) & np.isfinite(support) & (support > 0)
    rgb = np.asarray(_heat(heights, _HEIGHT, -0.04, 0.16, valid))
    shade = np.where(valid, 0.35 + 0.65 * support.clip(0, 1), 1)
    raster = Image.fromarray((rgb * shade[..., None]).astype("uint8"))
    img.paste(raster.resize((256, 192), Image.Resampling.NEAREST), (42, 634))
    _label(d, 322, 748, f"{valid.mean():.1%}", _TEAL, 26, bold=True)
    _label(d, 436, 749, "supported cells", _WHITE, 16)


def _robot(d, x, y, angle):
    """Rotating symbolic T1, independent of world scale."""
    c, s = math.cos(angle), math.sin(angle)

    def point(a, b):
        return round(x + a * c - b * s), round(y - a * s - b * c)

    for a in (-10, 10):
        for b in (-11, 11):
            d.line((point(a, b * 0.6), point(a, b)), _TEAL, 3)
            d.line((point(a - 4, b), point(a + 4, b)), _WHITE, 4)
    d.polygon(
        [point(-13, -7), point(12, -7), point(16, 0), point(12, 7), point(-13, 7)],
        _TEAL,
    )
    d.line((point(7, -5), point(7, 5)), _PANEL, 3)
    d.polygon([point(20, -6), point(29, 0), point(20, 6)], _TEAL)


def _route(d, pose, goal, trail, uwb, source, used, age, status):
    estimate = np.asarray(pose)[:3] if pose is not None else None
    goal = np.asarray(goal)[:2] if goal is not None else None
    uwb = np.asarray(uwb)[:2] if uwb is not None else None
    history = np.asarray(trail, dtype=float).reshape(-1, 2)
    history = history[np.isfinite(history).all(1)]
    mode = "FUSED" if used else "MONITOR ONLY"
    if not _finite(uwb):
        mode = "NO FIX"
    if status and str(status).upper() != mode:
        mode += "   /   " + str(status).upper()
    if _finite(age):
        mode += f"   /   {age * 1000:.0f} ms"
    _label(
        d,
        1398,
        111,
        f"UWB   /   {source}   /   {mode}",
        _BLUE if _finite(uwb) else _GOLD,
        15,
        anchor="rm",
        limit=447,
    )
    d.rounded_rectangle((670, 135, 1398, 457), 8, _EMPTY)
    points = [p[:2] for p in (estimate, goal, uwb) if _finite(p)]
    if points or len(history):
        all_xy = np.concatenate((np.asarray(points).reshape(-1, 2), history))
        lo, hi = all_xy.min(0), all_xy.max(0)
        zoom = min(612 / max(2.0, hi[0] - lo[0]), 225 / max(0.8, hi[1] - lo[1]))
        x0, y0 = (lo + hi) / 2

        def pixel(p):
            return round(1034 + (p[0] - x0) * zoom), round(296 - (p[1] - y0) * zoom)

        tick = 0.25
        while tick * zoom < 52:
            tick *= 2
        for i in range(-8, 9):
            x = pixel((tick * (i + round(x0 / tick)), y0))[0]
            y = pixel((x0, tick * (i + round(y0 / tick))))[1]
            if 678 <= x <= 1392:
                d.line((x, 142, x, 449), "#142a3a")
            if 143 <= y <= 450:
                d.line((678, y, 1390, y), "#142a3a")
        _label(d, 685, 156, f"FIXED FRAME    /    {tick:g} m per square", _GRAY, 14)
        _label(d, 1382, 156, "+X right     +Y up", _GRAY, 14, anchor="rm")
        if len(history) > 1:
            d.line([pixel(p) for p in history], _TEAL, 3)
        if _finite(goal):
            x, y = pixel(goal)
            d.ellipse((x - 11, y - 11, x + 11, y + 11), outline=_GOLD, width=3)
            d.ellipse((x - 4, y - 4, x + 4, y + 4), _GOLD)
        if _finite(estimate):
            _robot(d, *pixel(estimate), estimate[2])
        if _finite(uwb):
            x, y = pixel(uwb)
            d.ellipse((x - 14, y - 14, x + 14, y + 14), outline=_BLUE, width=2)
            d.line((x - 20, y, x + 20, y), _BLUE, 2)
            d.line((x, y - 20, x, y + 20), _BLUE, 2)
    else:
        _empty(d, (670, 135, 1398, 457), "No coordinates available")
    for x, tag, coords, color in (
        (674, "ESTIMATE", estimate, _TEAL),
        (918, "UWB FIX", uwb, _BLUE),
        (1162, "GOAL", goal, _GOLD),
    ):
        _label(d, x, 485, tag + "    X / Y  (m)", color, 14, bold=True)
        value = (
            f"{coords[0]:+.3f}   {coords[1]:+.3f}" if _finite(coords) else "Unavailable"
        )
        _label(d, x, 525, value, _WHITE, 21, bold=True)


def _crosshair(d, x, y):
    d.line((x - 6, y, x + 6, y), _WHITE, 2)
    d.line((x, y - 6, x, y + 6), _WHITE, 2)


def _prediction(img, d, risk, kind, selected, supervised):
    names = {
        "probability": "Landing",
        "clearance": "Clearance",
        "swing": "Landing + swing max",
        "pff15": "Path hazard max",
        "risk": "Toy occupancy",
    }
    if risk is None:
        _empty(d, (670, 634, 1398, 828), "No field output for this frame")
        return
    if kind not in names:
        raise ValueError("specify probability, clearance, swing, pff15 or risk")
    badge = (
        "supervision unknown"
        if supervised is None
        else ("geometry supervised" if supervised else "no geometry supervision")
    )
    _label(
        d,
        1398,
        604,
        f"{names[kind]}   /   {badge}",
        _TEAL if supervised else _GOLD,
        15,
        anchor="rm",
        limit=463,
    )
    values = np.asarray(risk, dtype=float)
    known = np.isfinite(values)
    if not known.any():
        _empty(d, (670, 634, 1398, 828), "Prediction unavailable")
        return
    if kind == "risk":
        if values.shape not in ((27, 20), (40, 30)):
            raise ValueError("expected spatial risk [27,20] or [40,30]")
        crop = values.shape == (27, 20)
        width = 257 if crop else 256
        raster = _heat(_xy(values), _RISK, 0, 1, _xy(known))
        img.paste(raster.resize((width, 190), Image.Resampling.NEAREST), (672, 636))
        # The map origin is 8 cells from the back of both fields.
        _crosshair(d, 672 + round(8 * width / len(values)), 731)
        _label(d, 960, 648, "PEAK PREDICTION", _GRAY, 14, bold=True)
        _label(d, 960, 687, f"{values[known].max():.1%}", _WHITE, 26, bold=True)
        _label(d, 960, 728, "+  Base origin     /     +X forward to right", _GRAY, 15)
        _label(
            d,
            960,
            757,
            f"{len(values)} × {values.shape[1]} cells     /     5 cm per cell",
            _GRAY,
            15,
        )
        _scale(img, 1012, 801, 302, _RISK)
        _label(d, 960, 801, "0%", _TEAL)
        _label(d, 1394, 801, "100%", _GOLD, anchor="rm")
        return
    if values.shape not in ((4, 25), (4, 5, 5)):
        raise ValueError("expected per-leg predictions [4,25] or [4,5,5]")
    scores, known = values.reshape(4, 5, 5), known.reshape(4, 5, 5)
    clearance = kind == "clearance"
    colors, end = (_CLEARANCE, 0.08) if clearance else (_RISK, 1.0)
    for leg, name in enumerate(("FL", "FR", "RL", "RR")):
        panel_x = 690 + leg * 183
        _label(d, panel_x + 60, 641, name, _WHITE, 15, bold=True, anchor="mm")
        choice = -1 if selected is None else int(selected[leg])
        colors_xy = np.asarray(_heat(_xy(scores[leg]), colors, 0, end, _xy(known[leg])))
        for row, col in np.ndindex(5, 5):
            left, top = panel_x + col * 24, 658 + row * 24
            d.rounded_rectangle(
                (left, top, left + 21, top + 21), 4, tuple(colors_xy[row, col])
            )
            if choice == col * 5 + 4 - row:
                d.rounded_rectangle(
                    (left, top, left + 21, top + 21), 4, outline=_WHITE, width=3
                )
        if selected is not None:
            label = "Refused" if choice < 0 else f"Pick #{choice}"
            _label(
                d,
                panel_x + 60,
                793,
                label,
                _WHITE if choice >= 0 else _GOLD,
                14,
                anchor="mm",
            )
    _label(d, 678, 825, "0 cm" if clearance else "0%", _WHITE, 14)
    _scale(img, 728, 825, 188, colors)
    _label(d, 929, 825, "8 cm" if clearance else "100%", _WHITE, 14)
    _label(d, 1395, 825, "3 cm pitch   /   Right +X    Up +Y", _GRAY, 14, anchor="rm")


def render_frame(
    *,
    depth=None,
    grid=None,
    pose=None,
    goal=None,
    trail=(),
    uwb=None,
    uwb_source="unavailable",
    uwb_used=False,
    uwb_age_s=None,
    uwb_status="",
    risk=None,
    risk_kind="none",
    supervised=None,
    selected=None,
    time_s=0.0,
    method="",
    stage="",
    status="",
    frame_age_s=None,
    episode=1,
    paused=False,
    controls="",
):
    """Render one RGB frame from already aligned CPU telemetry.

    Pass the delivered axial depth in metres [190,288] and the actual actor
    grid [2,40,30]. Pose [x,y,yaw], goal, trail and UWB share a fixed XY frame
    in metres. Candidate [4,25] indices are x-major. Pass physical clearance
    in metres or probabilities, never raw logits. Omit unavailable inputs.
    """
    img = _base().copy()
    d = ImageDraw.Draw(img)
    _label(d, 243, 42, method or "Policy playback", _WHITE, 21, bold=True, limit=505)
    _label(d, 786, 42, str(stage).upper(), _GRAY, 16, limit=200)
    _label(d, 1010, 42, f"EP {episode}", _GRAY, 16)
    _label(d, 1235, 42, f"{time_s:.2f} s", _WHITE, 21, bold=True, anchor="rm")
    accent = _GOLD if paused else _TEAL
    d.rounded_rectangle((1259, 22, 1416, 62), 18, "#182f40", _LINE)
    d.ellipse((1279, 37, 1289, 47), accent)
    _label(d, 1301, 42, "PAUSED" if paused else "PLAYING", accent, 16, bold=True)
    _sensors(img, d, depth, grid, frame_age_s, time_s)
    _route(d, pose, goal, trail, uwb, uwb_source, uwb_used, uwb_age_s, uwb_status)
    _prediction(img, d, risk, risk_kind, selected, supervised)
    _label(d, 24, 874, status, _GRAY, 15, limit=870)
    _label(d, 1416, 874, controls, _TEAL, 15, anchor="rm", limit=495)
    return img
