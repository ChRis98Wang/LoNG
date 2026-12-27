"""One 1920x900 frame for interactive Play and MP4. All inputs are read-only."""

import numpy as np
from PIL import Image, ImageDraw

from .play_view import (
    _BG,
    _BLUE,
    _CLEARANCE,
    _GOLD,
    _GRAY,
    _HEIGHT,
    _LINE,
    _PANEL,
    _RISK,
    _TEAL,
    _WHITE,
    _crosshair,
    _empty,
    _heat,
    _label,
    _palette,
    _scale,
    _xy,
)

# Log Z gives the first two metres of the head camera more of the colour ramp.
Z_COLORS = _palette(
    "fff0ac", "ff9861", "ca506a", "7949a0", "395195", "167393", "145473"
)
EDGE = (99, 255, 237)
SIZE = (1920, 900)


def relief_edges(z, valid):
    """Outline nearby returns relative to a dominant plane in the *same* Z frame.

    For a pinhole camera, inverse depth on a plane is affine in image pixels.
    Fit a robust plane on a decimated copy and reject isolated noise. No simulator
    geometry, class labels, policy outputs, or previous frames are used.
    """
    y, x = np.nonzero(valid[::4, ::4])
    mask = np.zeros_like(valid)
    if len(x) < 80:
        return mask
    x, y = x * 4, y * 4
    values = z[y, x]
    design = np.column_stack((x, y, np.ones_like(x)))
    keep = np.ones(len(x), dtype=bool)
    for _ in range(3):
        coeff, _, rank, _ = np.linalg.lstsq(
            design[keep], 1.0 / values[keep], rcond=None
        )
        if rank != 3:
            return mask
        error = 1.0 - values * (design @ coeff)
        noise = np.median(np.abs(error))
        keep = np.abs(error) < max(0.025, 3.5 * noise)
        if keep.sum() < 60:
            return mask
    u, v, c = coeff
    pred = u * np.arange(z.shape[1]) + v * np.arange(z.shape[0])[:, None] + c
    mask[valid] = (1.0 - z[valid] * pred[valid]) > max(0.035, 5 * noise)

    def neighbors(m):
        pad = np.pad(m, 1)
        return sum(
            pad[i : i + m.shape[0], j : j + m.shape[1]].astype(np.uint8)
            for i in range(3)
            for j in range(3)
        )

    mask &= neighbors(mask) >= 4
    return mask & (neighbors(mask) < 9)


def depth_image(depth, lo, hi, contrast):
    z = np.asarray(depth, dtype=np.float32)
    if z.shape != (190, 288):
        raise ValueError("Expected axial ToF [190,288]")
    valid = np.isfinite(z) & (z > 0) & (z >= lo) & (z <= hi)
    if not valid.any():
        return None, 0.0, None
    low = max(lo, 1e-4)
    values = np.log(np.where(valid, z, low))
    pic = _heat(values, Z_COLORS, np.log(low), np.log(hi), valid)
    if contrast:
        rgb = np.asarray(pic).copy()
        rgb[relief_edges(z, valid)] = EDGE
        pic = Image.fromarray(rgb)
    return pic, valid.mean(), float(z[valid].min())


def _depth(img, d, depth, limits, age, stamp, contrast, pixel, interactive):
    _label(d, 1304, 93, "Head ToF", size=23, bold=True)
    _label(
        d, 1880, 94, "tof_main    /    288 × 190    /    10 Hz", _GRAY, 17, anchor="rm"
    )
    lo, hi = limits
    if depth is None:
        pic, valid, nearest = None, 0, None
    else:
        pic, valid, nearest = depth_image(depth, lo, hi, contrast)
    if pic is None:
        note = (
            "Waiting for delivered frame" if depth is None else "No valid depth returns"
        )
        _empty(d, (1304, 122, 1879, 501), note)
    else:
        img.paste(pic.resize((576, 380), Image.Resampling.NEAREST), (1304, 122))
    # Keep telemetry outside the raw pixel field, including its invalid region.
    _label(d, 1304, 527, f"{lo:g} m", _GRAY, 16)
    _scale(img, 1370, 527, 162, Z_COLORS)
    _label(d, 1544, 527, f"{hi:g} m", _GRAY, 16)
    _label(d, 1880, 527, "Log Z    /    Dark = no return", _GRAY, 15, anchor="rm")
    when = (
        "No frame"
        if age is None
        else f"Frame {round(stamp * 10) + 1}    /    {age * 1000:.0f} ms old"
    )
    _label(d, 1304, 561, when, _WHITE, 17, bold=True)
    note = f"Valid {valid:.1%}"
    if nearest is not None:
        note += f"    /    Near {nearest:.2f} m"
    _label(d, 1880, 561, note, _WHITE, 17, anchor="rm")
    mode = "Cyan edges from depth contrast" if contrast else "Raw depth colours"
    _label(d, 1304, 593, mode, _TEAL if contrast else _GRAY, 16)
    info = "D    toggle edges" if interactive else "Optical Z"
    if pixel is not None and depth is not None:
        x, y = pixel
        z = depth[y, x]
        val = (
            f"{z:.3f} m" if np.isfinite(z) and lo <= z <= hi and z > 0 else "no return"
        )
        info = f"({x}, {y})   {val}"
    _label(d, 1880, 593, info, _WHITE, 15, anchor="rm")


def _grid_and_nav(img, d, grid, nav, goal, distance, odom):
    _label(d, 1304, 657, "Actor terrain", size=19, bold=True)
    h, s = map(_xy, grid)
    valid = np.isfinite(h) & np.isfinite(s) & (s > 0)
    _label(d, 1544, 657, f"{valid.mean():.0%} valid", _TEAL, 15, anchor="rm")
    rgb = np.asarray(_heat(h, _HEIGHT, -0.04, 0.16, valid))
    shade = np.where(valid, 0.35 + 0.65 * s.clip(0, 1), 1)
    raster = Image.fromarray((rgb * shade[..., None]).astype("uint8"))
    img.paste(raster.resize((240, 180), Image.Resampling.NEAREST), (1304, 678))
    _label(d, 1304, 870, "-4", _GRAY, 14)
    _scale(img, 1331, 870, 151, _HEIGHT)
    _label(d, 1544, 870, "16 cm", _GRAY, 14, anchor="rm")
    d.line((1564, 650, 1564, 866), _LINE, 2)
    _label(d, 1586, 657, odom, _WHITE, 18, bold=True, limit=300)
    fix = nav.fix
    for i, (tag, xy, color) in enumerate(
        (
            ("Pose", nav.pose[:2].tolist(), _TEAL),
            ("UWB", fix.xy, _BLUE),
            ("Goal", goal, _GOLD),
        )
    ):
        y = 695 + i * 32
        _label(d, 1586, y, tag, color, 16, bold=True)
        value = f"{xy[0]:+.2f}   {xy[1]:+.2f} m" if xy is not None else "No fix"
        _label(d, 1880, y, value, _WHITE, 17, anchor="rm")
    state = "fusion" if nav.sensor.gain > 0 else "display"
    age = (
        ""
        if fix.age_s is None or not np.isfinite(fix.age_s)
        else f"   {fix.age_s * 1000:.0f} ms"
    )
    _label(
        d,
        1586,
        796,
        "UWB off"
        if fix.source == "off"
        else f"{fix.source.upper()}   {fix.status}   {state}{age}",
        _GRAY,
        15,
        limit=298,
    )
    _label(d, 1586, 826, f"Actor goal    {distance:.2f} m", _WHITE, 17)
    text = f"UWB offset   {float(nav.offset.norm()):.3f} m"
    if nav.reader:
        text += f"   drop {nav.reader.dropped}"
    _label(d, 1586, 857, text, _GRAY, 15, limit=298)


def _field(img, d, kind, scores, selected, support):
    label = {
        "risk": "Toy occupancy",
        "probability": "Landing risk",
        "clearance": "Foot clearance",
        "swing": "Landing + swing max",
        "pff15": "Path risk max",
    }.get(kind, "Prediction")
    _label(d, 712, 657, label, _WHITE, 20, bold=True)
    _label(d, 1244, 657, "MODEL OUTPUT", _GRAY, 14, bold=True, anchor="rm")
    if scores is None or not np.isfinite(scores).any():
        note = "No supported candidates yet" if support is not None else "No prediction"
        _empty(d, (712, 686, 1244, 859), note)
        return
    known = np.isfinite(scores)
    if kind == "risk":
        raster = _heat(_xy(scores), _RISK, 0, 1, _xy(known))
        img.paste(raster.resize((243, 180), Image.Resampling.NEAREST), (712, 687))
        _crosshair(d, 712 + round(8 * 243 / len(scores)), 777)
        _label(d, 980, 706, "Peak prediction", _GRAY, 16)
        _label(d, 980, 745, f"{scores[known].max():.1%}", _WHITE, 26, bold=True)
        _label(d, 980, 789, "+    Body origin", _GRAY, 16)
        _label(
            d,
            980,
            818,
            f"{scores.shape[0]} × {scores.shape[1]}    /    5 cm per cell",
            _GRAY,
            15,
        )
        _label(d, 981, 852, "0%", _TEAL, 16)
        _scale(img, 1018, 852, 157, _RISK)
        _label(d, 1244, 852, "100%", _GOLD, 16, anchor="rm")
        return
    clearance = kind == "clearance"
    colors, hi = (_CLEARANCE, 0.08) if clearance else (_RISK, 1.0)
    for i, (leg, score) in enumerate(
        zip(("FL", "FR", "RL", "RR"), scores, strict=True)
    ):
        x = 715 + i * 135
        tag = leg if support is None else f"{leg}  {support[i]}/25"
        _label(d, x + 53, 694, tag, _GRAY, 16, bold=True, anchor="mm")
        v = _xy(score.reshape(5, 5))
        field = np.asarray(_heat(v, colors, 0, hi, np.isfinite(v)))
        for r, c in np.ndindex(5, 5):
            a, b = x + c * 22, 714 + r * 22
            picked = selected is not None and selected[i] == c * 5 + 4 - r
            d.rounded_rectangle(
                (a, b, a + 19, b + 19),
                3,
                tuple(field[r, c]),
                _WHITE if picked else None,
                3,
            )
        if selected is not None:
            text = "Refused" if selected[i] < 0 else f"Pick #{selected[i]}"
            _label(
                d,
                x + 53,
                838,
                text,
                _GOLD if selected[i] < 0 else _WHITE,
                14,
                anchor="mm",
            )
    _label(d, 712, 865, "0 cm" if clearance else "0%", _GRAY, 15)
    _scale(img, 764, 865, 121, colors)
    _label(d, 898, 865, "8 cm" if clearance else "100%", _GRAY, 15)
    _label(d, 1244, 865, "3 cm pitch   /   +X right, +Y up", _GRAY, 14, anchor="rm")


def dashboard(
    *,
    view,
    course,
    backend,
    method,
    stage,
    episode,
    time_s,
    controls,
    depth,
    age,
    stamp,
    limits,
    contrast,
    grid,
    nav,
    goal,
    distance,
    odom,
    kind,
    scores,
    selected,
    support,
    supervised,
    layout,
    stats,
    pixel=None,
):
    img = Image.new("RGB", SIZE, _BG)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((17, 17, 23, 46), 3, _TEAL)
    _label(d, 36, 32, "LoNG", _WHITE, 27, bold=True)
    _label(d, 130, 33, "/   T1", _TEAL, 21, bold=True)
    _label(d, 222, 33, method, _WHITE, 20, bold=True, limit=500)
    _label(d, 748, 33, stage, _GRAY, 18, limit=282)
    _label(d, 1050, 33, f"EP {episode}     {time_s:.2f} s", _WHITE, 18, bold=True)
    _label(
        d,
        1900,
        33,
        controls or "50 Hz control    /    10 Hz ToF",
        _GRAY,
        16,
        anchor="rm",
    )
    for rect in ((1280, 64, 1904, 616), (692, 632, 1264, 884), (1280, 632, 1904, 884)):
        d.rounded_rectangle(rect, 13, _PANEL, _LINE)
    if view is not None:
        img.paste(view, (16, 64))
    else:
        _empty(d, (16, 64, 1264, 616), "Mesh rendering unavailable")
    img.paste(course, (16, 632))
    d.rounded_rectangle((34, 80, 360, 118), 9, _BG)
    _label(
        d,
        50,
        99,
        backend.upper()
        + "    /    T1-V2"
        + ("    /    MESH" if view is not None else ""),
        _TEAL,
        16,
        bold=True,
    )
    if supervised is False:
        d.rounded_rectangle((844, 80, 1246, 118), 9, _BG)
        _label(
            d,
            1229,
            99,
            "Empty stage at save  /  geometry loss off",
            _GOLD,
            16,
            anchor="rm",
        )
    details = [layout]
    if stats:
        details += [
            f"Contacts {stats['toy_events_mj']}   /   Peak {stats['peak_toy_normal_n']:.1f} N",
            f"Swing / impact   {stats['foot_swing_contacts']} / {stats['foot_impact_contacts']}",
        ]
        if "selected_tracked" in stats:
            details += [
                f"2 cm   {stats['selected_hits_2cm']}/{stats['selected_tracked']}",
                f"Rear clean   {int(stats['rear_selected_clean_hits_2cm'])}/{int(stats['rear_moving_touchdowns'])}",
            ]
        if "lock_refused" in stats:
            details += [
                f"Refused / missed   {stats['lock_refused']} / {stats['lock_missed']}"
            ]
    d.rectangle((16, 576, 1263, 615), _PANEL)
    _label(d, 37, 596, "      ·      ".join(details), _WHITE, 16, limit=1205)
    _depth(img, d, depth, limits, age, stamp, contrast, pixel, bool(controls))
    _grid_and_nav(img, d, grid, nav, goal, distance, odom)
    _field(img, d, kind, scores, selected, support)
    return img
