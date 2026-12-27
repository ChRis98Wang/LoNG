"""Render synthetic arrays. No simulator, display or saved movie required."""

import numpy as np
import pytest

pytest.importorskip("PIL")
from long_t1.play_view import _DEPTH, _RISK, SIZE, render_frame


def test_missing_panels_are_independent_and_no_previous_frame_is_reused():
    frame = render_frame()
    assert frame.mode == "RGB" and frame.size == SIZE == (1440, 900)
    baseline = frame.tobytes()
    frame.putpixel((0, 0), (255, 255, 255))
    assert render_frame().tobytes() == baseline
    empty = render_frame(
        depth=np.full((190, 288), np.nan), uwb=(np.nan, 0.4), paused=True
    )
    assert empty.tobytes() != baseline
    assert render_frame().tobytes() == baseline


def test_native_axial_tof_and_xy_orientation():
    z = np.full((190, 288), np.nan)
    z[0, 0], z[-1, -1] = 0.25, 6.0
    grid = np.zeros((2, 40, 30))
    grid[:, -1, -1] = (0.16, 1)
    risk = np.zeros((27, 20))
    risk[-1, -1] = 1
    frame = render_frame(
        depth=z, grid=grid, risk=risk, risk_kind="risk", supervised=False
    )
    assert frame.getpixel((42, 135)) == tuple(_DEPTH[0])
    assert frame.getpixel((617, 514)) == tuple(_DEPTH[-1])
    assert frame.getpixel((297, 634)) != frame.getpixel((42, 825))
    assert frame.getpixel((928, 636)) == tuple(_RISK[-1])
    assert frame.getpixel((672, 825)) == tuple(_RISK[0])
    with pytest.raises(ValueError, match="axial ToF"):
        render_frame(depth=z.T)


def test_fixes_and_state_do_not_change_sensor_or_prediction_panels():
    pose = (1, -0.1, np.pi)
    opts = {
        "goal": (3.27, 0.3),
        "pose": pose,
        "trail": np.array([[0.0, 0.0], pose[:2]]),
    }
    a = render_frame(**opts)
    b = render_frame(
        **opts, uwb=(1.1, 0.2), uwb_source="sim", uwb_status="rejected", uwb_age_s=0.1
    )
    c = render_frame(
        **opts, uwb=(1.1, 0.2), uwb_source="sim", uwb_used=True, uwb_age_s=0.1
    )
    aa, bb, cc = map(np.asarray, (a, b, c))
    assert not np.array_equal(aa, bb)
    assert not np.array_equal(bb, cc)
    assert np.array_equal(aa[:, :652], bb[:, :652]) and np.array_equal(
        aa[576:], bb[576:]
    )


@pytest.mark.parametrize("method", ["swing", "probability", "clearance", "pff15"])
def test_per_foot_scores_selection_and_supervision(method):
    field = np.zeros((4, 25))
    field[0, 24] = 0.08 if method == "clearance" else 1
    field[1, 16] = np.nan
    a = render_frame(
        risk_kind=method, risk=field, selected=[24, -1, 0, 12], supervised=True
    )
    b = render_frame(risk_kind=method, risk=field.reshape(4, 5, 5), supervised=False)
    assert not np.array_equal(np.asarray(a)[580:630], np.asarray(b)[580:630])
    assert b.getpixel((796, 668)) == tuple(_RISK[0 if method == "clearance" else -1])
    assert a.getpixel((796, 658)) != b.getpixel((796, 658))
