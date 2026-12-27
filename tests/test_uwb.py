import numpy as np
import pytest

from long_t1.uwb import UWB


def test_off_and_latency_compensated_simulation():
    assert UWB().step(0, None).source == "off"
    stream = UWB("sim", noise_m=0, latency_s=0.12, gain=1)
    ticks = np.arange(21) * 0.02
    fixes = [stream.step(t, (t, -t), (t, -t)) for t in ticks]
    assert [i for i, fix in enumerate(fixes) if fix.fresh] == [6, 11, 16]
    assert all(f.source == "sim" and f.correction == (0, 0) for f in fixes)
    assert all(f.xy is None for f in fixes[:6])
    assert fixes[11].xy == pytest.approx((0.1, -0.1))
    assert fixes[12].status == "held" and fixes[12].age_s == pytest.approx(0.14)
    stream.reset()
    assert stream.step(0, (0, 0), (0, 0)).status == "waiting"


def test_delayed_corrections_are_not_double_counted():
    stream = UWB("sim", noise_m=0, latency_s=0.20, gain=1, max_step_m=0.2)
    shift = 0.0
    corrections = []
    for tick in range(31):
        t = tick / 50
        fix = stream.step(t, (t + shift, 0), (t + 0.1, 0))
        shift += fix.correction[0]
        corrections.append(fix.correction[0])
    assert corrections[10] == pytest.approx(0.1)
    np.testing.assert_allclose(corrections[11:], 0, atol=1e-14)


def test_csv_timestamp_interpolation_norm_limit_and_invalid_fixes(tmp_path):
    path = tmp_path / "fixes.csv"
    path.write_text(
        "t_s,x_m,y_m,quality\n"
        "0.01,0.31,0.4,1\n"
        "0.06,0.1,0.2,0.02\n"
        "0.08,nan,0.2,1\n"
        "0.10,3,4,0.9\n"
        "0.12,0.138,0.024,1\n"
    )
    stream = UWB("csv", csv_path=path, gain=1, max_step_m=0.03)
    assert stream.step(0, (0, 0)).xy is None
    f = stream.step(0.02, (0.02, 0))
    assert f.fresh and f.source == "csv" and f.xy == (0.31, 0.4)
    assert f.correction == pytest.approx((0.018, 0.024))
    for i, status in enumerate(
        ("held", "low_quality", "invalid", "outlier", "fresh"), start=2
    ):
        f = stream.step(i / 50, (i / 50 + 0.018, 0.024))
        assert f.status == status
        assert f.correction == pytest.approx((0, 0))
        if status in ("low_quality", "invalid", "outlier"):
            assert f.xy is None
    expired = stream.step(0.50, (0.5, 0))
    assert expired.xy is None and expired.status == "stale" and not expired.fresh


def test_csv_defaults_display_only_and_does_not_use_truth(tmp_path):
    path = tmp_path / "fixes.csv"
    path.write_text("t_s,x_m,y_m\n0,0.25,0.15\n0.11,0.35,0.20\n")
    stream = UWB("csv", csv_path=path)
    for _ in range(2):
        f = stream.step(0, (0, 0), truth_xy=(100, 200))
        assert f.xy == (0.25, 0.15) and f.correction == (0, 0)
        assert stream.step(0.10, (0, 0)).xy == (0.25, 0.15)
        assert stream.step(0.12, (0, 0)).xy == (0.35, 0.20)
        with pytest.raises(ValueError):
            stream.step(0.10, (0, 0))
        stream.reset()


@pytest.mark.parametrize("times", ["nan", "-1", "0.1", "0.05"])
def test_bad_csv_clock_rejected(tmp_path, times):
    path = tmp_path / "fixes.csv"
    path.write_text(f"t_s,x_m,y_m\n0.1,0,0\n{times},0,0\n")
    with pytest.raises(ValueError):
        UWB("csv", csv_path=path)


@pytest.mark.parametrize(
    "kwargs", [{"noise_m": -1}, {"gain": 2}, {"max_age_s": 0}, {"latency_s": np.nan}]
)
def test_bad_configuration_rejected(kwargs):
    with pytest.raises(ValueError):
        UWB(**kwargs)


@pytest.mark.parametrize("mode", ["stream", "csv"])
def test_localised_xy_transformed_before_innovation_and_display(mode, tmp_path):
    path = None
    if mode == "csv":
        path = tmp_path / "world.csv"
        path.write_text("t_s,x_m,y_m\n0.01,9.8,-19.9\n")
    sensor = UWB(mode, csv_path=path, origin_xy=(10, -20), yaw_deg=90, gain=0.5)
    if mode == "stream":
        assert sensor.push(0.01, 9.8, -19.9)
    assert sensor.step(0.0, (0.08, 0.21)).status == "waiting"
    fix = sensor.step(0.02, (0.10, 0.21))
    assert fix.source == mode and fix.fresh
    assert fix.xy == pytest.approx((0.1, 0.2))
    assert fix.correction == pytest.approx((0.005, -0.005))


def test_live_stream_monotonic_no_lookahead_and_episode_boundary():
    sensor = UWB("stream")
    assert sensor.push(0.0, 0.1, 0.0)
    assert sensor.push(0.06, 0.2, 0.0, 0.1)
    assert sensor.push(0.10, 0.3, 0.0, quality=0.9)
    assert not sensor.push(0.09, 0.7, 0.0)
    assert not sensor.push(0.10, 0.7, 0.0)
    assert sensor.step(0.0, (0, 0)).xy == (0.1, 0.0)
    assert sensor.step(0.04, (0, 0)).status == "held"
    assert sensor.step(0.06, (0, 0)).status == "low_quality"
    assert sensor.step(0.08, (0, 0)).xy is None
    assert sensor.step(0.10, (0, 0)).xy == (0.3, 0.0)
    assert sensor.push(0.12, 0.4, 0.1)
    sensor.reset()
    assert sensor.push(0.0, -0.1, 0.0)
    assert sensor.step(0, (0, 0)).xy == (-0.1, 0.0)
    assert sensor.step(0.12, (0, 0)).xy == (-0.1, 0.0)
    assert sensor.step(0.38, (0, 0)).status == "stale"


def test_stream_delayed_arrival_and_bad_input():
    sensor = UWB("stream", gain=1)
    assert sensor.step(0, (0, 0)).status == "waiting"
    assert sensor.step(0.5, (0.5, 0)).status == "waiting"
    assert not sensor.push(0.05, 0.05, 0)
    assert not sensor.push(0.25, np.nan, 0)
    assert not sensor.push(0.25, 0, 0, "missing")
    assert not sensor.push(np.inf, 0, 0)
    assert sensor.push(0.25, 0.25, 0)
    assert sensor.step(0.52, (0.52, 0)).correction == pytest.approx((0, 0))
    with pytest.raises(ValueError):
        UWB().push(0, 0, 0)
    with pytest.raises(ValueError):
        UWB("stream", yaw_deg=np.inf)
    with pytest.raises(ValueError):
        UWB("stream", origin_xy=(0.0,))
