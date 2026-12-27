"""Optional, single-robot position fixes for playback.

CSV and stream coordinates are localized base XY in metres after upstream
tag lever-arm calibration. Set origin_xy and yaw_deg to the initial robot
pose in the UWB frame. Timestamps are seconds from one synced episode start.
This adapter supplies no heading, depth, contact information or policy features.
"""

import csv
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class UWBFix:
    """A displayed fix may be held between packets. Apply correction once per step."""

    source: str
    xy: tuple[float, float] | None = None
    age_s: float | None = None
    fresh: bool = False
    status: str = "off"
    correction: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True)
class _Packet:
    stamp: float
    xy: tuple[float, float]
    quality: float = 1.0


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return math.nan


def _load_csv(path):
    packets = []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"t_s", "x_m", "y_m"}.issubset(reader.fieldnames or ()):
            raise ValueError("Expected UWB CSV columns t_s,x_m,y_m[,quality]")
        for row in reader:
            t = _number(row["t_s"])
            if not math.isfinite(t) or t < 0 or (packets and t <= packets[-1].stamp):
                raise ValueError(
                    f"Expected increasing nonnegative UWB time at CSV line {reader.line_num}"
                )
            xy = _number(row["x_m"]), _number(row["y_m"])
            packets.append(_Packet(t, xy, _number(row.get("quality", 1.0))))
    if not packets:
        raise ValueError("Empty UWB recording")
    return packets


class UWB:
    """50 Hz consumer for synthetic, recorded or streamed position fixes.

    A gain of zero leaves odometry untouched. The caller must apply any returned
    translation before the next tick. CSV and stream data have no added latency.
    A rejected delivered packet invalidates the fix until a new one passes.
    """

    def __init__(
        self,
        mode="off",
        *,
        csv_path=None,
        origin_xy=(0.0, 0.0),
        yaw_deg=0.0,
        noise_m=0.03,
        latency_s=0.10,
        max_age_s=0.35,
        min_quality=0.5,
        gain=0.0,
        max_step_m=0.03,
        reject_m=0.75,
        seed=0,
    ):
        if mode not in ("off", "sim", "csv", "stream"):
            raise ValueError("UWB mode must be off, sim, csv or stream")
        if (csv_path is not None) != (mode == "csv"):
            raise ValueError("Provide csv_path only for UWB csv mode")
        if not all(
            math.isfinite(v)
            for v in (
                noise_m,
                latency_s,
                max_age_s,
                min_quality,
                gain,
                max_step_m,
                reject_m,
            )
        ):
            raise ValueError("UWB settings must be finite")
        if noise_m < 0 or latency_s < 0 or min(max_age_s, max_step_m, reject_m) <= 0:
            raise ValueError(
                "UWB noise and latency must be nonnegative, gates positive"
            )
        if not (0 <= min_quality <= 1 and 0 <= gain <= 1):
            raise ValueError(
                "UWB quality threshold and correction gain must be in [0, 1]"
            )
        origin = np.asarray(origin_xy, dtype=np.float64)
        yaw = math.radians(_number(yaw_deg))
        if (
            origin.shape != (2,)
            or not np.isfinite(origin).all()
            or not math.isfinite(yaw)
        ):
            raise ValueError("Expected a finite UWB origin_xy pair and yaw_deg")
        self._origin = tuple(map(float, origin))
        self._cos, self._sin = math.cos(yaw), math.sin(yaw)
        self.mode = mode
        self.gain, self.max_step_m, self.reject_m = gain, max_step_m, reject_m
        self.noise_m, self.latency_s = noise_m, latency_s
        self.max_age_s, self.min_quality = max_age_s, min_quality
        self._csv = _load_csv(csv_path) if mode == "csv" else ()
        self._rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        """Clear history, synthetic and streamed packets. Rewind CSV."""
        self._pending = deque(self._csv, maxlen=512 if self.mode == "stream" else None)
        self._last_pushed = -math.inf
        self._history = deque()
        self._slot = -1
        self._stamp = None
        self._last_xy = None
        self._status = "waiting"

    def push(self, t_s, x_m, y_m, quality=1.0) -> bool:
        """Queue a localized stream fix without waiting for its capture time.

        Feed from the playback loop before step(). False means dropped at
        ingress. Quality gating and odometry checks run only at delivery.
        """
        if self.mode != "stream":
            raise ValueError("push() requires UWB stream mode")
        t, x, y, q = map(_number, (t_s, x_m, y_m, quality))
        if not all(math.isfinite(v) for v in (t, x, y, q)) or not 0 <= q <= 1:
            return False
        if (
            t < 0
            or t <= self._last_pushed
            or len(self._pending) == self._pending.maxlen
        ):
            return False
        if self._history and self._history[-1][0] - t > self.max_age_s + 1e-10:
            return False
        self._pending.append(_Packet(t, (x, y), q))
        self._last_pushed = t
        return True

    def _to_local(self, packet):
        """R(-yaw) @ (xy - origin) in the odometry start frame."""
        dx, dy = packet.xy[0] - self._origin[0], packet.xy[1] - self._origin[1]
        xy = (self._cos * dx + self._sin * dy, self._cos * dy - self._sin * dx)
        return _Packet(packet.stamp, xy, packet.quality)

    def _at_capture(self, stamp):
        """Interpolate in the past only, never extrapolate beyond pose history."""
        if stamp < self._history[0][0]:
            return None
        t0, p0 = self._history[0]
        for t1, p1 in self._history:
            if t1 == stamp:
                return p1
            if t1 > stamp:
                return p0 + (p1 - p0) * ((stamp - t0) / (t1 - t0))
            t0, p0 = t1, p1
        return None

    def _accept(self, packet):
        if (
            not all(math.isfinite(v) for v in (*packet.xy, packet.quality))
            or not 0 <= packet.quality <= 1
        ):
            return "invalid", (0.0, 0.0)
        if packet.quality < self.min_quality:
            return "low_quality", (0.0, 0.0)
        previous = self._at_capture(packet.stamp)
        if previous is None:
            return "no_history", (0.0, 0.0)
        residual = np.asarray(packet.xy) - previous
        distance = math.hypot(*residual)
        if distance > self.reject_m:
            return "outlier", (0.0, 0.0)
        delta = residual * min(self.gain, self.max_step_m / max(distance, 1e-12))
        if self.gain:
            # Delayed fixes must see corrections already applied since their exposure.
            for _, position in self._history:
                position += delta
        return "fresh", (float(delta[0]), float(delta[1]))

    def step(self, t_s, odom_xy, truth_xy=None) -> UWBFix:
        """Call once per control tick with current *pre-correction* odometry."""
        if self.mode == "off":
            return UWBFix("off")
        now = float(t_s)
        if (
            not math.isfinite(now)
            or now < 0
            or (self._history and now <= self._history[-1][0])
        ):
            raise ValueError(
                "UWB time must advance once per control tick. Call reset() for a new episode."
            )
        pose = np.array(odom_xy, dtype=np.float64, copy=True)
        if pose.shape != (2,) or not np.isfinite(pose).all():
            raise ValueError("Expected finite odom_xy with two coordinates")
        self._history.append((now, pose))
        while len(self._history) > 1 and self._history[1][0] < now - self.max_age_s:
            self._history.popleft()

        if self.mode == "sim":
            slot = math.floor(now * 10 + 1e-9)
            if slot != self._slot:
                self._slot = slot
                truth = np.asarray(truth_xy, dtype=np.float64)
                if truth.shape != (2,):
                    raise ValueError(
                        "Simulated UWB needs truth_xy with two coordinates"
                    )
                sample = truth + self._rng.normal(0.0, self.noise_m, 2)
                self._pending.append(_Packet(now, (float(sample[0]), float(sample[1]))))

        # Ignore superseded records during a clock jump. Never expose a future fix.
        deadline = now - self.latency_s + 1e-10 if self.mode == "sim" else now
        packet = None
        while self._pending and self._pending[0].stamp <= deadline:
            packet = self._pending.popleft()
        if packet is not None:
            self._stamp = packet.stamp
        if self._stamp is None:
            return UWBFix(self.mode, status="waiting")
        age = now - self._stamp
        if age > self.max_age_s + 1e-10:
            return UWBFix(self.mode, age_s=age, status="stale")
        correction = (0.0, 0.0)
        if packet is not None:
            if self.mode in ("csv", "stream"):
                packet = self._to_local(packet)
            self._status, correction = self._accept(packet)
            self._last_xy = packet.xy if self._status == "fresh" else None
        elif self._last_xy is not None:
            self._status = "held"
        return UWBFix(
            self.mode,
            self._last_xy,
            age,
            self._status == "fresh",
            self._status,
            correction,
        )
