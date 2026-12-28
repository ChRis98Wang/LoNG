"""Optional, one-way activation of the unchanged FMN odometer during Brake."""

import math


def thresholds():
    """Experiment settings, not parameters of the FMN model or its loss."""
    return {
        "windows": 2,
        "min_segments": 4096,
        "max_ratio": 0.80,
        "max_xy_100_m": 0.03,
        "max_xy_400_m": 0.07,
        "max_yaw_100_rad": 0.03,
        "max_yaw_400_rad": 0.05,
    }


def _eligible(stats, limits):
    for h in (100, 400):
        n = stats.get(f"odo_n_{h}")
        base = stats.get(f"odo_base_xy_{h}_m")
        net = stats.get(f"odo_gru_xy_{h}_m")
        yaw = stats.get(f"odo_gru_yaw_{h}_rad")
        if not all(
            x is not None and math.isfinite(x) and x >= 0 for x in (n, base, net, yaw)
        ):
            return False
        if (
            n < limits["min_segments"]
            or base == 0
            or net > min(limits["max_ratio"] * base, limits[f"max_xy_{h}_m"])
            or yaw > limits[f"max_yaw_{h}_rad"]
        ):
            return False
    return True


class ParkFMN:
    """Check complete held-out reports. Never switch a live trajectory."""

    def __init__(self, settings):
        self.limits = settings
        self.windows = 0
        self.pending = False
        self.online = False

    def observe(self, phase, metrics):
        # Phase is synchronized at the preceding rollout boundary. All ranks
        # see identical segment-weighted FMN validation errors after all_reduce.
        if (
            not self.online
            and phase == "brake"
            and metrics.get("odo_buffer_steps") == 0
        ):
            self.windows = self.windows + 1 if _eligible(metrics, self.limits) else 0
            self.pending = self.windows >= self.limits["windows"]

    def activate(self, course, supervisor, cfg, env):
        # The rank-zero phase decision may have promoted Brake since observe().
        # Do not disrupt a Full gate or change the odometer after acceptance.
        if not self.pending or course.phase != "brake":
            return None
        rt = supervisor.runtime
        if (
            self.online
            or supervisor.samples
            or supervisor.start is not None
            or not rt.replaces_step
            or rt.gain != 0
            or not rt.defer_shadow
        ):
            raise RuntimeError(
                "FMN activation requires an empty shadow sequence boundary"
            )
        rt.gain = 1.0
        rt.defer_shadow = False
        cfg["gru_odom"]["gain"] = rt.gain
        course.window.clear()
        course.last.clear()
        course.streak = 0
        self.pending = False
        self.online = True
        # Full Manager reset primes hidden state and the pending t0 row for
        # every lane. No unfinished episode is submitted for evaluation.
        return env.reset()
