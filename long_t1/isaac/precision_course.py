"""V20 readiness on completed episodes, never on minibatches or an iteration cap."""

from collections import Counter

VARIANTS = ("target", "risk", "map", "lead", "map-lead", "full")
SCHEMA = "precision20-v1"
TRIAL = {
    "park": "precision",
    "place": "precision",
    "memory": "geometry",
    "field": "field",
}
STAGES = tuple(TRIAL)
WINDOW = 512
REQUIRED = 2


def ratio(a, b):
    return a / b if b else None


def qualifies(stage, s):
    """Empty stages use full-length trials only. Toy stages exclude every empty slot."""
    if s["episodes"] < WINDOW:
        return False
    if stage == "park":
        return s["settle"] >= 0.80
    if min(s["selected"], s["rear_steps"]) < WINDOW:
        return False
    if stage == "place":
        return (
            s["settle"] >= 0.80
            and s["coverage"] >= 0.90
            and s["hit"] >= 0.70
            and s["rear"] >= 0.60
            and s["odo_n"] >= 4096
            and s["odo_ratio"] is not None
            and s["odo_ratio"] <= 0.80
        )
    # A readiness test for introducing an event loss, not deployment acceptance.
    return (
        s["settle"] >= 0.50
        and s["clean"] >= 0.30
        and s["coverage"] >= 0.40
        and s["rear"] >= 0.20
        and s["evidence"] is not None
        and s["evidence"] >= 0.50
        and (stage == "memory" or min(s["positive"], s["negative"]) >= 32)
    )


class Readiness:
    """End windows on rollout boundaries. Never reuse a rollout or split its labels."""

    def __init__(self, stage, smoke=False):
        self.stage = stage
        self.smoke = smoke
        self.window = Counter()
        self.streak = 0
        self.last = {}
        self.passed = False

    def _score(self):
        w = self.window
        n = w["episodes"]
        return {
            "episodes": n,
            "settle": ratio(w["settle"], n),
            "clean": ratio(w["clean"], n),
            "selected": w["selected"],
            "rear_steps": w["rear_steps"],
            "coverage": ratio(w["selected"], w["moving"]),
            "hit": ratio(w["hit"], w["selected"]),
            "rear": ratio(w["rear"], w["rear_steps"]),
            "evidence": ratio(w["evidence"], w["frames"]),
            "odo_n": w["odo_n"],
            "odo_ratio": ratio(w["gru"], w["base"]),
            "positive": w["positive"],
            "negative": w["negative"],
        }

    def update(self, records, metrics):
        w = self.window
        for r in records:
            if self.stage in ("park", "place"):
                if r["scene"] != "toy_empty_full" or abs(r["goal_x_m"] - 3.27) > 0.001:
                    continue
            elif r["stage"] != "toys" or r["toy_count"] <= 0:
                continue
            w["episodes"] += 1
            # Physical failures already break the dwell in T1State. A robot can
            # still settle after a brush that disqualifies zero-contact success.
            w["settle"] += int(r["settled"])
            w["clean"] += int(
                r["zero_collision"] and r["settled"] and r["reason"] == "success"
            )
            w["moving"] += r["placement_moving_touchdowns"]
            w["selected"] += r["selected_tracked"]
            w["hit"] += r["selected_hits_2cm"]
            w["rear_steps"] += r["rear_moving_touchdowns"]
            w["rear"] += r["rear_selected_clean_hits_2cm"]
        # Counts are held-out 100-tick intervals, not independent episodes.
        # Park has no odometry gate. Its shadow validation spans rollouts
        # and can straddle practice phases. Keep it in the raw metrics only.
        n = 0 if self.stage == "park" else metrics.get("odo_n_100", 0)
        if n:
            w["odo_n"] += n
            w["base"] += n * metrics["odo_base_xy_100_m"]
            w["gru"] += n * metrics["odo_gru_xy_100_m"]
        if "rear_evidence_fraction" in metrics:
            frames = metrics["precision_toy_frames"]
            w["evidence"] += frames * metrics["rear_evidence_fraction"]
            w["frames"] += frames
        w["positive"] += metrics.get("leg_positive", 0)
        w["negative"] += metrics.get("leg_supervised", 0) - metrics.get(
            "leg_positive", 0
        )
        first_pass = False
        # A 512-frame side update spans eight PPO rollouts. Never close a Place
        # window before it has its own held-out measurements.
        need_odom = (
            self.stage == "place" and metrics.get("odo_schema") == "fmn-lt-gru-v1"
        )
        if w["episodes"] >= WINDOW and (not need_odom or w["odo_n"] >= 4096):
            self.last = self._score()
            good = qualifies(self.stage, self.last)
            self.streak = self.streak + 1 if good else 0
            first_pass = not self.smoke and not self.passed and self.streak >= REQUIRED
            self.passed |= first_pass
            w.clear()
        metrics.update(
            precision_stage=self.stage,
            precision_gate_passed=int(self.passed),
            precision_gate_windows=self.streak,
            precision_gate_pending=w["episodes"],
            precision_gate_required=REQUIRED,
            precision_gate_window_size=WINDOW,
        )
        for k in (
            "settle",
            "hit",
            "coverage",
            "rear",
            "clean",
            "odo_ratio",
            "evidence",
            "positive",
            "negative",
            "selected",
            "rear_steps",
            "odo_n",
        ):
            metrics["precision_gate_" + k] = self.last.get(k)
        return first_pass

    def snapshot(self):
        return {
            "stage": self.stage,
            "windows": self.streak,
            "passed": self.passed,
            "last": self.last,
        }
