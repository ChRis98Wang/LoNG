"""Performance-gated Park practice. Only the trainer enables these reset rules."""

import math
from collections import Counter

import torch

from .precision_course import REQUIRED, WINDOW, ratio
from .task import DT

PHASES = ("walk", "brake", "full")
WALK_SECONDS = 5
BRAKE_SECONDS = 14
MIN_FORWARD = 0.65
MAX_LATERAL = 0.15
MAX_YAW = 0.20
MIN_WALK_RATE = 0.70
MIN_BRAKE_RATE = 0.60
MAX_FAILURE_RATE = 0.10


def practice_settings():
    """Persist active thresholds separately from inactive toy curriculum defaults."""
    return {
        "walk_seconds": WALK_SECONDS,
        "brake_seconds": BRAKE_SECONDS,
        "min_forward_m": MIN_FORWARD,
        "max_lateral_m": MAX_LATERAL,
        "max_yaw_rad": MAX_YAW,
        "walk_forward_rate": MIN_WALK_RATE,
        "brake_settle_rate": MIN_BRAKE_RATE,
        "max_failure_rate": MAX_FAILURE_RATE,
        "min_episodes": WINDOW,
        "consecutive_windows": REQUIRED,
    }


def record_walk(row):
    """Measure signed displacement in the commanded frame, never peak X."""
    angle = row["goal_yaw_rad"]
    x, y = row["park_end_x_m"], row["park_end_y_m"]
    forward = x * math.cos(angle) + y * math.sin(angle)
    lateral = y * math.cos(angle) - x * math.sin(angle)
    row.update(
        park_forward_m=forward,
        park_lateral_m=lateral,
        park_forward_ok=(
            row["reason"] != "failure"
            and (row["duration_s"] >= WALK_SECONDS or row["reason"] == "success")
            and forward >= MIN_FORWARD
            and abs(lateral) <= MAX_LATERAL
            and abs(row["yaw_error_rad"]) <= MAX_YAW
        ),
    )


def _park_diagnostics(rows, metrics, prefix):
    """Sum exact episode counts. Do not infer zero from an older trace."""
    if not rows or not all("park_pose_counts" in r for r in rows):
        return
    totals = Counter()
    breaks = Counter()
    for row in rows:
        totals.update(row["park_pose_counts"])
        totals["hold_breaks"] += row["hold_breaks"]
        breaks.update(row["hold_break_causes"])
    metrics.update({prefix + k: v for k, v in totals.items()})
    metrics.update({prefix + "break_" + k: v for k, v in breaks.items()})


def _distance_diagnostics(rows, metrics):
    """Compare paired ordinary episodes, including misses, before gate filtering."""
    fields = (
        "min_distance_m", "park_est_min_m", "park_est_at_closest_m",
        "park_odom_along_at_closest_m", "park_goal_bias_along_m",
    )
    n = true25 = est25 = est14 = 0
    signed = absolute = odom = bias = 0.0
    for row in rows:
        values = tuple(row.get(k) for k in fields)
        if not all(type(v) in (int, float) and math.isfinite(v) for v in values):
            continue
        nearest, estimated, at_nearest, along, goal_bias = values
        if min(nearest, estimated, at_nearest) < 0:
            continue
        n += 1
        true25 += nearest <= 0.25
        est25 += estimated <= 0.25
        est14 += estimated <= 0.14
        # The two minima can occur at different times. Use the estimate at
        # the same post-action instant as the closest true position.
        error = at_nearest - nearest
        signed += error
        absolute += abs(error)
        odom += along
        bias += goal_bias
    if n:
        metrics.update(
            park_distance_episodes=n,
            park_true_25_rate=true25 / n,
            park_est_25_rate=est25 / n,
            park_est_14_rate=est14 / n,
            park_closest_error_m=signed / n,
            park_closest_mae_m=absolute / n,
            park_odom_along_m=odom / n,
            park_goal_bias_along_mean_m=bias / n,
        )


class ParkCourse:
    """Advance only at rollout boundaries. Each lane changes on its next reset."""

    def __init__(self, levels, *, brake_drill=False):
        self.lanes = torch.full_like(levels, -1)
        self.brake_drill = brake_drill
        self.phase = "walk"
        self.window = Counter()
        self.streak = 0
        self.last = {}

    def brake_goals(self, rnd_x, yaw):
        """Split one uniform draw per reset, preserving both conditional uniforms."""
        if not self.brake_drill:
            return 0.65 + rnd_x, yaw * 0.08
        drill = rnd_x < 0.25
        x = torch.where(drill, 0.20 + rnd_x, 0.65 + (rnd_x - 0.25) / 0.75)
        return x, torch.where(drill, yaw * 0.025, yaw * 0.08)

    def reset(self, state, ids):
        # Called after the default deadline and DR (including the next push)
        # have been freshly sampled for exactly these lanes.
        self.lanes[ids] = PHASES.index(self.phase)
        if self.phase == "walk":
            state.limit[ids] = round(WALK_SECONDS / DT)
            if state.dr is not None:
                state.dr.next_push[ids] = float("inf")
        elif self.phase == "brake":
            state.limit[ids] = round(BRAKE_SECONDS / DT)

    def update(self, records, metrics):
        """Keep raw rows and count stale lanes separately from current practice."""
        rows = [r for r in records if r["park_phase"] == self.phase]
        excluded = len(records) - len(rows)
        if self.brake_drill:
            # Tag stale brake lanes too, but never count them a second time.
            for r in records:
                r["park_drill"] = r["park_phase"] == "brake" and r["goal_x_m"] < 0.55
            drills = [r for r in rows if r["park_drill"]]
            rows = [r for r in rows if not r["park_drill"]]
            metrics.update(
                park_drill_episodes=len(drills),
                park_drill_settled=sum(
                    r["settled"] and r["reason"] == "success" for r in drills
                ),
            )
            if drills:
                metrics.update(
                    park_drill_pose_ticks=sum(r["pose_ticks"] for r in drills),
                    park_drill_pose_episodes=sum(r["pose_ticks"] > 0 for r in drills),
                    park_drill_reached=sum(r["reached"] for r in drills),
                )
                _park_diagnostics(drills, metrics, "park_drill_")
        if self.phase != "walk":
            _park_diagnostics(rows, metrics, "park_")
            _distance_diagnostics(rows, metrics)
        ticks = sum(r["pose_ticks"] for r in rows)
        metrics.update(
            park_phase=self.phase,
            park_excluded_episodes=excluded,
            precision_short_goal=self.phase != "full",
            park_pose_ticks=ticks,
            park_pose_rate=ratio(sum(r["pose_ticks"] > 0 for r in rows), len(rows)),
            park_hold_s=ratio(sum(r["longest_hold_s"] for r in rows), len(rows)),
            park_moving_pose_fraction=ratio(
                sum(r["moving_in_pose_ticks"] for r in rows), ticks
            ),
        )
        if self.phase == "walk":
            metrics.update(
                park_forward_m=ratio(sum(r["park_forward_m"] for r in rows), len(rows)),
                park_abs_lateral_m=ratio(
                    sum(abs(r["park_lateral_m"]) for r in rows), len(rows)
                ),
            )
        if self.phase == "full":
            # Only Readiness may grant a Park pass.
            return rows
        w = self.window
        for r in rows:
            w["episodes"] += 1
            w["failure"] += r["reason"] == "failure"
            w["forward"] += r["park_forward_ok"] if self.phase == "walk" else 0
            w["settle"] += r["settled"] and r["reason"] == "success"
            w["reach"] += r["reached"]
        if w["episodes"] >= WINDOW:
            self.last = {
                k: w[k] / w["episodes"]
                for k in ("failure", "forward", "settle", "reach")
            }
            good = (
                self.last["forward"] >= MIN_WALK_RATE
                if self.phase == "walk"
                else self.last["settle"] >= MIN_BRAKE_RATE
            )
            self.streak = (
                self.streak + 1
                if good and self.last["failure"] <= MAX_FAILURE_RATE
                else 0
            )
            w.clear()
        metrics.update(
            park_stage_episodes=w["episodes"],
            park_stage_windows=self.streak,
            park_stage_required=REQUIRED,
            park_stage_min=WINDOW,
            park_stage_reach=self.last.get("reach"),
            park_stage_failure=self.last.get("failure"),
            park_stage_settle=self.last.get("settle"),
            park_stage_forward=self.last.get("forward")
            if self.phase == "walk"
            else None,
        )
        if self.streak >= REQUIRED:
            self.phase = PHASES[PHASES.index(self.phase) + 1]
            self.streak = 0
            self.last = {}
            metrics["park_next_phase"] = self.phase
        return rows
