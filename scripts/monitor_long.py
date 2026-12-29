"""Read-only, dependency-free dashboard for PPO and odometry JSONL logs."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from array import array
from bisect import bisect_left
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import median
from threading import Lock
from urllib.parse import parse_qs, urlsplit

PAGE = Path(__file__).with_name("monitor_long.html")
PPO_LOG = "metrics.jsonl"
ODOM_LOG = "odometry.jsonl"
ODO_HORIZONS = (25, 50, 100, 200, 300, 400)
# Only expose known scalar metrics. No browser-supplied path is ever opened.
EPISODE = {
    "park_pose_rate", "park_hold_s", "park_forward_m", "park_abs_lateral_m",
    "success_rate",
    "failure_rate",
    "timeout_rate",
    "nonfoot_rate",
    "nonfoot_floor_rate",
    "nonfoot_base_rate",
    "nonfoot_hard_rate",
    "lane_exit_rate",
    "tilt_failure_rate",
    "low_base_rate",
    "toy_hit_rate",
    "reached",
    "settled",
    "light_touch_ok",
    "precision_qualified",
    "zero_collision",
    "toy_events",
    "slip_m_s",
    "phase_mae",
    "distance_m",
    "peak_x_m",
    "final_x_m",
    "passed_1m",
    "odom_error_m",
    "peak_sampled_n",
}
PEAK = {"toy_peak_n", "nonfoot_peak_n", "peak_cuda_mib", "peak_reserved_mib"}
MIX_SNAPSHOTS = {
    "mixed_course", "mix_walk", "mix_stop", "mix_toy",
    "active_walk", "active_stop", "active_toy", "collision_scale",
    "odo_gate_passed", "odo_target_gain", "odo_gate_windows",
    "odo_gate_ratio", "odo_gate_delta",
    "odo_control_episodes", "odo_probe_episodes",
}
PRECISION_STAGES = ("park", "place", "memory", "field")
ACTOR_VARIANTS = ("target", "risk", "map", "lead", "map-lead", "full")
ACTOR_FIELDS = {"actor_control", "actor_variant", "actor_condition_width", "clock_gait", "clock_gait_width"}
PRECISION_COUNTS = {
    "precision_gate_windows", "precision_gate_pending", "precision_gate_window_size",
    "precision_gate_required", "precision_gate_positive", "precision_gate_negative",
    "precision_gate_selected", "precision_gate_rear_steps", "precision_gate_odo_n",
}
PRECISION_FLAGS = {"precision_gate_passed", "precision_short_goal"}
PARK_COUNTS = {"park_stage_episodes", "park_stage_windows", "park_stage_required", "park_stage_min"}
PARK_SNAPSHOTS = {
    *PARK_COUNTS, "park_stage_reach", "park_stage_failure", "park_stage_settle", "park_stage_forward",
}
PRECISION_SNAPSHOTS = {
    *PRECISION_COUNTS, *PRECISION_FLAGS,
    "precision_gate_settle", "precision_gate_hit", "precision_gate_rear",
    "precision_gate_coverage", "precision_gate_clean", "precision_gate_evidence",
    "precision_gate_odo_ratio",
}
# Warm-up statistics are snapshots of validation windows, never per-step counts.
# Keep this allowlist independent of torch for CPU-only monitoring hosts.
WARMUP_KINDS = {"geometry": ("geometry",), "predict": ("event", "lead")}
WARMUP_STATUS = ("training", "passed", "exhausted", "smoke")
WARMUP_COMMON = ("windows", "passed", "pending", "updates", "iteration", "iterations",
                 "positive", "negative", "brier", "loss")
WARMUP_METRICS = {
    kind: {f"warmup_{kind}_{k}" for k in WARMUP_COMMON + extra}
    for kind, extra in (
        ("geometry", ("known", "rear_known", "gap_mae_mm", "safe_recall", "unsafe_recall")),
        ("event", ("train_count", "rate", "predicted", "skill", "lift")),
        ("lead", ("train_count", "rate", "predicted", "skill", "lift")),
    )
}
WARMUP_BASE = {"warmup_passed", "warmup_limit", "warmup_holdout_envs"}
WARMUP_SNAPSHOTS = WARMUP_BASE.union(*WARMUP_METRICS.values())
WARMUP_RUN = {
    "world_size", "num_envs_per_rank",
    "iteration", "samples", "episodes", "num_envs", "steps", "collect_s", "update_s", "lr",
    "odo_gain", "peak_cuda_mib", "peak_reserved_mib", "level", "toy_count",
    "layout_seed", "random_shapes",
}
LAST = {
    "clock_ik_weight", "clock_ik_end", "clock_ik_off",
    "park_fmn_windows",
    *PARK_SNAPSHOTS,
    *WARMUP_SNAPSHOTS,
    "field_gain",
    *MIX_SNAPSHOTS,
    *PRECISION_SNAPSHOTS,
    "level",
    "toy_count",
    "layout_seed", "random_shapes",
    "geometry_weight",
    "geometry_loss_coefficient",
    "rear_clean_min",
    "strict_zero_collision",
    "curriculum_window_total",
    "curriculum_window_size",
    "curriculum_streak",
    "curriculum_required",
    "curriculum_primary",
    "curriculum_qualified",
    "curriculum_primary_min",
    "curriculum_qualified_min",
    "curriculum_fixed",
    "curriculum_stage_episodes",
    "curriculum_stage_limit",
    "curriculum_forced_total",
    "spatial_ttl_s",
    "odo_only",
    "actor_iteration",
    "actor_condition_width",
    "odo_gain",
    "odo_updates",
    "lr",
    "num_envs",
    "world_size",
    "num_envs_per_rank",
    "steps",
    "minibatches",
    "epochs",
    "target_kl",
    "optimizer_steps_planned",
}
PARK_DETAIL = {
    prefix + key: denominator
    for prefix, denominator in (("park_", "episodes"), ("park_drill_", "park_drill_episodes"))
    for key in (
        "locked_ticks", "lock_distance_ticks", "lock_yaw_ticks", "lock_both_ticks",
        "lock_anomaly_ticks", "speed_ticks", "yaw_rate_ticks", "speed_both_ticks",
        "stopped_ticks", "hold_breaks", "break_position", "break_heading", "break_speed",
        "break_yaw_rate", "break_failure",
    )
}
PARK_DETAIL.update({k: "park_drill_episodes" for k in (
    "park_drill_reached", "park_drill_pose_episodes", "park_drill_pose_ticks",
)})
PARK_DISTANCE = {
    "park_true_25_rate", "park_est_25_rate", "park_est_14_rate",
    "park_closest_error_m", "park_closest_mae_m", "park_odom_along_m",
    "park_goal_bias_along_mean_m",
}
SUM = {
    "park_fmn_switch",
    "park_distance_episodes",
    *PARK_DETAIL,
    "park_drill_episodes", "park_drill_settled",
    "park_pose_ticks",
    "leg_attempts", "leg_accepted", "leg_supervised", "leg_positive",
    "k_lead_valid", "k_lead_positive",
    "all_episodes", "walk_episodes", "stop_episodes", "toy_episodes",
    "samples", "episodes", "selected_tracked", "placement_moving_touchdowns",
    "rear_moving_touchdowns", "rear_selected_tracked", "rear_selected_hits_2cm",
    "rear_selected_clean_hits_2cm", "lock_at_release", "lock_deferred",
    "lock_refused", "lock_missed",
    *(f"odo_n_{h}" for h in ODO_HORIZONS),
}
WEIGHTED = {
    "park_moving_pose_fraction": "park_pose_ticks",
    **dict.fromkeys(PARK_DISTANCE, "park_distance_episodes"),
    # One observed result per selected leg command, independent of PPO reuse.
    "leg_event_brier": "leg_supervised",
    "leg_predicted": "leg_supervised",
    "leg_positive_rate": "leg_supervised",
    "leg_accept_rate": "leg_attempts",
    # Each eligible leg/time pair predicts a future first impact. These
    # denominators are independent of locked footholds and accepted PPO rows.
    "k_lead_brier": "k_lead_valid",
    "k_lead_predicted": "k_lead_valid",
    "k_lead_positive_rate": "k_lead_valid",
    # The three tasks run concurrently. Their episode lengths and therefore
    # their numbers of completed episodes in one rollout differ.
    "walk_reach_rate": "walk_episodes",
    "stop_settle_rate": "stop_episodes",
    "toy_reach_rate": "toy_episodes",
    "toy_settle_rate": "toy_episodes",
    "toy_zero_rate": "toy_episodes",
    "toy_failure_rate": "toy_episodes",
    "selected_hit_rate_2cm": "selected_tracked",
    "selected_error_mm": "selected_tracked",
    "selected_coverage": "placement_moving_touchdowns",
    "rear_selected_coverage": "rear_moving_touchdowns",
    "rear_clean_per_moving": "rear_moving_touchdowns",
    "rear_selected_error_mm": "rear_selected_tracked",
    "rear_selected_hit_rate_2cm": "rear_selected_tracked",
    "rear_selected_clean_hit_rate_2cm": "rear_selected_tracked",
    "lock_missed_rate": "placement_moving_touchdowns",
    "lock_deferred_rate": "placement_moving_touchdowns",
    "lock_refused_rate": "placement_moving_touchdowns",
    "pff_valid_fraction": "accepted_samples",
    "pff_land_brier": "accepted_samples",
    # Use valid held-out pose windows. No metric when the count is zero.
    **{
        f"odo_{source}_{metric}_{h}_{unit}": f"odo_n_{h}"
        for h in ODO_HORIZONS
        for source in ("base", "gru")
        for metric, unit in (("xy", "m"), ("yaw", "rad"))
    },
}
CLOCK_IK_MEANS = {"clock_ik_loss", "clock_ik_valid_fraction"}
MEAN = {
    *CLOCK_IK_MEANS,
    "odo_loss",
    "seconds",
    "collect_s",
    "update_s",
    "optimizer_steps",
    "effective_epochs",
    "kl_stop",
    "first_kl",
    "first_exact_kl",
    "stop_exact_kl",
    "stop_kl_top_share",
    "raw_action_saturation",
    "actor_command_grad", "actor_extra_grad", "actor_phase_grad", "actor_gait_grad",
    "policy_std_min",
    "hazard_positive_fraction",
    "single_step_rate",
    "profile_collect_ms",
    "approx_kl",
    "stop_kl",
    "last_accepted_kl",
    "clip_fraction",
    "risk_field_loss",
    "risk_field_brier",
    "risk_head_grad_norm",
    "reward_stab",
    "reward_nav",
    "reconstruction",
    "entropy",
    "loss",
    "symmetry",
    "visible_fraction",
    "new_frame_fraction",
    "profile_policy_ms",
    "profile_env_ms",
    "profile_tof_ms",
    "profile_reset_ms",
    "profile_terrain_ms",
    "accepted_update_samples_per_s",
    "front_evidence_fraction", "rear_evidence_fraction",
    "candidate_overlap_fraction",
    "grid_mean_support",
    "profile_bootstrap_ms",
    "previous_iter_wall_s",
    "policy_nav",
    "policy_stab",
    "value_stab",
    "value_nav",
    "positive_nav_fraction",
}
COLUMNS = EPISODE | PEAK | LAST | SUM | WEIGHTED.keys() | MEAN | {"iteration", "accepted_samples"}
# Gate and actor metadata are validated together with their settings defaults.
ROW_COLUMNS = COLUMNS - PRECISION_SNAPSHOTS - PARK_SNAPSHOTS - WARMUP_SNAPSHOTS - ACTOR_FIELDS - {
    "field_gain", "park_fmn_windows", "park_fmn_switch",
}
DERIVED = {"cycle_s", "samples_per_s", "collect_share", "accepted_sps", "coverage"}
MISSING = float("nan")
STAGES = ("walk", "brake", "full", "toys")
# Mirror isaac/toy_world.py without requiring Isaac Lab on a monitoring host.
TOY_COUNTS = (4, 6, 8, 12, 16, 20, 24, 32, 48, 64, 80, 96)
FIXED_SCENES = tuple(f"toy_l{i}_{n}" for i, n in enumerate(TOY_COUNTS)) + tuple(
    f"toy_empty_{stage}" for stage in STAGES[:-1]
)
# Stage and cohort transitions change the task. Ordinary L0 -> L1 promotion
# stays in the same segment. Active proportions drift while episodes finish.
CONFIG_KEYS = (
    "mixed_course",
    "samples",
    "num_envs",
    "world_size",
    "num_envs_per_rank",
    "steps",
    "minibatches",
    "lr",
    "epochs",
    "target_kl",
)


def precision_fields(raw, params):
    """Keep a single gate snapshot. Never borrow a previous stage's results."""
    stage = raw.get("precision_stage", params.get("precision_stage"))
    if stage not in PRECISION_STAGES:
        return {}
    defaults = params if stage == params.get("precision_stage") else {}
    fields = {"precision_stage": stage}
    reward = raw.get("park_reward", defaults.get("park_reward"))
    if stage == "park" and reward in ("park-v3", "park-v4", "park-v5"):
        fields["park_reward"] = reward
    control = raw.get("park_control", defaults.get("park_control"))
    if stage == "park" and control in ("brake-v4", "brake-v5"):
        fields["park_control"] = control
    # Walk and brake share the old short-goal flag. Never infer the current
    # phase or borrow its previous window from a checkpoint's settings.
    if stage == "park" and raw.get("park_phase") in ("walk", "brake", "full"):
        fields["park_phase"] = raw["park_phase"]
        for key, maximum in (("park_fmn_windows", 2), ("park_fmn_switch", 1)):
            value = raw.get(key)
            if type(value) in (int, float) and value in range(maximum + 1):
                fields[key] = int(value)
        for key in PARK_SNAPSHOTS:
            value = raw.get(key)
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                continue
            if key in PARK_COUNTS:
                if int(value) == value:
                    fields[key] = int(value)
            elif value <= 1:
                fields[key] = float(value)
    if raw.get("warmup_schema", defaults.get("warmup_schema")) == "heldout-l0-v1":
        fields["warmup_schema"] = "heldout-l0-v1"
    gain = raw.get("field_gain")
    if stage == "field" and type(gain) in (int, float) and 0 <= gain <= 1:
        fields["field_gain"] = gain
    for key in PRECISION_SNAPSHOTS:
        # An explicit null means the measurement is unavailable, even if a
        # previous checkpoint recorded a value in settings.
        value = raw.get(key, defaults.get(key))
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            continue
        if key in PRECISION_COUNTS:
            if value >= 0 and int(value) == value:
                fields[key] = int(value)
        elif key in PRECISION_FLAGS:
            if value in (0, 1):
                fields[key] = int(value)
        elif value >= 0 and (value <= 1 or key == "precision_gate_odo_ratio"):
            fields[key] = float(value)
    return fields


def actor_fields(raw, params):
    """The gait clock and the foot head have independent input widths."""
    fields = {}
    gait = raw.get("clock_gait", params.get("clock_gait"))
    gait_width = raw.get("clock_gait_width", params.get("clock_gait_width"))
    if gait == "trot-v1" and type(gait_width) is int and gait_width == 16:
        fields.update(clock_gait=gait, clock_gait_width=gait_width)
    control = raw.get("actor_control", params.get("actor_control"))
    variant = raw.get("actor_variant", params.get("actor_variant"))
    if control != "foot-head-v1" or variant not in ACTOR_VARIANTS:
        return fields
    fields.update(actor_control=control, actor_variant=variant)
    defaults = params if variant == params.get("actor_variant") else {}
    width = raw.get("actor_condition_width", defaults.get("actor_condition_width"))
    if type(width) is int and 0 <= width < 2**53:
        fields["actor_condition_width"] = width
    return fields


def warmup_fields(raw, params):
    stage = raw.get("warmup_stage", params.get("warmup_stage"))
    if stage not in ("geometry", "predict"):
        return {}
    # Never use a previous checkpoint's validation state to grant clearance.
    result = {"warmup_stage": stage}
    if raw.get("warmup_status") in WARMUP_STATUS:
        result["warmup_status"] = raw["warmup_status"]
    keys = WARMUP_BASE.union(*(WARMUP_METRICS[k] for k in WARMUP_KINDS[stage]))
    for key in keys:
        default = params.get(key) if key == "warmup_limit" and stage == params.get("warmup_stage") else None
        value = raw.get(key, default)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            continue
        if key.endswith("_passed"):
            if value in (0, 1):
                result[key] = int(value)
        elif isinstance(value, bool) or (value < 0 and not key.endswith("_skill")):
            continue
        elif key.endswith(("_limit", "_envs", "_windows", "_pending", "_updates", "_iteration", "_iterations",
                           "_positive", "_negative", "_train_count")):
            if int(value) == value:
                result[key] = int(value)
        elif value <= 1 or key.endswith(("_loss", "_mm", "_lift")):
            result[key] = float(value)
    return result


def course_fields(raw, params=None):
    params = params or {}
    warmup = warmup_fields(raw, params)
    if warmup:
        return {**scene_fields(raw, params), **warmup}
    return {
        **scene_fields(raw, params),
        **precision_fields(raw, params),
        **actor_fields(raw, params),
    }


def scene_fields(raw, params=None):
    """Expose only known stages. Bootstrap indices 12..14 are internal lane IDs."""
    params = params or {}
    stage = raw.get("stage")
    level = raw.get("level")
    scene = raw.get("scene", params.get("_toy_scene"))
    # Some merged logs retain group counters but omit the mode flag. A toy
    # level alone is never evidence that empty lanes are running in parallel.
    mixed = raw.get("mixed_course")
    if mixed is None and scene not in FIXED_SCENES:
        mixed = params.get("_toy_mixed") or all(
            key in raw for key in ("walk_episodes", "stop_episodes", "toy_episodes")
        ) or ("mix_toy" in raw and "active_toy" in raw)
    if stage is None and mixed == 1:
        stage = "toys"
    if stage is None:
        if scene in FIXED_SCENES:
            level = FIXED_SCENES.index(scene)
        elif not params.get("_toy_staged"):
            # Staged toy tasks alone reserve lane indices 12..14 for bootstrap.
            # Do not reinterpret an unrelated legacy run with just a level.
            toy_signal = raw.get("toy_count") == 0 or any(
                key in raw for key in ("toy_events", "toy_peak_n", "strict_zero_collision")
            )
            if not (type(level) is int and level >= len(TOY_COUNTS)
                    and toy_signal and not raw.get("toy_count")):
                return {}
        if type(level) is not int or not 0 <= level < len(FIXED_SCENES):
            return {}
        stage = "toys" if level < len(TOY_COUNTS) else STAGES[level - len(TOY_COUNTS)]
    if stage not in STAGES:
        return {}
    if stage != "toys":
        return {"stage": stage, "toy_count": 0}
    values = {"stage": stage}
    if mixed == 1:
        values["mixed_course"] = 1
    for key, value in (("level", level), ("toy_count", raw.get("toy_count"))):
        if type(value) in (float, int) and 0 <= value < 10000 and int(value) == value:
            values[key] = int(value)
    if values.get("level", len(TOY_COUNTS)) < len(TOY_COUNTS):
        values.setdefault("toy_count", TOY_COUNTS[values["level"]])
    return values


def latest_course(path):
    """Read a bounded tail for the run list without loading all archived logs."""
    try:
        with path.open("rb") as stream:
            size = stream.seek(0, 2)
            stream.seek(max(0, size - 32768))
            lines = stream.read(32768).split(b"\n")[:-1]
    except OSError:
        return {}
    for line in reversed(lines):
        try:
            raw = json.loads(line)
            if isinstance(raw.get("iteration"), (int, float)) and math.isfinite(raw["iteration"]):
                if (
                    ACTOR_FIELDS.issubset(raw)
                    and PRECISION_SNAPSHOTS.issubset(raw)
                    and "warmup_schema" in raw and "precision_stage" in raw
                    and "stage" in raw
                    and (raw["stage"] != "toys" or "mixed_course" in raw)
                ):
                    return course_fields(raw)
                configs = log_settings(path)
                start = max((i for i in configs if i < raw["iteration"]), default=None)
                return course_fields(raw, configs[start][0] if start is not None else None)
        except (ValueError, AttributeError, OverflowError):
            continue
    return {}


def log_settings(path):
    if path.name != ODOM_LOG:
        return settings(path.parent)
    # A standalone GRU job samples a fixed scene, regardless of the frozen
    # actor's saved course. Never borrow PPO settings from the same directory.
    manifest = path.parent / "odometry_settings.json"
    params = {"odo_only": 1, "curriculum_fixed": 1}
    target = None
    try:
        if not manifest.is_symlink():
            cfg = json.loads(manifest.read_text())
            args = cfg["arguments"]
            params.update({k: args.get(k) for k in ("num_envs", "steps", "lr", "spatial_ttl_s")})
            params["_toy_scene"] = args.get("scene")
            params["actor_iteration"] = cfg.get("actor_iteration")
            target = int(args["iterations"])
    except (OSError, KeyError, TypeError, ValueError, AttributeError, OverflowError):
        pass
    return {0: (params, target)}


def settings(directory):
    """Only use settings that apply to the row, including on resumed runs."""
    starts = {}
    for path in directory.glob("settings_*.json"):
        try:
            start = int(path.stem.split("_")[-1])
            config = json.loads(path.read_text())
            train = config["train"]
            params = {
                k: train.get(k)
                for k in ("lr", "epochs", "steps", "minibatches", "num_envs")
            }
            # Stage settings record local environments. The dashboard's
            # throughput and denominator are global even on older DDP logs.
            dist = config.get("distributed")
            if isinstance(dist, dict):
                world, local, total = (dist.get(k) for k in ("world_size", "num_envs_per_rank", "global_num_envs"))
                if all(type(n) is int and n > 0 for n in (world, local, total)) and world * local == total:
                    params.update(world_size=world, num_envs_per_rank=local, num_envs=total)
            params["target_kl"] = config.get("ppo", {}).get("target_kl")
            params["adaptive_kl"] = train.get("adaptive_kl", False)
            params["spatial_ttl_s"] = config.get("spatial_ttl_s")
            params["leg_trial"] = config.get("leg_trial")
            params.update(precision_fields(config, {}))
            params.update(warmup_fields(config, {}))
            params.update(actor_fields(config, {}))
            toy = config.get("toy", {})
            scene = toy.get("scene", {}).get("name")
            params["_toy_scene"] = scene
            params["_toy_staged"] = toy.get("curriculum", {}).get("staged") is True
            params["_toy_mixed"] = (
                scene == "curriculum" and toy.get("curriculum", {}).get("profile") == "mixed14"
            )
            if scene in FIXED_SCENES or scene == "curriculum":
                params["curriculum_fixed"] = int(scene in FIXED_SCENES)
            starts[start] = (params, start + int(train.get("iterations", 0)))
        except (OSError, KeyError, TypeError, ValueError, AttributeError):
            continue
    return starts


def enrich(row, params):
    """Derive rates only where the matching numerator and denominator exist."""
    for k, v in params.items():
        if k in ROW_COLUMNS and isinstance(v, (int, float)) and math.isfinite(v):
            row.setdefault(k, v)
    if params.get("odo_only") and row.get("num_envs", 0) > 0 and row.get("steps", 0) > 0:
        row.setdefault("samples", row["num_envs"] * row["steps"])
    for metric, count in (
        ("leg_positive_rate", "leg_positive"),
        ("leg_accept_rate", "leg_accepted"),
        ("k_lead_positive_rate", "k_lead_positive"),
        ("rear_selected_coverage", "rear_selected_tracked"),
        ("rear_selected_hit_rate_2cm", "rear_selected_hits_2cm"),
        ("rear_selected_clean_hit_rate_2cm", "rear_selected_clean_hits_2cm"),
        ("rear_clean_per_moving", "rear_selected_clean_hits_2cm"),
        ("selected_coverage", "selected_tracked"),
        ("lock_missed_rate", "lock_missed"),
        ("lock_refused_rate", "lock_refused"),
        ("lock_deferred_rate", "lock_deferred"),
    ):
        denom = row.get(WEIGHTED[metric], 0)
        if denom > 0 and count in row:
            row.setdefault(metric, row[count] / denom)
    n, parts, count = (
        row.get(k, 0) for k in ("num_envs", "minibatches", "optimizer_steps")
    )
    if "optimizer_steps" in row:
        row["single_step_rate"] = float(count == 1)
    if "profile_env_ms" in row and "collect_s" in row:
        row["profile_collect_ms"] = 1000 * row["collect_s"]
    samples = row.get("samples", 0)
    if n > 0 and parts > 0:
        parts = row["minibatches"] = min(n, parts)
        if row.get("epochs", 0) > 0:
            row.setdefault("optimizer_steps_planned", parts * row["epochs"])
        if n % parts == 0 and count and samples == n * row.get("steps", 0):
            row.setdefault("effective_epochs", count / parts)
            row.setdefault("accepted_samples", samples * count / parts)


def park_counts(columns, start, end):
    """Recover v3 counts only if every contributing row round-trips exactly."""
    rows = range(start, end)

    def recover(rate, denominator):
        total = 0
        for i in rows:
            n, p = columns[denominator][i], columns[rate][i]
            if not n.is_integer() or not 0 <= n < 2**53:
                return None
            if not n:
                continue
            if not 0 <= p <= 1:
                return None
            count = round(p * n)
            if count / n != p:  # Rounded exports cannot establish an integer.
                return None
            total += count
        return total

    episodes = columns["episodes"]
    if not sum(episodes[start:end]) > 0:
        return {}
    result = {}
    settled = recover("settled", "episodes")
    if settled is not None:
        result["park_settled_episodes"] = settled
    poses = recover("park_pose_rate", "episodes")
    if poses is not None:
        result["park_pose_episodes"] = poses
        # Episodes without a qualifying pose necessarily have a zero streak.
        holds = columns["park_hold_s"]
        if poses and all(not episodes[i] or holds[i] >= 0 for i in rows):
            result["park_pose_hold_s"] = sum(
                episodes[i] * holds[i] for i in rows if episodes[i]
            ) / poses
    moving = recover("park_moving_pose_fraction", "park_pose_ticks")
    if moving is not None:
        ticks = int(sum(columns["park_pose_ticks"][start:end]))
        if ticks:
            result["park_locked_ticks"] = ticks - moving
    return result


class Log:
    """Append-only numeric columns. Replay rewinds after a restart, skip partial lines."""

    def __init__(self, path):
        self.path = path
        self.identity = None
        self.stamp = None
        self.offset = self.bad = 0
        self.columns = {key: array("d") for key in COLUMNS}
        self.iters = self.columns["iteration"]
        self.target = None
        self.segments = []
        self.stages = []
        self.leg_trial = None
        self.precision_stage = None
        self.park_phase = None
        self.actor = {}
        self.warmup = {}

    def read(self):
        st = self.path.stat()
        identity = (st.st_dev, st.st_ino)
        if (
            identity != self.identity
            or st.st_size < self.offset
            or (st.st_size == self.offset and self.stamp != st.st_mtime_ns)
        ):
            self.__init__(self.path)
            self.identity = identity
        self.stamp = st.st_mtime_ns
        if st.st_size == self.offset:
            return
        configs = log_settings(self.path)
        starts = sorted(configs)
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            while stream.tell() < st.st_size:
                line = stream.readline()
                if not line.endswith(b"\n"):
                    break
                self.offset = stream.tell()
                try:
                    raw = json.loads(line)
                    row = {
                        k: float(v)
                        for k, v in raw.items()
                        if k in ROW_COLUMNS
                        and isinstance(v, (float, int))
                        and math.isfinite(v)
                    }
                    it = row["iteration"]
                except (ValueError, KeyError, AttributeError, OverflowError):
                    self.bad += 1
                    continue
                j = bisect_left(starts, it)
                params, self.target = configs[starts[j - 1]] if j else ({}, None)
                course = course_fields(raw, params)
                self.warmup = {k: course.pop(k) for k in ("warmup_stage", "warmup_status") if k in course}
                if self.warmup:
                    # These jobs use the same base config as Memory/Field, but never run PPO.
                    row = {k: row.get(k, params.get(k)) for k in WARMUP_RUN
                           if isinstance(row.get(k, params.get(k)), (float, int))
                           and math.isfinite(row.get(k, params.get(k)))}
                    self.target = course.get("warmup_limit", self.target)
                else:
                    enrich(row, params)
                if raw.get("scene") in FIXED_SCENES:
                    row["curriculum_fixed"] = 1
                stage = course.pop("stage", None)
                self.precision_stage = course.pop("precision_stage", None)
                self.park_phase = course.pop("park_phase", None)
                if "park_distance_episodes" in row:
                    # Keep the same set of contributing episodes in every
                    # distance column, even if a log line was only partly populated.
                    paired = row["park_distance_episodes"]
                    if (self.park_phase not in ("brake", "full")
                            or not paired.is_integer() or not 0 < paired <= row.get("episodes", 0)
                            or not PARK_DISTANCE.issubset(row)
                            or any(not 0 <= row[k] <= 1 for k in PARK_DISTANCE if k.endswith("_rate"))
                            or row["park_closest_mae_m"] < 0):
                        row.pop("park_distance_episodes")
                self.actor = {
                    key: course.pop(key)
                    for key in ("actor_control", "actor_variant", "clock_gait", "clock_gait_width",
                                "warmup_schema", "park_reward", "park_control")
                    if key in course
                }
                row.update(course)
                if stage and stage != "toys":
                    row.pop("level", None)
                if self.iters and it <= self.iters[-1]:
                    pos = bisect_left(self.iters, it)
                    del self.stages[pos:]
                    for column in self.columns.values():
                        del column[pos:]
                    while self.segments and self.segments[-1][0] >= pos:
                        self.segments.pop()
                run_start = starts[j - 1] if j else None
                trial = raw.get("leg_trial", params.get("leg_trial"))
                self.leg_trial = trial if not self.warmup and trial in ("precision", "geometry", "field") else None
                # The controller changes LR per rollout. These are not restarts.
                adaptive = params.get("adaptive_kl") or "next_lr" in raw
                signature = (
                    run_start, stage, self.leg_trial, self.precision_stage, self.park_phase,
                    # FMN activation resets the Park lanes and acceptance window
                    # before this rollout. Its episodes start a fresh segment.
                    row.get("odo_gain") if "park_fmn_windows" in row else None,
                    self.warmup.get("warmup_stage"), row.get("warmup_limit"),
                    self.actor, row.get("actor_condition_width"),
                    # The weight changes every rollout. Only an actual shutoff
                    # or a schedule change starts a new monitoring segment.
                    row.get("clock_ik_off"), row.get("clock_ik_end"),
                    self.precision_stage == "park" and row.get("precision_short_goal") == 1,
                    row.get("level") if row.get("curriculum_fixed") else None,
                    *(None if adaptive and k == "lr" else row.get(k) for k in CONFIG_KEYS),
                )
                self.stages.append(stage)
                if not self.segments or self.segments[-1][1] != signature:
                    self.segments.append((len(self.iters), signature))
                else:
                    # PPO can buffer several short chunks before an odometer
                    # update. Carry only snapshots, never the validation errors.
                    for k in ("odo_gain", "odo_updates"):
                        if k not in row and math.isfinite(self.columns[k][-1]):
                            row[k] = self.columns[k][-1]
                for k, column in self.columns.items():
                    column.append(row.get(k, MISSING))

    def aggregate(self, start, end, keys):
        c = self.columns
        result = {"iteration": int(self.iters[end - 1])}
        for key in keys & (COLUMNS - {"iteration"}):
            if key in LAST:
                val = c[key][end - 1]
                if math.isfinite(val):
                    result[key] = val
                continue
            # Never carry pre-shutoff IK losses into a disabled or unrecorded
            # snapshot, including charts binned across the shutdown boundary.
            if key in CLOCK_IK_MEANS and c["clock_ik_off"][end - 1] != 0:
                continue
            vals = c[key][start:end]
            if key in PARK_DETAIL:
                # Missing telemetry must never count as zero in a mixed log.
                ns = c[PARK_DETAIL[key]][start:end]
                if any(n > 0 and not (v.is_integer() and v >= 0) for v, n in zip(vals, ns)):
                    continue
            if key in EPISODE or key in WEIGHTED:
                weights = c[WEIGHTED.get(key, "episodes")][start:end]
                if key == "pff_land_brier":
                    # PPO reports this score only over valid accepted samples.
                    weights = [
                        n * frac if 0 < frac <= 1 else 0
                        for n, frac in zip(weights, c["pff_valid_fraction"][start:end])
                    ]
                pairs = [
                    (v, w)
                    for v, w in zip(vals, weights)
                    if math.isfinite(v) and w > 0
                ]
                if pairs:
                    result[key] = sum(v * w for v, w in pairs) / sum(
                        w for _, w in pairs
                    )
            else:
                good = [v for v in vals if math.isfinite(v)]
                if good:
                    if key in PEAK:
                        result[key] = max(good)
                    elif key in SUM or key == "accepted_samples":
                        result[key] = sum(good)
                    else:
                        result[key] = sum(good) / len(good)
        if keys & DERIVED:
            if self.path.name == ODOM_LOG:
                spans = [
                    (c["samples"][i], c["seconds"][i]) for i in range(start, end)
                    if c["samples"][i] > 0 and c["seconds"][i] > 0
                ]
                if spans:
                    result["samples_per_s"] = sum(n for n, _ in spans) / sum(dt for _, dt in spans)
                return result
            elapsed = collect = samples = used_time = accepted = covered = available = 0
            cycles = 0
            for i in range(start, end):
                dt = c["collect_s"][i] + c["update_s"][i]
                n, used = c["samples"][i], c["accepted_samples"][i]
                if n > 0 and used >= 0:
                    available += n
                    covered += min(n, used)
                if dt > 0 and n > 0:
                    elapsed += dt
                    cycles += 1
                    collect += c["collect_s"][i]
                    samples += n
                    if used >= 0:
                        used_time += dt
                        accepted += used
            if elapsed:
                result.update(
                    cycle_s=elapsed / cycles,
                    collect_share=collect / elapsed,
                    samples_per_s=samples / elapsed,
                )
            if used_time:
                result["accepted_sps"] = accepted / used_time
            if available:
                result["coverage"] = covered / available
        return result

    def report(self, window, metrics, scope="current"):
        if scope not in ("current", "all"):
            raise ValueError("不支持的统计范围")
        self.read()
        end = len(self.iters)
        if not end:
            return {"summary": {}, "points": [], "bad": self.bad}
        requested = max(0, end - window) if window else 0
        current = self.segments[-1][0]
        start = max(requested, current) if scope == "current" else requested
        width = math.ceil((end - start) / 360)
        summary = self.aggregate(start, end, COLUMNS | DERIVED)
        if self.stages[-1]:
            summary["stage"] = self.stages[-1]
        if self.leg_trial:
            summary["leg_trial"] = self.leg_trial
        if self.precision_stage:
            summary["precision_stage"] = self.precision_stage
        if self.park_phase:
            summary["park_phase"] = self.park_phase
            if self.park_phase != "walk" and start >= current:
                summary.update(park_counts(self.columns, start, end))
        if start < current:
            for key in PARK_DETAIL:
                summary.pop(key, None)
            for key in PARK_DISTANCE | {"park_distance_episodes"} | CLOCK_IK_MEANS:
                summary.pop(key, None)
        summary.update(self.actor)
        summary.update(self.warmup)
        summary.update(
            begin=int(self.iters[start]),
            rows=end - start,
            target=self.target,
            scope=scope,
            excluded_rows=start - requested,
            mixed=start < current,
            current_begin=int(self.iters[current]),
        )
        if not self.warmup:
            for k in ("stop_kl", "first_kl", "kl_stop", "profile_env_ms"):
                summary[k + "_n"] = sum(map(math.isfinite, self.columns[k][start:end]))
        # A few extreme likelihood ratios can dominate a mean KL.
        rejected = sorted(
            v for v in self.columns["stop_kl"][start:end] if math.isfinite(v)
        )
        if rejected:
            summary.update(
                stop_kl_median=median(rejected),
                stop_kl_max=rejected[-1],
                stop_kl_p95=rejected[math.ceil(0.95 * len(rejected)) - 1],
            )
        points = []
        for i in range(start, end, width):
            values = self.aggregate(i, min(i + width, end), metrics)
            points.append(
                {k: v for k, v in values.items() if k in metrics or k == "iteration"}
            )
        return {"summary": summary, "points": points, "bad": self.bad, "bin": width}


def gpu_status():
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            timeout=2,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    cards = {}
    for line in raw.splitlines():
        try:
            idx, used, total, util = map(str.strip, line.split(","))
            cards[idx] = {
                "used": int(used),
                "total": int(total),
                "util": int(util) if util.isdigit() else None,
            }
        except ValueError:
            continue
    return cards


class Dashboard:
    def __init__(self, args):
        self.args = args
        self.paths = {}
        self.log = lru_cache(maxsize=8)(Log)
        self.lock = Lock()

    def index(self):
        entries = {}
        for gpu, label, d in self.args.run:
            directory = Path(d).resolve()
            ppo, odo = directory / PPO_LOG, directory / ODOM_LOG
            if ppo.is_file() or not odo.is_file():
                entries[ppo] = (gpu, label)
            if odo.is_file():
                entries[odo] = (gpu, label + " · GRU" if ppo.is_file() else label)
        for root in self.args.root:
            for file in sorted(root.rglob("*.jsonl")):
                if file.name not in (PPO_LOG, ODOM_LOG):
                    continue
                d = file.parent.resolve()
                if d.is_relative_to(root.resolve()) and not file.is_symlink():
                    label = str(file.parent.relative_to(root.parent))
                    entries.setdefault(d / file.name, (None, label + " · GRU" if file.name == ODOM_LOG else label))
        runs = []
        for path, (gpu, name) in entries.items():
            if path.is_symlink():
                continue
            idx = self.paths.setdefault(path, str(len(self.paths)))
            try:
                age = max(0, round(time.time() - path.stat().st_mtime))
            except OSError:
                age = None
            runs.append(
                {
                    **(latest_course(path) if age is not None else {}),
                    **({"odo_only": 1, "curriculum_fixed": 1} if path.name == ODOM_LOG else {}),
                    "id": idx,
                    "name": name,
                    "gpu": gpu,
                    "age": age,
                    "live": age is not None and age <= self.args.active_seconds,
                }
            )
        runs.sort(key=lambda r: (not r["live"], int(r["id"])))
        return {
            "runs": runs,
            "gpus": gpu_status(),
            "active_seconds": self.args.active_seconds,
            "target_gib": self.args.target_gib,
        }

    def data(self, query):
        path = next(
            (p for p, i in self.paths.items() if i == query.get("id", [""])[0]), None
        )
        if path is None or not path.is_file() or path.is_symlink():
            raise ValueError("未找到日志")
        window = int(query.get("window", ["100"])[0])
        metrics = set(query.get("metrics", ["samples_per_s"])[0].split(","))
        if window not in (0, 100, 500, 1000, 5000) or not metrics <= COLUMNS | DERIVED:
            raise ValueError("不支持的窗口或指标")
        return self.log(path).report(
            window, metrics, query.get("scope", ["current"])[0]
        )


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlsplit(self.path)
        mime = "application/json"
        code = 200
        try:
            if url.path == "/":
                body, mime = PAGE.read_bytes(), "text/html"
            elif url.path == "/api/index":
                with self.server.app.lock:
                    body = json.dumps(self.server.app.index(), allow_nan=False).encode()
            elif url.path == "/api/data":
                with self.server.app.lock:
                    data = self.server.app.data(parse_qs(url.query))
                body = json.dumps(data, allow_nan=False).encode()
            else:
                body, code = b"{}", 404
        except (ValueError, OSError):
            body, code = b"{}", 400
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'",
        )
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *_):
        pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run",
        nargs=3,
        action="append",
        default=[],
        metavar=("GPU", "NAME", "DIR"),
        help="physical GPU index, display name and run directory. Repeat per job.",
    )
    p.add_argument(
        "--root",
        type=Path,
        action="append",
        default=[],
        help="recursively discover logs",
    )
    p.add_argument("--active-seconds", type=int, default=120)
    p.add_argument("--target-gib", type=float, default=20)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=16008)
    args = p.parse_args()
    if not (
        math.isfinite(args.target_gib)
        and args.target_gib > 0
        and args.active_seconds > 0
    ):
        p.error("target-gib and active-seconds must be positive")
    if not args.root and not args.run:
        args.root = [Path("runs")]
    with ThreadingHTTPServer((args.host, args.port), Handler) as httpd:
        httpd.app = Dashboard(args)
        print(f"LoNG dashboard at http://{args.host}:{httpd.server_port}", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
