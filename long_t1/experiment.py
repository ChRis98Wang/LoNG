"""One append-only experiment record per toy training launch or resume."""
import hashlib
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

EXPERIMENT_ID = "T1-20261227-19"


def _revision(root):
    """Report only the source checkout, never a repo surrounding the output dir."""
    def git(*args):
        if not (root / ".git").exists():
            return None
        try:
            result = subprocess.run(
                ["git", "--no-optional-locks", "-c", "core.fsmonitor=false", *args],
                cwd=root, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, errors="replace", timeout=2,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip()

    status = git("status", "--porcelain", "--untracked-files=normal")
    return {"commit": git("rev-parse", "--verify", "HEAD"),
            "branch": git("symbolic-ref", "--quiet", "--short", "HEAD"),
            "dirty": None if status is None else bool(status)}


def _select(source, keys):
    return {key: source[key] for key in keys.split() if key in source}


def record_run(out, cfg, start, iterations, *, baseline="risk", curriculum=None, resume=None):
    """Log a planned segment (inclusive bounds), never claim it has completed."""
    if "toy" not in cfg:
        return None
    toy, train = cfg["toy"], cfg["train"]
    schedule = toy.get("curriculum", {})
    staged = bool(schedule.get("staged", False))
    stage = schedule.get("start_stage", "walk") if staged else "toys"
    method = "pff15" if "pff" in cfg else cfg.get("placement", {}).get("method", baseline)
    precision = cfg.get("precision_stage")
    practice = cfg.get("park_practice")
    if cfg.get("leg_trial"):
        method = "leg19-" + cfg["leg_trial"]
    canonical = json.dumps(cfg, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    row = {
        "experiment_id": ("T1-20261229-IK" if cfg.get("clock_ik") else
                          "T1-20261229-CLOCK" if cfg.get("clock_gait") else
                          "T1-20261228-APPROACH" if practice and cfg.get("park_reward") == "park-v5" else
                          "T1-20261228-BRAKE4" if practice and cfg.get("park_control") else
                          "T1-20261228-MULTI" if cfg.get("distributed") else
                          "T1-20261228-WALK" if practice else
                          "T1-20261228-GRAD" if cfg.get("warmup_schema") else "T1-20261228-HEAD" if cfg.get("actor_variant") else "T1-20261228-20"
                          if precision else EXPERIMENT_ID if staged else "legacy"),
        "timestamp_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "git": _revision(Path(__file__).resolve().parents[1]),
        "warmup_stage": cfg.get("warmup_stage"),
        "warmup_schema": cfg.get("warmup_schema"),
        "warmup_limit": cfg.get("warmup_limit"),
        "warmup_gates": cfg.get("warmup_gates"),
        "method": (f"warmup-{cfg['warmup_stage']}" if cfg.get("warmup_stage") else f"precision-{precision}-{cfg['actor_variant']}" if cfg.get("actor_variant")
                   else "precision20-" + precision if precision else method),
        "actor_control": cfg.get("actor_control"),
        "actor_variant": cfg.get("actor_variant"),
        "clock_gait": cfg.get("clock_gait"),
        "clock_ik": cfg.get("clock_ik"),
        "clock_gait_width": cfg.get("clock_gait_width"),
        "park_clearance_m": cfg.get("park_clearance_m"),
        "actor_condition_width": cfg.get("actor_condition_width"),
        "precision_stage": precision,
        "distributed": cfg.get("distributed"),
        "park_reward": cfg.get("park_reward"),
        "park_control": cfg.get("park_control"),
        "park_fmn": cfg.get("park_fmn"),
        "precision_source": cfg.get("precision_source"),
        "leg_trial": cfg.get("leg_trial"),
        "gru_odom": cfg.get("gru_odom"),
        "toy_transfer": cfg.get("toy_transfer"),
        "spatial_ttl_s": cfg.get("spatial_ttl_s", 6.0) if cfg.get("foothold_control") == "spatial" else None,
        "rear_clean_min": schedule.get("rear_clean_min"),
        "strict_zero_collision": schedule.get("strict_zero_collision", False),
        "foothold_control": cfg.get("foothold_control", "free"),
        "config_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "settings_file": f"settings_{start:07d}.json",
        "resume": start > 0 if resume is None else bool(resume),
        "start_iteration": start + 1,
        "end_iteration": start + iterations,
        "iterations": iterations,
        "seed": train["seed"],
        "effective_seed": train["seed"] + start,
        "scene": toy.get("scene", {}).get("name", "curriculum"),
        "staged": staged,
        "contact_pair_trace": os.environ.get("LONG_CONTACT_PAIRS") == "1",
        "course_profile": cfg.get("park_reward", "park-v3") if practice else schedule.get("profile", "default"),
        "random_shapes": toy.get("scene", {}).get("random_shapes", False),
        "course_limits": practice or _select(schedule, "brake_limit full_limit brake_settle_rate full_settle_rate"),
        "stage": "walk" if practice else getattr(curriculum, "stage_name", stage),
        "level": getattr(curriculum, "level", schedule.get("start_level", 0) if stage == "toys" else None),
        "toy_count": getattr(curriculum, "toy_count", None),
        "train": _select(train, "device num_envs steps hidden lr epochs minibatches adaptive_kl initial_std"),
        "ppo": _select(cfg.get("ppo", {}), "gamma lam clip value_clip entropy reconstruction symmetry "
                       "max_grad_norm target_kl risk_field placement_weight"),
        "isaac": _select(cfg.get("isaac", {}), "physics physics_hz layout_seed camera_name depth_mode"),
        "camera": _select(cfg.get("camera", {}), "width height xyz pitch_deg fov_x fov_y min_depth max_depth"),
        "phase": _select(cfg.get("phase", {}), "frequency_hz duty offsets hind_shift right_shift trim"),
        "task": _select(cfg.get("task", {}), "pos_tol_m yaw_tol_rad hold_s"),
    }
    directory = Path(out)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "experiment.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    return row
