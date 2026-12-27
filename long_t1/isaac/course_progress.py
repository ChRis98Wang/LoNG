"""Progress and optional transfer to the existing 4-to-96 toy curriculum."""

import copy
import math

from .toy_world import BOOTSTRAP_SCENES, TOY_COUNTS


def set_memory_ttl(cfg, seconds):
    if seconds is None:
        return
    if cfg.get("foothold_control") != "spatial":
        raise ValueError("--spatial-ttl-s requires a spatial policy")
    if not math.isfinite(seconds) or seconds < 0.30:
        raise ValueError("Expected a finite spatial memory lifetime of at least 0.30 s")
    cfg["spatial_ttl_s"] = seconds


def fresh_course(cfg, rear_clean_min=None):
    """Train a new policy and its own zero-gain residual odometer."""
    from ..odom_runtime import SCHEMA as ODOM_SCHEMA

    toy = cfg["toy"]
    schedule = toy["curriculum"]
    if not schedule.get("staged") or toy["scene"]["name"] != "curriculum":
        raise ValueError("Expected the staged toy curriculum")
    if "gru_odom" in cfg or "toy_transfer" in cfg or "rear_clean_min" in schedule:
        raise ValueError("Fresh training requires a clean configuration")
    if rear_clean_min is not None:
        if not math.isfinite(rear_clean_min) or not 0 < rear_clean_min <= 1:
            raise ValueError("Expected --rear-clean-min in (0,1]")
        if (
            cfg.get("foothold_control") not in ("locked", "spatial")
            or "placement" not in cfg
        ):
            raise ValueError("Rear precision requires locked or spatial control")
        schedule["rear_clean_min"] = rear_clean_min
    cfg["gru_odom"] = {"schema": ODOM_SCHEMA, "joint": True, "gain": 0.0}
    toy["scene"].update(random_shapes=True, layout_variant=-1)
    schedule.update(
        profile="fresh12",
        start_stage="walk",
        start_level=0,
        stage_window_episodes=512,
        consecutive_windows_promote=2,
        walk_reach_rate=0.75,
        walk_max_failure_rate=0.10,
        brake_settle_rate=0.40,
        full_settle_rate=0.50,
        brake_limit=16384,
        full_limit=32768,
        strict_zero_collision=True,
    )
    # Strict eligibility without increasing terminal reward tenfold on empty ground.
    toy["reward"]["zero_collision_bonus"] = toy["reward"]["light_touch_bonus"]


def transfer_to_toys(checkpoint, rear_clean_min=None):
    """Keep actor, GRU, optimizer moments and iteration, start new promotion windows."""
    cfg = checkpoint["config"]
    schedule = cfg["toy"]["curriculum"]
    current = checkpoint["curriculum"]
    if schedule.get("profile") in ("fresh12", "mixed14"):
        raise ValueError("Fresh runs cannot be used for --toy-transfer")
    if not schedule.get("staged") or "stage_window_episodes" not in current:
        raise ValueError("Expected a staged toy checkpoint")
    if (
        cfg["toy"]["scene"]["name"] != "curriculum"
        and cfg["toy"]["scene"]["name"] not in BOOTSTRAP_SCENES
    ):
        raise ValueError("Expected a staged curriculum or a fixed empty scene")
    if current.get("level") not in range(
        len(TOY_COUNTS), len(TOY_COUNTS) + len(BOOTSTRAP_SCENES)
    ):
        raise ValueError(
            "Transfer requires an empty-stage checkpoint. Resume a toy checkpoint normally."
        )
    if rear_clean_min is not None:
        if not (math.isfinite(rear_clean_min) and 0 < rear_clean_min <= 1):
            raise ValueError("Expected --rear-clean-min in (0,1]")
        if (
            cfg.get("foothold_control") not in ("locked", "spatial")
            or "placement" not in cfg
        ):
            raise ValueError(
                "Rear precision transfer requires a locked or spatial policy"
            )
    result = dict(checkpoint, config=copy.deepcopy(cfg), curriculum=dict(current))
    cfg = result["config"]
    cfg["toy"]["scene"]["name"] = "curriculum"
    cfg["toy"]["curriculum"].update(start_stage="toys", start_level=0)
    cfg["toy_transfer"] = {
        "from_level": current["level"],
        "actor_iteration": checkpoint["iteration"],
    }
    if rear_clean_min is not None:
        cfg["toy"]["curriculum"].update(
            strict_zero_collision=True, rear_clean_min=rear_clean_min
        )
    result["curriculum"].update(
        level=0,
        start_stage="toys",
        start_level=0,
        _window_total=0,
        _window_reached=0,
        _window_light_touch=0,
        _promote_streak=0,
        _demote_streak=0,
    )
    return result


def supported_leg_ticks(foothold_map, mask=None):
    """Return front and rear coverage, independent of actions or teacher labels."""
    # [time, env, leg, candidate, (height, support)] -> [front, rear]
    has_data = (foothold_map[..., 1] > 0).any(dim=-1)
    if mask is not None:
        weight = mask.reshape(-1, 1, 1)
        return (has_data.reshape(-1, 2, 2) & weight).float().sum((0, 2)) / (2 * mask.sum().clamp_min(1))
    return has_data.reshape(-1, 2, 2).float().mean(dim=(0, 2))


def precision_pass(qualified, moving, clean_hits, threshold):
    # Denominator includes refusals and missing targets. Never reward abstaining.
    return bool(qualified and moving > 0 and clean_hits >= threshold * moving)


def progress(c, fixed):
    if fixed:
        return {"curriculum_fixed": 1}
    stage_counts = {}
    if hasattr(c, "stage_episodes"):
        stage_counts = {
            "curriculum_stage_episodes": c.stage_episodes,
            "curriculum_stage_limit": c.stage_limit,
            "curriculum_forced_total": c.forced_total,
        }
    total = c._window_total
    if c.stage_name == "toys":
        from .mdp.toy_dr import tier_for_toy_count

        tier = tier_for_toy_count(c.toy_count, progressive_dr=c.progressive_dr)
        size, primary, qualified = (
            c.min_window_episodes,
            tier.reach_target,
            tier.light_touch_target,
        )
    else:
        size = c.stage_window_episodes
        if c.stage_name == "walk":
            primary, qualified = c.walk_reach_rate, 1 - c.walk_max_failure_rate
        else:
            primary = qualified = (
                c.brake_settle_rate if c.stage_name == "brake" else c.full_settle_rate
            )
    return {
        **stage_counts,
        "curriculum_fixed": 0,
        "curriculum_window_total": total,
        "curriculum_window_size": size,
        "curriculum_streak": c._promote_streak,
        "curriculum_required": c.consecutive_promote,
        "curriculum_primary": c._window_reached / total if total else None,
        "curriculum_qualified": c._window_light_touch / total if total else None,
        "curriculum_primary_min": primary,
        "curriculum_qualified_min": qualified,
    }
