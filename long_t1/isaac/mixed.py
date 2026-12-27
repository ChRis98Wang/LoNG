"""V14 concurrent course. All proportions are environment slots, not episode counts."""

from __future__ import annotations

import copy
import math
from functools import lru_cache

import torch

from ..odom_runtime import SCHEMA
from .toy_world import TOY_COUNTS

WALK = len(TOY_COUNTS)
BRAKE, FULL = WALK + 1, WALK + 2

# First global iteration, walk %, stop %, toy %, toy penalty multiplier.
BANDS = (
    (1, 90, 0, 10, 0.25),
    (501, 60, 20, 20, 0.40),
    (1001, 30, 20, 50, 0.65),
    (2001, 10, 20, 70, 0.85),
    (4001, 5, 10, 85, 1.00),
)


def band(iteration):
    return next(row for row in reversed(BANDS) if max(1, iteration) >= row[0])


def collision_scale(iteration):
    return band(iteration)[-1]


@lru_cache(maxsize=64)
def _stride(n):
    if n < 2:
        raise ValueError("Mixing needs at least two environments")
    stride = max(1, round(n * 0.618))
    while math.gcd(stride, n) != 1:
        stride -= 1
    return stride


def ranks(ids, n):
    # A permutation distributes both training and held-out rows across tasks.
    return (ids * _stride(n) + n // 2) % n


def mixed_levels(ids, num_envs, iteration, level):
    """Keep old toy slots as the toy fraction grows. Reassign only on reset."""
    if not 0 <= level < WALK:
        raise ValueError("Mixed curriculum needs an active toy tier")
    _, _, stop, toy, _ = band(iteration)
    n_toy = min(num_envs - 1, max(1, (num_envs * toy + 50) // 100))
    n_stop = min(num_envs - 1 - n_toy, (num_envs * stop + 50) // 100)
    rank = ranks(ids, num_envs)
    empty = torch.where(rank < n_toy + n_stop, BRAKE + rank % 2, WALK)
    return torch.where(rank < n_toy, level, empty).long()


def validate_source(ckpt):
    """Reject frozen actors, short tests and missing training state before allocation."""
    cfg = ckpt["config"]
    toy = cfg["toy"]
    c = toy["curriculum"]
    meta = cfg.get("gru_odom") or {}
    odom = ckpt.get("gru_odom") or {}
    if (
        cfg.get("backend") != "isaaclab"
        or cfg.get("actor_schema") != "t1-odo-z-v1"
        or cfg.get("toy_outcome_schema") != "settled-v1"
        or not c.get("staged")
        or c.get("profile") not in ("fresh12", "mixed14")
        or toy["scene"]["name"] != "curriculum"
        or not toy["scene"].get("random_shapes")
        or toy["scene"].get("layout_variant", -1) != -1
        or cfg.get("fresh_smoke")
        or cfg.get("mixed_smoke")
        or "pff" in cfg
        or cfg.get("placement", {}).get("method", "risk")
        not in ("risk", "probability", "clearance", "swing")
        or cfg["train"]["steps"] != 64
        or ckpt["iteration"] < 1
    ):
        raise ValueError("Expected a regular fresh13 or mixed14 training checkpoint")
    if (
        meta.get("schema") != SCHEMA
        or not meta.get("joint")
        or not odom.get("model")
        or not odom.get("optimizer", {}).get("state")
        or not ckpt.get("model")
        or not ckpt.get("optimizer", {}).get("state")
        or odom.get("updates", 0) < 1
    ):
        raise ValueError("Missing trained policy, joint GRU or optimizer state")
    if c["profile"] == "fresh12" and meta["gain"] != 0:
        raise ValueError("Migration requires an analytic baseline")
    if "stage_episodes" not in ckpt["curriculum"]:
        raise ValueError("Missing staged curriculum counters")


def migrate(ckpt):
    """Reuse policy, GRU, optimizers and global iteration, never empty-stage gates."""
    validate_source(ckpt)
    cfg = copy.deepcopy(ckpt["config"])
    saved = dict(ckpt["curriculum"])
    c = cfg["toy"]["curriculum"]
    if c["profile"] != "mixed14":
        before = saved["level"]
        if not 0 <= before <= FULL:
            raise ValueError("Unknown source level")
        cfg["mix_from"] = {"iteration": ckpt["iteration"], "level": before}
        if before >= WALK:
            saved.update(
                level=0,
                _window_total=0,
                _window_reached=0,
                _window_light_touch=0,
                _promote_streak=0,
                _demote_streak=0,
                stage_episodes=0,
            )
        saved.update(start_stage="toys", start_level=saved["level"], forced_total=0)
        c.update(start_stage="toys", start_level=saved["level"], profile="mixed14")
    if saved["level"] not in range(WALK):
        raise ValueError("Mixed checkpoint has an invalid toy tier")
    return dict(ckpt, config=cfg, curriculum=saved)


def mixed_metrics(metrics, records, levels, iteration):
    """Keep separate denominators. Return toy rows for all legacy episode metrics."""
    walk = [r for r in records if r["stage"] == "walk"]
    stop = [r for r in records if r["stage"] in ("brake", "full")]
    toys = [r for r in records if r["stage"] == "toys"]
    _, w, s, t, scale = band(iteration)
    fractions = torch.stack(
        [
            (levels == WALK).float().mean(),
            (levels > WALK).float().mean(),
            (levels < WALK).float().mean(),
        ]
    )
    a, b, c = fractions.tolist()
    metrics.update(
        mixed_course=1,
        mix_walk=w / 100,
        mix_stop=s / 100,
        mix_toy=t / 100,
        active_walk=a,
        active_stop=b,
        active_toy=c,
        collision_scale=scale,
        all_episodes=len(records),
        episodes=len(toys),
        walk_episodes=len(walk),
        stop_episodes=len(stop),
        toy_episodes=len(toys),
    )
    for rows, source, key in (
        (walk, "reached", "walk_reach_rate"),
        (stop, "settled", "stop_settle_rate"),
        (toys, "reached", "toy_reach_rate"),
        (toys, "settled", "toy_settle_rate"),
        (toys, "zero_collision", "toy_zero_rate"),
    ):
        if rows:
            metrics[key] = sum(r[source] for r in rows) / len(rows)
    if toys:
        metrics["toy_failure_rate"] = sum(r["reason"] == "failure" for r in toys) / len(
            toys
        )
    return toys


def verify_initial_mix(task):
    """Check the realized, unpadded geometry once before the first policy action."""
    ids = torch.arange(task.levels.numel(), device=task.levels.device)
    expected = task.reset_levels(ids)
    # Each randomized toy occupies exactly two positive-height parts.
    parts = (task.boxes[..., 4] > 0).sum(-1)
    counts = task.levels.new_tensor((*TOY_COUNTS, 0, 0, 0))
    if not torch.equal(expected, task.levels) or not torch.equal(
        parts, 2 * counts[expected]
    ):
        raise RuntimeError(
            "Mixed course reset disagrees with the scheduled tiers or active toy geometry"
        )
    return int((parts > 0).sum().item())
