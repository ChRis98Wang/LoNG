"""Stepping-stone course and first-touch scoring. Only the simulator uses the labels."""

from dataclasses import dataclass, field
import torch

# Row count, side (m), lateral jitter (m), height (m), minimum per-leg coverage.
STAGES = (
    (2, 0.19, 0.000, 0.025, 0.5),
    (4, 0.18, 0.012, 0.030, 0.5),
    (6, 0.16, 0.020, 0.035, 0.67),
    (8, 0.14, 0.025, 0.040, 0.75),
    (8, 0.12, 0.028, 0.045, 0.875),
    (8, 0.10, 0.032, 0.050, 1.0),
)
SCENES = tuple(f"stones_{i}" for i in range(len(STAGES)))
PITCH = 0.22
FIRST = 0.98
SLOTS = max(row[0] for row in STAGES)


def courses(scene, seed):
    """Two rails. The hind wheel centres follow the corresponding front foot rail."""
    names = SCENES if scene == "stones" else (scene,)
    offsets = torch.zeros(len(SCENES), 3)
    boxes = torch.zeros(len(SCENES), 2 * SLOTS, 5)
    for lane, name in enumerate(names):
        level = SCENES.index(name)
        offsets[level, 1] = (lane - (len(names) - 1) / 2) * 16
        count, side, dy, z, _ = STAGES[level]
        rng = torch.Generator().manual_seed(seed + level)
        rows = boxes[level, : 2 * count].reshape(count, 2, 5)
        rows[:, :, 0] = FIRST + PITCH * torch.arange(count)[:, None]
        rows[:, :, 1] = torch.tensor([0.15, -0.15]) + (2 * torch.rand(count, 2, generator=rng) - 1) * dy
        rows[:, :, 2:4] = side * 0.5
        rows[:, :, 4] = z
    return offsets, boxes, len(names)


@dataclass
class StoneCurriculum:
    window: int
    promote: float
    demote: float
    level: int = 0
    results: list = field(default_factory=list)

    def record(self, name, ok):
        if name != SCENES[self.level]:
            return
        self.results.append(bool(ok))
        if len(self.results) >= self.window:
            rate = sum(self.results) / len(self.results)
            self.level = max(
                0, min(self.level + int(rate >= self.promote) - int(rate < self.demote), len(STAGES) - 1)
            )
            self.results.clear()


class Touchdown:
    """One credit per foot per row. A landing needs unloading, contact and correct top height."""

    def __init__(self, n, device):
        self.stages = torch.tensor(STAGES, device=device)
        self.side = torch.tensor([0, 1, 0, 1], device=device)
        self.radii = torch.tensor([0.022, 0.022, 0.070, 0.070], device=device)
        self.next_row = torch.zeros(n, 4, device=device, dtype=torch.long)
        self.hits = torch.zeros_like(self.next_row)
        self.air = torch.zeros_like(self.next_row)
        self.attempts = torch.zeros_like(self.next_row)
        self.error = torch.zeros(n, 4, device=device)
        self.last_x = torch.zeros(n, device=device)
        self.reward = torch.zeros(n, device=device)
        self.phase_hits = torch.zeros_like(self.next_row)
        self.phase_error = torch.zeros(n, 4, device=device)
        self.gap_steps = torch.zeros(n, device=device)

    def reset(self, ids):
        for v in (
            self.next_row,
            self.hits,
            self.air,
            self.attempts,
            self.error,
            self.phase_hits,
            self.last_x,
            self.reward,
            self.phase_error,
            self.gap_steps,
        ):
            v[ids] = 0

    def goals(self, levels):
        x = FIRST + (self.stages[levels, 0] - 1) * PITCH + 0.65
        return torch.stack((x, torch.zeros_like(x), torch.zeros_like(x)), -1)

    def targets(self, boxes):
        indices = 2 * self.next_row.clamp_max(SLOTS - 1) + self.side
        return boxes.gather(1, indices[..., None].expand(-1, -1, 5))

    def supervision(self, boxes, feet, yaw):
        """Foot-to-next-pad displacement in yaw frame and supervision mask."""
        target = self.targets(boxes)
        xy = target[:, :, :2] - feet[:, :, :2]
        c, s = yaw.cos(), yaw.sin()
        delta = xy @ torch.stack((c, -s, s, c), -1).reshape(-1, 2, 2)
        valid = (target[:, :, 4] > 0) & (self.next_row < SLOTS) & (delta.norm(dim=-1) < 1.25)
        return torch.cat((delta, valid[:, :, None]), -1)

    def update(self, levels, boxes, feet, force, phase, x, top_force):
        count = self.stages[levels, 0:1].long()
        # Last 40ms below 2N required. No free hit on reset or during stance.
        down = force > 5
        landing = down & (self.air >= 2)
        self.air = torch.where(force < 2, self.air + 1, 0)
        target = self.targets(boxes)
        active = self.next_row < count
        delta = feet[:, :, :2] - target[:, :, :2]
        distance = delta.norm(dim=-1)
        at_top = (feet[:, :, 2] - self.radii - target[:, :, 4]).abs() < 0.012
        inside = (delta.abs() <= target[:, :, 2:4] - 0.008).all(-1)
        # Repeated landings on the previous stone cannot earn another bonus.
        attempt = landing & active & (delta[:, :, 0] >= -PITCH / 2)
        phase_error = torch.minimum(phase, 1 - phase)
        on_time = phase_error <= 0.16
        self.phase_error += attempt * phase_error
        hit = attempt & inside & at_top & (top_force > 5)
        passed = active & (delta[:, :, 0] > PITCH / 2) & down
        self.hits += hit.long()
        self.phase_hits += (hit & on_time).long()
        self.error += distance * attempt
        self.attempts += attempt.long()
        self.next_row += (hit | passed).long()
        end = FIRST + (count - 1) * PITCH
        zone = (feet[:, :, 0] >= FIRST - PITCH / 2) & (feet[:, :, 0] <= end + PITCH / 2)
        gap = zone & down & ((feet[:, :, 2] - self.radii) < 0.012)
        self.gap_steps += gap.any(1)
        # Bounded signed progress, one-shot impact score and stance cost.
        progress = (x - self.last_x).clamp(-0.04, 0.04)
        self.last_x = x.clone()
        precision = torch.exp(-0.5 * (distance / 0.035).square())
        self.reward = progress + (
            0.15 * hit * (1 + precision + 0.4 * on_time)
            - 0.10 * (attempt & ~hit)
            - 0.12 * passed
            - 0.007 * gap
        ).sum(-1)

    def passed(self, levels):
        threshold = torch.ceil(self.stages[levels, 0] * self.stages[levels, 4] - 1.0e-6)
        enough = (self.hits >= threshold[:, None]).all(1)
        clean = (levels < len(STAGES) - 1) | (self.gap_steps == 0)
        timed = (self.phase_hits >= threshold[:, None] * 0.5).all(1)
        return enough & clean & timed

    def summary(self, ids):
        return torch.cat(
            (
                self.hits[ids],
                self.attempts[ids],
                self.error[ids],
                self.phase_hits[ids],
                self.phase_error[ids],
                self.gap_steps[ids, None],
            ),
            1,
        ).unbind(1)


def episode(row, level, values):
    count = STAGES[level][0]
    hits, tries, errors, timed = values[:4], values[4:8], values[8:12], values[12:16]
    row.update(
        stone_coverage=sum(hits) / (4 * count),
        phase_coverage=sum(timed) / (4 * count),
        floor_contact_s=values[-1] * 0.02,
        landing_count=int(sum(tries)),
        landing_error_sum_m=sum(errors),
    )
    row["phase_error_sum_cycles"] = sum(values[16:20])
    for k, leg in enumerate(("FL", "FR", "RL", "RR")):
        row[leg + "_coverage"] = hits[k] / count
        row[leg + "_landings"] = int(tries[k])
        row[leg + "_error_mm"] = 1000 * errors[k] / tries[k] if tries[k] else None


def aggregate(rows):
    if not rows or "stone_coverage" not in rows[0]:
        return {}
    result = {
        k: sum(r[k] for r in rows) / len(rows)
        for k in (
            "stone_coverage",
            "phase_coverage",
            "floor_contact_s",
            "FL_coverage",
            "FR_coverage",
            "RL_coverage",
            "RR_coverage",
        )
    }
    n = sum(r["landing_count"] for r in rows)
    result["landing_count"] = n
    result["phase_error_cycles"] = sum(r["phase_error_sum_cycles"] for r in rows) / n if n else None
    result["landing_error_mm"] = 1000 * sum(r["landing_error_sum_m"] for r in rows) / n if n else None
    return result
