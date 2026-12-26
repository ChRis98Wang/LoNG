"""Stepping-stone course and first-touch scoring. Only the simulator uses the labels."""

from dataclasses import dataclass, field
import torch

# Row count, side (m), maximum lateral displacement (m), height (m), minimum per-leg coverage.
STAGES = (
    (2, 0.19, 0.000, 0.025, 0.5),
    (4, 0.18, 0.012, 0.030, 0.5),
    (6, 0.16, 0.020, 0.035, 0.67),
    (8, 0.14, 0.025, 0.040, 0.75),
    (8, 0.12, 0.060, 0.045, 0.875),
    (8, 0.10, 0.060, 0.050, 1.0),
)
SCENES = tuple(f"stones_{i}" for i in range(len(STAGES)))
PITCH = 0.22
FIRST = 0.98
SLOTS = max(row[0] for row in STAGES)


def _row_centres(level, rng):
    """Build a bounded varying stride, anchored to the existing finish goal."""
    count, _, dy, _, _ = STAGES[level]
    x = FIRST + PITCH * torch.arange(count)
    if level >= 2:
        # Construct backwards from a fixed final row. Adjacent row centres
        # stay within 19–25 cm longitudinally, including at the anchor.
        step = (0.0, 0.0, 0.012, 0.020, 0.025, 0.030)[level]
        shifts = (2 * torch.rand(count - 1, generator=rng) - 1) * step
        x[:-1] += shifts.cumsum(0).clamp(-0.06, 0.06).flip(0)
    rail = torch.tensor([0.15, -0.15])
    if level < 4:
        return x, rail + (2 * torch.rand(count, 2, generator=rng) - 1) * dy

    # A straight stride along the nominal rails must miss both bends even
    # on the 12 cm pads. Offset the pair together, preserving stance width.
    # Anchors are separated by >= 3 pitches to limit lateral change per step.
    first = int(torch.randint(1, 3, (), generator=rng))
    last = int(torch.randint(count - 3, count - 1, (), generator=rng))
    sign = 2 * torch.randint(0, 2, (), generator=rng) - 1
    t = ((torch.arange(count) - first) / (last - first)).clamp(0, 1)
    bend = (dy - 0.003) * sign * (1 - 2 * t)
    jitter = (2 * torch.rand(count, 2, generator=rng) - 1) * 0.003
    return x, rail + bend[:, None] + jitter


def courses(scene, seed):
    """Two rails. The hind wheel centres follow the corresponding front foot rail."""
    names = SCENES if scene == "stones" else (scene,)
    offsets = torch.zeros(len(SCENES), 3)
    boxes = torch.zeros(len(SCENES), 2 * SLOTS, 5)
    for lane, name in enumerate(names):
        level = SCENES.index(name)
        offsets[level, 1] = (lane - (len(names) - 1) / 2) * 16
        count, side, _, z, _ = STAGES[level]
        rng = torch.Generator().manual_seed(seed + level)
        rows = boxes[level, : 2 * count].reshape(count, 2, 5)
        x, y = _row_centres(level, rng)
        rows[:, :, 0] = x[:, None]
        rows[:, :, 1] = y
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
        self.row_ids = torch.arange(SLOTS, device=device)
        self.next_row = torch.zeros(n, 4, device=device, dtype=torch.long)
        self.hits = torch.zeros_like(self.next_row)
        self.air = torch.zeros_like(self.next_row)
        self.attempts = torch.zeros_like(self.next_row)
        self.error = torch.zeros(n, 4, device=device)
        self.planned_error = torch.zeros_like(self.error)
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
            self.planned_error,
            self.phase_hits,
            self.last_x,
            self.reward,
            self.phase_error,
            self.gap_steps,
        ):
            v[ids] = 0

    def goals(self, levels):
        # _row_centres fixes the final x, so the goal stays 65 cm beyond it.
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
        # Arm after two consecutive unloaded ticks. Retain the armed state
        # across the 2–5 N transition band until the first loaded tick.
        down = force > 5
        armed = self.air >= 2
        landing = down & armed
        self.air = torch.where(down, 0, torch.where(armed, 2, torch.where(force < 2, self.air + 1, 0)))

        # Partition by the actual midpoints of adjacent rows on this layout.
        # Rows on the two rails share x. Exclude padding and the approach/exit.
        row_x = boxes[:, ::2, 0]
        centres = row_x.gather(1, count - 1)
        approach = row_x[:, :1] - (row_x[:, 1:2] - row_x[:, :1]) * 0.5
        exit_x = centres + (centres - row_x.gather(1, count - 2)) * 0.5
        foot_x = feet[:, :, 0]
        zone = (foot_x >= approach) & (foot_x <= exit_x)
        midpoints = 0.5 * (row_x[:, :-1] + row_x[:, 1:])
        valid = self.row_ids[1:] < count
        owner = ((foot_x[:, :, None] >= midpoints[:, None]) & valid[:, None]).sum(-1)
        indices = 2 * owner + self.side
        target = boxes.gather(1, indices[..., None].expand(-1, -1, 5))
        delta = feet[:, :, :2] - target[:, :, :2]
        distance = delta.norm(dim=-1)
        at_top = (feet[:, :, 2] - self.radii - target[:, :, 4]).abs() < 0.012
        inside = (delta.abs() <= target[:, :, 2:4] - 0.008).all(-1)

        # A skip closes all passed rows at once and still evaluates this
        # landing on its own row. Never issue another bonus on a closed row.
        attempt = landing & zone & (owner >= self.next_row)
        phase_error = torch.minimum(phase, 1 - phase)
        on_time = phase_error <= 0.16
        hit = attempt & inside & at_top & (top_force > 5)
        advance_to = torch.where(foot_x > exit_x, count, owner)
        skipped = (advance_to - self.next_row).clamp_min(0) * down
        planned = self.targets(boxes)
        self.planned_error += (feet[:, :, :2] - planned[:, :, :2]).norm(dim=-1) * attempt
        self.phase_error += attempt * phase_error
        self.hits += hit.long()
        self.phase_hits += (hit & on_time).long()
        self.error += distance * attempt
        self.attempts += attempt.long()
        self.next_row += skipped + hit.long()
        gap = zone & down & ((feet[:, :, 2] - self.radii) < 0.012)
        self.gap_steps += gap.any(1)
        # Bounded signed progress, one-shot impact score and stance cost.
        progress = (x - self.last_x).clamp(-0.04, 0.04)
        self.last_x = x.clone()
        precision = torch.exp(-0.5 * (distance / 0.035).square())
        self.reward = progress + (
            0.15 * hit * (1 + precision + 0.4 * on_time)
            - 0.10 * (attempt & ~hit)
            - 0.12 * skipped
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
                (self.next_row[ids] - self.hits[ids]).sum(1, keepdim=True),
                self.planned_error[ids].sum(1, keepdim=True),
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
        skipped_rows=int(values[20]),
        planned_error_sum_m=values[21],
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
    result["skipped_rows"] = sum(r["skipped_rows"] for r in rows)
    result["planned_error_mm"] = 1000 * sum(r["planned_error_sum_m"] for r in rows) / n if n else None
    result["phase_error_cycles"] = sum(r["phase_error_sum_cycles"] for r in rows) / n if n else None
    result["landing_error_mm"] = 1000 * sum(r["landing_error_sum_m"] for r in rows) / n if n else None
    return result
