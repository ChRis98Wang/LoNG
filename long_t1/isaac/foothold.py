"""Dense toy-course features and rewards. Everything here stays on the simulation device."""

import torch

from .task import DT


class ToySignals:
    """Track one debounced event from first impact to last force across all links."""

    def __init__(self, n, device, cfg):
        self.cfg = cfg
        self.radius = torch.tensor([0.022, 0.022, 0.07, 0.07], device=device)
        self.previous_x = torch.zeros(n, device=device)
        self.events = torch.zeros(n, device=device, dtype=torch.long)
        (
            self.peak,
            self.last_peak,
            self.clear,
            self.guard,
            self.near,
            self.step_pen,
            self.bonus,
            self.route,
        ) = torch.zeros(8, n, device=device)
        self.active, self.clean, self.paid, self.reached = torch.zeros(4, n, device=device, dtype=torch.bool)

    def reset(self, ids):
        # Only per-environment history is indexed by ids. The radius table
        # is indexed by leg even when the batch happens to have four rows.
        for value in (
            self.previous_x,
            self.events,
            self.peak,
            self.last_peak,
            self.clear,
            self.guard,
            self.near,
            self.step_pen,
            self.bonus,
            self.route,
            self.active,
            self.clean,
            self.paid,
            self.reached,
        ):
            value[ids] = 0

    def update(self, mask, load, feet, boxes, base, goal, reached, failed):
        cfg = self.cfg
        load = load * mask
        touching = load > cfg.get("collision_force_threshold_n", 0.5)
        new = touching & ~self.active
        self.events += new.long()
        self.clear = torch.where(touching, 0.0, self.clear + DT)
        self.active = touching | (self.active & (self.clear < cfg.get("collision_debounce_s", 0.02)))
        before = self.last_peak
        self.last_peak = torch.where(self.active, torch.maximum(load, before), 0.0)
        increase = (torch.log1p(self.last_peak) - torch.log1p(before)).clamp_min(0)
        self.peak = torch.maximum(self.peak, load)

        # Exact distance to the finite toy volume; high swing gets no proximity penalty.
        if not boxes.size(1):
            self.step_pen.zero_()
            self.route.zero_()
            self.bonus.zero_()
            return
        xyd = ((feet[:, :, None, :2] - boxes[:, None, :, :2]).abs() - boxes[:, None, :, 2:4]).clamp_min(0)
        dz = (feet[:, :, None, 2] - boxes[:, None, :, 4]).clamp_min(0)
        r = self.radius
        dist = (xyd.square().sum(-1) + dz.square()).masked_fill(boxes[:, None, :, 4] <= 0, torch.inf)
        d = dist.amin(-1).sqrt() - r
        warn = cfg.get("proximity_warn_dist_m", 0.08)
        peak = cfg.get("proximity_peak_dist_m", 0.01)
        self.near = ((warn - d) / max(warn - peak, 1.0e-6)).clamp(0, 1).mean(1) * mask
        # Event costs are impulses. Duration/clearance are per-second rates.
        self.step_pen = (
            new * cfg.get("collision_event_penalty", 0.25)
            + increase * cfg.get("collision_log_peak_weight", 0.2)
            + DT
            * (
                touching * cfg.get("collision_duration_weight", 0.5)
                + self.near * cfg.get("foothold_edt_shaping_weight", cfg.get("proximity_weight", 0.6))
            )
        )
        lateral = base[:, 1] - goal[:, 1] * (base[:, 0] / goal[:, 0].clamp_min(0.1)).clamp(0, 1)
        guard = (lateral.abs() - cfg.get("route_guard_free_half_m", 0.14)).clamp_min(0) * mask
        clip = cfg.get("route_guard_clip", 0.12)
        self.route = (
            (self.guard - guard).clamp(-clip, clip)
            * cfg.get("route_guard_weight", 1.0)
            * float(cfg.get("route_guard_enabled", True))
        )
        # Signed progress provides navigation signal before the sparse goal gate opens.
        dx = (base[:, 0].clamp(0, 3.12) - self.previous_x).clamp(-0.05, 0.05)
        self.route += dx * mask * cfg.get("progress_per_m", 1.0)
        self.previous_x = base[:, 0].clamp(0, 3.12)
        self.guard = guard
        self.reached |= mask & reached & ~failed
        strict = cfg.get("strict_zero_collision", False)
        allowed = (self.events <= cfg.get("light_touch_max_events", 2)) & (
            self.peak <= cfg.get("light_touch_max_peak_n", 60.0)
        )
        self.clean = self.reached & ~failed & ((self.events == 0) if strict else allowed)
        self.bonus = (self.clean & ~self.paid) * cfg.get(
            "zero_collision_bonus" if strict else "light_touch_bonus", 0.0
        )
        self.paid |= self.clean


def trot_rate(force, phase, robot):
    """Reward the intended diagonal only, not four planted feet or simultaneous flight."""
    fl, fr, rl, rr = (force > 5).unbind(1)
    diag = (fl & rr & ~fr & ~rl) | (fr & rl & ~fl & ~rr)
    wrong = ((fl == fr) & (rl == rr) & (fl != rl)) | ((fl == rl) & (fr == rr) & (fl != fr))
    matched = ((force > 5) == (phase.stance > 0.5)).all(1)
    return phase.activity * (
        (diag & matched) * robot.get("trot_support_weight", 0.0)
        - wrong * robot.get("anti_bound_pace_weight", 0.0)
    )


class HeightIndex:
    """Exact static box lookup. Bin once on CPU; test only overlapping candidates per query."""

    def __init__(self, boxes, device):
        # 10 cm bins, covering the course. Do not quantize the queried coordinates.
        import numpy as np

        a = boxes.numpy()
        cells = np.zeros((len(a), 100, 80), dtype=np.int32)
        runs = []
        for i, row in enumerate(a):
            for j, (x, y, hx, hy, h) in enumerate(row):
                if h <= 0:
                    continue
                x0, x1 = (
                    int((x - hx + 4) * 10 - 0.001),
                    int((x + hx + 4) * 10 + 0.001) + 1,
                )
                y0, y1 = (
                    int((y - hy + 4) * 10 - 0.001),
                    int((y + hy + 4) * 10 + 0.001) + 1,
                )
                assert 0 <= x0 < x1 <= 100 and 0 <= y0 < y1 <= 80
                sl = (i, slice(x0, x1), slice(y0, y1))
                runs.append((sl, j + 1))
                cells[sl] += 1
        table = np.zeros((*cells.shape, max(1, int(cells.max()))), np.int64)
        for sl, j in runs:
            cells[sl] -= 1
            np.put_along_axis(table[sl], cells[sl][..., None], j, axis=-1)
        self.index = torch.from_numpy(table).to(device)
        self.boxes = torch.nn.functional.pad(boxes, (0, 0, 1, 0)).to(device)

    def height(self, levels, xy):
        ids = levels[:, None]
        x, y = ((xy + 4) * 10).floor().long().unbind(-1)
        bins = self.index[ids, x.clamp(0, 99), y.clamp(0, 79)]
        result = xy[..., 0].new_zeros(x.shape)
        for j in range(bins.size(-1)):
            box = self.boxes[ids, bins[..., j]]
            inside = ((xy - box[..., :2]).abs() <= box[..., 2:4]).all(-1)
            result = torch.maximum(result, box[..., 4] * inside)
        return result
