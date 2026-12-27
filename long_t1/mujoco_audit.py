"""Post-decision only: MuJoCo contact impulses, foot targets and measured touchdowns."""

import math

import mujoco as mj
import numpy as np
import torch

from .isaac.placement_trace import PlacementTrace
from .isaac.placement_tracking import (
    LOCK_KEYS,
    REAR_KEYS,
    LockedChoice,
    PlacementTracker,
)
from .isaac.world import LEGS
from .toy_overlay import render_course


class ContactAudit:
    def __init__(self, m, boxes, goal, device, *, parts_per_toy=1):
        self.boxes = boxes
        self.goal = goal
        if parts_per_toy not in (1, 2) or len(boxes) % parts_per_toy:
            raise ValueError("Expected complete toy footprints")
        self.parts_per_toy = parts_per_toy
        self.toy_count = len(boxes) // parts_per_toy
        # The solver and ToF retain all parts. Both parts report one toy ID.
        self.toy = {
            m.geom(f"toy_{i}").id: i // parts_per_toy for i in range(len(boxes))
        }
        self.foot = {m.geom(f"foot_{leg}").id: i for i, leg in enumerate(LEGS)}
        self.sites = [m.site(f"sole_{leg}").id for leg in LEGS]
        self.floor = m.geom("floor").id
        self.trace = PlacementTrace(0, device, score_policy=True)
        self.tracker = PlacementTracker(1, device)
        self.events = 0
        self.peak = 0.0
        self.active = False
        self.touched = set()
        self.all_hits = set()
        self.load = np.zeros(4)
        self.support = np.zeros(4)
        self.force = np.zeros(6)

    def command(self, d, target):
        # Score the choice in the *pre-action* true lane frame, after the policy returned.
        x = torch.as_tensor(
            np.r_[d.qpos[:3], d.qpos[4:7], d.qpos[3]],
            device=self.trace.count.device,
            dtype=torch.float32,
        )[None]
        self.trace.command(x, x.new_zeros(1, 3), x.new_tensor(target)[None])

    def start_interval(self):
        # Keep the last interval visible until the frame preceding the next step.
        self.touched.clear()
        self.load.fill(0)
        self.tick_peak = 0.0

    def substep(self, m, d):
        # Sample actual solver contacts before mj_forward. Include non-foot toy contacts.
        self.support.fill(0)
        for j in range(d.ncon):
            a, b = d.contact[j].geom
            if a in self.toy or a == self.floor:
                a, b = b, a
            if b not in self.toy and b != self.floor:
                continue
            mj.mj_contactForce(m, d, j, self.force)
            normal = float(self.force[0])
            if a in self.foot:
                self.support[self.foot[a]] += normal
            if b in self.toy:
                self.tick_peak = max(self.tick_peak, normal)
                if a in self.foot:
                    self.load[self.foot[a]] = max(self.load[self.foot[a]], normal)
                if normal > 0.5:
                    self.touched.add(self.toy[b])

    def finish(self, d, moving):
        # Count transitions from a clear 20 ms control interval to a loaded interval.
        self.events += int(bool(self.touched) and not self.active)
        self.active = bool(self.touched)
        self.all_hits.update(self.touched)
        self.peak = max(self.peak, self.tick_peak)
        feet = torch.as_tensor(
            d.site_xpos[self.sites], device=moving.device, dtype=torch.float32
        )[None]
        # No oracle labels. Only use the selected-target and collision channels of the tracker.
        self.tracker.update(
            feet,
            feet.new_tensor(self.support)[None],
            feet[..., :2],
            torch.zeros((1, 4), device=moving.device, dtype=torch.bool),
            feet.new_tensor(self.load)[None],
            moving,
            choice=self.trace.choice,
        )

    def summary(self):
        t = self.tracker
        choice = self.trace.choice
        result = {
            "toy_count": self.toy_count,
            "toy_events_mj": self.events,
            "peak_toy_normal_n": round(self.peak, 2),
            "contacted_toy_ids": sorted(i + 1 for i in self.all_hits),
            "moving_touchdowns": int(t.totals()[0, 5]),
            "foot_swing_contacts": int(t.totals()[0, 6]),
            "foot_impact_contacts": int(t.totals()[0, 7]),
        }
        if choice is None:
            return result
        n, err, hits = t.selected[0].tolist()
        result.update(
            selected_tracked=int(n),
            selected_hits_2cm=int(hits),
            selected_error_mm=round(1000 * err / n, 1) if n else None,
        )
        result.update(zip(REAR_KEYS, t.rear[0].tolist(), strict=True))
        if isinstance(choice, LockedChoice):
            result.update(
                zip(LOCK_KEYS, map(int, t.lock_counts[0].tolist()), strict=True)
            )
        return result

    def course(self, d, size):
        rot = d.body("BASELINK").xmat
        pose = (*d.qpos[:2], math.atan2(rot[3], rot[0]))
        choice = self.trace.choice
        targets = None
        if choice is not None:
            targets = (
                choice[0][0]
                .masked_fill(~choice[1][0, :, None], torch.nan)
                .cpu()
                .numpy()
            )
        return render_course(
            self.boxes,
            self.goal,
            pose,
            d.site_xpos[self.sites],
            touching=self.touched,
            parts_per_toy=self.parts_per_toy,
            locks=targets,
            size=size,
        )
