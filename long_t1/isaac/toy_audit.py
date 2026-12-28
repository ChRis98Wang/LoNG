"""Training/evaluation telemetry only. Never feed these tensors to the policy."""

import torch

from .contact_audit import ContactAudit
from .precision_control import BRAKE_CONTROL, parking_entry
from .task import DT

# Within each group fields can overlap: e.g. excessive speed AND yaw rate.
BLOCKERS = ("position", "heading", "speed", "yaw_rate", "failure")
FAILURES = (
    "nonfoot_contact",
    "tilt",
    "low_base",
    "world_bounds",
    "lane_exit",
    "toy_contact",
    "unqualified_finish",
)
_SAMPLE = (
    "tick",
    "base_x_m",
    "base_y_m",
    "distance_m",
    "heading_rad",
    "speed_m_s",
    "yaw_rate_rad_s",
    "odom_error_m",
    "actor_pre_distance_m",
    "actor_pre_yaw_rad",
    "moving",
    "eligible",
)
_COUNTS = (
    "pose_ticks",
    "moving_in_pose_ticks",
    "ineligible_pose_ticks",
    "toy_over_threshold_ticks",
    "hold_breaks",
)
_PEAKS = ("net_peak_n", "floor_peak_n", "residual_peak_n", "audit_peak_x_m", "longest_hold_ticks")
_ENTRY = ("actor_pre_distance_ok", "actor_pre_yaw_ok")


class ToyAudit:
    """Keep reduced statistics on device. Read only completed rows before reset."""

    def __init__(self, n, device, state=None, *, knee_ab=False):
        self.contacts = ContactAudit(state, require_pairs=knee_ab) if state is not None else None
        self.knee = None
        if knee_ab:
            from .knee_trial import KneeTrial

            self.knee = KneeTrial(state, self.contacts)

        def zeros(*shape):
            return torch.zeros(n, *shape, device=device)

        self.closest, self.entry, self.capture = (zeros(len(_SAMPLE) + len(_ENTRY)) for _ in range(3))
        self.park_counts = zeros(6)
        self.min_gap = zeros(1)
        self.peaks = zeros(len(_PEAKS))
        self.counts = zeros(len(_COUNTS))
        self.blocks = zeros(len(BLOCKERS))
        self.breaks = zeros(len(BLOCKERS))
        self.failure = zeros(len(FAILURES))
        self.reset(slice(None))

    def reset(self, ids):
        for value in (
            self.entry,
            self.capture,
            self.peaks,
            self.counts,
            self.blocks,
            self.breaks,
            self.failure,
            self.park_counts,
        ):
            value[ids] = 0
        if self.contacts is not None:
            self.contacts.reset(ids)
        if self.knee is not None:
            self.knee.reset(ids)
        self.min_gap[ids] = torch.inf
        self.closest[ids, _SAMPLE.index("distance_m")] = torch.inf

    @torch.no_grad()
    def observe(self, s, actor_goal, previous_hold, pose, net, floor, load, impact=None):
        # 'actor_goal' and moving are from the action that produced this state.
        # Entry uses the actual latched signal, excluding terminal failed passes.
        ticks = s.episode_length_buf
        if self.contacts is not None:
            self.contacts.observe(ticks, net, floor, impact, load)
        if self.knee is not None:
            self.knee.observe(s, load)
        yaw_rate = s.angular[:, 2].abs()
        park = getattr(s, "precision_stage", None) == "park"
        if park:
            distance_ok, yaw_ok = parking_entry(
                actor_goal, s.task["pos_tol_m"], s.task["yaw_tol_rad"], getattr(s, "park_control", None)
            )
        sample = torch.stack(
            (
                ticks,
                s.pos[:, 0],
                s.pos[:, 1],
                s.distance,
                s.heading,
                s.speed,
                yaw_rate,
                (s.odom.pose[:, :2] - s.pos[:, :2]).norm(dim=-1),
                actor_goal[:, 2].expm1(),
                torch.atan2(actor_goal[:, 4], actor_goal[:, 3]),
                s.moving,
                s.signals.eligible,
                # Padding in non-Park traces is discarded on readout.
                distance_ok if park else s.near,
                yaw_ok if park else s.near,
            ),
            dim=1,
        )
        for dest, take in (
            (self.closest, s.distance < self.closest[:, _SAMPLE.index("distance_m")]),
            (self.entry, s.signals.reached & (self.entry[:, 0] == 0)),
            (self.capture, pose & (self.capture[:, 0] == 0)),
        ):
            torch.where(take[:, None], sample, dest, out=dest)
        torch.minimum(self.min_gap, s.signals.foot_clearance.amin(-1, keepdim=True), out=self.min_gap)
        cfg = s.signals.cfg
        over = load > cfg.get("collision_force_threshold_n", 0.5)
        # Match the dwell predicate before the separate finish-quality veto.
        blocked = torch.stack(
            (
                ~s.near,
                s.heading.abs() > s.task["yaw_tol_rad"],
                s.speed >= 0.15,
                yaw_rate >= 0.30,
                s.failed & ~s.settled,
            ),
            dim=1,
        )
        interrupted = (previous_hold > 0) & ~s.stopped
        self.blocks += blocked & s.signals.reached[:, None]
        self.breaks += blocked & interrupted[:, None]
        unlocked = pose & s.moving
        if park:
            # The denominators are always post-step truth. Store just the
            # margins and overlaps, then partition them on episode readout.
            far, off = unlocked & ~distance_ok, unlocked & ~yaw_ok
            fast, turn = pose & blocked[:, 2], pose & blocked[:, 3]
            self.park_counts += torch.stack((far, off, far & off, fast, turn, fast & turn), dim=1)
        self.counts += torch.stack(
            (
                pose,
                unlocked,
                pose & ~s.signals.eligible,
                over,
                interrupted,
            ),
            dim=1,
        )
        # Same physics history and same vector subtraction as the event detector.
        peaks = torch.stack(
            (
                net.norm(dim=-1).amax((1, 2)),
                floor.norm(dim=-1).amax((1, 2)),
                load,
                s.pos[:, 0],
                s.hold,
            ),
            dim=1,
        )
        torch.maximum(self.peaks, peaks, out=self.peaks)
        self.failure.copy_(
            torch.stack(
                (
                    s.bad,
                    s.tilt > 0.5,
                    s.height < 0.21,
                    s.outside,
                    s.pos[:, 1].abs() > 0.55,
                    over & bool(cfg.get("terminate_on_toy_contact", False)),
                    s.settled & ~s.signals.clean,
                ),
                dim=1,
            )
        )

    def records(self, s, ids):
        """One packed transfer. Time remaining excludes the entry tick itself."""
        park = getattr(s, "precision_stage", None) == "park"
        packed = torch.cat(
            (
                s.goals,
                s.limit[:, None],
                self.min_gap,
                self.closest,
                self.entry,
                self.capture,
                self.peaks,
                self.counts,
                self.blocks,
                self.breaks,
                self.failure,
                self.park_counts,
            ),
            1,
        )
        width = packed.shape[1]
        packed = packed[ids]
        if self.contacts is not None:
            packed = torch.cat((packed, self.contacts.pack(ids)), 1)
        if self.knee is not None:
            self.knee.finish(s, ids)
        for values in packed.cpu().numpy():
            it = iter(values[:width].tolist())
            x, y, yaw, limit = (next(it) for _ in range(4))
            gap = next(it)
            row = {
                "min_foot_toy_gap_m": None if gap == float("inf") else gap,
                "goal_x_m": x,
                "goal_y_m": y,
                "goal_yaw_rad": yaw,
                "budget_s": limit * DT,
                "hold_required_ticks": s.hold_ticks,
                "position_tolerance_m": s.task["pos_tol_m"],
                "yaw_tolerance_rad": s.task["yaw_tol_rad"],
            }
            for key in ("closest", "first_entry", "first_capture"):
                snap = {name: next(it) for name in _SAMPLE}
                for name in _ENTRY:
                    value = next(it)
                    if park:
                        snap[name] = bool(value)
                if not snap["tick"]:
                    row[key] = None
                    continue
                snap["tick"] = int(snap["tick"])
                snap["remaining_s"] = (limit - snap["tick"]) * DT
                snap["eligible"] = bool(snap["eligible"])
                snap["moving"] = bool(snap["moving"])
                row[key] = snap
            row["min_distance_m"] = row["closest"]["distance_m"]
            row.update((name, next(it)) for name in _PEAKS)
            row["longest_hold_s"] = row.pop("longest_hold_ticks") * DT
            row.update((name, int(next(it))) for name in _COUNTS)
            row["blocked_ticks_after_entry"] = {name: int(next(it)) for name in BLOCKERS}
            row["hold_break_causes"] = {name: int(next(it)) for name in BLOCKERS}
            row["failure_causes"] = [name for name in FAILURES if next(it)]
            if park:
                far, off, both, fast, turn, combined = (int(next(it)) for _ in range(6))
                pose, unlocked = row["pose_ticks"], row["moving_in_pose_ticks"]
                row["park_entry_scale"] = 1.0 if getattr(s, "park_control", None) == BRAKE_CONTROL else 0.70
                row["park_pose_counts"] = {
                    "locked_ticks": pose - unlocked,
                    "lock_distance_ticks": far - both,
                    "lock_yaw_ticks": off - both,
                    "lock_both_ticks": both,
                    "lock_anomaly_ticks": unlocked - far - off + both,
                    "speed_ticks": fast - combined,
                    "yaw_rate_ticks": turn - combined,
                    "speed_both_ticks": combined,
                    "stopped_ticks": pose - fast - turn + combined,
                }
            if self.contacts is not None:
                causes = row["failure_causes"]
                row.update(self.contacts.details(values[width:], bool(causes), "nonfoot_contact" in causes))
                if self.knee is not None:
                    row.update(self.knee.rows[int(values[width])])
            yield row
