"""Evaluation only. Shadow the strict stop, then observe recovery on the same trajectory."""

import math

import torch

from .staged import BASE_HIT_N, FLOOR_HIT_N
from .task import DT
from .toy_world import TOY_SCENES

KNEES = {f"{side}_KNEE_Link" for side in ("FL", "FR", "RL", "RR")}
MIN_HEIGHT_M = 0.26  # relative to terrain under the base
MAX_TILT_DEG = 15.0
HOLD = round(0.30 / DT)
WINDOW = round(2.0 / DT)
PUSH = round(0.20 / DT)
GAP = round(0.10 / DT)
FORWARD_M = 0.30
BLOCKS = (
    None,
    "other_failure",
    "floor",
    "base",
    "other_link",
    "unconfirmed",
    "posture",
    "strict_toy",
)


def stable(sample):
    """Same xyzw orientation convention as ContactAudit. Reject stale or invalid poses."""
    tilt = 2 * (sample[:, 5].square() + sample[:, 6].square())
    return (
        (sample[:, 0] >= 0)
        & torch.isfinite(sample).all(-1)
        & (tilt <= 1 - math.cos(math.radians(MAX_TILT_DEG)))
        & (sample[:, 4] >= MIN_HEIGHT_M)
    )


class KneeTrial:
    """Allow only positively identified, upright knee/toy hits in a fixed toy evaluation."""

    def __init__(self, state, contacts):
        if (
            not state.staged
            or state.scene_name not in TOY_SCENES
            or contacts.pairs is None
        ):
            raise ValueError(
                "Knee A/B requires a fixed staged toy scene and Newton partner IDs"
            )
        if not KNEES.issubset(contacts.names) or contacts.hard_n <= 0:
            raise ValueError(
                "Expected all four T1 knee sensors and a positive hard contact limit"
            )
        self.trace = contacts
        self.owners = contacts.pairs.toy_owners()
        device, n = state.device, state.num_envs
        self.knees = torch.tensor([v in KNEES for v in contacts.names], device=device)
        self.nonfeet = torch.tensor(
            [i in contacts.nonfeet for i in range(len(contacts.names))], device=device
        )
        self.indices = contacts.index
        self.cfg = state.signals.cfg
        self.counters = torch.zeros(n, 7, dtype=torch.long, device=device)
        (
            self.start,
            self.hold,
            self.recovered_at,
            self.push,
            self.longest,
            self.last_touch,
            self.bouts,
        ) = self.counters.unbind(1)
        self.values = torch.zeros(n, 5, device=device)
        self.x0, self.dx, self.peak, self.cost, self.bout_peak = self.values.unbind(1)
        self.baseline = [None] * n
        self.rows = {}

    def reset(self, ids):
        # start == 0 invalidates the old shadow until the next first crossing.
        self.counters[ids] = 0
        self.values[ids] = 0

    def filter_failure(self, s, floor, impact):
        """Run after V17's predicate, before navigation and collision accounting."""
        c = self.trace
        pair = c.pairs.history()
        # -1 means unknown, -2 means multiple contributors. Neither is evidence.
        owner = self.owners[pair.clamp_min(0)]
        confirmed = (pair >= 0) & (owner == self.indices[:, None, None]) & self.knees
        hard = (impact > c.hard_n) & self.nonfeet
        self.knee_n = torch.where(confirmed, impact, 0.0).amax((1, 2))
        now = c.poses[:, c.slot]
        prior = c.poses[:, (c.slot - 1) % c.poses.shape[1]]
        self.upright = stable(now)
        posture = self.upright & stable(prior) & (now[:, 0] == prior[:, 0] + 1)
        # Preserve floor, body and simultaneous failures. Inspect EVERY substep
        # and EVERY non-foot link, not just the highest force or the first hit.
        vetoes = (
            s.failed,
            ((floor[:, 0].norm(dim=-1) > FLOOR_HIT_N) & self.nonfeet).any(-1),
            (impact[:, :, c.base] > BASE_HIT_N).any(-1),
            (hard & ~self.knees).any((1, 2)),
            (hard & ~confirmed).any((1, 2)),
            ~posture,
            torch.full_like(
                s.bad, bool(self.cfg.get("terminate_on_toy_contact", False))
            ),
        )
        candidate = s.bad & hard.any((1, 2))
        self.block = torch.zeros_like(self.start)
        for index, veto in reversed(list(enumerate(vetoes, 1))):
            self.block.masked_fill_(candidate & veto, index)
        self.allow = candidate & (self.block == 0)
        self.first = self.allow & (self.start == 0)
        self.start.copy_(torch.where(self.first, s.episode_length_buf, self.start))
        self.x0.copy_(torch.where(self.first, s.pos[:, 0], self.x0))
        # The strict stop suppresses a new arrival or heading capture on this
        # tick. Preserve any earlier arrival, even if the robot left the goal.
        self.prior_flags = torch.stack((s.signals.reached, s.captured), 1)
        return s.bad & ~self.allow

    def observe(self, s, load):
        """Called once per control tick, after the unmodified ToySignals and ContactAudit."""
        c = self.trace
        ticks = s.episode_length_buf
        ids = self.first.nonzero(as_tuple=True)[0]
        if ids.numel():
            # Copy just the first strict cutoff. Do not reset, change the
            # curriculum, take a second sensor reading, or consume more RNG.
            meta = torch.stack((ticks, s.signals.peak, s.signals.events, s.distance), 1)
            data = torch.cat((meta[ids], self.prior_flags[ids], c.pack(ids)), 1)
            for packed in data.cpu().numpy():
                tick, peak, events, distance, reached, captured = packed[:6]
                detail = c.details(packed[6:], True, True)
                if not detail["nonfoot_triggers"]:
                    raise RuntimeError("Knee release without a recorded strict trigger")
                self.baseline[int(packed[6])] = dict(
                    reason="failure",
                    failure_causes=["nonfoot_contact"],
                    duration_s=int(tick) * DT,
                    distance_m=float(distance),
                    reached=bool(reached),
                    captured=bool(captured),
                    settled=False,
                    toy_peak_n=float(peak),
                    toy_events=int(events),
                    light_touch_ok=False,
                    zero_collision=False,
                    **detail,
                )
        # Charge a given bout only once, plus any later increase of its peak.
        # V17 already charges a duration cost, including every sustained push.
        active = self.start > 0
        touch = active & (self.knee_n > c.toy_n)
        new = touch & (self.first | (ticks - self.last_touch > GAP))
        prior = torch.where(new, 0.0, self.bout_peak)
        peak = torch.where(self.allow, torch.maximum(prior, self.knee_n), prior)
        increase = (peak.clamp_min(c.hard_n) / prior.clamp_min(c.hard_n)).log()
        charge = (self.allow & (prior == 0)) * self.cfg.get(
            "collision_event_penalty", 0.25
        ) + self.cfg.get("collision_log_peak_weight", 0.2) * increase
        self.bout_peak.copy_(peak)
        s.signals.step_pen += charge
        self.cost += charge
        elapsed = ticks - self.start
        clear = active & (elapsed > 0) & self.upright & (load <= c.toy_n) & ~s.failed
        self.hold.copy_(torch.where(clear, self.hold + 1, 0))
        recovered = (self.hold >= HOLD) & (elapsed <= WINDOW) & (self.recovered_at == 0)
        self.recovered_at.copy_(torch.where(recovered, elapsed, self.recovered_at))
        self.bouts += new.long()
        self.last_touch.copy_(torch.where(touch, ticks, self.last_touch))
        self.push.copy_(torch.where(touch, self.push + 1, 0))
        self.longest.copy_(torch.maximum(self.longest, self.push))
        self.peak.copy_(torch.maximum(self.peak, self.knee_n * active))
        self.dx.copy_(torch.maximum(self.dx, (s.pos[:, 0] - self.x0) * active))

    def finish(self, s, ids):
        """Report each first release once, regardless of the number of knees or later hits."""
        final = torch.stack(
            (
                self.indices,
                self.block,
                self.start,
                s.episode_length_buf,
                self.recovered_at,
                self.dx,
                s.pos[:, 0] - self.x0,
                self.longest,
                self.bouts,
                self.peak,
                self.cost,
            ),
            1,
        )
        self.rows = {}
        for env, code, start, end, at, dx, end_dx, longest, bouts, peak, cost in final[
            ids
        ].tolist():
            idx = int(env)
            row = self.rows[idx] = {
                "knee_blocked": BLOCKS[int(code)],
                "knee_baseline": None,
                "knee_recovery": None,
            }
            if start:
                row["knee_baseline"] = a = self.baseline[idx]
                row["knee_recovery"] = {
                    "first": a["nonfoot_triggers"][0],
                    "observed_s": (end - start) * DT,
                    "recovered": bool(at),
                    "recovery_s": at * DT if at else None,
                    "max_dx_m": dx,
                    "end_dx_m": end_dx,
                    "advanced": dx >= FORWARD_M,
                    "sustained": longest >= PUSH,
                    "longest_push_s": longest * DT,
                    "bouts": int(bouts),
                    "peak_n": peak,
                    "cost": cost,
                }
