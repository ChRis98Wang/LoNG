"""Training-only T1 foot placement measurements at the 50 Hz policy rate."""

from typing import NamedTuple

import torch

# All columns are additive across episodes. Divide tracked by moving touchdowns
# for coverage, and the error and hit columns by tracked for placement metrics.
TRACK_KEYS: tuple[str, ...] = (
    "placement_tracked",
    "placement_error_sum_m",
    "placement_hits_2cm",
    "placement_clean_hits_2cm",
    "placement_touchdowns",
    "placement_moving_touchdowns",
    "placement_swing_collisions",
    "placement_touchdown_collisions",
)

# A partition of moving touchdowns, independent of the sampled trace budget.
# An explicitly refused attempt takes precedence over its timing category.
LOCK_KEYS = ("lock_at_release", "lock_deferred", "lock_refused", "lock_missed")


REAR_KEYS = (
    "rear_moving_touchdowns", "rear_selected_tracked", "rear_selected_error_sum_m",
    "rear_selected_hits_2cm", "rear_selected_clean_hits_2cm",
)


class LockedChoice(NamedTuple):
    """A snapshot of what the controller already decided, in lane coordinates."""

    point: torch.Tensor
    accepted: torch.Tensor
    active: torch.Tensor


class PlacementTracker:
    """Latch a lane-frame target on liftoff, then measure the first impact.

    Each foot must establish support after reset. A load above 5 N followed by
    at least 2 N confirms support. Two consecutive samples below 2 N establish
    flight. The 2–5 N band preserves an established stance or swing.

    Collision counts are per completed foot swing and per impact, including
    feet without valid targets. The two windows can both have a collision.
    """

    def __init__(self, n, device, *, precision=False):
        self.precision = precision
        self._supported, self._releasing, self._airborne, self._pending = torch.zeros(
            4, n, 4, device=device, dtype=torch.bool
        )
        self._moving, self._valid, self._swing_toy, self._impact_toy = torch.zeros(
            4, n, 4, device=device, dtype=torch.bool
        )
        self._target = torch.zeros(n, 4, 2, device=device)
        self._impact_error = torch.zeros(n, 4, device=device)
        self._clock_cost = torch.zeros_like(self._impact_error)
        self.clock_stats = torch.zeros(n, 2, device=device)
        self._totals = torch.zeros(n, len(TRACK_KEYS), device=device)
        self.reward = torch.zeros(n, device=device)
        self._choice = torch.zeros_like(self._target)
        self._accepted = torch.zeros_like(self._valid)
        self._choice_error = torch.zeros_like(self._impact_error)
        self.selected = torch.zeros(n, 3, device=device)
        self.rear = torch.zeros(n, len(REAR_KEYS), device=device)
        self._waiting, self._attempted, self._deferred = torch.zeros(
            3, n, 4, device=device, dtype=torch.bool
        )
        self._paired, self._consumed = torch.zeros(2, n, 4, device=device, dtype=torch.bool)
        self.lock_counts = torch.zeros(n, len(LOCK_KEYS), device=device)

    def reset(self, ids):
        """Clear only the specified environments, including unfinished impacts."""
        for value in (
            self._supported,
            self._releasing,
            self._airborne,
            self._pending,
            self._moving,
            self._valid,
            self._swing_toy,
            self._impact_toy,
            self._target,
            self._impact_error,
            self._clock_cost,
            self.clock_stats,
            self._totals,
            self.reward,
            self._choice,
            self._accepted,
            self._choice_error,
            self.selected,
            self.rear,
            self._waiting,
            self._attempted,
            self._deferred,
            self._paired,
            self._consumed,
            self.lock_counts,
        ):
            value[ids] = 0

    def totals(self) -> torch.Tensor:
        """Return the live [N, len(TRACK_KEYS)] totals, before episode reset."""
        return self._totals

    @torch.no_grad()
    def update(self, feet, force, targets, valid, load, moving, *, trace=None, ticks=None, choice=None,
               touchdown_phase=None) -> torch.Tensor:
        """Return per-environment impulses, once per confirmed touchdown.

        Feet [N,4,3] and target xy [N,4,2] share the absolute lane frame.
        Force, target validity and peak toy load are [N,4]. The motion command
        [N] and validity at the first unloaded sample decide eligibility.
        V20 instead supplies [N,4] walk-zone masks, including missed locks.
        A real command matched outside the zone remains scoreable per leg.
        """
        low, high = force < 2.0, force > 5.0
        toy = load > 0.5
        first = self._supported & ~self._releasing & ~self._airborne & low
        impact = self._airborne & ~self._pending & high
        confirmed = self._pending & (force >= 2.0)
        landed = self._airborne & confirmed
        if getattr(trace, "record_outcomes", False):
            # Keep terminal forces even if the Manager resets this lane in step().
            trace.leg_peak_n = load.clone()
            trace.leg_events = torch.stack((first, impact, landed, toy), -1)

        # A moving oracle must never retarget an airborne foot. Discard a
        # one-tick release by overwriting its snapshot on the next release.
        self._target = torch.where(first[..., None], targets, self._target)
        self._valid = torch.where(first, valid, self._valid)
        per_foot = moving.ndim == 2
        self._moving = torch.where(first, moving if per_foot else moving[:, None], self._moving)

        # A one-tick impact followed by flight was part of the swing. Attribute
        # any toy hit on that tick to the swing instead of losing it to debounce.
        bounced = self._airborne & self._pending & low
        in_flight_now = self._airborne & ~self._pending & ~high
        in_flight = self._releasing | in_flight_now
        swing_hit = (in_flight & toy) | (bounced & (self._impact_toy | toy))
        self._swing_toy = torch.where(first, toy, self._swing_toy | swing_hit)
        self._impact_toy = torch.where(impact, toy, self._impact_toy)
        # Freeze error at first impact, before the rear wheels can roll.
        distance = (feet[..., :2] - self._target).norm(dim=-1)
        self._impact_error = torch.where(impact, distance, self._impact_error)

        commanded = landed & self._moving
        tracked = commanded & self._valid
        error = torch.where(tracked, self._impact_error, 0.0)
        # Allow a micrometre for float32 subtraction at multi-metre lane x.
        hit = tracked & (error <= 0.020001)
        swing_collision = landed & self._swing_toy
        impact_collision = landed & (self._impact_toy | toy)
        clean = hit & ~swing_collision & ~impact_collision
        # A phase-based attempt can start after physical unloading. Match its
        # first active sample, including refusals. Close the window before the
        # first impact, even if the contact later bounces. This is post-action
        # accounting only: force and true pose never reach the controller.
        match = None
        frozen = getattr(trace, "freeze_world", False)
        if isinstance(choice, LockedChoice):
            eligible = first | (self._waiting & ((self._releasing & low) | in_flight_now))
            available = choice.active
            if frozen:
                # A lock can outlive a real touchdown into early support. Do
                # not reuse it for a second swing, even after a short bounce.
                # A one-frame false unload alone cannot consume a command.
                self._consumed = self._consumed & choice.active
                available = choice.active & ~self._consumed
            match = eligible & available
            if per_foot:
                # A pre-armed lock can cross the braking boundary before
                # release. Include only the matched leg, never a consumed
                # command. Matches precede impact, so this is latched before
                # commanded is read on the later confirmation tick.
                self._moving |= match
            self._waiting = eligible & ~available
            if frozen:
                # A newer lock might already be active at confirmation. Only
                # consume the lock that actually matched this physical swing.
                self._paired = (self._paired & choice.active) | match
                self._consumed |= landed & self._paired
                self._paired &= ~landed
            self._attempted = (self._attempted & ~first) | match
            self._deferred = (self._deferred & ~first) | (match & ~first)
            self._choice = torch.where(match[..., None], choice.point, self._choice)
            self._accepted = (self._accepted & ~first) | (match & choice.accepted)
            outcomes = (
                self._accepted & ~self._deferred,
                self._accepted & self._deferred,
                self._attempted & ~self._accepted,
                ~self._attempted,
            )
            self.lock_counts.add_((torch.stack(outcomes, -1) & commanded[..., None]).sum(1))
        if trace is not None:
            trace.observe(ticks, first, impact, landed, self._moving if per_foot else moving, valid, targets, feet,
                          swing_collision, impact_collision, **({} if match is None else {"match": match}))
        columns = (
            tracked,
            error,
            hit,
            clean,
            landed,
            commanded,
            swing_collision,
            impact_collision,
        )
        self._totals.add_(torch.stack(columns, dim=-1).sum(dim=1))

        # Debounce the first support as well as later landings. Only a
        # confirmed load preceded by a real swing can score a touchdown.
        self._supported |= confirmed
        self._pending = (high & ~self._supported) | impact
        self._airborne = (self._airborne & ~landed) | (self._releasing & low)
        self._releasing = first

        # No reward inside 2 cm. Ramp to a maximum cost of 0.01 per foot at
        # 10 cm, far below the separate toy collision cost. Units are impulses.
        command_only = frozen and self.precision
        if choice is None:
            miss = ((error - 0.02) / 0.08).clamp(0.0, 1.0).masked_fill(hit, 0.0)
            self.reward = torch.zeros_like(self.reward) if command_only else -0.01 * miss.sum(dim=1)
        else:
            # Legacy, per-tick selectors are scored at the first unloading.
            # Locked choices were already paired above. Keep oracle counts separate.
            if not isinstance(choice, LockedChoice):
                point, accepted = choice
                self._choice = torch.where(first[..., None], point, self._choice)
                self._accepted = torch.where(first, accepted, self._accepted)
            actual = (feet[..., :2] - self._choice).norm(dim=-1)
            self._choice_error = torch.where(impact, actual, self._choice_error)
            selected = commanded & self._accepted
            miss_m = torch.where(selected, self._choice_error, 0.0)
            reached = selected & (miss_m <= 0.020001)
            self.selected += torch.stack((selected, miss_m, reached), dim=-1).sum(1)
            clean_selected = reached & ~swing_collision & ~impact_collision
            metrics = torch.stack((commanded, selected, miss_m, reached, clean_selected), dim=-1)
            self.rear += metrics[:, 2:].sum(1)
            # V19 scores the assigned point only. A missed command can incur
            # a coverage penalty below, but the centre is not a substitute.
            measured = miss_m if command_only else torch.where(selected, miss_m, error)
            excess = (measured - 0.02).clamp_min(0)
            self.reward = -0.05 * (excess / (excess + 0.08)).sum(1)
            if self.precision:
                # An accepted but inaccurate landing or skipping a feasible placement
                # incurs a bounded cost. Never pay for extra steps or an unsafe point.
                missing = tracked & ~selected
                self.reward -= 0.02 * ((selected & ~clean_selected) | missing).sum(1)
            if touchdown_phase is not None:
                # Freeze the clock at first contact. The debounced load one tick
                # later must never be used to shift an early or late landing.
                clock_error = (touchdown_phase.phase - touchdown_phase.phase.round()).abs()
                agreement = torch.exp(-0.5 * (clock_error / 0.08).square())
                cost = touchdown_phase.activity[:, None] * (1.0 - agreement)
                self._clock_cost = torch.where(impact, cost, self._clock_cost)
                # Only a clean 2 cm touchdown earns the timing discount.
                # The best possible net impulse is zero, so extra steps cannot
                # farm positive reward. Never discount a missed command or hit.
                charged = self._clock_cost * clean_selected
                self.reward -= 0.003 * charged.sum(-1)
                self.clock_stats[:, 0] += clean_selected.sum(-1)
                self.clock_stats[:, 1] += charged.sum(-1)
        return self.reward
