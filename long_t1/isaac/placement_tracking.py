"""Training-only T1 foot placement measurements at the 50 Hz policy rate."""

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


class PlacementTracker:
    """Latch a lane-frame target on liftoff, then measure the first impact.

    Each foot must establish support after reset. A load above 5 N followed by
    at least 2 N confirms support. Two consecutive samples below 2 N establish
    flight. The 2–5 N band preserves an established stance or swing.

    Collision counts are per completed foot swing and per impact, including
    feet without valid targets. The two windows can both have a collision.
    """

    def __init__(self, n, device):
        self._supported, self._releasing, self._airborne, self._pending = torch.zeros(
            4, n, 4, device=device, dtype=torch.bool
        )
        self._moving, self._valid, self._swing_toy, self._impact_toy = torch.zeros(
            4, n, 4, device=device, dtype=torch.bool
        )
        self._target = torch.zeros(n, 4, 2, device=device)
        self._impact_error = torch.zeros(n, 4, device=device)
        self._totals = torch.zeros(n, len(TRACK_KEYS), device=device)
        self.reward = torch.zeros(n, device=device)
        self._choice = torch.zeros_like(self._target)
        self._accepted = torch.zeros_like(self._valid)
        self._choice_error = torch.zeros_like(self._impact_error)
        self.selected = torch.zeros(n, 3, device=device)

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
            self._totals,
            self.reward,
            self._choice,
            self._accepted,
            self._choice_error,
            self.selected,
        ):
            value[ids] = 0

    def totals(self) -> torch.Tensor:
        """Return the live [N, len(TRACK_KEYS)] totals, before episode reset."""
        return self._totals

    @torch.no_grad()
    def update(self, feet, force, targets, valid, load, moving, *, trace=None, ticks=None, choice=None) -> torch.Tensor:
        """Return per-environment impulses, once per confirmed touchdown.

        Feet [N,4,3] and target xy [N,4,2] share the absolute lane frame.
        Force, target validity and peak toy load are [N,4]. The motion command
        [N] and validity at the first unloaded sample decide eligibility.
        """
        low, high = force < 2.0, force > 5.0
        toy = load > 0.5
        first = self._supported & ~self._releasing & ~self._airborne & low
        impact = self._airborne & ~self._pending & high
        confirmed = self._pending & (force >= 2.0)
        landed = self._airborne & confirmed

        # A moving oracle must never retarget an airborne foot. Discard a
        # one-tick release by overwriting its snapshot on the next release.
        self._target = torch.where(first[..., None], targets, self._target)
        self._valid = torch.where(first, valid, self._valid)
        self._moving = torch.where(first, moving[:, None], self._moving)

        # A one-tick impact followed by flight was part of the swing. Attribute
        # any toy hit on that tick to the swing instead of losing it to debounce.
        bounced = self._airborne & self._pending & low
        in_flight = self._releasing | (self._airborne & ~self._pending & ~high)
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
        if trace is not None:
            trace.observe(ticks, first, impact, landed, moving, valid, targets, feet,
                          swing_collision, impact_collision)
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
        miss = ((error - 0.02) / 0.08).clamp(0.0, 1.0).masked_fill(hit, 0.0)
        self.reward = -0.01 * miss.sum(dim=1)
        if choice is not None:
            # Freeze the actual pre-action proposal at first unloading. Preserve
            # the existing oracle counters for comparison. No changing target in flight.
            point, accepted = choice
            self._choice = torch.where(first[..., None], point, self._choice)
            self._accepted = torch.where(first, accepted, self._accepted)
            actual = (feet[..., :2] - self._choice).norm(dim=-1)
            self._choice_error = torch.where(impact, actual, self._choice_error)
            selected = commanded & self._accepted
            miss_m = torch.where(selected, self._choice_error, 0.0)
            reached = selected & (miss_m <= 0.020001)
            self.selected += torch.stack((selected, miss_m, reached), dim=-1).sum(1)
            # Abstention falls back to the reference cost. Smooth tail beyond
            # 10 cm to distinguish poor execution from a slightly late touchdown.
            measured = torch.where(selected, miss_m, error)
            excess = (measured - 0.02).clamp_min(0)
            self.reward = -0.05 * (excess / (excess + 0.08)).sum(1)
        return self.reward
