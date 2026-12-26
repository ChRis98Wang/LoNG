"""Step-weighted metrics, with missing denominators left unreported."""

from .placement_tracking import TRACK_KEYS


def aggregate(records):
    totals = {key: sum(row[key] for row in records) for key in TRACK_KEYS}
    tracked = totals["placement_tracked"]
    moving = totals["placement_moving_touchdowns"]
    steps = totals["placement_touchdowns"]
    if tracked:
        totals["placement_error_mm"] = 1000 * totals["placement_error_sum_m"] / tracked
        totals["placement_hit_rate_2cm"] = totals["placement_hits_2cm"] / tracked
        totals["placement_clean_hit_rate_2cm"] = totals["placement_clean_hits_2cm"] / tracked
    if moving:
        totals["placement_coverage"] = tracked / moving
        totals["placement_clean_per_moving"] = totals["placement_clean_hits_2cm"] / moving
    if steps:
        totals["placement_swing_contact_rate"] = totals["placement_swing_collisions"] / steps
        totals["placement_landing_contact_rate"] = totals["placement_touchdown_collisions"] / steps
    return totals
