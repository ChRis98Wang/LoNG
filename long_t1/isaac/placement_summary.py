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
    if any("selected_tracked" in r for r in records):
        n = totals["selected_tracked"] = sum(r["selected_tracked"] for r in records)
        if n:
            totals["selected_error_mm"] = 1000 * sum(r["selected_error_sum_m"] for r in records) / n
            totals["selected_hit_rate_2cm"] = sum(r["selected_hits_2cm"] for r in records) / n
        if moving:
            totals["selected_coverage"] = n / moving
    return totals
