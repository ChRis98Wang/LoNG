"""Step-weighted metrics, with missing denominators left unreported."""

from .placement_tracking import LOCK_KEYS, REAR_KEYS, TRACK_KEYS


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
    if any("lock_at_release" in r for r in records):
        totals.update({k: sum(row[k] for row in records) for k in LOCK_KEYS})
        if moving:
            totals["lock_missed_rate"] = totals["lock_missed"] / moving
            totals["lock_deferred_rate"] = totals["lock_deferred"] / moving
    if any("rear_moving_touchdowns" in r for r in records):
        totals.update({k: sum(row[k] for row in records) for k in REAR_KEYS})
        rear, picked = totals["rear_moving_touchdowns"], totals["rear_selected_tracked"]
        if rear:
            totals["rear_selected_coverage"] = picked / rear
            totals["rear_clean_per_moving"] = totals["rear_selected_clean_hits_2cm"] / rear
        if picked:
            totals["rear_selected_hit_rate_2cm"] = totals["rear_selected_hits_2cm"] / picked
            totals["rear_selected_error_mm"] = 1000 * totals["rear_selected_error_sum_m"] / picked
    if records and "clock_clean_count" in records[0]:
        count = totals["clock_clean_count"] = sum(r["clock_clean_count"] for r in records)
        if count:
            totals["clock_cost_per_clean_hit"] = 0.003 * sum(r["clock_error_sum"] for r in records) / count
    return totals
