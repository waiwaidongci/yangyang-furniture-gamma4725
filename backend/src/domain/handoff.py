"""Assign measured portions in queue order without splitting individual jobs."""

from collections import Counter


def plan(records, capacity: int) -> dict:
    candidates = sorted(
        (r for r in records if not r["review"]),
        key=lambda r: (-r["queue_hours"], r["portion_ml"], r["id"]),
    )
    limit_ml = capacity * 25
    remaining = limit_ml
    items, deferred = [], []
    by_fabric = Counter()
    for row in candidates:
        if row["portion_ml"] > remaining:
            deferred.append(row["id"])
            continue
        items.append(row)
        remaining -= row["portion_ml"]
        by_fabric[row["fabric"]] += row["portion_ml"]
    return {
        "capacity_unit": "quarter_deciliter_portions",
        "items": items,
        "portioned_ml": limit_ml - remaining,
        "remaining_ml": remaining,
        "milliliters_by_fabric": dict(sorted(by_fabric.items())),
        "deferred_portion_ids": deferred,
        "trial_application_ids": sorted(r["id"] for r in records if r["review"]),
    }
