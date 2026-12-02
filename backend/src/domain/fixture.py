"""Synthetic measured liquid consumption and the week-end upholstery queue."""

import numpy as np


def sample_rows():
    rng = np.random.default_rng(338)
    rows = []
    for i in range(180):
        area = round(float(rng.uniform(0.2, 4.5)), 2)
        if i in (156, 173):
            area = 7.4
        absorption = round(float(rng.uniform(20, 85)), 1)
        if i in (152, 166):
            area = 0.25
            absorption = 23.0
        soil = int(rng.integers(1, 6))
        retest = int(rng.random() < 0.26)
        if i in (152, 166):
            soil = 1
            retest = 0
        mean = np.exp(3.5 + 0.79 * np.log1p(area) + 0.012 * absorption + 0.17 * soil + 0.20 * retest)
        used = round(float(rng.gamma(95, mean / 95)), 1)
        observed = i < 150
        rows.append({
            "id": f"cloth-{i + 1:03d}", "fabric": ("weave", "canvas", "microfiber")[i % 3],
            "area_m2": area, "absorbency_pct": absorption, "soil_grade": soil,
            "retest_needed": retest, "queue_hours": round(float(rng.uniform(1, 55)), 1),
            "used_ml": used if observed else 0.0, "observed": int(observed),
        })
    return rows
