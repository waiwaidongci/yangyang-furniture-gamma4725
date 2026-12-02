"""Estimate strictly positive cleaning fluid usage under changing variance."""

import numpy as np
from sklearn.linear_model import GammaRegressor
from sklearn.metrics import mean_gamma_deviance
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.domain.numeric import matrix, number


INPUTS = ("area_m2", "absorbency_pct", "soil_grade", "retest_needed")
SEED = 622


def design(rows):
    values = matrix(rows, INPUTS)
    values[:, 0] = np.log1p(values[:, 0])
    return values


def predict(history, candidates):
    values = design(history)
    scale = StandardScaler().fit(values)
    model = GammaRegressor(alpha=0.03, max_iter=500)
    model.fit(scale.transform(values), [r["used_ml"] for r in history])
    return model.predict(scale.transform(design(candidates)))


def evaluate(rows, params):
    ordered = sorted(rows, key=lambda row: row["id"])
    history = [r for r in ordered if r["observed"]]
    pending = [r for r in ordered if not r["observed"]]
    if len(history) < 30 or any(r["used_ml"] <= 0 for r in history):
        raise ValueError("Gamma regression requires at least 30 records with strictly positive measured volume.")
    if any(r["used_ml"] != 0 for r in pending):
        raise ValueError("Pending upholstery items must use zero for used_ml.")
    train, test = train_test_split(history, test_size=.25, random_state=SEED)
    holdout = predict(train, test)
    measured = np.asarray([r["used_ml"] for r in test], dtype=float)
    multiplier = max(1.0, float(np.quantile(measured / holdout, params.reserve_quantile)))
    candidates = pending or test
    estimates = predict(history, pending) if pending else holdout
    support = design(history if pending else train)
    ranges = support.min(axis=0), support.max(axis=0)
    records = []
    for row, high_need, vector in zip(candidates, estimates, design(candidates)):
        outside = bool(np.any((vector < ranges[0]) | (vector > ranges[1])))
        records.append({
            "id": row["id"], "fabric": row["fabric"], "queue_hours": row["queue_hours"],
            "expected_fluid_ml": number(high_need),
            "portion_ml": max(25, int(np.ceil(high_need * multiplier / 25)) * 25),
            "review": outside,
        })
    return {
        "metrics": {"holdout_gamma_deviance": number(mean_gamma_deviance(measured, holdout)),
                    "holdout_volume_mae_ml": number(np.mean(np.abs(measured - holdout)))},
        "diagnostics": {"holdout_items": len(test), "reserve_quantile": params.reserve_quantile,
                        "holdout_portion_multiplier": number(multiplier),
                        "release_source": "pending" if pending else "held-out-replay"},
        "records": records,
    }
