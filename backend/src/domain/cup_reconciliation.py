"""Shared measuring-cup reconciliation.

A cup and a cloth chair form a bipartite usage graph:

* a cup has one measured total volume that must be fully split;
* an edge means one chair received some amount from that cup;
* a re-weighed chair has a fixed total;
* every other chair total should stay as close as possible to the approved
  Gamma estimate, measured by the sum of squared errors.

The solver is a convex quadratic program with linear equalities and
non-negativity.  The ledger below implements the shift/re-weigh state machine
and serializes concurrent operations inside one process.  The HTTP layer in
``src.services.cup_ledger`` exposes that ledger and can load approved Gamma
estimates from the existing PostgreSQL-backed release workflow.
"""

from __future__ import annotations

import copy
import math
import threading
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Mapping

import numpy as np
from scipy.linalg import qr
from scipy.optimize import linprog, minimize

from src.domain.numeric import number

ROUND_DIGITS = 6
ZERO_TOLERANCE = 1e-8
EQUALITY_TOLERANCE = 1e-6


class CupReconciliationError(ValueError):
    """Base class for cup reconciliation failures."""

    code = "cup_reconciliation_error"
    status_code = 422

    def __init__(self, message: str, *, details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.message = message
        self.details = dict(details or {})


class InfeasibleCupGroup(CupReconciliationError):
    """The cup totals, chair measurements and non-negativity cannot agree."""

    code = "cup_group_infeasible"
    status_code = 409

    def __init__(self, message: str, *, group_id: str | None = None,
                 details: Mapping[str, Any] | None = None):
        payload = {"group_id": group_id, **dict(details or {})}
        super().__init__(message, details=payload)
        self.group_id = group_id


class CupGroupNotFound(CupReconciliationError):
    code = "cup_group_missing"
    status_code = 404


class CupRecordConflict(CupReconciliationError):
    code = "cup_record_conflict"
    status_code = 409


def _text(value: Any, field: str, *, required: bool = True) -> str | None:
    if value is None:
        if required:
            raise CupReconciliationError(f"{field} is required.")
        return None
    if isinstance(value, str):
        result = value.strip()
    else:
        result = str(value).strip()
    if not result:
        if required:
            raise CupReconciliationError(f"{field} must not be empty.")
        return None
    return result


def _millilitres(value: Any, field: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise CupReconciliationError(f"{field} must be a number of millilitres.") from exc
    if not math.isfinite(result):
        raise CupReconciliationError(f"{field} must be finite.")
    if result < -ZERO_TOLERANCE:
        raise CupReconciliationError(f"{field} must be non-negative.")
    return max(0.0, result)


def _mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    raise CupReconciliationError("Expected an object/mapping.")


def measurements_to_mapping(value: Any) -> dict[str, float]:
    """Accept ``{chair: ml}`` or ``[{"chair_id": ..., "measured_ml": ...}]``."""
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return {
            _text(key, "measurement chair"): _millilitres(val, f"measurement[{key}]")
            for key, val in value.items()
        }
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        result: dict[str, float] = {}
        for item in value:
            row = _mapping(item)
            chair_id = _text(
                row.get("chair_id", row.get("chair")), "measurement.chair_id"
            )
            measured = row.get(
                "measured_ml",
                row.get("actual_ml", row.get("weight_ml", row.get("ml"))),
            )
            result[chair_id] = _millilitres(measured, f"measurement[{chair_id}]")
        return result
    raise CupReconciliationError("Measurements must be an object or a list.")


def estimates_to_mapping(value: Any) -> dict[str, float]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return {
            _text(key, "estimate chair"): _millilitres(
                val, f"estimate[{key}]"
            )
            for key, val in value.items()
        }
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        result: dict[str, float] = {}
        for item in value:
            row = _mapping(item)
            chair_id = _text(
                row.get("chair_id", row.get("id")), "estimate.chair_id"
            )
            estimate = row.get(
                "expected_fluid_ml",
                row.get("gamma_ml", row.get("estimate_ml", row.get("ml"))),
            )
            result[chair_id] = _millilitres(estimate, f"estimate[{chair_id}]")
        return result
    raise CupReconciliationError("Estimates must be an object or a list.")


def normalize_graph(graph: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a graph and validate referential integrity."""
    graph = _mapping(graph)
    raw_cups = graph.get("cups", [])
    raw_usages = graph.get("usages", graph.get("edges", []))
    if not isinstance(raw_cups, Iterable) or isinstance(raw_cups, (str, bytes)):
        raise CupReconciliationError("cups must be a list.")
    if not isinstance(raw_usages, Iterable) or isinstance(raw_usages, (str, bytes)):
        raise CupReconciliationError("usages must be a list.")

    cups: list[dict[str, Any]] = []
    cup_ids: set[str] = set()
    for index, item in enumerate(raw_cups):
        row = _mapping(item)
        cup_id = _text(row.get("cup_id", row.get("id")), f"cups[{index}].cup_id")
        if cup_id in cup_ids:
            raise CupReconciliationError(f"Duplicate cup_id: {cup_id}")
        cup_ids.add(cup_id)
        volume = _millilitres(
            row.get("volume_ml", row.get("used_ml", row.get("total_ml", row.get("ml")))),
            f"cups[{index}].volume_ml",
        )
        cups.append({"cup_id": cup_id, "volume_ml": volume})

    usages: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str, str | None]] = set()
    for index, item in enumerate(raw_usages):
        row = _mapping(item)
        cup_id = _text(row.get("cup_id", row.get("cup")), f"usages[{index}].cup_id")
        chair_id = _text(
            row.get("chair_id", row.get("chair", row.get("id"))),
            f"usages[{index}].chair_id",
        )
        if cup_id not in cup_ids:
            raise CupReconciliationError(
                f"Usage {index} references unknown cup {cup_id!r}."
            )
        edge_id = row.get("edge_id", row.get("usage_id"))
        if edge_id is not None:
            edge_id = _text(edge_id, f"usages[{index}].edge_id")
        key = (cup_id, chair_id, edge_id)
        if key in seen_pairs:
            raise CupReconciliationError(
                f"Duplicate usage {cup_id} -> {chair_id}."
            )
        seen_pairs.add(key)
        usage = {"cup_id": cup_id, "chair_id": chair_id, "usage_index": index}
        if edge_id is not None:
            usage["edge_id"] = edge_id
        usages.append(usage)

    estimates = estimates_to_mapping(graph.get("estimates"))
    measurements = measurements_to_mapping(graph.get("measurements"))

    chair_ids = {usage["chair_id"] for usage in usages}
    chair_ids.update(estimates)
    chair_ids.update(measurements)
    for chair_id in measurements:
        if chair_id not in chair_ids:
            # A measurement for a chair with no registered usage is a valid
            # feasibility constraint; keep the node in the solver.
            chair_ids.add(chair_id)

    return {
        "component_id": graph.get("component_id"),
        "group_id": graph.get("group_id"),
        "cups": cups,
        "usages": usages,
        "estimates": estimates,
        "measurements": measurements,
        "_chair_ids": sorted(chair_ids),
    }


def split_connected_components(graph: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Split a chair/cup graph into connected cup groups."""
    normalized = normalize_graph(graph)
    cups = normalized["cups"]
    usages = normalized["usages"]
    estimates = normalized["estimates"]
    measurements = normalized["measurements"]

    adjacency: dict[str, set[str]] = defaultdict(set)
    for usage in usages:
        cup_node = f"cup:{usage['cup_id']}"
        chair_node = f"chair:{usage['chair_id']}"
        adjacency[cup_node].add(chair_node)
        adjacency[chair_node].add(cup_node)

    cup_nodes = {f"cup:{cup['cup_id']}" for cup in cups}
    chair_nodes = {f"chair:{chair_id}" for chair_id in normalized["_chair_ids"]}
    # Nodes without edges still form their own component and are checked by
    # the solver (a positive isolated cup/measurement is infeasible).
    all_nodes = cup_nodes | chair_nodes | set(adjacency)

    visited: set[str] = set()
    components: list[dict[str, Any]] = []
    for start in sorted(all_nodes):
        if start in visited:
            continue
        queue = [start]
        visited.add(start)
        nodes: set[str] = set()
        while queue:
            node = queue.pop()
            nodes.add(node)
            for neighbour in adjacency.get(node, ()):
                if neighbour not in visited:
                    visited.add(neighbour)
                    queue.append(neighbour)

        component_cup_ids = {
            node[4:] for node in nodes if node.startswith("cup:")
        }
        component_chair_ids = {
            node[6:] for node in nodes if node.startswith("chair:")
        }
        component_cups = [cup for cup in cups if cup["cup_id"] in component_cup_ids]
        component_usages = [
            usage for usage in usages
            if usage["cup_id"] in component_cup_ids
            and usage["chair_id"] in component_chair_ids
        ]
        component_estimates = {
            chair_id: value for chair_id, value in estimates.items()
            if chair_id in component_chair_ids
        }
        component_measurements = {
            chair_id: value for chair_id, value in measurements.items()
            if chair_id in component_chair_ids
        }
        representative = sorted(component_cup_ids | component_chair_ids)[0]
        index = len(components)
        components.append({
            "component_id": f"cc-{index + 1:03d}-{representative}",
            "representative": representative,
            "cups": component_cups,
            "usages": component_usages,
            "estimates": component_estimates,
            "measurements": component_measurements,
        })
    return components


def _chair_totals(allocation: Mapping[str, Any] | None, chair_id: str) -> float | None:
    if not allocation:
        return None
    totals = allocation.get("chair_totals", {})
    if chair_id in totals:
        return float(totals[chair_id])
    for row in allocation.get("allocations", []):
        if row.get("chair_id") == chair_id:
            # Edge rows are ordered; aggregate fallback is only for unusual
            # partial snapshots.
            pass
    return None


def chair_deltas(
    before: Mapping[str, Any] | None,
    after: Mapping[str, Any] | None,
    chair_ids: Iterable[str] | None = None,
) -> list[dict[str, float | str]]:
    """Return stable per-chair total deltas between two allocations."""
    before_totals = (before or {}).get("chair_totals", {})
    after_totals = (after or {}).get("chair_totals", {})
    if chair_ids is None:
        chair_ids = set(before_totals) | set(after_totals)
    result = []
    for chair_id in sorted(set(chair_ids)):
        before_ml = float(before_totals.get(chair_id, 0.0))
        after_ml = float(after_totals.get(chair_id, 0.0))
        result.append({
            "chair_id": chair_id,
            "before_ml": number(before_ml),
            "after_ml": number(after_ml),
            "delta_ml": number(after_ml - before_ml),
        })
    return result


def independent_equalities(
    matrix: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Remove linearly dependent equality rows for the QP solver.

    Bipartite cup/chair incidence constraints can contain duplicate or
    dependent rows (for example a one-edge cup whose chair was re-weighed, or
    every chair in a component being measured).  HiGHS handles them, but
    SLSQP's least-squares subproblem can reject a singular constraint Jacobian.
    """
    if matrix.shape[0] == 0:
        return matrix, values, []
    _q, r_factor, pivots = qr(matrix.T, mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(r_factor))
    scale = float(diagonal.max()) if diagonal.size else 1.0
    tolerance = 1e-10 * max(1.0, scale)
    rank = int(np.count_nonzero(diagonal > tolerance))
    selected = sorted(int(index) for index in pivots[:rank])
    return matrix[selected], values[selected], selected


def solve_component(graph: Mapping[str, Any]) -> dict[str, Any]:
    """Solve one connected cup group and return a serializable allocation."""
    normalized = normalize_graph(graph)
    component_id = normalized.get("component_id") or graph.get("component_id")
    group_id = normalized.get("group_id") or graph.get("group_id")
    cups = normalized["cups"]
    usages = normalized["usages"]
    estimates = normalized["estimates"]
    measurements = normalized["measurements"]
    chair_ids = normalized["_chair_ids"]
    cup_ids = [cup["cup_id"] for cup in cups]
    chair_index = {chair_id: index for index, chair_id in enumerate(chair_ids)}
    cup_index = {cup_id: index for index, cup_id in enumerate(cup_ids)}

    m = len(usages)
    n_chairs = len(chair_ids)
    chair_matrix = np.zeros((n_chairs, m), dtype=float)
    cup_matrix = np.zeros((len(cup_ids), m), dtype=float)
    for edge_index, usage in enumerate(usages):
        chair_matrix[chair_index[usage["chair_id"]], edge_index] = 1.0
        cup_matrix[cup_index[usage["cup_id"]], edge_index] = 1.0

    measured_chair_ids = sorted(measurements)
    fixed_matrix = np.zeros((len(measured_chair_ids), m), dtype=float)
    equality_rows = [cup_matrix]
    equality_values: list[float] = [cup["volume_ml"] for cup in cups]
    for row_index, chair_id in enumerate(measured_chair_ids):
        fixed_matrix[row_index] = chair_matrix[chair_index[chair_id]]
        equality_values.append(measurements[chair_id])
    if len(measured_chair_ids):
        equality_rows.append(fixed_matrix)

    equality_matrix = np.vstack(equality_rows) if equality_rows else np.empty((0, m))
    equality_vector = np.asarray(equality_values, dtype=float)
    target = np.asarray(
        [float(estimates.get(chair_id, 0.0)) for chair_id in chair_ids], dtype=float
    )

    # A linear feasibility pass gives the QP a feasible starting point and
    # gives a precise infeasibility diagnosis for the pause-closure rule.
    if m == 0:
        if np.any(equality_vector > EQUALITY_TOLERANCE):
            bad = [
                chair_id if i >= len(cup_ids) else cup_ids[i]
                for i, value in enumerate(equality_vector)
                if value > EQUALITY_TOLERANCE
            ]
            raise InfeasibleCupGroup(
                "Cup group has no usable allocations but a positive required total.",
                group_id=group_id,
                details={"component_id": component_id, "blocked_nodes": bad},
            )
        x = np.zeros(0, dtype=float)
    else:
        feasibility = linprog(
            np.zeros(m, dtype=float),
            A_eq=equality_matrix,
            b_eq=equality_vector,
            bounds=(0.0, None),
            method="highs",
        )
        if not feasibility.success:
            raise InfeasibleCupGroup(
                "Cup totals and re-weighed chair totals are inconsistent with "
                "non-negative usage.",
                group_id=group_id,
                details={
                    "component_id": component_id,
                    "solver_message": feasibility.message,
                    "cup_totals_ml": {
                        cup["cup_id"]: cup["volume_ml"] for cup in cups
                    },
                    "measured_chairs_ml": measurements,
                },
            )

        reduced_matrix, reduced_values, independent_rows = independent_equalities(
            equality_matrix, equality_vector
        )

        def objective(values: np.ndarray) -> float:
            totals = chair_matrix @ values
            residual = totals - target
            return float(residual @ residual)

        def objective_jacobian(values: np.ndarray) -> np.ndarray:
            residual = chair_matrix @ values - target
            return 2.0 * (chair_matrix.T @ residual)

        constraints = [
            {
                "type": "eq",
                "fun": lambda values: reduced_matrix @ values - reduced_values,
                "jac": lambda _values: reduced_matrix,
            }
        ]
        slsqp_result = minimize(
            objective,
            np.asarray(feasibility.x, dtype=float),
            jac=objective_jacobian,
            method="SLSQP",
            constraints=constraints,
            bounds=[(0.0, None)] * m,
            options={"maxiter": 500, "ftol": 1e-10},
        )
        candidate_x = np.maximum(np.asarray(slsqp_result.x, dtype=float), 0.0)
        candidate_x[np.abs(candidate_x) < ZERO_TOLERANCE] = 0.0
        residual_tolerance = 1e-5 * max(1.0, float(np.max(np.abs(equality_vector))))
        equality_residual = float(
            np.max(np.abs(equality_matrix @ candidate_x - equality_vector))
            if equality_matrix.size
            else 0.0
        )

        # SLSQP can return "positive directional derivative" at an accurate
        # optimum with a tiny constraint residual.  Only spend the denser
        # trust-region polish on small groups or a genuinely bad result; the
        # SVD projection is quadratic-ish in the number of edges.
        needs_polish = (
            (not slsqp_result.success and m <= 120)
            or not np.all(np.isfinite(candidate_x))
            or equality_residual > residual_tolerance
        )
        if needs_polish:
            try:
                from scipy.optimize import LinearConstraint

                polished = minimize(
                    objective,
                    candidate_x,
                    jac=objective_jacobian,
                    method="trust-constr",
                    constraints=[LinearConstraint(reduced_matrix, reduced_values, reduced_values)],
                    bounds=[(0.0, None)] * m,
                    options={
                        "maxiter": 500,
                        "gtol": 1e-10,
                        "factorization_method": "SVDFactorization",
                    },
                )
                polished_x = np.maximum(np.asarray(polished.x, dtype=float), 0.0)
                polished_residual = float(
                    np.max(np.abs(equality_matrix @ polished_x - equality_vector))
                    if equality_matrix.size
                    else 0.0
                )
                if (
                    np.all(np.isfinite(polished_x))
                    and polished_residual <= max(equality_residual, residual_tolerance)
                    and float(polished.fun) <= objective(candidate_x) + 1e-8
                ):
                    candidate_x = polished_x
                    equality_residual = polished_residual
            except (ValueError, np.linalg.LinAlgError):
                pass

        x = candidate_x
        if equality_residual > residual_tolerance:
            # The convex problem was feasible; this is a numerical safeguard.
            raise InfeasibleCupGroup(
                "Optimizer could not preserve the cup/chair equality constraints.",
                group_id=group_id,
                details={
                    "component_id": component_id,
                    "equality_residual_ml": equality_residual,
                    "solver_message": str(getattr(slsqp_result, "message", "")),
                    "independent_rows": independent_rows,
                },
            )

    rounded_amounts = [number(max(0.0, float(value))) for value in x]
    allocations: list[dict[str, Any]] = []
    chair_totals: dict[str, float] = {chair_id: 0.0 for chair_id in chair_ids}
    cup_totals: dict[str, float] = {cup_id: 0.0 for cup_id in cup_ids}
    for usage, amount in zip(usages, rounded_amounts):
        row = {
            "usage_index": usage["usage_index"],
            "cup_id": usage["cup_id"],
            "chair_id": usage["chair_id"],
            "amount_ml": amount,
        }
        if "edge_id" in usage:
            row["edge_id"] = usage["edge_id"]
        allocations.append(row)
        chair_totals[usage["chair_id"]] = number(
            chair_totals[usage["chair_id"]] + amount
        )
        cup_totals[usage["cup_id"]] = number(cup_totals[usage["cup_id"]] + amount)

    measured_set = set(measured_chair_ids)
    all_objective = 0.0
    remaining_objective = 0.0
    for chair_id in chair_ids:
        error = chair_totals[chair_id] - float(estimates.get(chair_id, 0.0))
        all_objective += error * error
        if chair_id not in measured_set:
            remaining_objective += error * error

    return {
        "status": "solved",
        "component_id": component_id,
        "group_id": group_id,
        "allocations": allocations,
        "chair_totals": {key: number(value) for key, value in chair_totals.items()},
        "cup_totals": {key: number(value) for key, value in cup_totals.items()},
        "objective_ml2": number(all_objective),
        "remaining_objective_ml2": number(remaining_objective),
        "measured_chair_ids": measured_chair_ids,
        "unmeasured_chair_ids": [
            chair_id for chair_id in chair_ids if chair_id not in measured_set
        ],
        "equality_residual_ml": number(
            max(
                max(
                    abs(cup_totals[cup["cup_id"]] - cup["volume_ml"])
                    for cup in cups
                ) if cups else 0.0,
                max(
                    abs(chair_totals[chair_id] - measurements[chair_id])
                    for chair_id in measured_chair_ids
                ) if measured_chair_ids else 0.0,
            )
        ),
        "solver": "highs-lp-feasibility + slsqp-convex-qp",
        "round_digits": ROUND_DIGITS,
    }


def solve_graph(graph: Mapping[str, Any]) -> dict[str, Any]:
    """Solve every connected component, returning blocked components too."""
    components = split_connected_components(graph)
    results = []
    statuses = []
    for component in components:
        try:
            result = solve_component(component)
            results.append(result)
            statuses.append("solved")
        except InfeasibleCupGroup as error:
            results.append({
                "status": "infeasible",
                "component_id": component["component_id"],
                "group_id": component.get("group_id"),
                "error": error.message,
                "details": error.details,
            })
            statuses.append("infeasible")
    return {
        "status": "solved" if all(status == "solved" for status in statuses) else "infeasible",
        "components": results,
    }


def _utc_now(clock: Callable[[], datetime] | None = None) -> str:
    moment = clock() if clock else datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.isoformat()


class CupReconciliationLedger:
    """Thread-safe in-process ledger for cup groups, shifts and adjustments.

    The lock is the serialization point for concurrent re-weigh and close
    operations.  Each committed transition gets a monotonic journal sequence,
    so the caller can tell which operation was recorded first.
    """

    def __init__(self, *, clock: Callable[[], datetime] | None = None):
        self._lock = threading.RLock()
        self._clock = clock
        self._sequence = 0
        self.shifts: dict[str, dict[str, Any]] = {}
        self.groups: dict[str, dict[str, Any]] = {}
        self.chair_groups: dict[str, str] = {}
        self.reweigh_index: dict[str, str] = {}
        self.close_keys: dict[str, str] = {}
        self.registration_keys: dict[str, list[str]] = {}
        self.journal: list[dict[str, Any]] = []

    def _now(self) -> str:
        return _utc_now(self._clock)

    def _journal(self, event: str, group_id: str | None, **details: Any) -> dict[str, Any]:
        self._sequence += 1
        entry = {
            "sequence": self._sequence,
            "at": self._now(),
            "action": event,
            "group_id": group_id,
            **details,
        }
        self.journal.append(entry)
        return entry

    def _copy(self, value: Any) -> Any:
        return copy.deepcopy(value)

    def start_shift(self, shift_key: str, *, station_id: str | None = None) -> dict[str, Any]:
        key = _text(shift_key, "shift_key")
        with self._lock:
            shift = self.shifts.get(key)
            if shift is None:
                shift = {
                    "shift_key": key,
                    "station_id": station_id,
                    "state": "open",
                    "created_at": self._now(),
                    "closed_at": None,
                }
                self.shifts[key] = shift
                self._journal("shift.started", None, shift_key=key, station_id=station_id)
            elif station_id is not None and shift.get("station_id") is None:
                shift["station_id"] = station_id
            return self._copy(shift)

    def register_graph(
        self,
        graph: Mapping[str, Any],
        *,
        station_id: str,
        shift_key: str,
        group_id_prefix: str | None = None,
        registration_key: str | None = None,
    ) -> dict[str, Any]:
        station = _text(station_id, "station_id")
        shift = _text(shift_key, "shift_key")
        prefix = _text(group_id_prefix, "group_id_prefix", required=False) or shift
        registration = _text(registration_key, "registration_key", required=False)

        with self._lock:
            if registration and registration in self.registration_keys:
                group_ids = self.registration_keys[registration]
                return {
                    "station_id": station,
                    "shift_key": shift,
                    "registration_key": registration,
                    "idempotent_replay": True,
                    "groups": [self.group_view(gid) for gid in group_ids],
                }

            self.start_shift(shift, station_id=station)
            components = split_connected_components(graph)
            group_ids: list[str] = []
            views: list[dict[str, Any]] = []
            now = self._now()

            for index, component in enumerate(components):
                representative = component["representative"]
                group_id = f"{prefix}-{index + 1:03d}-{representative}"
                if group_id in self.groups:
                    existing = self.groups[group_id]
                    group_ids.append(group_id)
                    views.append(self.group_view(group_id))
                    continue

                try:
                    allocation = solve_component(component)
                    status = "open"
                    error = None
                except InfeasibleCupGroup as exc:
                    allocation = None
                    status = "blocked"
                    error = exc.message

                state = {
                    "group_id": group_id,
                    "station_id": station,
                    "original_shift_key": shift,
                    "status": status,
                    "graph": {
                        "component_id": component["component_id"],
                        "group_id": group_id,
                        "cups": component["cups"],
                        "usages": component["usages"],
                        "estimates": component["estimates"],
                    },
                    "measurements": dict(component["measurements"]),
                    "measurement_history": [
                        {
                            "chair_id": chair_id,
                            "measured_ml": value,
                            "record_key": "initial",
                            "at": now,
                        }
                        for chair_id, value in sorted(component["measurements"].items())
                    ],
                    "allocation": allocation,
                    "latest_allocation": allocation,
                    "original_allocation": None,
                    "close_result": None,
                    "close_key": None,
                    "closed_at": None,
                    "last_error": error,
                    "adjustments": [],
                    "reweigh_records": {},
                    "current_shift_keys": [shift],
                    "version": 1,
                    "created_at": now,
                    "updated_at": now,
                }
                self.groups[group_id] = state
                for chair_id in component["estimates"]:
                    self.chair_groups[chair_id] = group_id
                for usage in component["usages"]:
                    self.chair_groups[usage["chair_id"]] = group_id
                for chair_id in component["measurements"]:
                    self.chair_groups[chair_id] = group_id
                group_ids.append(group_id)
                views.append(self.group_view(group_id))
                self._journal(
                    "group.registered",
                    group_id,
                    station_id=station,
                    shift_key=shift,
                    status=status,
                    component_id=component["component_id"],
                )

            if registration:
                self.registration_keys[registration] = group_ids
            return {
                "station_id": station,
                "shift_key": shift,
                "registration_key": registration,
                "idempotent_replay": False,
                "groups": views,
            }

    def group_view(self, group_id: str) -> dict[str, Any]:
        with self._lock:
            state = self.groups.get(group_id)
            if state is None:
                raise CupGroupNotFound(f"Unknown cup group: {group_id}")
            return self._group_view(state)

    def _group_view(self, state: Mapping[str, Any]) -> dict[str, Any]:
        return self._copy({
            "group_id": state["group_id"],
            "station_id": state["station_id"],
            "original_shift_key": state["original_shift_key"],
            "status": state["status"],
            "graph": state["graph"],
            "measurements": state["measurements"],
            "allocation": state["allocation"],
            "latest_allocation": state["latest_allocation"],
            "original_allocation": state["original_allocation"],
            "close_result": state["close_result"],
            "close_key": state["close_key"],
            "closed_at": state["closed_at"],
            "last_error": state["last_error"],
            "adjustments": state["adjustments"],
            "current_shift_keys": state["current_shift_keys"],
            "version": state["version"],
            "created_at": state["created_at"],
            "updated_at": state["updated_at"],
        })

    def record_reweigh(
        self,
        record: Mapping[str, Any],
        *,
        raise_on_infeasible: bool = False,
    ) -> dict[str, Any]:
        row = _mapping(record)
        record_key = _text(
            row.get("record_key", row.get("record_id", row.get("id", row.get("key")))),
            "record_key",
        )
        chair_id = _text(row.get("chair_id", row.get("chair")), "chair_id")
        measured = row.get(
            "measured_ml",
            row.get("actual_ml", row.get("weight_ml", row.get("ml"))),
        )
        measured_ml = _millilitres(measured, "measured_ml")
        current_shift_key = _text(
            row.get("current_shift_key", row.get("current_shift", row.get("shift_key"))),
            "current_shift_key",
            required=False,
        )
        current_station_id = _text(
            row.get("current_station_id", row.get("station_id")),
            "current_station_id",
            required=False,
        )
        if not current_shift_key:
            raise CupReconciliationError(
                "current_shift_key is required so a late adjustment is booked to "
                "the current shift."
            )
        fingerprint = {"chair_id": chair_id, "measured_ml": number(measured_ml)}

        with self._lock:
            existing_group_id = self.reweigh_index.get(record_key)
            if existing_group_id is not None:
                state = self.groups[existing_group_id]
                stored = state["reweigh_records"][record_key]
                if stored.get("fingerprint") != fingerprint:
                    raise CupRecordConflict(
                        f"Re-weigh record {record_key!r} was already used for a "
                        "different chair or measurement."
                    )
                replay = self._copy(stored)
                replay["idempotent_replay"] = True
                return replay

            group_id = self.chair_groups.get(chair_id)
            if group_id is None:
                raise CupGroupNotFound(
                    f"No registered cup group contains chair {chair_id!r}."
                )
            state = self.groups[group_id]
            settled = state["status"] == "closed" or state["original_allocation"] is not None
            self.start_shift(current_shift_key, station_id=current_station_id)

            now = self._now()
            state["measurements"][chair_id] = measured_ml
            state["measurement_history"].append({
                "chair_id": chair_id,
                "measured_ml": measured_ml,
                "record_key": record_key,
                "at": now,
            })

            graph = {**state["graph"], "measurements": state["measurements"]}
            try:
                allocation = solve_component(graph)
            except InfeasibleCupGroup as error:
                # A settled shift remains closed and its original snapshot is
                # authoritative.  Only an unsettled group enters blocked state.
                if not settled:
                    state["status"] = "blocked"
                state["last_error"] = error.message
                state["updated_at"] = now
                outcome = {
                    "ok": False,
                    "idempotent_replay": False,
                    "record_key": record_key,
                    "group_id": group_id,
                    "chair_id": chair_id,
                    "measured_ml": number(measured_ml),
                    "station_id": state["station_id"],
                    "original_shift_key": state["original_shift_key"],
                    "current_shift_key": current_shift_key,
                    "status": state["status"],
                    "action": "closed_reweigh_infeasible" if settled else "group_blocked",
                    "error": error.message,
                    "details": error.details,
                    "fingerprint": fingerprint,
                    "recorded_at": now,
                }
                state["reweigh_records"][record_key] = self._copy(outcome)
                self.reweigh_index[record_key] = group_id
                self._journal(
                    "reweigh.infeasible",
                    group_id,
                    record_key=record_key,
                    chair_id=chair_id,
                )
                if raise_on_infeasible:
                    raise
                return self._copy(outcome)

            previous_latest = state["latest_allocation"] or state["original_allocation"]
            state["latest_allocation"] = allocation
            state["allocation"] = allocation
            state["last_error"] = None
            state["updated_at"] = now
            state["version"] += 1

            adjustments: list[dict[str, Any]] = []
            action = "recomputed_open"
            if settled:
                action = "adjustment_recorded"
                deltas = chair_deltas(previous_latest, allocation)
                for delta in deltas:
                    if abs(float(delta["delta_ml"])) <= ZERO_TOLERANCE:
                        continue
                    adjustment = {
                        "adjustment_id": f"adj:{record_key}:{delta['chair_id']}",
                        "record_key": record_key,
                        "group_id": group_id,
                        "chair_id": delta["chair_id"],
                        "station_id": state["station_id"],
                        "original_shift_key": state["original_shift_key"],
                        "current_shift_key": current_shift_key,
                        "before_ml": delta["before_ml"],
                        "after_ml": delta["after_ml"],
                        "delta_ml": delta["delta_ml"],
                        "created_at": now,
                    }
                    state["adjustments"].append(adjustment)
                    adjustments.append(adjustment)
                if current_shift_key not in state["current_shift_keys"]:
                    state["current_shift_keys"].append(current_shift_key)
            else:
                state["status"] = "open"

            outcome = {
                "ok": True,
                "idempotent_replay": False,
                "record_key": record_key,
                "group_id": group_id,
                "chair_id": chair_id,
                "measured_ml": number(measured_ml),
                "station_id": state["station_id"],
                "original_shift_key": state["original_shift_key"],
                "current_shift_key": current_shift_key,
                "status": state["status"],
                "action": action,
                "allocation": allocation,
                "adjustments": self._copy(adjustments),
                "original_allocation": self._copy(state["original_allocation"]),
                "fingerprint": fingerprint,
                "recorded_at": now,
            }
            state["reweigh_records"][record_key] = self._copy(outcome)
            self.reweigh_index[record_key] = group_id
            self._journal(
                "reweigh.applied",
                group_id,
                record_key=record_key,
                chair_id=chair_id,
                action=action,
                adjustment_count=len(adjustments),
            )
            return self._copy(outcome)

    def close_group(
        self,
        group_id: str,
        idempotency_key: str | None = None,
        *,
        actor_id: str | None = None,
    ) -> dict[str, Any]:
        key = _text(idempotency_key, "idempotency_key", required=False)
        with self._lock:
            state = self.groups.get(group_id)
            if state is None:
                raise CupGroupNotFound(f"Unknown cup group: {group_id}")

            if key and key in self.close_keys and self.close_keys[key] != group_id:
                raise CupRecordConflict(
                    f"Close idempotency key {key!r} was used for another group."
                )

            if state["status"] == "closed":
                result = self._copy(state["close_result"]) or {
                    "group_id": group_id,
                    "closed_at": state["closed_at"],
                    "allocation": state["original_allocation"],
                }
                result["idempotent_replay"] = True
                return result

            graph = {**state["graph"], "measurements": state["measurements"]}
            try:
                allocation = solve_component(graph)
            except InfeasibleCupGroup as error:
                state["status"] = "blocked"
                state["last_error"] = error.message
                state["updated_at"] = self._now()
                self._journal(
                    "group.close_blocked",
                    group_id,
                    idempotency_key=key,
                    actor_id=actor_id,
                    error=error.message,
                )
                raise

            now = self._now()
            state["status"] = "closed"
            state["original_allocation"] = allocation
            state["latest_allocation"] = allocation
            state["allocation"] = allocation
            state["closed_at"] = now
            state["close_key"] = key
            state["last_error"] = None
            state["updated_at"] = now
            state["version"] += 1
            close_result = {
                "ok": True,
                "idempotent_replay": False,
                "group_id": group_id,
                "station_id": state["station_id"],
                "original_shift_key": state["original_shift_key"],
                "closed_at": now,
                "idempotency_key": key,
                "actor_id": actor_id,
                "allocation": self._copy(allocation),
                "commit_sequence": self._sequence + 1,
            }
            state["close_result"] = self._copy(close_result)
            if key:
                self.close_keys[key] = group_id
            self._journal(
                "group.closed",
                group_id,
                idempotency_key=key,
                actor_id=actor_id,
                commit_sequence=close_result["commit_sequence"],
            )
            return self._copy(close_result)

    def close_shift(self, shift_key: str, *, idempotency_key: str | None = None) -> dict[str, Any]:
        """Close every open component belonging to a registered shift."""
        shift = _text(shift_key, "shift_key")
        with self._lock:
            group_ids = [
                gid for gid, state in self.groups.items()
                if state["original_shift_key"] == shift
            ]
            if not group_ids:
                raise CupGroupNotFound(f"No cup groups belong to shift {shift!r}.")
            closed: list[dict[str, Any]] = []
            blocked: list[dict[str, Any]] = []
            for group_id in sorted(group_ids):
                try:
                    result = self.close_group(
                        group_id,
                        idempotency_key=f"{idempotency_key}:{group_id}" if idempotency_key else None,
                    )
                    closed.append(result)
                except InfeasibleCupGroup as error:
                    blocked.append({
                        "group_id": group_id,
                        "error": error.message,
                        "details": error.details,
                    })
            if shift in self.shifts:
                self.shifts[shift]["state"] = "closed" if not blocked else "open"
                self.shifts[shift]["closed_at"] = self._now() if not blocked else None
            return {
                "shift_key": shift,
                "closed_groups": closed,
                "blocked_groups": blocked,
                "status": "closed" if not blocked else "blocked",
            }

    def chair_ledger(self, chair_id: str) -> dict[str, Any]:
        chair = _text(chair_id, "chair_id")
        with self._lock:
            group_id = self.chair_groups.get(chair)
            if group_id is None:
                return {"chair_id": chair, "found": False, "groups": []}
            state = self.groups[group_id]
            adjustments = [
                copy.deepcopy(row) for row in state["adjustments"]
                if row["chair_id"] == chair
            ]
            original_ml = _chair_totals(state["original_allocation"], chair)
            latest_ml = _chair_totals(state["latest_allocation"], chair)
            adjustment_ml = number(sum(row["delta_ml"] for row in adjustments))
            versus_original = (
                number(latest_ml - original_ml)
                if original_ml is not None and latest_ml is not None
                else None
            )
            return {
                "chair_id": chair,
                "found": True,
                "group_id": group_id,
                "station_id": state["station_id"],
                "original_shift_key": state["original_shift_key"],
                "status": state["status"],
                "original_allocation_ml": original_ml,
                "original_allocation": self._copy(state["original_allocation"]),
                "current_allocation_ml": latest_ml,
                "latest_allocation": self._copy(state["latest_allocation"]),
                "measured_ml": state["measurements"].get(chair),
                "adjustment_ml": adjustment_ml,
                "adjustment_delta_vs_original_ml": versus_original,
                "adjustments": adjustments,
                "current_shift_keys": list(state["current_shift_keys"]),
                "journal": [
                    copy.deepcopy(entry) for entry in self.journal
                    if entry.get("group_id") == group_id
                ],
            }


# Process-wide default used by the HTTP API.  Tests can construct their own
# ledger to get an isolated state.
default_ledger = CupReconciliationLedger()
