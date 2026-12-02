"""Application service for shared cup reconciliation."""

from typing import Any

from src.domain import cup_reconciliation as domain
from src.schemas.cup_ledger import (
    CupReconciliationRegisterInput,
    CupReweighInput,
)
from src.services import exports


def _graph_payload(data: CupReconciliationRegisterInput) -> dict[str, Any]:
    if data.run_id is not None:
        release = exports.publication(data.run_id)
        estimates = {
            row["id"]: float(row["expected_fluid_ml"])
            for row in release["artifact"]["records"]
        }
        source = {
            "run_id": str(data.run_id),
            "dataset_sha256": release["dataset_sha256"],
        }
    else:
        estimates = {
            row.chair_id: row.expected_fluid_ml for row in (data.estimates or [])
        }
        source = {"run_id": None, "dataset_sha256": None}

    return {
        "graph": {
            "cups": [cup.model_dump() for cup in data.cups],
            "usages": [usage.model_dump(exclude_none=True) for usage in data.usages],
            "estimates": estimates,
            "measurements": [row.model_dump() for row in data.measurements],
        },
        "source": source,
    }


def register(data: CupReconciliationRegisterInput) -> dict[str, Any]:
    payload = _graph_payload(data)
    result = domain.default_ledger.register_graph(
        payload["graph"],
        station_id=data.station_id,
        shift_key=data.shift_key,
        registration_key=data.registration_key,
    )
    return {
        **result,
        "source": payload["source"],
        "ledger": "process",
        "concurrency": "thread-lock-and-monotonic-journal",
    }


def record_reweigh(data: CupReweighInput) -> dict[str, Any]:
    outcome = domain.default_ledger.record_reweigh(data.model_dump())
    if not outcome.get("ok", False):
        raise domain.InfeasibleCupGroup(
            outcome.get("error", "Cup reconciliation is infeasible."),
            group_id=outcome.get("group_id"),
            details=outcome.get("details"),
        )
    return outcome


def close_group(group_id: str, idempotency_key: str | None, actor_id: str) -> dict[str, Any]:
    return domain.default_ledger.close_group(
        group_id, idempotency_key, actor_id=actor_id
    )


def close_shift(shift_key: str, idempotency_key: str | None) -> dict[str, Any]:
    return domain.default_ledger.close_shift(
        shift_key, idempotency_key=idempotency_key
    )


def group_detail(group_id: str) -> dict[str, Any]:
    return domain.default_ledger.group_view(group_id)


def chair_ledger(chair_id: str) -> dict[str, Any]:
    return domain.default_ledger.chair_ledger(chair_id)
