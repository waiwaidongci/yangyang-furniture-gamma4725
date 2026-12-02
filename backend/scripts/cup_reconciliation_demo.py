"""Run a small deterministic shared-cup reconciliation scenario.

Usage from ``backend/``::

    python -m scripts.cup_reconciliation_demo
"""

import json

from src.domain.cup_reconciliation import CupReconciliationLedger


def main() -> None:
    ledger = CupReconciliationLedger()
    graph = {
        "cups": [
            {"cup_id": "CUP-01", "volume_ml": 100.0},
            {"cup_id": "CUP-02", "volume_ml": 100.0},
        ],
        "usages": [
            {"cup_id": "CUP-01", "chair_id": "cloth-001"},
            {"cup_id": "CUP-01", "chair_id": "cloth-002"},
            {"cup_id": "CUP-02", "chair_id": "cloth-002"},
            {"cup_id": "CUP-02", "chair_id": "cloth-003"},
        ],
        "estimates": {
            "cloth-001": 180.0,
            "cloth-002": 20.0,
            "cloth-003": 20.0,
        },
        "measurements": {},
    }
    registered = ledger.register_graph(
        graph, station_id="station-1", shift_key="F11-AM", group_id_prefix="F11"
    )
    group_id = registered["groups"][0]["group_id"]
    closed = ledger.close_group(group_id, "demo-close-01")
    late = ledger.record_reweigh({
        "record_key": "demo-reweigh-01",
        "chair_id": "cloth-001",
        "measured_ml": 82.5,
        "current_shift_key": "F11-PM",
    })
    report = {
        "group_id": group_id,
        "original_chair_totals": closed["allocation"]["chair_totals"],
        "late_reweigh_action": late["action"],
        "revised_chair_totals": late["allocation"]["chair_totals"],
        "adjustments": late["adjustments"],
        "chair_readback": {
            chair_id: ledger.chair_ledger(chair_id)
            for chair_id in ("cloth-001", "cloth-002", "cloth-003")
        },
        "journal": ledger.journal,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
