"""Tests for shared measuring-cup allocation and shift reconciliation."""

from threading import Barrier, Thread

import pytest

from src.domain.cup_reconciliation import (
    CupReconciliationError,
    CupReconciliationLedger,
    InfeasibleCupGroup,
    solve_component,
    split_connected_components,
)


def chain_graph(**overrides):
    graph = {
        "cups": [
            {"cup_id": "K1", "volume_ml": 10.0},
            {"cup_id": "K2", "volume_ml": 10.0},
        ],
        "usages": [
            {"cup_id": "K1", "chair_id": "A"},
            {"cup_id": "K1", "chair_id": "B"},
            {"cup_id": "K2", "chair_id": "B"},
            {"cup_id": "K2", "chair_id": "C"},
        ],
        "estimates": {"A": 20.0, "B": 0.0, "C": 0.0},
        "measurements": {},
    }
    graph.update(overrides)
    return graph


def register_chain(ledger=None, shift="SH1", station="S1", prefix="G"):
    ledger = ledger or CupReconciliationLedger()
    result = ledger.register_graph(
        chain_graph(), station_id=station, shift_key=shift, group_id_prefix=prefix
    )
    return ledger, result["groups"][0]["group_id"]


def test_each_cup_is_fully_allocated_and_measured_chair_is_fixed():
    result = solve_component({
        "cups": [{"cup_id": "K1", "volume_ml": 10.0}],
        "usages": [
            {"cup_id": "K1", "chair_id": "A"},
            {"cup_id": "K1", "chair_id": "B"},
        ],
        "estimates": {"A": 100.0, "B": 6.0},
        "measurements": {"A": 4.0},
    })

    assert result["status"] == "solved"
    assert result["chair_totals"] == {"A": pytest.approx(4.0), "B": pytest.approx(6.0)}
    assert result["cup_totals"]["K1"] == pytest.approx(10.0)
    assert all(row["amount_ml"] >= 0 for row in result["allocations"])
    assert result["remaining_objective_ml2"] == pytest.approx(0.0, abs=1e-6)


def test_shared_cup_objective_has_known_optimum():
    result = solve_component(chain_graph())

    # A can receive at most K1's 10 mL, C at most K2's 10 mL.  The remaining
    # K1/K2 flow through B is balanced so B + C = 10 and B is minimized.
    assert result["chair_totals"] == {
        "A": pytest.approx(10.0, abs=1e-5),
        "B": pytest.approx(5.0, abs=1e-5),
        "C": pytest.approx(5.0, abs=1e-5),
    }
    assert result["objective_ml2"] == pytest.approx(150.0, abs=1e-4)
    assert result["equality_residual_ml"] == pytest.approx(0.0, abs=1e-6)


def test_rank_deficient_duplicate_constraints_still_reach_optimum():
    # K0/A is a one-edge component whose cup and re-weighed chair rows are
    # identical.  The larger chain has the same quadratic trade-off as the
    # shared-cup optimum and must not stall at the LP starting point.
    result = solve_component({
        "cups": [
            {"cup_id": "K0", "volume_ml": 5.0},
            {"cup_id": "K1", "volume_ml": 10.0},
            {"cup_id": "K2", "volume_ml": 10.0},
        ],
        "usages": [
            {"cup_id": "K0", "chair_id": "A"},
            {"cup_id": "K1", "chair_id": "B"},
            {"cup_id": "K1", "chair_id": "C"},
            {"cup_id": "K2", "chair_id": "C"},
            {"cup_id": "K2", "chair_id": "D"},
        ],
        "estimates": {"A": 0.0, "B": 20.0, "C": 0.0, "D": 0.0},
        "measurements": {"A": 5.0},
    })

    assert result["status"] == "solved"
    assert result["chair_totals"] == {
        "A": pytest.approx(5.0),
        "B": pytest.approx(10.0, abs=1e-5),
        "C": pytest.approx(5.0, abs=1e-5),
        "D": pytest.approx(5.0, abs=1e-5),
    }
    assert result["equality_residual_ml"] == pytest.approx(0.0, abs=1e-6)


def test_infeasible_measurement_is_reported():
    with pytest.raises(InfeasibleCupGroup) as excinfo:
        solve_component({
            "cups": [{"cup_id": "K1", "volume_ml": 10.0}],
            "usages": [{"cup_id": "K1", "chair_id": "A"}],
            "estimates": {"A": 1.0},
            "measurements": {"A": 11.0},
        })
    assert excinfo.value.code == "cup_group_infeasible"


def test_connected_components_are_split_by_chair_cup_links():
    graph = {
        "cups": [
            {"cup_id": "K1", "volume_ml": 1.0},
            {"cup_id": "K2", "volume_ml": 2.0},
        ],
        "usages": [
            {"cup_id": "K1", "chair_id": "A"},
            {"cup_id": "K2", "chair_id": "B"},
        ],
        "estimates": {"A": 1.0, "B": 2.0},
    }
    components = split_connected_components(graph)
    assert {component["representative"] for component in components} == {"A", "B"}

    ledger = CupReconciliationLedger()
    registered = ledger.register_graph(
        graph, station_id="S", shift_key="SH", group_id_prefix="G"
    )
    assert len(registered["groups"]) == 2
    group_by_chair = {
        ledger.chair_ledger("A")["group_id"]: "A",
        ledger.chair_ledger("B")["group_id"]: "B",
    }
    assert len(group_by_chair) == 2


def test_open_reweigh_is_used_when_group_closes_without_adjustment():
    ledger, group_id = register_chain()
    before = ledger.group_view(group_id)["allocation"]["chair_totals"]
    assert before == {"A": pytest.approx(10), "B": pytest.approx(5), "C": pytest.approx(5)}

    outcome = ledger.record_reweigh({
        "record_key": "R-open-1",
        "chair_id": "A",
        "measured_ml": 8.0,
        "current_shift_key": "SH1",
    })
    assert outcome["action"] == "recomputed_open"
    assert outcome["adjustments"] == []
    assert outcome["allocation"]["chair_totals"]["A"] == pytest.approx(8)

    closed = ledger.close_group(group_id, "close-open-1")
    assert closed["allocation"]["chair_totals"] == {
        "A": pytest.approx(8),
        "B": pytest.approx(6),
        "C": pytest.approx(6),
    }
    chair = ledger.chair_ledger("A")
    assert chair["original_allocation_ml"] == pytest.approx(8)
    assert chair["adjustment_ml"] == 0.0


def test_closed_reweigh_keeps_original_and_records_current_shift_delta():
    ledger, group_id = register_chain()
    ledger.close_group(group_id, "close-1")

    outcome = ledger.record_reweigh({
        "record_key": "R-late-1",
        "chair_id": "A",
        "measured_ml": 8.0,
        "current_shift_key": "SH-current",
        "current_station_id": "other-station",
    })

    assert outcome["action"] == "adjustment_recorded"
    group = ledger.group_view(group_id)
    original = group["original_allocation"]["chair_totals"]
    assert original == {"A": pytest.approx(10), "B": pytest.approx(5), "C": pytest.approx(5)}
    assert group["station_id"] == "S1"
    assert group["original_shift_key"] == "SH1"
    assert group["current_shift_keys"] == ["SH1", "SH-current"]

    by_chair = {row["chair_id"]: row for row in outcome["adjustments"]}
    assert by_chair["A"] == {
        "adjustment_id": "adj:R-late-1:A",
        "record_key": "R-late-1",
        "group_id": group_id,
        "chair_id": "A",
        "station_id": "S1",
        "original_shift_key": "SH1",
        "current_shift_key": "SH-current",
        "before_ml": 10.0,
        "after_ml": 8.0,
        "delta_ml": -2.0,
        "created_at": by_chair["A"]["created_at"],
    }
    assert by_chair["B"]["delta_ml"] == pytest.approx(1.0)
    assert by_chair["C"]["delta_ml"] == pytest.approx(1.0)

    chair_a = ledger.chair_ledger("A")
    assert chair_a["original_allocation_ml"] == pytest.approx(10)
    assert chair_a["current_allocation_ml"] == pytest.approx(8)
    assert chair_a["adjustment_ml"] == pytest.approx(-2)
    assert chair_a["adjustment_delta_vs_original_ml"] == pytest.approx(-2)
    assert [row["record_key"] for row in chair_a["adjustments"]] == ["R-late-1"]


def test_reweigh_retry_does_not_duplicate_adjustment():
    ledger, group_id = register_chain()
    ledger.close_group(group_id, "close-1")
    record = {
        "record_key": "R-retry",
        "chair_id": "A",
        "measured_ml": 8.0,
        "current_shift_key": "SH2",
    }
    first = ledger.record_reweigh(record)
    second = ledger.record_reweigh(record)

    assert first["idempotent_replay"] is False
    assert second["idempotent_replay"] is True
    adjustments = ledger.group_view(group_id)["adjustments"]
    assert len([row for row in adjustments if row["record_key"] == "R-retry"]) == 3
    assert len({row["adjustment_id"] for row in adjustments}) == len(adjustments)


def test_close_retry_returns_original_settlement():
    ledger, group_id = register_chain()
    first = ledger.close_group(group_id, "close-key")
    second = ledger.close_group(group_id, "close-key")
    assert first["idempotent_replay"] is False
    assert second["idempotent_replay"] is True
    assert second["allocation"] == first["allocation"]
    assert ledger.group_view(group_id)["closed_at"] == first["closed_at"]


def test_infeasible_close_pauses_group_and_later_reweigh_can_reopen():
    ledger = CupReconciliationLedger()
    registered = ledger.register_graph({
        "cups": [{"cup_id": "K", "volume_ml": 10.0}],
        "usages": [
            {"cup_id": "K", "chair_id": "A"},
            {"cup_id": "K", "chair_id": "B"},
        ],
        "estimates": {"A": 1.0, "B": 0.0},
    }, station_id="S", shift_key="SH", group_id_prefix="G")
    group_id = registered["groups"][0]["group_id"]

    ledger.record_reweigh({
        "record_key": "R-bad",
        "chair_id": "A",
        "measured_ml": 11.0,
        "current_shift_key": "SH",
    })
    assert ledger.group_view(group_id)["status"] == "blocked"
    with pytest.raises(InfeasibleCupGroup):
        ledger.close_group(group_id, "close-bad")
    assert ledger.group_view(group_id)["status"] == "blocked"

    # A corrected supplementary measurement restores feasibility.
    fixed = ledger.record_reweigh({
        "record_key": "R-good",
        "chair_id": "A",
        "measured_ml": 9.0,
        "current_shift_key": "SH",
    })
    assert fixed["action"] == "recomputed_open"
    closed = ledger.close_group(group_id, "close-good")
    assert closed["allocation"]["chair_totals"]["A"] == pytest.approx(9)
    assert closed["allocation"]["chair_totals"]["B"] == pytest.approx(1)


def test_multiple_late_records_chain_incremental_deltas():
    ledger, group_id = register_chain()
    ledger.close_group(group_id, "close-1")

    ledger.record_reweigh({
        "record_key": "R1", "chair_id": "A", "measured_ml": 8.0,
        "current_shift_key": "SH-current",
    })
    ledger.record_reweigh({
        "record_key": "R2", "chair_id": "A", "measured_ml": 9.0,
        "current_shift_key": "SH-current",
    })

    chair_a = ledger.chair_ledger("A")
    assert chair_a["original_allocation_ml"] == pytest.approx(10)
    assert chair_a["current_allocation_ml"] == pytest.approx(9)
    assert chair_a["adjustment_ml"] == pytest.approx(-1)
    assert [row["record_key"] for row in chair_a["adjustments"]] == ["R1", "R2"]
    assert chair_a["adjustments"][0]["delta_ml"] == pytest.approx(-2)
    assert chair_a["adjustments"][1]["delta_ml"] == pytest.approx(1)


def test_infeasible_late_reweigh_does_not_unclose_settled_group():
    ledger, group_id = register_chain()
    ledger.close_group(group_id, "close-1")
    original = ledger.group_view(group_id)["original_allocation"]

    bad = ledger.record_reweigh({
        "record_key": "R-bad-late",
        "chair_id": "A",
        "measured_ml": 11.0,
        "current_shift_key": "SH2",
    })
    assert bad["ok"] is False
    assert bad["action"] == "closed_reweigh_infeasible"
    group = ledger.group_view(group_id)
    assert group["status"] == "closed"
    assert group["original_allocation"] == original
    assert group["adjustments"] == []

    good = ledger.record_reweigh({
        "record_key": "R-good-late",
        "chair_id": "A",
        "measured_ml": 8.0,
        "current_shift_key": "SH2",
    })
    assert good["ok"] is True
    assert good["action"] == "adjustment_recorded"
    group = ledger.group_view(group_id)
    assert group["status"] == "closed"
    assert group["original_allocation"] == original
    assert [row["record_key"] for row in group["adjustments"]] == [
        "R-good-late", "R-good-late", "R-good-late"
    ]
    assert ledger.chair_ledger("A")["adjustment_ml"] == pytest.approx(-2)


def test_registration_key_replays_same_groups():
    ledger = CupReconciliationLedger()
    graph = chain_graph()
    first = ledger.register_graph(
        graph, station_id="S", shift_key="SH", registration_key="reg-1"
    )
    second = ledger.register_graph(
        graph, station_id="S", shift_key="SH", registration_key="reg-1"
    )
    assert first["idempotent_replay"] is False
    assert second["idempotent_replay"] is True
    assert second["groups"] == first["groups"]
    assert len(ledger.groups) == 1


def test_reweigh_requires_current_shift_for_adjustment_attribution():
    ledger, group_id = register_chain()
    ledger.close_group(group_id, "close-1")
    with pytest.raises(CupReconciliationError):
        ledger.record_reweigh({
            "record_key": "R-no-shift",
            "chair_id": "A",
            "measured_ml": 8.0,
        })


def test_concurrent_reweigh_and_close_linearize_without_duplicate_deltas():
    for _ in range(25):
        ledger = CupReconciliationLedger()
        graph = {
            "cups": [{"cup_id": "K1", "volume_ml": 10.0}],
            "usages": [
                {"cup_id": "K1", "chair_id": "A"},
                {"cup_id": "K1", "chair_id": "B"},
            ],
            "estimates": {"A": 0.0, "B": 10.0},
        }
        registered = ledger.register_graph(
            graph, station_id="S", shift_key="SH1", group_id_prefix="G"
        )
        group_id = registered["groups"][0]["group_id"]
        barrier = Barrier(16)
        errors: list[BaseException] = []
        close_results: list[dict] = []
        reweigh_results: list[dict] = []

        def close_worker():
            barrier.wait()
            try:
                close_results.append(ledger.close_group(group_id, "same-close-key"))
            except BaseException as exc:  # pragma: no cover - asserted below
                errors.append(exc)

        def reweigh_worker():
            barrier.wait()
            try:
                reweigh_results.append(ledger.record_reweigh({
                    "record_key": "same-reweigh-key",
                    "chair_id": "A",
                    "measured_ml": 3.0,
                    "current_shift_key": "SH2",
                }))
            except BaseException as exc:  # pragma: no cover - asserted below
                errors.append(exc)

        threads = [Thread(target=close_worker) for _ in range(5)]
        threads += [Thread(target=reweigh_worker) for _ in range(11)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
        assert not errors, errors
        assert all(not thread.is_alive() for thread in threads)

        group = ledger.group_view(group_id)
        assert group["status"] == "closed"
        assert sum(not result["idempotent_replay"] for result in close_results) == 1
        assert sum(not result["idempotent_replay"] for result in reweigh_results) == 1

        adjustments = group["adjustments"]
        assert len({row["adjustment_id"] for row in adjustments}) == len(adjustments)
        late_rows = [row for row in adjustments if row["record_key"] == "same-reweigh-key"]

        original = group["original_allocation"]["chair_totals"]
        latest = group["latest_allocation"]["chair_totals"]
        if late_rows:
            # Re-weigh was committed after close: original is the old optimum,
            # the adjustment ledger moves A from 0 to 3 and B from 10 to 7.
            assert original == {"A": pytest.approx(0), "B": pytest.approx(10)}
            assert latest == {"A": pytest.approx(3), "B": pytest.approx(7)}
            assert sum(row["delta_ml"] for row in late_rows) == pytest.approx(0)
            assert ledger.chair_ledger("A")["adjustment_ml"] == pytest.approx(3)
        else:
            # Re-weigh was committed first and therefore included in close.
            assert original == {"A": pytest.approx(3), "B": pytest.approx(7)}
            assert latest == original
            assert ledger.chair_ledger("A")["adjustment_ml"] == 0.0
