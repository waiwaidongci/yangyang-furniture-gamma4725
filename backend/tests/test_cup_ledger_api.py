"""HTTP tests for the cup reconciliation API using the in-process ledger."""

from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from src.app import app
from src.domain.cup_reconciliation import CupReconciliationLedger
from src.security import current_user


GRAPH_PAYLOAD = {
    "station_id": "station-1",
    "shift_key": "shift-am",
    "cups": [
        {"cup_id": "K1", "volume_ml": 10.0},
        {"cup_id": "K2", "volume_ml": 10.0},
    ],
    "usages": [
        {"cup_id": "K1", "chair_id": "cloth-001"},
        {"cup_id": "K1", "chair_id": "cloth-002"},
        {"cup_id": "K2", "chair_id": "cloth-002"},
        {"cup_id": "K2", "chair_id": "cloth-003"},
    ],
    "estimates": [
        {"chair_id": "cloth-001", "expected_fluid_ml": 20.0},
        {"chair_id": "cloth-002", "expected_fluid_ml": 0.0},
        {"chair_id": "cloth-003", "expected_fluid_ml": 0.0},
    ],
}


@pytest.fixture
def client(monkeypatch):
    ledger = CupReconciliationLedger()
    monkeypatch.setattr("src.domain.cup_reconciliation.default_ledger", ledger)
    app.dependency_overrides[current_user] = lambda: {
        "id": uuid4(),
        "username": "analyst",
        "role": "analyst",
        "active": True,
    }
    test_client = TestClient(app)
    yield test_client
    app.dependency_overrides.clear()


def register(client, **overrides):
    payload = dict(GRAPH_PAYLOAD)
    payload.update(overrides)
    return client.post("/api/cup/reconciliations", json=payload)


def test_register_close_reweigh_and_read_chair_ledger(client):
    response = register(client)
    assert response.status_code == 201, response.text
    body = response.json()
    group = body["groups"][0]
    group_id = group["group_id"]
    assert group["status"] == "open"
    assert group["allocation"]["chair_totals"] == {
        "cloth-001": pytest.approx(10.0),
        "cloth-002": pytest.approx(5.0),
        "cloth-003": pytest.approx(5.0),
    }

    close = client.post(
        f"/api/cup/groups/{group_id}/close",
        headers={"Idempotency-Key": "close-key-1"},
    )
    assert close.status_code == 200, close.text
    assert close.json()["idempotent_replay"] is False

    reweigh = client.post("/api/cup/reweighs", json={
        "record_key": "weigh-001",
        "chair_id": "cloth-001",
        "measured_ml": 8.0,
        "current_shift_key": "shift-pm",
        "current_station_id": "station-2",
    })
    assert reweigh.status_code == 200, reweigh.text
    reweigh_body = reweigh.json()
    assert reweigh_body["action"] == "adjustment_recorded"
    assert reweigh_body["station_id"] == "station-1"
    assert reweigh_body["original_shift_key"] == "shift-am"
    assert [row["chair_id"] for row in reweigh_body["adjustments"]] == [
        "cloth-001", "cloth-002", "cloth-003"
    ]

    retry = client.post("/api/cup/reweighs", json={
        "record_key": "weigh-001",
        "chair_id": "cloth-001",
        "measured_ml": 8.0,
        "current_shift_key": "shift-pm",
        "current_station_id": "station-2",
    })
    assert retry.status_code == 200
    assert retry.json()["idempotent_replay"] is True

    chair = client.get("/api/cup/chairs/cloth-001/ledger")
    assert chair.status_code == 200, chair.text
    ledger = chair.json()
    assert ledger["original_allocation_ml"] == pytest.approx(10.0)
    assert ledger["current_allocation_ml"] == pytest.approx(8.0)
    assert ledger["adjustment_ml"] == pytest.approx(-2.0)
    assert len(ledger["adjustments"]) == 1
    assert ledger["adjustments"][0]["current_shift_key"] == "shift-pm"
    assert ledger["adjustments"][0]["station_id"] == "station-1"

    group_response = client.get(f"/api/cup/groups/{group_id}")
    assert group_response.status_code == 200
    assert len(group_response.json()["adjustments"]) == 3

    close_retry = client.post(
        f"/api/cup/groups/{group_id}/close",
        headers={"Idempotency-Key": "close-key-1"},
    )
    assert close_retry.status_code == 200
    assert close_retry.json()["idempotent_replay"] is True


def test_infeasible_close_returns_conflict_and_keeps_group_blocked(client):
    response = register(client, cups=[{"cup_id": "K1", "volume_ml": 10.0}],
                       usages=[{"cup_id": "K1", "chair_id": "cloth-001"}],
                       estimates=[{"chair_id": "cloth-001", "expected_fluid_ml": 1.0}],
                       shift_key="shift-bad")
    group_id = response.json()["groups"][0]["group_id"]
    reweigh = client.post("/api/cup/reweighs", json={
        "record_key": "bad-weigh",
        "chair_id": "cloth-001",
        "measured_ml": 11.0,
        "current_shift_key": "shift-bad",
    })
    assert reweigh.status_code == 409
    assert reweigh.json()["code"] == "cup_group_infeasible"

    close = client.post(f"/api/cup/groups/{group_id}/close")
    assert close.status_code == 409
    assert close.json()["code"] == "cup_group_infeasible"
    group = client.get(f"/api/cup/groups/{group_id}").json()
    assert group["status"] == "blocked"


def test_request_requires_run_or_estimates(client):
    payload = dict(GRAPH_PAYLOAD)
    payload.pop("estimates")
    response = client.post("/api/cup/reconciliations", json=payload)
    assert response.status_code == 422


def test_reader_cannot_write_cup_ledger(client, monkeypatch):
    app.dependency_overrides[current_user] = lambda: {
        "id": uuid4(), "username": "reader", "role": "reader", "active": True
    }
    response = register(client)
    assert response.status_code == 403
    assert response.json()["code"] == "forbidden"


def test_shift_close_reports_blocked_groups(client):
    response = register(client, shift_key="shift-all")
    assert response.status_code == 201
    shift_close = client.post("/api/cup/shifts/shift-all/close")
    assert shift_close.status_code == 200, shift_close.text
    body = shift_close.json()
    assert body["status"] == "closed"
    assert len(body["closed_groups"]) == 1
