"""HTTP routes for shared measuring-cup reconciliation."""

from typing import Annotated

from fastapi import APIRouter, Depends, Header

from src.enums import Role
from src.security import current_user, require
from src.schemas.cup_ledger import (
    CupReconciliationRegisterInput,
    CupReweighInput,
    CupShiftCloseInput,
)
from src.services import cup_ledger

router = APIRouter(prefix="/cup", tags=["Cup reconciliation"])


@router.post("/reconciliations", status_code=201)
def register_reconciliation(
    data: CupReconciliationRegisterInput,
    _user=Depends(require(Role.ANALYST)),
):
    """Register a chair/cup usage graph and compute the first allocation."""
    return cup_ledger.register(data)


@router.post("/reweighs")
def record_reweigh(
    data: CupReweighInput,
    _user=Depends(require(Role.ANALYST)),
):
    """Record a supplementary chair weighing and recompute its cup group."""
    return cup_ledger.record_reweigh(data)


@router.post("/groups/{group_id}/close")
def close_group(
    group_id: str,
    idempotency_key: Annotated[
        str | None, Header(alias="Idempotency-Key", min_length=1, max_length=128)
    ] = None,
    user=Depends(require(Role.ANALYST)),
):
    """Close one connected cup group using the latest measurements."""
    return cup_ledger.close_group(group_id, idempotency_key, user["id"])


@router.post("/shifts/{shift_key}/close")
def close_shift(
    shift_key: str,
    body: CupShiftCloseInput | None = None,
    idempotency_key: Annotated[
        str | None, Header(alias="Idempotency-Key", min_length=1, max_length=128)
    ] = None,
    _user=Depends(require(Role.ANALYST)),
):
    """Close all groups in a shift; blocked groups are returned, not closed."""
    key = idempotency_key or (body.idempotency_key if body is not None else None)
    return cup_ledger.close_shift(shift_key, key)


@router.get("/groups/{group_id}")
def get_group(group_id: str, _user=Depends(current_user)):
    return cup_ledger.group_detail(group_id)


@router.get("/chairs/{chair_id}/ledger")
def get_chair_ledger(chair_id: str, _user=Depends(current_user)):
    """Read the original settled allocation and all adjustment differences."""
    return cup_ledger.chair_ledger(chair_id)
