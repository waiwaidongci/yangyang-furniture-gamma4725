from fastapi import Request
from fastapi.responses import JSONResponse
from redis.exceptions import RedisError
from psycopg import OperationalError
from psycopg_pool import PoolTimeout

from src.domain.cup_reconciliation import CupReconciliationError


class Problem(Exception):
    def __init__(self, status: int, code: str, detail: str):
        super().__init__(detail)
        self.status = status
        self.code = code
        self.detail = detail


async def problem_response(request: Request, error: Problem) -> JSONResponse:
    headers = {"WWW-Authenticate": "Bearer"} if error.status == 401 else None
    return JSONResponse(
        {"code": error.code, "detail": error.detail, "request_id": request.state.request_id},
        status_code=error.status, headers=headers,
    )


async def unavailable(request: Request, _error) -> JSONResponse:
    return await problem_response(request, Problem(503, "dependency_unavailable", "Storage is temporarily unavailable."))


async def cup_reconciliation_response(request: Request, error: CupReconciliationError) -> JSONResponse:
    return JSONResponse(
        {"code": error.code, "detail": error.message, "request_id": request.state.request_id,
         "details": error.details},
        status_code=error.status_code,
    )


def configure_errors(app) -> None:
    app.add_exception_handler(Problem, problem_response)
    app.add_exception_handler(CupReconciliationError, cup_reconciliation_response)
    for error in (RedisError, OperationalError, PoolTimeout):
        app.add_exception_handler(error, unavailable)
