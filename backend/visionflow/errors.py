from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError as PydanticValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException


class ApiError(Exception):
    def __init__(
        self,
        http_status: int,
        code: str,
        error: str,
        details: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(error)
        self.http_status = int(http_status)
        self.code = str(code)
        self.error = str(error).strip() or code
        self.details = dict(details) if isinstance(details, dict) else {}
        self.headers = dict(headers) if isinstance(headers, dict) else {}

    @property
    def message(self) -> str:
        return self.error


def error_response(
    http_status: int,
    code: str,
    error: str,
    details: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=http_status,
        content={
            "ok": False,
            "code": code,
            "error": error or code,
            "details": details if isinstance(details, dict) else {},
        },
        headers=headers,
    )


def format_pydantic_issues(errors: list[dict[str, Any]]) -> list[dict[str, str]]:
    issues: list[dict[str, str]] = []
    for err in errors:
        loc = [str(part) for part in err.get("loc", ()) if part not in ("body", "query", "path")]
        field_path = ".".join(loc) if loc else "request"
        reason = str(err.get("msg") or "invalid value")
        issues.append({"field": field_path, "reason": reason})
    return issues or [{"field": "request", "reason": "validation failed"}]


def _format_validation_issues(exc: RequestValidationError) -> list[dict[str, str]]:
    return format_pydantic_issues(list(exc.errors()))


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def handle_api_error(_request: Request, exc: ApiError) -> JSONResponse:
        return error_response(exc.http_status, exc.code, exc.error, exc.details, exc.headers)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        # JSON decode error vs schema validation error
        for err in exc.errors():
            if err.get("type") == "json_invalid":
                return error_response(400, "INVALID_JSON", "Malformed JSON request body.", {})
        return error_response(
            422,
            "VALIDATION_ERROR",
            "Request validation failed.",
            {"issues": _format_validation_issues(exc)},
        )

    @app.exception_handler(PydanticValidationError)
    async def handle_pydantic_validation_error(_request: Request, exc: PydanticValidationError) -> JSONResponse:
        return error_response(
            422,
            "VALIDATION_ERROR",
            "Request validation failed.",
            {"issues": format_pydantic_issues(list(exc.errors()))},
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        status_map = {
            400: "BAD_REQUEST",
            401: "AUTH_REQUIRED",
            403: "FORBIDDEN",
            404: "BAD_REQUEST",
            405: "BAD_REQUEST",
            413: "PAYLOAD_TOO_LARGE",
            416: "RANGE_NOT_SATISFIABLE",
            422: "VALIDATION_ERROR",
            503: "SERVICE_UNAVAILABLE",
            504: "REQUEST_TIMEOUT",
        }
        code = status_map.get(exc.status_code, "BAD_REQUEST" if exc.status_code < 500 else "SERVICE_UNAVAILABLE")
        msg = str(exc.detail) if isinstance(exc.detail, str) and exc.detail.strip() else f"HTTP {exc.status_code}"
        return error_response(exc.status_code, code, msg, {})

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, _exc: Exception) -> JSONResponse:
        return error_response(503, "SERVICE_UNAVAILABLE", "Internal service error.", {})
