from __future__ import annotations

from fastapi import APIRouter, Request, Response

from visionflow import __version__
from visionflow.api.auth import SESSION_COOKIE_NAME, AuthManager
from visionflow.api.schemas import EmptyBody, LoginRequest
from visionflow.errors import ApiError


def build_auth_router(auth: AuthManager) -> APIRouter:
    router = APIRouter(prefix="/api", tags=["auth"])

    @router.get("/health")
    def health() -> dict:
        return {"ok": True, "version": __version__}

    @router.get("/auth/me")
    def auth_me(request: Request) -> dict:
        ok, _, _ = auth.inspect_request(request)
        return {"auth_required": auth.auth_required, "authenticated": ok}

    @router.post("/auth/login")
    def auth_login(body: LoginRequest, request: Request, response: Response) -> dict:
        if not auth.auth_required:
            return {"auth_required": False, "authenticated": True}
        if not auth.verify_access_token(body.token):
            raise ApiError(401, "INVALID_TOKEN", "Invalid access token.")
        sid = auth.create_session()
        is_https = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=sid,
            path="/",
            httponly=True,
            samesite="lax",
            secure=is_https,
        )
        return {"auth_required": True, "authenticated": True}

    @router.post("/auth/logout")
    def auth_logout(_body: EmptyBody, request: Request, response: Response) -> dict:
        auth_header = request.headers.get("authorization")
        sid = request.cookies.get(SESSION_COOKIE_NAME)
        # P2-01: respect explicit Authorization precedence; only revoke cookie session when cookie is active auth path
        if auth.auth_required and auth_header is None and sid:
            auth.check_csrf_for_cookie(request)
            auth.revoke_session(sid)
        is_https = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
        if auth_header is None:
            response.set_cookie(
                key=SESSION_COOKIE_NAME,
                value="",
                path="/",
                max_age=0,
                httponly=True,
                samesite="lax",
                secure=is_https,
            )
        if not auth.auth_required:
            return {"auth_required": False, "authenticated": True}
        return {"auth_required": True, "authenticated": False}

    return router
