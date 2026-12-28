from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone
from typing import Callable
from urllib.parse import urlsplit

from fastapi import Request

from visionflow.config import AppConfig, url_origin
from visionflow.db.repositories import Repository
from visionflow.errors import ApiError

SESSION_COOKIE_NAME = "vf_session"
SAFE_HTTP_METHODS = {"GET", "HEAD", "OPTIONS"}
SESSION_TTL_HOURS = 24


class AuthManager:
    def __init__(
        self,
        config: AppConfig,
        repo: Repository,
        on_session_revoked: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config
        self.repo = repo
        self._on_session_revoked = on_session_revoked

    def set_revocation_callback(self, cb: Callable[[str], None]) -> None:
        self._on_session_revoked = cb

    @property
    def auth_required(self) -> bool:
        return self.config.auth_required

    def verify_access_token(self, presented: str) -> bool:
        expected = self.config.access_token.strip()
        if not expected:
            return True
        return hmac.compare_digest(presented.encode("utf-8"), expected.encode("utf-8"))

    def token_fingerprint(self) -> str:
        expected = self.config.access_token.strip()
        return hashlib.sha256(expected.encode("utf-8")).hexdigest() if expected else ""

    def create_session(self) -> str:
        sid = secrets.token_urlsafe(32)
        exp = datetime.now(timezone.utc) + timedelta(hours=SESSION_TTL_HOURS)
        expires_at = exp.strftime("%Y-%m-%dT%H:%M:%S.") + f"{exp.microsecond // 1000:03d}Z"
        self.repo.create_session(
            sid,
            expires_at=expires_at,
            token_fingerprint=self.token_fingerprint(),
        )
        return sid

    def is_session_valid(self, session_id: str | None) -> bool:
        if not session_id:
            return False
        return self.repo.is_session_valid(session_id, expected_token_fingerprint=self.token_fingerprint())

    def revoke_session(self, session_id: str | None) -> None:
        if not session_id:
            return
        self.repo.revoke_session(session_id)
        if self._on_session_revoked is not None:
            self._on_session_revoked(session_id)

    def inspect_request(self, request: Request) -> tuple[bool, str | None, str | None]:
        """Returns (authenticated, auth_method ['bearer'|'cookie'|'bypass'|None], session_id)."""
        if not self.auth_required:
            return True, "bypass", None

        auth_header = request.headers.get("authorization")
        if auth_header is not None:
            # Explicit Authorization header ALWAYS takes precedence (never falls through to cookie!)
            parts = auth_header.strip().split(" ", 1)
            if len(parts) == 2 and parts[0].lower() == "bearer" and self.verify_access_token(parts[1].strip()):
                return True, "bearer", None
            return False, "invalid_bearer", None

        sid = request.cookies.get(SESSION_COOKIE_NAME)
        if sid and self.is_session_valid(sid):
            return True, "cookie", sid
        if sid:
            return False, "invalid_cookie", None
        return False, None, None

    def check_csrf_for_cookie(self, request: Request) -> None:
        if request.method.upper() in SAFE_HTTP_METHODS:
            return
        origin = request.headers.get("origin")
        if not origin or not origin.strip():
            raise ApiError(403, "FORBIDDEN", "Same-origin Origin header is required for cookie-authenticated requests.")
        try:
            norm_origin = url_origin(origin.strip())
        except ValueError as exc:
            raise ApiError(403, "FORBIDDEN", "Cross-origin request rejected.") from exc
        if not norm_origin:
            raise ApiError(403, "FORBIDDEN", "Cross-origin request rejected.")
        allowed = {url_origin(f"{request.url.scheme}://{request.url.netloc}")}
        if self.config.public_base_url:
            pub_orig = url_origin(self.config.public_base_url)
            if pub_orig:
                allowed.add(pub_orig)
        if norm_origin not in allowed:
            raise ApiError(403, "FORBIDDEN", "Cross-origin state-changing request rejected.")

    def require_request_auth(self, request: Request) -> str | None:
        """Validates request auth & CSRF; returns active cookie session_id if cookie-authenticated."""
        ok, method, sid = self.inspect_request(request)
        if not ok:
            if method in ("invalid_bearer", "invalid_cookie"):
                raise ApiError(401, "INVALID_TOKEN", "Invalid authentication credentials.")
            raise ApiError(401, "AUTH_REQUIRED", "Authentication required.")
        if method == "cookie":
            self.check_csrf_for_cookie(request)
        return sid


def create_auth_dependency(auth: AuthManager) -> Callable[[Request], str | None]:
    def _dep(request: Request) -> str | None:
        return auth.require_request_auth(request)

    return _dep
