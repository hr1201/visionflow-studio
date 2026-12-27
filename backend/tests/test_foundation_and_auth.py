from __future__ import annotations

import sqlite3
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict


class StrictPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str


def test_sqlite_wal_schema_and_repository_roundtrip(tmp_path: Path) -> None:
    from visionflow.db.database import Database
    from visionflow.db.repositories import Repository

    db = Database(tmp_path / "studio.db")
    db.initialize()

    with sqlite3.connect(tmp_path / "studio.db") as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0].lower()
        assert mode == "wal"

    repo = Repository(db)
    proj = repo.create_project(
        project_type="cinema",
        title="Midnight Bookstore",
        description="Rainy night reunion",
        default_settings={"aspect_ratio": "21:9", "locale": "zh-CN"},
    )
    assert proj["id"].startswith("prj_")
    assert proj["status"] == "active"
    assert proj["default_settings"]["aspect_ratio"] == "21:9"
    assert proj["default_settings"]["voice"] == "zh-CN-XiaoxiaoNeural"

    fetched = repo.get_project(proj["id"])
    assert fetched is not None
    assert fetched["title"] == "Midnight Bookstore"
    assert repo.list_projects(status="active")[0]["id"] == proj["id"]


def test_auth_bypass_when_access_token_unset(tmp_path: Path) -> None:
    from visionflow.api.auth import AuthManager, create_auth_dependency
    from visionflow.api.routes_auth import build_auth_router
    from visionflow.config import AppConfig
    from visionflow.db.database import Database
    from visionflow.db.repositories import Repository
    from visionflow.errors import register_exception_handlers

    cfg = AppConfig(data_dir=tmp_path, access_token="")
    db = Database(cfg.db_path)
    db.initialize()
    repo = Repository(db)
    auth = AuthManager(cfg, repo)

    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(build_auth_router(auth))

    @app.get("/api/protected", dependencies=[Depends(create_auth_dependency(auth))])
    def protected() -> dict:
        return {"ok": True}

    client = TestClient(app)
    me = client.get("/api/auth/me")
    assert me.status_code == 200
    assert me.json() == {"auth_required": False, "authenticated": True}

    login = client.post("/api/auth/login", json={"token": "anything"})
    assert login.status_code == 200
    assert login.json() == {"auth_required": False, "authenticated": True}
    assert "vf_session=" not in login.headers.get("set-cookie", "")

    assert client.get("/api/protected").status_code == 200


def test_auth_cookie_bearer_csrf_and_validation_envelope(tmp_path: Path) -> None:
    from visionflow.api.auth import AuthManager, create_auth_dependency
    from visionflow.api.routes_auth import build_auth_router
    from visionflow.config import AppConfig
    from visionflow.db.database import Database
    from visionflow.db.repositories import Repository
    from visionflow.errors import register_exception_handlers

    cfg = AppConfig(data_dir=tmp_path, access_token="super-secret-token")
    db = Database(cfg.db_path)
    db.initialize()
    repo = Repository(db)
    auth = AuthManager(cfg, repo)

    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(build_auth_router(auth))

    @app.post("/api/protected-write", dependencies=[Depends(create_auth_dependency(auth))])
    def protected_write(body: StrictPayload) -> dict:
        return {"ok": True, "name": body.name}

    client = TestClient(app, base_url="http://testserver")

    # Unauthenticated /api/auth/me still returns 200 with actual state
    me0 = client.get("/api/auth/me")
    assert me0.status_code == 200
    assert me0.json() == {"auth_required": True, "authenticated": False}

    # Protected route without credentials -> 401 AUTH_REQUIRED
    r_unauth = client.post("/api/protected-write", json={"name": "a"})
    assert r_unauth.status_code == 401
    assert r_unauth.json()["ok"] is False
    assert r_unauth.json()["code"] == "AUTH_REQUIRED"
    assert r_unauth.json()["details"] == {}

    # Bad login -> 401 INVALID_TOKEN
    r_bad = client.post("/api/auth/login", json={"token": "wrong"})
    assert r_bad.status_code == 401
    assert r_bad.json()["code"] == "INVALID_TOKEN"

    # Valid login -> HttpOnly SameSite=Lax opaque cookie distinct from VF_ACCESS_TOKEN
    r_ok = client.post("/api/auth/login", json={"token": "super-secret-token"})
    assert r_ok.status_code == 200
    assert r_ok.json() == {"auth_required": True, "authenticated": True}
    set_cookie = r_ok.headers.get("set-cookie", "")
    assert "HttpOnly" in set_cookie
    assert "SameSite=lax" in set_cookie or "SameSite=Lax" in set_cookie
    assert "super-secret-token" not in set_cookie

    # Review Focus #1: Cookie-authed write with foreign Origin -> 403 FORBIDDEN
    r_csrf = client.post(
        "/api/protected-write",
        json={"name": "evil"},
        headers={"Origin": "https://evil.example"},
    )
    assert r_csrf.status_code == 403
    assert r_csrf.json()["code"] == "FORBIDDEN"

    # Same-origin cookie-authed write succeeds
    r_same = client.post(
        "/api/protected-write",
        json={"name": "good"},
        headers={"Origin": "http://testserver"},
    )
    assert r_same.status_code == 200
    assert r_same.json() == {"ok": True, "name": "good"}

    # Explicit invalid Bearer NEVER falls through to valid cookie
    r_bad_bearer = client.post(
        "/api/protected-write",
        json={"name": "x"},
        headers={"Authorization": "Bearer invalid-token"},
    )
    assert r_bad_bearer.status_code == 401
    assert r_bad_bearer.json()["code"] == "INVALID_TOKEN"

    # Unknown extra field -> standard 422 VALIDATION_ERROR envelope with issues list
    r_extra = client.post(
        "/api/protected-write",
        json={"name": "good", "unexpected": 1},
        headers={"Authorization": "Bearer super-secret-token"},
    )
    assert r_extra.status_code == 422
    body_422 = r_extra.json()
    assert body_422["ok"] is False
    assert body_422["code"] == "VALIDATION_ERROR"
    assert isinstance(body_422["details"].get("issues"), list)
    assert any("unexpected" in iss["field"] for iss in body_422["details"]["issues"])

    # Logout revokes session & clears cookie
    r_out = client.post("/api/auth/logout", json={}, headers={"Origin": "http://testserver"})
    assert r_out.status_code == 200
    assert r_out.json() == {"auth_required": True, "authenticated": False}
    r_after = client.post("/api/protected-write", json={"name": "after"})
    assert r_after.status_code == 401
