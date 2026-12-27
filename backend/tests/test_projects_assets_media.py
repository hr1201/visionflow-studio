from __future__ import annotations

import base64
import subprocess
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient


def _make_png_bytes(tmp_path: Path, color: str = "#22d3ee", size: str = "64x64") -> bytes:
    out = tmp_path / f"sample_{color.strip('#')}_{size}.png"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", f"color=c={color}:s={size}:d=0.04", "-frames:v", "1", str(out)],
        check=True,
        capture_output=True,
    )
    return out.read_bytes()


def _build_test_app(tmp_path: Path, access_token: str = ""):
    from visionflow.api.auth import AuthManager
    from visionflow.api.routes_assets import build_assets_router
    from visionflow.api.routes_auth import build_auth_router
    from visionflow.api.routes_media import build_media_router
    from visionflow.api.routes_projects import build_projects_router
    from visionflow.config import AppConfig
    from visionflow.db.database import Database
    from visionflow.db.repositories import Repository
    from visionflow.errors import register_exception_handlers

    cfg = AppConfig(data_dir=tmp_path, access_token=access_token)
    cfg.ensure_dirs()
    db = Database(cfg.db_path)
    db.initialize()
    repo = Repository(db)
    auth = AuthManager(cfg, repo)

    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(build_auth_router(auth))
    app.include_router(build_projects_router(cfg, repo, auth))
    app.include_router(build_assets_router(cfg, repo, auth))
    app.include_router(build_media_router(cfg, repo, auth))
    return app, cfg, repo


def test_projects_crud_duplicate_archive_and_busy_guard(tmp_path: Path) -> None:
    app, _cfg, repo = _build_test_app(tmp_path)
    client = TestClient(app)

    r1 = client.post(
        "/api/projects",
        json={
            "type": "cinema",
            "title": "Neon Harbor",
            "description": "Noir sci-fi",
            "default_settings": {"aspect_ratio": "21:9", "locale": "en-US"},
        },
    )
    assert r1.status_code == 201
    p1 = r1.json()
    assert p1["id"].startswith("prj_")
    assert p1["counts"] == {"total_jobs": 0, "running_jobs": 0, "done_jobs": 0, "failed_jobs": 0}
    assert p1["default_settings"]["aspect_ratio"] == "21:9"
    assert p1["default_settings"]["locale"] == "en-US"

    # Empty patch rejected with 422
    assert client.patch(f"/api/projects/{p1['id']}", json={}).status_code == 422

    # Partial nested default_settings merge preserves untouched keys
    r_patch = client.patch(
        f"/api/projects/{p1['id']}",
        json={"default_settings": {"style_bible": "35mm anamorphic"}},
    )
    assert r_patch.status_code == 200
    assert r_patch.json()["default_settings"]["aspect_ratio"] == "21:9"
    assert r_patch.json()["default_settings"]["style_bible"] == "35mm anamorphic"

    # Duplicate copies type, description & defaults into a fresh active project
    r_dup = client.post(f"/api/projects/{p1['id']}/duplicate", json={"title": "Neon Harbor Copy"})
    assert r_dup.status_code == 201
    p2 = r_dup.json()
    assert p2["id"] != p1["id"]
    assert p2["default_settings"]["style_bible"] == "35mm anamorphic"

    # Search & filter
    assert len(client.get("/api/projects", params={"q": "copy"}).json()["items"]) == 1
    assert len(client.get("/api/projects", params={"type": "screen_dub"}).json()["items"]) == 0

    # Seed running job -> archive & delete MUST return 409 JOB_BUSY with {job_ids}
    with repo.db.transaction() as conn:
        repo.insert_job(
            {
                "id": "job_running_01",
                "project_id": p1["id"],
                "title": "Active Shoot",
                "operation": "new_film",
                "cinema_mode": "native_extend",
                "status": "videoing",
                "steps": [],
                "spec": {},
                "dispatch_id": "disp_1",
            },
            conn,
        )
    r_arch_busy = client.patch(f"/api/projects/{p1['id']}", json={"status": "archived"})
    assert r_arch_busy.status_code == 409
    assert r_arch_busy.json()["code"] == "JOB_BUSY"
    assert r_arch_busy.json()["details"]["job_ids"] == ["job_running_01"]

    r_del_busy = client.delete(f"/api/projects/{p1['id']}")
    assert r_del_busy.status_code == 409
    assert r_del_busy.json()["code"] == "JOB_BUSY"

    # Deleting idle duplicate project succeeds
    assert client.delete(f"/api/projects/{p2['id']}").status_code == 200
    assert client.get(f"/api/projects/{p2['id']}").status_code == 404


def test_dual_layer_assets_promote_reference_guard_and_range_media(tmp_path: Path) -> None:
    app, _cfg, _repo = _build_test_app(tmp_path)
    client = TestClient(app)
    png_bytes = _make_png_bytes(tmp_path)

    p1 = client.post("/api/projects", json={"type": "cinema", "title": "Hero Film"}).json()

    # Upload project asset via JSON base64 (no data URL prefix!)
    r_bad_b64 = client.post(
        f"/api/projects/{p1['id']}/assets",
        json={"name": "Bad", "role": "character", "image_base64": "data:image/png;base64," + base64.b64encode(png_bytes).decode()},
    )
    assert r_bad_b64.status_code == 422
    assert r_bad_b64.json()["code"] == "INVALID_IMAGE"

    r_proj_asset = client.post(
        f"/api/projects/{p1['id']}/assets",
        json={"name": "Lin Shen", "role": "character", "image_base64": base64.b64encode(png_bytes).decode()},
    )
    assert r_proj_asset.status_code == 201
    a1 = r_proj_asset.json()
    assert a1["id"].startswith("ref_")
    assert a1["scope"] == "project"
    assert a1["project_id"] == p1["id"]
    assert a1["role"] == "character"
    assert a1["kind"] == "character_ref"
    assert a1["duration_sec"] is None

    # Upload global asset via multipart
    r_glob_asset = client.post(
        "/api/assets",
        data={"name": "Old Bookstore", "role": "scene"},
        files={"file": ("scene.png", png_bytes, "image/png")},
    )
    assert r_glob_asset.status_code == 201
    g1 = r_glob_asset.json()
    assert g1["scope"] == "global"
    assert g1["project_id"] is None

    # Scope filtering
    assert [x["id"] for x in client.get("/api/assets").json()["items"]] == [g1["id"]]
    assert len(client.get("/api/assets", params={"scope": "all"}).json()["items"]) == 2

    # Set a1 as project cover -> Review Focus #3: DELETE MUST return 409 ASSET_IN_USE with references!
    assert client.patch(f"/api/projects/{p1['id']}", json={"cover_asset_id": a1["id"]}).status_code == 200
    r_in_use = client.delete(f"/api/assets/{a1['id']}")
    assert r_in_use.status_code == 409
    assert r_in_use.json()["code"] == "ASSET_IN_USE"
    refs = r_in_use.json()["details"]["references"]
    assert len(refs) == 1
    assert refs[0]["project_id"] == p1["id"]
    assert refs[0]["is_cover"] is True

    # Promote a1 to global -> keeps ID and cover reference!
    r_prom = client.post(f"/api/assets/{a1['id']}/promote", json={})
    assert r_prom.status_code == 200
    assert r_prom.json()["id"] == a1["id"]
    assert r_prom.json()["scope"] == "global"
    assert r_prom.json()["usage_count"] == 1

    # Clear cover -> delete succeeds
    assert client.patch(f"/api/projects/{p1['id']}", json={"cover_asset_id": None}).status_code == 200
    assert client.delete(f"/api/assets/{a1['id']}").status_code == 200
    assert client.get(f"/api/media/{a1['id']}").status_code == 404

    # HTTP 200, 206 Range, suffix Range, 400 malformed Range, 416 unsatisfiable Range on g1
    m_full = client.get(f"/api/media/{g1['id']}")
    assert m_full.status_code == 200
    assert m_full.headers["accept-ranges"] == "bytes"
    assert m_full.headers["x-content-type-options"] == "nosniff"
    total_len = len(m_full.content)
    assert total_len > 32

    m_part = client.get(f"/api/media/{g1['id']}", headers={"Range": "bytes=0-15"})
    assert m_part.status_code == 206
    assert m_part.headers["content-range"] == f"bytes 0-15/{total_len}"
    assert len(m_part.content) == 16
    assert m_part.content == m_full.content[:16]

    m_suf = client.get(f"/api/media/{g1['id']}", headers={"Range": "bytes=-10"})
    assert m_suf.status_code == 206
    assert m_suf.content == m_full.content[-10:]

    assert client.get(f"/api/media/{g1['id']}", headers={"Range": "bytes=0-1, 2-3"}).status_code == 400
    m_oob = client.get(f"/api/media/{g1['id']}", headers={"Range": f"bytes={total_len + 100}-"})
    assert m_oob.status_code == 416
    assert m_oob.headers["content-range"] == f"bytes */{total_len}"
