from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient


def _build_settings_app(tmp_path: Path, env_gemini_keys: list[str] | None = None):
    from visionflow.api.auth import AuthManager
    from visionflow.api.routes_settings import build_settings_router
    from visionflow.config import AppConfig, SecretsStore
    from visionflow.db.database import Database
    from visionflow.db.repositories import Repository
    from visionflow.errors import register_exception_handlers
    from visionflow.providers.gemini import GeminiClient
    from visionflow.providers.video_api import OpenAICompatVideoProvider

    cfg = AppConfig(
        data_dir=tmp_path,
        env_gemini_keys=env_gemini_keys or [],
        env_video_api_base="http://127.0.0.1:18610",
        env_video_api_key="video-secret-key",
    )
    cfg.ensure_dirs()
    db = Database(cfg.db_path)
    db.initialize()
    repo = Repository(db)
    auth = AuthManager(cfg, repo)
    secrets = SecretsStore(cfg)
    gemini = GeminiClient(secrets)
    video_provider = OpenAICompatVideoProvider(secrets)

    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(build_settings_router(secrets, gemini, video_provider, auth))
    return app, secrets, gemini, video_provider


def test_settings_mask_guard_env_suppression_and_llm_isolation(tmp_path: Path) -> None:
    app, secrets, _gemini, video_provider = _build_settings_app(tmp_path, env_gemini_keys=["AQ.envkey1234567890"])
    client = TestClient(app)

    # Initial GET shows masked secrets and Cache-Control: no-store
    r0 = client.get("/api/settings")
    assert r0.status_code == 200
    assert "no-store" in r0.headers.get("cache-control", "")
    d0 = r0.json()
    assert d0["gemini"]["keys_masked"] == ["********"]
    assert d0["video"]["api_key_masked"] == "********"
    assert d0["llm"]["api_base"] is None
    assert d0["provider_status"]["llm"]["uses_video_credentials"] is True

    # Review Focus #2: Sending "********" mask placeholder back MUST return 422 INVALID_SETTINGS!
    r_mask = client.put("/api/settings", json={"gemini": {"keys": ["********"]}})
    assert r_mask.status_code == 422
    assert r_mask.json()["code"] == "INVALID_SETTINGS"

    r_mask_v = client.put("/api/settings", json={"video": {"api_key": "********"}})
    assert r_mask_v.status_code == 422
    assert r_mask_v.json()["code"] == "INVALID_SETTINGS"

    # Partial PUT omitting keys preserves existing secrets
    r_p = client.put("/api/settings", json={"gemini": {"model": "gemini-3.5-flash-lite"}})
    assert r_p.status_code == 200
    assert r_p.json()["gemini"]["model"] == "gemini-3.5-flash-lite"
    assert r_p.json()["gemini"]["keys_masked"] == ["********"]

    # Review Focus #2: clear-gemini suppresses env-var fallback until replaced!
    r_clr = client.post("/api/settings/clear-gemini", json={})
    assert r_clr.status_code == 200
    assert r_clr.json()["gemini"]["keys_masked"] == []
    assert secrets.get_effective()["gemini"]["keys"] == []

    # Independent LLM base NEVER inherits video_api_key implicitly!
    r_llm = client.put("/api/settings", json={"llm": {"api_base": "https://llm.example.com", "model": "gpt-4o-mini"}})
    assert r_llm.status_code == 200
    assert r_llm.json()["llm"]["api_base"] == "https://llm.example.com"
    assert r_llm.json()["llm"]["api_key_masked"] is None
    assert r_llm.json()["provider_status"]["llm"]["uses_video_credentials"] is False
    eff_llm_base, eff_llm_key, _mdl = video_provider.resolve_llm_endpoint()
    assert eff_llm_base == "https://llm.example.com"
    assert eff_llm_key is None

    # Setting llm.api_base: null re-enables Video credential reuse
    r_reset = client.put("/api/settings", json={"llm": {"api_base": None}})
    assert r_reset.status_code == 200
    eff_base2, eff_key2, _ = video_provider.resolve_llm_endpoint()
    assert eff_base2 == "http://127.0.0.1:18610"
    assert eff_key2 == "video-secret-key"


def test_gemini_multi_key_cascade_thought_filter_and_video_cooldown_fallback(tmp_path: Path) -> None:
    app, _secrets, gemini, video_provider = _build_settings_app(tmp_path, env_gemini_keys=["AIzaKey1111111111", "AIzaKey2222222222"])
    client = TestClient(app)

    calls: list[str] = []

    def fake_post(url: str, **kwargs):
        calls.append(url)
        assert "AIzaKey" not in url  # P2-09: key must travel in x-goog-api-key header, never URL
        api_key = (kwargs.get("headers") or {}).get("x-goog-api-key")
        if api_key == "AIzaKey1111111111":
            return MagicMock(status_code=429, text="quota exceeded", json=lambda: {"error": {"message": "rate limit"}})
        assert api_key == "AIzaKey2222222222"
        return MagicMock(
            status_code=200,
            json=lambda: {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"thought": True, "text": "internal chain of thought"},
                                {"text": '{"ok": true, "title": "Clean JSON"}'},
                            ]
                        }
                    }
                ]
            },
        )

    with patch("requests.post", side_effect=fake_post):
        parsed, used_model = gemini.call_json(
            contents=[{"role": "user", "parts": [{"text": "hello"}]}],
            requested_model="gemini-3.5-flash",
        )
    assert parsed == {"ok": True, "title": "Clean JSON"}
    assert used_model == "gemini-3.5-flash"
    assert len(calls) == 2

    # Non-Muse2API endpoint (/admin/accounts -> 404): test-video-provider succeeds with pool_supported=False and ZERO video POSTs!
    video_posts: list[str] = []

    def fake_get(url: str, **kwargs):
        if "/v1/models" in url:
            return MagicMock(status_code=200, json=lambda: {"data": [{"id": "muse-video-2.0"}]})
        return MagicMock(status_code=404, text="not found")

    with patch("requests.get", side_effect=fake_get), \
         patch("requests.post", side_effect=lambda u, **kw: (video_posts.append(u), MagicMock(status_code=200))[1]):
        r_test = client.post("/api/settings/test-video-provider", json={})
    assert r_test.status_code == 200
    body = r_test.json()
    assert body["ok"] is True
    assert body["provider"] == "video"
    assert body["provider_status"]["video"]["pool_supported"] is False
    assert len(video_posts) == 0

    # Local cooldown activates on HTTP 503 even when /admin/accounts is unsupported
    video_provider.record_rate_limit()
    st = video_provider.probe_status(network=False)
    assert st["status"] == "cooldown"
    assert st["cooldown_remaining_sec"] > 0
