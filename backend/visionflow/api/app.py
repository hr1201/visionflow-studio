from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from visionflow.api.auth import AuthManager
from visionflow.api.routes_assets import build_assets_router
from visionflow.api.routes_auth import build_auth_router
from visionflow.api.routes_cinema import build_cinema_router
from visionflow.api.routes_dubbing import build_dubbing_router
from visionflow.api.routes_events import build_events_router
from visionflow.api.routes_jobs import build_jobs_router
from visionflow.api.routes_media import build_media_router
from visionflow.api.routes_projects import build_projects_router
from visionflow.api.routes_publish import build_publish_router
from visionflow.api.routes_settings import build_provider_status, build_settings_router
from visionflow.config import AppConfig, SecretsStore, load_config
from visionflow.db.database import Database, utc_now_iso
from visionflow.db.repositories import Repository
from visionflow.dubbing.upload import CHUNK_SIZE_BYTES, ChunkedUploadManager
from visionflow.errors import ApiError, register_exception_handlers
from visionflow.jobs.events import EventBus
from visionflow.jobs.state_machine import project_job_public
from visionflow.jobs.worker import JobWorker
from visionflow.media.thumbnails import MAX_INPUT_IMAGE_BYTES, safe_resolve_under
from visionflow.providers.gemini import GeminiClient
from visionflow.providers.tts import EdgeTTSProvider
from visionflow.providers.video_api import OpenAICompatVideoProvider
from visionflow.publishing.manager import PublishManager
from visionflow.publishing.models import project_publish_account_public, project_publish_job_public

APP_VERSION = "1.0.0"

_MAX_CHUNK_BODY_BYTES = CHUNK_SIZE_BYTES + 262_144
_MAX_IMAGE_BODY_BYTES = int(MAX_INPUT_IMAGE_BYTES * 1.45) + 262_144


class IngressBodyLimitMiddleware:
    """P1-08: ASGI-level streaming ingress byte cap enforced BEFORE FastAPI parses/spools multipart uploads."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    def _limit_for_path(self, path: str, method: str) -> int | None:
        if method not in ("POST", "PUT", "PATCH"):
            return None
        if path.endswith("/dubbing/upload-chunk"):
            return _MAX_CHUNK_BODY_BYTES
        if path == "/api/assets" or path.endswith("/assets"):
            return _MAX_IMAGE_BODY_BYTES
        return None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = self._limit_for_path(scope.get("path", ""), scope.get("method", ""))
        if limit is None:
            await self.app(scope, receive, send)
            return

        # Fast-path check on Content-Length when declared
        for k, v in scope.get("headers") or []:
            if k.lower() == b"content-length":
                try:
                    if int(v.decode("ascii")) > limit:
                        resp = JSONResponse(
                            status_code=413,
                            content={"ok": False, "code": "PAYLOAD_TOO_LARGE", "error": "Request body exceeds upload size limit.", "details": {}},
                        )
                        await resp(scope, receive, send)
                        return
                except ValueError:
                    pass

        received = 0
        exceeded = False
        response_started = False
        sent_413 = False

        class _PayloadTooLarge(Exception):
            pass

        async def _send_413() -> None:
            nonlocal sent_413
            if sent_413:
                return
            sent_413 = True
            resp = JSONResponse(
                status_code=413,
                content={
                    "ok": False,
                    "code": "PAYLOAD_TOO_LARGE",
                    "error": "Request body exceeds upload size limit.",
                    "details": {},
                },
            )
            await resp(scope, receive, send)

        async def _bounded_receive() -> Message:
            nonlocal received, exceeded
            msg = await receive()
            if msg.get("type") == "http.request":
                body = msg.get("body") or b""
                received += len(body)
                if received > limit:
                    exceeded = True
                    raise _PayloadTooLarge()
            return msg

        async def _guarded_send(message: Message) -> None:
            nonlocal response_started
            if exceeded:
                # P1-08: Intercept FastAPI's swallowed-exception 400 and return authoritative 413 JSON!
                if not response_started:
                    response_started = True
                    await _send_413()
                return
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, _bounded_receive, _guarded_send)
        except _PayloadTooLarge:
            pass
        if exceeded and not sent_413 and not response_started:
            await _send_413()


def create_app(
    config: AppConfig | None = None,
    *,
    start_worker: bool = True,
    sse_heartbeat_sec: float = 15.0,
) -> FastAPI:
    cfg = config or load_config()
    cfg.ensure_dirs()

    db = Database(cfg.db_path, data_dir=cfg.data_dir)
    db.initialize()
    repo = Repository(db, data_dir=cfg.data_dir)
    secrets = SecretsStore(cfg)
    event_bus = EventBus()
    auth = AuthManager(cfg, repo, on_session_revoked=event_bus.revoke_session)
    gemini = GeminiClient(secrets)
    video_provider = OpenAICompatVideoProvider(secrets)
    tts_provider = EdgeTTSProvider(secrets)
    worker = JobWorker(
        cfg,
        repo,
        event_bus,
        gemini,
        video_provider,
        tts_provider,
        enabled=start_worker,
    )
    # Contract §5.5 #13: converge stale active jobs to failed on startup; NEVER silently auto-POST.
    worker.converge_orphaned_jobs(startup=True)

    publish_manager = PublishManager(
        cfg,
        repo,
        event_bus,
        owner_id=worker.owner_id,
        enabled=start_worker,
        lease_ttl_sec=worker.lease_ttl_sec,
    )
    publish_manager.converge_orphaned_publishes_and_gc(startup=True)

    uploader = ChunkedUploadManager(
        cfg,
        repo,
        on_job_enqueued=worker.enqueue,
        publish_event=event_bus.publish,
    )

    def _build_snapshot() -> dict[str, Any]:
        snap: dict[str, Any] = {
            "projects": repo.list_projects(status="all"),
            "jobs": [project_job_public(r) for r in repo.list_jobs_raw()],
            "assets": repo.list_assets(scope="all"),
            "provider_status": build_provider_status(gemini, video_provider),
            "publish_capabilities": publish_manager.capabilities(),
            "server_time": utc_now_iso(),
        }
        # R2-P0-01: Suppress sensitive publishing accounts & jobs from SSE snapshot unless auth is configured!
        if cfg.auth_required:
            snap["publish_accounts"] = [
                project_publish_account_public(r) for r in repo.list_publish_accounts_raw(platform="douyin")
            ]
            snap["publish_jobs"] = [
                project_publish_job_public(r) for r in repo.list_publish_jobs_for_snapshot(terminal_limit=100)
            ]
        return snap

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            event_bus.close_all()
            publish_manager.shutdown()
            worker.shutdown()

    app = FastAPI(title="VisionFlow Studio", version=APP_VERSION, lifespan=_lifespan)
    app.add_middleware(IngressBodyLimitMiddleware)
    register_exception_handlers(app)

    # Expose state for diagnostics & tests
    app.state.config = cfg
    app.state.db = db
    app.state.repo = repo
    app.state.secrets = secrets
    app.state.event_bus = event_bus
    app.state.auth = auth
    app.state.gemini = gemini
    app.state.video_provider = video_provider
    app.state.tts_provider = tts_provider
    app.state.worker = worker
    app.state.publish_manager = publish_manager
    app.state.build_snapshot = _build_snapshot

    # P2-10: single authoritative /api/health endpoint lives in build_auth_router
    app.include_router(build_auth_router(auth))
    app.include_router(build_projects_router(cfg, repo, auth, publish_event=event_bus.publish))
    app.include_router(build_assets_router(cfg, repo, auth, publish_event=event_bus.publish))
    app.include_router(build_media_router(cfg, repo, auth))
    app.include_router(
        build_settings_router(
            secrets,
            gemini,
            video_provider,
            auth,
            on_status_change=lambda st: event_bus.publish("provider.status", {"provider_status": st}),
        )
    )
    app.include_router(
        build_cinema_router(
            cfg,
            repo,
            auth,
            gemini,
            video_provider,
            on_job_enqueued=worker.enqueue,
            publish_event=event_bus.publish,
        )
    )
    app.include_router(
        build_dubbing_router(
            cfg,
            repo,
            auth,
            uploader,
            on_job_enqueued=worker.enqueue,
            publish_event=event_bus.publish,
        )
    )
    app.include_router(build_jobs_router(repo, auth, publish_event=event_bus.publish))
    app.include_router(
        build_publish_router(
            cfg,
            repo,
            auth,
            gemini,
            video_provider,
            publish_manager,
            publish_event=event_bus.publish,
        )
    )
    app.include_router(
        build_events_router(auth, event_bus, _build_snapshot, heartbeat_sec=sse_heartbeat_sec)
    )

    @app.api_route("/api/{rest:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    def api_not_found(rest: str) -> None:
        raise ApiError(404, "BAD_REQUEST", f"Unknown API endpoint: /api/{rest}")

    # Serve compiled React SPA when web/dist is present
    web_dist = cfg.web_dist_dir
    if web_dist is not None and (web_dist / "index.html").is_file():
        dist_root = web_dist.resolve()
        index_html = dist_root / "index.html"

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str) -> FileResponse:
            clean = full_path.lstrip("/")
            if clean:
                try:
                    candidate = safe_resolve_under(dist_root, clean)
                    if candidate.is_file():
                        return FileResponse(candidate)
                except (ValueError, ApiError):
                    pass
            return FileResponse(index_html)

    return app
