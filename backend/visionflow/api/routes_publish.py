from __future__ import annotations

import sqlite3
import uuid
from typing import Any, Callable

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse

from visionflow.api.auth import AuthManager, create_auth_dependency
from visionflow.api.schemas import (
    DouyinDraftCopyRequest,
    DouyinImportSessionRequest,
    DouyinLoginSessionCreateRequest,
    DouyinPublishRequest,
    PublishReconcileRequest,
)
from visionflow.config import AppConfig
from visionflow.db.database import new_id
from visionflow.db.repositories import Repository
from visionflow.errors import ApiError
from visionflow.jobs.state_machine import canonical_payload_sha256
from visionflow.media.thumbnails import safe_resolve_under
from visionflow.providers.gemini import GeminiClient
from visionflow.providers.video_api import OpenAICompatVideoProvider
from visionflow.publishing.copywriter import draft_douyin_copy, normalize_hashtags
from visionflow.publishing.douyin.runtime import validate_artifact_png
from visionflow.publishing.manager import (
    PublishManager,
    parse_and_normalize_schedule_at,
    validate_schedule_window,
)
from visionflow.publishing.models import (
    project_publish_account_public,
    project_publish_job_public,
    safe_publish_error_text,
    safe_stage_text,
)
from visionflow.publishing.provenance import verify_publishable_release


def build_publish_router(
    config: AppConfig,
    repo: Repository,
    auth: AuthManager,
    gemini: GeminiClient,
    video_provider: OpenAICompatVideoProvider,
    publish_manager: PublishManager,
    *,
    publish_event: Callable[[str, dict[str, Any]], None] | None = None,
) -> APIRouter:
    auth_dep = Depends(create_auth_dependency(auth))
    router = APIRouter(tags=["publish"], dependencies=[auth_dep])

    def _require_auth_configured_dep() -> None:
        publish_manager.require_auth_configured()

    def _require_exec_no_runtime_dep() -> None:
        publish_manager.require_execution_ready(require_runtime=False)

    def _require_exec_runtime_dep() -> None:
        publish_manager.require_execution_ready(require_runtime=True)

    auth_cfg_dep = Depends(_require_auth_configured_dep)
    exec_no_rt_dep = Depends(_require_exec_no_runtime_dep)
    exec_rt_dep = Depends(_require_exec_runtime_dep)

    def _emit(event: str, payload: dict[str, Any]) -> None:
        if config.auth_required and publish_event is not None:
            publish_event(event, payload)

    @router.get("/api/publish/capabilities")
    def get_capabilities() -> dict[str, Any]:
        return publish_manager.capabilities()

    @router.get("/api/publish/accounts", dependencies=[auth_cfg_dep])
    def list_accounts() -> dict[str, Any]:
        rows = repo.list_publish_accounts_raw(platform="douyin")
        return {"items": [project_publish_account_public(r) for r in rows]}

    @router.delete("/api/publish/accounts/{account_id}", dependencies=[auth_cfg_dep])
    def delete_account(account_id: str) -> dict[str, Any]:
        return publish_manager.delete_account(account_id)

    @router.post("/api/publish/accounts/{account_id}/verify", dependencies=[exec_rt_dep])
    def verify_account(account_id: str) -> dict[str, Any]:
        return publish_manager.verify_account(account_id)

    @router.post("/api/publish/douyin/login-sessions", status_code=201, dependencies=[exec_rt_dep])
    def create_login_session(body: DouyinLoginSessionCreateRequest) -> dict[str, Any]:
        return publish_manager.start_login_session(label=body.label, account_id=body.account_id)

    @router.post("/api/publish/douyin/import-session", dependencies=[exec_rt_dep])
    def import_douyin_session(body: DouyinImportSessionRequest) -> dict[str, Any]:
        return publish_manager.import_douyin_session(
            raw_session=body.raw_session,
            label=body.label,
            account_id=body.account_id,
        )

    @router.get("/api/publish/douyin/login-sessions/{session_id}", dependencies=[auth_cfg_dep])
    def get_login_session(session_id: str) -> dict[str, Any]:
        return publish_manager.get_login_session(session_id)

    @router.get("/api/publish/douyin/login-sessions/{session_id}/qr", dependencies=[auth_cfg_dep])
    def get_login_qr(session_id: str) -> FileResponse:
        qr_path = publish_manager.get_login_qr_path(session_id)
        return FileResponse(
            qr_path,
            media_type="image/png",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate", "X-Content-Type-Options": "nosniff"},
        )

    @router.post("/api/publish/douyin/login-sessions/{session_id}/cancel", dependencies=[auth_cfg_dep])
    def cancel_login_session(session_id: str) -> dict[str, Any]:
        return publish_manager.cancel_login_session(session_id)

    @router.post("/api/jobs/{job_id}/publish/douyin/draft-copy", dependencies=[exec_no_rt_dep])
    def draft_copy(job_id: str, body: DouyinDraftCopyRequest) -> dict[str, Any]:
        with repo.db.read() as conn:
            job_row = repo.get_job_raw(job_id, conn=conn)
            if job_row is None:
                raise ApiError(404, "JOB_NOT_FOUND", "Job not found.")
            verify_publishable_release(conn, config.data_dir, job_row, expected_media_revision=body.media_revision)
        return draft_douyin_copy(job_row, gemini, video_provider)

    @router.post("/api/jobs/{job_id}/publish/douyin", status_code=202, dependencies=[exec_rt_dep])
    def create_douyin_publish(job_id: str, body: DouyinPublishRequest) -> dict[str, Any]:
        # 1. Auth + CSRF (via router dep) + Feature/Auth/Runtime guard
        publish_manager.require_execution_ready(require_runtime=True)

        # 2. Deterministic (clock-independent) normalization BEFORE hashing & idempotency lookup!
        title_clean = body.title.strip()
        if not title_clean or len(title_clean) > 30:
            raise ApiError(422, "VALIDATION_ERROR", "Title must be between 1 and 30 characters.")
        desc_clean = body.description.strip()
        if len(desc_clean) > 300:
            raise ApiError(422, "VALIDATION_ERROR", "Description must be at most 300 characters.")
        if len(body.hashtags) > 5:
            raise ApiError(422, "VALIDATION_ERROR", "At most 5 hashtags are allowed.")
        tags_clean = normalize_hashtags(body.hashtags)
        for raw_tag in body.hashtags:
            stripped = raw_tag.strip().lstrip("#").strip()
            if not stripped or len(stripped) > 20:
                raise ApiError(422, "VALIDATION_ERROR", "Each hashtag must be between 1 and 20 characters.")

        schedule_utc: str | None = None
        if body.mode == "scheduled":
            if not body.schedule_at:
                raise ApiError(422, "INVALID_SCHEDULE_TIME", safe_publish_error_text("INVALID_SCHEDULE_TIME") or "Schedule time required.")
            schedule_utc = parse_and_normalize_schedule_at(body.schedule_at)
        else:
            if body.schedule_at is not None:
                raise ApiError(422, "VALIDATION_ERROR", "schedule_at must be null unless mode is 'scheduled'.")

        canonical_path = f"/api/jobs/{job_id}/publish/douyin"
        normalized_for_hash = {
            "media_revision": int(body.media_revision),
            "account_id": body.account_id,
            "mode": body.mode,
            "schedule_at": schedule_utc,
            "framing": body.framing,
            "title": title_clean,
            "description": desc_clean,
            "hashtags": tags_clean,
        }
        payload_digest = canonical_payload_sha256(normalized_for_hash)

        created_row: dict[str, Any] | None = None
        accepted_response: dict[str, Any] | None = None
        replay_enqueue_id: str | None = None

        with repo.db.transaction() as conn:
            # 3a. R2-P1-02: Idempotency lookup FIRST — BEFORE moving-clock schedule check & mutable state checks!
            existing = repo.get_idempotency(body.request_id, conn=conn)
            if existing is not None:
                if (
                    existing["method"] != "POST"
                    or existing["canonical_path"] != canonical_path
                    or existing["payload_sha256"] != payload_digest
                ):
                    raise ApiError(409, "IDEMPOTENCY_CONFLICT", "request_id already used with a different publish payload.")
                resp_cached = existing["response"]
                cand_pid = resp_cached.get("publish_job_id") if isinstance(resp_cached, dict) else None
                if isinstance(cand_pid, str) and cand_pid:
                    existing_pub = repo.get_publish_job_raw(cand_pid, conn=conn)
                    if (
                        existing_pub is not None
                        and existing_pub["status"] == "queued"
                        and existing_pub.get("worker_owner") == publish_manager.owner_id
                    ):
                        replay_enqueue_id = cand_pid
                accepted_response = resp_cached
            else:
                # 3b. Moving-clock schedule window check (fresh admissions ONLY!)
                if body.mode == "scheduled" and schedule_utc is not None:
                    validate_schedule_window(schedule_utc, code="INVALID_SCHEDULE_TIME")

                # 3c. R2-P1-05: Check unresolved business-level duplicate key BEFORE mutable account readiness!
                if repo.has_unresolved_publish_job(body.account_id, job_id, body.media_revision, conn=conn):
                    raise ApiError(
                        409,
                        "PUBLISH_CONFLICT_UNRESOLVED",
                        safe_publish_error_text("PUBLISH_CONFLICT_UNRESOLVED") or "Unresolved publish exists.",
                    )

                # 3d. Mutable release provenance & project archive checks
                job_row = repo.get_job_raw(job_id, conn=conn)
                if job_row is None:
                    raise ApiError(404, "JOB_NOT_FOUND", "Job not found.")
                prj = conn.execute("SELECT id, status FROM projects WHERE id = ?", (job_row["project_id"],)).fetchone()
                if prj is None:
                    raise ApiError(404, "PROJECT_NOT_FOUND", "Project not found.")
                if prj["status"] == "archived":
                    raise ApiError(409, "PROJECT_ARCHIVED", "Archived projects cannot publish releases.")

                verified = verify_publishable_release(conn, config.data_dir, job_row, expected_media_revision=body.media_revision)

                # 3e. Account existence, readiness & credential file checks
                acc = repo.get_publish_account_raw(body.account_id, conn=conn)
                if acc is None:
                    raise ApiError(404, "ACCOUNT_NOT_FOUND", safe_publish_error_text("ACCOUNT_NOT_FOUND") or "Account not found.")
                if acc["status"] != "ready":
                    raise ApiError(409, "ACCOUNT_NOT_READY", safe_publish_error_text("ACCOUNT_NOT_READY") or "Account not ready.")
                try:
                    storage_abs = safe_resolve_under(config.data_dir, str(acc["storage_rel_path"]))
                except Exception as exc:
                    raise ApiError(409, "ACCOUNT_NOT_READY", safe_publish_error_text("ACCOUNT_NOT_READY") or "Account not ready.") from exc
                if not storage_abs.is_file():
                    raise ApiError(409, "ACCOUNT_NOT_READY", safe_publish_error_text("ACCOUNT_NOT_READY") or "Account not ready.")

                # 3f. Atomic insert publish_jobs (with owner stamped for lease-aware recovery!) + idempotency_keys
                pub_id = new_id("pub")
                try:
                    created_row = repo.insert_publish_job(
                        {
                            "id": pub_id,
                            "platform": "douyin",
                            "project_id": str(job_row["project_id"]),
                            "source_job_id": job_id,
                            "source_media_revision": int(body.media_revision),
                            "source_asset_id": verified["asset_id"],
                            "source_asset_sha256": verified["sha256"],
                            "account_id": str(acc["id"]),
                            "account_label": str(acc["label"]),
                            "expected_platform_uid": str(acc["platform_uid"]),
                            "mode": body.mode,
                            "schedule_at": schedule_utc,
                            "framing": body.framing,
                            "title": title_clean,
                            "description": desc_clean,
                            "hashtags": tags_clean,
                            "status": "queued",
                            "progress": 0,
                            "stage_code": "QUEUED",
                            "stage_text": safe_stage_text("QUEUED"),
                            "dispatch_id": str(uuid.uuid4()),
                            "worker_owner": publish_manager.owner_id,
                        },
                        conn=conn,
                    )
                except sqlite3.IntegrityError as exc:
                    raise ApiError(
                        409,
                        "PUBLISH_CONFLICT_UNRESOLVED",
                        safe_publish_error_text("PUBLISH_CONFLICT_UNRESOLVED") or "Unresolved publish exists.",
                    ) from exc

                dto = project_publish_job_public(created_row)
                accepted_response = {
                    "ok": True,
                    "job_ids": [pub_id],
                    "publish_job_id": pub_id,
                    "publish_job": dto,
                }
                repo.save_idempotency(
                    request_id=body.request_id,
                    method="POST",
                    canonical_path=canonical_path,
                    payload_sha256=payload_digest,
                    job_ids=[pub_id],
                    response=accepted_response,
                    conn=conn,
                )

        assert accepted_response is not None
        if created_row is not None:
            _emit("publish.updated", {"publish_job": accepted_response["publish_job"]})
            publish_manager.enqueue_publish(created_row["id"])
        elif replay_enqueue_id is not None:
            publish_manager.enqueue_publish(replay_enqueue_id)
        return accepted_response

    @router.get("/api/publish/jobs", dependencies=[auth_cfg_dep])
    def list_publish_jobs(
        project_id: str | None = Query(default=None),
        source_job_id: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> dict[str, Any]:
        rows = repo.list_publish_jobs_raw(project_id=project_id, source_job_id=source_job_id, limit=limit)
        return {"items": [project_publish_job_public(r) for r in rows]}

    @router.get("/api/publish/jobs/{publish_id}", dependencies=[auth_cfg_dep])
    def get_publish_job(publish_id: str) -> dict[str, Any]:
        row = repo.get_publish_job_raw(publish_id)
        if row is None:
            raise ApiError(404, "PUBLISH_JOB_NOT_FOUND", safe_publish_error_text("PUBLISH_JOB_NOT_FOUND") or "Not found.")
        return project_publish_job_public(row)

    @router.get("/api/publish/jobs/{publish_id}/screenshot", dependencies=[auth_cfg_dep])
    def get_publish_screenshot(publish_id: str) -> FileResponse:
        row = repo.get_publish_job_raw(publish_id)
        if row is None or not str(row.get("screenshot_rel_path") or "").strip():
            raise ApiError(404, "PUBLISH_JOB_NOT_FOUND", "Diagnostic screenshot is not available.")
        try:
            abs_p = safe_resolve_under(config.data_dir, str(row["screenshot_rel_path"]))
            pub_root = safe_resolve_under(config.data_dir, f"projects/{row['project_id']}/publishes/{publish_id}")
            validated = validate_artifact_png(abs_p, pub_root)
        except Exception as exc:
            raise ApiError(404, "PUBLISH_JOB_NOT_FOUND", "Diagnostic screenshot is not available.") from exc
        return FileResponse(
            validated,
            media_type="image/png",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate", "X-Content-Type-Options": "nosniff"},
        )

    @router.post("/api/publish/jobs/{publish_id}/cancel", dependencies=[auth_cfg_dep])
    def cancel_publish_job(publish_id: str) -> dict[str, Any]:
        return publish_manager.cancel_publish(publish_id)

    @router.post("/api/publish/jobs/{publish_id}/reconcile", dependencies=[auth_cfg_dep])
    def reconcile_publish_job(publish_id: str, body: PublishReconcileRequest) -> dict[str, Any]:
        return publish_manager.reconcile_publish(publish_id, body.resolution, note=body.note)

    return router
