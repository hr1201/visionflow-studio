from __future__ import annotations

import uuid
from typing import Any, Callable

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.responses import JSONResponse

from visionflow.api.auth import AuthManager, create_auth_dependency
from visionflow.api.schemas import DubRenderRequest, DubReviewRequest
from visionflow.config import AppConfig
from visionflow.db.repositories import Repository
from visionflow.dubbing.upload import CHUNK_SIZE_BYTES, ChunkedUploadManager
from visionflow.dubbing.vision_analyzer import (
    dub_plan_matches_source_probe,
    is_stored_dub_plan_valid,
    validate_dub_plan,
)
from visionflow.errors import ApiError
from visionflow.jobs.state_machine import canonical_payload_sha256, make_step, project_job_public
from visionflow.media.ffmpeg import probe_av_streams
from visionflow.media.thumbnails import file_sha256, safe_resolve_under


def build_dubbing_router(
    config: AppConfig,
    repo: Repository,
    auth: AuthManager,
    uploader: ChunkedUploadManager,
    *,
    on_job_enqueued: Callable[[str], None] | None = None,
    publish_event: Callable[[str, dict[str, Any]], None] | None = None,
) -> APIRouter:
    auth_dep = Depends(create_auth_dependency(auth))
    router = APIRouter(tags=["dubbing"], dependencies=[auth_dep])

    def _emit(event: str, payload: dict[str, Any]) -> None:
        if publish_event is not None:
            publish_event(event, payload)

    @router.post("/api/projects/{project_id}/dubbing/upload-chunk")
    async def upload_chunk(
        project_id: str,
        upload_id: str = Form(...),
        request_id: str = Form(...),
        chunk_index: int = Form(...),
        total_chunks: int = Form(...),
        total_size: int = Form(...),
        filename: str = Form(...),
        chunk: UploadFile = File(...),
        context: str | None = Form(default=None),
        voice: str | None = Form(default=None),
        locale: str | None = Form(default=None),
        show_hud: str | None = Form(default=None),
    ) -> JSONResponse:
        # P1-08: bounded chunk read (cap at CHUNK_SIZE_BYTES + 1) with guaranteed UploadFile cleanup
        buf = bytearray()
        try:
            while True:
                piece = await chunk.read(65536)
                if not piece:
                    break
                if len(buf) + len(piece) > CHUNK_SIZE_BYTES + 1:
                    raise ApiError(413, "PAYLOAD_TOO_LARGE", "Chunk exceeds maximum allowed size.")
                buf.extend(piece)
        finally:
            await chunk.close()
        status_code, body = uploader.handle_chunk(
            project_id=project_id,
            upload_id=upload_id,
            request_id=request_id,
            chunk_index=chunk_index,
            total_chunks=total_chunks,
            total_size=total_size,
            filename=filename,
            chunk_bytes=bytes(buf),
            context=context,
            voice=voice,
            locale=locale,
            show_hud_raw=show_hud,
        )
        return JSONResponse(status_code=status_code, content=body)

    @router.put("/api/jobs/{job_id}/dub-review")
    def save_dub_review(job_id: str, body: DubReviewRequest) -> dict[str, Any]:
        with repo.db.transaction() as conn:
            job = repo.get_job_raw(job_id, conn)
            if job is None:
                raise ApiError(404, "JOB_NOT_FOUND", "Job not found.")
            if job["operation"] != "screen_dub":
                raise ApiError(409, "REVIEW_NOT_ALLOWED", "Only screen_dub jobs support dub review.")
            if job["status"] not in ("awaiting_review", "done") or job.get("dub_plan") is None:
                raise ApiError(409, "REVIEW_NOT_ALLOWED", "Job is not in a reviewable state.")

            cur_rev = int(job["state_revision"])
            if body.expected_state_revision != cur_rev:
                raise ApiError(
                    409,
                    "STATE_REVISION_MISMATCH",
                    "Job state revision has changed.",
                    {"current_state_revision": cur_rev, "current_resume_mode": None},
                )

            old_plan = job["dub_plan"]
            spec_d = job.get("spec") if isinstance(job.get("spec"), dict) else {}
            spec_src_aid = str(spec_d.get("source_asset_id") or "").strip()
            srow = repo.get_asset_row(spec_src_aid, conn) if spec_src_aid else None
            src_disk = safe_resolve_under(config.data_dir, str(srow["rel_path"])) if srow is not None else None
            if (
                srow is None
                or src_disk is None
                or srow["project_id"] != job["project_id"]
                or srow["kind"] != "source_video"
                or not src_disk.is_file()
            ):
                raise ApiError(409, "REVIEW_NOT_ALLOWED", "Source screen recording is missing or invalid; reanalyze is required.")

            # P0-R9-05..P1-R16-02: Preserve dub_plan on transient FFprobe failure (503 MEDIA_PROBE_FAILED);
            # quarantine ONLY on confirmed structural, identity, probe, FPS, or digest mismatch!
            fresh_probe = probe_av_streams(src_disk)
            if fresh_probe.get("probe_error"):
                raise ApiError(
                    503,
                    "MEDIA_PROBE_FAILED",
                    "Temporary media probe error while verifying source recording; please retry.",
                )
            quarantined_job: dict[str, Any] | None = None
            quarantined_proj: dict[str, Any] | None = None
            if (
                not isinstance(old_plan, dict)
                or str(old_plan.get("source_asset_id") or "").strip() != spec_src_aid
                or not is_stored_dub_plan_valid(old_plan)
                or not dub_plan_matches_source_probe(
                    old_plan,
                    fresh_probe,
                    source_path=src_disk,
                    expected_asset_sha256=srow["sha256"],
                    use_cache=False,
                )
            ):
                quarantined_job = repo.update_job_fields(
                    job_id,
                    {
                        "status": "failed",
                        "active_node": None,
                        "stage_code": "FAILED",
                        "stage_params": {"error_code": "PRIVACY_SCAN_FAILED", "reel": None},
                        "stage_text": "Privacy scan failed across all configured vision providers; configure a vision provider and reanalyze.",
                        "dub_plan": None,
                        "error_code": "PRIVACY_SCAN_FAILED",
                        "error_message": "Privacy scan failed across all configured vision providers; configure a vision provider and reanalyze.",
                        "failed_stage": "review",
                        "failed_reel": None,
                    },
                    conn=conn,
                )
                prow_q = conn.execute("SELECT * FROM projects WHERE id = ?", (job["project_id"],)).fetchone()
                quarantined_proj = repo._project_from_row(conn, prow_q) if prow_q else None

            if quarantined_job is None:
                live_src_sha = file_sha256(src_disk)
                new_plan = {
                    "source_asset_id": spec_src_aid,
                    "source_url": f"/api/media/{spec_src_aid}",
                    "source_sha256": live_src_sha,
                    "source_duration_sec": old_plan["source_duration_sec"],
                    "source_width": old_plan["source_width"],
                    "source_height": old_plan["source_height"],
                    "source_fps": float(old_plan["source_fps"]),
                    "context": body.context,
                    "voice": body.voice,
                    "locale": body.locale,
                    "show_hud": body.show_hud,
                    "privacy_items": [p.model_dump() for p in body.privacy_items],
                    "cuts": [c.model_dump() for c in body.cuts],
                    "steps": [s.model_dump() for s in body.steps],
                }
                validate_dub_plan(new_plan, float(old_plan["source_duration_sec"]))

                steps = [
                    make_step("upload", status="done", progress=100, detail_code="SOURCE_UPLOADED"),
                    make_step("analyze", status="done", progress=100, detail_code="DONE"),
                    make_step(
                        "review",
                        status="running",
                        progress=50,
                        detail_code="REVIEW_REQUIRED",
                        detail_params={"privacy_count": len(new_plan["privacy_items"]), "step_count": len(new_plan["steps"])},
                    ),
                    make_step("audio", status="pending", progress=0, detail_code="PENDING"),
                    make_step("render", status="pending", progress=0, detail_code="PENDING"),
                ]

                # Returning a `done` job to `awaiting_review` preserves its previously published output_asset_id & media_revision!
                updated = repo.update_job_fields(
                    job_id,
                    {
                        "status": "awaiting_review",
                        "active_node": "review",
                        "progress": 50,
                        "stage_code": "AWAITING_REVIEW",
                        "stage_params": {"privacy_count": len(new_plan["privacy_items"]), "step_count": len(new_plan["steps"])},
                        "stage_text": "Dubbing plan updated; ready to render.",
                        "steps": steps,
                        "dub_plan": new_plan,
                        "error_code": None,
                        "error_message": None,
                        "failed_stage": None,
                        "failed_reel": None,
                    },
                    conn=conn,
                )
                assert updated is not None
                proj_row = conn.execute("SELECT * FROM projects WHERE id = ?", (job["project_id"],)).fetchone()
                proj_dto = repo._project_from_row(conn, proj_row) if proj_row else None

        if quarantined_job is not None:
            _emit("job.updated", {"job": project_job_public(quarantined_job)})
            if quarantined_proj is not None:
                _emit("project.updated", {"project": quarantined_proj})
            raise ApiError(
                409,
                "PRIVACY_SCAN_FAILED",
                "Stored dubbing plan failed source or privacy validation; reanalyze is required.",
            )

        dto = project_job_public(updated)
        _emit("job.updated", {"job": dto})
        if proj_dto is not None:
            _emit("project.updated", {"project": proj_dto})
        return dto

    @router.post("/api/jobs/{job_id}/dub-render", status_code=202)
    def start_dub_render(job_id: str, body: DubRenderRequest) -> dict[str, Any]:
        canonical_path = f"/api/jobs/{job_id}/dub-render"
        payload_digest = canonical_payload_sha256({"expected_state_revision": body.expected_state_revision})

        with repo.db.transaction() as conn:
            # Contract §5.5: Replay lookup precedes mutable revision & resource-state checks!
            existing = repo.get_idempotency(body.request_id, conn)
            if existing is not None:
                if (
                    existing["method"] != "POST"
                    or existing["canonical_path"] != canonical_path
                    or existing["payload_sha256"] != payload_digest
                ):
                    raise ApiError(409, "IDEMPOTENCY_CONFLICT", "request_id already used with a different payload.")
                return existing["response"]

            job = repo.get_job_raw(job_id, conn)
            if job is None:
                raise ApiError(404, "JOB_NOT_FOUND", "Job not found.")
            # P2-06: reject dub-render admission on archived projects atomically
            prj_row = conn.execute("SELECT status FROM projects WHERE id = ?", (job["project_id"],)).fetchone()
            if prj_row is not None and prj_row["status"] == "archived":
                raise ApiError(409, "PROJECT_ARCHIVED", "Archived projects cannot start new renders.")
            if job["operation"] != "screen_dub" or job["status"] != "awaiting_review" or job.get("dub_plan") is None:
                raise ApiError(409, "RENDER_NOT_ALLOWED", "Job must be in awaiting_review with a saved dub_plan.")

            cur_rev = int(job["state_revision"])
            if body.expected_state_revision != cur_rev:
                raise ApiError(
                    409,
                    "STATE_REVISION_MISMATCH",
                    "Job state revision has changed.",
                    {"current_state_revision": cur_rev, "current_resume_mode": None},
                )

            # P0-R9-05, P1-R9-02 & P0-R12-03: Enforce source recording identity, live probed metadata, ownership, kind & strict plan validity!
            spec_d = job.get("spec") if isinstance(job.get("spec"), dict) else {}
            spec_src_aid = str(spec_d.get("source_asset_id") or "").strip()
            srow = repo.get_asset_row(spec_src_aid, conn) if spec_src_aid else None
            src_disk = safe_resolve_under(config.data_dir, str(srow["rel_path"])) if srow is not None else None
            cur_plan = job["dub_plan"]
            if (
                srow is None
                or src_disk is None
                or srow["project_id"] != job["project_id"]
                or srow["kind"] != "source_video"
                or not src_disk.is_file()
                or not isinstance(cur_plan, dict)
                or str(cur_plan.get("source_asset_id") or "").strip() != spec_src_aid
            ):
                raise ApiError(409, "RENDER_NOT_ALLOWED", "Stored dubbing plan source does not match job source recording; reanalyze is required.")

            fresh_probe = probe_av_streams(src_disk)
            if fresh_probe.get("probe_error"):
                raise ApiError(
                    503,
                    "MEDIA_PROBE_FAILED",
                    "Temporary media probe error while verifying source recording; please retry.",
                )
            quarantined_job: dict[str, Any] | None = None
            quarantined_proj: dict[str, Any] | None = None
            if not dub_plan_matches_source_probe(
                cur_plan,
                fresh_probe,
                source_path=src_disk,
                expected_asset_sha256=srow["sha256"],
                use_cache=False,
            ):
                quarantined_job = repo.update_job_fields(
                    job_id,
                    {
                        "status": "failed",
                        "active_node": None,
                        "stage_code": "FAILED",
                        "stage_params": {"error_code": "PRIVACY_SCAN_FAILED", "reel": None},
                        "stage_text": "Privacy scan failed across all configured vision providers; configure a vision provider and reanalyze.",
                        "dub_plan": None,
                        "error_code": "PRIVACY_SCAN_FAILED",
                        "error_message": "Privacy scan failed across all configured vision providers; configure a vision provider and reanalyze.",
                        "failed_stage": "review",
                        "failed_reel": None,
                    },
                    conn=conn,
                )
                prow_q = conn.execute("SELECT * FROM projects WHERE id = ?", (job["project_id"],)).fetchone()
                quarantined_proj = repo._project_from_row(conn, prow_q) if prow_q else None
            if quarantined_job is None:
                # Validate frozen plan against live probed source duration before admitting render
                validate_dub_plan(cur_plan, float(fresh_probe.get("raw_duration") or fresh_probe["duration"]))

                spec = dict(job["spec"])
                spec["dub_phase"] = "render"
                steps = [
                    make_step("upload", status="done", progress=100, detail_code="SOURCE_UPLOADED"),
                    make_step("analyze", status="done", progress=100, detail_code="DONE"),
                    make_step("review", status="done", progress=100, detail_code="DONE"),
                    make_step("audio", status="pending", progress=0, detail_code="PENDING"),
                    make_step("render", status="pending", progress=0, detail_code="PENDING"),
                ]
                updated = repo.update_job_fields(
                    job_id,
                    {
                        "status": "queued",
                        "active_node": "audio",
                        "progress": 55,
                        "stage_code": "QUEUED",
                        "stage_params": {},
                        "stage_text": "Queued for privacy redaction and narration render.",
                        "steps": steps,
                        "spec": spec,
                        "dispatch_id": str(uuid.uuid4()),
                        "dispatch_claimed_at": None,
                        "selected_resume_mode": None,
                        "error_code": None,
                        "error_message": None,
                        "failed_stage": None,
                        "failed_reel": None,
                    },
                    conn=conn,
                )
                assert updated is not None
                accepted = {"ok": True, "job_ids": [job_id]}
                repo.save_idempotency(
                    request_id=body.request_id,
                    method="POST",
                    canonical_path=canonical_path,
                    payload_sha256=payload_digest,
                    job_ids=[job_id],
                    response=accepted,
                    conn=conn,
                )
                proj_row = conn.execute("SELECT * FROM projects WHERE id = ?", (job["project_id"],)).fetchone()
                proj_dto = repo._project_from_row(conn, proj_row) if proj_row else None

        if quarantined_job is not None:
            _emit("job.updated", {"job": project_job_public(quarantined_job)})
            if quarantined_proj is not None:
                _emit("project.updated", {"project": quarantined_proj})
            raise ApiError(
                409,
                "PRIVACY_SCAN_FAILED",
                "Reviewed source metadata does not match the live source recording; reanalyze is required.",
            )

        _emit("job.updated", {"job": project_job_public(updated)})
        if proj_dto is not None:
            _emit("project.updated", {"project": proj_dto})
        if on_job_enqueued is not None:
            on_job_enqueued(job_id)
        return accepted

    return router
