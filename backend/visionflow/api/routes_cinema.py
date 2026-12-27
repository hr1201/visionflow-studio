from __future__ import annotations

import uuid
from typing import Any, Callable, Literal

from fastapi import APIRouter, Depends, Query

from visionflow.api.auth import AuthManager, create_auth_dependency
from visionflow.api.schemas import (
    PreviewRequest,
    ResumeRequest,
    SequelRequest,
    ShootDirectRequest,
    ShootRequest,
    StoryboardPatchRequest,
)
from visionflow.cinema.native_runner import (
    POST_GEN_EMPTY_SHOT_BLOCKED_CODES,
    PROTECTED_JOB_ERROR_CODES,
    classify_cinema_billing_evidence,
    evaluate_authorized_generation_budget,
)
from visionflow.cinema.planner import generate_cinema_blueprint
from visionflow.cinema.sequel import isolate_parent_media
from visionflow.cinema.spec import parse_batch_scripts, plan_reel_durations, validate_blueprint
from visionflow.config import AppConfig
from visionflow.db.database import new_id, utc_now_iso
from visionflow.db.repositories import Repository
from visionflow.dubbing.vision_analyzer import is_stored_dub_plan_valid
from visionflow.errors import ApiError
from visionflow.jobs.state_machine import canonical_payload_sha256, default_cinema_steps, project_job_public
from visionflow.media.thumbnails import safe_resolve_under
from visionflow.providers.gemini import GeminiClient
from visionflow.providers.video_api import OpenAICompatVideoProvider


def _validate_asset_ref(
    repo: Repository,
    project_id: str,
    asset_id: str | None,
    expected_role: str,
    conn: Any,
    *,
    data_dir: Any = None,
) -> None:
    if asset_id is None:
        return
    row = repo.get_asset_row(asset_id, conn)
    if row is None:
        raise ApiError(422, "INVALID_ASSET_REFERENCE", f"Referenced {expected_role} asset does not exist.")
    if row["project_id"] is not None and row["project_id"] != project_id:
        raise ApiError(422, "INVALID_ASSET_REFERENCE", f"Referenced {expected_role} asset belongs to another project.")
    if row["role"] != expected_role:
        raise ApiError(422, "INVALID_ASSET_REFERENCE", f"Asset {asset_id} does not match role '{expected_role}'.")
    if data_dir is not None:
        try:
            if not safe_resolve_under(data_dir, row["rel_path"]).is_file():
                raise ApiError(422, "INVALID_ASSET_REFERENCE", f"Referenced {expected_role} asset file is missing on disk.")
        except ApiError:
            raise
        except Exception as exc:
            raise ApiError(422, "INVALID_ASSET_REFERENCE", f"Referenced {expected_role} asset path is invalid.") from exc


def build_cinema_router(
    config: AppConfig,
    repo: Repository,
    auth: AuthManager,
    gemini: GeminiClient,
    video_provider: OpenAICompatVideoProvider,
    *,
    on_job_enqueued: Callable[[str], None] | None = None,
    publish_event: Callable[[str, dict[str, Any]], None] | None = None,
) -> APIRouter:
    auth_dep = Depends(create_auth_dependency(auth))
    router = APIRouter(tags=["cinema"], dependencies=[auth_dep])

    def _emit(event: str, payload: dict[str, Any]) -> None:
        if publish_event is not None:
            publish_event(event, payload)

    @router.post("/api/projects/{project_id}/cinema/preview")
    def preview_storyboard(project_id: str, body: PreviewRequest) -> dict[str, Any]:
        settings = body.settings.model_dump()
        with repo.db.read() as conn:
            prj = conn.execute("SELECT id, type, status FROM projects WHERE id = ?", (project_id,)).fetchone()
            if prj is None:
                raise ApiError(404, "PROJECT_NOT_FOUND", "Project not found.")
            if prj["type"] != "cinema":
                raise ApiError(409, "PROJECT_TYPE_MISMATCH", "Project is not a cinema project.")
            if prj["status"] == "archived":
                raise ApiError(409, "PROJECT_ARCHIVED", "Archived projects cannot create storyboard previews.")
            _validate_asset_ref(repo, project_id, settings.get("character_asset_id"), "character", conn, data_dir=config.data_dir)
            _validate_asset_ref(repo, project_id, settings.get("scene_asset_id"), "scene", conn, data_dir=config.data_dir)

        reel_plan = plan_reel_durations(int(settings["duration_sec"]), cinema_mode=settings["cinema_mode"])
        blueprint, writer_used, is_fallback, writer_note = generate_cinema_blueprint(
            settings,
            gemini,
            video_provider,
            reel_plan_override=reel_plan,
        )
        sb = repo.create_storyboard(
            project_id=project_id,
            writer_used=writer_used,
            is_fallback=is_fallback,
            writer_note=writer_note,
            effective_aspect_ratio=settings["aspect_ratio"],
            reel_plan=reel_plan,
            settings=settings,
            blueprint=blueprint,
        )
        return {**sb, "storyboard_id": sb["id"]}

    @router.get("/api/projects/{project_id}/storyboards")
    def list_storyboards(
        project_id: str,
        status: Literal["draft", "approved", "superseded"] | None = Query(default=None),
    ) -> dict[str, Any]:
        if repo.get_project(project_id) is None:
            raise ApiError(404, "PROJECT_NOT_FOUND", "Project not found.")
        return {"items": repo.list_storyboards(project_id, status=status)}

    @router.get("/api/storyboards/{storyboard_id}")
    def get_storyboard(storyboard_id: str) -> dict[str, Any]:
        sb = repo.get_storyboard(storyboard_id)
        if sb is None:
            raise ApiError(404, "STORYBOARD_NOT_FOUND", "Storyboard not found.")
        return sb

    @router.patch("/api/storyboards/{storyboard_id}")
    def patch_storyboard(storyboard_id: str, body: StoryboardPatchRequest) -> dict[str, Any]:
        import json

        bp_dict = body.blueprint.model_dump()
        with repo.db.transaction() as conn:
            sb = repo.get_storyboard(storyboard_id, conn)
            if sb is None:
                raise ApiError(404, "STORYBOARD_NOT_FOUND", "Storyboard not found.")
            if sb["status"] != "draft":
                raise ApiError(409, "STORYBOARD_LOCKED", "Approved or superseded storyboards are immutable.")
            if body.expected_revision != sb["revision"]:
                raise ApiError(
                    409,
                    "STORYBOARD_REVISION_MISMATCH",
                    "Storyboard revision has changed.",
                    {"current_storyboard_revision": sb["revision"]},
                )
            validate_blueprint(bp_dict, sb["settings"], sb["reel_plan"])
            new_rev = sb["revision"] + 1
            now = utc_now_iso()
            conn.execute(
                "UPDATE storyboards SET revision = ?, blueprint_json = ?, updated_at = ? WHERE id = ?",
                (new_rev, json.dumps(bp_dict, ensure_ascii=False, separators=(",", ":")), now, storyboard_id),
            )
            updated = repo.get_storyboard(storyboard_id, conn)
            assert updated is not None
            return updated

    @router.post("/api/projects/{project_id}/cinema/shoot", status_code=202)
    def shoot_cinema(project_id: str, body: ShootRequest) -> dict[str, Any]:
        canonical_path = f"/api/projects/{project_id}/cinema/shoot"
        raw_dump = body.model_dump()
        req_id = raw_dump.pop("request_id")
        payload_digest = canonical_payload_sha256(raw_dump)

        created_jobs: list[dict[str, Any]] = []
        proj_dto: dict[str, Any] | None = None

        with repo.db.transaction() as conn:
            # Contract §5.5 #5: Replay lookup precedes mutable checks!
            existing = repo.get_idempotency(req_id, conn)
            if existing is not None:
                if (
                    existing["method"] != "POST"
                    or existing["canonical_path"] != canonical_path
                    or existing["payload_sha256"] != payload_digest
                ):
                    raise ApiError(409, "IDEMPOTENCY_CONFLICT", "request_id already used with a different shoot payload.")
                return existing["response"]

            prj = conn.execute("SELECT id, type, status FROM projects WHERE id = ?", (project_id,)).fetchone()
            if prj is None:
                raise ApiError(404, "PROJECT_NOT_FOUND", "Project not found.")
            if prj["type"] != "cinema":
                raise ApiError(409, "PROJECT_TYPE_MISMATCH", "Project is not a cinema project.")
            if prj["status"] == "archived":
                raise ApiError(409, "PROJECT_ARCHIVED", "Archived projects cannot accept new productions.")

            if isinstance(body, ShootDirectRequest):
                base_settings = body.settings.model_dump()
                _validate_asset_ref(repo, project_id, base_settings.get("character_asset_id"), "character", conn, data_dir=config.data_dir)
                _validate_asset_ref(repo, project_id, base_settings.get("scene_asset_id"), "scene", conn, data_dir=config.data_dir)
                segments = parse_batch_scripts(base_settings["script"], body.batch)
                if not segments:
                    raise ApiError(422, "VALIDATION_ERROR", "Batch script produced zero non-empty film segments.")

                for idx, seg in enumerate(segments, 1):
                    seg_settings = {**base_settings, "script": seg}
                    title = (base_settings["title"].strip() or seg[:36])
                    if len(segments) > 1:
                        title = f"{title} #{idx}"[:120]
                    seg_settings["title"] = title
                    job_id = new_id("job")
                    row = repo.insert_job(
                        {
                            "id": job_id,
                            "project_id": project_id,
                            "title": title,
                            "operation": "new_film",
                            "cinema_mode": seg_settings["cinema_mode"],
                            "storyboard_id": None,
                            "status": "queued",
                            "active_node": "plan",
                            "progress": 0,
                            "stage_code": "QUEUED",
                            "stage_params": {},
                            "stage_text": "Queued for cinema production.",
                            "steps": default_cinema_steps(seg_settings["cinema_mode"], approved_blueprint=False),
                            "spec": {"settings": seg_settings},
                            "shots": [],
                            "dispatch_id": str(uuid.uuid4()),
                            "target_duration": float(seg_settings["duration_sec"]),
                        },
                        conn,
                    )
                    created_jobs.append(row)
            else:
                sb = repo.get_storyboard(body.storyboard_id, conn)
                if sb is None or sb["project_id"] != project_id:
                    raise ApiError(404, "STORYBOARD_NOT_FOUND", "Storyboard not found in this project.")
                if sb["status"] != "draft":
                    raise ApiError(409, "STORYBOARD_LOCKED", "Storyboard is already approved or superseded.")
                approved_dict = body.approved_blueprint.model_dump()
                if sb["revision"] != body.expected_revision or approved_dict != sb["blueprint"]:
                    raise ApiError(409, "STORYBOARD_MISMATCH", "Approved blueprint or revision does not match persisted storyboard.")

                settings = sb["settings"]
                if settings.get("cinema_mode") == "storyboard_i2v" and (settings.get("character_asset_id") or settings.get("scene_asset_id")):
                    raise ApiError(422, "INVALID_ASSET_REFERENCE", "Reference images are only supported in native_extend cinema mode.")
                _validate_asset_ref(repo, project_id, settings.get("character_asset_id"), "character", conn, data_dir=config.data_dir)
                _validate_asset_ref(repo, project_id, settings.get("scene_asset_id"), "scene", conn, data_dir=config.data_dir)

                conn.execute(
                    "UPDATE storyboards SET status = 'approved', updated_at = ? WHERE id = ?",
                    (utc_now_iso(), sb["id"]),
                )
                job_id = new_id("job")
                row = repo.insert_job(
                    {
                        "id": job_id,
                        "project_id": project_id,
                        "title": approved_dict["title"][:120],
                        "operation": "new_film",
                        "cinema_mode": settings["cinema_mode"],
                        "storyboard_id": sb["id"],
                        "status": "queued",
                        "active_node": "video",
                        "progress": 5,
                        "stage_code": "USING_APPROVED_BLUEPRINT",
                        "stage_params": {},
                        "stage_text": "Approved storyboard locked; queued for shooting.",
                        "steps": default_cinema_steps(settings["cinema_mode"], approved_blueprint=True),
                        "spec": {"settings": settings, "approved_blueprint": approved_dict, "reel_plan": sb["reel_plan"]},
                        "shots": [],
                        "dispatch_id": str(uuid.uuid4()),
                        "target_duration": float(settings["duration_sec"]),
                    },
                    conn,
                )
                created_jobs.append(row)

            job_ids = [j["id"] for j in created_jobs]
            accepted = {"ok": True, "job_ids": job_ids}
            repo.save_idempotency(
                request_id=req_id,
                method="POST",
                canonical_path=canonical_path,
                payload_sha256=payload_digest,
                job_ids=job_ids,
                response=accepted,
                conn=conn,
            )
            proj_row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
            if proj_row:
                proj_dto = repo._project_from_row(conn, proj_row)

        for j in created_jobs:
            _emit("job.updated", {"job": project_job_public(j)})
        if proj_dto is not None:
            _emit("project.updated", {"project": proj_dto})
        if on_job_enqueued is not None:
            for j in created_jobs:
                on_job_enqueued(j["id"])
        return {"ok": True, "job_ids": [j["id"] for j in created_jobs]}

    @router.post("/api/jobs/{job_id}/sequel", status_code=202)
    def create_sequel(job_id: str, body: SequelRequest) -> dict[str, Any]:
        canonical_path = f"/api/jobs/{job_id}/sequel"
        raw_dump = body.model_dump()
        req_id = raw_dump.pop("request_id")
        payload_digest = canonical_payload_sha256(
            {**raw_dump, "_fields_set": sorted(body.model_fields_set - {"request_id"})}
        )

        child_job: dict[str, Any] | None = None
        proj_dto: dict[str, Any] | None = None

        with repo.db.transaction() as conn:
            existing = repo.get_idempotency(req_id, conn)
            if existing is not None:
                if (
                    existing["method"] != "POST"
                    or existing["canonical_path"] != canonical_path
                    or existing["payload_sha256"] != payload_digest
                ):
                    raise ApiError(409, "IDEMPOTENCY_CONFLICT", "request_id already used with a different sequel payload.")
                return existing["response"]

            parent = repo.get_job_raw(job_id, conn)
            if parent is None:
                raise ApiError(404, "JOB_NOT_FOUND", "Parent job not found.")

            prj = conn.execute("SELECT id, type, status FROM projects WHERE id = ?", (parent["project_id"],)).fetchone()
            if prj is None:
                raise ApiError(404, "PROJECT_NOT_FOUND", "Project not found.")
            if prj["status"] == "archived":
                raise ApiError(409, "PROJECT_ARCHIVED", "Archived projects cannot create sequels.")

            parent_pub = project_job_public(parent)
            parent_spec = parent.get("spec") if isinstance(parent.get("spec"), dict) else {}
            parent_settings = dict(parent_spec.get("settings") or {})

            # P1-R11-02: Block blind inheritance of unresolved legacy references until user explicitly replaces or clears each affected role!
            unresolved_roles: set[str] = set()
            if parent_spec.get("missing_declared_ref") or parent.get("_missing_declared_ref"):
                raw_roles = parent_spec.get("missing_declared_ref_roles")
                if isinstance(raw_roles, list) and any(r in ("character", "scene") for r in raw_roles):
                    unresolved_roles.update(r for r in raw_roles if r in ("character", "scene"))
                else:
                    unresolved_roles.update({"character", "scene"})

            for role_name, field_name in (("character", "character_asset_id"), ("scene", "scene_asset_id")):
                if role_name in unresolved_roles and field_name not in body.model_fields_set:
                    raise ApiError(
                        409,
                        "INVALID_ASSET_REFERENCE",
                        f"Parent film has an unresolved legacy {role_name} reference; explicitly replace or clear {field_name} before creating a sequel.",
                    )

            base_extendable = bool(
                parent["operation"] != "screen_dub"
                and parent["status"] == "done"
                and str(parent.get("cinema_mode") or "") == "native_extend"
                and parent.get("_output_verified") is not False
                and parent.get("output_asset_id")
                and int(parent.get("media_revision") or 0) >= 1
            )
            if not (parent_pub["can_extend"] or (unresolved_roles and base_extendable)):
                raise ApiError(409, "PARENT_NOT_EXTENDABLE", "Parent job is not an extendable completed native cinema film.")

            cur_media_rev = int(parent["media_revision"])
            if body.parent_revision != cur_media_rev:
                raise ApiError(
                    409,
                    "PARENT_REVISION_MISMATCH",
                    "Parent media revision has changed.",
                    {"current_parent_revision": cur_media_rev},
                )

            out_asset_row = repo.get_asset_row(str(parent["output_asset_id"]), conn)
            if out_asset_row is None:
                raise ApiError(409, "PARENT_NOT_EXTENDABLE", "Parent output media asset is missing.")
            parent_media_path = safe_resolve_under(config.data_dir, out_asset_row["rel_path"])

            char_id = body.character_asset_id if "character_asset_id" in body.model_fields_set else parent_settings.get("character_asset_id")
            scene_id = body.scene_asset_id if "scene_asset_id" in body.model_fields_set else parent_settings.get("scene_asset_id")
            _validate_asset_ref(repo, parent["project_id"], char_id, "character", conn, data_dir=config.data_dir)
            _validate_asset_ref(repo, parent["project_id"], scene_id, "scene", conn, data_dir=config.data_dir)

            child_id = new_id("job")
            isolated_dst = config.projects_dir / parent["project_id"] / "jobs" / child_id / "parent_isolated.mp4"
            isolate_parent_media(parent_media_path, isolated_dst)

            base_dur = float(parent.get("actual_duration") or out_asset_row.get("duration_sec") or parent.get("target_duration") or 0.0)
            ext_dur = float(body.extension_duration)
            child_settings = {
                "title": body.title,
                "script": body.script,
                "duration_sec": int(body.extension_duration),
                "aspect_ratio": parent_settings.get("aspect_ratio") or "16:9",
                "director_preset": parent_settings.get("director_preset") or "auto",
                "style_bible": parent_settings.get("style_bible") or "",
                "protagonist": parent_settings.get("protagonist") or "",
                "character_asset_id": char_id,
                "scene_asset_id": scene_id,
                "cinema_mode": "native_extend",
                "locale": parent_settings.get("locale") or "zh-CN",
            }
            child_job = repo.insert_job(
                {
                    "id": child_id,
                    "project_id": parent["project_id"],
                    "title": body.title,
                    "operation": "extend_film",
                    "cinema_mode": "native_extend",
                    "storyboard_id": None,
                    "status": "queued",
                    "active_node": "plan",
                    "progress": 0,
                    "stage_code": "QUEUED",
                    "stage_params": {},
                    "stage_text": "Sequel queued for continuation.",
                    "steps": default_cinema_steps("native_extend", approved_blueprint=False),
                    "spec": {
                        "settings": child_settings,
                        "parent_isolated_file": str(isolated_dst),
                        "parent_summary": parent["title"],
                    },
                    "shots": [],
                    "dispatch_id": str(uuid.uuid4()),
                    "parent_job_id": parent["id"],
                    "parent_title": parent["title"],
                    "parent_revision": cur_media_rev,
                    "base_duration": round(base_dur, 3),
                    "extension_duration": ext_dur,
                    "target_duration": round(base_dur + ext_dur, 3),
                },
                conn,
            )
            accepted = {"ok": True, "job_ids": [child_id]}
            repo.save_idempotency(
                request_id=req_id,
                method="POST",
                canonical_path=canonical_path,
                payload_sha256=payload_digest,
                job_ids=[child_id],
                response=accepted,
                conn=conn,
            )
            proj_row = conn.execute("SELECT * FROM projects WHERE id = ?", (parent["project_id"],)).fetchone()
            if proj_row:
                proj_dto = repo._project_from_row(conn, proj_row)

        assert child_job is not None
        _emit("job.updated", {"job": project_job_public(child_job)})
        if proj_dto is not None:
            _emit("project.updated", {"project": proj_dto})
        if on_job_enqueued is not None:
            on_job_enqueued(child_job["id"])
        return {"ok": True, "job_ids": [child_job["id"]]}

    @router.post("/api/jobs/{job_id}/resume", status_code=202)
    def resume_job(job_id: str, body: ResumeRequest) -> dict[str, Any]:
        canonical_path = f"/api/jobs/{job_id}/resume"
        payload_digest = canonical_payload_sha256(
            {
                "expected_state_revision": body.expected_state_revision,
                "expected_resume_mode": body.expected_resume_mode,
            }
        )

        updated_job: dict[str, Any] | None = None
        proj_dto: dict[str, Any] | None = None

        with repo.db.transaction() as conn:
            existing = repo.get_idempotency(body.request_id, conn)
            if existing is not None:
                if (
                    existing["method"] != "POST"
                    or existing["canonical_path"] != canonical_path
                    or existing["payload_sha256"] != payload_digest
                ):
                    raise ApiError(409, "IDEMPOTENCY_CONFLICT", "request_id already used with a different resume payload.")
                return existing["response"]

            job = repo.get_job_raw(job_id, conn)
            if job is None:
                raise ApiError(404, "JOB_NOT_FOUND", "Job not found.")

            prj = conn.execute("SELECT status FROM projects WHERE id = ?", (job["project_id"],)).fetchone()
            if prj is not None and prj["status"] == "archived":
                raise ApiError(409, "PROJECT_ARCHIVED", "Archived projects cannot resume jobs.")

            pub = project_job_public(job)
            cur_rev = int(job["state_revision"])
            cur_mode = pub["resume_mode"]
            conflict_details = {"current_state_revision": cur_rev, "current_resume_mode": cur_mode}

            if body.expected_state_revision != cur_rev:
                raise ApiError(409, "STATE_REVISION_MISMATCH", "Job state revision has changed.", conflict_details)
            if cur_mode is None:
                raise ApiError(409, "RESUME_NOT_ALLOWED", "Job has no safe automated resume mode.", conflict_details)
            if body.expected_resume_mode != cur_mode:
                raise ApiError(409, "RESUME_MODE_MISMATCH", "Job resume mode has changed.", conflict_details)

            # P0-R6-03: Durably latch post-generation billing evidence in spec BEFORE clearing error_code!
            patch_fields: dict[str, Any] = {
                "status": "queued",
                "active_node": "render" if cur_mode in ("render_only", "rerender_dub") else ("analyze" if cur_mode == "reanalyze" else "video"),
                "stage_code": "QUEUED",
                "stage_params": {},
                "stage_text": f"Resume authorized ({cur_mode}).",
                "dispatch_id": str(uuid.uuid4()),
                "dispatch_claimed_at": None,
                "selected_resume_mode": cur_mode,
                "error_code": None,
                "error_message": None,
                "failed_stage": None,
                "failed_reel": None,
            }
            if job["operation"] == "screen_dub":
                if cur_mode == "rerender_dub":
                    spec_d = job.get("spec") if isinstance(job.get("spec"), dict) else {}
                    spec_src_aid = str(spec_d.get("source_asset_id") or "").strip()
                    dp = job.get("dub_plan")
                    srow = repo.get_asset_row(spec_src_aid, conn) if spec_src_aid else None
                    if (
                        srow is None
                        or srow["project_id"] != job["project_id"]
                        or srow["kind"] != "source_video"
                        or not safe_resolve_under(config.data_dir, str(srow["rel_path"])).is_file()
                        or not isinstance(dp, dict)
                        or str(dp.get("source_asset_id") or "").strip() != spec_src_aid
                        or not is_stored_dub_plan_valid(dp)
                    ):
                        raise ApiError(409, "RESUME_NOT_ALLOWED", "Stored dubbing plan failed source or privacy validation; reanalyze is required.", conflict_details)
            else:
                upd_spec = dict(job.get("spec") or {}) if isinstance(job.get("spec"), dict) else {}
                j_settings = upd_spec.get("settings") if isinstance(upd_spec.get("settings"), dict) else {}
                cmode = str(job.get("cinema_mode") or j_settings.get("cinema_mode") or "native_extend")
                if upd_spec.get("missing_declared_ref"):
                    raise ApiError(409, "RESUME_NOT_ALLOWED", "Declared legacy reference asset is missing.", conflict_details)
                # P1-R8-04, P1-R8-05 & P1-R9-04: Validate declared Cinema reference assets exist on disk & match mode before resuming!
                for key, expected_role in (("character_asset_id", "character"), ("scene_asset_id", "scene")):
                    raw_aid = j_settings.get(key)
                    if raw_aid is None or (isinstance(raw_aid, str) and not raw_aid.strip()):
                        continue
                    if cmode == "storyboard_i2v":
                        raise ApiError(409, "RESUME_NOT_ALLOWED", "Reference images are unsupported in storyboard_i2v mode.", conflict_details)
                    if not isinstance(raw_aid, str):
                        raise ApiError(409, "RESUME_NOT_ALLOWED", f"Declared {expected_role} reference asset is invalid.", conflict_details)
                    try:
                        _validate_asset_ref(repo, job["project_id"], raw_aid.strip(), expected_role, conn, data_dir=config.data_dir)
                    except ApiError as exc:
                        raise ApiError(409, "RESUME_NOT_ALLOWED", exc.error, conflict_details) from exc

                bp = upd_spec.get("approved_blueprint") or upd_spec.get("blueprint")
                auth_dur, auth_rp, budget_contradicted = evaluate_authorized_generation_budget(
                    operation=job.get("operation"),
                    spec=upd_spec,
                    base_duration=job.get("base_duration"),
                    target_duration=job.get("target_duration"),
                    extension_duration=job.get("extension_duration"),
                    storyboard_reel_plan=job.get("_storyboard_reel_plan"),
                    shots=job.get("shots"),
                )
                has_post_ev, has_recon = classify_cinema_billing_evidence(
                    status=job.get("status"),
                    failed_stage=job.get("failed_stage"),
                    active_node=job.get("active_node"),
                    stage_code=job.get("stage_code"),
                    stage_params=job.get("stage_params"),
                    error_code=job.get("error_code"),
                    failed_reel=job.get("failed_reel"),
                    shots=job.get("shots"),
                    shots_corrupt=bool(job.get("_shots_corrupt")),
                    spec_corrupt=bool(job.get("_spec_corrupt")),
                    output_asset_id=job.get("output_asset_id"),
                    media_revision=job.get("media_revision"),
                    spec=upd_spec,
                    blueprint=bp if isinstance(bp, dict) else None,
                    cinema_mode=cmode,
                    authorized_duration=auth_dur,
                    reel_plan=auth_rp,
                    budget_contradicted=budget_contradicted,
                )
                # P0-R7-02, P0-R8-01..03 & P1-R8-03: Block generate_remaining on job-wide billing/reconciliation evidence while preserving reel-tracked recovery!
                if has_recon or (cur_mode == "generate_remaining" and has_post_ev):
                    raise ApiError(409, "RESUME_NOT_ALLOWED", "Job retains billing evidence; fresh generation is blocked.", conflict_details)
                if has_post_ev:
                    upd_spec["post_generation_billing_evidence"] = True
                    patch_fields["spec"] = upd_spec

            updated_job = repo.update_job_fields(
                job_id,
                patch_fields,
                conn=conn,
            )
            assert updated_job is not None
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
            if proj_row:
                proj_dto = repo._project_from_row(conn, proj_row)

        assert updated_job is not None
        _emit("job.updated", {"job": project_job_public(updated_job)})
        if proj_dto is not None:
            _emit("project.updated", {"project": proj_dto})
        if on_job_enqueued is not None:
            on_job_enqueued(job_id)
        return {"ok": True, "job_ids": [job_id]}

    return router
