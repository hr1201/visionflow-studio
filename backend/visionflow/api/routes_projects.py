from __future__ import annotations

import os
import shutil
import uuid
from typing import Any, Callable, Literal

from fastapi import APIRouter, Depends, Query

from visionflow.api.auth import AuthManager, create_auth_dependency
from visionflow.api.schemas import (
    ProjectCreateRequest,
    ProjectDuplicateRequest,
    ProjectPatchRequest,
    ProjectStatus,
    ProjectType,
)
from visionflow.config import AppConfig
from visionflow.db.database import is_screen_dub_project_cover_verified
from visionflow.db.repositories import Repository
from visionflow.errors import ApiError
from visionflow.media.thumbnails import safe_resolve_under


def build_projects_router(
    config: AppConfig,
    repo: Repository,
    auth: AuthManager,
    publish_event: Callable[[str, dict[str, Any]], None] | None = None,
) -> APIRouter:
    auth_dep = Depends(create_auth_dependency(auth))
    router = APIRouter(prefix="/api/projects", tags=["projects"], dependencies=[auth_dep])

    def _emit(event: str, payload: dict[str, Any]) -> None:
        if publish_event is not None:
            publish_event(event, payload)

    @router.get("")
    def list_projects(
        type: ProjectType | None = Query(default=None),
        status: ProjectStatus | Literal["all"] = Query(default="active"),
        q: str | None = Query(default=None),
    ) -> dict[str, Any]:
        return {"items": repo.list_projects(project_type=type, status=status, q=q)}

    @router.post("", status_code=201)
    def create_project(body: ProjectCreateRequest) -> dict[str, Any]:
        defaults = body.default_settings.model_dump(exclude_none=True) if body.default_settings else {}
        project = repo.create_project(
            project_type=body.type,
            title=body.title.strip(),
            description=body.description,
            default_settings=defaults,
        )
        _emit("project.updated", {"project": project})
        return project

    @router.get("/{project_id}")
    def get_project(project_id: str) -> dict[str, Any]:
        project = repo.get_project(project_id)
        if project is None:
            raise ApiError(404, "PROJECT_NOT_FOUND", "Project not found.")
        return project

    @router.patch("/{project_id}")
    def patch_project(project_id: str, body: ProjectPatchRequest) -> dict[str, Any]:
        # P2-06: perform archive running-job check and update atomically in one transaction
        with repo.db.transaction() as conn:
            row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
            if row is None:
                raise ApiError(404, "PROJECT_NOT_FOUND", "Project not found.")

            title = body.title.strip() if ("title" in body.model_fields_set and body.title is not None) else row["title"]
            description = body.description if ("description" in body.model_fields_set and body.description is not None) else row["description"]
            status = row["status"]
            if "status" in body.model_fields_set and body.status is not None:
                if body.status == "archived":
                    running = repo.running_job_ids_for_project(project_id, conn=conn)
                    if running:
                        raise ApiError(
                            409,
                            "JOB_BUSY",
                            "Cannot archive project while jobs are running.",
                            {"job_ids": running},
                        )
                    busy_pubs = repo.unresolved_publish_ids_for_project(project_id, conn=conn)
                    if busy_pubs:
                        raise ApiError(
                            409,
                            "PUBLISH_BUSY",
                            "Cannot modify or delete while an active or reconciling publish job exists.",
                            {"publish_job_ids": busy_pubs},
                        )
                status = body.status
            cover_id = row["cover_asset_id"]
            if "cover_asset_id" in body.model_fields_set:
                if body.cover_asset_id is not None:
                    asset_row = repo.get_asset_row(body.cover_asset_id, conn=conn)
                    if asset_row is None or (asset_row["project_id"] not in (None, project_id)):
                        raise ApiError(422, "INVALID_ASSET_REFERENCE", "Cover asset is unavailable for this project.")
                    # P1-R3-07 & P0-R12-04: Screen dubbing project covers MUST pass shared filesystem-aware provenance check!
                    if row["type"] == "screen_dub":
                        if not is_screen_dub_project_cover_verified(
                            conn,
                            project_id=project_id,
                            cover_asset_id=body.cover_asset_id,
                            data_dir=config.data_dir,
                        ):
                            raise ApiError(
                                422,
                                "INVALID_ASSET_REFERENCE",
                                "Screen dubbing project cover must be a verified thumbnail derived from a published redacted output.",
                            )
                cover_id = body.cover_asset_id

            import json
            from visionflow.db.database import utc_now_iso
            from visionflow.db.repositories import DEFAULT_PROJECT_SETTINGS

            try:
                parsed_defaults = json.loads(row["default_settings_json"] or "{}")
            except Exception:
                parsed_defaults = {}
            defaults = {**DEFAULT_PROJECT_SETTINGS, **(parsed_defaults if isinstance(parsed_defaults, dict) else {})}
            if "default_settings" in body.model_fields_set and body.default_settings is not None:
                defaults.update(body.default_settings.model_dump(exclude_none=True))
            conn.execute(
                """
                UPDATE projects
                SET title = ?, description = ?, status = ?, cover_asset_id = ?,
                    default_settings_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (title, description, status, cover_id, json.dumps(defaults, ensure_ascii=False, separators=(",", ":")), utc_now_iso(), project_id),
            )
            updated_row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
            assert updated_row is not None
            updated = repo._project_from_row(conn, updated_row)

        _emit("project.updated", {"project": updated})
        return updated

    @router.post("/{project_id}/duplicate", status_code=201)
    def duplicate_project(project_id: str, body: ProjectDuplicateRequest) -> dict[str, Any]:
        src = repo.get_project(project_id)
        if src is None:
            raise ApiError(404, "PROJECT_NOT_FOUND", "Project not found.")
        copy = repo.create_project(
            project_type=src["type"],
            title=body.title.strip(),
            description=src["description"],
            default_settings=dict(src["default_settings"]),
        )
        _emit("project.updated", {"project": copy})
        return copy

    @router.delete("/{project_id}")
    def delete_project(project_id: str) -> dict[str, Any]:
        files_to_remove: list[str] = []
        upload_ids_to_clean: list[str] = []
        with repo.db.transaction() as conn:
            row = conn.execute("SELECT id FROM projects WHERE id = ?", (project_id,)).fetchone()
            if row is None:
                raise ApiError(404, "PROJECT_NOT_FOUND", "Project not found.")
            running = repo.running_job_ids_for_project(project_id, conn=conn)
            if running:
                raise ApiError(
                    409,
                    "JOB_BUSY",
                    "Cannot delete project while jobs are running.",
                    {"job_ids": running},
                )
            busy_pubs = repo.unresolved_publish_ids_for_project(project_id, conn=conn)
            if busy_pubs:
                raise ApiError(
                    409,
                    "PUBLISH_BUSY",
                    "Cannot modify or delete while an active or reconciling publish job exists.",
                    {"publish_job_ids": busy_pubs},
                )
            owned_assets = conn.execute(
                "SELECT id, rel_path FROM assets WHERE project_id = ?",
                (project_id,),
            ).fetchall()
            for oa in owned_assets:
                ext_refs = [r for r in repo.find_asset_references(oa["id"], conn) if r["project_id"] != project_id]
                if ext_refs:
                    raise ApiError(
                        409,
                        "ASSET_IN_USE",
                        "Project owns an asset still referenced by another project.",
                        {"references": ext_refs},
                    )
                files_to_remove.append(str(oa["rel_path"]))
            # P1-10: Collect staged upload IDs so abandoned recording chunks are cleaned up post-commit
            upload_ids_to_clean = [
                str(u["upload_id"])
                for u in conn.execute("SELECT upload_id FROM upload_sessions WHERE project_id = ?", (project_id,)).fetchall()
            ]
            # P1-R8-06 defense-in-depth: Relocate any global asset whose rel_path still points inside projects/{project_id}/ before deleting directory!
            stranded_globals = conn.execute(
                "SELECT id, rel_path FROM assets WHERE project_id IS NULL AND (rel_path LIKE ? OR rel_path LIKE ?)",
                (f"projects/{project_id}/%", f"projects\\{project_id}\\%"),
            ).fetchall()
            for sg in stranded_globals:
                sg_abs = safe_resolve_under(config.data_dir, str(sg["rel_path"]))
                if sg_abs.is_file():
                    ext = sg_abs.suffix.lower() if sg_abs.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") else ".jpg"
                    new_rel = f"assets/global/{sg['id']}{ext}"
                    dest_abs = safe_resolve_under(config.data_dir, new_rel)
                    dest_abs.parent.mkdir(parents=True, exist_ok=True)
                    tmp_abs = dest_abs.parent / f".{dest_abs.name}.{uuid.uuid4().hex[:6]}.tmp"
                    shutil.copy2(sg_abs, tmp_abs)
                    os.replace(tmp_abs, dest_abs)
                    conn.execute("UPDATE assets SET rel_path = ? WHERE id = ?", (new_rel, sg["id"]))
            repo.delete_project_record(project_id, conn)

        for rel in files_to_remove:
            try:
                safe_resolve_under(config.data_dir, rel).unlink(missing_ok=True)
            except Exception:
                pass
        for uid in upload_ids_to_clean:
            try:
                staged = safe_resolve_under(config.uploads_dir, uid)
                if staged.exists():
                    shutil.rmtree(staged, ignore_errors=True)
            except Exception:
                pass
        proj_dir = config.projects_dir / project_id
        if proj_dir.exists():
            shutil.rmtree(proj_dir, ignore_errors=True)

        _emit("project.deleted", {"project_id": project_id})
        return {"ok": True}

    return router
