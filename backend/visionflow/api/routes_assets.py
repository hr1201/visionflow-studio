from __future__ import annotations

import base64
import json
import os
import shutil
import uuid
from typing import Any, Callable, Literal

from fastapi import APIRouter, Depends, Query, Request
from pydantic import ValidationError as PydanticValidationError

from visionflow.api.auth import AuthManager, create_auth_dependency
from visionflow.api.schemas import (
    AssetKind,
    AssetRenameRequest,
    AssetRole,
    EmptyBody,
    ImageUploadJSONRequest,
)
from visionflow.config import AppConfig
from visionflow.db.database import new_id
from visionflow.db.repositories import Repository
from visionflow.errors import ApiError, format_pydantic_issues
from visionflow.media.thumbnails import (
    MAX_INPUT_IMAGE_BYTES,
    normalize_reference_image,
    safe_resolve_under,
)


def build_assets_router(
    config: AppConfig,
    repo: Repository,
    auth: AuthManager,
    publish_event: Callable[[str, dict[str, Any]], None] | None = None,
) -> APIRouter:
    auth_dep = Depends(create_auth_dependency(auth))
    router = APIRouter(prefix="/api", tags=["assets"], dependencies=[auth_dep])

    def _emit(event: str, payload: dict[str, Any]) -> None:
        if publish_event is not None:
            publish_event(event, payload)

    async def _read_bounded_stream(stream_obj: Any, max_bytes: int) -> bytes:
        buf = bytearray()
        while True:
            piece = await stream_obj.read(65536)
            if not piece:
                break
            if len(buf) + len(piece) > max_bytes:
                raise ApiError(413, "PAYLOAD_TOO_LARGE", "Uploaded payload exceeds size limit.")
            buf.extend(piece)
        return bytes(buf)

    async def _parse_image_upload(request: Request) -> tuple[str, Literal["character", "scene"], bytes]:
        ctype = (request.headers.get("content-type") or "").lower()
        max_json_body = int(MAX_INPUT_IMAGE_BYTES * 1.45) + 65536
        clen_hdr = request.headers.get("content-length")
        if clen_hdr and clen_hdr.isdigit():
            if int(clen_hdr) > (MAX_INPUT_IMAGE_BYTES + 262144 if ctype.startswith("multipart/form-data") else max_json_body):
                raise ApiError(413, "PAYLOAD_TOO_LARGE", "Image exceeds 20 MiB upload limit.")

        if ctype.startswith("multipart/form-data"):
            form = await request.form()
            try:
                allowed_keys = {"file", "name", "role"}
                extra_keys = set(form.keys()) - allowed_keys
                if extra_keys:
                    raise ApiError(
                        422,
                        "VALIDATION_ERROR",
                        "Unexpected form fields.",
                        {"issues": [{"field": k, "reason": "extra field not permitted"} for k in sorted(extra_keys)]},
                    )
                upload_file = form.get("file")
                name = str(form.get("name") or "").strip()
                role = str(form.get("role") or "").strip()
                if not name or role not in ("character", "scene") or upload_file is None or not hasattr(upload_file, "read"):
                    raise ApiError(
                        422,
                        "VALIDATION_ERROR",
                        "Multipart upload requires file, name, and role ('character' | 'scene').",
                        {"issues": [{"field": "form", "reason": "missing or invalid upload fields"}]},
                    )
                raw_bytes = await _read_bounded_stream(upload_file, MAX_INPUT_IMAGE_BYTES)
                return name[:120], role, raw_bytes  # type: ignore[return-value]
            finally:
                await form.close()

        # Bounded JSON body read (P1-08)
        raw_body = bytearray()
        async for chunk in request.stream():
            if len(raw_body) + len(chunk) > max_json_body:
                raise ApiError(413, "PAYLOAD_TOO_LARGE", "Image exceeds 20 MiB upload limit.")
            raw_body.extend(chunk)
        try:
            body_raw = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            raise ApiError(400, "INVALID_JSON", "Malformed JSON request body.") from exc
        try:
            parsed = ImageUploadJSONRequest.model_validate(body_raw)
        except PydanticValidationError as exc:
            # P1-17: return structured 422 VALIDATION_ERROR with details.issues
            raise ApiError(
                422,
                "VALIDATION_ERROR",
                "Request validation failed.",
                {"issues": format_pydantic_issues(list(exc.errors()))},
            ) from exc
        if parsed.image_base64.lstrip().startswith("data:"):
            raise ApiError(422, "INVALID_IMAGE", "image_base64 must not include a data-URL prefix.")
        if len(parsed.image_base64) > int(MAX_INPUT_IMAGE_BYTES * 1.4):
            raise ApiError(413, "PAYLOAD_TOO_LARGE", "Image exceeds 20 MiB upload limit.")
        try:
            raw_bytes = base64.b64decode(parsed.image_base64, validate=True)
        except Exception as exc:
            raise ApiError(422, "INVALID_IMAGE", "Invalid standard Base64 image payload.") from exc
        if len(raw_bytes) > MAX_INPUT_IMAGE_BYTES:
            raise ApiError(413, "PAYLOAD_TOO_LARGE", "Image exceeds 20 MiB upload limit.")
        return parsed.name.strip(), parsed.role, raw_bytes

    def _store_reference_asset(project_id: str | None, name: str, role: Literal["character", "scene"], raw_bytes: bytes) -> dict[str, Any]:
        asset_id = new_id("ref")
        kind = "character_ref" if role == "character" else "scene_ref"
        rel_path = f"assets/{asset_id}.jpg"
        dest_path = safe_resolve_under(config.data_dir, rel_path)
        meta = normalize_reference_image(raw_bytes, dest_path)
        asset = repo.create_asset(
            asset_id=asset_id,
            project_id=project_id,
            kind=kind,
            role=role,
            name=name,
            mime_type=meta["mime_type"],
            rel_path=rel_path,
            sha256=meta["sha256"],
            size_bytes=meta["size_bytes"],
            width=meta["width"],
            height=meta["height"],
            duration_sec=None,
        )
        _emit("asset.updated", {"action": "upsert", "asset": asset})
        return asset

    @router.get("/assets")
    def list_global_assets(
        scope: Literal["global", "all"] = Query(default="global"),
        role: AssetRole | None = Query(default=None),
        q: str | None = Query(default=None),
    ) -> dict[str, Any]:
        return {"items": repo.list_assets(scope=scope, role=role, q=q)}

    @router.post("/assets", status_code=201)
    async def upload_global_asset(request: Request) -> dict[str, Any]:
        name, role, raw_bytes = await _parse_image_upload(request)
        return _store_reference_asset(None, name, role, raw_bytes)

    @router.get("/projects/{project_id}/assets")
    def list_project_assets(
        project_id: str,
        role: AssetRole | None = Query(default=None),
        kind: AssetKind | None = Query(default=None),
        q: str | None = Query(default=None),
    ) -> dict[str, Any]:
        if repo.get_project(project_id) is None:
            raise ApiError(404, "PROJECT_NOT_FOUND", "Project not found.")
        return {"items": repo.list_assets(project_id=project_id, role=role, kind=kind, q=q)}

    @router.post("/projects/{project_id}/assets", status_code=201)
    async def upload_project_asset(project_id: str, request: Request) -> dict[str, Any]:
        proj = repo.get_project(project_id)
        if proj is None:
            raise ApiError(404, "PROJECT_NOT_FOUND", "Project not found.")
        if proj["status"] == "archived":
            raise ApiError(409, "PROJECT_ARCHIVED", "Cannot upload assets to an archived project.")
        name, role, raw_bytes = await _parse_image_upload(request)
        return _store_reference_asset(project_id, name, role, raw_bytes)

    @router.patch("/assets/{asset_id}")
    def rename_asset(asset_id: str, body: AssetRenameRequest) -> dict[str, Any]:
        asset = repo.rename_asset(asset_id, body.name.strip())
        if asset is None:
            raise ApiError(404, "ASSET_NOT_FOUND", "Asset not found.")
        _emit("asset.updated", {"action": "upsert", "asset": asset})
        return asset

    @router.get("/assets/{asset_id}/references")
    def get_asset_references(asset_id: str) -> dict[str, Any]:
        with repo.db.read() as conn:
            if repo.get_asset_row(asset_id, conn=conn) is None:
                raise ApiError(404, "ASSET_NOT_FOUND", "Asset not found.")
            refs = repo.find_asset_references(asset_id, conn)
        return {"items": refs}

    @router.post("/assets/{asset_id}/promote")
    def promote_asset(asset_id: str, _body: EmptyBody) -> dict[str, Any]:
        row = repo.get_asset_row(asset_id)
        if row is None:
            raise ApiError(404, "ASSET_NOT_FOUND", "Asset not found.")
        if row["kind"] not in ("character_ref", "scene_ref"):
            raise ApiError(409, "ASSET_NOT_PROMOTABLE", "Only character or scene reference images can be promoted.")
        old_rel = str(row["rel_path"] or "")
        new_rel: str | None = None
        old_abs_to_remove = None
        # P1-R8-06: Relocate any project-directory file into independent global storage so deleting the original project NEVER deletes it!
        if old_rel.replace("\\", "/").startswith("projects/"):
            src_abs = safe_resolve_under(config.data_dir, old_rel)
            if not src_abs.is_file():
                raise ApiError(404, "ASSET_NOT_FOUND", "Asset file is missing on disk.")
            ext = src_abs.suffix.lower() if src_abs.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") else ".jpg"
            new_rel = f"assets/global/{asset_id}{ext}"
            dest_abs = safe_resolve_under(config.data_dir, new_rel)
            dest_abs.parent.mkdir(parents=True, exist_ok=True)
            tmp_abs = dest_abs.parent / f".{dest_abs.name}.{uuid.uuid4().hex[:6]}.tmp"
            try:
                shutil.copy2(src_abs, tmp_abs)
                os.replace(tmp_abs, dest_abs)
            except Exception as exc:
                tmp_abs.unlink(missing_ok=True)
                raise ApiError(500, "INTERNAL_ERROR", "Failed to relocate promoted asset into global storage.") from exc
            old_abs_to_remove = src_abs

        old_pid = row["project_id"]
        promoted = repo.promote_asset(asset_id, new_rel_path=new_rel)
        if promoted is None:
            raise ApiError(404, "ASSET_NOT_FOUND", "Asset not found.")
        # P1-R9-06: Skip immediate unlink if the original project has active running jobs that may be pinning the old path!
        if old_abs_to_remove is not None and not (old_pid and repo.running_job_ids_for_project(str(old_pid))):
            try:
                old_abs_to_remove.unlink(missing_ok=True)
            except Exception:
                pass
        _emit("asset.updated", {"action": "upsert", "asset": promoted})
        return promoted

    @router.delete("/assets/{asset_id}")
    def delete_asset(asset_id: str) -> dict[str, Any]:
        rel_path = ""
        project_id: str | None = None
        with repo.db.transaction() as conn:
            row = repo.get_asset_row(asset_id, conn=conn)
            if row is None:
                raise ApiError(404, "ASSET_NOT_FOUND", "Asset not found.")
            refs = repo.find_asset_references(asset_id, conn)
            if refs:
                raise ApiError(
                    409,
                    "ASSET_IN_USE",
                    "Asset is still referenced.",
                    {"references": refs},
                )
            rel_path = str(row["rel_path"])
            project_id = row["project_id"]
            conn.execute("UPDATE projects SET cover_asset_id = NULL WHERE cover_asset_id = ?", (asset_id,))
            conn.execute("DELETE FROM assets WHERE id = ?", (asset_id,))

        try:
            safe_resolve_under(config.data_dir, rel_path).unlink(missing_ok=True)
        except Exception:
            pass
        _emit("asset.updated", {"action": "deleted", "asset_id": asset_id, "project_id": project_id})
        return {"ok": True}

    return router
