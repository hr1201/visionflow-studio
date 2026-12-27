from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Callable

from visionflow.api.schemas import UUID4_RE
from visionflow.config import AppConfig
from visionflow.db.database import new_id, utc_now_iso
from visionflow.db.repositories import Repository
from visionflow.errors import ApiError
from visionflow.jobs.state_machine import canonical_payload_sha256, default_dub_steps, project_job_public
from visionflow.media.ffmpeg import probe_av_streams

CHUNK_SIZE_BYTES = 3 * 1024 * 1024  # Exact 3,145,728 bytes per Contract §6.1
MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB safety cap


def _parse_bool_str(raw: str | None) -> bool:
    if raw is None:
        raise ApiError(422, "VALIDATION_ERROR", "show_hud must be 'true' or 'false'.")
    low = raw.strip().lower()
    if low == "true":
        return True
    if low == "false":
        return False
    raise ApiError(422, "VALIDATION_ERROR", "show_hud must be 'true' or 'false'.")


class ChunkedUploadManager:
    """Implements Contract §6.1 exact 3 MiB sequential chunked screen-recording uploads."""

    def __init__(
        self,
        config: AppConfig,
        repo: Repository,
        *,
        on_job_enqueued: Callable[[str], None] | None = None,
        publish_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.config = config
        self.repo = repo
        self._on_job_enqueued = on_job_enqueued
        self._publish_event = publish_event

    def set_callbacks(
        self,
        *,
        on_job_enqueued: Callable[[str], None] | None = None,
        publish_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        if on_job_enqueued is not None:
            self._on_job_enqueued = on_job_enqueued
        if publish_event is not None:
            self._publish_event = publish_event

    def handle_chunk(
        self,
        *,
        project_id: str,
        upload_id: str,
        request_id: str,
        chunk_index: int,
        total_chunks: int,
        total_size: int,
        filename: str,
        chunk_bytes: bytes,
        context: str | None = None,
        voice: str | None = None,
        locale: str | None = None,
        show_hud_raw: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        if not UUID4_RE.fullmatch(upload_id):
            raise ApiError(422, "VALIDATION_ERROR", "upload_id must be a canonical lowercase UUID v4.")
        if not UUID4_RE.fullmatch(request_id):
            raise ApiError(422, "VALIDATION_ERROR", "request_id must be a canonical lowercase UUID v4.")
        if total_size <= 0 or total_size > MAX_UPLOAD_BYTES:
            raise ApiError(
                413 if total_size > MAX_UPLOAD_BYTES else 422,
                "PAYLOAD_TOO_LARGE" if total_size > MAX_UPLOAD_BYTES else "VALIDATION_ERROR",
                "Invalid total_size.",
            )
        expected_total_chunks = math.ceil(total_size / CHUNK_SIZE_BYTES)
        if total_chunks != expected_total_chunks or total_chunks < 1:
            raise ApiError(422, "VALIDATION_ERROR", f"total_chunks must equal ceil(total_size / {CHUNK_SIZE_BYTES}).")
        if chunk_index < 0 or chunk_index >= total_chunks:
            raise ApiError(422, "VALIDATION_ERROR", "chunk_index out of range.")

        is_final_chunk = chunk_index == total_chunks - 1
        expected_chunk_len = (total_size - (total_chunks - 1) * CHUNK_SIZE_BYTES) if is_final_chunk else CHUNK_SIZE_BYTES
        if len(chunk_bytes) != expected_chunk_len:
            raise ApiError(
                422,
                "VALIDATION_ERROR",
                f"Chunk {chunk_index} must be exactly {expected_chunk_len} bytes (got {len(chunk_bytes)}).",
            )

        clean_filename = Path(str(filename or "recording.mp4").strip()).name or "recording.mp4"
        chunk_sha = hashlib.sha256(chunk_bytes).hexdigest()
        upload_dir = self.config.uploads_dir / upload_id
        chunk_path = upload_dir / f"chunk_{chunk_index:06d}.bin"
        canonical_path = f"/api/projects/{project_id}/dubbing/upload-chunk"

        incoming_meta: dict[str, Any] | None = None
        if chunk_index == 0:
            # P2-04: allow empty context string "" cleanly; require valid voice, locale, show_hud
            if voice is None or locale not in ("zh-CN", "en-US") or show_hud_raw is None:
                raise ApiError(
                    422,
                    "VALIDATION_ERROR",
                    "First chunk must include voice, locale ('zh-CN'|'en-US'), and show_hud ('true'|'false').",
                )
            incoming_meta = {
                "context": str(context or "").strip()[:4000],
                "voice": str(voice).strip()[:120] or "zh-CN-XiaoxiaoNeural",
                "locale": locale,
                "show_hud": _parse_bool_str(show_hud_raw),
            }

        enqueued_job_id: str | None = None
        sse_events: list[tuple[str, dict[str, Any]]] = []
        cleanup_staging_dir = False
        invalid_media_abort = False

        with self.repo.db.transaction() as conn:
            # P1-09: Check durable upload_receipts FIRST (survives project deletion & supports multi-chunk replay!)
            receipt = conn.execute("SELECT * FROM upload_receipts WHERE upload_id = ?", (upload_id,)).fetchone()
            if receipt is not None:
                rec_meta = json.loads(receipt["meta_json"])
                rec_hashes = json.loads(receipt["chunk_hashes_json"])
                if (
                    receipt["project_id"] != project_id
                    or receipt["request_id"] != request_id
                    or receipt["filename"] != clean_filename
                    or int(receipt["total_chunks"]) != total_chunks
                    or int(receipt["total_size"]) != total_size
                    or (incoming_meta is not None and incoming_meta != rec_meta)
                    or rec_hashes.get(str(chunk_index)) != chunk_sha
                ):
                    raise ApiError(409, "UPLOAD_CONFLICT", "Upload replay conflicts with completed upload receipt.")
                if is_final_chunk:
                    return 202, json.loads(receipt["response_json"])
                return 200, {
                    "ok": True,
                    "upload_id": upload_id,
                    "received_chunks": total_chunks,
                    "total_chunks": total_chunks,
                    "received_bytes": total_size,
                    "complete": False,
                }

            # Check active upload session & idempotency BEFORE mutable project archive/deletion checks!
            row = conn.execute("SELECT * FROM upload_sessions WHERE upload_id = ?", (upload_id,)).fetchone()
            existing_idem = self.repo.get_idempotency(request_id, conn)

            if row is not None:
                # Verify immutable upload metadata against stored session
                stored_meta = json.loads(row["meta_json"])
                meta_conflict = (
                    row["project_id"] != project_id
                    or row["request_id"] != request_id
                    or row["filename"] != clean_filename
                    or int(row["total_chunks"]) != total_chunks
                    or int(row["total_size"]) != total_size
                    or (incoming_meta is not None and incoming_meta != stored_meta)
                )
                if meta_conflict:
                    raise ApiError(409, "UPLOAD_CONFLICT", "Upload metadata conflicts with existing upload session.")

                chunk_hashes = json.loads(row["chunk_hashes_json"])
                received_chunks = int(row["received_chunks"])
                received_bytes = int(row["received_bytes"])
                completed_job_id = row["completed_job_id"]

                # Replay of an already-received chunk (works even after project archive/deletion!)
                if chunk_index < received_chunks:
                    prev_sha = chunk_hashes.get(str(chunk_index))
                    if prev_sha != chunk_sha:
                        raise ApiError(409, "UPLOAD_CONFLICT", f"Chunk {chunk_index} content conflicts with previously received chunk.")
                    if completed_job_id and is_final_chunk:
                        return 202, {"ok": True, "job_ids": [completed_job_id]}
                    return 200, {
                        "ok": True,
                        "upload_id": upload_id,
                        "received_chunks": received_chunks,
                        "total_chunks": total_chunks,
                        "received_bytes": received_bytes,
                        "complete": False,
                    }

            # Single-chunk final replay check against global idempotency table BEFORE mutable project checks!
            if row is None and existing_idem is not None and is_final_chunk and incoming_meta is not None:
                single_digest = canonical_payload_sha256(
                    {
                        "assembled_sha256": chunk_sha,
                        "filename": clean_filename,
                        "total_size": total_size,
                        "context": incoming_meta["context"],
                        "voice": incoming_meta["voice"],
                        "locale": incoming_meta["locale"],
                        "show_hud": incoming_meta["show_hud"],
                    }
                )
                if (
                    existing_idem["method"] == "POST"
                    and existing_idem["canonical_path"] == canonical_path
                    and existing_idem["payload_sha256"] == single_digest
                ):
                    # P1-R3-08: Persist durable receipt for single-chunk existing-idempotency replay too!
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO upload_receipts(
                            upload_id, project_id, request_id, filename, total_chunks, total_size,
                            meta_json, chunk_hashes_json, response_json, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            upload_id, project_id, request_id, clean_filename, total_chunks, total_size,
                            json.dumps(incoming_meta, ensure_ascii=False), json.dumps({"0": chunk_sha}),
                            json.dumps(existing_idem["response"], ensure_ascii=False), utc_now_iso(),
                        ),
                    )
                    return 202, existing_idem["response"]
                raise ApiError(409, "IDEMPOTENCY_CONFLICT", "request_id already used with a different upload payload.")

            # Now validate mutable project state for non-replay admissions
            prj_row = conn.execute("SELECT id, type, status FROM projects WHERE id = ?", (project_id,)).fetchone()
            if prj_row is None:
                raise ApiError(404, "PROJECT_NOT_FOUND", "Project not found.")
            if prj_row["type"] != "screen_dub":
                raise ApiError(409, "PROJECT_TYPE_MISMATCH", "Project is not a screen_dub project.")
            if prj_row["status"] == "archived":
                raise ApiError(409, "PROJECT_ARCHIVED", "Archived projects cannot accept new uploads.")

            if row is None:
                if chunk_index != 0:
                    raise ApiError(
                        409,
                        "CHUNK_OUT_OF_ORDER",
                        "Chunks must be uploaded sequentially starting at index 0.",
                        {"expected_chunk_index": 0},
                    )
                assert incoming_meta is not None
                meta = incoming_meta
                upload_dir.mkdir(parents=True, exist_ok=True)
                chunk_path.write_bytes(chunk_bytes)
                now = utc_now_iso()
                chunk_hashes = {"0": chunk_sha}
                received_chunks = 1
                received_bytes = len(chunk_bytes)
                conn.execute(
                    """
                    INSERT INTO upload_sessions(
                        upload_id, project_id, request_id, filename, total_chunks, total_size,
                        received_chunks, received_bytes, meta_json, chunk_hashes_json,
                        completed_job_id, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
                    """,
                    (
                        upload_id, project_id, request_id, clean_filename, total_chunks, total_size,
                        received_chunks, received_bytes, json.dumps(meta, ensure_ascii=False),
                        json.dumps(chunk_hashes), now, now,
                    ),
                )
            else:
                meta = json.loads(row["meta_json"])
                chunk_hashes = json.loads(row["chunk_hashes_json"])
                received_chunks = int(row["received_chunks"])
                received_bytes = int(row["received_bytes"])

                if chunk_index > received_chunks:
                    raise ApiError(
                        409,
                        "CHUNK_OUT_OF_ORDER",
                        f"Expected chunk index {received_chunks}, got {chunk_index}.",
                        {"expected_chunk_index": received_chunks},
                    )

                upload_dir.mkdir(parents=True, exist_ok=True)
                chunk_path.write_bytes(chunk_bytes)
                chunk_hashes[str(chunk_index)] = chunk_sha
                received_chunks += 1
                received_bytes += len(chunk_bytes)
                conn.execute(
                    """
                    UPDATE upload_sessions
                    SET received_chunks = ?, received_bytes = ?, chunk_hashes_json = ?, updated_at = ?
                    WHERE upload_id = ?
                    """,
                    (received_chunks, received_bytes, json.dumps(chunk_hashes), utc_now_iso(), upload_id),
                )

            if received_chunks < total_chunks:
                return 200, {
                    "ok": True,
                    "upload_id": upload_id,
                    "received_chunks": received_chunks,
                    "total_chunks": total_chunks,
                    "received_bytes": received_bytes,
                    "complete": False,
                }

            # Final chunk received -> assemble & probe
            assembled_tmp = upload_dir / f"assembled_{uuid.uuid4().hex[:8]}.mp4"
            h_total = hashlib.sha256()
            try:
                with assembled_tmp.open("wb") as out_fh:
                    for idx in range(total_chunks):
                        cp = upload_dir / f"chunk_{idx:06d}.bin"
                        if not cp.is_file():
                            raise ApiError(409, "UPLOAD_CONFLICT", f"Missing stored chunk {idx}.")
                        data = cp.read_bytes()
                        h_total.update(data)
                        out_fh.write(data)
            except ApiError:
                assembled_tmp.unlink(missing_ok=True)
                raise

            assembled_sha = h_total.hexdigest()
            probe = probe_av_streams(assembled_tmp)
            if not probe["valid_video"] or int(probe.get("video_stream_count", 1)) != 1:
                assembled_tmp.unlink(missing_ok=True)
                # P1-10: Delete session & COMMIT cleanly before removing staging files so DB and disk stay consistent!
                conn.execute("DELETE FROM upload_sessions WHERE upload_id = ?", (upload_id,))
                cleanup_staging_dir = True
                invalid_media_abort = True
            else:
                payload_digest = canonical_payload_sha256(
                    {
                        "assembled_sha256": assembled_sha,
                        "filename": clean_filename,
                        "total_size": total_size,
                        "context": meta["context"],
                        "voice": meta["voice"],
                        "locale": meta["locale"],
                        "show_hud": meta["show_hud"],
                    }
                )
                if existing_idem is not None:
                    assembled_tmp.unlink(missing_ok=True)
                    if (
                        existing_idem["method"] != "POST"
                        or existing_idem["canonical_path"] != canonical_path
                        or existing_idem["payload_sha256"] != payload_digest
                    ):
                        raise ApiError(409, "IDEMPOTENCY_CONFLICT", "request_id already used with a different upload payload.")
                    conn.execute(
                        "UPDATE upload_sessions SET completed_job_id = ?, updated_at = ? WHERE upload_id = ?",
                        (existing_idem["job_ids"][0], utc_now_iso(), upload_id),
                    )
                    # P1-R3-08: Write durable upload_receipts on existing-idempotency completion branch too!
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO upload_receipts(
                            upload_id, project_id, request_id, filename, total_chunks, total_size,
                            meta_json, chunk_hashes_json, response_json, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            upload_id, project_id, request_id, clean_filename, total_chunks, total_size,
                            json.dumps(meta, ensure_ascii=False), json.dumps(chunk_hashes),
                            json.dumps(existing_idem["response"], ensure_ascii=False), utc_now_iso(),
                        ),
                    )
                    cleanup_staging_dir = True
                    enqueued_job_id = None
                    replay_resp = existing_idem["response"]
                else:
                    replay_resp = None
                    asset_id = new_id("ast")
                    rel_path = f"projects/{project_id}/source/{asset_id}.mp4"
                    dest_path = self.config.data_dir / rel_path
                    dest_path.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(assembled_tmp, dest_path)

                    asset_dto = self.repo.create_asset(
                        asset_id=asset_id,
                        project_id=project_id,
                        kind="source_video",
                        role="media",
                        name=clean_filename,
                        mime_type="video/mp4",
                        rel_path=rel_path,
                        sha256=assembled_sha,
                        size_bytes=dest_path.stat().st_size,
                        width=probe["width"],
                        height=probe["height"],
                        duration_sec=probe["duration"],
                        conn=conn,
                    )

                    # P1-07: Do NOT publish unredacted source thumbnail as project cover before privacy review!
                    job_id = new_id("job")
                    dispatch_id = str(uuid.uuid4())
                    title = Path(clean_filename).stem[:120] or "Screen Recording"
                    job_row = self.repo.insert_job(
                        {
                            "id": job_id,
                            "project_id": project_id,
                            "title": title,
                            "operation": "screen_dub",
                            "cinema_mode": None,
                            "storyboard_id": None,
                            "status": "queued",
                            "active_node": "analyze",
                            "progress": 10,
                            "stage_code": "QUEUED",
                            "stage_params": {},
                            "stage_text": "Screen recording uploaded; queued for multimodal analysis.",
                            "steps": default_dub_steps(),
                            "spec": {
                                "source_asset_id": asset_id,
                                "filename": clean_filename,
                                "source_duration_sec": probe["duration"],
                                "source_width": probe["width"],
                                "source_height": probe["height"],
                                "source_fps": probe["fps"],
                                "context": meta["context"],
                                "voice": meta["voice"],
                                "locale": meta["locale"],
                                "show_hud": meta["show_hud"],
                                "dub_phase": "analyze",
                            },
                            "shots": [],
                            "dub_plan": None,
                            "dispatch_id": dispatch_id,
                            "preview_asset_id": None,
                            "target_duration": probe["duration"],
                        },
                        conn,
                    )

                    accepted = {"ok": True, "job_ids": [job_id]}
                    self.repo.save_idempotency(
                        request_id=request_id,
                        method="POST",
                        canonical_path=canonical_path,
                        payload_sha256=payload_digest,
                        job_ids=[job_id],
                        response=accepted,
                        conn=conn,
                    )
                    conn.execute(
                        "UPDATE upload_sessions SET completed_job_id = ?, updated_at = ? WHERE upload_id = ?",
                        (job_id, utc_now_iso(), upload_id),
                    )
                    # P1-09: Persist project-independent immutable receipt so multi-chunk replay works even after project deletion!
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO upload_receipts(
                            upload_id, project_id, request_id, filename, total_chunks, total_size,
                            meta_json, chunk_hashes_json, response_json, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            upload_id, project_id, request_id, clean_filename, total_chunks, total_size,
                            json.dumps(meta, ensure_ascii=False), json.dumps(chunk_hashes),
                            json.dumps(accepted, ensure_ascii=False), utc_now_iso(),
                        ),
                    )

                    proj_row_updated = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
                    assert proj_row_updated is not None
                    proj_dto = self.repo._project_from_row(conn, proj_row_updated)
                    job_dto = project_job_public(job_row)
                    sse_events.append(("asset.updated", {"action": "upsert", "asset": asset_dto}))
                    sse_events.append(("job.updated", {"job": job_dto}))
                    sse_events.append(("project.updated", {"project": proj_dto}))
                    enqueued_job_id = job_id
                    cleanup_staging_dir = True

        # Post-commit filesystem cleanup (P1-10)
        if cleanup_staging_dir:
            shutil.rmtree(upload_dir, ignore_errors=True)
        if invalid_media_abort:
            raise ApiError(422, "INVALID_MEDIA", "Assembled upload is not a valid video recording.")
        if replay_resp is not None:
            return 202, replay_resp

        if self._publish_event is not None:
            for ev_name, ev_payload in sse_events:
                self._publish_event(ev_name, ev_payload)
        if enqueued_job_id and self._on_job_enqueued is not None:
            self._on_job_enqueued(enqueued_job_id)

        return 202, {"ok": True, "job_ids": [enqueued_job_id]}
