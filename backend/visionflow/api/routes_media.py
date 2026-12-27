from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Iterator

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from visionflow.api.auth import AuthManager, create_auth_dependency
from visionflow.config import AppConfig
from visionflow.db.database import is_asset_media_accessible
from visionflow.db.repositories import Repository
from visionflow.errors import ApiError
from visionflow.media.thumbnails import safe_resolve_under

RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
CHUNK_READ_SIZE = 256 * 1024
SPOOL_MEMORY_LIMIT = 8 * 1024 * 1024


def _parse_single_range(header_val: str, total_size: int) -> tuple[int, int]:
    raw = header_val.strip()
    if "," in raw:
        raise ApiError(400, "INVALID_RANGE", "Multiple byte ranges are not supported.")
    m = RANGE_RE.match(raw)
    if not m:
        raise ApiError(400, "INVALID_RANGE", "Malformed Range header.")
    start_s, end_s = m.group(1), m.group(2)
    if not start_s and not end_s:
        raise ApiError(400, "INVALID_RANGE", "Malformed Range header.")
    if total_size <= 0:
        raise ApiError(
            416,
            "RANGE_NOT_SATISFIABLE",
            "Requested range is not satisfiable.",
            headers={"Content-Range": "bytes */0"},
        )

    if not start_s:
        suffix_len = int(end_s)
        if suffix_len <= 0:
            raise ApiError(
                416,
                "RANGE_NOT_SATISFIABLE",
                "Requested range is not satisfiable.",
                headers={"Content-Range": f"bytes */{total_size}"},
            )
        start = max(0, total_size - suffix_len)
        end = total_size - 1
    else:
        start = int(start_s)
        if start >= total_size:
            raise ApiError(
                416,
                "RANGE_NOT_SATISFIABLE",
                "Requested range is not satisfiable.",
                headers={"Content-Range": f"bytes */{total_size}"},
            )
        if end_s:
            end = int(end_s)
            if end < start:
                raise ApiError(400, "INVALID_RANGE", "Range end precedes start.")
            end = min(end, total_size - 1)
        else:
            end = total_size - 1
    return start, end


def _iter_spool_range(spool: Any, start: int, end: int, cleanup_path: Path | None = None) -> Iterator[bytes]:
    """P0-R15-03 & P0-R16-03: Deliver ONLY previously verified immutable bytes from an isolated private snapshot,
    immune to pathname replacement or in-place overwrites before or after response construction.
    """
    try:
        remaining = end - start + 1
        spool.seek(start)
        while remaining > 0:
            chunk = spool.read(min(CHUNK_READ_SIZE, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk
    finally:
        try:
            spool.close()
        except Exception:
            pass
        if cleanup_path is not None:
            try:
                cleanup_path.unlink(missing_ok=True)
            except Exception:
                pass


def build_media_router(
    config: AppConfig,
    repo: Repository,
    auth: AuthManager,
) -> APIRouter:
    auth_dep = Depends(create_auth_dependency(auth))
    router = APIRouter(prefix="/api/media", tags=["media"], dependencies=[auth_dep])

    @router.get("/{asset_id}")
    def stream_media(asset_id: str, request: Request) -> StreamingResponse:
        is_dub_derivative = False
        with repo.db.read() as conn:
            row = repo.get_asset_row(asset_id, conn=conn)
            if row is None:
                raise ApiError(404, "ASSET_NOT_FOUND", "Asset not found.")
            if row["project_id"] is not None and str(row["kind"] or "") in ("final_video", "thumbnail"):
                prow = conn.execute("SELECT type FROM projects WHERE id = ? LIMIT 1", (row["project_id"],)).fetchone()
                is_dub_derivative = prow is not None and prow["type"] == "screen_dub"
        path = safe_resolve_under(config.data_dir, str(row["rel_path"]))
        if not path.is_file():
            raise ApiError(404, "ASSET_NOT_FOUND", "Stored media file is missing.")

        mime_type = str(row["mime_type"] or "application/octet-stream")
        base_headers = {
            "Accept-Ranges": "bytes",
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        }
        range_header = request.headers.get("range")

        if is_dub_derivative:
            # P0-R16-03: Snapshot FIRST into a private immutable file, run digest + FFprobe + stream-hash verification
            # exclusively against THAT snapshot, and stream full (200) or Range (206) bytes ONLY from that exact snapshot!
            fd, snap_name = tempfile.mkstemp(prefix="vf_media_", suffix=path.suffix or ".bin")
            snap_path = Path(snap_name)
            snap_fh: Any = None
            try:
                hasher = hashlib.sha256()
                total_size = 0
                with os.fdopen(fd, "wb") as wf, open(path, "rb") as rf:
                    while True:
                        chunk = rf.read(CHUNK_READ_SIZE)
                        if not chunk:
                            break
                        hasher.update(chunk)
                        wf.write(chunk)
                        total_size += len(chunk)
                snap_sha = hasher.hexdigest()

                with repo.db.read() as conn:
                    fresh_row = repo.get_asset_row(asset_id, conn=conn)
                    expected_sha = str(fresh_row["sha256"] or "").strip().lower() if fresh_row is not None else ""
                    if (
                        fresh_row is None
                        or len(expected_sha) != 64
                        or snap_sha != expected_sha
                        or not is_asset_media_accessible(
                            conn,
                            fresh_row,
                            data_dir=config.data_dir,
                            use_cache=False,
                            override_asset_path=snap_path,
                            override_asset_sha256=snap_sha,
                        )
                    ):
                        raise ApiError(404, "ASSET_NOT_FOUND", "Asset not found.")

                if range_header is None:
                    headers = {**base_headers, "Content-Length": str(total_size)}
                    if total_size <= 0:
                        snap_path.unlink(missing_ok=True)
                        return StreamingResponse(iter(()), status_code=200, media_type=mime_type, headers=headers)
                    snap_fh = open(snap_path, "rb")
                    return StreamingResponse(
                        _iter_spool_range(snap_fh, 0, total_size - 1, cleanup_path=snap_path),
                        status_code=200,
                        media_type=mime_type,
                        headers=headers,
                    )

                start, end = _parse_single_range(range_header, total_size)
                content_len = end - start + 1
                headers = {
                    **base_headers,
                    "Content-Range": f"bytes {start}-{end}/{total_size}",
                    "Content-Length": str(content_len),
                }
                snap_fh = open(snap_path, "rb")
                return StreamingResponse(
                    _iter_spool_range(snap_fh, start, end, cleanup_path=snap_path),
                    status_code=206,
                    media_type=mime_type,
                    headers=headers,
                )
            except Exception:
                if snap_fh is not None:
                    try:
                        snap_fh.close()
                    except Exception:
                        pass
                try:
                    snap_path.unlink(missing_ok=True)
                except Exception:
                    pass
                raise

        spool = tempfile.SpooledTemporaryFile(max_size=SPOOL_MEMORY_LIMIT, mode="w+b")
        try:
            total_size = 0
            with open(path, "rb") as fh:
                while True:
                    chunk = fh.read(CHUNK_READ_SIZE)
                    if not chunk:
                        break
                    spool.write(chunk)
                    total_size += len(chunk)

            if range_header is None:
                headers = {**base_headers, "Content-Length": str(total_size)}
                if total_size <= 0:
                    spool.close()
                    return StreamingResponse(iter(()), status_code=200, media_type=mime_type, headers=headers)
                return StreamingResponse(
                    _iter_spool_range(spool, 0, total_size - 1),
                    status_code=200,
                    media_type=mime_type,
                    headers=headers,
                )

            start, end = _parse_single_range(range_header, total_size)
            content_len = end - start + 1
            headers = {
                **base_headers,
                "Content-Range": f"bytes {start}-{end}/{total_size}",
                "Content-Length": str(content_len),
            }
            return StreamingResponse(
                _iter_spool_range(spool, start, end),
                status_code=206,
                media_type=mime_type,
                headers=headers,
            )
        except Exception:
            try:
                spool.close()
            except Exception:
                pass
            raise

    return router
