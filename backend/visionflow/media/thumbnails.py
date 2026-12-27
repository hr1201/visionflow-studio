from __future__ import annotations

import hashlib
import json
import os
import subprocess
import uuid
from pathlib import Path
from typing import Any

from visionflow.errors import ApiError

MAX_INPUT_IMAGE_BYTES = 20 * 1024 * 1024
MAX_STORED_IMAGE_BYTES = 9 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MAX_IMAGE_DIM = 8192


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(256 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


_SHA256_CACHE_MAX = 512
_SHA256_CACHE: dict[tuple[str, int, int, int, int], str] = {}


def file_sha256_cached(path: Path) -> str:
    """Stat-keyed SHA-256 cache for hot read projections; invalidated immediately on size/mtime/ctime/inode change."""
    resolved = path.resolve()
    st = resolved.stat()
    key = (str(resolved), int(st.st_ino), int(st.st_mtime_ns), int(st.st_ctime_ns), int(st.st_size))
    cached = _SHA256_CACHE.get(key)
    if cached is not None:
        return cached
    digest = file_sha256(resolved)
    if len(_SHA256_CACHE) >= _SHA256_CACHE_MAX:
        _SHA256_CACHE.clear()
    _SHA256_CACHE[key] = digest
    return digest


def safe_resolve_under(root: Path, rel_path: str) -> Path:
    root_res = root.resolve()
    candidate = (root_res / rel_path).resolve()
    try:
        candidate.relative_to(root_res)
    except ValueError as exc:
        raise ApiError(404, "ASSET_NOT_FOUND", "Managed media file not found.") from exc
    return candidate


def _detect_static_image_magic(raw: bytes) -> str | None:
    if len(raw) < 12:
        return None
    if raw[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return None


def normalize_reference_image(raw_bytes: bytes, dest_path: Path) -> dict[str, Any]:
    if len(raw_bytes) > MAX_INPUT_IMAGE_BYTES:
        raise ApiError(413, "PAYLOAD_TOO_LARGE", "Image input exceeds 20 MiB limit.")
    if _detect_static_image_magic(raw_bytes) is None:
        raise ApiError(422, "INVALID_IMAGE", "Only static JPEG, PNG, and WebP images are supported.")

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_in = dest_path.parent / f".in_{uuid.uuid4().hex[:8]}"
    tmp_out = dest_path.parent / f".out_{uuid.uuid4().hex[:8]}.jpg"
    tmp_in.write_bytes(raw_bytes)
    try:
        probe = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "stream=codec_type,width,height",
                "-of", "json", str(tmp_in),
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if probe.returncode != 0:
            raise ApiError(422, "INVALID_IMAGE", "Unable to probe image dimensions.")
        info = json.loads(probe.stdout or "{}")
        v_streams = [s for s in (info.get("streams") or []) if s.get("codec_type") == "video"]
        if not v_streams:
            raise ApiError(422, "INVALID_IMAGE", "File does not contain a valid image frame.")
        iw = int(v_streams[0].get("width") or 0)
        ih = int(v_streams[0].get("height") or 0)
        if iw <= 0 or ih <= 0 or iw > MAX_IMAGE_DIM or ih > MAX_IMAGE_DIM or (iw * ih) > MAX_IMAGE_PIXELS:
            raise ApiError(422, "INVALID_IMAGE", "Image dimensions exceed allowed limits.")

        conv = subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(tmp_in),
                "-vf", "scale='min(1600,iw)':'min(1600,ih)':force_original_aspect_ratio=decrease",
                "-frames:v", "1", "-q:v", "3", str(tmp_out),
            ],
            capture_output=True,
            text=True,
            timeout=45,
        )
        if conv.returncode != 0 or not tmp_out.is_file() or tmp_out.stat().st_size <= 64:
            raise ApiError(422, "INVALID_IMAGE", "Image normalization failed.")

        out_size = tmp_out.stat().st_size
        if out_size > MAX_STORED_IMAGE_BYTES:
            raise ApiError(413, "PAYLOAD_TOO_LARGE", "Normalized image exceeds 9 MiB storage limit.")

        probe2 = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "stream=codec_type,width,height",
                "-of", "json", str(tmp_out),
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        out_w, out_h = iw, ih
        if probe2.returncode == 0:
            s2 = [s for s in (json.loads(probe2.stdout or "{}").get("streams") or []) if s.get("codec_type") == "video"]
            if s2:
                out_w = int(s2[0].get("width") or iw)
                out_h = int(s2[0].get("height") or ih)

        os.replace(tmp_out, dest_path)
        return {
            "width": out_w,
            "height": out_h,
            "size_bytes": dest_path.stat().st_size,
            "sha256": file_sha256(dest_path),
            "mime_type": "image/jpeg",
        }
    finally:
        tmp_in.unlink(missing_ok=True)
        tmp_out.unlink(missing_ok=True)


def preserve_validated_reference_image(raw_bytes: bytes, dest_path: Path) -> dict[str, Any]:
    """P1-R7-06: Validate static JPEG/PNG/WebP reference image and store exact raw bytes to preserve ref_image_sha256."""
    if len(raw_bytes) > MAX_INPUT_IMAGE_BYTES:
        raise ApiError(413, "PAYLOAD_TOO_LARGE", "Image input exceeds 20 MiB limit.")
    mime = _detect_static_image_magic(raw_bytes)
    if mime is None:
        raise ApiError(422, "INVALID_IMAGE", "Only static JPEG, PNG, and WebP images are supported.")
    if len(raw_bytes) > MAX_STORED_IMAGE_BYTES:
        raise ApiError(413, "PAYLOAD_TOO_LARGE", "Image exceeds 9 MiB storage limit.")

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_in = dest_path.parent / f".preserve_{uuid.uuid4().hex[:8]}"
    tmp_in.write_bytes(raw_bytes)
    try:
        probe = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "stream=codec_type,width,height",
                "-of", "json", str(tmp_in),
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if probe.returncode != 0:
            raise ApiError(422, "INVALID_IMAGE", "Unable to probe image dimensions.")
        info = json.loads(probe.stdout or "{}")
        v_streams = [s for s in (info.get("streams") or []) if s.get("codec_type") == "video"]
        if not v_streams:
            raise ApiError(422, "INVALID_IMAGE", "File does not contain a valid image frame.")
        iw = int(v_streams[0].get("width") or 0)
        ih = int(v_streams[0].get("height") or 0)
        if iw <= 0 or ih <= 0 or iw > MAX_IMAGE_DIM or ih > MAX_IMAGE_DIM or (iw * ih) > MAX_IMAGE_PIXELS:
            raise ApiError(422, "INVALID_IMAGE", "Image dimensions exceed allowed limits.")
        os.replace(tmp_in, dest_path)
        return {
            "width": iw,
            "height": ih,
            "size_bytes": dest_path.stat().st_size,
            "sha256": file_sha256(dest_path),
            "mime_type": mime,
        }
    finally:
        tmp_in.unlink(missing_ok=True)


def extract_video_thumbnail(video_path: Path, dest_jpg: Path, start_offset: float = 0.0) -> bool:
    dest_jpg.parent.mkdir(parents=True, exist_ok=True)
    dur = 2.0
    try:
        pr = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if pr.returncode == 0 and pr.stdout.strip():
            dur = max(0.4, float(pr.stdout.strip()))
    except Exception:
        pass
    t_pick = min(max(0.1, dur - 0.15), start_offset + min(max(0.15, (dur - start_offset) * 0.25), 2.0))
    res = subprocess.run(
        ["ffmpeg", "-y", "-ss", f"{t_pick:.2f}", "-i", str(video_path), "-map", "0:V:0", "-frames:v", "1", "-q:v", "3", str(dest_jpg)],
        capture_output=True,
        text=True,
        timeout=45,
    )
    return res.returncode == 0 and dest_jpg.is_file() and dest_jpg.stat().st_size > 100


def extract_last_frame(video_path: Path, dest_jpg: Path) -> bool:
    dest_jpg.parent.mkdir(parents=True, exist_ok=True)
    dur = 2.0
    try:
        pr = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if pr.returncode == 0 and pr.stdout.strip():
            dur = max(0.2, float(pr.stdout.strip()))
    except Exception:
        pass
    seek_t = max(0.0, dur - 0.12)
    res = subprocess.run(
        ["ffmpeg", "-y", "-ss", f"{seek_t:.2f}", "-i", str(video_path), "-frames:v", "1", "-q:v", "2", str(dest_jpg)],
        capture_output=True,
        text=True,
        timeout=45,
    )
    if res.returncode == 0 and dest_jpg.is_file() and dest_jpg.stat().st_size > 100:
        return True
    res2 = subprocess.run(
        ["ffmpeg", "-y", "-i", str(video_path), "-frames:v", "1", "-q:v", "2", str(dest_jpg)],
        capture_output=True,
        text=True,
        timeout=45,
    )
    return res2.returncode == 0 and dest_jpg.is_file() and dest_jpg.stat().st_size > 100
