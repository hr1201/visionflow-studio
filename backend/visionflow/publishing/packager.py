from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Literal

from visionflow.media.ffmpeg import FFmpegError, probe_av_streams, render_letterbox_9_16

MAX_DOUYIN_VIDEO_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB
MIN_DOUYIN_DURATION_SEC = 0.5
MAX_DOUYIN_DURATION_SEC = 900.0  # 15 minutes
MIN_FREE_DISK_BYTES = 500 * 1024 * 1024  # 500 MiB


class PackageError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _validate_douyin_media_bounds(video_path: Path) -> dict[str, Any]:
    if not video_path.is_file():
        raise PackageError("DOUYIN_PACKAGE_FAILED", "Video file is missing.")
    size = video_path.stat().st_size
    if size <= 0 or size > MAX_DOUYIN_VIDEO_BYTES:
        raise PackageError("DOUYIN_PACKAGE_FAILED", "Video size is outside Douyin limits.")
    info = probe_av_streams(video_path)
    if not info.get("valid_video") or info.get("probe_error"):
        raise PackageError("DOUYIN_PACKAGE_FAILED", "Video failed FFprobe validation.")
    dur = float(info.get("duration") or 0.0)
    if dur < MIN_DOUYIN_DURATION_SEC or dur > MAX_DOUYIN_DURATION_SEC:
        raise PackageError("DOUYIN_PACKAGE_FAILED", "Video duration is outside Douyin limits.")
    return info


def ensure_douyin_disk_space(src_path: Path, data_dir: Path, *, multiplier: int = 2) -> None:
    """P1 #6: Disk-space preflight enforced before allocating any packaged OR staged upload copy."""
    src_size = src_path.stat().st_size
    required_free = max(MIN_FREE_DISK_BYTES, max(1, int(multiplier)) * src_size)
    usage = shutil.disk_usage(data_dir)
    free_bytes = int(usage.free if hasattr(usage, "free") else usage[2])
    if free_bytes < required_free:
        raise PackageError("DOUYIN_DISK_LOW", "Insufficient free disk space to prepare video for Douyin.")


def package_video_for_douyin(
    src_path: Path,
    dest_path: Path,
    *,
    framing: Literal["original", "letterbox_9_16"],
    data_dir: Path,
    cancel_proc_hook: Any | None = None,
) -> Path:
    """Validate media and optionally package into a safe-area 1080x1920 9:16 cinema letterbox MP4."""
    info = _validate_douyin_media_bounds(src_path)
    if framing == "original":
        return src_path

    w = int(info.get("width") or 0)
    h = int(info.get("height") or 0)
    if h > w > 0 and abs((w / h) - (9.0 / 16.0)) <= 0.05:
        return src_path

    # Disk-space preflight before allocating a transcoded copy
    ensure_douyin_disk_space(src_path, data_dir, multiplier=2)

    try:
        render_letterbox_9_16(src_path, dest_path, cancel_proc_hook=cancel_proc_hook)
    except FFmpegError as exc:
        dest_path.unlink(missing_ok=True)
        raise PackageError("DOUYIN_PACKAGE_FAILED", str(exc)) from exc

    try:
        _validate_douyin_media_bounds(dest_path)
    except PackageError:
        dest_path.unlink(missing_ok=True)
        raise
    return dest_path
