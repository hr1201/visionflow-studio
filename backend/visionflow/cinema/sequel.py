from __future__ import annotations

import os
import shutil
from pathlib import Path

from visionflow.errors import ApiError
from visionflow.media.ffmpeg import probe_av_streams


def isolate_parent_media(src_path: Path, dst_path: Path) -> Path:
    """Create an immutable hardlink (falling back to copy2) isolating parent media for sequel jobs."""
    if not src_path.is_file():
        raise ApiError(409, "PARENT_NOT_EXTENDABLE", "Parent published media file is missing.")
    info = probe_av_streams(src_path)
    if not info["valid_video"]:
        raise ApiError(409, "PARENT_NOT_EXTENDABLE", "Parent media failed video stream validation.")

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists():
        dst_path.unlink(missing_ok=True)
    try:
        os.link(src_path, dst_path)
    except OSError:
        shutil.copy2(src_path, dst_path)

    if not dst_path.is_file() or not probe_av_streams(dst_path)["valid_video"]:
        dst_path.unlink(missing_ok=True)
        raise ApiError(500, "INTERNAL_ERROR", "Failed to isolate parent media for sequel.")
    return dst_path
