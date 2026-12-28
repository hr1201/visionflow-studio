from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from visionflow.db.database import _extract_spec_source_asset_id, verify_screen_dub_output
from visionflow.errors import ApiError
from visionflow.media.ffmpeg import probe_av_streams
from visionflow.media.thumbnails import file_sha256, safe_resolve_under


def verify_publishable_release(
    conn: sqlite3.Connection,
    data_dir: Path,
    job_row: dict[str, Any],
    *,
    expected_media_revision: int,
) -> dict[str, Any]:
    """Authoritative release provenance verification shared by draft-copy, admission, and worker pre-upload.

    Verifies exact media_revision pinning, project ownership, final_video kind, on-disk integrity (SHA-256 + FFprobe),
    AND authoritative screen_dub_publications provenance for screen_dub jobs.
    """
    actual_rev = int(job_row.get("media_revision") or 0)
    if actual_rev < 1 or actual_rev != int(expected_media_revision):
        raise ApiError(
            409,
            "MEDIA_REVISION_MISMATCH",
            "Requested media revision does not match the current verified release.",
            {"current_media_revision": actual_rev},
        )

    out_asset_id = str(job_row.get("output_asset_id") or "").strip()
    if not out_asset_id:
        raise ApiError(409, "RELEASE_NOT_READY", "Release media is missing, unverified, or quarantined.")

    project_id = str(job_row["project_id"])
    asset = conn.execute("SELECT * FROM assets WHERE id = ?", (out_asset_id,)).fetchone()
    if asset is None or str(asset["project_id"] or "") != project_id or str(asset["kind"]) != "final_video":
        raise ApiError(409, "RELEASE_NOT_READY", "Release media is missing, unverified, or quarantined.")

    if str(job_row.get("operation") or "") == "screen_dub":
        pub_row = conn.execute(
            """
            SELECT asset_id, source_asset_id, media_revision
            FROM screen_dub_publications
            WHERE asset_id = ? AND job_id = ? AND project_id = ? AND media_revision = ?
            """,
            (out_asset_id, str(job_row["id"]), project_id, actual_rev),
        ).fetchone()
        if pub_row is None:
            raise ApiError(409, "RELEASE_NOT_READY", "Release media is missing, unverified, or quarantined.")
        spec_src_id = _extract_spec_source_asset_id(job_row.get("spec")) or str(pub_row["source_asset_id"] or "").strip()
        if (
            not spec_src_id
            or spec_src_id != str(pub_row["source_asset_id"] or "").strip()
            or verify_screen_dub_output(
                conn,
                project_id=project_id,
                output_asset_id=out_asset_id,
                media_revision=actual_rev,
                spec_source_asset_id=spec_src_id,
                data_dir=data_dir,
                use_cache=False,
            )
            != "verified"
        ):
            raise ApiError(409, "RELEASE_NOT_READY", "Release media is missing, unverified, or quarantined.")

    try:
        abs_path = safe_resolve_under(data_dir, str(asset["rel_path"]))
    except Exception as exc:
        raise ApiError(409, "RELEASE_NOT_READY", "Release media is missing, unverified, or quarantined.") from exc

    if not abs_path.is_file() or abs_path.is_symlink():
        raise ApiError(409, "RELEASE_NOT_READY", "Release media is missing, unverified, or quarantined.")

    expected_sha = str(asset["sha256"] or "").strip().lower()
    actual_sha = file_sha256(abs_path).lower()
    if not expected_sha or actual_sha != expected_sha:
        raise ApiError(409, "RELEASE_NOT_READY", "Release media is missing, unverified, or quarantined.")

    info = probe_av_streams(abs_path)
    if not info.get("valid_video") or info.get("probe_error"):
        raise ApiError(409, "RELEASE_NOT_READY", "Release media is missing, unverified, or quarantined.")

    return {
        "asset_id": out_asset_id,
        "abs_path": abs_path,
        "rel_path": str(asset["rel_path"]),
        "sha256": actual_sha,
        "size_bytes": int(abs_path.stat().st_size),
        "duration_sec": float(info["duration"]),
        "width": int(info["width"]),
        "height": int(info["height"]),
    }
