from __future__ import annotations

from typing import Any

UNRESOLVED_PUBLISH_STATUSES: tuple[str, ...] = (
    "queued",
    "preparing",
    "uploading",
    "submitting",
    "needs_reconciliation",
)

ACTIVE_PUBLISH_STATUSES: tuple[str, ...] = (
    "queued",
    "preparing",
    "uploading",
    "submitting",
)

CANCELLABLE_PUBLISH_STATUSES: tuple[str, ...] = (
    "queued",
    "preparing",
    "uploading",
)

TERMINAL_PUBLISH_STATUSES: tuple[str, ...] = (
    "done",
    "failed",
    "cancelled",
)

PUBLISH_STAGE_CODES: frozenset[str] = frozenset(
    {
        "QUEUED",
        "PREPARING_MEDIA",
        "CHECKING_SESSION",
        "DOUYIN_UPLOADING_VIDEO",
        "DOUYIN_FILLING_METADATA",
        "DOUYIN_AWAITING_SUBMIT_AUTH",
        "DOUYIN_SUBMITTING",
        "DONE",
        "NEEDS_RECONCILIATION",
        "FAILED",
        "CANCELLED",
    }
)

SAFE_STAGE_TEXTS: dict[str, str] = {
    "QUEUED": "Queued for Douyin publishing.",
    "PREPARING_MEDIA": "Validating and packaging video media.",
    "CHECKING_SESSION": "Verifying Douyin Creator Center login session.",
    "DOUYIN_UPLOADING_VIDEO": "Uploading video to Douyin Creator Center.",
    "DOUYIN_FILLING_METADATA": "Filling title, description, hashtags, and publish options.",
    "DOUYIN_AWAITING_SUBMIT_AUTH": "Confirming submission authorization fence.",
    "DOUYIN_SUBMITTING": "Submitting release on Douyin Creator Center.",
    "DONE": "Published to Douyin Creator Center.",
    "NEEDS_RECONCILIATION": "Submission outcome uncertain; verify in Douyin Creator Center and reconcile.",
    "FAILED": "Douyin publishing failed.",
    "CANCELLED": "Douyin publishing cancelled.",
}

SAFE_PUBLISH_ERROR_MESSAGES: dict[str, str] = {
    "DOUYIN_DISABLED": "Douyin publishing is disabled on this server.",
    "DOUYIN_AUTH_REQUIRED": "Douyin publishing requires VF_ACCESS_TOKEN authentication to be enabled.",
    "DOUYIN_RUNTIME_UNAVAILABLE": "Playwright or Chromium runtime is not available on this server.",
    "BROWSER_BUSY": "Another browser session is currently active; retry once it finishes.",
    "ACCOUNT_BUSY": "This Douyin account has an active login, verification, or publish task.",
    "PUBLISH_BUSY": "Cannot modify or delete while an active or reconciling publish job exists.",
    "ACCOUNT_NOT_FOUND": "Douyin account was not found.",
    "ACCOUNT_NOT_READY": "Douyin account session is not ready; verify or re-scan QR login first.",
    "ACCOUNT_IDENTITY_MISMATCH": "Scanned or active Douyin account identity does not match the bound account.",
    "LOGIN_SESSION_NOT_FOUND": "Douyin login session was not found or has expired.",
    "PUBLISH_JOB_NOT_FOUND": "Publish job was not found.",
    "PUBLISH_CONFLICT_UNRESOLVED": "An active or reconciling publish attempt already exists for this release and account.",
    "INVALID_SCHEDULE_TIME": "Schedule time must be minute-aligned and between 2 hours 5 minutes and 14 days in the future.",
    "CANNOT_CANCEL_SUBMITTING": "Cannot cancel after final submission authorization has been granted.",
    "PUBLISH_ALREADY_TERMINAL": "Publish job is already in a terminal or reconciling state.",
    "PUBLISH_NOT_RECONCILING": "Publish job is not awaiting reconciliation.",
    "PUBLISH_WORKER_STILL_ACTIVE": "Previous publish worker has not yet been confirmed quiescent; wait before unlocking retry.",
    "MEDIA_REVISION_MISMATCH": "Requested media revision does not match the current verified release.",
    "RELEASE_NOT_READY": "Release media is missing, unverified, or quarantined.",
    "DOUYIN_LOGIN_EXPIRED": "Douyin Creator Center login session expired; scan QR code or import cookies again.",
    "INVALID_SESSION_DATA": "Session or cookie format is invalid or contains no valid Douyin cookies.",
    "DOUYIN_VERIFICATION_REQUIRED": "Douyin requested SMS or security verification; inspect screenshot and verify manually.",
    "DOUYIN_SCHEDULE_EXPIRED": "Scheduled publish time moved inside the minimum lead window before upload completed.",
    "DOUYIN_UPLOAD_FAILED": "Uploading video to Douyin Creator Center failed.",
    "DOUYIN_SELECTOR_CHANGED": "Douyin Creator Center page structure changed and could not be matched.",
    "DOUYIN_TIMEOUT": "Douyin publishing timed out before completion.",
    "DOUYIN_PACKAGE_FAILED": "Packaging video for Douyin failed or exceeded platform limits.",
    "DOUYIN_DISK_LOW": "Insufficient free disk space to package video for Douyin.",
    "NEEDS_RECONCILIATION": "Final submission outcome is uncertain; verify in Douyin Creator Center and reconcile.",
    "RECONCILED_NOT_PUBLISHED": "Operator confirmed the video was not published on Douyin.",
    "WORKER_INTERRUPTED": "Publish worker was interrupted before submission authorization.",
    "PUBLISH_CANCELLED": "Publish job was cancelled before final submission.",
}


def safe_publish_error_text(error_code: str | None) -> str | None:
    if not error_code:
        return None
    return SAFE_PUBLISH_ERROR_MESSAGES.get(error_code, "Douyin publishing failed.")


def safe_stage_text(stage_code: str) -> str:
    return SAFE_STAGE_TEXTS.get(stage_code, "Processing Douyin publish request.")


def project_publish_account_public(row: dict[str, Any]) -> dict[str, Any]:
    """Strict public DTO for PublishAccount — NEVER exposes storage_rel_path or secrets."""
    return {
        "id": str(row["id"]),
        "platform": str(row["platform"]),
        "label": str(row["label"]),
        "platform_uid": str(row["platform_uid"]),
        "platform_nickname": row.get("platform_nickname"),
        "status": str(row["status"]),
        "state_revision": int(row.get("state_revision") or 1),
        "last_verified_at": row.get("last_verified_at"),
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
    }


def project_publish_job_public(row: dict[str, Any]) -> dict[str, Any]:
    """Strict public DTO for PublishJob — strips packaged/screenshot paths, digests, PIDs, and leases."""
    has_shot = bool(str(row.get("screenshot_rel_path") or "").strip())
    rev = int(row.get("state_revision") or 1)
    pid = str(row["id"])
    err_code = row.get("error_code")
    hashtags_raw = row.get("hashtags")
    hashtags = [str(x) for x in hashtags_raw] if isinstance(hashtags_raw, list) else []
    return {
        "id": pid,
        "platform": str(row["platform"]),
        "project_id": str(row["project_id"]),
        "source_job_id": str(row["source_job_id"]),
        "source_media_revision": int(row["source_media_revision"]),
        "account_id": str(row["account_id"]),
        "account_label": str(row["account_label"]),
        "mode": str(row["mode"]),
        "schedule_at": row.get("schedule_at"),
        "framing": str(row["framing"]),
        "title": str(row["title"]),
        "description": str(row.get("description") or ""),
        "hashtags": hashtags,
        "status": str(row["status"]),
        "progress": max(0, min(100, int(row.get("progress") or 0))),
        "stage_code": str(row.get("stage_code") or "QUEUED"),
        "stage_text": safe_stage_text(str(row.get("stage_code") or "QUEUED")),
        "has_diagnostic_screenshot": has_shot,
        "screenshot_url": f"/api/publish/jobs/{pid}/screenshot?v={rev}" if has_shot else None,
        "remote_item_id": row.get("remote_item_id"),
        "error_code": err_code,
        "error": safe_publish_error_text(err_code),
        "reconciled_at": row.get("reconciled_at"),
        "reconcile_outcome": row.get("reconcile_outcome"),
        "reconcile_note": row.get("reconcile_note"),
        "state_revision": rev,
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
    }
