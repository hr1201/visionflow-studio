from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from visionflow.cinema.native_runner import (
    classify_cinema_billing_evidence,
    evaluate_authorized_generation_budget,
    evaluate_resume_mode,
    has_cloud_checkpoint,
)
from visionflow.dubbing.vision_analyzer import is_stored_dub_plan_valid, make_unique_bounded_id

FORBIDDEN_PRIVATE_KEYS = frozenset(
    {
        "muse_task_id",
        "submission_phase",
        "dispatch_id",
        "dispatch_claimed_at",
        "worker_owner",
        "claimed_dispatches",
        "claimed_dispatches_json",
        "selected_resume_mode",
        "generation_fingerprint",
        "pending_generation_fingerprint",
        "post_generation_billing_evidence",
        "reconciliation_required",
        "clip_digest",
        "completed_task_id",
        "clip_file",
        "image_file",
        "video_url",
        "source_file",
        "video_fallback",
        "rel_path",
        "sha256",
        "source_sha256",
        "spec_json",
        "shots_json",
        "api_key",
        "access_token",
    }
)
ALLOWED_PARAM_KEYS = frozenset(
    {"total_reels", "duration_sec", "reel", "retry_after_sec", "step", "total_steps", "progress", "privacy_count", "step_count", "count", "error_code"}
)
_PARENT_FILE_KEY_RE = re.compile(r"^parent_.*_file$")

CINEMA_NODE_ORDER = ("plan", "script", "images", "video", "audio", "render")
DUB_NODE_ORDER = ("upload", "analyze", "review", "audio", "render")

# P1-05: Authoritative static public error catalog enforced at the DTO projection boundary!
PUBLIC_ERROR_MESSAGES: dict[str, str] = {
    "SCRIPT_FAILED": "Storyboard script generation failed.",
    "IMAGE_GENERATION_FAILED": "Keyframe image generation failed.",
    "VIDEO_SUBMISSION_FAILED": "Video generation request was rejected by the provider.",
    "NEEDS_RECONCILIATION": "Submission outcome is uncertain; manual verification is required before retrying.",
    "TASK_EXPIRED": "The upstream video task expired before media could be retrieved.",
    "REMOTE_FAILED": "The upstream video provider reported a task failure.",
    "VIDEO_DOWNLOAD_FAILED": "Failed to download generated video media.",
    "CHECKPOINT_INVALID": "Local checkpoint failed integrity or input-fingerprint verification.",
    "CHECKPOINT_MISSING": "Required checkpoint data is missing for this recovery mode.",
    "RESUME_MODE_BOUNDARY": "Cloud recovery completed available tasks; explicit authorization is required to generate remaining reels.",
    "PARENT_MEDIA_INVALID": "Isolated parent media is missing or invalid.",
    "MEDIA_PROBE_FAILED": "Media file failed stream validation.",
    "SCREEN_ANALYSIS_FAILED": "Screen recording analysis failed.",
    "PRIVACY_SCAN_FAILED": "Privacy scan failed across all configured vision providers; configure a vision provider and reanalyze.",
    "TTS_FAILED": "Narration audio synthesis failed.",
    "RENDER_FAILED": "Video rendering failed.",
    "PUBLISH_FAILED": "Failed to publish output media.",
    "WORKER_INTERRUPTED": "Worker interrupted before completion; inspect state before resuming.",
    "PROVIDER_UNCONFIGURED": "Required AI provider is not configured.",
    "PROVIDER_UNAVAILABLE": "Upstream AI provider is currently unavailable.",
    "PROVIDER_RATE_LIMITED": "Upstream AI provider rate limit reached.",
    "PROVIDER_TIMEOUT": "Upstream AI provider request timed out.",
    "INTERNAL_ERROR": "An unexpected internal execution error occurred.",
}

_SENSITIVE_TEXT_RE = re.compile(r"(https?://\S+|[A-Za-z]:\\[^\s]+|/(?:var|opt|etc|home|tmp|Users)/[^\s]+|Bearer\s+\S+|AIza[0-9A-Za-z_-]{10,}|sk-[0-9A-Za-z_-]{10,})", re.I)
_SAFE_ASSET_ID_RE = re.compile(r"\A[A-Za-z0-9_-]{1,128}\Z")


def _safe_asset_id(val: Any) -> str | None:
    """P1-R5-03: Accept ONLY actual safe identifier strings before interpolating into /api/media/{id}."""
    if not isinstance(val, str):
        return None
    s = val.strip()
    if not s or not _SAFE_ASSET_ID_RE.fullmatch(s):
        return None
    return s


def _safe_optional_float(val: Any) -> float | None:
    import math
    if isinstance(val, bool) or val is None:
        return None
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _safe_optional_int(val: Any) -> int | None:
    import math
    if isinstance(val, bool) or val is None:
        return None
    try:
        fv = float(val)
        return int(fv) if math.isfinite(fv) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _safe_str(val: Any, *, default: str = "", max_len: int = 240, strip_sensitive: bool = True) -> str:
    """P1-R4-06: Accept ONLY actual strings; NEVER stringify dicts/lists that could expose embedded secrets!"""
    if not isinstance(val, str):
        return default
    s = val.strip()
    if not s:
        return default
    if strip_sensitive and _SENSITIVE_TEXT_RE.search(s):
        return default
    return s[:max_len]


def _safe_float(val: Any, default: float = 0.0) -> float:
    import math
    if isinstance(val, bool) or val is None:
        return default
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    import math
    if isinstance(val, bool) or val is None:
        return default
    try:
        fv = float(val)
        return int(fv) if math.isfinite(fv) else default
    except (TypeError, ValueError, OverflowError):
        return default


def sanitize_public_error_code(raw_code: Any) -> str:
    code = _safe_str(raw_code, default="INTERNAL_ERROR", max_len=64, strip_sensitive=False)
    return code if code in PUBLIC_ERROR_MESSAGES else "INTERNAL_ERROR"


def sanitize_public_stage_text(raw_text: Any, stage_code: str, error_code: str | None) -> str:
    if error_code is not None:
        return PUBLIC_ERROR_MESSAGES.get(error_code, "Job execution failed.")
    return _safe_str(raw_text, default=stage_code, max_len=240, strip_sensitive=True)


def is_private_key(key: str) -> bool:
    return key in FORBIDDEN_PRIVATE_KEYS or bool(_PARENT_FILE_KEY_RE.match(key))


def strip_private_fields(obj: Any) -> Any:
    """Recursively remove every contract-prohibited internal/private key from public payloads."""
    if isinstance(obj, dict):
        return {k: strip_private_fields(v) for k, v in obj.items() if not is_private_key(str(k))}
    if isinstance(obj, list):
        return [strip_private_fields(item) for item in obj]
    return obj


def canonical_payload_sha256(payload: Any) -> str:
    """Deterministic SHA-256 over canonical JSON (sorted object keys, preserved array order)."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def make_step(
    node: str,
    *,
    status: str = "pending",
    progress: int = 0,
    detail_code: str = "PENDING",
    detail_params: dict[str, Any] | None = None,
    detail: str = "",
) -> dict[str, Any]:
    return {
        "node": node,
        "status": status,
        "progress": max(0, min(100, int(progress))),
        "detail_code": detail_code,
        "detail_params": dict(detail_params or {}),
        "detail": detail,
    }


def default_cinema_steps(cinema_mode: str = "native_extend", *, approved_blueprint: bool = False) -> list[dict[str, Any]]:
    images_step = (
        make_step("images", status="skipped", progress=100, detail_code="SKIPPED", detail="Native mode skips keyframe images")
        if cinema_mode == "native_extend"
        else make_step("images", status="pending", progress=0, detail_code="PENDING")
    )
    script_step = (
        make_step("script", status="done", progress=100, detail_code="APPROVED_BLUEPRINT", detail="Using approved storyboard")
        if approved_blueprint
        else make_step("script", status="pending", progress=0, detail_code="PENDING")
    )
    return [
        make_step("plan", status="pending", progress=0, detail_code="PENDING"),
        script_step,
        images_step,
        make_step("video", status="pending", progress=0, detail_code="PENDING"),
        make_step("audio", status="pending", progress=0, detail_code="PENDING"),
        make_step("render", status="pending", progress=0, detail_code="PENDING"),
    ]


def default_dub_steps() -> list[dict[str, Any]]:
    return [
        make_step("upload", status="done", progress=100, detail_code="SOURCE_UPLOADED", detail="Source video uploaded"),
        make_step("analyze", status="pending", progress=0, detail_code="PENDING"),
        make_step("review", status="pending", progress=0, detail_code="PENDING"),
        make_step("audio", status="pending", progress=0, detail_code="PENDING"),
        make_step("render", status="pending", progress=0, detail_code="PENDING"),
    ]


def sanitize_params(raw_params: Any) -> dict[str, str | int | float | bool | None]:
    """P1-R3-06: Explicit Contract §8.3 allowlist for stage_params and step detail_params."""
    if not isinstance(raw_params, dict):
        return {}
    out: dict[str, str | int | float | bool | None] = {}
    for k, v in raw_params.items():
        ks = str(k)
        if ks not in ALLOWED_PARAM_KEYS:
            continue
        if v is None or isinstance(v, (bool, int, float)):
            out[ks] = v
        elif isinstance(v, str):
            out[ks] = sanitize_public_error_code(v) if ks == "error_code" else ("" if _SENSITIVE_TEXT_RE.search(v) else v[:64])
    return out


def sanitize_public_dub_plan(raw_plan: Any) -> dict[str, Any] | None:
    """P1-R3-06, P1-R4-06, P1-R5-03, P1-R7-04 & P1-R9-03: Explicit nested Contract §3.5 allowlist with strict list-type guards."""
    if not isinstance(raw_plan, dict):
        return None
    sa_id = _safe_asset_id(raw_plan.get("source_asset_id")) or ""
    raw_priv = raw_plan.get("privacy_items")
    raw_cuts = raw_plan.get("cuts")
    raw_steps = raw_plan.get("steps")
    priv_src = raw_priv if isinstance(raw_priv, list) else []
    cuts_src = raw_cuts if isinstance(raw_cuts, list) else []
    steps_src = raw_steps if isinstance(raw_steps, list) else []
    seen_p_ids: set[str] = set()
    priv_items: list[dict[str, Any]] = []
    for idx, p in enumerate(priv_src, 1):
        if not isinstance(p, dict):
            continue
        safe_pid_raw = _safe_str(p.get("id"), default="", max_len=256)
        pid = make_unique_bounded_id(safe_pid_raw, f"p{idx}", seen_p_ids, max_len=64)
        priv_items.append(
            {
                "id": pid,
                "label": _safe_str(p.get("label"), default="", max_len=120, strip_sensitive=False),
                "action": p.get("action") if p.get("action") in ("mosaic", "blur", "cut", "ignore") else "mosaic",
                "start_sec": _safe_float(p.get("start_sec"), 0.0),
                "end_sec": _safe_float(p.get("end_sec"), 0.0),
                "x": _safe_float(p.get("x"), 0.0),
                "y": _safe_float(p.get("y"), 0.0),
                "width": _safe_float(p.get("width"), 0.0),
                "height": _safe_float(p.get("height"), 0.0),
            }
        )
    seen_s_ids: set[str] = set()
    step_items: list[dict[str, Any]] = []
    for idx, s in enumerate(steps_src, 1):
        if not isinstance(s, dict):
            continue
        safe_sid_raw = _safe_str(s.get("id"), default="", max_len=256)
        sid = make_unique_bounded_id(safe_sid_raw, f"s{idx}", seen_s_ids, max_len=64)
        step_items.append(
            {
                "id": sid,
                "title": _safe_str(s.get("title"), default="", max_len=120, strip_sensitive=False),
                "narration": _safe_str(s.get("narration"), default="", max_len=2000, strip_sensitive=False),
                "start_sec": _safe_float(s.get("start_sec"), 0.0),
                "end_sec": _safe_float(s.get("end_sec"), 0.0),
            }
        )
    return {
        "source_asset_id": sa_id,
        "source_url": f"/api/media/{sa_id}" if sa_id else "",
        "source_duration_sec": _safe_float(raw_plan.get("source_duration_sec"), 0.0),
        "source_width": _safe_int(raw_plan.get("source_width"), 0),
        "source_height": _safe_int(raw_plan.get("source_height"), 0),
        "source_fps": _safe_float(raw_plan.get("source_fps"), 24.0),
        "context": _safe_str(raw_plan.get("context"), default="", max_len=4000, strip_sensitive=False),
        "voice": _safe_str(raw_plan.get("voice"), default="zh-CN-XiaoxiaoNeural", max_len=120),
        "locale": "en-US" if raw_plan.get("locale") == "en-US" else "zh-CN",
        "show_hud": bool(raw_plan.get("show_hud", True)),
        "privacy_items": priv_items,
        "cuts": [
            {"start_sec": _safe_float(c.get("start_sec"), 0.0), "end_sec": _safe_float(c.get("end_sec"), 0.0)}
            for c in cuts_src
            if isinstance(c, dict)
        ],
        "steps": step_items,
    }


def normalize_steps(raw_steps: Any, operation: str) -> list[dict[str, Any]]:
    order = DUB_NODE_ORDER if operation == "screen_dub" else CINEMA_NODE_ORDER
    src_steps = raw_steps if isinstance(raw_steps, list) else []
    by_node = {s["node"]: s for s in src_steps if isinstance(s, dict) and isinstance(s.get("node"), str)}
    out: list[dict[str, Any]] = []
    for node in order:
        st = by_node.get(node)
        if st is None:
            out.append(make_step(node))
        else:
            dcode = _safe_str(st.get("detail_code"), default="PENDING", max_len=64)
            safe_det = _safe_str(st.get("detail"), default=dcode, max_len=120, strip_sensitive=True)
            out.append(
                {
                    "node": node,
                    "status": _safe_str(st.get("status"), default="pending", max_len=32),
                    "progress": max(0, min(100, _safe_int(st.get("progress"), 0))),
                    "detail_code": dcode,
                    "detail_params": sanitize_params(st.get("detail_params")),
                    "detail": safe_det,
                }
            )
    return out


def project_shot_items(shots: Any, operation: str) -> list[dict[str, Any]]:
    if operation == "screen_dub" or not isinstance(shots, list):
        return []
    items: list[dict[str, Any]] = []
    for idx, s in enumerate(shots or [], 1):
        if not isinstance(s, dict):
            continue
        phase = _safe_str(s.get("submission_phase"), default="unsubmitted", max_len=64, strip_sensitive=False)
        video_ok = bool(s.get("video_ok"))
        if video_ok or phase == "committed":
            status = "done"
        elif phase in ("submitting", "submitted", "remote_completed"):
            status = "running"
        elif phase in ("needs_reconciliation", "task_expired", "remote_failed"):
            status = "failed"
        else:
            status = "pending"
        preview_aid = _safe_asset_id(s.get("preview_asset_id"))
        raw_dur = s.get("duration_sec") if s.get("duration_sec") is not None else s.get("duration")
        items.append(
            {
                "reel": _safe_int(s.get("reel"), idx),
                "duration_sec": _safe_float(raw_dur, 0.0),
                "status": status,
                "video_ok": video_ok,
                "preview_url": f"/api/media/{preview_aid}" if preview_aid else None,
            }
        )
    return items


def project_job_public(job_row: dict[str, Any]) -> dict[str, Any]:
    """Project a raw database job record into Contract §3.6 JobPublicDTO with strict allowlisting."""
    operation = _safe_str(job_row.get("operation"), default="new_film", max_len=32, strip_sensitive=False)
    status = _safe_str(job_row.get("status"), default="failed", max_len=32, strip_sensitive=False)
    is_dub = operation == "screen_dub"
    shots = job_row.get("shots") or []
    spec = job_row.get("spec") if isinstance(job_row.get("spec"), dict) else {}
    dub_plan = job_row.get("dub_plan")
    internal_state = {"shots": shots}

    output_aid = _safe_asset_id(job_row.get("output_asset_id"))
    media_rev = _safe_int(job_row.get("media_revision"), 0)
    # P0-R7-02, P0-R8-01, P0-R8-02, P0-R8-03 & P1-R8-03: Classify raw output, stage, shots & error evidence authoritatively!
    raw_output_val = job_row.get("output_asset_id")
    has_raw_output_evidence = bool(
        (raw_output_val is not None and (not isinstance(raw_output_val, str) or bool(raw_output_val.strip())))
        or media_rev >= 1
    )
    cinema_mode = None if is_dub else (_safe_str(job_row.get("cinema_mode"), default="", max_len=32, strip_sensitive=False) or None)
    bp_obj = spec.get("approved_blueprint") or spec.get("blueprint")
    blueprint_arg = bp_obj if isinstance(bp_obj, dict) else None
    auth_dur, auth_rp, budget_contradicted = (
        (None, None, False)
        if is_dub
        else evaluate_authorized_generation_budget(
            operation=operation,
            spec=spec,
            base_duration=job_row.get("base_duration"),
            target_duration=job_row.get("target_duration"),
            extension_duration=job_row.get("extension_duration"),
            storyboard_reel_plan=job_row.get("_storyboard_reel_plan"),
            shots=shots,
        )
    )
    post_gen_ev, recon_req = (
        (False, False)
        if is_dub
        else classify_cinema_billing_evidence(
            status=status,
            failed_stage=job_row.get("failed_stage"),
            active_node=job_row.get("active_node"),
            stage_code=job_row.get("stage_code"),
            stage_params=job_row.get("stage_params"),
            error_code=job_row.get("error_code"),
            failed_reel=job_row.get("failed_reel"),
            shots=shots,
            shots_corrupt=bool(job_row.get("_shots_corrupt")),
            spec_corrupt=bool(job_row.get("_spec_corrupt")),
            output_asset_id=raw_output_val,
            media_revision=media_rev,
            spec=spec,
            blueprint=blueprint_arg,
            cinema_mode=cinema_mode,
            authorized_duration=auth_dur,
            reel_plan=auth_rp,
            budget_contradicted=budget_contradicted,
        )
    )

    # P0-R9-05 & P1-R9-02: Quarantine malformed or source-mismatched screen_dub plans BEFORE exposing review or rerender_dub!
    spec_src_aid = _safe_asset_id(spec.get("source_asset_id"))
    has_valid_source_video = bool(spec_src_aid) and (job_row.get("_source_video_valid") is not False)
    dub_plan_valid = False
    if is_dub and dub_plan is not None and is_stored_dub_plan_valid(dub_plan):
        plan_src_aid = _safe_asset_id(dub_plan.get("source_asset_id")) if isinstance(dub_plan, dict) else None
        source_matched = bool(spec_src_aid and plan_src_aid == spec_src_aid) and (job_row.get("_dub_plan_source_matched") is not False)
        dub_plan_valid = source_matched and has_valid_source_video

    resume_mode = evaluate_resume_mode(
        status,
        "screen_dub" if is_dub else "cinema",
        internal_state,
        has_dub_plan=dub_plan_valid if is_dub else False,
        has_source_video=has_valid_source_video,
        error_code=_safe_str(job_row.get("error_code"), default="", max_len=64, strip_sensitive=False) or None,
        failed_stage=_safe_str(job_row.get("failed_stage"), default="", max_len=32, strip_sensitive=False) or None,
        failed_reel=_safe_optional_int(job_row.get("failed_reel")),
        output_asset_id=output_aid or ("raw_output_evidence" if has_raw_output_evidence else None),
        media_revision=media_rev,
        has_post_gen_billing_evidence=post_gen_ev,
        reconciliation_required=recon_req,
        blueprint=blueprint_arg,
        shots_corrupt=bool(job_row.get("_shots_corrupt")),
        spec_corrupt=bool(job_row.get("_spec_corrupt")),
        cinema_mode=cinema_mode,
        authorized_duration=auth_dur,
        reel_plan=auth_rp,
    )
    if is_dub and job_row.get("_dub_plan_probe_error"):
        # P1-R16-02: Never downgrade a failed screen_dub job with a valid dub_plan into destructive 'reanalyze'
        # during a transient source-probe failure!
        resume_mode = None
    # P1-12, P1-R8-04, P1-R8-05 & P1-R9-05: NEVER advertise a Cinema recovery mode whose blueprint, sequel parent, or declared refs are invalid!
    if not is_dub and (job_row.get("_missing_declared_ref") or job_row.get("_unsupported_cinema_ref") or spec.get("missing_declared_ref")):
        resume_mode = None
    if not is_dub and resume_mode in ("render_only", "poll_existing", "redownload_existing"):
        has_bp = blueprint_arg is not None
        if not has_bp:
            resume_mode = None
    if operation == "extend_film" and resume_mode is not None:
        from pathlib import Path

        pfile = _safe_str(spec.get("parent_isolated_file"), default="", max_len=1024, strip_sensitive=False)
        if not pfile or not Path(pfile).is_file():
            resume_mode = None

    # P0-R10-04: Quarantine unverified published output references (e.g. screen_dub output pointing to raw source_video!)
    public_output_aid = output_aid if (job_row.get("_output_verified") is not False) else None
    preview_aid = _safe_asset_id(job_row.get("preview_asset_id"))
    # P1-R4-07 & P0-R10-04: Never expose unverified or pre-publish screen_dub thumbnails in preview_url (MediaPlayer poster)!
    if is_dub:
        if status != "done" or media_rev < 1 or not public_output_aid or job_row.get("_preview_verified") is False:
            preview_aid = None
    has_unresolved_ref = bool(
        not is_dub
        and (job_row.get("_missing_declared_ref") or job_row.get("_unsupported_cinema_ref") or spec.get("missing_declared_ref"))
    )
    can_extend = bool(
        not is_dub
        and status == "done"
        and cinema_mode == "native_extend"
        and public_output_aid is not None
        and media_rev >= 1
        and not has_unresolved_ref
    )

    is_failed = status == "failed"
    is_sequel = operation == "extend_film"
    pub_err_code = sanitize_public_error_code(job_row.get("error_code")) if is_failed else None
    pub_err_msg = PUBLIC_ERROR_MESSAGES[pub_err_code] if pub_err_code else None
    stage_code = _safe_str(job_row.get("stage_code"), default="QUEUED", max_len=64, strip_sensitive=False)
    pub_stage_text = sanitize_public_stage_text(job_row.get("stage_text"), stage_code, pub_err_code)

    dto = {
        "id": _safe_str(job_row.get("id"), default="", max_len=128, strip_sensitive=False),
        "project_id": _safe_str(job_row.get("project_id"), default="", max_len=128, strip_sensitive=False),
        "title": _safe_str(job_row.get("title"), default="", max_len=120, strip_sensitive=False),
        "operation": operation,
        "cinema_mode": cinema_mode,
        "storyboard_id": None if is_dub else _safe_asset_id(job_row.get("storyboard_id")),
        "status": status,
        "active_node": _safe_str(job_row.get("active_node"), default="", max_len=32, strip_sensitive=False) or None,
        "progress": max(0, min(100, _safe_int(job_row.get("progress"), 0))),
        "stage_code": stage_code,
        "stage_params": sanitize_params(job_row.get("stage_params")),
        "stage_text": pub_stage_text,
        "steps": normalize_steps(job_row.get("steps") or [], operation),
        "shot_items": project_shot_items(shots, operation),
        "dub_plan": sanitize_public_dub_plan(dub_plan) if (is_dub and dub_plan_valid) else None,
        "can_extend": can_extend,
        "can_resume": resume_mode is not None,
        "resume_mode": resume_mode,
        "has_cloud_checkpoint": False if is_dub else has_cloud_checkpoint(internal_state),
        "state_revision": _safe_int(job_row.get("state_revision"), 1),
        "media_revision": media_rev,
        "media_url": f"/api/media/{public_output_aid}" if public_output_aid else None,
        "preview_url": f"/api/media/{preview_aid}" if preview_aid else None,
        "parent_job_id": _safe_asset_id(job_row.get("parent_job_id")) if is_sequel else None,
        "parent_title": (_safe_str(job_row.get("parent_title"), default="", max_len=120, strip_sensitive=False) or None) if is_sequel else None,
        "parent_revision": _safe_optional_int(job_row.get("parent_revision")) if is_sequel else None,
        "base_duration": _safe_optional_float(job_row.get("base_duration")) if is_sequel else None,
        "extension_duration": _safe_optional_float(job_row.get("extension_duration")) if is_sequel else None,
        "target_duration": _safe_optional_float(job_row.get("target_duration")),
        "actual_duration": _safe_optional_float(job_row.get("actual_duration")),
        "error_code": pub_err_code,
        "error": pub_err_msg,
        "failed_stage": (_safe_str(job_row.get("failed_stage"), default="", max_len=32, strip_sensitive=False) or None) if is_failed else None,
        "failed_reel": _safe_optional_int(job_row.get("failed_reel")) if is_failed else None,
        "created_at": _safe_str(job_row.get("created_at"), default="", max_len=64, strip_sensitive=False),
        "updated_at": _safe_str(job_row.get("updated_at"), default="", max_len=64, strip_sensitive=False),
    }
    return strip_private_fields(dto)
