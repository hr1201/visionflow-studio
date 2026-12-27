from __future__ import annotations

import json
import re
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from visionflow.cinema.native_runner import (
    KNOWN_PHASES,
    POST_GEN_EMPTY_SHOT_BLOCKED_CODES,
    PROTECTED_JOB_ERROR_CODES,
    PROTECTED_PHASES,
    classify_cinema_billing_evidence,
    compute_shot_is_extend,
    evaluate_authorized_generation_budget,
    validate_blueprint_reels,
    validate_shot_collection,
)
from visionflow.cinema.prompt_compiler import compile_reel_prompt, compute_reel_fingerprint
from visionflow.cinema.sequel import isolate_parent_media
from visionflow.cinema.spec import plan_reel_durations
from visionflow.config import AppConfig, SecretsStore
from visionflow.db.database import Database, new_id, record_screen_dub_publication, utc_now_iso
from visionflow.db.repositories import Repository
from visionflow.dubbing.vision_analyzer import _parse_finite_number, make_unique_bounded_id, validate_dub_plan
from visionflow.errors import ApiError
from visionflow.jobs.state_machine import (
    _safe_asset_id,
    _safe_float,
    _safe_int,
    default_cinema_steps,
    default_dub_steps,
    sanitize_public_error_code,
)
from visionflow.media.ffmpeg import probe_av_streams, video_stream_hashes
from visionflow.media.thumbnails import (
    extract_video_thumbnail,
    file_sha256,
    normalize_reference_image,
    preserve_validated_reference_image,
    safe_resolve_under,
)

SAFE_LEGACY_ID_RE = re.compile(r"\A[A-Za-z0-9_-]{1,64}\Z")


def _req_str(val: Any, *, default: str = "", max_len: int = 4000) -> str:
    """P1-R5-03: Accept ONLY actual strings; NEVER stringify dicts/lists during legacy migration."""
    if not isinstance(val, str):
        return default
    s = val.strip()
    return s[:max_len] if s else default


def _validate_remote_video_url(val: Any) -> str | None:
    """P1-R5-05 & P1-R6-04: Safely validate retained provider download URLs without raising on malformed URLs/ports."""
    if not isinstance(val, str):
        return None
    s = val.strip()
    if not s or len(s) > 4096 or any(ch.isspace() or ord(ch) < 32 for ch in s):
        return None
    try:
        parsed = urlparse(s)
        port = parsed.port
    except ValueError:
        return None
    if parsed.scheme in ("http", "https"):
        if port is not None and not (1 <= port <= 65535):
            return None
        return s if bool(parsed.netloc and parsed.hostname) else None
    if not parsed.scheme and not parsed.netloc and s.startswith("/") and not s.startswith("//"):
        if ".." in s.split("/") or len(s) > 2048:
            return None
        return s
    return None


def _normalize_legacy_dialogue(raw_dialogue: Any) -> list[dict[str, Any]]:
    """P1-R6-05: Normalize both canonical 'text' and legacy 'line' dialogue entries into canonical 'text'."""
    if not isinstance(raw_dialogue, list):
        return []
    out: list[dict[str, Any]] = []
    for d in raw_dialogue:
        if not isinstance(d, dict):
            continue
        raw_txt = d.get("text") if isinstance(d.get("text"), str) else d.get("line")
        txt = _req_str(raw_txt, default="", max_len=500)
        if not txt:
            continue
        out.append(
            {
                "speaker": _req_str(d.get("speaker"), default="", max_len=80),
                "text": txt,
                "start_sec": _safe_float(d.get("start_sec"), 0.0),
                "end_sec": _safe_float(d.get("end_sec"), 0.0),
            }
        )
    return out


def _safe_source_file(src_root: Path, raw_path_str: Any) -> Path | None:
    """P1-04: Confine ALL legacy file reads strictly inside src_root (blocks symlink/traversal escapes)."""
    raw = _req_str(raw_path_str, default="", max_len=2048)
    if not raw:
        return None
    p = Path(raw)
    try:
        resolved = p.resolve() if p.is_absolute() else (src_root / p).resolve()
        resolved.relative_to(src_root)
    except (OSError, ValueError):
        return None
    return resolved if resolved.is_file() else None


def _load_json_safe_under(src_root: Path, filename: str, default: Any) -> Any:
    target = _safe_source_file(src_root, filename)
    if target is None:
        return default
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return default


def _reconstruct_legacy_blueprint(
    raw: dict[str, Any],
    shots: list[dict[str, Any]],
    *,
    default_duration: int = 12,
    reel_plan: list[dict[str, Any]] | None = None,
    cinema_mode: str = "native_extend",
    title: str | None = None,
    script: str | None = None,
) -> dict[str, Any]:
    """P1-12, P1-R5-03, P0-R11-02, P1-R12-03 & P1-R13-03: Build a valid 6-layer Blueprint honoring the complete authoritative generation budget, nested script, cinema mode & reel partition."""
    resolved_title = _req_str(title, default="", max_len=120) or _req_str(raw.get("title"), default="Migrated Film", max_len=120)
    resolved_script = (
        _req_str(script, default="", max_len=20000)
        or _req_str(raw.get("script"), default="", max_len=20000)
        or _req_str(raw.get("topic"), default="", max_len=20000)
        or resolved_title
    )
    title = resolved_title
    script = resolved_script
    reels: list[dict[str, Any]] = []
    if shots:
        for idx, sh in enumerate(shots, 1):
            dur_raw = sh.get("duration_sec") if sh.get("duration_sec") is not None else sh.get("duration")
            dur = max(4, min(30, _safe_int(dur_raw, max(4, min(30, default_duration)))))
            # P1-R4-05: Preserve explicitly empty 'action' layer so historical fingerprints remain compatible!
            if "action" in sh:
                action_val = _req_str(sh.get("action"), default="", max_len=4000)
            elif "video_prompt" in sh:
                action_val = _req_str(sh.get("video_prompt"), default="", max_len=4000)
            else:
                action_val = script[:4000]
            reels.append(
                {
                    "reel": idx,
                    "duration_sec": dur,
                    "subject": _req_str(sh.get("subject"), default="", max_len=4000),
                    "environment": _req_str(sh.get("environment"), default="", max_len=4000),
                    "action": action_val,
                    "camera": _req_str(sh.get("camera"), default="", max_len=4000),
                    "lighting": _req_str(sh.get("lighting"), default="", max_len=4000),
                    "sound": _req_str(sh.get("sound"), default="", max_len=4000),
                    "dialogue": _normalize_legacy_dialogue(sh.get("dialogue")),
                }
            )
    else:
        if reel_plan:
            planned_durs = [int(x["duration_sec"]) for x in reel_plan]
        elif 4 <= int(default_duration) <= 90:
            planned_durs = [int(x["duration_sec"]) for x in plan_reel_durations(int(default_duration), cinema_mode)]
        else:
            planned_durs = [max(4, min(30, int(default_duration)))]
        for idx, dur in enumerate(planned_durs, 1):
            reels.append(
                {
                    "reel": idx,
                    "duration_sec": dur,
                    "subject": "",
                    "environment": "",
                    "action": script[:4000],
                    "camera": "",
                    "lighting": "",
                    "sound": "",
                    "dialogue": [],
                }
            )
    return {"title": title, "synopsis": script[:4000], "reels": reels}


def _sanitize_dub_plan(
    raw_plan: dict[str, Any],
    said: str,
    probe: dict[str, Any],
    *,
    src_root: Path | None = None,
    src_vid: Path | None = None,
    raw_job: dict[str, Any] | None = None,
    source_sha256: str | None = None,
) -> dict[str, Any] | None:
    """P1-05, P0-R10-03, P1-R5-03, P1-R6-02, P1-R7-02, P1-R7-03 & P1-R7-04: Validate original source identities,
    privacy items, cuts & steps BEFORE remapping to new asset IDs or persisting.
    Returns None (forcing fresh reanalysis/review) whenever original source identity, privacy coverage, or timing cannot be verified!
    """
    # P0-R10-03: Validate original source identity BEFORE remapping to newly minted `said`!
    if src_vid is not None and src_root is not None:
        src_resolved = src_vid.resolve()
        job_spec_d = raw_job.get("spec") if (isinstance(raw_job, dict) and isinstance(raw_job.get("spec"), dict)) else {}
        job_orig_ids: list[str] = []
        if isinstance(raw_job, dict):
            for holder in (raw_job, job_spec_d):
                if "source_asset_id" in holder and holder.get("source_asset_id") is not None:
                    v = holder.get("source_asset_id")
                    if not isinstance(v, str) or not v.strip():
                        return None
                    job_orig_ids.append(v.strip())
        if len(set(job_orig_ids)) > 1:
            return None
        job_orig_aid = job_orig_ids[0] if job_orig_ids else None

        if "source_file" in raw_plan and raw_plan.get("source_file") is not None:
            if not isinstance(raw_plan.get("source_file"), str) or not raw_plan["source_file"].strip():
                return None
            plan_sf = _safe_source_file(src_root, raw_plan["source_file"])
            if plan_sf is None or plan_sf.resolve() != src_resolved:
                return None

        plan_orig_aid: str | None = None
        if "source_asset_id" in raw_plan and raw_plan.get("source_asset_id") is not None:
            raw_paid = raw_plan.get("source_asset_id")
            if not isinstance(raw_paid, str) or not raw_paid.strip():
                return None
            plan_orig_aid = raw_paid.strip()
            if job_orig_aid is not None:
                if plan_orig_aid != job_orig_aid:
                    return None
            elif plan_orig_aid not in (src_vid.name, src_vid.stem):
                return None

        if "source_url" in raw_plan and raw_plan.get("source_url") is not None:
            raw_surl = raw_plan.get("source_url")
            if not isinstance(raw_surl, str) or not raw_surl.strip():
                return None
            surl = raw_surl.strip()
            if surl.startswith("/api/media/"):
                url_aid = surl[len("/api/media/"):].split("?", 1)[0].strip()
                if not url_aid:
                    return None
                if plan_orig_aid is not None and url_aid != plan_orig_aid:
                    return None
                if job_orig_aid is not None:
                    if url_aid != job_orig_aid:
                        return None
                elif plan_orig_aid is None and url_aid not in (src_vid.name, src_vid.stem):
                    return None
            else:
                url_sf = _safe_source_file(src_root, surl)
                if url_sf is None or url_sf.resolve() != src_resolved:
                    return None

    dur = float(probe.get("raw_duration") or probe["duration"])
    # P0-R11-03: Reject materially contradictory source metadata (duration/dimensions/fps) BEFORE remapping to probed values!
    if "source_duration_sec" in raw_plan and raw_plan.get("source_duration_sec") is not None:
        try:
            plan_dur = _parse_finite_number(raw_plan["source_duration_sec"], "source_duration_sec")
        except ValueError:
            return None
        if plan_dur <= 0.0 or abs(plan_dur - dur) > 0.25:
            return None
    for dim_key, probe_key in (("source_width", "width"), ("source_height", "height")):
        if dim_key in raw_plan and raw_plan.get(dim_key) is not None:
            dv = raw_plan[dim_key]
            if isinstance(dv, bool) or not isinstance(dv, int) or dv <= 0 or dv != int(probe[probe_key]):
                return None
    # P1-R14-02: Require authentic, finite, positive source_fps consistent with the recording!
    raw_fps = raw_plan.get("source_fps")
    if raw_fps is None:
        return None
    try:
        plan_fps = _parse_finite_number(raw_fps, "source_fps")
    except ValueError:
        return None
    if plan_fps <= 0.0 or abs(plan_fps - float(probe["fps"])) > 1.5:
        return None

    # P0-R14-02: Require trustworthy pre-existing 64-hex source_sha256 matching current recording!
    raw_psha = raw_plan.get("source_sha256")
    if not isinstance(raw_psha, str):
        return None
    psha_clean = raw_psha.strip().lower()
    if len(psha_clean) != 64 or not all(ch in "0123456789abcdef" for ch in psha_clean):
        return None
    if not isinstance(source_sha256, str) or psha_clean != source_sha256.strip().lower():
        return None

    locale = "en-US" if raw_plan.get("locale") == "en-US" else "zh-CN"

    # P1-R7-02: Missing or null privacy_items MUST be rejected rather than silently defaulted to []!
    if "privacy_items" not in raw_plan or not isinstance(raw_plan["privacy_items"], list):
        return None
    raw_priv = raw_plan["privacy_items"]
    privacy_out: list[dict[str, Any]] = []
    seen_p: set[str] = set()
    for idx, p in enumerate(raw_priv, 1):
        if not isinstance(p, dict):
            return None
        act = p.get("action")
        if act is None:
            act = "mosaic"
        if not isinstance(act, str) or act not in ("mosaic", "blur", "cut", "ignore"):
            return None
        try:
            st_p = _parse_finite_number(p.get("start_sec"), "start_sec")
            ed_p = _parse_finite_number(p.get("end_sec"), "end_sec")
            x_val = _parse_finite_number(p.get("x"), "x")
            y_val = _parse_finite_number(p.get("y"), "y")
            w_val = _parse_finite_number(p.get("width"), "width")
            h_val = _parse_finite_number(p.get("height"), "height")
        except ValueError:
            return None
        if st_p < 0.0 or ed_p <= st_p or ed_p > dur:
            return None
        if (
            x_val < 0.0 or x_val >= 1.0 or y_val < 0.0 or y_val >= 1.0
            or w_val <= 0.0 or h_val <= 0.0
            or (x_val + w_val) > 1.0 + 1e-6 or (y_val + h_val) > 1.0 + 1e-6
        ):
            return None
        # P1-R7-04: Guaranteed unique within 64 chars so public projection can never collide!
        pid = make_unique_bounded_id(p.get("id"), f"p{idx}", seen_p, max_len=64)
        privacy_out.append(
            {
                "id": pid,
                "label": _req_str(p.get("label"), default="", max_len=120),
                "action": act,
                "start_sec": st_p,
                "end_sec": ed_p,
                "x": x_val,
                "y": y_val,
                "width": min(1.0 - x_val, w_val),
                "height": min(1.0 - y_val, h_val),
            }
        )

    # P1-R9-01: Require explicit cuts list rather than defaulting missing cuts to []!
    if "cuts" not in raw_plan or not isinstance(raw_plan["cuts"], list):
        return None
    raw_cuts = raw_plan["cuts"]
    cuts_out: list[dict[str, Any]] = []
    for c in raw_cuts:
        if not isinstance(c, dict):
            return None
        try:
            st_c = _parse_finite_number(c.get("start_sec"), "start_sec")
            ed_c = _parse_finite_number(c.get("end_sec"), "end_sec")
        except ValueError:
            return None
        if st_c < 0.0 or ed_c <= st_c or ed_c > dur:
            return None
        cuts_out.append({"start_sec": st_c, "end_sec": ed_c})

    raw_steps = raw_plan.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        return None
    steps_out: list[dict[str, Any]] = []
    seen_s: set[str] = set()
    for idx, s in enumerate(raw_steps, 1):
        if not isinstance(s, dict):
            return None
        # P1-R7-02 & P1-R8-01: Require strictly in-range narration timestamps (NO 1ms slack or clamping)!
        if "start_sec" not in s or "end_sec" not in s:
            return None
        try:
            st_s = _parse_finite_number(s.get("start_sec"), "start_sec")
            ed_s = _parse_finite_number(s.get("end_sec"), "end_sec")
        except ValueError:
            return None
        if st_s < 0.0 or ed_s <= st_s or ed_s > dur:
            return None
        sid = make_unique_bounded_id(s.get("id"), f"s{idx}", seen_s, max_len=64)
        steps_out.append(
            {
                "id": sid,
                "title": _req_str(s.get("title"), default=f"Step {idx}", max_len=120),
                "narration": _req_str(s.get("narration"), default="", max_len=2000),
                "start_sec": st_s,
                "end_sec": ed_s,
            }
        )

    plan: dict[str, Any] = {
        "source_asset_id": said,
        "source_url": f"/api/media/{said}",
        "source_duration_sec": dur,
        "source_width": int(probe["width"]),
        "source_height": int(probe["height"]),
        "source_fps": float(probe["fps"]),
        "context": _req_str(raw_plan.get("context"), default="", max_len=4000),
        "voice": _req_str(raw_plan.get("voice"), default="zh-CN-XiaoxiaoNeural", max_len=120),
        "locale": locale,
        "show_hud": bool(raw_plan.get("show_hud", True)),
        "privacy_items": privacy_out,
        "cuts": cuts_out,
        "steps": steps_out,
    }
    if isinstance(source_sha256, str) and len(source_sha256.strip()) == 64:
        plan["source_sha256"] = source_sha256.strip().lower()
    try:
        validate_dub_plan(plan, dur)
    except ApiError:
        return None
    return plan


def _normalize_legacy_shot(
    raw_sh: dict[str, Any],
    idx: int,
    *,
    src_root: Path,
    cfg: AppConfig,
    pid: str,
    jid: str,
    cinema_mode: str = "native_extend",
    is_sequel: bool = False,
) -> dict[str, Any]:
    """P0-R2-05, P1-04 & P1-R5-05: Classify ORIGINAL billing evidence BEFORE mutating fields, preserve valid remote video_url internally!"""
    orig_phase = _req_str(raw_sh.get("submission_phase"), default="", max_len=64)
    orig_tid = _req_str(raw_sh.get("muse_task_id"), default="", max_len=256)
    orig_cid = _req_str(raw_sh.get("completed_task_id"), default="", max_len=256)
    orig_video_ok = bool(raw_sh.get("video_ok"))
    orig_clip_str = _req_str(raw_sh.get("clip_file"), default="", max_len=2048)
    orig_digest = _req_str(raw_sh.get("clip_digest"), default="", max_len=128)
    orig_video_url_raw = raw_sh.get("video_url")
    orig_video_url = _validate_remote_video_url(orig_video_url_raw)
    orig_fp = _req_str(raw_sh.get("generation_fingerprint"), default="", max_len=128)
    orig_pending_fp = _req_str(raw_sh.get("pending_generation_fingerprint"), default="", max_len=128)
    any_raw_evidence_present = any(
        bool(raw_sh.get(k))
        for k in ("muse_task_id", "completed_task_id", "clip_file", "clip_digest", "video_url", "generation_fingerprint", "pending_generation_fingerprint")
    )
    orig_had_any_evidence = bool(
        orig_tid or orig_cid or orig_video_ok or orig_clip_str or orig_digest or orig_video_url or orig_fp or orig_pending_fp
        or any_raw_evidence_present
        or (orig_phase and orig_phase != "unsubmitted")
        or (raw_sh.get("submission_phase") not in (None, "", "unsubmitted"))
    )

    # Copy confined clip into managed storage if present
    cf_src = _safe_source_file(src_root, orig_clip_str)
    copied_clip_path = ""
    copied_clip_digest = ""
    copied_clip_ok = False
    if cf_src is not None and probe_av_streams(cf_src)["valid_video"]:
        c_rel = f"projects/{pid}/jobs/{jid}/clip_{idx:02d}.mp4"
        c_dest = safe_resolve_under(cfg.data_dir, c_rel)
        c_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cf_src, c_dest)
        actual_digest = file_sha256(c_dest)
        # P1-R3-05: Existing clip_digest mismatch MUST invalidate checkpoint rather than mint a new trusted digest!
        if orig_digest and actual_digest != orig_digest:
            c_dest.unlink(missing_ok=True)
        else:
            copied_clip_path = str(c_dest)
            copied_clip_digest = actual_digest
            copied_clip_ok = True

    # P1-04 & P1-R8-09: Copy confined legacy keyframe image_file preserving exact validated bytes/digest (never break PNG fingerprint via JPEG re-encode)!
    img_src = _safe_source_file(src_root, raw_sh.get("image_file"))
    managed_image_file = ""
    if img_src is not None:
        try:
            raw_img_bytes = img_src.read_bytes()
            ext = img_src.suffix.lower() if img_src.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") else ".jpg"
            i_rel = f"projects/{pid}/jobs/{jid}/shot_{idx:02d}{ext}"
            i_dest = safe_resolve_under(cfg.data_dir, i_rel)
            try:
                preserve_validated_reference_image(raw_img_bytes, i_dest)
            except ApiError:
                i_rel = f"projects/{pid}/jobs/{jid}/shot_{idx:02d}.jpg"
                i_dest = safe_resolve_under(cfg.data_dir, i_rel)
                normalize_reference_image(raw_img_bytes, i_dest)
            managed_image_file = str(i_dest)
        except Exception:
            managed_image_file = ""

    # P0-R2-05: Protected phases & outstanding muse_task_id ALWAYS win over local clips!
    final_phase = "unsubmitted"
    final_tid = orig_tid
    final_cid = orig_cid
    final_video_ok = False
    if orig_phase in PROTECTED_PHASES or orig_phase == "submitting":
        final_phase = "needs_reconciliation" if orig_phase == "submitting" else orig_phase
    elif orig_phase in ("submitted", "remote_completed") and orig_tid:
        final_phase = orig_phase
    elif orig_phase == "committed" and copied_clip_ok and not orig_tid:
        final_phase = "committed"
        final_video_ok = True
        final_tid = ""
    elif not orig_phase and copied_clip_ok and (orig_cid or orig_video_ok) and not orig_tid:
        final_phase = "committed"
        final_video_ok = True
        final_tid = ""
    elif orig_had_any_evidence or (orig_phase and orig_phase not in KNOWN_PHASES):
        # Contradictory, missing clip, or incomplete billed evidence -> NEVER downgrade to unsubmitted!
        final_phase = "needs_reconciliation"
    else:
        final_phase = "unsubmitted"

    dur_raw = raw_sh.get("duration_sec") if raw_sh.get("duration_sec") is not None else raw_sh.get("duration")
    shot_out: dict[str, Any] = {
        "reel": _safe_int(raw_sh.get("reel"), idx),
        "duration_sec": max(4, min(30, _safe_int(dur_raw, 12))),
        "is_extend": compute_shot_is_extend(cinema_mode, idx, is_sequel),
        "submission_phase": final_phase,
        "muse_task_id": final_tid,
        "completed_task_id": final_cid,
        "generation_fingerprint": orig_fp,
        "clip_file": copied_clip_path if final_video_ok else "",
        "clip_digest": copied_clip_digest if final_video_ok else "",
        "image_file": managed_image_file,
        "video_url": orig_video_url if final_phase in ("submitted", "remote_completed") else None,
        "video_ok": final_video_ok,
        "video_fallback": False,
        "extend_ref_duration": _safe_float(raw_sh.get("extend_ref_duration"), 0.0),
        "dialogue": _normalize_legacy_dialogue(raw_sh.get("dialogue")),
    }
    if orig_pending_fp and final_phase == "needs_reconciliation":
        shot_out["pending_generation_fingerprint"] = orig_pending_fp
    return shot_out


def migrate_legacy_data(source_dir: Path, target_data_dir: Path) -> dict[str, int]:
    """Read-only lossless migration from legacy n8n/VisionFlow folder into VisionFlow Studio SQLite + data dir."""
    src_root = Path(source_dir).resolve()
    if not src_root.is_dir():
        raise FileNotFoundError(f"Legacy source directory not found: {src_root}")

    cfg = AppConfig(data_dir=Path(target_data_dir).resolve())
    cfg.ensure_dirs()
    db = Database(cfg.db_path, data_dir=cfg.data_dir)
    db.initialize()
    repo = Repository(db, data_dir=cfg.data_dir)
    secrets = SecretsStore(cfg)

    report = {"global_assets": 0, "projects": 0, "jobs": 0, "admissions": 0}

    # 1. Import _refs/ via _safe_source_file (blocks symlink escapes outside src_root!)
    global_ref_map: dict[tuple[str, str], tuple[str, Path]] = {}
    global_ref_paths: dict[str, Path] = {}
    refs_dir = src_root / "_refs"
    if refs_dir.is_dir():
        for f in sorted(refs_dir.iterdir()):
            safe_f = _safe_source_file(src_root, str(f))
            if safe_f is None or safe_f.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                continue
            try:
                aid = new_id("ref")
                ext = safe_f.suffix.lower() if safe_f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") else ".jpg"
                rel = f"assets/global/{aid}{ext}"
                dest = safe_resolve_under(cfg.data_dir, rel)
                raw_img = safe_f.read_bytes()
                try:
                    meta = preserve_validated_reference_image(raw_img, dest)
                except ApiError:
                    rel = f"assets/global/{aid}.jpg"
                    dest = safe_resolve_under(cfg.data_dir, rel)
                    meta = normalize_reference_image(raw_img, dest)
                repo.create_asset(
                    asset_id=aid,
                    project_id=None,
                    kind="character_ref",
                    role="character",
                    name=safe_f.stem[:120],
                    mime_type=meta["mime_type"],
                    rel_path=rel,
                    sha256=meta["sha256"],
                    size_bytes=meta["size_bytes"],
                    width=meta["width"],
                    height=meta["height"],
                )
                global_ref_map[(safe_f.name, "character")] = (aid, dest)
                global_ref_map[(safe_f.stem, "character")] = (aid, dest)
                global_ref_paths[safe_f.name] = dest
                global_ref_paths[safe_f.stem] = dest
                report["global_assets"] += 1
            except Exception:
                continue

    # 2. Import gemini_config.json safely under src_root
    gem_raw = _load_json_safe_under(src_root, "gemini_config.json", None)
    if isinstance(gem_raw, dict):
        patch_gem: dict[str, Any] = {}
        if isinstance(gem_raw.get("keys"), list):
            patch_gem["keys"] = [k.strip() for k in gem_raw["keys"] if isinstance(k, str) and k.strip()]
        if isinstance(gem_raw.get("model"), str) and gem_raw["model"].strip():
            patch_gem["model"] = gem_raw["model"].strip()
        if isinstance(gem_raw.get("proxies"), list):
            patch_gem["proxies"] = [p.strip() for p in gem_raw["proxies"] if isinstance(p, str) and p.strip()]
        if patch_gem:
            secrets.update({"gemini": patch_gem})

    # 3. Import _admissions.json into idempotency_keys — P1-R6-03: require actual identifier strings!
    adm_raw = _load_json_safe_under(src_root, "_admissions.json", None)
    if isinstance(adm_raw, dict):
        with db.transaction() as conn:
            for req_id, entry in adm_raw.items():
                if not isinstance(req_id, str) or not req_id.strip() or not isinstance(entry, dict):
                    continue
                clean_req_id = req_id.strip()[:128]
                if repo.get_idempotency(clean_req_id, conn) is not None:
                    continue
                raw_jids = entry.get("job_ids")
                jids: list[str] = []
                if isinstance(raw_jids, list) and raw_jids:
                    valid_jids = [_safe_asset_id(x) for x in raw_jids]
                    if any(v is None for v in valid_jids):
                        continue
                    jids = [v for v in valid_jids if v is not None]
                elif "job_id" in entry:
                    single_jid = _safe_asset_id(entry.get("job_id"))
                    if single_jid is None:
                        continue
                    jids = [single_jid]
                if not jids:
                    continue
                repo.save_idempotency(
                    request_id=clean_req_id,
                    method=_req_str(entry.get("method"), default="POST", max_len=16),
                    canonical_path=_req_str(entry.get("canonical_path"), default="/api/legacy/migrated", max_len=256),
                    payload_sha256=_req_str(entry.get("payload_sha256"), default="migrated", max_len=128),
                    job_ids=jids,
                    response={"ok": True, "job_ids": jids},
                    conn=conn,
                )
                report["admissions"] += 1

    # 4. Import jobs_index.json in lineage depth order + second-pass sequel isolation (P1-12)
    idx_raw = _load_json_safe_under(src_root, "jobs_index.json", [])
    if isinstance(idx_raw, dict):
        legacy_jobs = idx_raw.get("jobs") or idx_raw.get("items") or []
    elif isinstance(idx_raw, list):
        legacy_jobs = idx_raw
    else:
        legacy_jobs = []

    raw_jobs_by_legacy_id = {
        str(j.get("id") or j.get("job_id")): j
        for j in legacy_jobs
        if isinstance(j, dict) and (j.get("id") or j.get("job_id"))
    }
    id_map: dict[str, str] = {
        leg_id: (leg_id if SAFE_LEGACY_ID_RE.fullmatch(leg_id) else new_id("job"))
        for leg_id in raw_jobs_by_legacy_id
    }

    def _lineage_depth(leg_id: str) -> int:
        depth = 0
        cur = leg_id
        seen: set[str] = set()
        while cur in raw_jobs_by_legacy_id and cur not in seen:
            seen.add(cur)
            parent = str(raw_jobs_by_legacy_id[cur].get("parent_job_id") or "").strip()
            if parent and parent in raw_jobs_by_legacy_id:
                depth += 1
                cur = parent
            else:
                break
        return depth

    def _find_root(leg_id: str) -> str:
        cur = leg_id
        seen: set[str] = set()
        while cur in raw_jobs_by_legacy_id and cur not in seen:
            seen.add(cur)
            parent = str(raw_jobs_by_legacy_id[cur].get("parent_job_id") or "").strip()
            if parent and parent in raw_jobs_by_legacy_id:
                cur = parent
            else:
                break
        return cur

    # Topological order by lineage depth (roots -> gen1 -> gen2 -> ...)
    ordered_ids = sorted(raw_jobs_by_legacy_id.keys(), key=lambda lid: (_lineage_depth(lid), lid))

    project_map: dict[str, str] = {}
    imported_output_paths: dict[str, Path] = {}
    pending_sequel_isolation: list[tuple[str, str, str, list[tuple[str, Path]]]] = []  # (child_jid, pid, parent_jid, restored_refs)

    def _restore_legacy_ref(
        containers: tuple[dict[str, Any], ...],
        *,
        keys: tuple[str, ...],
        role: str,
        pid: str,
    ) -> tuple[str | None, Path | None, bool]:
        """P1-R7-06, P1-R8-06, P1-R8-07, P1-R10-03 & P1-R12-02: Restore confined legacy reference media across ALL containers
        (raw, raw.spec, raw.settings, raw.spec.settings) without silent overwrite; quarantine malformed/conflicting declarations!
        """
        raw_val = ""
        for k in keys:
            for container in containers:
                if k not in container:
                    continue
                val = container.get(k)
                if val is None:
                    continue
                if not isinstance(val, str):
                    return None, None, True
                cand = val.strip()[:2048]
                if cand:
                    if not raw_val:
                        raw_val = cand
                    elif raw_val != cand:
                        return None, None, True
        if not raw_val:
            return None, None, False
        if (raw_val, role) in global_ref_map:
            gid, gpath = global_ref_map[(raw_val, role)]
            return gid, gpath, False
        if raw_val in global_ref_paths:
            # P1-R8-07: Create a role-correct global asset copy (e.g. scene_ref) preserving exact bytes & SHA-256!
            src_global = global_ref_paths[raw_val]
            try:
                aid = new_id("ref")
                ext = src_global.suffix.lower() if src_global.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") else ".jpg"
                rel = f"assets/global/{aid}{ext}"
                dest = safe_resolve_under(cfg.data_dir, rel)
                meta = preserve_validated_reference_image(src_global.read_bytes(), dest)
                repo.create_asset(
                    asset_id=aid,
                    project_id=None,
                    kind="character_ref" if role == "character" else "scene_ref",
                    role=role,
                    name=Path(raw_val).stem[:120] or src_global.stem[:120],
                    mime_type=meta["mime_type"],
                    rel_path=rel,
                    sha256=meta["sha256"],
                    size_bytes=meta["size_bytes"],
                    width=meta["width"],
                    height=meta["height"],
                )
                global_ref_map[(raw_val, role)] = (aid, dest)
                report["global_assets"] += 1
                return aid, dest, False
            except Exception:
                return None, None, True
        src_img = _safe_source_file(src_root, raw_val)
        if src_img is None:
            return None, None, True
        try:
            aid = new_id("ref")
            ext = src_img.suffix.lower() if src_img.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") else ".jpg"
            # P1-R8-06: Store project references under independent assets/ storage (never under projects/{pid}/refs/)!
            rel = f"assets/{aid}{ext}"
            dest = safe_resolve_under(cfg.data_dir, rel)
            meta = preserve_validated_reference_image(src_img.read_bytes(), dest)
            repo.create_asset(
                asset_id=aid,
                project_id=pid,
                kind="character_ref" if role == "character" else "scene_ref",
                role=role,
                name=src_img.stem[:120],
                mime_type=meta["mime_type"],
                rel_path=rel,
                sha256=meta["sha256"],
                size_bytes=meta["size_bytes"],
                width=meta["width"],
                height=meta["height"],
            )
            return aid, dest, False
        except Exception:
            return None, None, True

    def _checkpoints_fingerprint_compatible(
        cinema_mode_val: str,
        settings_obj: dict[str, Any],
        bp_obj: dict[str, Any],
        shots_list: list[dict[str, Any]],
        restored_refs: list[tuple[str, Path]],
        *,
        is_sequel: bool = False,
        parent_iso_path: Path | None = None,
        from_approved_bp: bool = False,
    ) -> bool:
        # P1-R14-04: Never attempt prompt compilation on structurally malformed historical blueprints (e.g. reels: [null])!
        bp_ok, _ = validate_blueprint_reels(bp_obj)
        if not bp_ok:
            return False
        reels = bp_obj.get("reels") or []
        if len(shots_list) != len(reels):
            return not any(str(s.get("generation_fingerprint") or "").strip() for s in shots_list)
        aspect_val = str(settings_obj.get("aspect_ratio") or "16:9")
        ref_roles = [r for r, p in restored_refs if p.is_file()]
        ref_shas = [file_sha256(p) for _, p in restored_refs if p.is_file()]
        prev_clip: Path | None = parent_iso_path
        for idx, (shot, reel) in enumerate(zip(shots_list, reels), 1):
            phase = str(shot.get("submission_phase") or "unsubmitted").strip()
            stored_fp = str(shot.get("generation_fingerprint") or "").strip()
            # P1-R8-08: Share authoritative execution rule compute_shot_is_extend() across migration & runtime!
            is_ext = compute_shot_is_extend(cinema_mode_val, idx, is_sequel)
            if stored_fp and phase in ("committed", "submitted", "remote_completed"):
                if cinema_mode_val == "storyboard_i2v":
                    compiled = compile_reel_prompt(reel, settings_obj, is_extend=False, from_approved_bp=from_approved_bp)
                    img_p = Path(str(shot.get("image_file") or ""))
                    img_sha = file_sha256(img_p) if img_p.is_file() else ""
                    fp = compute_reel_fingerprint(compiled, int(reel["duration_sec"]), aspect_val, False, ref_image_sha256=img_sha)
                    if stored_fp != fp:
                        return False
                else:
                    if is_ext and (prev_clip is None or not prev_clip.is_file()):
                        return False
                    compiled = compile_reel_prompt(
                        reel,
                        settings_obj,
                        is_extend=is_ext,
                        ref_image_roles=ref_roles,
                        from_approved_bp=from_approved_bp,
                    )
                    prev_sha = file_sha256(prev_clip) if (is_ext and prev_clip and prev_clip.is_file()) else ""
                    fp = compute_reel_fingerprint(
                        compiled,
                        int(reel["duration_sec"]),
                        aspect_val,
                        is_ext,
                        ref_image_sha256s=ref_shas,
                        prev_clip_sha256=prev_sha,
                    )
                    if stored_fp != fp:
                        return False
            cstr = str(shot.get("clip_file") or "").strip()
            prev_clip = Path(cstr) if (phase == "committed" and cstr and Path(cstr).is_file()) else None
        return True

    for leg_id in ordered_ids:
        raw = raw_jobs_by_legacy_id[leg_id]
        jid = id_map[leg_id]
        op_raw = _req_str(raw.get("operation"), default="new_film", max_len=32).lower()
        if op_raw == "sequel":
            op_raw = "extend_film"
        if op_raw not in ("new_film", "extend_film", "screen_dub"):
            op_raw = "new_film"

        is_dub = op_raw == "screen_dub"
        group_key = f"dub:{leg_id}" if is_dub else f"cinema:{_find_root(leg_id)}"
        if group_key not in project_map:
            root_item = raw_jobs_by_legacy_id.get(_find_root(leg_id), raw)
            proj_title = _req_str(root_item.get("title"), default=jid, max_len=120)
            proj = repo.create_project(
                project_type="screen_dub" if is_dub else "cinema",
                title=proj_title,
                description="Migrated from legacy VisionFlow workspace.",
            )
            project_map[group_key] = proj["id"]
            report["projects"] += 1
        pid = project_map[group_key]

        # P0-R7-03: Preserve original status BEFORE normalizing interrupted active statuses to 'failed'!
        orig_status = _req_str(raw.get("status"), default="failed", max_len=32).lower()
        status = orig_status
        if status not in ("queued", "scripting", "imaging", "videoing", "rendering", "awaiting_review", "done", "failed", "cancelled"):
            status = "failed"
        if status in ("queued", "scripting", "imaging", "videoing", "rendering"):
            status = "failed"

        output_aid: str | None = None
        preview_aid: str | None = None
        actual_dur: float | None = None
        dub_plan: dict[str, Any] | None = None
        dub_source_aid: str | None = None
        src_vid = _safe_source_file(src_root, raw.get("source_file")) if is_dub else None
        src_vid_sha = file_sha256(src_vid) if src_vid is not None else None
        src_vid_probe: dict[str, Any] | None = None
        if is_dub and src_vid is not None:
            probe_s = probe_av_streams(src_vid)
            # P1-R9-07: Enforce single non-attached-pic video stream before accepting external dubbing provenance!
            if probe_s["valid_video"] and int(probe_s.get("video_stream_count", 0)) == 1:
                src_vid_probe = probe_s
                said = new_id("ast")
                srel = f"projects/{pid}/source/{said}.mp4"
                sdest = safe_resolve_under(cfg.data_dir, srel)
                sdest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_vid, sdest)
                repo.create_asset(
                    asset_id=said,
                    project_id=pid,
                    kind="source_video",
                    role="media",
                    name=src_vid.name[:120],
                    mime_type="video/mp4",
                    rel_path=srel,
                    sha256=file_sha256(sdest),
                    size_bytes=sdest.stat().st_size,
                    width=probe_s["width"],
                    height=probe_s["height"],
                    duration_sec=probe_s["duration"],
                )
                dub_source_aid = said
                if isinstance(raw.get("dub_plan"), dict):
                    dub_plan = _sanitize_dub_plan(
                        raw["dub_plan"],
                        said,
                        probe_s,
                        src_root=src_root,
                        src_vid=src_vid,
                        raw_job=raw,
                        source_sha256=src_vid_sha,
                    )

        # P1-R7-05 & P1-R8-02: For screen_dub, inspect stream-level hashes & redaction provenance BEFORE publishing output/preview/cover!
        out_src = _safe_source_file(src_root, raw.get("output_file") if raw.get("output_file") is not None else raw.get("final_file"))
        contradictory_dub_output = False
        if is_dub and out_src is not None:
            quarantine = False
            if src_vid is None or src_vid_probe is None or dub_plan is None:
                quarantine = True
            elif out_src.resolve() == src_vid.resolve() or file_sha256(out_src) == src_vid_sha:
                quarantine = True
            else:
                out_probe = probe_av_streams(out_src)
                if not out_probe["valid_video"] or int(out_probe.get("video_stream_count", 0)) != 1:
                    quarantine = True
                else:
                    src_elem, src_md5 = video_stream_hashes(src_vid, src_vid_probe.get("video_stream_index"))
                    out_elem, out_md5 = video_stream_hashes(out_src, out_probe.get("video_stream_index"))
                    if not src_elem or not out_elem or not src_md5 or not out_md5 or src_elem == out_elem or src_md5 == out_md5:
                        quarantine = True
                    else:
                        has_declared_redaction = bool(dub_plan.get("cuts")) or any(
                            p.get("action") in ("mosaic", "blur", "cut")
                            for p in (dub_plan.get("privacy_items") or [])
                            if isinstance(p, dict)
                        )
                        # Legacy external outputs declaring active privacy masks/cuts lack verifiable redaction provenance -> quarantine!
                        if has_declared_redaction:
                            quarantine = True
            if quarantine:
                contradictory_dub_output = True
                out_src = None
                if status == "done":
                    status = "failed"

        if out_src is not None:
            probe = probe_av_streams(out_src)
            if probe["valid_video"]:
                aid = new_id("ast")
                rel = f"projects/{pid}/outputs/{jid}_{aid}.mp4"
                dest = safe_resolve_under(cfg.data_dir, rel)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(out_src, dest)
                imported_output_paths[jid] = dest
                repo.create_asset(
                    asset_id=aid,
                    project_id=pid,
                    kind="final_video",
                    role="media",
                    name=out_src.name[:120],
                    mime_type="video/mp4",
                    rel_path=rel,
                    sha256=file_sha256(dest),
                    size_bytes=dest.stat().st_size,
                    width=probe["width"],
                    height=probe["height"],
                    duration_sec=probe["duration"],
                    derived_from_asset_id=dub_source_aid if is_dub else None,
                )
                output_aid = aid
                actual_dur = probe["duration"]
                if not is_dub or status == "done":
                    tid = new_id("ast")
                    trel = f"projects/{pid}/thumbs/{tid}.jpg"
                    tdest = safe_resolve_under(cfg.data_dir, trel)
                    if extract_video_thumbnail(dest, tdest):
                        repo.create_asset(
                            asset_id=tid,
                            project_id=pid,
                            kind="thumbnail",
                            role="media",
                            name=f"{jid}_thumb.jpg",
                            mime_type="image/jpeg",
                            rel_path=trel,
                            sha256=file_sha256(tdest),
                            size_bytes=tdest.stat().st_size,
                            derived_from_asset_id=output_aid,
                        )
                        preview_aid = tid

        # P0-R7-04 & P0-R8-03: Validate original shots collection structure & reel identities BEFORE normalizing!
        raw_shots_val = raw.get("shots")
        unpreservable_shots = False
        if raw_shots_val is None:
            raw_shots_list: list[dict[str, Any]] = []
        elif isinstance(raw_shots_val, list):
            if any(not isinstance(sh, dict) for sh in raw_shots_val):
                unpreservable_shots = True
            raw_shots_list = [sh for sh in raw_shots_val if isinstance(sh, dict)]
            for r_idx, sh in enumerate(raw_shots_list, 1):
                if "reel" in sh and sh["reel"] is not None:
                    r_val = sh["reel"]
                    if isinstance(r_val, bool) or not isinstance(r_val, int) or r_val != r_idx:
                        unpreservable_shots = True
        else:
            unpreservable_shots = True
            raw_shots_list = []

        # P1-R13-03 & P0-R13-01: Extract all 4 legacy containers FIRST so creative settings (script, cinema_mode, title)
        # and duration budgets are resolved consistently across (raw, raw.spec, raw.settings, raw.spec.settings)!
        raw_settings_obj = raw.get("settings") if isinstance(raw.get("settings"), dict) else {}
        raw_spec_obj = raw.get("spec") if isinstance(raw.get("spec"), dict) else {}
        raw_spec_settings = raw_spec_obj.get("settings") if isinstance(raw_spec_obj.get("settings"), dict) else {}
        all_containers = (raw, raw_spec_obj, raw_settings_obj, raw_spec_settings)
        merged_raw_settings = {**raw_spec_settings, **raw_settings_obj}

        container_quarantine = (
            not is_dub
            and (
                (raw.get("settings") is not None and not isinstance(raw.get("settings"), dict))
                or (raw.get("spec") is not None and not isinstance(raw.get("spec"), dict))
                or (raw_spec_obj.get("settings") is not None and not isinstance(raw_spec_obj.get("settings"), dict))
            )
        )

        job_title = ""
        for _c in all_containers:
            _cand_t = _req_str(_c.get("title"), default="", max_len=120)
            if _cand_t:
                job_title = _cand_t
                break
        if not job_title:
            job_title = jid

        script_decls: list[str] = []
        for _c in all_containers:
            _cand_s = _req_str(_c.get("script"), default="", max_len=20000)
            if _cand_s and _cand_s not in script_decls:
                script_decls.append(_cand_s)
        if not script_decls:
            for _c in all_containers:
                _cand_s = _req_str(_c.get("topic"), default="", max_len=20000)
                if _cand_s and _cand_s not in script_decls:
                    script_decls.append(_cand_s)
        script_quarantine = not is_dub and status != "done" and len(script_decls) > 1
        job_script = script_decls[0] if script_decls else ""

        raw_dur_val = raw.get("duration") if raw.get("duration") is not None else raw.get("target_duration")
        cm_decls: list[str] = []
        cm_quarantine = False
        if not is_dub:
            for _c in all_containers:
                if "cinema_mode" in _c and _c.get("cinema_mode") is not None:
                    _cmv = _c.get("cinema_mode")
                    if not isinstance(_cmv, str) or _cmv.strip() not in ("native_extend", "storyboard_i2v"):
                        cm_quarantine = True
                    else:
                        cm_decls.append(_cmv.strip())
            if len(set(cm_decls)) > 1:
                cm_quarantine = True
        cinema_mode_str = cm_decls[0] if cm_decls else "native_extend"

        shots_migrated = [
            _normalize_legacy_shot(
                sh,
                idx,
                src_root=src_root,
                cfg=cfg,
                pid=pid,
                jid=jid,
                cinema_mode=cinema_mode_str,
                is_sequel=(op_raw == "extend_film"),
            )
            for idx, sh in enumerate(raw_shots_list, 1)
        ]

        # P0-R12-01: Preserve persisted billing reconciliation latches monotonically from raw and raw.spec!
        persisted_post_gen_ev = bool(raw.get("post_generation_billing_evidence")) or bool(raw_spec_obj.get("post_generation_billing_evidence"))
        persisted_recon_req = bool(raw.get("reconciliation_required")) or bool(raw_spec_obj.get("reconciliation_required"))

        # P0-R11-02, P0-R12-02 & P0-R13-01: Validate EVERY independently persisted duration alias across ALL 4 containers BEFORE merging!
        # Distinguish total film duration (`target_duration`) from sequel extension duration (`extension_duration`/`duration_sec`/`duration`).
        def _parse_budget_field(val: Any) -> tuple[int | None, bool]:
            """Returns (parsed_int, is_malformed)."""
            if val is None:
                return None, False
            if isinstance(val, bool):
                return None, True
            try:
                fv = float(val)
                if fv == fv and fv != float("inf") and fv != float("-inf"):
                    iv = int(round(fv))
                    if 4 <= iv <= 90 and abs(fv - iv) < 1e-6:
                        return iv, False
                return None, True
            except (TypeError, ValueError, OverflowError):
                return None, True

        def _parse_pos_float_field(val: Any) -> tuple[float | None, bool]:
            if val is None:
                return None, False
            if isinstance(val, bool):
                return None, True
            try:
                fv = float(val)
                if fv > 0.0 and fv == fv and fv != float("inf"):
                    return fv, False
                return None, True
            except (TypeError, ValueError, OverflowError):
                return None, True

        independent_budget_entries = (
            tuple(
                _c.get(_k)
                for _c in all_containers
                for _k in ("extension_duration", "duration_sec", "duration")
            )
            if op_raw == "extend_film"
            else tuple(
                _c.get(_k)
                for _c in all_containers
                for _k in ("duration", "duration_sec", "target_duration")
            )
        )
        explicit_budgets: list[int] = []
        budget_quarantine = container_quarantine or cm_quarantine or script_quarantine
        for raw_bval in independent_budget_entries:
            bv, bad_b = _parse_budget_field(raw_bval)
            if bad_b:
                budget_quarantine = True
            elif bv is not None:
                explicit_budgets.append(bv)

        sequel_base_dur: float | None = None
        sequel_target_vals: list[float] = []
        if op_raw == "extend_film":
            base_vals: list[float] = []
            target_vals: list[float] = []
            for _c in all_containers:
                bf, bad_bf = _parse_pos_float_field(_c.get("base_duration"))
                if bad_bf:
                    budget_quarantine = True
                elif bf is not None:
                    base_vals.append(bf)
                tf, bad_tf = _parse_pos_float_field(_c.get("target_duration"))
                if bad_tf:
                    budget_quarantine = True
                elif tf is not None:
                    target_vals.append(tf)
            if base_vals:
                if max(base_vals) - min(base_vals) > 0.05:
                    budget_quarantine = True
                sequel_base_dur = base_vals[0]
            if target_vals:
                if max(target_vals) - min(target_vals) > 0.05:
                    budget_quarantine = True
                sequel_target_vals = list(target_vals)
            if base_vals and target_vals:
                derived_ext = min(target_vals) - max(base_vals)
                iv_ext = int(round(derived_ext))
                if 4 <= iv_ext <= 90 and abs(derived_ext - iv_ext) <= 0.05:
                    explicit_budgets.append(iv_ext)
                else:
                    budget_quarantine = True
            elif target_vals and explicit_budgets and (min(target_vals) + 0.05 < max(explicit_budgets)):
                # Total film duration cannot be smaller than extension duration!
                budget_quarantine = True

        # Check all independently persisted reel_plan sources BEFORE merging!
        rp_candidates = [
            cand
            for cand in (
                raw.get("reel_plan"),
                raw_spec_obj.get("reel_plan"),
                raw_settings_obj.get("reel_plan"),
                raw_spec_settings.get("reel_plan"),
            )
            if cand is not None
        ]
        preserved_reel_plan: list[dict[str, Any]] | None = None
        valid_rps: list[list[dict[str, Any]]] = []
        for raw_rp_cand in rp_candidates:
            if (
                isinstance(raw_rp_cand, list)
                and len(raw_rp_cand) > 0
                and all(
                    isinstance(x, dict)
                    and not isinstance(x.get("reel"), bool)
                    and isinstance(x.get("reel"), int)
                    and x["reel"] == i
                    and not isinstance(x.get("duration_sec"), bool)
                    and isinstance(x.get("duration_sec"), int)
                    and 4 <= x["duration_sec"] <= 30
                    for i, x in enumerate(raw_rp_cand, 1)
                )
            ):
                valid_rps.append(raw_rp_cand)
            else:
                budget_quarantine = True
        if valid_rps:
            first_sig = [(int(x["reel"]), int(x["duration_sec"])) for x in valid_rps[0]]
            if any([(int(x["reel"]), int(x["duration_sec"])) for x in rp] != first_sig for rp in valid_rps[1:]):
                budget_quarantine = True
            else:
                preserved_reel_plan = valid_rps[0]

        if len(set(explicit_budgets)) > 1:
            budget_quarantine = True
        if explicit_budgets:
            resolved_budget = min(explicit_budgets)
            if preserved_reel_plan is not None and sum(int(x["duration_sec"]) for x in preserved_reel_plan) != resolved_budget:
                budget_quarantine = True
        elif preserved_reel_plan is not None:
            resolved_budget = sum(int(x["duration_sec"]) for x in preserved_reel_plan)
            if not (4 <= resolved_budget <= 90):
                budget_quarantine = True
        elif raw_shots_list:
            parsed_sdurs = [
                _parse_budget_field(sh.get("duration_sec") if sh.get("duration_sec") is not None else sh.get("duration"))
                for sh in raw_shots_list
            ]
            if all(d is not None and not bad for d, bad in parsed_sdurs):
                resolved_budget = sum(d for d, _ in parsed_sdurs if d is not None)
                if not (4 <= resolved_budget <= 90):
                    budget_quarantine = True
            else:
                resolved_budget = 4
                if not is_dub and status != "done":
                    budget_quarantine = True
        else:
            if not is_dub and status != "done":
                budget_quarantine = True
                resolved_budget = 4
            else:
                resolved_budget = max(4, min(90, int(round(actual_dur)))) if actual_dur else 12

        # P0-R14-01: Validate sequel target/base declarations AFTER fallback-derived budgets (reel_plan / shots)!
        if op_raw == "extend_film" and sequel_target_vals and resolved_budget > 0:
            if sequel_base_dur is not None:
                if (
                    min(sequel_target_vals) + 0.05 < sequel_base_dur + resolved_budget
                    or abs((min(sequel_target_vals) - sequel_base_dur) - resolved_budget) > 0.05
                ):
                    budget_quarantine = True
            elif min(sequel_target_vals) + 0.05 < resolved_budget:
                budget_quarantine = True

        char_aid: str | None = None
        scene_aid: str | None = None
        restored_refs: list[tuple[str, Path]] = []
        missing_declared_ref = False
        missing_declared_ref_roles: list[str] = []
        if not is_dub:
            ref_containers = (raw, raw_spec_obj, raw_settings_obj, raw_spec_settings)
            char_aid, char_path, char_missing = _restore_legacy_ref(
                ref_containers,
                keys=("character_ref_file", "character_image", "character_ref", "ref_image_file", "ref_image", "character_asset_id"),
                role="character",
                pid=pid,
            )
            scene_aid, scene_path, scene_missing = _restore_legacy_ref(
                ref_containers,
                keys=("scene_ref_file", "scene_image", "scene_ref", "scene_asset_id"),
                role="scene",
                pid=pid,
            )
            if char_path is not None:
                restored_refs.append(("character", char_path))
            if scene_path is not None:
                restored_refs.append(("scene", scene_path))
            if char_missing:
                missing_declared_ref_roles.append("character")
            if scene_missing:
                missing_declared_ref_roles.append("scene")
            # P1-R12-02: Preserve pre-existing unresolved-reference declarations and missing roles from raw & raw.spec!
            for holder in (raw, raw_spec_obj):
                pre_roles = holder.get("missing_declared_ref_roles")
                if isinstance(pre_roles, list):
                    for rname in pre_roles:
                        if rname in ("character", "scene") and rname not in missing_declared_ref_roles:
                            missing_declared_ref_roles.append(rname)
            pre_missing_flag = bool(raw.get("missing_declared_ref")) or bool(raw_spec_obj.get("missing_declared_ref"))
            missing_declared_ref = bool(missing_declared_ref_roles) or pre_missing_flag

        resolved_locale = "en-US" if any(_c.get("locale") == "en-US" for _c in all_containers) else "zh-CN"
        spec: dict[str, Any] = {
            "settings": {
                "title": job_title,
                "script": job_script,
                "duration_sec": max(4, min(90, int(resolved_budget))),
                "aspect_ratio": _req_str(raw.get("aspect_ratio"), default="", max_len=16) or _req_str(raw_spec_obj.get("aspect_ratio"), default="", max_len=16) or _req_str(merged_raw_settings.get("aspect_ratio"), default="16:9", max_len=16),
                "director_preset": _req_str(raw.get("director_preset"), default="", max_len=64) or _req_str(raw_spec_obj.get("director_preset"), default="", max_len=64) or _req_str(merged_raw_settings.get("director_preset"), default="auto", max_len=64),
                "style_bible": _req_str(raw.get("style_bible"), default="", max_len=4000) or _req_str(raw_spec_obj.get("style_bible"), default="", max_len=4000) or _req_str(merged_raw_settings.get("style_bible"), default="", max_len=4000),
                "protagonist": _req_str(raw.get("protagonist"), default="", max_len=4000) or _req_str(raw_spec_obj.get("protagonist"), default="", max_len=4000) or _req_str(merged_raw_settings.get("protagonist"), default="", max_len=4000),
                "character_asset_id": char_aid,
                "scene_asset_id": scene_aid,
                "cinema_mode": None if is_dub else cinema_mode_str,
                "locale": resolved_locale,
            }
        }
        if preserved_reel_plan is not None:
            spec["reel_plan"] = preserved_reel_plan
        if dub_source_aid is not None:
            spec["source_asset_id"] = dub_source_aid

        orig_failed_stage = _req_str(raw.get("failed_stage"), default="", max_len=32)
        raw_f_reel = raw.get("failed_reel")
        orig_failed_reel: int | None = (
            raw_f_reel if (isinstance(raw_f_reel, int) and not isinstance(raw_f_reel, bool) and raw_f_reel >= 1) else None
        )
        if not is_dub:
            # P1-R3-04, P0-R11-02, P1-R12-03 & P1-R12-04: Preserve approved_blueprint distinction separately from ordinary blueprint,
            # and reconstruct full multi-reel partition for empty-shot films (e.g. 45s -> [25, 20])!
            raw_app_bp = raw.get("approved_blueprint") if isinstance(raw.get("approved_blueprint"), dict) else None
            spec_app_bp = raw_spec_obj.get("approved_blueprint") if isinstance(raw_spec_obj.get("approved_blueprint"), dict) else None
            if raw_app_bp is not None and spec_app_bp is not None and raw_app_bp != spec_app_bp:
                budget_quarantine = True
            persisted_approved_bp = raw_app_bp if raw_app_bp is not None else spec_app_bp

            raw_plain_bp = raw.get("blueprint") if isinstance(raw.get("blueprint"), dict) else None
            spec_plain_bp = raw_spec_obj.get("blueprint") if isinstance(raw_spec_obj.get("blueprint"), dict) else None
            if raw_plain_bp is not None and spec_plain_bp is not None and raw_plain_bp != spec_plain_bp:
                budget_quarantine = True
            persisted_plain_bp = raw_plain_bp if raw_plain_bp is not None else spec_plain_bp

            if persisted_approved_bp is not None:
                spec["approved_blueprint"] = persisted_approved_bp
                if persisted_plain_bp is not None:
                    spec["blueprint"] = persisted_plain_bp
                active_bp = persisted_approved_bp
                from_approved_bp = True
            elif persisted_plain_bp is not None:
                spec["blueprint"] = persisted_plain_bp
                active_bp = persisted_plain_bp
                from_approved_bp = False
            else:
                if not raw_shots_list and preserved_reel_plan is None and 4 <= int(resolved_budget) <= 90:
                    reconstructed_rp = plan_reel_durations(int(resolved_budget), cinema_mode_str)
                    spec["reel_plan"] = reconstructed_rp
                else:
                    reconstructed_rp = preserved_reel_plan
                active_bp = _reconstruct_legacy_blueprint(
                    raw,
                    raw_shots_list,
                    default_duration=resolved_budget,
                    reel_plan=reconstructed_rp,
                    cinema_mode=cinema_mode_str,
                    title=job_title,
                    script=job_script,
                )
                spec["blueprint"] = active_bp
                from_approved_bp = False

            # P0-R12-01: Preserve pre-existing billing reconciliation latches monotonically!
            if persisted_post_gen_ev:
                spec["post_generation_billing_evidence"] = True
            if persisted_recon_req:
                spec["reconciliation_required"] = True

            # P1-R9-05, P1-R11-02 & P1-R12-02: Persist unresolved declared reference protection & per-role list unconditionally!
            if missing_declared_ref:
                spec["missing_declared_ref"] = True
                if missing_declared_ref_roles:
                    spec["missing_declared_ref_roles"] = missing_declared_ref_roles
                spec["post_generation_billing_evidence"] = True
                spec["reconciliation_required"] = True
            if budget_quarantine:
                spec["post_generation_billing_evidence"] = True
                spec["reconciliation_required"] = True
            # P0-R6-04, P0-R7-03, P0-R7-04, P0-R8-01..03, P0-R9-02 & P0-R11-02: Authoritative classification preserving failed_reel & budget!
            orig_out_ref = bool(
                raw.get("output_file")
                or raw.get("final_file")
                or raw.get("output_asset_id")
                or _safe_int(raw.get("media_revision"), 0) >= 1
            )
            orig_err_str = _req_str(raw.get("error_code"), default="", max_len=64)
            orig_stage_code = _req_str(raw.get("stage_code"), default="", max_len=64)
            orig_stage_params = raw.get("stage_params") if isinstance(raw.get("stage_params"), dict) else {}
            auth_dur, auth_rp, budget_contradicted = evaluate_authorized_generation_budget(
                operation=op_raw,
                spec=spec,
                base_duration=sequel_base_dur if op_raw == "extend_film" else None,
                target_duration=(
                    min(sequel_target_vals)
                    if (op_raw == "extend_film" and sequel_target_vals)
                    else (resolved_budget if op_raw != "extend_film" else None)
                ),
                extension_duration=resolved_budget if op_raw == "extend_film" else None,
                shots=shots_migrated,
            )
            post_ev, recon_ev = classify_cinema_billing_evidence(
                status=orig_status,
                failed_stage=orig_failed_stage,
                active_node=_req_str(raw.get("active_node"), default="", max_len=32),
                stage_code=orig_stage_code,
                stage_params=orig_stage_params,
                error_code=orig_err_str,
                failed_reel=orig_failed_reel,
                shots=shots_migrated,
                shots_corrupt=unpreservable_shots,
                output_asset_id=(output_aid or ("legacy_out_ref" if orig_out_ref else None)),
                media_revision=_safe_int(raw.get("media_revision"), 0),
                spec=spec,
                blueprint=active_bp,
                cinema_mode=cinema_mode_str,
                authorized_duration=auth_dur,
                reel_plan=auth_rp,
                budget_contradicted=(budget_contradicted or budget_quarantine),
            )
            if post_ev:
                spec["post_generation_billing_evidence"] = True
            if recon_ev or (orig_out_ref and output_aid is None):
                spec["reconciliation_required"] = True

            # P1-R7-06, P1-R8-08, P1-R12-04 & P1-R14-04: Suppress incompatible recovery modes whenever stored generation_fingerprint cannot match reconstructed inputs;
            # skip fingerprint compilation when already quarantined for structural/reconciliation defects!
            has_stored_fp = any(str(s.get("generation_fingerprint") or "").strip() for s in shots_migrated)
            if has_stored_fp and op_raw != "extend_film" and not spec.get("reconciliation_required"):
                if missing_declared_ref or not _checkpoints_fingerprint_compatible(
                    cinema_mode_str,
                    spec["settings"],
                    active_bp,
                    shots_migrated,
                    restored_refs,
                    is_sequel=False,
                    from_approved_bp=from_approved_bp,
                ):
                    spec["post_generation_billing_evidence"] = True
                    spec["reconciliation_required"] = True

        parent_leg = _req_str(raw.get("parent_job_id"), default="", max_len=128)
        mapped_parent = id_map.get(parent_leg, parent_leg) if parent_leg else None
        if op_raw == "extend_film" and mapped_parent:
            pending_sequel_isolation.append((jid, pid, mapped_parent, list(restored_refs)))

        # P1-R7-02: ANY screen_dub job in awaiting_review without a valid preserved dub_plan (including non-dict/missing dub_plan!)
        # MUST transition to failed + PRIVACY_SCAN_FAILED so recoverable jobs route consistently to reanalyze!
        if is_dub and status == "awaiting_review" and dub_plan is None:
            status = "failed"

        safe_err_code = sanitize_public_error_code(raw.get("error_code")) if status == "failed" else None
        if is_dub and status == "failed" and dub_plan is None and (raw.get("dub_plan") is not None or orig_status == "awaiting_review"):
            safe_err_code = "PRIVACY_SCAN_FAILED"
        elif is_dub and contradictory_dub_output and status == "failed" and safe_err_code == "INTERNAL_ERROR":
            safe_err_code = "RENDER_FAILED"
        elif not is_dub and unpreservable_shots and status == "failed":
            safe_err_code = "NEEDS_RECONCILIATION"
        if op_raw == "extend_film" and resolved_budget > 0:
            ext_dur_f: float | None = float(resolved_budget)
            # P0-R14-01 & P0-R15-01: Preserve original declared sequel target_duration; do NOT fabricate target=extension when base is unknown!
            if sequel_target_vals:
                target_dur_f = round(min(sequel_target_vals), 3)
            elif sequel_base_dur is not None:
                target_dur_f = round(sequel_base_dur + resolved_budget, 3)
            else:
                target_dur_f = 0.0
        else:
            ext_dur_f = None
            target_dur_f = float(resolved_budget) if (not is_dub and resolved_budget > 0) else _safe_float(raw_dur_val, 0.0)

        with db.transaction() as conn:
            if repo.get_job_raw(jid, conn) is not None:
                continue
            repo.insert_job(
                {
                    "id": jid,
                    "project_id": pid,
                    "title": job_title,
                    "operation": op_raw,
                    "cinema_mode": None if is_dub else cinema_mode_str,
                    "storyboard_id": None,
                    "status": status,
                    "active_node": "review" if status == "awaiting_review" else None,
                    "progress": 100 if status == "done" else (50 if status == "awaiting_review" else 0),
                    "stage_code": "DONE" if status == "done" else ("AWAITING_REVIEW" if status == "awaiting_review" else "FAILED"),
                    "stage_params": {},
                    "stage_text": "Migrated from legacy workspace.",
                    "steps": default_dub_steps() if is_dub else default_cinema_steps(cinema_mode_str),
                    "spec": spec,
                    "shots": shots_migrated,
                    "dub_plan": dub_plan,
                    "dispatch_id": str(uuid.uuid4()),
                    "media_revision": 1 if output_aid else 0,
                    "output_asset_id": output_aid,
                    "preview_asset_id": preview_aid,
                    "parent_job_id": mapped_parent,
                    "parent_title": _req_str(raw.get("parent_title"), default="", max_len=120) or None,
                    "parent_revision": 1 if mapped_parent else None,
                    "base_duration": sequel_base_dur if op_raw == "extend_film" else None,
                    "extension_duration": ext_dur_f,
                    "target_duration": target_dur_f if target_dur_f > 0 else None,
                    "actual_duration": actual_dur,
                    "error_code": safe_err_code,
                    "error_message": None,
                    "failed_stage": (orig_failed_stage or None) if status == "failed" else None,
                    "failed_reel": orig_failed_reel if status == "failed" else None,
                    "created_at": _req_str(raw.get("created_at"), default=utc_now_iso(), max_len=64),
                },
                conn,
            )
            if preview_aid and (not is_dub or (status == "done" and output_aid is not None)):
                conn.execute(
                    "UPDATE projects SET cover_asset_id = COALESCE(cover_asset_id, ?), updated_at = ? WHERE id = ?",
                    (preview_aid, utc_now_iso(), pid),
                )
            if is_dub and status == "done" and output_aid and dub_source_aid:
                record_screen_dub_publication(
                    conn,
                    asset_id=output_aid,
                    job_id=jid,
                    project_id=pid,
                    source_asset_id=dub_source_aid,
                    media_revision=1,
                    thumbnail_asset_id=preview_aid,
                )
            report["jobs"] += 1

    # Second pass (P1-12, P1-R7-06 & P1-R8-08): isolate parent media for ALL sequel generations & verify sequel checkpoint fingerprints!
    for child_jid, pid, parent_jid, child_refs in pending_sequel_isolation:
        parent_media = imported_output_paths.get(parent_jid)
        if parent_media is None or not parent_media.is_file():
            continue
        iso_rel = f"projects/{pid}/jobs/{child_jid}/parent_isolated.mp4"
        iso_dest = safe_resolve_under(cfg.data_dir, iso_rel)
        try:
            isolate_parent_media(parent_media, iso_dest)
            cur_job = repo.get_job_raw(child_jid)
            if cur_job is not None:
                upd_spec = dict(cur_job["spec"])
                upd_spec["parent_isolated_file"] = str(iso_dest)
                cur_shots = list(cur_job.get("shots") or [])
                if not upd_spec.get("reconciliation_required") and any(str(s.get("generation_fingerprint") or "").strip() for s in cur_shots):
                    seq_bp = upd_spec.get("approved_blueprint") or upd_spec.get("blueprint") or {}
                    seq_from_approved = isinstance(upd_spec.get("approved_blueprint"), dict)
                    if not _checkpoints_fingerprint_compatible(
                        str(cur_job.get("cinema_mode") or "native_extend"),
                        dict(upd_spec.get("settings") or {}),
                        dict(seq_bp) if isinstance(seq_bp, dict) else {},
                        cur_shots,
                        child_refs,
                        is_sequel=True,
                        parent_iso_path=iso_dest,
                        from_approved_bp=seq_from_approved,
                    ):
                        upd_spec["post_generation_billing_evidence"] = True
                        upd_spec["reconciliation_required"] = True
                upd_patch: dict[str, Any] = {"spec": upd_spec}
                p_info = probe_av_streams(iso_dest)
                if p_info["valid_video"] and not p_info.get("probe_error") and float(p_info["duration"]) > 0.0:
                    p_dur = round(float(p_info["duration"]), 3)
                    cur_base = cur_job.get("base_duration")
                    if cur_base is None:
                        upd_patch["base_duration"] = p_dur
                        if cur_job.get("target_duration") is None and cur_job.get("extension_duration") is not None:
                            upd_patch["target_duration"] = round(p_dur + float(cur_job["extension_duration"]), 3)
                    elif abs(float(cur_base) - p_dur) > 0.25:
                        # P0-R16-01: Persisted base_duration disagrees with authenticated isolated parent media!
                        upd_spec["post_generation_billing_evidence"] = True
                        upd_spec["reconciliation_required"] = True
                    # Reconcile authorized sequel generation budget & blueprint/shots against isolated parent media!
                    seq_auth_dur, seq_auth_rp, seq_contradicted = evaluate_authorized_generation_budget(
                        operation="extend_film",
                        spec=upd_spec,
                        base_duration=upd_patch.get("base_duration", cur_base),
                        target_duration=upd_patch.get("target_duration", cur_job.get("target_duration")),
                        extension_duration=cur_job.get("extension_duration"),
                        shots=cur_shots,
                    )
                    seq_bp_chk = upd_spec.get("approved_blueprint") or upd_spec.get("blueprint")
                    sh_ok, _sh_reason = validate_shot_collection(
                        cur_shots,
                        seq_bp_chk if isinstance(seq_bp_chk, dict) else None,
                        cinema_mode=str(cur_job.get("cinema_mode") or "native_extend"),
                        authorized_duration=seq_auth_dur,
                        reel_plan=seq_auth_rp,
                    )
                    if seq_contradicted or not sh_ok:
                        upd_spec["post_generation_billing_evidence"] = True
                        upd_spec["reconciliation_required"] = True
                else:
                    upd_spec["post_generation_billing_evidence"] = True
                    upd_spec["reconciliation_required"] = True
                repo.update_job_fields(child_jid, upd_patch, bump_state_revision=False)
        except Exception:
            continue

    return report
