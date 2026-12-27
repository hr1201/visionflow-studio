from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from visionflow.cinema.native_runner import (
    KNOWN_PHASES,
    PROTECTED_PHASES,
    PROTECTED_PHASE_TO_ERROR,
    CinemaExecutionError,
    _ensure_shot_slots,
    _has_prior_billing_evidence,
    _is_valid_committed_clip,
    _poll_until_complete,
)
from visionflow.cinema.prompt_compiler import compile_reel_prompt, compute_reel_fingerprint
from visionflow.media.ffmpeg import FFmpegError, VIDEO_API_SIZE_MAP, probe_av_streams, render_legacy_film, resolve_native_reel_timeline
from visionflow.media.subtitles import collect_dialogue_events
from visionflow.media.thumbnails import file_sha256
from visionflow.providers.video_api import (
    OpenAICompatVideoProvider,
    VideoProviderError,
    VideoSubmissionAmbiguousError,
    VideoTaskExpiredError,
)


def execute_legacy_cinema_job(
    *,
    work_dir: Path,
    settings: dict[str, Any],
    blueprint: dict[str, Any],
    internal_state: dict[str, Any],
    video_provider: OpenAICompatVideoProvider,
    on_checkpoint: Callable[[dict[str, Any]], None],
    on_progress: Callable[[str, dict[str, Any], int], None] | None = None,
    from_approved_bp: bool = False,
    selected_resume_mode: str | None = None,
    has_post_gen_billing_evidence: bool = False,
    reconciliation_required: bool = False,
    authorized_duration: int | float | None = None,
    reel_plan: list[dict[str, Any]] | None = None,
    poll_interval_sec: float = 0.05,
) -> dict[str, Any]:
    """Execute classic storyboard_i2v Cinema mode with full checkpoint & zero-duplicate-POST protection."""
    work_dir.mkdir(parents=True, exist_ok=True)
    if reconciliation_required:
        raise CinemaExecutionError(
            "NEEDS_RECONCILIATION",
            "Job requires manual reconciliation before automated execution.",
            failed_stage="video",
        )
    mode = (selected_resume_mode or "").strip()
    aspect = str(settings.get("aspect_ratio") or "16:9")
    api_size = VIDEO_API_SIZE_MAP.get(aspect, "1280x720")
    eff_budget = (
        authorized_duration
        if authorized_duration is not None
        else (settings.get("duration_sec") if settings.get("duration_sec") is not None else settings.get("duration"))
    )
    shots = _ensure_shot_slots(
        blueprint,
        internal_state,
        is_sequel=False,
        cinema_mode="storyboard_i2v",
        authorized_duration=eff_budget,
        reel_plan=reel_plan,
    )
    reels = blueprint.get("reels") or []
    total_reels = len(shots)

    if mode == "render_only":
        for idx, (shot, reel) in enumerate(zip(shots, reels), 1):
            if not _is_valid_committed_clip(shot):
                raise CinemaExecutionError(
                    "CHECKPOINT_INVALID",
                    f"Legacy shot {idx} failed digest or video stream verification.",
                    failed_stage="render",
                    failed_reel=idx,
                )
            # P1-11: enforce stored generation_fingerprint on legacy render_only!
            stored_fp = str(shot.get("generation_fingerprint") or "").strip()
            if stored_fp:
                compiled = compile_reel_prompt(reel, settings, is_extend=False, from_approved_bp=from_approved_bp)
                img_p = Path(str(shot.get("image_file") or ""))
                img_sha = file_sha256(img_p) if img_p.is_file() else ""
                fp = compute_reel_fingerprint(compiled, int(reel["duration_sec"]), aspect, False, ref_image_sha256=img_sha)
                if stored_fp != fp:
                    raise CinemaExecutionError(
                        "CHECKPOINT_INVALID",
                        f"Legacy shot {idx} fingerprint does not match current inputs.",
                        failed_stage="render",
                        failed_reel=idx,
                    )
    else:
        for idx, (shot, reel) in enumerate(zip(shots, reels), 1):
            phase = str(shot.get("submission_phase") or "unsubmitted").strip()
            if phase in PROTECTED_PHASES:
                raise CinemaExecutionError(
                    PROTECTED_PHASE_TO_ERROR[phase],
                    f"Shot {idx} is in protected state ({phase}).",
                    failed_stage="video",
                    failed_reel=idx,
                )
            if phase == "submitting" or phase not in KNOWN_PHASES:
                shot["submission_phase"] = "needs_reconciliation"
                on_checkpoint(internal_state)
                raise CinemaExecutionError("NEEDS_RECONCILIATION", f"Shot {idx} submission was ambiguous.", failed_stage="video", failed_reel=idx)

            # P1-11: validate stored generation_fingerprint BEFORE reusing committed clip or remote task!
            stored_fp = str(shot.get("generation_fingerprint") or "").strip()
            if stored_fp and phase in ("committed", "submitted", "remote_completed"):
                compiled_chk = compile_reel_prompt(reel, settings, is_extend=False, from_approved_bp=from_approved_bp)
                img_chk = Path(str(shot.get("image_file") or ""))
                img_sha_chk = file_sha256(img_chk) if img_chk.is_file() else ""
                fp_chk = compute_reel_fingerprint(compiled_chk, int(reel["duration_sec"]), aspect, False, ref_image_sha256=img_sha_chk)
                if stored_fp != fp_chk:
                    shot["submission_phase"] = "needs_reconciliation"
                    on_checkpoint(internal_state)
                    raise CinemaExecutionError(
                        "NEEDS_RECONCILIATION",
                        f"Shot {idx} inputs changed relative to retained checkpoint.",
                        failed_stage="video",
                        failed_reel=idx,
                    )

            if phase == "committed":
                if not _is_valid_committed_clip(shot):
                    shot["submission_phase"] = "needs_reconciliation"
                    on_checkpoint(internal_state)
                    raise CinemaExecutionError("CHECKPOINT_INVALID", f"Shot {idx} clip failed verification.", failed_stage="video", failed_reel=idx)
                continue

            if mode in ("poll_existing", "redownload_existing") and phase == "unsubmitted":
                raise CinemaExecutionError("RESUME_MODE_BOUNDARY", f"Cannot submit shot {idx} under {mode}.", failed_stage="video", failed_reel=idx)

            if phase == "unsubmitted":
                if has_post_gen_billing_evidence or _has_prior_billing_evidence(shot):
                    shot["submission_phase"] = "needs_reconciliation"
                    on_checkpoint(internal_state)
                    raise CinemaExecutionError("NEEDS_RECONCILIATION", f"Shot {idx} retains prior billing evidence.", failed_stage="video", failed_reel=idx)
                # Generate keyframe still if not yet saved — P1-R4-02: regenerate missing files into CURRENT dispatch's work_dir!
                retained_img_str = str(shot.get("image_file") or "").strip()
                retained_img = Path(retained_img_str) if retained_img_str else None
                if retained_img is not None and retained_img.is_file():
                    img_path = retained_img
                else:
                    img_path = work_dir / f"shot_{idx:02d}.png"
                    if on_progress:
                        on_progress("GENERATING_IMAGES", {"reel": idx, "total_reels": total_reels}, 15 + int((idx - 1) * 20 / total_reels))
                    img_prompt = f"{reel.get('subject', '')}, {reel.get('environment', '')}, {reel.get('lighting', '')}".strip(", ")
                    try:
                        img_bytes = video_provider.generate_image(img_prompt or settings.get("script", ""), size=api_size)
                    except VideoProviderError as exc:
                        raise CinemaExecutionError("IMAGE_GENERATION_FAILED", exc.message, failed_stage="images", failed_reel=idx) from exc
                    img_path.write_bytes(img_bytes)
                    shot["image_file"] = str(img_path)
                    on_checkpoint(internal_state)

                compiled = compile_reel_prompt(reel, settings, is_extend=False, from_approved_bp=from_approved_bp)
                fp = compute_reel_fingerprint(compiled, int(reel["duration_sec"]), aspect, False, ref_image_sha256=file_sha256(img_path))
                shot["submission_phase"] = "submitting"
                shot["pending_generation_fingerprint"] = fp
                on_checkpoint(internal_state)

                try:
                    sub = video_provider.submit_video(
                        prompt=compiled,
                        seconds=int(reel["duration_sec"]),
                        size=api_size,
                        input_reference=img_path,
                    )
                except VideoSubmissionAmbiguousError as exc:
                    shot["submission_phase"] = "needs_reconciliation"
                    on_checkpoint(internal_state)
                    raise CinemaExecutionError("NEEDS_RECONCILIATION", exc.message, failed_stage="video", failed_reel=idx) from exc
                except VideoProviderError as exc:
                    # P1-R5-02: Clear tentative fingerprint ONLY on definitive provider non-acceptance (e.g. HTTP 429)
                    shot["submission_phase"] = "unsubmitted"
                    shot.pop("pending_generation_fingerprint", None)
                    on_checkpoint(internal_state)
                    raise CinemaExecutionError(exc.code, exc.message, failed_stage="video", failed_reel=idx, retry_after_sec=exc.retry_after_sec) from exc

                shot["generation_fingerprint"] = fp
                shot.pop("pending_generation_fingerprint", None)
                shot["muse_task_id"] = str(sub["id"])
                shot["video_url"] = sub.get("video_url")
                shot["submission_phase"] = "remote_completed" if sub.get("status") in ("completed", "succeeded", "done") else "submitted"
                on_checkpoint(internal_state)
                phase = shot["submission_phase"]

            tid = str(shot.get("muse_task_id") or "").strip()
            if not tid:
                shot["submission_phase"] = "needs_reconciliation"
                on_checkpoint(internal_state)
                raise CinemaExecutionError("NEEDS_RECONCILIATION", f"Shot {idx} missing task ID.", failed_stage="video", failed_reel=idx)

            if phase == "submitted" or (mode == "poll_existing" and phase != "committed"):
                try:
                    poll_res = _poll_until_complete(video_provider, tid, poll_interval_sec=poll_interval_sec)
                except VideoTaskExpiredError as exc:
                    shot["submission_phase"] = "task_expired"
                    on_checkpoint(internal_state)
                    raise CinemaExecutionError("TASK_EXPIRED", exc.message, failed_stage="video", failed_reel=idx) from exc
                except CinemaExecutionError as exc:
                    if exc.error_code == "REMOTE_FAILED":
                        shot["submission_phase"] = "remote_failed"
                        on_checkpoint(internal_state)
                    raise CinemaExecutionError(exc.error_code, exc.message, failed_stage="video", failed_reel=idx) from exc
                except VideoProviderError as exc:
                    raise CinemaExecutionError(exc.code, exc.message, failed_stage="video", failed_reel=idx) from exc
                shot["video_url"] = poll_res.get("video_url") or shot.get("video_url")
                shot["submission_phase"] = "remote_completed"
                on_checkpoint(internal_state)

            clip_dest = work_dir / f"clip_{idx:02d}.mp4"
            try:
                video_provider.download_video(tid, clip_dest, video_url=shot.get("video_url"))
            except VideoTaskExpiredError as exc:
                shot["submission_phase"] = "task_expired"
                on_checkpoint(internal_state)
                raise CinemaExecutionError("TASK_EXPIRED", exc.message, failed_stage="video", failed_reel=idx) from exc
            except VideoProviderError as exc:
                raise CinemaExecutionError(exc.code, exc.message, failed_stage="video", failed_reel=idx) from exc

            if not probe_av_streams(clip_dest)["valid_video"]:
                clip_dest.unlink(missing_ok=True)
                raise CinemaExecutionError("MEDIA_PROBE_FAILED", f"Shot {idx} failed FFprobe validation.", failed_stage="video", failed_reel=idx)

            shot["clip_file"] = str(clip_dest)
            shot["clip_digest"] = file_sha256(clip_dest)
            shot["completed_task_id"] = tid
            shot["video_ok"] = True
            shot["video_fallback"] = False
            shot["submission_phase"] = "committed"
            shot["muse_task_id"] = ""
            on_checkpoint(internal_state)

    if on_progress:
        on_progress("RENDERING", {"progress": 85}, 85)
    try:
        timeline = resolve_native_reel_timeline(shots)
        events = collect_dialogue_events(timeline)
        out_path = work_dir / "final.mp4"
        return render_legacy_film(
            work_dir / "render_tmp",
            aspect,
            [Path(s["clip_file"]) for s in shots],
            out_path,
            subtitle_events=events if events else None,
        )
    except FFmpegError as exc:
        raise CinemaExecutionError("RENDER_FAILED", "Legacy film composition failed.", failed_stage="render") from exc
