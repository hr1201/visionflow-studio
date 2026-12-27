from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable

from visionflow.cinema.prompt_compiler import compile_reel_prompt, compute_reel_fingerprint
from visionflow.media.ffmpeg import (
    FFmpegError,
    VIDEO_API_SIZE_MAP,
    prepare_extend_reference_clip,
    probe_av_streams,
    probe_av_streams_cached,
    render_native_cinema_film,
    resolve_native_reel_timeline,
)
from visionflow.media.subtitles import collect_dialogue_events
from visionflow.media.thumbnails import file_sha256
from visionflow.providers.video_api import (
    OpenAICompatVideoProvider,
    VideoProviderError,
    VideoSubmissionAmbiguousError,
    VideoTaskExpiredError,
)

PROTECTED_PHASES = {"needs_reconciliation", "task_expired", "remote_failed"}
KNOWN_PHASES = {
    "unsubmitted",
    "submitting",
    "submitted",
    "remote_completed",
    "committed",
    "needs_reconciliation",
    "task_expired",
    "remote_failed",
}
PROTECTED_PHASE_TO_ERROR = {
    "needs_reconciliation": "NEEDS_RECONCILIATION",
    "task_expired": "TASK_EXPIRED",
    "remote_failed": "REMOTE_FAILED",
}


class CinemaExecutionError(RuntimeError):
    def __init__(
        self,
        error_code: str,
        message: str,
        *,
        failed_stage: str = "video",
        failed_reel: int | None = None,
        retry_after_sec: int | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.failed_stage = failed_stage
        self.failed_reel = failed_reel
        self.retry_after_sec = retry_after_sec


def _is_valid_committed_clip(shot: dict[str, Any]) -> bool:
    if shot.get("submission_phase") != "committed" or not shot.get("video_ok"):
        return False
    clip_str = str(shot.get("clip_file") or "").strip()
    digest = str(shot.get("clip_digest") or "").strip()
    if not clip_str or not digest:
        return False
    clip_path = Path(clip_str)
    if not clip_path.is_file():
        return False
    if file_sha256(clip_path) != digest:
        return False
    return bool(probe_av_streams(clip_path)["valid_video"])


def _has_prior_billing_evidence(shot: dict[str, Any]) -> bool:
    """P0-04, P0-R4-03 & P1-R5-02: ANY retained upstream submission/completion/media/fingerprint artifact is billing evidence."""
    phase = str(shot.get("submission_phase") or "").strip()
    if phase and phase != "unsubmitted":
        return True
    for key in (
        "muse_task_id",
        "completed_task_id",
        "video_url",
        "clip_file",
        "clip_digest",
        "generation_fingerprint",
        "pending_generation_fingerprint",
    ):
        if str(shot.get(key) or "").strip():
            return True
    if bool(shot.get("video_ok")):
        return True
    return False


def has_cloud_checkpoint(internal_state: dict[str, Any]) -> bool:
    for shot in internal_state.get("shots") or []:
        if not isinstance(shot, dict):
            continue
        if shot.get("muse_task_id") or shot.get("completed_task_id"):
            return True
        if shot.get("submission_phase") in (
            "submitted",
            "remote_completed",
            "needs_reconciliation",
            "task_expired",
            "remote_failed",
        ):
            return True
    return False


PROTECTED_JOB_ERROR_CODES = {"NEEDS_RECONCILIATION", "TASK_EXPIRED", "REMOTE_FAILED"}
POST_GEN_ALWAYS_JOB_BLOCKED_CODES = {
    "PUBLISH_FAILED",
    "RENDER_FAILED",
    "CHECKPOINT_INVALID",
}
REEL_TRANSFER_ERROR_CODES = {
    "VIDEO_DOWNLOAD_FAILED",
    "MEDIA_PROBE_FAILED",
}
POST_GEN_EMPTY_SHOT_BLOCKED_CODES = POST_GEN_ALWAYS_JOB_BLOCKED_CODES | REEL_TRANSFER_ERROR_CODES
POST_GEN_STAGES = frozenset({"audio", "render", "publish"})
POST_GEN_STAGE_CODES = frozenset({"VERIFYING_CLIPS", "PREPARING_AUDIO", "AUDIO_MIXING", "RENDERING", "PUBLISHING", "DONE"})
INFLIGHT_REEL_STAGE_CODES = frozenset({"SUBMITTING_VIDEO", "EXTENDING_VIDEO", "POLLING_VIDEO", "DOWNLOADING_VIDEO"})


def compute_shot_is_extend(cinema_mode: str, reel_idx: int, is_sequel: bool) -> bool:
    """P1-R8-08: Single authoritative extension flag shared across execution and migration."""
    return (str(cinema_mode or "") == "native_extend") and (int(reel_idx) > 1 or bool(is_sequel))


def evaluate_authorized_generation_budget(
    *,
    operation: Any = None,
    spec: dict[str, Any] | None = None,
    base_duration: Any = None,
    target_duration: Any = None,
    extension_duration: Any = None,
    storyboard_reel_plan: list[dict[str, Any]] | None = None,
    shots: Any = None,
) -> tuple[int | None, list[dict[str, Any]] | None, bool]:
    """P0-R10-02 & P0-R14-01: Single authoritative generation budget resolver & contradiction detector
    shared across migration, projection, admission, and execution.
    Returns (authorized_generation_budget, authorized_reel_plan, budget_contradicted).
    """
    spec_d = spec if isinstance(spec, dict) else {}
    settings_d = spec_d.get("settings") if isinstance(spec_d.get("settings"), dict) else {}
    op = str(operation or "").strip().lower()
    contradicted = False

    def _parse_budget_int(val: Any) -> tuple[int | None, bool]:
        if val is None:
            return None, False
        if isinstance(val, bool):
            return None, True
        try:
            fv = float(val)
            if fv == fv and fv != float("inf") and fv != float("-inf"):
                iv = int(round(fv))
                if 4 <= iv <= 90 and abs(fv - iv) <= 1e-4:
                    return iv, False
            return None, True
        except (TypeError, ValueError, OverflowError):
            return None, True

    def _parse_float(val: Any, *, allow_zero: bool = False) -> tuple[float | None, bool]:
        if val is None:
            return None, False
        if isinstance(val, bool):
            return None, True
        try:
            fv = float(val)
            if fv == fv and fv != float("inf") and fv != float("-inf"):
                if (fv >= 0.0) if allow_zero else (fv > 0.0):
                    return fv, False
            return None, True
        except (TypeError, ValueError, OverflowError):
            return None, True

    # Validate reel_plan candidates across storyboard and spec/settings
    rp_raws = [
        cand
        for cand in (storyboard_reel_plan, spec_d.get("reel_plan"), settings_d.get("reel_plan"))
        if cand is not None
    ]
    valid_rps: list[list[dict[str, Any]]] = []
    for raw_rp in rp_raws:
        if (
            isinstance(raw_rp, list)
            and len(raw_rp) > 0
            and all(
                isinstance(x, dict)
                and not isinstance(x.get("reel"), bool)
                and isinstance(x.get("reel"), int)
                and x["reel"] == i
                and not isinstance(x.get("duration_sec"), bool)
                and isinstance(x.get("duration_sec"), int)
                and 4 <= x["duration_sec"] <= 30
                for i, x in enumerate(raw_rp, 1)
            )
        ):
            valid_rps.append(raw_rp)
        else:
            contradicted = True

    reel_plan: list[dict[str, Any]] | None = None
    if valid_rps:
        first_sig = [(int(x["reel"]), int(x["duration_sec"])) for x in valid_rps[0]]
        if any([(int(x["reel"]), int(x["duration_sec"])) for x in rp] != first_sig for rp in valid_rps[1:]):
            contradicted = True
        reel_plan = valid_rps[0]

    if op == "extend_film":
        ext_cands: list[int] = []
        for raw_v in (
            extension_duration,
            spec_d.get("extension_duration"),
            spec_d.get("duration_sec"),
            spec_d.get("duration"),
            settings_d.get("extension_duration"),
            settings_d.get("duration_sec"),
            settings_d.get("duration"),
        ):
            iv, bad = _parse_budget_int(raw_v)
            if bad:
                contradicted = True
            elif iv is not None:
                ext_cands.append(iv)

        base_vals: list[float] = []
        for raw_b in (base_duration, spec_d.get("base_duration"), settings_d.get("base_duration")):
            bf, bad_b = _parse_float(raw_b, allow_zero=True)
            if bad_b:
                contradicted = True
            elif bf is not None:
                base_vals.append(bf)

        target_vals: list[float] = []
        for raw_t in (target_duration, spec_d.get("target_duration"), settings_d.get("target_duration")):
            tf, bad_t = _parse_float(raw_t, allow_zero=False)
            if bad_t:
                contradicted = True
            elif tf is not None:
                target_vals.append(tf)

        if len(set(ext_cands)) > 1:
            contradicted = True
        if base_vals and (max(base_vals) - min(base_vals) > 0.05):
            contradicted = True
        if target_vals and (max(target_vals) - min(target_vals) > 0.05):
            contradicted = True

        # P0-R16-01: ALWAYS reconcile persisted base_duration and target_duration against authenticated isolated parent media!
        probed_parent_dur: float | None = None
        pfile = spec_d.get("parent_isolated_file")
        if isinstance(pfile, str) and pfile.strip():
            try:
                p_path = Path(pfile.strip())
                if p_path.is_file():
                    p_info = probe_av_streams_cached(p_path)
                    if p_info["valid_video"] and not p_info.get("probe_error") and float(p_info["duration"]) > 0.0:
                        probed_parent_dur = float(p_info["duration"])
                    else:
                        contradicted = True
                elif target_vals or base_vals:
                    contradicted = True
            except Exception:
                contradicted = True

        if probed_parent_dur is not None and base_vals:
            if any(abs(b - probed_parent_dur) > 0.25 for b in base_vals):
                contradicted = True

        effective_base: float | None = (
            max([*base_vals, probed_parent_dur])
            if (probed_parent_dur is not None and base_vals)
            else (probed_parent_dur if probed_parent_dur is not None else (max(base_vals) if base_vals else None))
        )

        derived_ext: int | None = None
        if effective_base is not None and target_vals:
            diff = min(target_vals) - effective_base
            iv_diff = int(round(diff))
            tol = 0.25 if probed_parent_dur is not None else 0.05
            if 4 <= iv_diff <= 90 and abs(diff - iv_diff) <= tol:
                derived_ext = iv_diff
                if ext_cands and any(e != iv_diff for e in ext_cands):
                    contradicted = True
            else:
                contradicted = True
            # Also verify raw persisted base_vals against target_vals if both existed
            if base_vals and probed_parent_dur is not None:
                raw_diff = min(target_vals) - max(base_vals)
                if abs(raw_diff - diff) > 0.25:
                    contradicted = True

        if probed_parent_dur is not None and not base_vals:
            base_vals.append(probed_parent_dur)

        shots_sum: int | None = None
        if isinstance(shots, list) and len(shots) > 0:
            parsed_sh: list[int] = []
            for sh in shots:
                if not isinstance(sh, dict):
                    contradicted = True
                    parsed_sh = []
                    break
                sd_raw = sh.get("duration_sec") if sh.get("duration_sec") is not None else sh.get("duration")
                if sd_raw is not None:
                    sd_i, sd_bad = _parse_budget_int(sd_raw)
                    if sd_bad or sd_i is None:
                        contradicted = True
                        parsed_sh = []
                        break
                    parsed_sh.append(sd_i)
            if parsed_sh and len(parsed_sh) == len(shots):
                shots_sum = sum(parsed_sh)

        budget_cands = list(ext_cands)
        if derived_ext is not None:
            budget_cands.append(derived_ext)

        if budget_cands:
            budget: int | None = min(budget_cands)
        elif reel_plan is not None:
            rp_sum = sum(int(x["duration_sec"]) for x in reel_plan)
            budget = rp_sum
            if not (4 <= rp_sum <= 90):
                contradicted = True
        elif shots_sum is not None:
            budget = shots_sum
            if not (4 <= shots_sum <= 90):
                contradicted = True
            # Unresolved sequel lacking explicit extension_duration & base_duration when target_duration is declared
            if target_vals and not base_vals:
                contradicted = True
        else:
            budget = None
            if target_vals:
                # P0-R15-01: Unresolved sequel authorization boundary (target_duration set without base/extension/reel_plan)
                contradicted = True
                budget = max(1, int(min(target_vals)))

        if target_vals and budget is not None:
            if base_vals:
                if min(target_vals) + 0.05 < max(base_vals) + budget:
                    contradicted = True
            else:
                if min(target_vals) + 0.05 < budget:
                    contradicted = True
                    budget = min(budget, max(1, int(min(target_vals))))
    else:
        cands: list[int] = []
        for raw_v in (
            spec_d.get("duration_sec"),
            spec_d.get("duration"),
            spec_d.get("target_duration"),
            settings_d.get("duration_sec"),
            settings_d.get("duration"),
            settings_d.get("target_duration"),
            target_duration,
        ):
            iv, bad = _parse_budget_int(raw_v)
            if bad:
                contradicted = True
            elif iv is not None:
                cands.append(iv)
        if len(set(cands)) > 1:
            contradicted = True
        if cands:
            budget = min(cands)
        elif reel_plan is not None:
            rp_sum = sum(int(x["duration_sec"]) for x in reel_plan)
            budget = rp_sum
            if not (4 <= rp_sum <= 90):
                contradicted = True
        else:
            budget = None

    if reel_plan is not None and budget is not None:
        rp_sum = sum(int(x["duration_sec"]) for x in reel_plan)
        if rp_sum != budget:
            contradicted = True

    return budget, reel_plan, contradicted


def resolve_authorized_generation_budget(
    *,
    operation: Any = None,
    spec: dict[str, Any] | None = None,
    base_duration: Any = None,
    target_duration: Any = None,
    extension_duration: Any = None,
    storyboard_reel_plan: list[dict[str, Any]] | None = None,
) -> tuple[int | None, list[dict[str, Any]] | None]:
    """Backwards-compatible wrapper around evaluate_authorized_generation_budget()."""
    budget, reel_plan, _contradicted = evaluate_authorized_generation_budget(
        operation=operation,
        spec=spec,
        base_duration=base_duration,
        target_duration=target_duration,
        extension_duration=extension_duration,
        storyboard_reel_plan=storyboard_reel_plan,
    )
    return budget, reel_plan


def validate_blueprint_reels(
    blueprint: dict[str, Any] | None,
    *,
    authorized_duration: int | float | None = None,
    reel_plan: list[dict[str, Any]] | None = None,
) -> tuple[bool, str]:
    """P0-R9-04 & P0-R10-02: Validate blueprint reel identities (1..N), durations, reel_plan parity,
    and authorized generation duration budget even when shots is empty.
    """
    if blueprint is None:
        return True, ""
    if not isinstance(blueprint, dict):
        return False, "blueprint must be an object"
    if "reels" not in blueprint:
        return False, "blueprint is missing reels"
    reels = blueprint.get("reels")
    if not isinstance(reels, list) or len(reels) == 0:
        return False, "blueprint has invalid or empty reels"
    total_dur = 0
    for idx, r in enumerate(reels, 1):
        if not isinstance(r, dict):
            return False, f"blueprint reel at position {idx} is not an object"
        bp_reel = r.get("reel")
        if isinstance(bp_reel, bool) or not isinstance(bp_reel, int) or bp_reel != idx:
            return False, f"blueprint reel at position {idx} has mismatched reel identity {bp_reel!r}"
        dur = r.get("duration_sec")
        if isinstance(dur, bool) or not isinstance(dur, int) or not (4 <= dur <= 30):
            return False, f"blueprint reel {idx} has invalid duration_sec {dur!r}"
        # P1-R15-03: Validate text layers and nested dialogue structures/timestamps BEFORE prompt compilation!
        for layer_key in ("subject", "environment", "action", "camera", "lighting", "sound"):
            lv = r.get(layer_key)
            if lv is not None and not isinstance(lv, str):
                return False, f"blueprint reel {idx} has non-string layer {layer_key!r}"
        dlg = r.get("dialogue")
        if dlg is not None:
            if not isinstance(dlg, list):
                return False, f"blueprint reel {idx} has malformed dialogue (expected list)"
            for d_idx, item in enumerate(dlg, 1):
                if not isinstance(item, dict):
                    return False, f"blueprint reel {idx} dialogue item {d_idx} is not an object"
                for skey in ("speaker", "text", "line"):
                    sv = item.get(skey)
                    if sv is not None and not isinstance(sv, str):
                        return False, f"blueprint reel {idx} dialogue item {d_idx} has non-string {skey!r}"
                st_raw, ed_raw = item.get("start_sec"), item.get("end_sec")
                st_f: float | None = None
                ed_f: float | None = None
                # P1-R16-04: Reject explicit null timestamps (`start_sec: null` / `end_sec: null`) before compile_reel_prompt!
                if "start_sec" in item:
                    if st_raw is None or isinstance(st_raw, bool) or not isinstance(st_raw, (int, float)) or not math.isfinite(float(st_raw)) or float(st_raw) < 0.0:
                        return False, f"blueprint reel {idx} dialogue item {d_idx} has invalid start_sec"
                    st_f = float(st_raw)
                if "end_sec" in item:
                    if ed_raw is None or isinstance(ed_raw, bool) or not isinstance(ed_raw, (int, float)) or not math.isfinite(float(ed_raw)) or float(ed_raw) < 0.0:
                        return False, f"blueprint reel {idx} dialogue item {d_idx} has invalid end_sec"
                    ed_f = float(ed_raw)
                if st_f is not None and ed_f is not None and ed_f < st_f:
                    return False, f"blueprint reel {idx} dialogue item {d_idx} has end_sec < start_sec"
        total_dur += dur

    if reel_plan is not None:
        if not isinstance(reel_plan, list) or len(reel_plan) != len(reels):
            return False, f"blueprint reel count {len(reels)} does not match authorized reel_plan length {len(reel_plan) if isinstance(reel_plan, list) else 0}"
        for idx, (r, rp) in enumerate(zip(reels, reel_plan), 1):
            if not isinstance(rp, dict):
                return False, f"authorized reel_plan item {idx} is malformed"
            rp_reel = rp.get("reel")
            rp_dur = rp.get("duration_sec")
            if isinstance(rp_reel, bool) or rp_reel != idx or isinstance(rp_dur, bool) or not isinstance(rp_dur, int) or int(r["duration_sec"]) != rp_dur:
                return False, f"blueprint reel {idx} duration {r['duration_sec']}s does not match authorized reel_plan ({rp_dur!r}s)"

    if authorized_duration is not None and not isinstance(authorized_duration, bool):
        try:
            max_dur = int(round(float(authorized_duration)))
        except (TypeError, ValueError, OverflowError):
            max_dur = 0
        if max_dur > 0 and total_dur > max_dur:
            return False, f"blueprint total duration {total_dur}s exceeds authorized generation budget {max_dur}s"
    return True, ""


def validate_shot_collection(
    shots: Any,
    blueprint: dict[str, Any] | None = None,
    *,
    cinema_mode: str | None = None,
    authorized_duration: int | float | None = None,
    reel_plan: list[dict[str, Any]] | None = None,
) -> tuple[bool, str]:
    """P0-R8-03, P0-R9-03, P0-R9-04 & P0-R10-02: Validate blueprint reel identities/budget, shot reel ordering,
    exact count, and sequential native_extend dependency history before authorization or billable submission.
    """
    bp_ok, bp_reason = validate_blueprint_reels(blueprint, authorized_duration=authorized_duration, reel_plan=reel_plan)
    if not bp_ok:
        return False, bp_reason
    if shots is None:
        return True, ""
    if not isinstance(shots, list):
        return False, "shots collection must be a list"
    if len(shots) == 0:
        return True, ""
    for idx, s in enumerate(shots, 1):
        if not isinstance(s, dict):
            return False, f"shot entry at position {idx} is not an object"
        raw_reel = s.get("reel")
        if isinstance(raw_reel, bool) or not isinstance(raw_reel, int) or raw_reel != idx:
            return False, f"shot at position {idx} has mismatched reel identity {raw_reel!r}"
    if isinstance(blueprint, dict) and "reels" in blueprint:
        reels = blueprint.get("reels") or []
        if len(shots) != len(reels):
            return False, f"shot count {len(shots)} does not match blueprint reel count {len(reels)}"
        # P0-R15-01: Reject shot-vs-blueprint duration contradictions so _ensure_shot_slots never silently inflates shot duration!
        for idx, (s, r) in enumerate(zip(shots, reels), 1):
            s_dur_raw = s.get("duration_sec") if s.get("duration_sec") is not None else s.get("duration")
            if s_dur_raw is not None:
                if isinstance(s_dur_raw, bool) or not isinstance(s_dur_raw, (int, float)) or not math.isfinite(float(s_dur_raw)):
                    return False, f"shot reel {idx} has invalid duration {s_dur_raw!r}"
                if int(round(float(s_dur_raw))) != int(r["duration_sec"]):
                    return False, f"shot reel {idx} duration {s_dur_raw!r}s disagrees with blueprint reel duration {r['duration_sec']}s"

    # P0-R9-03: In native_extend sequential mode, no dependent reel (>1) may have prior generation/billing
    # progress while an earlier prerequisite reel is not a verified committed clip!
    if cinema_mode != "storyboard_i2v" and len(shots) > 1:
        for i in range(1, len(shots)):
            if _has_prior_billing_evidence(shots[i]):
                for j in range(0, i):
                    if not _is_valid_committed_clip(shots[j]):
                        return (
                            False,
                            f"dependency gap: reel {i + 1} has prior progress while prerequisite reel {j + 1} is not committed",
                        )
    return True, ""


def is_reel_tracked_transfer_failure(
    error_code: Any,
    failed_stage: Any,
    failed_reel: Any,
    shots: Any,
    *,
    shots_corrupt: bool = False,
) -> bool:
    """P1-R8-03 & P0-R9-02: True ONLY when a download/probe error has an EXPLICIT failed_reel whose exact slot
    holds an active cloud checkpoint (remote_completed/submitted + muse_task_id). Ambiguous attribution stays protected!
    """
    if shots_corrupt:
        return False
    err = str(error_code or "").strip()
    if err not in REEL_TRANSFER_ERROR_CODES:
        return False
    stage = str(failed_stage or "").strip().lower()
    if stage not in ("", "video"):
        return False
    if not isinstance(shots, list) or len(shots) == 0:
        return False
    if any(not isinstance(s, dict) for s in shots):
        return False
    # P0-R9-02: NEVER relax billing protection when failed_reel attribution is missing/ambiguous!
    if failed_reel is None or isinstance(failed_reel, bool) or not isinstance(failed_reel, int):
        return False
    r_idx = int(failed_reel)
    if not (1 <= r_idx <= len(shots)):
        return False
    target = shots[r_idx - 1]
    if target.get("reel") is not None and (isinstance(target.get("reel"), bool) or target.get("reel") != r_idx):
        return False
    phase = str(target.get("submission_phase") or "").strip()
    tid = str(target.get("muse_task_id") or "").strip()
    return phase in ("remote_completed", "submitted") and bool(tid)


def classify_cinema_billing_evidence(
    *,
    status: Any = None,
    failed_stage: Any = None,
    active_node: Any = None,
    stage_code: Any = None,
    stage_params: Any = None,
    error_code: Any = None,
    failed_reel: Any = None,
    shots: Any = None,
    shots_corrupt: bool = False,
    spec_corrupt: bool = False,
    output_asset_id: Any = None,
    media_revision: Any = 0,
    spec: dict[str, Any] | None = None,
    blueprint: dict[str, Any] | None = None,
    cinema_mode: str | None = None,
    authorized_duration: int | float | None = None,
    reel_plan: list[dict[str, Any]] | None = None,
    budget_contradicted: bool = False,
) -> tuple[bool, bool]:
    """P0-R8-01..03, P0-R9-01..04, P0-R10-01/02, P0-R14-01, P1-R8-03 & P1-R9-05: Authoritative classification of (post_gen_billing_evidence, reconciliation_required)."""
    spec_d = spec if isinstance(spec, dict) else {}
    post_gen = bool(spec_d.get("post_generation_billing_evidence"))
    recon = bool(spec_d.get("reconciliation_required"))
    if spec_d.get("missing_declared_ref") or budget_contradicted:
        post_gen = True
        recon = True

    st = str(status or "").strip().lower()
    f_stage = str(failed_stage or "").strip().lower()
    a_node = str(active_node or "").strip().lower()
    sc_up = str(stage_code or "").strip().upper()
    sp_d = stage_params if isinstance(stage_params, dict) else {}
    err = str(error_code or "").strip()
    try:
        mrev = int(media_revision or 0)
    except (TypeError, ValueError):
        mrev = 0
    raw_out = (output_asset_id is not None and (not isinstance(output_asset_id, str) or bool(output_asset_id.strip()))) or mrev >= 1
    shots_list = shots if isinstance(shots, list) else []
    shots_ok, _reason = validate_shot_collection(
        shots,
        blueprint,
        cinema_mode=cinema_mode,
        authorized_duration=authorized_duration,
        reel_plan=reel_plan,
    )

    if shots_corrupt or spec_corrupt or not shots_ok:
        post_gen = True
        recon = True
    if raw_out:
        post_gen = True
    if st in ("rendering", "done") or f_stage in POST_GEN_STAGES or a_node in POST_GEN_STAGES or sc_up in POST_GEN_STAGE_CODES:
        post_gen = True
        # P0-R11-01: Reaching any post-generation stage (VERIFYING_CLIPS/PREPARING_AUDIO/RENDERING/PUBLISHING)
        # while shots are empty or any reel claims unsubmitted (zero billing evidence) proves lost checkpoint evidence!
        if not shots_list or any(not isinstance(s, dict) or not _has_prior_billing_evidence(s) for s in shots_list):
            recon = True
    if st == "videoing" and (
        not shots_list or not any(isinstance(s, dict) and _has_prior_billing_evidence(s) for s in shots_list)
    ):
        post_gen = True
        recon = True
    # P0-R10-01: Reconcile per-reel progress stage_code/stage_params against the target reel's persisted checkpoint!
    if sc_up in INFLIGHT_REEL_STAGE_CODES:
        raw_sp_reel = sp_d.get("reel")
        if raw_sp_reel is None or isinstance(raw_sp_reel, bool) or not isinstance(raw_sp_reel, int) or raw_sp_reel < 1:
            post_gen = True
            recon = True
        else:
            sp_r = int(raw_sp_reel)
            if sp_r > len(shots_list) or not isinstance(shots_list[sp_r - 1], dict) or not _has_prior_billing_evidence(shots_list[sp_r - 1]):
                post_gen = True
                recon = True
    if err in PROTECTED_JOB_ERROR_CODES:
        post_gen = True
        recon = True
    if err in POST_GEN_ALWAYS_JOB_BLOCKED_CODES:
        post_gen = True
    elif err in REEL_TRANSFER_ERROR_CODES:
        if not is_reel_tracked_transfer_failure(err, f_stage, failed_reel, shots_list, shots_corrupt=shots_corrupt):
            post_gen = True
    return post_gen, recon


def evaluate_resume_mode(
    job_status: str,
    job_category: str,
    internal_state: dict[str, Any],
    *,
    has_dub_plan: bool = False,
    has_source_video: bool = False,
    error_code: str | None = None,
    failed_stage: str | None = None,
    failed_reel: int | None = None,
    output_asset_id: str | None = None,
    media_revision: int = 0,
    has_post_gen_billing_evidence: bool = False,
    reconciliation_required: bool = False,
    blueprint: dict[str, Any] | None = None,
    shots_corrupt: bool = False,
    spec_corrupt: bool = False,
    cinema_mode: str | None = None,
    authorized_duration: int | float | None = None,
    reel_plan: list[dict[str, Any]] | None = None,
) -> str | None:
    """Compute server-authoritative safe ResumeMode per Contract §8.4, P0-04..P0-R10-02 & P1-R8-03."""
    if job_status != "failed":
        return None

    if job_category == "screen_dub":
        if has_dub_plan:
            return "rerender_dub"
        if has_source_video:
            return "reanalyze"
        return None

    err_str = str(error_code or "").strip()
    # P0-R3-03, P0-R6-04 & P0-R8-02: Explicit reconciliation/expiry/remote failure or corrupt storage blocks ALL recovery!
    if reconciliation_required or shots_corrupt or spec_corrupt or err_str in PROTECTED_JOB_ERROR_CODES:
        return None

    raw_shots = internal_state.get("shots")
    shots_ok, _reason = validate_shot_collection(
        raw_shots,
        blueprint,
        cinema_mode=cinema_mode,
        authorized_duration=authorized_duration,
        reel_plan=reel_plan,
    )
    if not shots_ok:
        return None
    shots: list[dict[str, Any]] = list(raw_shots or [])

    has_retained_output = bool(str(output_asset_id or "").strip()) or int(media_revision or 0) >= 1
    f_stage = str(failed_stage or "").strip().lower()
    err_is_post_gen = (
        err_str in POST_GEN_ALWAYS_JOB_BLOCKED_CODES
        or (
            err_str in REEL_TRANSFER_ERROR_CODES
            and not is_reel_tracked_transfer_failure(err_str, f_stage, failed_reel, shots, shots_corrupt=shots_corrupt)
        )
        or f_stage in POST_GEN_STAGES
    )
    has_post_gen_error = err_is_post_gen or bool(has_post_gen_billing_evidence)

    if not shots:
        # P0-R4-03 & P0-R8-01: Retained output media or post-generation failure evidence without shot records blocks fresh POSTs!
        if has_retained_output or has_post_gen_error:
            return None
        return "generate_remaining"

    if all(_is_valid_committed_clip(s) for s in shots):
        return "render_only"

    for s in shots:
        phase = str(s.get("submission_phase") or "unsubmitted").strip()
        if phase not in KNOWN_PHASES or phase in PROTECTED_PHASES or phase == "submitting":
            return None
        # P0-04: contradictory/incomplete checkpoint with completed_task_id or committed without valid clip blocks regeneration!
        if phase == "committed" and not _is_valid_committed_clip(s):
            return None
        if phase == "unsubmitted" and _has_prior_billing_evidence(s):
            return None

    for s in shots:
        phase = str(s.get("submission_phase") or "unsubmitted").strip()
        tid = str(s.get("muse_task_id") or "").strip()
        if phase == "remote_completed" and tid:
            return "redownload_existing"
        if phase == "submitted" and tid:
            return "poll_existing"

    # P0-R5-02: Contradictory job-level finished output or post-generation failure blocks generate_remaining
    # regardless of shot-array length (while preserving verified render_only and GET-only recovery above)!
    if has_retained_output or has_post_gen_error:
        return None

    # Strict P0-04 rule: generate_remaining is ONLY allowed when every shot is either a verified committed clip
    # or explicitly unsubmitted with ZERO prior billing identifiers.
    if all(
        _is_valid_committed_clip(s)
        or (str(s.get("submission_phase") or "unsubmitted").strip() == "unsubmitted" and not _has_prior_billing_evidence(s))
        for s in shots
    ):
        return "generate_remaining"

    return None


def _ensure_shot_slots(
    blueprint: dict[str, Any],
    internal_state: dict[str, Any],
    *,
    is_sequel: bool,
    cinema_mode: str,
    authorized_duration: int | float | None = None,
    reel_plan: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    # P0-R9-04 & P0-R10-02: Always validate blueprint reel identities AND authorized duration budget BEFORE creating empty shot slots!
    bp_ok, bp_reason = validate_blueprint_reels(blueprint, authorized_duration=authorized_duration, reel_plan=reel_plan)
    if not bp_ok:
        raise CinemaExecutionError(
            "NEEDS_RECONCILIATION",
            f"Storyboard blueprint failed reel/budget validation: {bp_reason}",
            failed_stage="video",
        )
    reels = blueprint.get("reels") or []
    existing = internal_state.get("shots")
    if existing is None or (isinstance(existing, list) and len(existing) == 0):
        shots: list[dict[str, Any]] = []
        for idx, reel in enumerate(reels, 1):
            is_ext = compute_shot_is_extend(cinema_mode, idx, is_sequel)
            shots.append(
                {
                    "reel": idx,
                    "duration_sec": int(reel["duration_sec"]),
                    "is_extend": is_ext,
                    "submission_phase": "unsubmitted",
                    "muse_task_id": "",
                    "completed_task_id": "",
                    "generation_fingerprint": "",
                    "clip_file": "",
                    "clip_digest": "",
                    "video_ok": False,
                    "video_fallback": False,
                    "extend_ref_duration": 0.0,
                    "video_url": None,
                    "dialogue": list(reel.get("dialogue") or []),
                }
            )
        internal_state["shots"] = shots
        return shots

    # P0-R8-03, P0-R9-03 & P0-R10-02: Reject malformed, reordered, mismatched, surplus, overbudget, or dependency-gap checkpoints!
    ok, reason = validate_shot_collection(
        existing,
        blueprint,
        cinema_mode=cinema_mode,
        authorized_duration=authorized_duration,
        reel_plan=reel_plan,
    )
    if not ok:
        raise CinemaExecutionError(
            "NEEDS_RECONCILIATION",
            f"Retained shot checkpoints failed structural validation: {reason}",
            failed_stage="video",
        )

    for idx, (slot, reel) in enumerate(zip(existing, reels), 1):
        slot["duration_sec"] = int(reel["duration_sec"])
        slot["is_extend"] = compute_shot_is_extend(cinema_mode, idx, is_sequel)
        slot["dialogue"] = list(reel.get("dialogue") or [])
        raw_phase = str(slot.get("submission_phase") or "").strip()
        if not raw_phase:
            if _has_prior_billing_evidence(slot):
                slot["submission_phase"] = "needs_reconciliation"
            else:
                slot["submission_phase"] = "unsubmitted"
        slot.setdefault("muse_task_id", "")
        slot.setdefault("completed_task_id", "")
        slot.setdefault("video_ok", False)
        slot.setdefault("video_fallback", False)
    return existing


def _poll_until_complete(
    video_provider: OpenAICompatVideoProvider,
    task_id: str,
    *,
    poll_interval_sec: float = 0.05,
    max_polls: int = 360,
    max_wait_sec: float = 900.0,
    on_poll_progress: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """P2-08: Poll with bounded monotonic deadline and gentle backoff when interval >= 0.5s."""
    deadline = time.monotonic() + max(5.0, float(max_wait_sec))
    wait = max(0.01, float(poll_interval_sec))
    for _ in range(max_polls):
        res = video_provider.poll_video(task_id)
        status = str(res.get("status") or "").lower()
        if on_poll_progress is not None:
            on_poll_progress(int(res.get("progress") or 0))
        if status in ("completed", "succeeded", "done", "finished"):
            return res
        if status in ("failed", "error", "cancelled", "canceled"):
            # P1-05: sanitized controlled error text
            raise CinemaExecutionError("REMOTE_FAILED", "Upstream video task reported failure.")
        if time.monotonic() >= deadline:
            break
        time.sleep(wait)
        if poll_interval_sec >= 0.5:
            wait = min(10.0, wait * 1.25)
    raise CinemaExecutionError("PROVIDER_TIMEOUT", "Polling video task exceeded timeout.")


def execute_native_cinema_job(
    *,
    work_dir: Path,
    settings: dict[str, Any],
    blueprint: dict[str, Any],
    internal_state: dict[str, Any],
    video_provider: OpenAICompatVideoProvider,
    on_checkpoint: Callable[[dict[str, Any]], None],
    on_progress: Callable[[str, dict[str, Any], int], None] | None = None,
    ref_image_path: Path | None = None,
    ref_image_role: str | None = None,
    ref_images: list[tuple[str, Path]] | None = None,
    is_sequel: bool = False,
    from_approved_bp: bool = False,
    selected_resume_mode: str | None = None,
    has_post_gen_billing_evidence: bool = False,
    reconciliation_required: bool = False,
    authorized_duration: int | float | None = None,
    reel_plan: list[dict[str, Any]] | None = None,
    poll_interval_sec: float = 0.05,
) -> dict[str, Any]:
    """Execute a native_extend Cinema job with strict zero-duplicate-billing & fingerprint guarantees."""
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
        is_sequel=is_sequel,
        cinema_mode="native_extend",
        authorized_duration=eff_budget,
        reel_plan=reel_plan,
    )
    reels = blueprint.get("reels") or []
    total_reels = len(shots)

    parent_clip: Path | None = None
    parent_dur = 0.0
    if is_sequel:
        p_str = str(internal_state.get("parent_isolated_file") or "").strip()
        parent_clip = Path(p_str) if p_str else None
        if parent_clip is None or not parent_clip.is_file():
            raise CinemaExecutionError("PARENT_MEDIA_INVALID", "Isolated parent media file is missing.", failed_stage="video")
        p_info = probe_av_streams(parent_clip)
        if not p_info["valid_video"]:
            raise CinemaExecutionError("PARENT_MEDIA_INVALID", "Isolated parent media failed validation.", failed_stage="video")
        parent_dur = float(p_info["duration"])

    # P1-R9-06: NEVER silently drop a missing/vanished declared reference image!
    active_refs: list[tuple[str, Path]] = []
    if ref_images is not None:
        for role, p in ref_images:
            if p is None or not p.is_file():
                raise CinemaExecutionError(
                    "CHECKPOINT_INVALID",
                    f"Declared {role} reference image is missing on disk.",
                    failed_stage="video",
                )
            active_refs.append((role, p))
    elif ref_image_path is not None:
        if not ref_image_path.is_file():
            raise CinemaExecutionError(
                "CHECKPOINT_INVALID",
                f"Declared {ref_image_role or 'character'} reference image is missing on disk.",
                failed_stage="video",
            )
        active_refs.append((ref_image_role or "character", ref_image_path))
    active_roles = [role for role, _p in active_refs]
    active_paths = [p for _role, p in active_refs]
    active_shas = [file_sha256(p) for p in active_paths]

    if mode == "render_only":
        prev_clip_ro: Path | None = parent_clip
        for idx, (shot, reel) in enumerate(zip(shots, reels), 1):
            if not _is_valid_committed_clip(shot):
                raise CinemaExecutionError(
                    "CHECKPOINT_INVALID",
                    f"Reel {idx} local clip failed digest or video stream verification.",
                    failed_stage="render",
                    failed_reel=idx,
                )
            # P1-11: validate stored generation_fingerprint when present
            stored_fp = str(shot.get("generation_fingerprint") or "").strip()
            if stored_fp:
                is_ext = bool(shot.get("is_extend"))
                compiled = compile_reel_prompt(
                    reel,
                    settings,
                    is_extend=is_ext,
                    ref_image_roles=active_roles,
                    from_approved_bp=from_approved_bp,
                )
                prev_sha = file_sha256(prev_clip_ro) if (is_ext and prev_clip_ro and prev_clip_ro.is_file()) else ""
                fp = compute_reel_fingerprint(
                    compiled,
                    int(reel["duration_sec"]),
                    aspect,
                    is_ext,
                    ref_image_sha256s=active_shas,
                    prev_clip_sha256=prev_sha,
                )
                if stored_fp != fp:
                    raise CinemaExecutionError(
                        "CHECKPOINT_INVALID",
                        f"Reel {idx} retained clip fingerprint does not match current generation inputs.",
                        failed_stage="render",
                        failed_reel=idx,
                    )
            prev_clip_ro = Path(shot["clip_file"])
    else:
        prev_clip: Path | None = parent_clip
        prev_dur = parent_dur

        for idx, (shot, reel) in enumerate(zip(shots, reels), 1):
            phase = str(shot.get("submission_phase") or "unsubmitted").strip()

            # 1. Protected states ALWAYS evaluated BEFORE fingerprint checks or any submission!
            if phase in PROTECTED_PHASES:
                raise CinemaExecutionError(
                    PROTECTED_PHASE_TO_ERROR[phase],
                    f"Reel {idx} is in protected state ({phase}); automatic resubmission is forbidden.",
                    failed_stage="video",
                    failed_reel=idx,
                )

            if phase == "submitting" or phase not in KNOWN_PHASES:
                shot["submission_phase"] = "needs_reconciliation"
                on_checkpoint(internal_state)
                raise CinemaExecutionError(
                    "NEEDS_RECONCILIATION",
                    f"Reel {idx} has an uncertain submission state and requires reconciliation.",
                    failed_stage="video",
                    failed_reel=idx,
                )

            is_ext = bool(shot.get("is_extend"))
            compiled_prompt = compile_reel_prompt(
                reel,
                settings,
                is_extend=is_ext,
                ref_image_roles=active_roles,
                from_approved_bp=from_approved_bp,
            )
            prev_sha = file_sha256(prev_clip) if (is_ext and prev_clip and prev_clip.is_file()) else ""
            fp = compute_reel_fingerprint(
                compiled_prompt,
                int(reel["duration_sec"]),
                aspect,
                is_ext,
                ref_image_sha256s=active_shas,
                prev_clip_sha256=prev_sha,
            )

            # P1-11: Enforce stored generation_fingerprint BEFORE reusing committed clip or remote task!
            stored_fp = str(shot.get("generation_fingerprint") or "").strip()
            if stored_fp and phase in ("committed", "submitted", "remote_completed") and stored_fp != fp:
                shot["submission_phase"] = "needs_reconciliation"
                on_checkpoint(internal_state)
                raise CinemaExecutionError(
                    "NEEDS_RECONCILIATION",
                    f"Reel {idx} generation inputs changed relative to retained checkpoint; reconciliation required.",
                    failed_stage="video",
                    failed_reel=idx,
                )

            # 2. Reuse verified committed local clip
            if phase == "committed":
                if not _is_valid_committed_clip(shot):
                    shot["submission_phase"] = "needs_reconciliation"
                    on_checkpoint(internal_state)
                    raise CinemaExecutionError(
                        "CHECKPOINT_INVALID",
                        f"Reel {idx} committed clip is missing or failed digest verification.",
                        failed_stage="video",
                        failed_reel=idx,
                    )
                prev_clip = Path(shot["clip_file"])
                prev_dur = float(probe_av_streams(prev_clip)["duration"])
                continue

            # 3. Cloud recovery modes are strictly GET-only and NEVER submit unsubmitted reels!
            if mode in ("poll_existing", "redownload_existing") and phase == "unsubmitted":
                raise CinemaExecutionError(
                    "RESUME_MODE_BOUNDARY",
                    f"Recovery mode {mode} cannot submit unsubmitted reel {idx}; explicit re-authorization required.",
                    failed_stage="video",
                    failed_reel=idx,
                )

            # 4. Submit at most ONCE when unsubmitted — revalidate ZERO prior billing evidence (P0-04 & P0-R7-02)!
            if phase == "unsubmitted":
                if has_post_gen_billing_evidence or _has_prior_billing_evidence(shot):
                    shot["submission_phase"] = "needs_reconciliation"
                    on_checkpoint(internal_state)
                    raise CinemaExecutionError(
                        "NEEDS_RECONCILIATION",
                        f"Reel {idx} retains prior billing evidence; refusing automatic resubmission.",
                        failed_stage="video",
                        failed_reel=idx,
                    )
                # P1-R9-06: Re-verify every declared reference image & prev_clip still exists right before submission!
                for role, p in active_refs:
                    if not p.is_file():
                        raise CinemaExecutionError(
                            "CHECKPOINT_INVALID",
                            f"Declared {role} reference image disappeared before submission.",
                            failed_stage="video",
                            failed_reel=idx,
                        )
                if is_ext and (prev_clip is None or not prev_clip.is_file()):
                    raise CinemaExecutionError(
                        "CHECKPOINT_INVALID",
                        f"Prerequisite clip for reel {idx} disappeared before submission.",
                        failed_stage="video",
                        failed_reel=idx,
                    )
                ext_ref_clip: Path | None = None
                ext_ref_dur = 0.0
                if is_ext and prev_clip is not None:
                    try:
                        ext_ref_clip, ext_ref_dur = prepare_extend_reference_clip(
                            prev_clip,
                            work_dir / f"extend_ref_{idx:02d}.mp4",
                        )
                    except FFmpegError as exc:
                        raise CinemaExecutionError(
                            "MEDIA_PROBE_FAILED",
                            f"Failed to prepare extend reference clip for reel {idx}.",
                            failed_stage="video",
                            failed_reel=idx,
                        ) from exc
                shot["submission_phase"] = "submitting"
                shot["pending_generation_fingerprint"] = fp
                shot["extend_ref_duration"] = ext_ref_dur if is_ext else 0.0
                on_checkpoint(internal_state)
                if on_progress:
                    stage = "EXTENDING_VIDEO" if is_ext else "SUBMITTING_VIDEO"
                    on_progress(stage, {"reel": idx, "total_reels": total_reels}, 20 + int((idx - 1) * 55 / total_reels))

                ref_imgs = active_paths if active_paths else None
                ref_vids = [ext_ref_clip] if (is_ext and ext_ref_clip is not None) else None
                try:
                    sub = video_provider.submit_video(
                        prompt=compiled_prompt,
                        seconds=int(reel["duration_sec"]),
                        size=api_size,
                        reference_images=ref_imgs,
                        reference_videos=ref_vids,
                    )
                except VideoSubmissionAmbiguousError as exc:
                    shot["submission_phase"] = "needs_reconciliation"
                    on_checkpoint(internal_state)
                    raise CinemaExecutionError("NEEDS_RECONCILIATION", exc.message, failed_stage="video", failed_reel=idx) from exc
                except VideoProviderError as exc:
                    # P1-R5-02: Clear tentative fingerprint ONLY on definitive provider non-acceptance (e.g. HTTP 429)
                    shot["submission_phase"] = "unsubmitted"
                    shot.pop("pending_generation_fingerprint", None)
                    shot["extend_ref_duration"] = 0.0
                    on_checkpoint(internal_state)
                    raise CinemaExecutionError(
                        exc.code,
                        exc.message,
                        failed_stage="video",
                        failed_reel=idx,
                        retry_after_sec=exc.retry_after_sec,
                    ) from exc

                shot["generation_fingerprint"] = fp
                shot.pop("pending_generation_fingerprint", None)
                shot["muse_task_id"] = str(sub["id"])
                shot["video_url"] = sub.get("video_url")
                shot["submission_phase"] = "remote_completed" if sub.get("status") in ("completed", "succeeded", "done") else "submitted"
                on_checkpoint(internal_state)
                phase = shot["submission_phase"]

            # 5. Poll retained task if needed
            tid = str(shot.get("muse_task_id") or "").strip()
            if not tid:
                shot["submission_phase"] = "needs_reconciliation"
                on_checkpoint(internal_state)
                raise CinemaExecutionError("NEEDS_RECONCILIATION", f"Reel {idx} lacks upstream task ID.", failed_stage="video", failed_reel=idx)

            if phase == "submitted" or (mode == "poll_existing" and phase != "committed"):
                if on_progress:
                    on_progress("POLLING_VIDEO", {"reel": idx, "total_reels": total_reels}, 25 + int((idx - 1) * 55 / total_reels))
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

            # 6. Download, verify MP4, and atomically commit full checkpoint state
            if on_progress:
                on_progress("DOWNLOADING_VIDEO", {"reel": idx, "total_reels": total_reels}, 35 + int((idx - 1) * 55 / total_reels))
            clip_dest = work_dir / f"clip_{idx:02d}.mp4"
            try:
                video_provider.download_video(tid, clip_dest, video_url=shot.get("video_url"))
            except VideoTaskExpiredError as exc:
                shot["submission_phase"] = "task_expired"
                on_checkpoint(internal_state)
                raise CinemaExecutionError("TASK_EXPIRED", exc.message, failed_stage="video", failed_reel=idx) from exc
            except VideoProviderError as exc:
                raise CinemaExecutionError(exc.code, exc.message, failed_stage="video", failed_reel=idx) from exc

            clip_info = probe_av_streams(clip_dest)
            if not clip_info["valid_video"]:
                clip_dest.unlink(missing_ok=True)
                raise CinemaExecutionError("MEDIA_PROBE_FAILED", f"Downloaded reel {idx} failed FFprobe validation.", failed_stage="video", failed_reel=idx)

            digest = file_sha256(clip_dest)
            shot["clip_file"] = str(clip_dest)
            shot["clip_digest"] = digest
            shot["completed_task_id"] = tid
            shot["video_ok"] = True
            shot["video_fallback"] = False
            shot["submission_phase"] = "committed"
            shot["muse_task_id"] = ""
            on_checkpoint(internal_state)

            prev_clip = clip_dest
            prev_dur = float(clip_info["duration"])

    # 7. Resolve cumulative timeline & compose final film
    if on_progress:
        on_progress("RENDERING", {"progress": 85}, 85)
    try:
        timeline = resolve_native_reel_timeline(
            shots,
            initial_offset=parent_dur,
            initial_prev_dur=parent_dur,
        )
        dialogue_events = collect_dialogue_events(timeline)
        final_out = work_dir / "final.mp4"
        rendered = render_native_cinema_film(
            work_dir / "render_tmp",
            aspect,
            timeline,
            final_out,
            parent_clip=parent_clip,
            dialogue_events=dialogue_events if dialogue_events else None,
        )
    except FFmpegError as exc:
        raise CinemaExecutionError("RENDER_FAILED", "Cinema film composition failed.", failed_stage="render") from exc

    return rendered
