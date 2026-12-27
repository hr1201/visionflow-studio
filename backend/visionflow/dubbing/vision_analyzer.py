from __future__ import annotations

import base64
import math
from pathlib import Path
from typing import Any

from visionflow.errors import ApiError
from visionflow.media.ffmpeg import probe_av_streams, probe_av_streams_cached, run_ffmpeg
from visionflow.media.thumbnails import file_sha256, file_sha256_cached
from visionflow.providers.gemini import GeminiClient
from visionflow.providers.video_api import OpenAICompatVideoProvider


class ScreenAnalysisError(RuntimeError):
    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message


def merge_time_ranges(ranges: list[tuple[float, float]], total_dur: float) -> list[tuple[float, float]]:
    norm: list[tuple[float, float]] = []
    for s, e in ranges:
        cs = max(0.0, min(total_dur, float(s)))
        ce = max(0.0, min(total_dur, float(e)))
        if ce - cs > 1e-6:
            norm.append((cs, ce))
    norm.sort(key=lambda x: (x[0], x[1]))
    merged: list[list[float]] = []
    for cs, ce in norm:
        if not merged or cs > merged[-1][1] + 1e-6:
            merged.append([cs, ce])
        else:
            merged[-1][1] = max(merged[-1][1], ce)
    return [(a, b) for a, b in merged]


def _parse_finite_number(val: Any, field_name: str) -> float:
    """P1-R5-04 & P1-R7-03: Reject booleans, strings, None, dicts, lists, overflow ints, inf, and NaN."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{field_name} must be a finite number.")
    try:
        fv = float(val)
    except OverflowError as exc:
        raise ValueError(f"{field_name} overflows finite float range.") from exc
    if not math.isfinite(fv):
        raise ValueError(f"{field_name} must be finite.")
    return fv


def make_unique_bounded_id(raw_id: Any, fallback: str, seen: set[str], max_len: int = 64) -> str:
    """P1-R7-04: Produce a guaranteed-unique identifier strictly within max_len chars (never colliding after truncation)."""
    base = raw_id.strip() if isinstance(raw_id, str) and raw_id.strip() else fallback
    cand = base[:max_len]
    if cand not in seen:
        seen.add(cand)
        return cand
    n = 2
    while True:
        suffix = f"_{n}"
        trimmed = base[: max(1, max_len - len(suffix))] + suffix
        if trimmed not in seen:
            seen.add(trimmed)
            return trimmed
        n += 1


def validate_dub_plan(plan: dict[str, Any], source_duration_sec: float) -> None:
    """Enforce Contract §3.5 & §6.2 DubPlan invariants strictly, raising 422 INVALID_DUB_PLAN."""
    if not isinstance(plan, dict):
        raise ApiError(422, "INVALID_DUB_PLAN", "Dub plan must be an object.")
    try:
        dur = _parse_finite_number(source_duration_sec, "source_duration_sec")
    except ValueError as exc:
        raise ApiError(422, "INVALID_DUB_PLAN", "Invalid source recording duration.") from exc
    if dur <= 0.05:
        raise ApiError(422, "INVALID_DUB_PLAN", "Invalid source recording duration.")

    # P1-R8-01: Require explicit privacy_items, cuts & steps arrays — NEVER silently default missing/null keys to []!
    if "privacy_items" not in plan or not isinstance(plan["privacy_items"], list):
        raise ApiError(422, "INVALID_DUB_PLAN", "Dub plan must contain a privacy_items list.")
    if "cuts" not in plan or not isinstance(plan["cuts"], list):
        raise ApiError(422, "INVALID_DUB_PLAN", "Dub plan must contain a cuts list.")
    if "steps" not in plan or not isinstance(plan["steps"], list) or len(plan["steps"]) == 0:
        raise ApiError(422, "INVALID_DUB_PLAN", "Dub plan must contain at least one narration step.")

    privacy_items = plan["privacy_items"]
    cuts = plan["cuts"]
    steps = plan["steps"]

    seen_p_ids: set[str] = set()
    all_cut_ranges: list[tuple[float, float]] = []
    for idx, item in enumerate(privacy_items):
        if not isinstance(item, dict):
            raise ApiError(422, "INVALID_DUB_PLAN", f"Privacy item {idx} must be an object.")
        raw_pid = item.get("id")
        pid = raw_pid.strip() if isinstance(raw_pid, str) else ""
        if not pid or pid in seen_p_ids:
            raise ApiError(422, "INVALID_DUB_PLAN", f"Privacy item {idx} has missing or duplicate id.")
        seen_p_ids.add(pid)

        action = item.get("action")
        if action not in ("mosaic", "blur", "cut", "ignore"):
            raise ApiError(422, "INVALID_DUB_PLAN", f"Privacy item {pid} has invalid action.")

        try:
            st = _parse_finite_number(item.get("start_sec"), "start_sec")
            ed = _parse_finite_number(item.get("end_sec"), "end_sec")
            x = _parse_finite_number(item.get("x"), "x")
            y = _parse_finite_number(item.get("y"), "y")
            w = _parse_finite_number(item.get("width"), "width")
            h = _parse_finite_number(item.get("height"), "height")
        except ValueError as exc:
            raise ApiError(422, "INVALID_DUB_PLAN", f"Privacy item {pid} has invalid numeric values.") from exc

        if st < 0 or ed <= st or ed > dur:
            raise ApiError(422, "INVALID_DUB_PLAN", f"Privacy item {pid} interval [{st}, {ed}) is out of bounds.")
        if x < 0 or x >= 1 or y < 0 or y >= 1 or w <= 0 or h <= 0 or (x + w) > 1.0 + 1e-6 or (y + h) > 1.0 + 1e-6:
            raise ApiError(422, "INVALID_DUB_PLAN", f"Privacy item {pid} box exceeds normalized [0, 1] frame bounds.")

        if action == "cut":
            all_cut_ranges.append((st, ed))

    for idx, cut in enumerate(cuts):
        if not isinstance(cut, dict):
            raise ApiError(422, "INVALID_DUB_PLAN", f"Cut {idx} must be an object.")
        try:
            st = _parse_finite_number(cut.get("start_sec"), "start_sec")
            ed = _parse_finite_number(cut.get("end_sec"), "end_sec")
        except ValueError as exc:
            raise ApiError(422, "INVALID_DUB_PLAN", f"Cut {idx} has invalid numeric timestamps.") from exc
        if st < 0 or ed <= st or ed > dur:
            raise ApiError(422, "INVALID_DUB_PLAN", f"Cut {idx} interval [{st}, {ed}) is out of bounds.")
        all_cut_ranges.append((st, ed))

    # Effective cuts MUST NOT remove the entire recording
    merged_cuts = merge_time_ranges(all_cut_ranges, dur)
    cut_total = sum(e - s for s, e in merged_cuts)
    if dur - cut_total < 0.1:
        raise ApiError(422, "INVALID_DUB_PLAN", "Effective cuts cannot remove the entire screen recording.")

    seen_s_ids: set[str] = set()
    for idx, step in enumerate(steps):
        if not isinstance(step, dict):
            raise ApiError(422, "INVALID_DUB_PLAN", f"Step {idx} must be an object.")
        raw_sid = step.get("id")
        sid = raw_sid.strip() if isinstance(raw_sid, str) else ""
        if not sid or sid in seen_s_ids:
            raise ApiError(422, "INVALID_DUB_PLAN", f"Step {idx} has missing or duplicate id.")
        seen_s_ids.add(sid)
        try:
            st = _parse_finite_number(step.get("start_sec"), "start_sec")
            ed = _parse_finite_number(step.get("end_sec"), "end_sec")
        except ValueError as exc:
            raise ApiError(422, "INVALID_DUB_PLAN", f"Step {sid} has invalid numeric timestamps.") from exc
        if st < 0 or ed <= st or ed > dur:
            raise ApiError(422, "INVALID_DUB_PLAN", f"Step {sid} interval [{st}, {ed}) is out of bounds.")
        raw_narr = step.get("narration")
        if not isinstance(raw_narr, str) or not raw_narr.strip():
            raise ApiError(422, "INVALID_DUB_PLAN", f"Step {sid} narration cannot be empty.")


def is_stored_dub_plan_valid(plan: Any) -> bool:
    """P1-R8-01: Verify structural & timing integrity of a persisted SQLite dub_plan before allowing rerender_dub."""
    if not isinstance(plan, dict):
        return False
    try:
        dur = _parse_finite_number(plan.get("source_duration_sec"), "source_duration_sec")
        validate_dub_plan(plan, dur)
        return True
    except (ApiError, ValueError):
        return False


def _is_sha256_hex(val: Any) -> bool:
    if not isinstance(val, str):
        return False
    s = val.strip()
    return len(s) == 64 and all(ch in "0123456789abcdefABCDEF" for ch in s)


def dub_plan_matches_source_probe(
    plan: Any,
    probe: dict[str, Any],
    *,
    source_path: Path | None = None,
    expected_asset_sha256: str | None = None,
    use_cache: bool = False,
) -> bool:
    """P0-R12-03, P0-R13-02 & P1-R13-02: Shared source-metadata & content-digest validator ensuring reviewed dub_plan
    matches the exact live probed source recording bytes, dimensions, duration, and positive finite FPS.
    """
    if not isinstance(plan, dict) or not isinstance(probe, dict):
        return False
    if not probe.get("valid_video") or int(probe.get("video_stream_count", 0)) != 1:
        return False
    try:
        probed_dur = _parse_finite_number(probe.get("raw_duration") or probe.get("duration"), "probe.duration")
        plan_dur = _parse_finite_number(plan.get("source_duration_sec"), "source_duration_sec")
    except ValueError:
        return False
    if probed_dur <= 0.05 or plan_dur <= 0.05 or abs(plan_dur - probed_dur) > 0.25:
        return False
    for dim_key, probe_key in (("source_width", "width"), ("source_height", "height")):
        if dim_key in plan and plan.get(dim_key) is not None:
            dv = plan.get(dim_key)
            if isinstance(dv, bool) or not isinstance(dv, int) or dv <= 0 or dv != int(probe.get(probe_key) or 0):
                return False
        else:
            return False
    # P1-R13-02: Require a finite positive persisted source_fps matching the live probed frame rate!
    if "source_fps" not in plan or plan.get("source_fps") is None:
        return False
    try:
        plan_fps = _parse_finite_number(plan.get("source_fps"), "source_fps")
        probed_fps = _parse_finite_number(probe.get("fps"), "probe.fps")
    except ValueError:
        return False
    if plan_fps <= 0.0 or probed_fps <= 0.0 or abs(plan_fps - probed_fps) > 1.5:
        return False
    # P0-R13-02: Bind analysis & review approval to the source recording's SHA-256 content digest!
    if source_path is not None or expected_asset_sha256 is not None:
        if not _is_sha256_hex(plan.get("source_sha256")):
            return False
        plan_sha = str(plan["source_sha256"]).strip().lower()
        if source_path is not None:
            try:
                live_sha = file_sha256_cached(source_path) if use_cache else file_sha256(source_path)
            except OSError:
                return False
            if plan_sha != live_sha:
                return False
            if expected_asset_sha256 is not None:
                if not _is_sha256_hex(expected_asset_sha256) or expected_asset_sha256.strip().lower() != live_sha:
                    return False
        elif expected_asset_sha256 is not None:
            if not _is_sha256_hex(expected_asset_sha256) or plan_sha != expected_asset_sha256.strip().lower():
                return False
    return True


def extract_keyframes(
    video_path: Path,
    frames_dir: Path,
    duration_sec: float,
    max_frames: int = 12,
    *,
    video_stream_index: int | None = None,
) -> list[tuple[float, Path]]:
    frames_dir.mkdir(parents=True, exist_ok=True)
    if video_stream_index is None:
        pr = probe_av_streams(video_path)
        video_stream_index = pr.get("video_stream_index")
    map_spec = f"0:{int(video_stream_index)}" if video_stream_index is not None else "0:V:0"
    n_frames = max(2, min(max_frames, int(round(duration_sec / 3.0)) + 1))
    step = duration_sec / float(n_frames)
    out: list[tuple[float, Path]] = []
    for idx in range(n_frames):
        ts = round(min(max(0.0, duration_sec - 0.1), (idx + 0.35) * step), 2)
        jpg = frames_dir / f"kf_{idx + 1:02d}.jpg"
        try:
            run_ffmpeg(
                [
                    "ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", str(video_path),
                    "-map", map_spec,
                    "-frames:v", "1",
                    "-vf", "scale='min(1024,iw)':'min(1024,ih)':force_original_aspect_ratio=decrease",
                    "-q:v", "4", str(jpg),
                ],
                timeout=45,
            )
            if jpg.is_file():
                out.append((ts, jpg))
        except Exception:
            continue
    return out


def _build_vision_prompt(duration_sec: float, context: str, locale: str) -> str:
    lang = "Simplified Chinese" if locale == "zh-CN" else "English"
    ctx_note = f"\nAdditional user context: {context}\n" if context else ""
    return (
        f"Analyze this {duration_sec:.2f}-second screen recording as a tutorial narrator and privacy auditor.\n"
        f"Write step titles and narration in {lang}.{ctx_note}\n"
        "Detect ANY exposed personal or sensitive information (emails, phone numbers, API keys, cookies, tokens, IPs, personal chats).\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "privacy_items": [{"id": "p1", "label": "API Key", "action": "mosaic", "start_sec": 0.5, "end_sec": 3.0, "x": 0.1, "y": 0.2, "width": 0.3, "height": 0.1}],\n'
        '  "cuts": [],\n'
        '  "steps": [{"id": "s1", "title": "...", "narration": "...", "start_sec": 0.0, "end_sec": 3.0}]\n'
        "}\n"
        "Rules: coordinates normalized to [0, 1] with x+width <= 1 and y+height <= 1; times in [0, duration_sec] with start_sec < end_sec.\n"
    )


def _normalize_vision_output(
    raw: dict[str, Any],
    *,
    source_asset_id: str,
    probe: dict[str, Any],
    context: str,
    voice: str,
    locale: str,
    show_hud: bool,
    source_sha256: str | None = None,
) -> dict[str, Any]:
    # P1-06 & P1-R9-01: Require explicit privacy_items, cuts, and non-empty steps arrays instead of defaulting missing keys!
    if not isinstance(raw, dict):
        raise ValueError("Vision provider did not return a JSON object.")
    if "privacy_items" not in raw or not isinstance(raw["privacy_items"], list):
        raise ValueError("Vision provider response omitted required privacy_items array.")
    if "cuts" not in raw or not isinstance(raw["cuts"], list):
        raise ValueError("Vision provider response omitted required cuts array.")
    if "steps" not in raw or not isinstance(raw["steps"], list) or len(raw["steps"]) == 0:
        raise ValueError("Vision provider response omitted required non-empty steps array.")

    dur = float(probe.get("raw_duration") or probe["duration"])
    privacy_out: list[dict[str, Any]] = []
    seen_p: set[str] = set()
    for idx, item in enumerate(raw.get("privacy_items") or [], 1):
        # P1-R3-03 & P1-R5-04: NEVER silently drop malformed/boolean privacy detections; raise to trigger fallback or PRIVACY_SCAN_FAILED!
        if not isinstance(item, dict):
            raise ValueError(f"Privacy item {idx} is not an object.")
        raw_pid = item.get("id")
        pid = make_unique_bounded_id(raw_pid, f"p{idx}", seen_p, max_len=64)
        raw_act = item.get("action")
        action = (raw_act.strip().lower() if isinstance(raw_act, str) and raw_act.strip() else "mosaic")
        if action not in ("mosaic", "blur", "cut", "ignore"):
            raise ValueError(f"Privacy item {pid} has invalid action '{action}'.")
        try:
            st_raw = _parse_finite_number(item["start_sec"], "start_sec")
            ed_raw = _parse_finite_number(item["end_sec"], "end_sec")
            x_raw = _parse_finite_number(item["x"], "x")
            y_raw = _parse_finite_number(item["y"], "y")
            w_raw = _parse_finite_number(item["width"], "width")
            h_raw = _parse_finite_number(item["height"], "height")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Privacy item {pid} has malformed coordinates or timestamps.") from exc
        # P0-R4-02 & P1-R4-04: Strictly reject invalid numeric bounds (e.g. pixel coordinates or reversed timestamps)
        # and preserve full timestamp precision (NO millisecond rounding that shrinks privacy cuts)!
        if st_raw < 0.0 or ed_raw <= st_raw or ed_raw > dur:
            raise ValueError(f"Privacy item {pid} interval [{st_raw}, {ed_raw}) is invalid or out of bounds.")
        if (
            x_raw < 0.0 or x_raw >= 1.0 or y_raw < 0.0 or y_raw >= 1.0
            or w_raw <= 0.0 or h_raw <= 0.0
            or (x_raw + w_raw) > 1.0 + 1e-4 or (y_raw + h_raw) > 1.0 + 1e-4
        ):
            raise ValueError(f"Privacy item {pid} geometry ({x_raw},{y_raw},{w_raw},{h_raw}) is not normalized [0,1].")
        st = st_raw
        ed = ed_raw
        x = x_raw
        y = y_raw
        w = min(1.0 - x, w_raw)
        h = min(1.0 - y, h_raw)
        raw_lbl = item.get("label")
        lbl = raw_lbl.strip()[:120] if isinstance(raw_lbl, str) and raw_lbl.strip() else "Sensitive Info"
        privacy_out.append(
            {
                "id": pid,
                "label": lbl,
                "action": action,
                "start_sec": st,
                "end_sec": ed,
                "x": x,
                "y": y,
                "width": w,
                "height": h,
            }
        )

    cuts_out: list[dict[str, Any]] = []
    for idx, c in enumerate(raw["cuts"], 1):
        if not isinstance(c, dict):
            raise ValueError(f"Cut {idx} is not an object.")
        try:
            st_c = _parse_finite_number(c["start_sec"], "start_sec")
            ed_c = _parse_finite_number(c["end_sec"], "end_sec")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Cut {idx} has malformed timestamps.") from exc
        if st_c < 0.0 or ed_c <= st_c or ed_c > dur:
            raise ValueError(f"Cut {idx} interval [{st_c}, {ed_c}) is invalid or out of bounds.")
        cuts_out.append({"start_sec": st_c, "end_sec": ed_c})

    steps_out: list[dict[str, Any]] = []
    seen_s: set[str] = set()
    for idx, step in enumerate(raw["steps"], 1):
        # P1-R9-01: Strictly validate original step objects & timestamps without clamping out-of-range times into validity!
        if not isinstance(step, dict):
            raise ValueError(f"Step {idx} is not an object.")
        raw_sid = step.get("id")
        sid = make_unique_bounded_id(raw_sid, f"s{idx}", seen_s, max_len=64)
        raw_narr = step.get("narration")
        narr = raw_narr.strip()[:2000] if isinstance(raw_narr, str) else ""
        if not narr:
            raise ValueError(f"Step {sid} has empty narration.")
        if "start_sec" not in step or "end_sec" not in step:
            raise ValueError(f"Step {sid} is missing start_sec or end_sec.")
        try:
            st_in = _parse_finite_number(step["start_sec"], "start_sec")
            ed_in = _parse_finite_number(step["end_sec"], "end_sec")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Step {sid} has malformed timestamps.") from exc
        if st_in < 0.0 or ed_in <= st_in or ed_in > dur:
            raise ValueError(f"Step {sid} interval [{st_in}, {ed_in}) is invalid or out of bounds.")
        raw_title = step.get("title")
        default_title = f"步骤 {idx}" if locale == "zh-CN" else f"Step {idx}"
        title = raw_title.strip()[:120] if isinstance(raw_title, str) and raw_title.strip() else default_title
        steps_out.append({"id": sid, "title": title, "narration": narr, "start_sec": st_in, "end_sec": ed_in})

    if not steps_out:
        raise ValueError("Vision provider response contained no usable narration steps.")

    src_fps = _parse_finite_number(probe.get("fps"), "source_fps")
    if src_fps <= 0.0:
        raise ValueError("Source video FPS must be finite and positive.")

    plan: dict[str, Any] = {
        "source_asset_id": source_asset_id,
        "source_url": f"/api/media/{source_asset_id}",
        "source_duration_sec": dur,
        "source_width": int(probe["width"]),
        "source_height": int(probe["height"]),
        "source_fps": src_fps,
        "context": context,
        "voice": voice,
        "locale": locale,
        "show_hud": bool(show_hud),
        "privacy_items": privacy_out,
        "cuts": cuts_out,
        "steps": steps_out,
    }
    if _is_sha256_hex(source_sha256):
        plan["source_sha256"] = str(source_sha256).strip().lower()
    validate_dub_plan(plan, dur)
    return plan


def _deterministic_steps(duration_sec: float, context: str, locale: str) -> list[dict[str, Any]]:
    dur = max(0.5, float(duration_sec))
    n_steps = 1 if dur < 4.0 else (2 if dur < 12.0 else 3)
    slot = dur / n_steps
    out: list[dict[str, Any]] = []
    for idx in range(n_steps):
        st = round(idx * slot, 3)
        ed = round(dur if idx == n_steps - 1 else (idx + 1) * slot, 3)
        if locale == "zh-CN":
            title = ["界面概览", "核心操作", "效果验证"][idx]
            narr = (
                f"{context}——我们来看第 {idx + 1} 步的关键界面操作。"
                if context
                else f"接下来演示第 {idx + 1} 步界面操作与关键配置。"
            )
        else:
            title = ["Workspace Overview", "Key Action", "Final Check"][idx]
            narr = (
                f"{context} — walking through step {idx + 1} on screen."
                if context
                else f"Here we walk through step {idx + 1} of the on-screen workflow."
            )
        out.append({"id": f"s{idx + 1}", "title": title, "narration": narr, "start_sec": st, "end_sec": ed})
    return out


def analyze_screen_recording(
    source_path: Path,
    source_asset_id: str,
    *,
    context: str,
    voice: str,
    locale: str,
    show_hud: bool,
    gemini: GeminiClient | None = None,
    video_provider: OpenAICompatVideoProvider | None = None,
    work_dir: Path | None = None,
) -> dict[str, Any]:
    """Analyze a screen recording into a Contract §3.5 DubPlan (Gemini -> OpenAI Vision -> deterministic fallback)."""
    probe = probe_av_streams(source_path)
    if not probe["valid_video"] or int(probe.get("video_stream_count", 1)) != 1:
        raise ApiError(422, "INVALID_MEDIA", "Source screen recording must contain exactly one valid video stream.")
    src_sha = file_sha256(source_path)
    dur = float(probe["duration"])
    prompt = _build_vision_prompt(dur, context, locale)

    # 1. Primary: Gemini multimodal video analysis
    if gemini is not None:
        try:
            raw, _model = gemini.analyze_video_json(source_path, prompt)
            plan = _normalize_vision_output(
                raw,
                source_asset_id=source_asset_id,
                probe=probe,
                context=context,
                voice=voice,
                locale=locale,
                show_hud=show_hud,
                source_sha256=src_sha,
            )
            if file_sha256(source_path) != src_sha:
                raise ScreenAnalysisError(
                    "PRIVACY_SCAN_FAILED",
                    "Source recording changed during privacy analysis; reanalyze is required.",
                )
            return plan
        except ScreenAnalysisError:
            raise
        except Exception:
            pass

    # 2. Secondary: OpenAI-compatible Vision LLM using extracted keyframes
    if video_provider is not None and work_dir is not None:
        try:
            kfs = extract_keyframes(
                source_path,
                work_dir / "keyframes",
                dur,
                max_frames=8,
                video_stream_index=probe.get("video_stream_index"),
            )
            # P1-06: NEVER send a text-only request when keyframe extraction produced zero images!
            if kfs:
                content_parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
                for ts, jpg in kfs:
                    b64 = base64.b64encode(jpg.read_bytes()).decode("ascii")
                    content_parts.append({"type": "text", "text": f"Keyframe at t={ts:.2f}s"})
                    content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
                raw, _model = video_provider.chat_json(
                    messages=[{"role": "user", "content": content_parts}],
                    max_tokens=4096,
                )
                plan = _normalize_vision_output(
                    raw,
                    source_asset_id=source_asset_id,
                    probe=probe,
                    context=context,
                    voice=voice,
                    locale=locale,
                    show_hud=show_hud,
                    source_sha256=src_sha,
                )
                if file_sha256(source_path) != src_sha:
                    raise ScreenAnalysisError(
                        "PRIVACY_SCAN_FAILED",
                        "Source recording changed during privacy analysis; reanalyze is required.",
                    )
                return plan
        except ScreenAnalysisError:
            raise
        except Exception:
            pass

    # P1-06: NEVER silently emit an empty privacy list claiming success when both vision providers fail!
    raise ScreenAnalysisError(
        "PRIVACY_SCAN_FAILED",
        "Privacy and screen analysis failed across all configured vision providers; configure a vision provider and reanalyze before export.",
    )
