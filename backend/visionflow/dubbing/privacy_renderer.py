from __future__ import annotations

from fractions import Fraction
import json
import math
import os
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any, Callable

from visionflow.dubbing.vision_analyzer import merge_time_ranges, validate_dub_plan
from visionflow.media.ffmpeg import (
    FFmpegError,
    escape_ffmpeg_filter_path,
    probe_audio_duration,
    probe_av_streams,
    run_ffmpeg,
)
from visionflow.media.subtitles import build_dub_hud_ass
from visionflow.providers.tts import EdgeTTSProvider

OUTPUT_FPS = 24.0


def compute_kept_segments(
    total_dur: float,
    cuts: list[tuple[float, float]],
    *,
    fps: float = OUTPUT_FPS,
) -> list[tuple[float, float]]:
    """Subtract merged cuts (expanded outward to output frame boundaries — P0-R3-01) from [0, total_dur)."""
    rate = max(1.0, float(fps))
    expanded: list[tuple[float, float]] = []
    for s, e in cuts:
        sf = max(0.0, min(total_dur, float(s)))
        ef = max(0.0, min(total_dur, float(e)))
        if ef > sf:
            # Expand privacy cuts OUTWARD to full output frame boundaries so fractional end times
            # (e.g. [0.980, 1.0004)) NEVER shrink via millisecond rounding and leak frame at 1.000s!
            cs = max(0.0, math.floor(sf * rate - 1e-9) / rate)
            ce = min(total_dur, math.ceil(ef * rate + 1e-9) / rate)
            expanded.append((cs, ce))

    expanded.sort(key=lambda x: (x[0], x[1]))
    merged: list[list[float]] = []
    for cs, ce in expanded:
        if not merged or cs > merged[-1][1] + 1e-6:
            merged.append([cs, ce])
        else:
            merged[-1][1] = max(merged[-1][1], ce)

    kept: list[tuple[float, float]] = []
    cursor = 0.0
    for cs, ce in merged:
        if cs - cursor >= (1.0 / rate) * 0.5:
            kept.append((cursor, cs))
        cursor = max(cursor, ce)
    if total_dur - cursor >= (1.0 / rate) * 0.5:
        kept.append((cursor, total_dur))
    if not kept:
        raise FFmpegError("Cuts removed the entire recording.")
    return kept


def compute_kept_frame_ranges(
    total_frames: int,
    cuts: list[tuple[float, float]],
    *,
    fps: float = OUTPUT_FPS,
) -> list[tuple[int, int]]:
    """P0-R3-01: Convert privacy cuts directly into excluded/kept half-open INTEGER frame ranges [start_n, end_n)."""
    rate = max(1.0, float(fps))
    n_total = max(1, int(total_frames))
    cut_frames: list[tuple[int, int]] = []
    for s, e in cuts:
        sf = max(0.0, float(s))
        ef = max(0.0, float(e))
        if ef > sf:
            # Inclusive frame coverage: any frame whose timestamp n/rate lies in [sf, ef) is cut!
            # Frame n covers [n/rate, (n+1)/rate). It overlaps [sf, ef) iff (n+1)/rate > sf and n/rate < ef.
            c_start = max(0, int(math.floor(sf * rate + 1e-9)))
            c_end = min(n_total, max(c_start + 1, int(math.ceil(ef * rate - 1e-9))))
            # Also exclude frame exactly at ef if ef slightly exceeds a frame boundary (e.g. 1.0004 > 24/24)
            if ef * rate > c_end:
                c_end = min(n_total, c_end + 1)
            cut_frames.append((c_start, c_end))

    cut_frames.sort()
    merged: list[list[int]] = []
    for cs, ce in cut_frames:
        if not merged or cs > merged[-1][1]:
            merged.append([cs, ce])
        else:
            merged[-1][1] = max(merged[-1][1], ce)

    kept: list[tuple[int, int]] = []
    cur = 0
    for cs, ce in merged:
        if cs > cur:
            kept.append((cur, cs))
        cur = max(cur, ce)
    if cur < n_total:
        kept.append((cur, n_total))
    if not kept:
        raise FFmpegError("Cuts removed the entire recording.")
    return kept


def remap_interval(start: float, end: float, kept: list[tuple[float, float]]) -> tuple[float, float] | None:
    """Remap a narration [start, end) interval onto the post-cut timeline."""
    s = float(start)
    e = max(s, float(end))
    out_start: float | None = None
    out_end: float | None = None
    acc = 0.0
    for ks, ke in kept:
        seg_len = ke - ks
        ov_s = max(s, ks)
        ov_e = min(e, ke)
        if ov_e - ov_s > 0.02:
            ms = acc + (ov_s - ks)
            me = acc + (ov_e - ks)
            if out_start is None:
                out_start = ms
            out_end = me
        acc += seg_len
    if out_start is None or out_end is None or (out_end - out_start) < 0.05:
        return None
    return round(out_start, 3), round(out_end, 3)


def remap_privacy_frame_ranges(
    start: float,
    end: float,
    kept: list[tuple[float, float]],
    *,
    fps: float = OUTPUT_FPS,
    post_cut_dur: float | None = None,
) -> list[tuple[int, int]]:
    """Map privacy intervals to exact inclusive INTEGER output frame indices [start_n, end_n]."""
    s = float(start)
    e = float(end)
    if e <= s:
        return []
    rate = max(1.0, float(fps))
    total_post = float(post_cut_dur) if post_cut_dur is not None else sum(ke - ks for ks, ke in kept)
    max_frame = max(0, int(math.ceil(total_post * rate)))
    out: list[tuple[int, int]] = []
    acc = 0.0
    for ks, ke in kept:
        seg_len = ke - ks
        ov_s = max(s, ks)
        ov_e = min(e, ke)
        if ov_e > ov_s:
            ms = acc + (ov_s - ks)
            me = acc + (ov_e - ks)
            start_n = max(0, int(math.floor(ms * rate + 1e-6)))
            end_n = min(max_frame, max(start_n, int(math.ceil(me * rate - 1e-6))))
            out.append((start_n, end_n))
        acc += seg_len
    return out


def remap_privacy_intervals(
    start: float,
    end: float,
    kept: list[tuple[float, float]],
    *,
    fps: float = OUTPUT_FPS,
    post_cut_dur: float | None = None,
) -> list[tuple[float, float]]:
    rate = max(1.0, float(fps))
    frames = remap_privacy_frame_ranges(start, end, kept, fps=rate, post_cut_dur=post_cut_dur)
    return [(s_n / rate, (e_n + 1) / rate) for s_n, e_n in frames]


def compute_canvas_transform(src_w: int, src_h: int) -> dict[str, int]:
    """Compute exact output canvas, scaled content dimensions, and centered padding offsets."""
    sw = max(2, int(src_w))
    sh = max(2, int(src_h))
    out_w = max(320, (sw // 2) * 2)
    out_h = max(320, (sh // 2) * 2)
    scale = min(out_w / float(sw), out_h / float(sh))
    content_w = max(2, min(out_w, int(round(sw * scale))))
    content_h = max(2, min(out_h, int(round(sh * scale))))
    content_w = max(2, (content_w // 2) * 2)
    content_h = max(2, (content_h // 2) * 2)
    pad_x = ((out_w - content_w) // 2 // 2) * 2
    pad_y = ((out_h - content_h) // 2 // 2) * 2
    return {
        "out_w": out_w,
        "out_h": out_h,
        "content_w": content_w,
        "content_h": content_h,
        "pad_x": pad_x,
        "pad_y": pad_y,
    }


def clamp_pixel_box(
    x: float,
    y: float,
    w: float,
    h: float,
    frame_w: int,
    frame_h: int,
    *,
    transform: dict[str, int] | None = None,
) -> tuple[int, int, int, int]:
    """Map normalized [0, 1] box through actual scale+pad transform, rounding OUTWARD so sensitive pixels never leak."""
    if transform is not None:
        out_w = transform["out_w"]
        out_h = transform["out_h"]
        cw = transform["content_w"]
        ch = transform["content_h"]
        px = transform["pad_x"]
        py = transform["pad_y"]
    else:
        out_w = max(32, (int(frame_w) // 2) * 2)
        out_h = max(32, (int(frame_h) // 2) * 2)
        cw, ch, px, py = out_w, out_h, 0, 0

    raw_x1 = px + int(math.floor(x * cw))
    raw_y1 = py + int(math.floor(y * ch))
    raw_x2 = px + int(math.ceil((x + w) * cw))
    raw_y2 = py + int(math.ceil((y + h) * ch))

    x1 = max(0, (raw_x1 // 2) * 2)
    y1 = max(0, (raw_y1 // 2) * 2)
    x2 = min(out_w, ((raw_x2 + 1) // 2) * 2)
    y2 = min(out_h, ((raw_y2 + 1) // 2) * 2)

    rw = max(16, x2 - x1)
    rh = max(16, y2 - y1)
    rw = ((rw + 1) // 2) * 2
    rh = ((rh + 1) // 2) * 2

    if x1 + rw > out_w:
        x1 = max(0, ((out_w - rw) // 2) * 2)
        rw = min(out_w - x1, rw)
    if y1 + rh > out_h:
        y1 = max(0, ((out_h - rh) // 2) * 2)
        rh = min(out_h - y1, rh)

    if rw < 2 or rh < 2 or x1 < 0 or y1 < 0 or x1 + rw > out_w or y1 + rh > out_h:
        raise FFmpegError("Privacy mask box could not be safely projected onto output canvas.")
    return x1, y1, rw, rh


def _parse_positive_rational(raw: Any) -> Fraction | None:
    if isinstance(raw, bool) or raw is None:
        return None
    s = str(raw).strip()
    if not s or s == "N/A":
        return None
    if "/" in s:
        num_s, den_s = s.split("/", 1)
        try:
            num = int(num_s.strip())
            den = int(den_s.strip())
            if num > 0 and den > 0:
                return Fraction(num, den)
        except ValueError:
            return None
        return None
    try:
        val = Fraction(s)
        return val if val > 0 else None
    except (ValueError, ZeroDivisionError):
        return None


def _parse_int_strict(raw: Any) -> int | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if not s or s == "N/A":
            return None
        try:
            return int(s)
        except ValueError:
            return None
    return None


def _to_exact_fraction(val: Any) -> Fraction:
    if isinstance(val, Fraction):
        return val
    if isinstance(val, bool) or val is None:
        raise FFmpegError("Invalid non-numeric timestamp.")
    if isinstance(val, int):
        return Fraction(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise FFmpegError("Non-finite timestamp.")
        return Fraction(str(val))
    raise FFmpegError(f"Unsupported timestamp type: {type(val).__name__}")


def _count_video_frames(path: Path) -> int:
    proc = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "V:0",
            "-count_packets", "-show_entries", "stream=nb_read_packets",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip().isdigit():
        return max(1, int(proc.stdout.strip()))
    raise FFmpegError("Unable to verify exact video frame count via FFprobe.")


def _probe_source_frame_intervals(path: Path) -> list[tuple[Fraction, Fraction]]:
    """P0-R4-01, P0-R5-01, P0-R6-01 & P0-R6-02: Read exact rational [start_sec, end_sec) intervals
    using integer PTS, the original stream's rational time_base, and the recording's common A/V playback origin.

    Enforces single-video-stream alignment and refuses to estimate incomplete frame timestamps or terminal durations.
    """
    stream_proc = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=start_time,duration:stream=index,codec_type,time_base,start_pts,duration_ts,r_frame_rate:stream_disposition=attached_pic",
            "-of", "json", str(path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if stream_proc.returncode != 0 or not stream_proc.stdout.strip():
        raise FFmpegError("Failed to probe source stream time_base and playback origin.")
    try:
        stream_data = json.loads(stream_proc.stdout)
    except Exception as exc:
        raise FFmpegError("Malformed stream probe JSON from FFprobe.") from exc

    video_tb: Fraction | None = None
    video_start_pts: int | None = None
    video_duration_ts: int | None = None
    video_stream_index: int | None = None
    video_stream_count = 0
    stream_starts: list[Fraction] = []
    for st in stream_data.get("streams") or []:
        if not isinstance(st, dict):
            continue
        ctype = st.get("codec_type")
        if ctype not in ("video", "audio"):
            continue
        if ctype == "video":
            disp = st.get("disposition") or {}
            if int(disp.get("attached_pic") or 0) == 1:
                continue
            video_stream_count += 1
        tb = _parse_positive_rational(st.get("time_base"))
        sp = _parse_int_strict(st.get("start_pts"))
        if ctype == "video" and video_tb is None:
            video_tb = tb
            video_start_pts = sp
            video_stream_index = _parse_int_strict(st.get("index"))
            dts = _parse_int_strict(st.get("duration_ts"))
            video_duration_ts = dts if (dts is not None and dts > 0) else None
        if tb is not None and sp is not None:
            stream_starts.append(Fraction(sp) * tb)

    # P0-R6-01 & P1-R7-01: Reject multi-video inputs and use validated absolute stream index throughout!
    if video_stream_count != 1:
        raise FFmpegError(f"Unsupported recording with {video_stream_count} video streams; exactly 1 video stream is required.")

    if video_tb is None or video_stream_index is None:
        raise FFmpegError("Source video stream is missing a valid rational time_base or stream index.")

    fmt_obj = stream_data.get("format") or {}
    fmt_start_raw = fmt_obj.get("start_time")
    fmt_start_frac: Fraction | None = None
    if isinstance(fmt_start_raw, str) and fmt_start_raw.strip() and fmt_start_raw.strip() != "N/A":
        try:
            fmt_start_frac = Fraction(fmt_start_raw.strip())
        except (ValueError, ZeroDivisionError):
            fmt_start_frac = None
    fmt_dur_frac = _parse_positive_rational(fmt_obj.get("duration"))
    # Preserve exact container origin 0 (e.g. MP4 edit list or audio-first container) without introducing 6-decimal rounding.
    if fmt_start_frac == Fraction(0):
        stream_starts.append(Fraction(0))

    frame_proc = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", str(video_stream_index),
            "-show_entries", "frame=best_effort_timestamp,pts,duration,pkt_duration",
            "-of", "json", str(path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if frame_proc.returncode != 0 or not frame_proc.stdout.strip():
        raise FFmpegError("Failed to probe exact decoded source frame timestamps.")
    try:
        frame_data = json.loads(frame_proc.stdout)
    except Exception as exc:
        raise FFmpegError("Malformed frame timestamp probe JSON from FFprobe.") from exc

    frames = frame_data.get("frames")
    if not isinstance(frames, list) or not frames:
        raise FFmpegError("Source video frame timestamp probe returned zero frames.")

    raw_ts: list[Fraction] = []
    raw_durs: list[Fraction | None] = []
    for idx, fr in enumerate(frames):
        if not isinstance(fr, dict):
            raise FFmpegError(f"Malformed frame entry at index {idx}.")
        ts_int = _parse_int_strict(fr.get("best_effort_timestamp"))
        if ts_int is None:
            ts_int = _parse_int_strict(fr.get("pts"))
        if ts_int is None:
            raise FFmpegError(f"Incomplete source frame timestamp at frame {idx}; refusing to estimate.")
        raw_ts.append(Fraction(ts_int) * video_tb)
        dur_int = _parse_int_strict(fr.get("duration"))
        if dur_int is None:
            dur_int = _parse_int_strict(fr.get("pkt_duration"))
        raw_durs.append(Fraction(dur_int) * video_tb if (dur_int is not None and dur_int > 0) else None)

    if stream_starts:
        if any(s >= 0 for s in stream_starts) and any(s < 0 for s in stream_starts):
            origin = Fraction(0)
        else:
            origin = min(stream_starts)
    elif fmt_start_frac is not None:
        origin = fmt_start_frac
    else:
        origin = raw_ts[0]

    starts = [max(Fraction(0), t - origin) for t in raw_ts]
    for i in range(1, len(starts)):
        if starts[i] < starts[i - 1]:
            raise FFmpegError(f"Non-monotonic source frame timestamp at frame {i}.")

    # Authoritative exact rational end boundary of the video stream (REQUIRED for terminal frame coverage — P0-R7-01!)
    video_stream_end: Fraction | None = None
    if video_duration_ts is not None:
        base_v_ts = Fraction(video_start_pts) * video_tb if video_start_pts is not None else raw_ts[0]
        cand_end = max(Fraction(0), (base_v_ts + Fraction(video_duration_ts) * video_tb) - origin)
        if cand_end > starts[-1]:
            video_stream_end = cand_end

    fmt_end: Fraction | None = None
    if fmt_dur_frac is not None:
        fmt_base = fmt_start_frac if fmt_start_frac is not None else origin
        cand_fmt_end = max(Fraction(0), (fmt_base + fmt_dur_frac) - origin)
        if cand_fmt_end > starts[-1]:
            fmt_end = cand_fmt_end

    # P0-R7-01: NEVER trust FFmpeg-synthesized frame.duration alone when stream duration_ts is absent!
    if video_stream_end is None:
        raise FFmpegError("Terminal source frame lacks authoritative stream duration_ts; refusing to estimate privacy coverage.")

    intervals: list[tuple[Fraction, Fraction]] = []
    n = len(starts)
    for i in range(n):
        t0 = starts[i]
        if i + 1 < n:
            next_gt = next((starts[j] for j in range(i + 1, n) if starts[j] > t0), None)
            if next_gt is not None:
                t1 = next_gt
            elif video_stream_end > t0:
                t1 = video_stream_end
            else:
                raise FFmpegError(f"Incomplete non-terminal frame duration at frame {i}; refusing to estimate.")
        else:
            candidates = [video_stream_end]
            if fmt_end is not None and fmt_end > t0:
                candidates.append(fmt_end)
            if raw_durs[i] is not None:
                candidates.append(t0 + raw_durs[i])  # type: ignore[operator]
            t1 = max(candidates)
        intervals.append((t0, t1))
    return intervals


def compute_kept_source_frames(
    frame_intervals: list[tuple[Fraction | float, Fraction | float]],
    cuts: list[tuple[Fraction | float, Fraction | float]],
) -> list[tuple[int, int]]:
    """P0-R4-01 & P0-R5-01: Exclude every source frame overlapping ANY cut using exact rational arithmetic."""
    n_total = len(frame_intervals)
    if n_total <= 0:
        raise FFmpegError("Source video contains no frames.")
    exact_intervals = [(_to_exact_fraction(t0), _to_exact_fraction(t1)) for t0, t1 in frame_intervals]
    valid_cuts: list[tuple[Fraction, Fraction]] = []
    for s, e in cuts:
        cs = max(Fraction(0), _to_exact_fraction(s))
        ce = max(Fraction(0), _to_exact_fraction(e))
        if ce > cs:
            valid_cuts.append((cs, ce))
    if not valid_cuts:
        return [(0, n_total)]

    kept_runs: list[tuple[int, int]] = []
    run_start: int | None = None
    for idx, (t0, t1) in enumerate(exact_intervals):
        excluded = any(t1 > cs and t0 < ce for cs, ce in valid_cuts)
        if not excluded:
            if run_start is None:
                run_start = idx
        else:
            if run_start is not None:
                kept_runs.append((run_start, idx))
                run_start = None
    if run_start is not None:
        kept_runs.append((run_start, n_total))
    if not kept_runs:
        raise FFmpegError("Cuts removed the entire recording.")
    return kept_runs


def _make_silence_audio(dest_path: Path, duration: float) -> Path:
    run_ffmpeg(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
            "-t", f"{max(0.1, duration):.3f}",
            "-c:a", "aac", "-b:a", "128k",
            str(dest_path),
        ],
        timeout=60,
    )
    return dest_path


def render_screen_dub(
    source_path: Path,
    dub_plan: dict[str, Any],
    work_dir: Path,
    out_path: Path,
    *,
    tts_provider: EdgeTTSProvider | None = None,
    on_progress: Callable[[str, dict[str, Any], int], None] | None = None,
) -> dict[str, Any]:
    """P0-R3-01 & P0-R4-01: Normalize geometry ONLY (passthrough fps) -> redact source frames -> cut source frames -> fps=24 -> TTS + HUD!

    Both redaction AND cutting operate on exact original source frames BEFORE fps=24 conversion, so neither
    multi-cut drift nor nearest-timestamp FPS frame-selection can EVER resurrect or shift a sensitive frame!
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    probe = probe_av_streams(source_path)
    if not probe["valid_video"] or int(probe.get("video_stream_count", 0)) != 1 or probe.get("video_stream_index") is None:
        raise FFmpegError("Source recording must contain exactly one valid non-attached-pic video stream.")
    video_stream_index = int(probe["video_stream_index"])
    src_dur = float(probe.get("raw_duration") or probe["duration"])
    validate_dub_plan(dub_plan, src_dur)

    tf = compute_canvas_transform(int(probe["width"]), int(probe["height"]))
    W, H = tf["out_w"], tf["out_h"]
    cw, ch, px, py = tf["content_w"], tf["content_h"], tf["pad_x"], tf["pad_y"]

    locale = str(dub_plan.get("locale") or "zh-CN")
    voice = str(dub_plan.get("voice") or ("zh-CN-XiaoxiaoNeural" if locale == "zh-CN" else "en-US-AriaNeural"))
    show_hud = bool(dub_plan.get("show_hud", True))

    if on_progress:
        on_progress("APPLYING_PRIVACY", {"progress": 25}, 25)

    # 1. Probe exact rational frame intervals from the ORIGINAL source_path (preserving common A/V playback origin),
    #    then normalize geometry ONLY while preserving exact 1-to-1 source frames (-fps_mode passthrough, NO fps=24 yet!).
    frame_intervals = _probe_source_frame_intervals(source_path)
    total_src_frames = len(frame_intervals)

    geom_source = work_dir / "geom_source.mp4"
    vf_geom = f"scale={cw}:{ch},pad={W}:{H}:{px}:{py}:black,setsar=1"
    run_ffmpeg(
        [
            "ffmpeg", "-y", "-i", str(source_path),
            "-map", f"0:{video_stream_index}",
            "-vf", vf_geom,
            "-an", "-fps_mode", "passthrough",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "16",
            str(geom_source),
        ]
    )
    if _count_video_frames(geom_source) != total_src_frames:
        raise FFmpegError("Geometry normalization altered source frame count; refusing to align privacy masks.")

    # 2. Apply ALL mosaic/blur privacy masks directly on exact unsplit SOURCE frames BEFORE cutting or FPS conversion!
    source_masks: list[dict[str, Any]] = []
    for p in dub_plan.get("privacy_items") or []:
        action = str(p.get("action") or "ignore")
        if action not in ("mosaic", "blur"):
            continue
        st_f = max(Fraction(0), _to_exact_fraction(p["start_sec"]))
        ed_f = _to_exact_fraction(p["end_sec"])
        if ed_f <= st_f:
            continue
        hit_indices = [
            i for i, (t0, t1) in enumerate(frame_intervals)
            if t1 > st_f and t0 < ed_f
        ]
        if not hit_indices:
            continue
        sn, en = hit_indices[0], hit_indices[-1]
        rx, ry, rw, rh = clamp_pixel_box(
            float(p["x"]),
            float(p["y"]),
            float(p["width"]),
            float(p["height"]),
            W,
            H,
            transform=tf,
        )
        source_masks.append({"action": action, "start_n": sn, "end_n": en, "rx": rx, "ry": ry, "rw": rw, "rh": rh})

    redacted_full = work_dir / "redacted_full.mp4"
    if source_masks:
        filters: list[str] = []
        cur = "0:v"
        for idx, m in enumerate(source_masks):
            rx, ry, rw, rh = m["rx"], m["ry"], m["rw"], m["rh"]
            sn, en = int(m["start_n"]), int(m["end_n"])
            split_a = f"base{idx}"
            split_b = f"src{idx}"
            crop_lbl = f"mask{idx}"
            next_lbl = f"out{idx}"
            filters.append(f"[{cur}]split=2[{split_a}][{split_b}]")
            if m["action"] == "mosaic":
                pw = max(2, min(rw // 2, rw // 12))
                ph = max(2, min(rh // 2, rh // 12))
                filters.append(
                    f"[{split_b}]crop={rw}:{rh}:{rx}:{ry},"
                    f"scale={pw}:{ph}:flags=neighbor,scale={rw}:{rh}:flags=neighbor[{crop_lbl}]"
                )
            else:
                min_dim = min(rw, rh)
                luma_rad = max(1, min(20, (min_dim // 2) - 1))
                chroma_rad = max(1, min(10, (min_dim // 4) - 1))
                filters.append(
                    f"[{split_b}]crop={rw}:{rh}:{rx}:{ry},boxblur=lr={luma_rad}:lp=2:cr={chroma_rad}:cp=2[{crop_lbl}]"
                )
            filters.append(f"[{split_a}][{crop_lbl}]overlay={rx}:{ry}:enable='between(n,{sn},{en})'[{next_lbl}]")
            cur = next_lbl
        run_ffmpeg(
            [
                "ffmpeg", "-y", "-i", str(geom_source),
                "-filter_complex", ";".join(filters),
                "-map", f"[{cur}]",
                "-fps_mode", "passthrough",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "17",
                str(redacted_full),
            ]
        )
    else:
        shutil.copy2(geom_source, redacted_full)

    # 3. Cut privacy-excluded SOURCE frames via exact integer trim BEFORE converting to constant 24fps!
    raw_cuts: list[tuple[float, float]] = [(float(c["start_sec"]), float(c["end_sec"])) for c in (dub_plan.get("cuts") or [])]
    for p in dub_plan.get("privacy_items") or []:
        if p.get("action") == "cut":
            raw_cuts.append((float(p["start_sec"]), float(p["end_sec"])))

    kept_frames = compute_kept_source_frames(frame_intervals, raw_cuts)
    kept = [(float(frame_intervals[ks][0]), float(frame_intervals[ke - 1][1])) for ks, ke in kept_frames]
    redacted_video = work_dir / "redacted.mp4"

    if len(kept_frames) == 1 and kept_frames[0] == (0, total_src_frames):
        run_ffmpeg(
            [
                "ffmpeg", "-y", "-i", str(redacted_full),
                "-vf", f"setpts=PTS-STARTPTS,fps={int(OUTPUT_FPS)}",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "17",
                str(redacted_video),
            ]
        )
    else:
        trim_parts: list[str] = []
        concat_inputs: list[str] = []
        for idx, (kf_s, kf_e) in enumerate(kept_frames):
            lbl = f"k{idx}"
            trim_parts.append(f"[0:v]trim=start_frame={kf_s}:end_frame={kf_e},setpts=PTS-STARTPTS[{lbl}]")
            concat_inputs.append(f"[{lbl}]")
        if len(concat_inputs) == 1:
            fc = trim_parts[0] + f";[k0]fps={int(OUTPUT_FPS)}[vcut]"
        else:
            fc = ";".join(trim_parts) + f";{''.join(concat_inputs)}concat=n={len(concat_inputs)}:v=1:a=0,fps={int(OUTPUT_FPS)}[vcut]"
        run_ffmpeg(
            [
                "ffmpeg", "-y", "-i", str(redacted_full),
                "-filter_complex", fc,
                "-map", "[vcut]",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "17",
                str(redacted_video),
            ]
        )

    post_cut_dur = float(probe_av_streams(redacted_video)["duration"])

    # 4. Synthesize step narrations and build time-synced video+audio segments (with tpad freeze if TTS > visual slot)
    remapped_steps: list[dict[str, Any]] = []
    for step in dub_plan.get("steps") or []:
        mapped = remap_interval(float(step["start_sec"]), float(step["end_sec"]), kept)
        if mapped is not None:
            remapped_steps.append({**step, "m_start": mapped[0], "m_end": mapped[1]})
    remapped_steps.sort(key=lambda s: (s["m_start"], s["m_end"]))

    if not remapped_steps:
        remapped_steps = [{"id": "s1", "title": "Overview", "narration": "", "m_start": 0.0, "m_end": post_cut_dur}]

    total_steps = len(remapped_steps)
    synced_segments: list[Path] = []
    timed_hud_steps: list[dict[str, Any]] = []
    out_cursor = 0.0
    vid_cursor = 0.0

    for idx, step in enumerate(remapped_steps, 1):
        ms = max(vid_cursor, float(step["m_start"]))
        me = max(ms + 0.05, min(post_cut_dur, float(step["m_end"])))

        if ms - vid_cursor >= 0.05:
            gap_dur = ms - vid_cursor
            gap_seg = work_dir / f"sync_gap_{idx:02d}.mp4"
            run_ffmpeg(
                [
                    "ffmpeg", "-y",
                    "-ss", f"{vid_cursor:.4f}", "-to", f"{ms:.4f}", "-i", str(redacted_video),
                    "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
                    "-map", "0:v:0", "-map", "1:a:0", "-shortest",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "19",
                    "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "128k",
                    str(gap_seg),
                ]
            )
            synced_segments.append(gap_seg)
            out_cursor += gap_dur

        if on_progress:
            on_progress("GENERATING_NARRATION", {"step": idx, "total_steps": total_steps}, 60 + int(idx * 20 / total_steps))

        slot_dur = max(0.1, me - ms)
        narr = str(step.get("narration") or "").strip()
        audio_path = work_dir / f"tts_{idx:02d}.mp3"
        tts_dur = 0.0
        if narr and tts_provider is not None:
            tts_provider.synthesize(narr, voice, audio_path)
            tts_dur = probe_audio_duration(audio_path)

        final_slot_dur = max(slot_dur, tts_dur + 0.15) if tts_dur > 0 else slot_dur
        pad_extra = max(0.0, final_slot_dur - slot_dur)

        seg_audio = work_dir / f"seg_audio_{idx:02d}.m4a"
        if tts_dur > 0 and audio_path.is_file():
            run_ffmpeg(
                [
                    "ffmpeg", "-y", "-i", str(audio_path),
                    "-af", f"apad=whole_dur={final_slot_dur:.3f}",
                    "-t", f"{final_slot_dur:.3f}",
                    "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "128k",
                    str(seg_audio),
                ]
            )
        else:
            _make_silence_audio(seg_audio, final_slot_dur)

        seg_out = work_dir / f"sync_step_{idx:02d}.mp4"
        vf_parts = [f"fps={int(OUTPUT_FPS)}"]
        if pad_extra > 0.03:
            vf_parts.append(f"tpad=stop_mode=clone:stop_duration={pad_extra:.3f}")
        run_ffmpeg(
            [
                "ffmpeg", "-y",
                "-ss", f"{ms:.4f}", "-to", f"{me:.4f}", "-i", str(redacted_video),
                "-i", str(seg_audio),
                "-vf", ",".join(vf_parts),
                "-map", "0:v:0", "-map", "1:a:0",
                "-t", f"{final_slot_dur:.4f}",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "19",
                "-c:a", "copy",
                str(seg_out),
            ]
        )
        synced_segments.append(seg_out)
        timed_hud_steps.append(
            {
                "title": step.get("title") or "",
                "narration": narr,
                "out_start": round(out_cursor, 3),
                "out_end": round(out_cursor + final_slot_dur, 3),
            }
        )
        out_cursor += final_slot_dur
        vid_cursor = me

    if post_cut_dur - vid_cursor >= 0.05:
        tail_seg = work_dir / "sync_tail.mp4"
        run_ffmpeg(
            [
                "ffmpeg", "-y",
                "-ss", f"{vid_cursor:.4f}", "-to", f"{post_cut_dur:.4f}", "-i", str(redacted_video),
                "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
                "-map", "0:v:0", "-map", "1:a:0", "-shortest",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "19",
                "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "128k",
                str(tail_seg),
            ]
        )
        synced_segments.append(tail_seg)

    # 5. Concatenate synced segments and burn bilingual HUD + subtitles ASS
    if on_progress:
        on_progress("RENDERING", {"progress": 88}, 88)

    joined_mp4 = work_dir / "dub_joined.mp4"
    if len(synced_segments) == 1:
        shutil.copy2(synced_segments[0], joined_mp4)
    else:
        c_list = work_dir / "dub_concat.txt"
        c_list.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in synced_segments) + "\n", encoding="utf-8")
        run_ffmpeg(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(c_list), "-c", "copy", str(joined_mp4)])

    ass_path = work_dir / "dub_hud.ass"
    build_dub_hud_ass(timed_hud_steps, W, H, locale, ass_path, show_hud=show_hud)

    tmp_out = out_path.parent / f".{out_path.stem}.{uuid.uuid4().hex[:6]}.mp4"
    run_ffmpeg(
        [
            "ffmpeg", "-y", "-i", str(joined_mp4),
            "-vf", f"ass='{escape_ffmpeg_filter_path(ass_path)}'",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "19",
            "-c:a", "copy",
            "-movflags", "+faststart",
            str(tmp_out),
        ]
    )

    final_probe = probe_av_streams(tmp_out)
    if not final_probe["valid_video"]:
        tmp_out.unlink(missing_ok=True)
        raise FFmpegError("Rendered screen dub failed FFprobe validation.")

    os.replace(tmp_out, out_path)
    return {
        "output_path": str(out_path),
        "width": final_probe["width"],
        "height": final_probe["height"],
        "duration_sec": final_probe["duration"],
        "size_bytes": out_path.stat().st_size,
    }
