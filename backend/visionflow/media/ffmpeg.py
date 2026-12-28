from __future__ import annotations

import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any

from visionflow.media.subtitles import RATIO_CANVAS_MAP, build_dialogue_ass

VALID_ASPECT_RATIOS = set(RATIO_CANVAS_MAP.keys())

VIDEO_API_SIZE_MAP: dict[str, str] = {
    "16:9": "1280x720",
    "9:16": "720x1280",
    "3:4": "768x1024",
    "4:3": "1024x768",
    "1:1": "1024x1024",
    "21:9": "1680x720",
}


class FFmpegError(RuntimeError):
    pass


def escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a filesystem path for FFmpeg libass filter arguments on Windows & POSIX."""
    posix = path.resolve().as_posix()
    posix = posix.replace("\\", "/")
    posix = posix.replace(":", r"\:")
    posix = posix.replace("'", r"\'")
    return posix


def run_ffmpeg(cmd: list[str], *, timeout: int = 300) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "")[-600:]
        raise FFmpegError(f"FFmpeg exited with code {proc.returncode}: {err_tail}")
    return proc


def _parse_fps(rate_str: str | None) -> float:
    raw = str(rate_str or "").strip()
    if not raw or raw == "0/0":
        return 24.0
    if "/" in raw:
        num_s, den_s = raw.split("/", 1)
        try:
            num = float(num_s)
            den = float(den_s)
            if den > 0 and num > 0:
                return round(num / den, 3)
        except ValueError:
            return 24.0
    try:
        v = float(raw)
        return round(v, 3) if v > 0 else 24.0
    except ValueError:
        return 24.0


def probe_av_streams(path: Path) -> dict[str, Any]:
    """Strictly probe an audio/video file with FFprobe, including display rotation correction."""
    default = {
        "duration": 0.0,
        "raw_duration": 0.0,
        "valid_video": False,
        "probe_error": False,
        "video_stream_count": 0,
        "video_stream_index": None,
        "width": 0,
        "height": 0,
        "fps": 24.0,
        "has_audio": False,
        "channels": 0,
        "sample_rate": 0,
    }
    if not path.is_file() or path.stat().st_size < 64:
        return default

    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=index,codec_type,width,height,channels,sample_rate,avg_frame_rate,r_frame_rate:stream_tags=rotate:stream_side_data=rotation:stream_disposition=attached_pic",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        # P1-R15-01: Distinguish transient FFprobe timeout / execution failure from confirmed corrupt media!
        return {**default, "probe_error": True}
    except Exception:
        return {**default, "probe_error": True}

    if proc.returncode != 0:
        # P1-R16-01: Distinguish abnormal process termination (signal/OOM/resource failure/empty stderr)
        # from confirmed FFprobe container/demuxer corruption diagnosis!
        if proc.returncode < 0 or proc.returncode >= 128:
            return {**default, "probe_error": True}
        err_low = (proc.stderr or "").strip().lower()
        transient_markers = (
            "cannot allocate memory",
            "out of memory",
            "resource temporarily unavailable",
            "too many open files",
            "permission denied",
            "interrupted system call",
            "killed",
            "segmentation fault",
            "broken pipe",
        )
        corrupt_markers = (
            "invalid data found when processing input",
            "moov atom not found",
            "could not find codec parameters",
            "end of file",
            "detected only with low score",
            "error reading header",
            "invalid argument",
            "corrupt",
            "truncated",
            "non-existing pps",
            "invalid nal",
        )
        if not err_low or any(m in err_low for m in transient_markers):
            return {**default, "probe_error": True}
        if any(m in err_low for m in corrupt_markers):
            return default
        return {**default, "probe_error": True}

    if not proc.stdout.strip():
        return {**default, "probe_error": True}

    try:
        data = json.loads(proc.stdout)
    except Exception:
        return {**default, "probe_error": True}
    if not isinstance(data, dict) or ("streams" not in data and "format" not in data):
        return {**default, "probe_error": True}

    fmt = data.get("format") or {}
    try:
        dur = float(fmt.get("duration") or 0.0)
    except (TypeError, ValueError):
        dur = 0.0

    valid_video = False
    video_stream_count = 0
    video_stream_index: int | None = None
    w = 0
    h = 0
    fps = 24.0
    has_audio = False
    channels = 0
    sample_rate = 0

    for st in data.get("streams") or []:
        if not isinstance(st, dict):
            continue
        ctype = st.get("codec_type")
        if ctype == "video":
            disp = st.get("disposition") or {}
            if int(disp.get("attached_pic") or 0) == 1:
                continue
            video_stream_count += 1
            if not valid_video:
                sw = int(st.get("width") or 0)
                sh = int(st.get("height") or 0)
                rot = 0
                tags = st.get("tags") or {}
                if "rotate" in tags:
                    try:
                        rot = abs(int(float(tags["rotate"]))) % 360
                    except (TypeError, ValueError):
                        rot = 0
                for sd in st.get("side_data_list") or []:
                    if isinstance(sd, dict) and "rotation" in sd:
                        try:
                            rot = abs(int(float(sd["rotation"]))) % 360
                        except (TypeError, ValueError):
                            pass
                if rot in (90, 270):
                    sw, sh = sh, sw
                if sw > 0 and sh > 0 and dur > 0.05:
                    valid_video = True
                    try:
                        video_stream_index = int(st["index"]) if st.get("index") is not None else None
                    except (TypeError, ValueError):
                        video_stream_index = None
                    w, h = sw, sh
                    fps = _parse_fps(st.get("avg_frame_rate") or st.get("r_frame_rate"))
        elif ctype == "audio" and not has_audio:
            has_audio = True
            channels = int(st.get("channels") or 2)
            sample_rate = int(st.get("sample_rate") or 48000)

    return {
        "duration": round(dur, 3) if dur > 0 else 0.0,
        "raw_duration": dur,
        "valid_video": valid_video,
        "probe_error": False,
        "video_stream_count": video_stream_count,
        "video_stream_index": video_stream_index,
        "width": w,
        "height": h,
        "fps": fps,
        "has_audio": has_audio,
        "channels": channels,
        "sample_rate": sample_rate,
    }


_PROBE_CACHE_MAX = 256
_PROBE_CACHE: dict[tuple[str, int, int, int, int], dict[str, Any]] = {}
_VSTREAM_HASH_CACHE_MAX = 256
_VSTREAM_HASH_CACHE: dict[tuple[str, int, int, int, int, int | None], tuple[str | None, str | None]] = {}


def probe_av_streams_cached(video_path: Path) -> dict[str, Any]:
    """P0-R12-03: Stat-keyed probe cache invalidated immediately on size/mtime/ctime/inode change."""
    try:
        resolved = video_path.resolve()
        st = resolved.stat()
        key = (str(resolved), int(st.st_ino), int(st.st_mtime_ns), int(st.st_ctime_ns), int(st.st_size))
    except OSError:
        return {
            "duration": 0.0,
            "raw_duration": 0.0,
            "valid_video": False,
            "probe_error": False,
            "video_stream_count": 0,
            "video_stream_index": None,
            "width": 0,
            "height": 0,
            "fps": 0.0,
            "has_audio": False,
            "channels": 0,
            "sample_rate": 0,
        }
    cached = _PROBE_CACHE.get(key)
    if cached is not None:
        return cached
    probed = probe_av_streams(resolved)
    if probed["valid_video"] and not probed.get("probe_error"):
        if len(_PROBE_CACHE) >= _PROBE_CACHE_MAX:
            _PROBE_CACHE.clear()
        _PROBE_CACHE[key] = probed
    return probed


def video_stream_hashes(path: Path, video_stream_index: int | None = None) -> tuple[str | None, str | None]:
    """P1-R8-02 & P0-R13-03: Compute BOTH elementary video stream SHA-256 and decoded frame MD5 to catch container-only remuxes."""
    map_spec = f"0:{int(video_stream_index)}" if video_stream_index is not None else "0:V:0"
    elem_hash: str | None = None
    decoded_md5: str | None = None
    try:
        p1 = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-map", map_spec, "-c:v", "copy", "-f", "hash", "-hash", "sha256", "-"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if p1.returncode == 0 and p1.stdout.strip():
            elem_hash = p1.stdout.strip().splitlines()[-1].strip()
    except Exception:
        elem_hash = None
    try:
        p2 = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-map", map_spec, "-an", "-f", "md5", "-"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if p2.returncode == 0 and p2.stdout.strip():
            decoded_md5 = p2.stdout.strip().splitlines()[-1].strip()
    except Exception:
        decoded_md5 = None
    return elem_hash, decoded_md5


def video_stream_hashes_cached(path: Path, video_stream_index: int | None = None) -> tuple[str | None, str | None]:
    """Stat-keyed video stream hash cache for hot read projections."""
    try:
        resolved = path.resolve()
        st = resolved.stat()
        key = (str(resolved), int(st.st_ino), int(st.st_mtime_ns), int(st.st_ctime_ns), int(st.st_size), video_stream_index)
    except OSError:
        return None, None
    cached = _VSTREAM_HASH_CACHE.get(key)
    if cached is not None:
        return cached
    hashes = video_stream_hashes(resolved, video_stream_index=video_stream_index)
    # P1-R14-03: Never cache transient subprocess failures / timeouts returning (None, None) or partial hashes!
    if hashes[0] and hashes[1]:
        if len(_VSTREAM_HASH_CACHE) >= _VSTREAM_HASH_CACHE_MAX:
            _VSTREAM_HASH_CACHE.clear()
        _VSTREAM_HASH_CACHE[key] = hashes
    return hashes


def probe_audio_duration(path: Path) -> float:
    if not path.is_file() or path.stat().st_size == 0:
        return 0.0
    try:
        proc = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return max(0.0, float(proc.stdout.strip()))
    except Exception:
        pass
    return 0.0


def resolve_native_reel_timeline(
    shots: list[dict[str, Any]],
    *,
    initial_offset: float = 0.0,
    initial_prev_dur: float = 0.0,
) -> list[dict[str, Any]]:
    """Resolve cumulative @Video1 extend clips into non-overlapping film segments."""
    timeline: list[dict[str, Any]] = []
    film_offset = float(initial_offset)
    prev_raw_dur = float(initial_prev_dur)

    for idx, shot in enumerate(shots, 1):
        clip_path = Path(str(shot["clip_file"]))
        info = probe_av_streams(clip_path)
        if not info["valid_video"]:
            raise FFmpegError(f"Reel {idx} clip is missing or invalid video.")
        act_d = float(info["duration"])
        req_d = float(shot.get("duration_sec") or shot.get("duration") or act_d)
        is_ext = bool(shot.get("is_extend"))
        ref_d = float(shot.get("extend_ref_duration") or prev_raw_dur) if is_ext else 0.0

        is_cumulative = (
            is_ext
            and ref_d > 0.2
            and act_d >= req_d + ref_d * 0.60
            and abs(act_d - (ref_d + req_d)) < abs(act_d - req_d)
        )
        if is_cumulative:
            trim_start = min(max(0.0, act_d - 0.5), ref_d)
            seg_dur = max(0.5, act_d - trim_start)
        else:
            trim_start = 0.0
            seg_dur = act_d

        timeline.append(
            {
                "index": idx,
                "shot": shot,
                "clip_path": clip_path,
                "info": info,
                "is_cumulative": is_cumulative,
                "trim_start": round(trim_start, 3),
                "seg_dur": round(seg_dur, 3),
                "film_offset": round(film_offset, 3),
            }
        )
        film_offset += seg_dur
        prev_raw_dur = act_d

    return timeline


def _target_dimensions(aspect_ratio: str, anchor_info: dict[str, Any]) -> tuple[int, int]:
    if aspect_ratio == "21:9":
        return RATIO_CANVAS_MAP["21:9"]  # Exact 2016x864 cinema scope
    if aspect_ratio in RATIO_CANVAS_MAP:
        aw = int(anchor_info.get("width") or 0)
        ah = int(anchor_info.get("height") or 0)
        target_w, target_h = RATIO_CANVAS_MAP[aspect_ratio]
        if aw >= 320 and ah >= 320:
            # Preserve clean anchor geometry when aspect ratio matches closely
            if abs((aw / ah) - (target_w / target_h)) < 0.03:
                return max(320, (aw // 2) * 2), max(320, (ah // 2) * 2)
        return target_w, target_h
    aw = max(320, (int(anchor_info.get("width") or 1280) // 2) * 2)
    ah = max(320, (int(anchor_info.get("height") or 720) // 2) * 2)
    return aw, ah


def _normalize_segment(
    src_path: Path,
    dest_path: Path,
    *,
    width: int,
    height: int,
    trim_start: float = 0.0,
    has_audio: bool = True,
) -> Path:
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},setsar=1,fps=24"
    )
    cmd = ["ffmpeg", "-y"]
    if trim_start > 0.01:
        cmd.extend(["-ss", f"{trim_start:.3f}"])
    cmd.extend(["-i", str(src_path)])
    if not has_audio:
        cmd.extend(["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"])
    cmd.extend(
        [
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "fast",
            "-crf",
            "19",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-b:a",
            "160k",
        ]
    )
    if not has_audio:
        cmd.extend(["-map", "0:V:0", "-map", "1:a:0", "-shortest"])
    else:
        cmd.extend(["-map", "0:V:0", "-map", "0:a:0"])
    cmd.extend(["-movflags", "+faststart", str(dest_path)])
    run_ffmpeg(cmd)
    return dest_path


def render_native_cinema_film(
    work_dir: Path,
    aspect_ratio: str,
    timeline: list[dict[str, Any]],
    out_path: Path,
    *,
    parent_clip: Path | None = None,
    dialogue_events: list[tuple[float, float, str]] | None = None,
) -> dict[str, Any]:
    """Compose native reels (and optional isolated parent sequel clip) with exact geometry and optional ASS burn-in."""
    if not timeline:
        raise FFmpegError("Cannot render empty cinema timeline.")

    work_dir.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    parent_info: dict[str, Any] | None = None
    if parent_clip is not None:
        parent_info = probe_av_streams(parent_clip)
        if not parent_info["valid_video"]:
            raise FFmpegError("Parent media clip is invalid or unreadable.")

    anchor_info = parent_info or timeline[0]["info"]
    tw, th = _target_dimensions(aspect_ratio, anchor_info)
    events = [ev for ev in (dialogue_events or []) if ev[1] > ev[0] + 0.05]

    tmp_out = out_path.parent / f".{out_path.stem}.{uuid.uuid4().hex[:6]}.mp4"

    # Fast lossless single-reel path when geometry already matches, untrimmed, no parent, no captions
    first_info = timeline[0]["info"]
    geo_matches = (first_info["width"], first_info["height"]) == (tw, th)
    if parent_info is None and len(timeline) == 1 and timeline[0]["trim_start"] <= 0.01 and geo_matches and not events:
        src = timeline[0]["clip_path"]
        if first_info["has_audio"]:
            run_ffmpeg(["ffmpeg", "-y", "-i", str(src), "-c", "copy", "-movflags", "+faststart", str(tmp_out)])
        else:
            _normalize_segment(src, tmp_out, width=tw, height=th, trim_start=0.0, has_audio=False)
    else:
        seg_files: list[Path] = []
        if parent_clip is not None and parent_info is not None:
            p_norm = work_dir / "seg_parent.mp4"
            _normalize_segment(
                parent_clip,
                p_norm,
                width=tw,
                height=th,
                trim_start=0.0,
                has_audio=bool(parent_info["has_audio"]),
            )
            seg_files.append(p_norm)

        for item in timeline:
            seg_p = work_dir / f"seg_{item['index']:02d}.mp4"
            _normalize_segment(
                item["clip_path"],
                seg_p,
                width=tw,
                height=th,
                trim_start=float(item["trim_start"]),
                has_audio=bool(item["info"]["has_audio"]),
            )
            seg_files.append(seg_p)

        if len(seg_files) == 1:
            joined = seg_files[0]
        else:
            joined = work_dir / "joined_raw.mp4"
            concat_txt = work_dir / "concat_list.txt"
            concat_lines = [f"file '{p.resolve().as_posix()}'" for p in seg_files]
            concat_txt.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")
            run_ffmpeg(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_txt),
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(joined),
                ]
            )

        if events:
            ass_path = work_dir / "dialogue.ass"
            build_dialogue_ass(events, aspect_ratio, ass_path, canvas_wh=(tw, th))
            vf_ass = f"ass='{escape_ffmpeg_filter_path(ass_path)}'"
            run_ffmpeg(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(joined),
                    "-vf",
                    vf_ass,
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-preset",
                    "fast",
                    "-crf",
                    "19",
                    "-c:a",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(tmp_out),
                ]
            )
        else:
            shutil.copy2(joined, tmp_out)

    probed = probe_av_streams(tmp_out)
    if not probed["valid_video"]:
        tmp_out.unlink(missing_ok=True)
        raise FFmpegError("Rendered film failed FFprobe validation.")

    os.replace(tmp_out, out_path)
    return {
        "output_path": str(out_path),
        "width": probed["width"],
        "height": probed["height"],
        "duration_sec": probed["duration"],
        "size_bytes": out_path.stat().st_size,
    }


def prepare_extend_reference_clip(
    src_path: Path,
    dest_path: Path,
    *,
    max_bytes: int = 18 * 1024 * 1024,
    tail_sec: float = 10.0,
) -> tuple[Path, float]:
    """Ensure an extend @Video1 reference clip stays compact and well below provider upload caps (e.g. 40 MiB).

    Small clips (<= max_bytes and <= 30s) pass through unchanged with zero re-encoding overhead.
    Oversized clips (such as high-bitrate 25s reels or 75s+ sequel parents) are trimmed to their final
    ``tail_sec`` seconds at <= 720p H.264/AAC so visual, motion, and audio continuity are preserved
    without blowing past upstream single-attachment limits.
    """
    info = probe_av_streams(src_path)
    if not info["valid_video"]:
        raise FFmpegError("Extend reference video is invalid or unreadable.")
    dur = float(info["duration"])
    if src_path.stat().st_size <= max_bytes and dur <= 30.0:
        return src_path, dur

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = dest_path.parent / f".{dest_path.stem}.{uuid.uuid4().hex[:6]}.mp4"
    start_sec = max(0.0, dur - max(2.0, float(tail_sec)))
    vf = "scale=-2:'min(720,ih)',fps=24"
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{start_sec:.3f}",
        "-i",
        str(src_path),
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "fast",
        "-crf",
        "24",
        "-maxrate",
        "3500k",
        "-bufsize",
        "7000k",
    ]
    if info.get("has_audio"):
        cmd.extend(["-map", "0:V:0", "-map", "0:a:0", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "128k"])
    else:
        cmd.extend(["-map", "0:V:0", "-an"])
    cmd.extend(["-movflags", "+faststart", str(tmp_out)])
    try:
        run_ffmpeg(cmd)
        out_info = probe_av_streams(tmp_out)
        if not out_info["valid_video"]:
            tmp_out.unlink(missing_ok=True)
            raise FFmpegError("Compacted extend reference clip failed FFprobe validation.")
        os.replace(tmp_out, dest_path)
        return dest_path, float(out_info["duration"])
    except Exception:
        tmp_out.unlink(missing_ok=True)
        raise


def render_letterbox_9_16(
    src_path: Path,
    dest_path: Path,
    *,
    bg_hex: str = "0x0B0D12",
    cancel_proc_hook: Any | None = None,
) -> dict[str, Any]:
    """Render a 1080x1920 9:16 cinema letterbox video fitting strictly within a 1080x1360 safe zone (y >= 180)."""
    info = probe_av_streams(src_path)
    if not info["valid_video"]:
        raise FFmpegError("Source video is invalid or unreadable for 9:16 packaging.")

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = dest_path.parent / f".{dest_path.stem}.{uuid.uuid4().hex[:6]}.mp4"
    # Fit strictly inside BOTH width=1080 and safe height=1360, even dims, centered horizontally,
    # placed at y = max(180, (1360 - ih)/2 + 180) leaving >= 380px clear below for Douyin caption/UI.
    vf = (
        "scale=1080:1360:force_original_aspect_ratio=decrease:force_divisible_by=2,"
        f"pad=1080:1920:(1080-iw)/2:max(180\\,(1360-ih)/2+180):color={bg_hex},"
        "setsar=1,fps=24"
    )
    cmd = ["ffmpeg", "-y", "-i", str(src_path)]
    has_audio = bool(info.get("has_audio"))
    if not has_audio:
        cmd.extend(["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"])
    cmd.extend(
        [
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "fast",
            "-crf",
            "19",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-b:a",
            "160k",
        ]
    )
    if not has_audio:
        cmd.extend(["-map", "0:V:0", "-map", "1:a:0", "-shortest"])
    else:
        cmd.extend(["-map", "0:V:0", "-map", "0:a:0"])
    cmd.extend(["-movflags", "+faststart", str(tmp_out)])

    try:
        if cancel_proc_hook is None:
            run_ffmpeg(cmd, timeout=600)
        else:
            popen_kw: dict[str, Any] = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
            if os.name == "nt":
                popen_kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            else:
                popen_kw["start_new_session"] = True
            proc = subprocess.Popen(cmd, **popen_kw)
            cancel_proc_hook(proc)
            try:
                _out, err = proc.communicate(timeout=600)
            except subprocess.TimeoutExpired as exc:
                proc.kill()
                proc.wait()
                raise FFmpegError("FFmpeg 9:16 packaging timed out.") from exc
            finally:
                cancel_proc_hook(None)
            if proc.returncode != 0:
                raise FFmpegError(f"FFmpeg 9:16 packaging failed: {err.decode('utf-8', errors='replace')[-300:]}")
        out_info = probe_av_streams(tmp_out)
        if not out_info["valid_video"] or (out_info["width"], out_info["height"]) != (1080, 1920):
            tmp_out.unlink(missing_ok=True)
            raise FFmpegError("Packaged 9:16 video failed FFprobe geometry validation.")
        os.replace(tmp_out, dest_path)
        return {
            "output_path": str(dest_path),
            "width": out_info["width"],
            "height": out_info["height"],
            "duration_sec": out_info["duration"],
            "size_bytes": dest_path.stat().st_size,
        }
    except Exception:
        tmp_out.unlink(missing_ok=True)
        raise


def render_legacy_film(
    work_dir: Path,
    aspect_ratio: str,
    shot_clips: list[Path],
    out_path: Path,
    *,
    subtitle_events: list[tuple[float, float, str]] | None = None,
) -> dict[str, Any]:
    """Compose legacy storyboard_i2v shot clips into a single uniform MP4."""
    shots = [{"reel": i, "is_extend": False, "clip_file": str(p)} for i, p in enumerate(shot_clips, 1)]
    timeline = resolve_native_reel_timeline(shots)
    return render_native_cinema_film(
        work_dir,
        aspect_ratio,
        timeline,
        out_path,
        dialogue_events=subtitle_events,
    )
