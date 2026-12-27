from __future__ import annotations

import math
import re
from typing import Any

from visionflow.errors import ApiError

SPOKEN_CUE_PATTERN = re.compile(
    r"(?:[，,、;；]\s*|\s+)?(?:并)?"
    r"(?:开口|轻声|低声|沉声|柔声|冷声|微笑着?|转身|抬头|抬眼|回答道?|回应道?|问道?|念道?|说道?|说|问|道"
    r"|\bspeaks?\b|\bsays?\b|\breplies?\b|\bwhispers?\b|\basks?\b)"
    r"[^“\"「\n]{0,30}[“\"「]([^”\"」\n]{1,300})[”\"」]",
    flags=re.I,
)

GENERIC_QUOTED_UTTERANCE_PATTERN = re.compile(
    r"[“「]([^”」\n]{1,300})[”」]|\"([^\"\n]{1,300})\""
)


def plan_reel_durations(target_total_sec: int, cinema_mode: str = "native_extend") -> list[dict[str, Any]]:
    """Plan reel durations (4..30s each, exact sum == target_total_sec) for 4..90s films."""
    if isinstance(target_total_sec, bool) or not isinstance(target_total_sec, int):
        raise ApiError(422, "INVALID_DURATION", "duration_sec must be an integer between 4 and 90.")
    if target_total_sec < 4 or target_total_sec > 90:
        raise ApiError(422, "INVALID_DURATION", "duration_sec must be between 4 and 90 seconds.")

    t = int(target_total_sec)
    if t <= 30:
        durations = [t]
    elif t == 45:
        durations = [25, 20]
    elif t <= 60:
        r1 = min(30, (t + 1) // 2)
        durations = [r1, t - r1]
    else:
        r1 = min(30, (t + 2) // 3)
        rem = t - r1
        r2 = min(30, (rem + 1) // 2)
        r3 = rem - r2
        durations = [r1, r2, r3]

    out: list[dict[str, Any]] = []
    for idx, dur in enumerate(durations, 1):
        mode = "generate" if (cinema_mode == "storyboard_i2v" or idx == 1) else "extend"
        out.append({"reel": idx, "duration_sec": dur, "mode": mode})
    return out


def parse_batch_scripts(raw_script: str, batch: bool) -> list[str]:
    """Contract §5.2: batch=False returns one film; batch=True splits ONLY on lines whose trimmed content == '---'."""
    norm = re.sub(r"\r\n?", "\n", str(raw_script or "")).strip()
    if not norm:
        return []
    if not batch:
        return [norm]

    segments: list[str] = []
    current: list[str] = []
    for line in norm.split("\n"):
        if line.strip() == "---":
            seg = "\n".join(current).strip()
            if seg:
                segments.append(seg)
            current = []
        else:
            current.append(line)
    tail = "\n".join(current).strip()
    if tail:
        segments.append(tail)
    return segments


def has_no_dialogue_directive(text: str) -> bool:
    t = str(text or "")
    return bool(
        re.search(
            r"\bno\s+(?:dialogue|dialog|speech|voice|talking|words)\b|"
            r"\bwithout\s+(?:dialogue|dialog|speech|voice|talking)\b|"
            r"无对白|不要对白|无台词|不要说话|不说话|纯画面无对白|禁止对白",
            t,
            flags=re.I,
        )
    )


def strip_inline_spoken_dialogue(text: str) -> str:
    """Remove [PERFORMANCE] blocks and all inline quoted spoken utterances so deleted lines never leak."""
    s = re.sub(r"\n*\[PERFORMANCE\][\s\S]*?(?=\n+\[[A-Z][A-Z _-]+\]|\Z)", "", str(text or ""))
    s = SPOKEN_CUE_PATTERN.sub("", s)
    s = GENERIC_QUOTED_UTTERANCE_PATTERN.sub("", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r"[，,、;；]\s*([。！!？?.])", r"\1", s)
    s = re.sub(r"[，,、;；:：]\s*$", "", s)
    return s.strip()


def extract_quoted_dialogue(script_text: str, reel_duration_sec: float) -> list[dict[str, Any]]:
    """Extract spoken utterances into reel-local DialogueItem dicts."""
    txt = str(script_text or "")
    if not txt or has_no_dialogue_directive(txt):
        return []
    lines: list[str] = []
    for m in SPOKEN_CUE_PATTERN.finditer(txt):
        cand = m.group(1).strip()
        if len(cand) >= 2 and cand not in lines:
            lines.append(cand[:280])
    if not lines:
        for m in GENERIC_QUOTED_UTTERANCE_PATTERN.finditer(txt):
            cand = (m.group(1) or m.group(2) or "").strip()
            if len(cand) >= 2 and cand not in lines:
                lines.append(cand[:280])
    if not lines:
        return []

    dur = max(4.0, float(reel_duration_sec))
    span_start = min(dur * 0.14, 2.0)
    span_end = max(span_start + 1.5, dur * 0.90)
    slot = (span_end - span_start) / len(lines)
    out: list[dict[str, Any]] = []
    for idx, line in enumerate(lines):
        st = round(span_start + idx * slot, 2)
        ed = round(min(dur - 0.1, st + max(1.2, slot * 0.85)), 2)
        if ed > st:
            out.append({"start_sec": st, "end_sec": ed, "speaker": "", "text": line})
    return out


def validate_blueprint(
    blueprint: dict[str, Any],
    settings: dict[str, Any],
    reel_plan: list[dict[str, Any]],
) -> None:
    """Enforce Contract §3.4 Blueprint invariants strictly."""
    reels = blueprint.get("reels")
    if not isinstance(reels, list) or len(reels) != len(reel_plan):
        raise ApiError(422, "INVALID_BLUEPRINT", "Blueprint reel count must match the locked reel plan.")

    total_dur = 0
    for idx, (reel, planned) in enumerate(zip(reels, reel_plan), 1):
        if int(reel.get("reel", -1)) != idx:
            raise ApiError(422, "INVALID_BLUEPRINT", f"Reel indices must be consecutive starting at 1 (reel {idx}).")
        dur = reel.get("duration_sec")
        if isinstance(dur, bool) or not isinstance(dur, int) or dur < 4 or dur > 30:
            raise ApiError(422, "INVALID_BLUEPRINT", f"Reel {idx} duration must be an integer between 4 and 30.")
        if dur != int(planned["duration_sec"]):
            raise ApiError(422, "INVALID_BLUEPRINT", f"Reel {idx} duration does not match locked reel plan.")
        total_dur += dur

        for d_idx, dl in enumerate(reel.get("dialogue") or []):
            st = float(dl.get("start_sec", -1))
            ed = float(dl.get("end_sec", -1))
            if not (math.isfinite(st) and math.isfinite(ed)):
                raise ApiError(422, "INVALID_DIALOGUE", f"Reel {idx} dialogue {d_idx} has non-finite timestamps.")
            if st < 0 or ed <= st or ed > dur:
                raise ApiError(
                    422,
                    "INVALID_DIALOGUE",
                    f"Reel {idx} dialogue {d_idx} must satisfy 0 <= start_sec < end_sec <= {dur}.",
                )
            if not str(dl.get("text") or "").strip():
                raise ApiError(422, "INVALID_DIALOGUE", f"Reel {idx} dialogue {d_idx} text cannot be empty.")

    if total_dur != int(settings["duration_sec"]):
        raise ApiError(422, "INVALID_BLUEPRINT", "Sum of reel durations must equal settings.duration_sec.")


def check_dialogue_cadence_warnings(blueprint: dict[str, Any], locale: str = "zh-CN") -> list[dict[str, Any]]:
    """Non-fatal cadence speed check (3.5 non-ws chars/s for zh-CN, 16 for en-US)."""
    limit = 3.5 if locale == "zh-CN" else 16.0
    warnings: list[dict[str, Any]] = []
    for reel in blueprint.get("reels") or []:
        for idx, dl in enumerate(reel.get("dialogue") or []):
            span = max(0.05, float(dl["end_sec"]) - float(dl["start_sec"]))
            non_ws = len(re.sub(r"\s+", "", str(dl.get("text") or "")))
            cps = non_ws / span
            if cps > limit:
                warnings.append({"reel": reel["reel"], "dialogue_index": idx, "cps": round(cps, 2), "limit": limit})
    return warnings
