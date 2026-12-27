from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

RATIO_CANVAS_MAP: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "3:4": (1080, 1440),
    "4:3": (1440, 1080),
    "1:1": (1080, 1080),
    "21:9": (2016, 864),
}


def sec_to_ass(sec: float) -> str:
    """Convert seconds to ASS timestamp `H:MM:SS.cc` with exact centisecond carry rounding."""
    total_cs = max(0, int(round(float(sec) * 100)))
    total_s, cs = divmod(total_cs, 100)
    total_m, s = divmod(total_s, 60)
    h, m = divmod(total_m, 60)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def sanitize_ass_text(text: str) -> str:
    """Neutralize raw ASS override/escape characters (`\\`, `{`, `}`) before trusted wrapping."""
    return (
        re.sub(r"\s+", " ", str(text or "")).strip()
        .replace("\\", "＼")
        .replace("{", "｛")
        .replace("}", "｝")
    )


def wrap_subtitle(text: str, max_chars: int = 16) -> str:
    cleaned = sanitize_ass_text(text)
    if len(cleaned) <= max_chars:
        return cleaned
    mid = len(cleaned) // 2
    for offset in range(0, 6):
        for pos in (mid + offset, mid - offset):
            if 0 < pos < len(cleaned) and cleaned[pos] in "，。！？、；： ,.!?":
                return cleaned[: pos + 1].strip() + r"\N" + cleaned[pos + 1 :].strip()
    return cleaned[:max_chars] + r"\N" + cleaned[max_chars:]


def collect_dialogue_events(timeline: list[dict[str, Any]]) -> list[tuple[float, float, str]]:
    """Collect reel-local dialogue cues clamped strictly to each reel's rendered segment duration."""
    events: list[tuple[float, float, str]] = []
    for item in timeline:
        shot = item.get("shot") or {}
        seg_dur = float(item.get("seg_dur") or 0.0)
        offset = float(item.get("film_offset") or 0.0)
        raw_list = shot.get("dialogue") or shot.get("dialogue_subtitles")
        if not isinstance(raw_list, list) or seg_dur <= 0.05:
            continue
        for dl in raw_list:
            if not isinstance(dl, dict):
                continue
            txt = str(dl.get("text") or "").strip()
            if not txt:
                continue
            raw_start = dl.get("start_sec", dl.get("start_rel", 0.4))
            raw_end = dl.get("end_sec", dl.get("end_rel", min(seg_dur, float(raw_start or 0.0) + 2.2)))
            try:
                st_rel = float(raw_start)
                ed_rel = float(raw_end)
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(st_rel) and math.isfinite(ed_rel)):
                continue
            st_rel = max(0.0, min(seg_dur, st_rel))
            ed_rel = max(0.0, min(seg_dur, ed_rel))
            if ed_rel <= st_rel:
                continue
            if ed_rel - st_rel < 0.4:
                st_rel = max(0.0, min(ed_rel - 0.05, ed_rel - 0.4))
            events.append((offset + st_rel, offset + ed_rel, txt))
    events.sort(key=lambda x: (x[0], x[1]))
    return events


def build_dialogue_ass(
    events: list[tuple[float, float, str]],
    aspect_ratio: str,
    ass_path: Path,
    canvas_wh: tuple[int, int] | None = None,
) -> Path:
    w, h = canvas_wh or RATIO_CANVAS_MAP.get(aspect_ratio, (1920, 1080))
    is_vert = h >= w
    font_size = max(22, int(round(h * (0.028 if is_vert else 0.044))))
    margin_v = int(h * 0.11) if is_vert else max(36, int(h * 0.08))
    max_chars = 16 if is_vert else 26
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {w}\n"
        f"PlayResY: {h}\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,Noto Sans CJK SC,{font_size},&H00FFFFFF,&H0000FFFF,&H00121212,&H88000000,"
        f"1,0,0,0,100,100,1,0,1,3,1,2,40,40,{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    lines = [header]
    for st, ed, txt in events:
        if ed > st:
            lines.append(
                f"Dialogue: 0,{sec_to_ass(st)},{sec_to_ass(ed)},Default,,0,0,0,,{wrap_subtitle(txt, max_chars)}"
            )
    ass_path.parent.mkdir(parents=True, exist_ok=True)
    ass_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ass_path


def build_dub_hud_ass(
    timed_steps: list[dict[str, Any]],
    width: int,
    height: int,
    locale: str,
    ass_path: Path,
    *,
    show_hud: bool = True,
) -> Path:
    """Build bilingual (zh-CN / en-US) subtitle + tutorial step HUD ASS track for Screen Dubbing."""
    w = max(320, int(width))
    h = max(320, int(height))
    sub_font = max(20, int(round(h * 0.036)))
    hud_font = max(18, int(round(h * 0.030)))
    margin_v = max(28, int(round(h * 0.06)))
    max_chars = 24 if locale == "zh-CN" else 48

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {w}\n"
        f"PlayResY: {h}\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Sub,Noto Sans CJK SC,{sub_font},&H00FFFFFF,&H0000FFFF,&H00121212,&H90000000,"
        f"1,0,0,0,100,100,1,0,1,3,1,2,40,40,{margin_v},1\n"
        f"Style: Hud,Noto Sans CJK SC,{hud_font},&H00F8FAFC,&H0022D3EE,&H000B1220,&HA00B1220,"
        f"1,0,0,0,100,100,1,0,3,10,0,7,36,36,30,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    lines = [header]
    total = len(timed_steps)
    for idx, step in enumerate(timed_steps, 1):
        st = float(step.get("out_start", 0.0))
        ed = float(step.get("out_end", st + 1.0))
        if ed <= st:
            continue
        title = sanitize_ass_text(str(step.get("title") or ""))
        narration = str(step.get("narration") or "").strip()
        if show_hud:
            badge = f"第 {idx}/{total} 步 · {title}" if locale == "zh-CN" else f"Step {idx}/{total} · {title}"
            lines.append(f"Dialogue: 1,{sec_to_ass(st)},{sec_to_ass(ed)},Hud,,0,0,0,,{badge}")
        if narration:
            lines.append(
                f"Dialogue: 0,{sec_to_ass(st)},{sec_to_ass(ed)},Sub,,0,0,0,,{wrap_subtitle(narration, max_chars)}"
            )
    ass_path.parent.mkdir(parents=True, exist_ok=True)
    ass_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ass_path
