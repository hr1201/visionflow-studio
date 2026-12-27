from __future__ import annotations

import json
import math
import re
from typing import Any

from visionflow.cinema.spec import (
    extract_quoted_dialogue,
    has_no_dialogue_directive,
    plan_reel_durations,
    strip_inline_spoken_dialogue,
    validate_blueprint,
)
from visionflow.providers.gemini import GeminiClient
from visionflow.providers.video_api import OpenAICompatVideoProvider


def _split_script_for_reels(script: str, count: int) -> list[str]:
    clean = str(script or "").strip()
    if count <= 1:
        return [clean]
    parts = [p.strip() for p in re.split(r"(?<=[。！？.!?\n])\s*", clean) if p.strip()]
    if len(parts) < count:
        return [clean for _ in range(count)]
    chunks: list[str] = []
    step = len(parts) / count
    for i in range(count):
        s = int(round(i * step))
        e = int(round((i + 1) * step)) if i < count - 1 else len(parts)
        chunks.append(" ".join(parts[s:e]) or clean)
    return chunks


def _build_template_blueprint(
    settings: dict[str, Any],
    reel_plan: list[dict[str, Any]],
) -> dict[str, Any]:
    script = str(settings.get("script") or "").strip()
    title = str(settings.get("title") or "").strip() or (script[:24] or "Untitled Film")
    protagonist = str(settings.get("protagonist") or "").strip()
    style_bible = str(settings.get("style_bible") or "").strip()
    locale = str(settings.get("locale") or "zh-CN")
    forbid_speech = has_no_dialogue_directive(script)

    segments = _split_script_for_reels(script, len(reel_plan))
    reels: list[dict[str, Any]] = []
    for item, seg in zip(reel_plan, segments):
        reel_no = int(item["reel"])
        dur = int(item["duration_sec"])
        dialogue = [] if forbid_speech else extract_quoted_dialogue(seg, dur)
        visual_action = strip_inline_spoken_dialogue(seg) or seg
        if locale == "zh-CN":
            subject = protagonist or "核心主角，面部神态与服装细节前后一致"
            env = style_bible or "具象真实电影实景空间，纵深层次清晰"
            camera = (
                "35mm 电影定焦镜头，稳健斯坦尼康跟拍与自然焦点过渡"
                if reel_no == 1
                else "无缝衔接上一幕运动轨迹，缓推近景推进情绪张力"
            )
            lighting = "自然高反差电影布光，轮廓光与环境反光细腻"
            sound = (
                "真实空间环境底噪与细微物理拟音，人物对白自然清晰"
                if dialogue
                else "纯净环境音与沉浸式物理拟音，无旁白干扰"
            )
        else:
            subject = protagonist or "Primary protagonist with consistent facial identity and wardrobe"
            env = style_bible or "Grounded cinematic physical environment with rich foreground-to-background depth"
            camera = (
                "35mm cinema prime lens, fluid Steadicam tracking shot with motivated focus pull"
                if reel_no == 1
                else "Seamless continuous motion extension with slow motivated push-in"
            )
            lighting = "Naturalistic cinema contrast lighting with soft rim highlights and atmospheric bounce"
            sound = (
                "Spatial room tone, crisp physical foley, and natural lip-synced dialogue"
                if dialogue
                else "Immersive ambient soundscape and crisp physical foley without voiceover"
            )

        reels.append(
            {
                "reel": reel_no,
                "duration_sec": dur,
                "subject": subject,
                "environment": env,
                "action": visual_action,
                "camera": camera,
                "lighting": lighting,
                "sound": sound,
                "dialogue": dialogue,
            }
        )

    return {
        "title": title[:120],
        "synopsis": strip_inline_spoken_dialogue(script)[:400] or title,
        "reels": reels,
    }


def _req_text(val: Any, *, default: str = "", max_len: int = 4000) -> str:
    """P1-R6-03: Accept ONLY actual strings; NEVER stringify structured dicts/lists into public blueprints."""
    if not isinstance(val, str):
        return default
    s = val.strip()
    return s[:max_len] if s else default


def _parse_finite_num(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    fv = float(val)
    return fv if math.isfinite(fv) else None


def _normalize_ai_blueprint(
    raw: dict[str, Any],
    settings: dict[str, Any],
    reel_plan: list[dict[str, Any]],
) -> dict[str, Any]:
    raw_reels = raw.get("reels")
    if not isinstance(raw_reels, list) or len(raw_reels) != len(reel_plan):
        raise ValueError("AI blueprint reel count did not match reel_plan.")

    forbid_speech = has_no_dialogue_directive(_req_text(settings.get("script"), default="", max_len=20000))
    fallback_title = _req_text(settings.get("title"), default="Untitled Film", max_len=120)
    title = _req_text(raw.get("title"), default=fallback_title, max_len=120)
    synopsis = _req_text(raw.get("synopsis"), default="", max_len=4000)
    reels: list[dict[str, Any]] = []
    for idx, (rr, planned) in enumerate(zip(raw_reels, reel_plan), 1):
        if not isinstance(rr, dict):
            raise ValueError(f"Reel {idx} is not an object.")
        dur = int(planned["duration_sec"])
        dialogue_out: list[dict[str, Any]] = []
        if not forbid_speech and isinstance(rr.get("dialogue"), list):
            for dl in rr["dialogue"]:
                if not isinstance(dl, dict):
                    continue
                txt = _req_text(dl.get("text"), default="", max_len=300)
                if not txt:
                    continue
                st_in = _parse_finite_num(dl.get("start_sec", 0.5))
                ed_in = _parse_finite_num(dl.get("end_sec", (st_in + 2.0) if st_in is not None else 2.5))
                if st_in is None or ed_in is None:
                    continue
                st = round(max(0.0, min(float(dur) - 0.1, st_in)), 2)
                ed = round(max(st + 0.1, min(float(dur), ed_in)), 2)
                if ed > st and ed <= dur:
                    dialogue_out.append(
                        {
                            "start_sec": st,
                            "end_sec": ed,
                            "speaker": _req_text(dl.get("speaker"), default="", max_len=80),
                            "text": txt,
                        }
                    )
        reels.append(
            {
                "reel": idx,
                "duration_sec": dur,
                "subject": _req_text(rr.get("subject"), default="", max_len=4000),
                "environment": _req_text(rr.get("environment"), default="", max_len=4000),
                "action": _req_text(rr.get("action"), default="", max_len=4000),
                "camera": _req_text(rr.get("camera"), default="", max_len=4000),
                "lighting": _req_text(rr.get("lighting"), default="", max_len=4000),
                "sound": _req_text(rr.get("sound"), default="", max_len=4000),
                "dialogue": dialogue_out,
            }
        )

    bp = {"title": title, "synopsis": synopsis, "reels": reels}
    validate_blueprint(bp, settings, reel_plan)
    return bp


def _build_planner_prompt(
    settings: dict[str, Any],
    reel_plan: list[dict[str, Any]],
    *,
    is_sequel: bool = False,
    parent_summary: str = "",
) -> str:
    locale = settings.get("locale", "zh-CN")
    lang_hint = "Simplified Chinese" if locale == "zh-CN" else "English"
    plan_json = json.dumps(reel_plan, ensure_ascii=False)
    sequel_ctx = f"\nSequel continuation context from parent film: {parent_summary}\n" if is_sequel and parent_summary else ""
    return (
        "You are an award-winning Cinema Film Director designing a structured 6-layer storyboard blueprint.\n"
        f"Respond ONLY with a single valid JSON object written primarily in {lang_hint}.\n"
        f"Locked reel_plan (MUST match exact reel numbers and duration_sec): {plan_json}\n"
        f"Title hint: {settings.get('title') or ''}\n"
        f"Aspect ratio: {settings.get('aspect_ratio')}\n"
        f"Director preset: {settings.get('director_preset') or 'auto'}\n"
        f"Style bible: {settings.get('style_bible') or ''}\n"
        f"Protagonist: {settings.get('protagonist') or ''}\n"
        f"{sequel_ctx}"
        f"Story / Script:\n{settings.get('script') or ''}\n\n"
        "Required JSON schema:\n"
        '{"title": "...", "synopsis": "...", "reels": ['
        '{"reel": 1, "duration_sec": 12, "subject": "...", "environment": "...", '
        '"action": "...", "camera": "...", "lighting": "...", "sound": "...", '
        '"dialogue": [{"start_sec": 1.2, "end_sec": 3.8, "speaker": "...", "text": "..."}]}]}\n'
        "Rules:\n"
        "1. Every dialogue item must satisfy 0 <= start_sec < end_sec <= duration_sec.\n"
        "2. Do NOT duplicate spoken lines inside action/subject/environment; put spoken lines ONLY inside dialogue[].\n"
        "3. If the script asks for no dialogue, return dialogue: [].\n"
    )


def generate_cinema_blueprint(
    settings: dict[str, Any],
    gemini: GeminiClient | None,
    video_provider: OpenAICompatVideoProvider | None,
    *,
    is_sequel: bool = False,
    parent_summary: str = "",
    reel_plan_override: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], str, bool, str | None]:
    """Generate 6-layer Blueprint via Gemini -> OpenAI-compatible LLM -> Template fallback."""
    reel_plan = reel_plan_override or plan_reel_durations(
        int(settings["duration_sec"]),
        cinema_mode=str(settings.get("cinema_mode") or "native_extend"),
    )
    prompt = _build_planner_prompt(settings, reel_plan, is_sequel=is_sequel, parent_summary=parent_summary)

    # 1. Primary writer: Gemini
    if gemini is not None:
        try:
            raw, _used_model = gemini.call_json(
                contents=[{"role": "user", "parts": [{"text": prompt}]}],
                temperature=0.45,
                max_output_tokens=4096,
            )
            bp = _normalize_ai_blueprint(raw, settings, reel_plan)
            return bp, "gemini", False, None
        except Exception:
            pass

    # 2. Secondary writer: OpenAI-compatible LLM
    if video_provider is not None:
        try:
            raw, _used_model = video_provider.chat_json(
                messages=[
                    {"role": "system", "content": "Output valid JSON only."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.45,
                max_tokens=4096,
            )
            bp = _normalize_ai_blueprint(raw, settings, reel_plan)
            return bp, "openai", True, "Primary Gemini writer unavailable; fell back to OpenAI-compatible LLM."
        except Exception:
            pass

    # 3. Deterministic 6-layer template fallback
    bp = _build_template_blueprint(settings, reel_plan)
    validate_blueprint(bp, settings, reel_plan)
    return bp, "template", True, "AI writers unavailable; generated deterministic 6-layer director template."
