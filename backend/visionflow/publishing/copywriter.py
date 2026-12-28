from __future__ import annotations

import json
import re
from typing import Any

from visionflow.providers.gemini import GeminiClient
from visionflow.providers.video_api import OpenAICompatVideoProvider

_URL_RE = re.compile(r"https?://[^\s'\"<>}\]]+", re.IGNORECASE)
_PATH_RE = re.compile(r"(?:[A-Za-z]:\\|/(?:var|opt|etc|home|Users|tmp)/)[^\s'\"<>}\]]+")
_PEM_RE = re.compile(r"-----BEGIN [A-Z0-9 _-]+-----.*?(?:-----END [A-Z0-9 _-]+-----|$)", re.DOTALL)
_AUTH_HDR_RE = re.compile(r"\b(?:Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{6,}", re.IGNORECASE)
_COOKIE_HDR_RE = re.compile(r"(?:['\"])?\bcookie(?:['\"])?\s*[:=]\s*[^\r\n]+", re.IGNORECASE)

_SENSITIVE_KEY_ALT = (
    r"[A-Za-z0-9_.-]*(?:"
    r"api[_-]?keys?|access[_-]?tokens?|refresh[_-]?tokens?|client[_-]?secrets?|"
    r"secret[_-]?keys?|private[_-]?keys?|passphrases?|secrets?|passwords?|passwds?|pwd|"
    r"tokens?|cookies?|credentials?|auth(?:[_-]?[A-Za-z0-9_-]*)?|bearer|jwt|oauth|"
    r"tickets?|grants?|nonces?|signatures?|certs?|certificates?|"
    r"sessions?|sessionid(?:_ss)?|csrf[_-]?[A-Za-z0-9_-]*|sid(?:_[A-Za-z0-9_-]+)?|"
    r"uid_tt(?:_ss)?|odin_tt|passport_[A-Za-z0-9_-]+|ttwid|msToken|"
    r"storage_state|localStorage|sessionStorage"
    r")|VF_[A-Z0-9_]+"
)
_SENSITIVE_KEY_EXACT_RE = re.compile(r"^(?:" + _SENSITIVE_KEY_ALT + r")$", re.IGNORECASE)
_COOKIE_OBJECT_HINT_KEYS: frozenset[str] = frozenset(
    {
        "domain",
        "path",
        "url",
        "origin",
        "httponly",
        "secure",
        "samesite",
        "sameparty",
        "expirationdate",
        "expires",
        "partitionkey",
        "hostonly",
        "storeid",
        "session",
        "priority",
        "sourceport",
        "sourcescheme",
    }
)
_JSON_DECODER = json.JSONDecoder()

# Fallback structured JSON/dict cookie or secret entries for truncated/malformed JSON
# (also allows single-level nested braces such as "partitionKey":{}!)
_INTERVENING = r"(?:[^{}]|\{[^{}]*\}){0,1500}?"
_STRUCTURED_KV_FWD_RE = re.compile(
    r"\{?" + _INTERVENING + r"(?:['\"])?(?:name|key)(?:['\"])?\s*[:=]\s*(?:\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'|[^\s,'\"}\]]+)"
    + _INTERVENING + r"(?:['\"])?value(?:['\"])?\s*[:=]\s*(?:\"(?:[^\"\\]|\\.)*(?:\"|$)|'(?:[^'\\]|\\.)*(?:'|$)|[^\s,'\"}\]]+)(?:[^{}]|\{[^{}]*\}){0,400}?\}?",
    re.IGNORECASE,
)
_STRUCTURED_KV_REV_RE = re.compile(
    r"\{?" + _INTERVENING + r"(?:['\"])?value(?:['\"])?\s*[:=]\s*(?:\"(?:[^\"\\]|\\.)*(?:\"|$)|'(?:[^'\\]|\\.)*(?:'|$)|[^\s,'\"}\]]+)"
    + _INTERVENING + r"(?:['\"])?(?:name|key)(?:['\"])?\s*[:=]\s*(?:\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'|[^\s,'\"}\]]+)(?:[^{}]|\{[^{}]*\}){0,400}?\}?",
    re.IGNORECASE,
)

# Quoted secret assignments (handles multi-word passphrases and truncated trailing quotes!)
_QUOTED_SECRET_ASSIGN_RE = re.compile(
    r"(?:['\"])?\b(?:" + _SENSITIVE_KEY_ALT + r")(?:['\"])?\s*[:=]\s*(?:\"(?:[^\"\\]|\\.)*(?:\"|$)|'(?:[^'\\]|\\.)*(?:'|$))",
    re.IGNORECASE,
)

# Unquoted secret assignments (env vars, query-like pairs, key=value)
_UNQUOTED_SECRET_ASSIGN_RE = re.compile(
    r"(?:['\"])?\b(?:" + _SENSITIVE_KEY_ALT + r")(?:['\"])?\s*[:=]\s*[^\s'\",;}\]]{3,}",
    re.IGNORECASE,
)

_KEY_PREFIX_RE = re.compile(
    r"\b(?:AIza[0-9A-Za-z_-]{10,}|AQ\.[0-9A-Za-z._-]{10,}|sk-[0-9A-Za-z_-]{10,}|"
    r"gh[pousr]_[0-9A-Za-z_]{10,}|vf_[0-9a-fA-F]{12,}|AKIA[0-9A-Z]{16})\b"
)
_WS_RE = re.compile(r"\s+")


def _redact_json_node(root: Any) -> tuple[Any, bool]:
    """P0 #3: Iterative (ZERO depth-cap fail-open!) redaction of ALL structured name/key-value objects,
    cookie objects, sensitive containers, sensitive keys, and embedded JSON strings."""
    root_box: list[Any] = [root]
    changed = False
    # Each stack item: (parent_container, key_or_index, value, string_decode_budget)
    stack: list[tuple[Any, Any, Any, int]] = [(root_box, 0, root, 4)]
    while stack:
        parent, slot, node, str_budget = stack.pop()
        if isinstance(node, str):
            if str_budget > 0 and ("{" in node or "[" in node):
                red_s = _redact_embedded_json(node, str_budget=str_budget - 1)
                if red_s != node:
                    parent[slot] = red_s
                    changed = True
        elif isinstance(node, list):
            new_list = list(node)
            parent[slot] = new_list
            for idx in range(len(new_list) - 1, -1, -1):
                stack.append((new_list, idx, new_list[idx], str_budget))
        elif isinstance(node, dict):
            lower_keys = {str(k).strip().lower() for k in node.keys()}
            if ("name" in lower_keys or "key" in lower_keys) and "value" in lower_keys:
                parent[slot] = "[REDACTED]"
                changed = True
                continue
            if "value" in lower_keys and bool(lower_keys & _COOKIE_OBJECT_HINT_KEYS):
                parent[slot] = "[REDACTED]"
                changed = True
                continue
            is_sensitive_named = False
            for k, v in node.items():
                if isinstance(k, str) and k.strip().lower() in ("name", "key") and isinstance(v, str):
                    if _SENSITIVE_KEY_EXACT_RE.match(v.strip()):
                        is_sensitive_named = True
                        break
            if is_sensitive_named:
                parent[slot] = "[REDACTED]"
                changed = True
                continue
            new_dict: dict[Any, Any] = {}
            parent[slot] = new_dict
            for k, v in node.items():
                k_str = str(k).strip()
                if _SENSITIVE_KEY_EXACT_RE.match(k_str):
                    new_dict[k] = "[REDACTED]"
                    changed = True
                else:
                    new_dict[k] = v
                    stack.append((new_dict, k, v, str_budget))
    return root_box[0], changed


def _redact_embedded_json(text: str, *, str_budget: int = 4) -> str:
    """Scan text for arbitrary embedded JSON objects/arrays and iteratively redact credentials (no depth cap!)."""
    if not text or ("{" not in text and "[" not in text):
        return text
    out: list[str] = []
    idx = 0
    n = len(text)
    while idx < n:
        ch = text[idx]
        if ch in ("{", "["):
            try:
                parsed, end_idx = _JSON_DECODER.raw_decode(text, idx)
            except Exception:
                out.append(ch)
                idx += 1
                continue
            redacted, changed = _redact_json_node(parsed)
            if changed:
                out.append(json.dumps(redacted, ensure_ascii=False, separators=(",", ":")))
            else:
                out.append(text[idx:end_idx])
            idx = end_idx
        else:
            out.append(ch)
            idx += 1
    return "".join(out)


def normalize_hashtags(raw: Any) -> list[str]:
    """Strip leading '#' and whitespace, deduplicate case-insensitively, clamp to <=5 tags of 1..20 chars."""
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            continue
        cleaned = _WS_RE.sub("", item.strip().lstrip("#")).strip("#")
        if not cleaned:
            continue
        cleaned = cleaned[:20]
        key = cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(cleaned)
        if len(out) >= 5:
            break
    return out


def _sanitize_context(text: str, max_len: int = 2000) -> str:
    # P0 #3 & P0 #4: Recursively redact embedded JSON objects/arrays FIRST, then fallback regexes, BEFORE stripping URLs/paths!
    cleaned = _PEM_RE.sub("[REDACTED]", text or "")
    cleaned = _redact_embedded_json(cleaned)
    cleaned = _STRUCTURED_KV_FWD_RE.sub("[REDACTED]", cleaned)
    cleaned = _STRUCTURED_KV_REV_RE.sub("[REDACTED]", cleaned)
    cleaned = _COOKIE_HDR_RE.sub("[REDACTED]", cleaned)
    cleaned = _AUTH_HDR_RE.sub("[REDACTED]", cleaned)
    cleaned = _QUOTED_SECRET_ASSIGN_RE.sub("[REDACTED]", cleaned)
    cleaned = _UNQUOTED_SECRET_ASSIGN_RE.sub("[REDACTED]", cleaned)
    cleaned = _KEY_PREFIX_RE.sub("[REDACTED]", cleaned)
    cleaned = _URL_RE.sub("", cleaned)
    cleaned = _PATH_RE.sub("", cleaned)
    cleaned = _WS_RE.sub(" ", cleaned).strip()
    return cleaned[:max_len]


def _extract_job_synopsis(job_row: dict[str, Any]) -> str:
    parts: list[str] = []
    # Sanitize EVERY raw field BEFORE slicing/truncating so multi-line secrets/PEM blocks are never cut in half!
    title = _sanitize_context(str(job_row.get("title") or ""), max_len=200)
    if title:
        parts.append(f"Title: {title}")
    spec = job_row.get("spec") if isinstance(job_row.get("spec"), dict) else {}
    settings = spec.get("settings") if isinstance(spec.get("settings"), dict) else {}
    raw_script = str(settings.get("script") or spec.get("script") or "")
    script = _sanitize_context(raw_script, max_len=800)
    if script:
        parts.append(f"Script: {script}")
    bp = spec.get("approved_blueprint") or spec.get("blueprint")
    if isinstance(bp, dict):
        synopsis = _sanitize_context(str(bp.get("synopsis") or ""), max_len=500)
        if synopsis:
            parts.append(f"Synopsis: {synopsis}")
    dub = job_row.get("dub_plan") if isinstance(job_row.get("dub_plan"), dict) else {}
    steps = dub.get("steps")
    if isinstance(steps, list) and steps:
        raw_narr = " ".join(str(s.get("narration") or "") for s in steps[:8] if isinstance(s, dict))
        narr = _sanitize_context(raw_narr, max_len=800)
        if narr:
            parts.append(f"Narration: {narr}")
    dur = job_row.get("actual_duration")
    if dur:
        parts.append(f"Duration: {float(dur):.0f}s")
    return _sanitize_context("\n".join(parts), max_len=2000)


def _clamp_copy(raw: dict[str, Any], fallback_title: str) -> tuple[str, str, list[str]]:
    title = _WS_RE.sub(" ", str(raw.get("title") or "").strip())[:30].strip()
    if not title:
        title = _WS_RE.sub(" ", fallback_title.strip())[:30].strip() or "AI 创意短片"
    desc = _WS_RE.sub(" ", str(raw.get("description") or "").strip())[:300].strip()
    tags = normalize_hashtags(raw.get("hashtags"))
    if not tags:
        tags = ["AI视频", "原创短片", "视觉创作"]
    return title, desc, tags


def _template_copy(job_row: dict[str, Any]) -> dict[str, Any]:
    raw_title = _sanitize_context(str(job_row.get("title") or "AI 创意短片"), max_len=120)
    title = _WS_RE.sub(" ", raw_title)[:30].strip() or "AI 创意短片"
    is_dub = str(job_row.get("operation") or "") == "screen_dub"
    dur = job_row.get("actual_duration")
    dur_str = f"{int(round(float(dur)))}秒" if dur else ""
    if is_dub:
        desc = f"{title}，{dur_str}实操演示与清晰解说，欢迎收藏备用。".strip("，")[:300]
        tags = ["效率工具", "教程分享", "实用技巧", "AI创作"]
    else:
        desc = f"{title}，{dur_str}沉浸式电影感短片，建议开声全屏观看。".strip("，")[:300]
        tags = ["AI电影", "治愈短片", "视觉美学", "原创视频"]
    return {
        "title": title,
        "description": desc,
        "hashtags": tags,
        "writer_used": "template",
    }


def draft_douyin_copy(
    job_row: dict[str, Any],
    gemini: GeminiClient,
    video_provider: OpenAICompatVideoProvider,
) -> dict[str, Any]:
    """Generate editable Douyin title, description, and 3-5 hashtags via Gemini -> OpenAI -> Template cascade."""
    fallback_title = _sanitize_context(str(job_row.get("title") or "AI 创意短片"), max_len=120) or "AI 创意短片"
    synopsis = _extract_job_synopsis(job_row)
    system_prompt = (
        "You are a Douyin short-video editor. Output strict JSON only with keys: "
        '"title" (Simplified Chinese, catchy and truthful, <= 30 characters), '
        '"description" (Simplified Chinese engaging summary, <= 120 characters, no hashtags inside description), '
        '"hashtags" (array of 3 to 5 concise Chinese topic tags without leading #, each <= 12 characters).'
    )
    user_prompt = f"Draft Douyin publish metadata for this completed video:\n{synopsis}"

    # 1. Try Gemini
    try:
        parsed, _model = gemini.generate_json(
            [{"role": "user", "parts": [{"text": user_prompt}]}],
            system_instruction=system_prompt,
            temperature=0.6,
            timeout=35,
        )
        if isinstance(parsed, dict) and (parsed.get("title") or parsed.get("description")):
            title, desc, tags = _clamp_copy(parsed, fallback_title)
            return {"title": title, "description": desc, "hashtags": tags, "writer_used": "gemini"}
    except Exception:
        pass

    # 2. Try OpenAI-compatible fallback LLM
    try:
        parsed_llm, _model = video_provider.chat_json(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.6,
            max_tokens=512,
            timeout=35,
        )
        if isinstance(parsed_llm, dict) and (parsed_llm.get("title") or parsed_llm.get("description")):
            title, desc, tags = _clamp_copy(parsed_llm, fallback_title)
            return {"title": title, "description": desc, "hashtags": tags, "writer_used": "openai"}
    except Exception:
        pass

    # 3. Deterministic template fallback
    return _template_copy(job_row)
