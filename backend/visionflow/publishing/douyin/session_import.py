from __future__ import annotations

import json
import math
from typing import Any
from urllib.parse import urlparse

from visionflow.errors import ApiError
from visionflow.publishing.models import safe_publish_error_text

MAX_IMPORT_BYTES = 512 * 1024  # 512 KiB
MAX_COOKIES = 256
_ALLOWED_ROOT_DOMAINS = ("douyin.com",)
_DEFAULT_CREATOR_HOST = "creator.douyin.com"

# Cookies intentionally readable by Douyin Creator Center web JS (CSRF / anti-replay tokens).
# All other header-imported cookies (especially sessionid/sid_tt/uid_tt/sid_guard/passport_auth_status)
# MUST default to httpOnly=True and host-restricted creator.douyin.com scope so they are never exposed
# to page scripts or unrelated subdomains!
_JS_READABLE_COOKIE_NAMES: frozenset[str] = frozenset(
    {
        "passport_csrf_token",
        "passport_csrf_token_default",
        "csrf_session_id",
        "s_v_web_id",
        "ttwid",
        "msToken",
        "__ac_nonce",
        "__ac_signature",
    }
)


def _invalid_session() -> ApiError:
    return ApiError(
        422,
        "INVALID_SESSION_DATA",
        safe_publish_error_text("INVALID_SESSION_DATA") or "Invalid Douyin session or cookie data.",
    )


def _is_allowed_domain(domain: str) -> bool:
    clean = str(domain or "").strip().lower().lstrip(".")
    if not clean or any(ch in clean for ch in (" ", "\t", "\r", "\n", "/", "\\")):
        return False
    return any(clean == root or clean.endswith("." + root) for root in _ALLOWED_ROOT_DOMAINS)


def _normalize_same_site(raw: Any) -> str:
    val = str(raw or "").strip().lower()
    if val in ("none", "no_restriction"):
        return "None"
    if val == "strict":
        return "Strict"
    return "Lax"


def _normalize_expires(item: dict[str, Any]) -> float | int:
    raw = item.get("expires")
    if raw is None:
        raw = item.get("expirationDate")
    if isinstance(raw, bool) or raw is None:
        return -1
    try:
        num = float(raw)
    except (TypeError, ValueError):
        return -1
    if not math.isfinite(num) or num <= 0:
        return -1
    return num


def _clean_cookie_item(item: dict[str, Any]) -> dict[str, Any] | None:
    name = str(item.get("name") or "").strip()
    value = str(item.get("value") if item.get("value") is not None else "")
    if not name or any(ch in name for ch in ("\r", "\n", ";", "=")):
        return None
    if any(ch in value for ch in ("\r", "\n")):
        return None
    domain = str(item.get("domain") or "").strip()
    if not domain:
        raw_url = str(item.get("url") or "").strip()
        if raw_url:
            domain = urlparse(raw_url).netloc
    if not domain:
        domain = _DEFAULT_CREATOR_HOST
    if not _is_allowed_domain(domain):
        return None
    path = str(item.get("path") or "/").strip() or "/"
    if not path.startswith("/"):
        path = "/"
    same_site = _normalize_same_site(item.get("sameSite") if "sameSite" in item else item.get("same_site"))
    # Douyin Creator Center is HTTPS-only: ALWAYS enforce secure=True on imported cookies!
    secure = True
    # NEVER allow JSON imports to downgrade auth cookies to httpOnly=False!
    if name not in _JS_READABLE_COOKIE_NAMES:
        http_only = True
    elif "httpOnly" in item:
        http_only = bool(item["httpOnly"])
    elif "http_only" in item:
        http_only = bool(item["http_only"])
    else:
        http_only = False
    return {
        "name": name,
        "value": value,
        "domain": domain,
        "path": path,
        "expires": _normalize_expires(item),
        "httpOnly": http_only,
        "secure": secure,
        "sameSite": same_site,
    }


def _clean_origins(raw_origins: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_origins, list):
        return []
    out: list[dict[str, Any]] = []
    for entry in raw_origins[:16]:
        if not isinstance(entry, dict):
            continue
        origin = str(entry.get("origin") or "").strip()
        parsed = urlparse(origin)
        if parsed.scheme.lower() != "https" or not _is_allowed_domain(parsed.netloc):
            continue
        ls_raw = entry.get("localStorage")
        ls_clean: list[dict[str, str]] = []
        if isinstance(ls_raw, list):
            for kv in ls_raw[:200]:
                if not isinstance(kv, dict):
                    continue
                k = str(kv.get("name") or "").strip()
                v = str(kv.get("value") if kv.get("value") is not None else "")
                if k:
                    ls_clean.append({"name": k, "value": v})
        out.append({"origin": f"https://{parsed.netloc}", "localStorage": ls_clean})
    return out


def _parse_cookie_header(raw: str) -> list[dict[str, Any]]:
    text = raw.strip()
    if text.lower().startswith("cookie:"):
        text = text.split(":", 1)[1].strip()
    if not text:
        return []
    seen: dict[str, dict[str, Any]] = {}
    for segment in text.split(";"):
        part = segment.strip()
        if not part or "=" not in part:
            continue
        name, value = part.split("=", 1)
        name = name.strip()
        value = value.strip()
        if not name or any(ch in name for ch in ("\r", "\n", " ", "\t")):
            continue
        if any(ch in value for ch in ("\r", "\n")):
            continue
        if name.startswith("__Host-"):
            continue
        seen[name] = {
            "name": name,
            "value": value,
            "domain": _DEFAULT_CREATOR_HOST,
            "path": "/",
            "expires": -1,
            "httpOnly": name not in _JS_READABLE_COOKIE_NAMES,
            "secure": True,
            "sameSite": "Lax",
        }
        if len(seen) >= MAX_COOKIES:
            break
    return list(seen.values())


def parse_imported_douyin_session(raw_session: str) -> dict[str, Any]:
    """Parse Playwright storage_state JSON, Cookie-Editor JSON array, or raw Cookie header into storage_state."""
    if not isinstance(raw_session, str):
        raise _invalid_session()
    raw_bytes = raw_session.encode("utf-8", errors="ignore")
    if not raw_bytes or len(raw_bytes) > MAX_IMPORT_BYTES:
        raise _invalid_session()
    text = raw_session.strip()
    if not text:
        raise _invalid_session()

    cookies: list[dict[str, Any]] = []
    origins: list[dict[str, Any]] = []

    if text.startswith("{") or text.startswith("["):
        try:
            parsed = json.loads(text)
        except Exception as exc:
            raise _invalid_session() from exc
        if isinstance(parsed, list):
            raw_list = parsed
        elif isinstance(parsed, dict) and isinstance(parsed.get("cookies"), list):
            raw_list = parsed["cookies"]
            origins = _clean_origins(parsed.get("origins"))
        else:
            raise _invalid_session()
        for item in raw_list[:MAX_COOKIES]:
            if isinstance(item, dict):
                cleaned = _clean_cookie_item(item)
                if cleaned is not None:
                    cookies.append(cleaned)
    else:
        cookies = _parse_cookie_header(text)

    if not cookies:
        raise _invalid_session()

    return {"cookies": cookies, "origins": origins}
