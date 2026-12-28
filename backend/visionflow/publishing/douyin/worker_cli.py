from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

PROTOCOL_VERSION = 1
MAX_IPC_LINE_BYTES = 16 * 1024  # 16 KiB (matches parent adapter bound!)
CREATOR_ORIGIN = "https://creator.douyin.com"
CREATOR_HOME_URL = "https://creator.douyin.com/creator-micro/home"
CREATOR_UPLOAD_URL = "https://creator.douyin.com/creator-micro/content/upload"
CREATOR_LOGIN_URL = "https://creator.douyin.com/"
TZ_SHANGHAI = timezone(timedelta(hours=8))

_seq_lock = threading.Lock()
_seq_counter = 0
_active_browser_close: list[Any] = []
_SAFE_DIAG_RE = re.compile(r"^[a-z_]+=[a-z0-9_]+(?: [a-z_]+=[a-z0-9_]+){0,8}$")


def _emit(payload: dict[str, Any]) -> None:
    global _seq_counter
    with _seq_lock:
        _seq_counter += 1
        out = {"v": PROTOCOL_VERSION, "seq": _seq_counter, **payload}
    sys.stdout.write(json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _close_all_browsers_best_effort() -> None:
    for closer in list(_active_browser_close):
        try:
            closer()
        except Exception:
            pass


def _terminate_self_process_tree() -> None:
    """P1 #1 & #6: Independently terminate worker AND all Chromium/Playwright descendants on parent death
    (ONLY signals process group on POSIX when this worker is its own group leader so a caller's pgrp is NEVER killed!)."""
    _close_all_browsers_best_effort()
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(os.getpid()), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
        except Exception:
            pass
    else:
        try:
            if os.getpgrp() == os.getpid():
                os.killpg(os.getpgrp(), signal.SIGKILL)
        except Exception:
            pass
    os._exit(137)


def _install_linux_pdeathsig() -> None:
    """P1 #6: Locked Linux kernel PR_SET_PDEATHSIG = SIGKILL containment if parent dies abruptly."""
    if not sys.platform.startswith("linux"):
        return
    try:
        libc = ctypes.CDLL("libc.so.6")
        PR_SET_PDEATHSIG = 1
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
    except Exception:
        pass


def _start_stdin_reader() -> queue.Queue[dict[str, Any] | None]:
    """Single stdin reader thread with locked 16 KiB IPC line bound; kills whole child tree on parent pipe EOF."""
    cmd_q: queue.Queue[dict[str, Any] | None] = queue.Queue()

    def _loop() -> None:
        buf = sys.stdin.buffer
        try:
            while True:
                raw_line = buf.readline(MAX_IPC_LINE_BYTES + 1)
                if not raw_line:
                    _terminate_self_process_tree()
                if len(raw_line) > MAX_IPC_LINE_BYTES or (
                    len(raw_line) == MAX_IPC_LINE_BYTES and not raw_line.endswith(b"\n")
                ):
                    cmd_q.put({"v": PROTOCOL_VERSION, "cmd": "abort", "_oversized": True})
                    # Drain remainder until newline or EOF to avoid misparsing trailing tail
                    while raw_line and not raw_line.endswith(b"\n"):
                        raw_line = buf.readline(MAX_IPC_LINE_BYTES + 1)
                    if not raw_line:
                        _terminate_self_process_tree()
                    continue
                try:
                    obj = json.loads(raw_line.decode("utf-8"))
                    if isinstance(obj, dict):
                        cmd_q.put(obj)
                    else:
                        cmd_q.put({"v": PROTOCOL_VERSION, "cmd": "abort"})
                except Exception:
                    cmd_q.put({"v": PROTOCOL_VERSION, "cmd": "abort"})
        except Exception:
            _terminate_self_process_tree()

    t = threading.Thread(target=_loop, daemon=True, name="vf-stdin-watchdog")
    t.start()
    return cmd_q


def validate_submit_authorization_reply(reply: Any) -> tuple[bool, float | None]:
    """P1 #4 & #5: Strictly validate parent submit_authorized command schema (protocol version int==1,
    exact cmd=='submit_authorized'; if deadline_epoch key is present it MUST be a finite positive int/float,
    NEVER null/None/bool/str/NaN!)."""
    if not isinstance(reply, dict):
        return False, None
    ver = reply.get("v")
    if isinstance(ver, bool) or not isinstance(ver, int) or ver != PROTOCOL_VERSION:
        return False, None
    if reply.get("cmd") != "submit_authorized":
        return False, None
    if "deadline_epoch" in reply:
        dl = reply["deadline_epoch"]
        if dl is None or isinstance(dl, bool) or not isinstance(dl, (int, float)):
            return False, None
        dl_f = float(dl)
        if not math.isfinite(dl_f) or dl_f <= 0:
            return False, None
        return True, dl_f
    return True, None


def _verify_file_sha256_in_place(src_path: Path, expected_sha256: str) -> bool:
    """P1 #6: Verify SHA-256 of manager's private 0600 staged/packaged video in place (zero duplicate disk allocation!)."""
    exp = str(expected_sha256 or "").strip().lower()
    if len(exp) != 64 or not src_path.is_file():
        return False
    h = hashlib.sha256()
    try:
        with src_path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(256 * 1024), b""):
                h.update(chunk)
    except Exception:
        return False
    return h.hexdigest().lower() == exp


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    fd = os.open(str(tmp), flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    if os.name != "nt":
        os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    if os.name != "nt":
        os.chmod(path, 0o600)


def _save_screenshot(page: Any, dest_str: str | None) -> bool:
    if not dest_str:
        return False
    tmp: Path | None = None
    try:
        dest = Path(dest_str)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.parent / f".{dest.name}.{os.getpid()}.tmp.png"
        page.screenshot(path=str(tmp), type="png", full_page=False)
        if os.name != "nt":
            os.chmod(tmp, 0o600)
        os.replace(tmp, dest)
        return dest.is_file() and dest.stat().st_size > 8
    except Exception:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
        return False


def is_trusted_creator_origin(url: str) -> bool:
    """Strictly verify URL belongs to https://creator.douyin.com."""
    parsed = urlparse(str(url or "").strip())
    return parsed.scheme.lower() == "https" and parsed.netloc.lower() == "creator.douyin.com"


def _classify_diag_route(url: str) -> str:
    """Map arbitrary URL into a closed non-secret route enum for safe diagnostics."""
    parsed = urlparse(str(url or "").strip())
    host = parsed.netloc.lower()
    path = (parsed.path or "").lower()
    if host != "creator.douyin.com":
        return "other"
    if path in ("", "/"):
        return "root"
    if "passport" in path or "login" in path:
        return "passport"
    if path.startswith("/creator-micro/home"):
        return "creator_home"
    if path.startswith("/creator-micro/content/upload"):
        return "creator_upload"
    if path.startswith("/creator-micro/content/draft"):
        return "creator_draft"
    if path.startswith("/creator-micro/content/manage"):
        return "creator_manage"
    if path.startswith("/creator-micro/"):
        return "creator_other"
    return "other"


def _diag(msg: str) -> None:
    """Emit strictly validated non-secret diagnostic enum breadcrumb to stderr."""
    clean = " ".join(str(msg or "").splitlines()).strip().lower()
    if clean and _SAFE_DIAG_RE.match(clean):
        try:
            sys.stderr.write(f"[VF_SAFE_DIAG] {clean}\n")
            sys.stderr.flush()
        except Exception:
            pass


_VERIFY_MODAL_TEXT_PHRASES: tuple[str, ...] = (
    "安全验证",
    "身份验证",
    "短信验证",
    "获取验证码",
    "请完成下列验证",
)
_LOGIN_VERIFY_MODAL_TEXT_PHRASES: tuple[str, ...] = (
    "安全验证",
    "身份验证",
    "短信验证",
    "请完成下列验证",
    "验证手机号",
    "为保障账号安全",
    "接收短信验证码",
)


def _detect_scoped_verification_overlay(page: Any, *, phrases: tuple[str, ...]) -> bool:
    """P1 #4: Detect SMS verification, slider CAPTCHA, or risk modals strictly inside verification/CAPTCHA/modal
    containers (NEVER matching user-entered text inside editable title/description fields!). NEVER bypass."""
    try:
        return bool(
            page.evaluate(
                """(phrases) => {
                    const isVisible = (el) => {
                        if (!el) return false;
                        const style = window.getComputedStyle(el);
                        const rect = el.getBoundingClientRect();
                        return !!style && style.display !== 'none' && style.visibility !== 'hidden'
                            && style.opacity !== '0' && rect.width > 0 && rect.height > 0;
                    };
                    const hardSelectors = [
                        "iframe[src*='verify']",
                        "iframe[src*='captcha']",
                        ".captcha_verify_container",
                        "#captcha_container",
                        "[class*='secsdk']",
                        "[class*='second-verify']",
                        "[class*='verify-modal']",
                        "[class*='captcha-verify']"
                    ];
                    for (const sel of hardSelectors) {
                        for (const el of document.querySelectorAll(sel)) {
                            if (isVisible(el)) return true;
                        }
                    }
                    const containerSelector = [
                        '[role="dialog"]',
                        '[role="alertdialog"]',
                        '[aria-modal="true"]',
                        '.semi-modal',
                        '.semi-modal-content',
                        '.arco-modal',
                        '[class*="modal"]',
                        '[class*="dialog"]',
                        '[class*="verify"]',
                        '[class*="captcha"]',
                        '[class*="secsdk"]',
                        '[class*="passport"]'
                    ].join(',');
                    const editableSelector = 'input:not([type="hidden"]):not([type="file"]), textarea, [contenteditable="true"], .zone-container';
                    for (const box of document.querySelectorAll(containerSelector)) {
                        if (!isVisible(box)) continue;
                        if (box.matches(editableSelector) || box.closest(editableSelector)) continue;
                        const parts = [];
                        const walker = document.createTreeWalker(box, NodeFilter.SHOW_TEXT);
                        let node;
                        while ((node = walker.nextNode())) {
                            const parentEl = node.parentElement;
                            if (!parentEl || !isVisible(parentEl)) continue;
                            if (parentEl.closest(editableSelector)) continue;
                            const txt = (node.nodeValue || '').trim();
                            if (txt) parts.push(txt);
                        }
                        const combined = parts.join('').replace(/\\s+/g, '');
                        if (!combined) continue;
                        for (const p of phrases) {
                            if (combined.includes(p)) return true;
                        }
                    }
                    return false;
                }""",
                list(phrases),
            )
        )
    except Exception:
        return False


def _detect_verification_prompt(page: Any) -> bool:
    """Detect SMS verification, slider CAPTCHA, or security risk modal without matching user metadata fields."""
    return _detect_scoped_verification_overlay(page, phrases=_VERIFY_MODAL_TEXT_PHRASES)


def _detect_login_verification_prompt(page: Any) -> bool:
    """Detect post-QR secondary verification/captcha without false-positiving on user metadata or normal login UI."""
    return _detect_scoped_verification_overlay(page, phrases=_LOGIN_VERIFY_MODAL_TEXT_PHRASES)


def is_creator_logged_in_url(url: str) -> bool:
    """Return True for any authenticated creator.douyin.com /creator-micro/* route."""
    if not is_trusted_creator_origin(url):
        return False
    path = (urlparse(str(url or "").strip()).path or "").lower()
    if not path.startswith("/creator-micro/"):
        return False
    return "login" not in path and "passport" not in path


_DOUYIN_AUTH_COOKIE_NAMES: frozenset[str] = frozenset(
    {"sessionid", "sessionid_ss", "sid_tt", "uid_tt", "passport_auth_status"}
)


def has_creator_auth_cookie(cookies: Any) -> bool:
    """Check whether browser context holds a non-empty Douyin auth session cookie."""
    if not isinstance(cookies, list):
        return False
    for item in cookies:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        val = str(item.get("value") or "").strip()
        dom = str(item.get("domain") or "").strip().lower().lstrip(".")
        if name in _DOUYIN_AUTH_COOKIE_NAMES and val and (dom == "douyin.com" or dom.endswith(".douyin.com")):
            return True
    return False


_QR_STATUS_MAP: dict[str, str] = {
    "1": "new",
    "new": "new",
    "2": "scanned",
    "scanned": "scanned",
    "3": "confirmed",
    "confirmed": "confirmed",
    "4": "refused",
    "refused": "refused",
    "5": "expired",
    "expired": "expired",
}

_VERIFY_ERROR_CODES: frozenset[int] = frozenset({1105, 1106, 1107, 1109, 2046, 3001, 4019, 10008})


def classify_qrconnect_payload(payload: Any) -> dict[str, Any]:
    """Parse /passport/web/check_qrconnect/ response into safe status/verification/redirect fields."""
    out: dict[str, Any] = {"status": "unknown", "verify_required": False, "redirect_url": None}
    if not isinstance(payload, dict):
        return out
    data = payload.get("data")
    if not isinstance(data, dict):
        return out

    raw_status = str(data.get("status") or "").strip().lower()
    out["status"] = _QR_STATUS_MAP.get(raw_status, "unknown")

    raw_err = data.get("error_code")
    err_int = raw_err if isinstance(raw_err, int) and not isinstance(raw_err, bool) else 0
    desc = str(data.get("description") or "")
    desc_url = str(data.get("desc_url") or "").lower()
    has_verify_token = bool(
        str(data.get("verify_decision") or "").strip()
        or str(data.get("verify_ticket") or "").strip()
        or str(data.get("captcha") or "").strip()
        or str(data.get("verify_center_decision_conf") or "").strip()
    )
    if (
        has_verify_token
        or err_int in _VERIFY_ERROR_CODES
        or "verify" in desc_url
        or "captcha" in desc_url
        or any(k in desc for k in ("安全验证", "身份验证", "短信验证", "验证手机号"))
    ):
        out["verify_required"] = True

    redir = str(data.get("redirect_url") or "").strip()
    if redir and is_trusted_creator_origin(redir):
        out["redirect_url"] = redir

    return out


def _is_login_page(page: Any) -> bool:
    """P1 #1: Detect Douyin login gate WITHOUT matching operator-entered title/description metadata!"""
    raw_url = str(getattr(page, "url", "") or "").strip()
    url_low = raw_url.lower()
    if "passport" in url_low or "login" in url_low:
        return True
    parsed_path = (urlparse(raw_url).path or "").lower()
    is_creator_app_route = is_trusted_creator_origin(raw_url) and parsed_path.startswith("/creator-micro/")
    try:
        return bool(
            page.evaluate(
                """(isCreatorApp) => {
                    const isVisible = (el) => {
                        if (!el) return false;
                        const style = window.getComputedStyle(el);
                        const rect = el.getBoundingClientRect();
                        return !!style && style.display !== 'none' && style.visibility !== 'hidden'
                            && style.opacity !== '0' && rect.width > 0 && rect.height > 0;
                    };
                    const editableSelector = 'input, textarea, [contenteditable="true"], .zone-container';
                    const phrases = ['扫码登录', '我是创作者'];
                    const roots = isCreatorApp
                        ? document.querySelectorAll('[role="dialog"], [role="alertdialog"], [aria-modal="true"], .semi-modal, .arco-modal, [class*="modal"], [class*="dialog"], [class*="login"], [class*="passport"]')
                        : [document.body].filter(Boolean);
                    for (const box of roots) {
                        if (!isVisible(box)) continue;
                        if (box.matches && (box.matches(editableSelector) || box.closest(editableSelector))) continue;
                        const walker = document.createTreeWalker(box, NodeFilter.SHOW_TEXT);
                        let node;
                        while ((node = walker.nextNode())) {
                            const parentEl = node.parentElement;
                            if (!parentEl || !isVisible(parentEl)) continue;
                            if (parentEl.closest(editableSelector)) continue;
                            const txt = (node.nodeValue || '').trim();
                            if (!txt) continue;
                            for (const p of phrases) {
                                if (txt.includes(p)) return true;
                            }
                        }
                    }
                    return false;
                }""",
                is_creator_app_route,
            )
        )
    except Exception:
        return False


_CANONICAL_SEC_UID_KEYS: tuple[str, ...] = ("sec_uid", "sec_user_id")


def _has_explicit_success_code(payload: dict[str, Any]) -> bool:
    """Require an explicit zero status_code or error_code (NEVER accept missing success codes)."""
    codes: list[Any] = []
    if "status_code" in payload:
        codes.append(payload["status_code"])
    if "error_code" in payload:
        codes.append(payload["error_code"])
    data = payload.get("data")
    if isinstance(data, dict):
        if "status_code" in data:
            codes.append(data["status_code"])
        if "error_code" in data:
            codes.append(data["error_code"])
    if not codes:
        return False
    return all(isinstance(c, int) and not isinstance(c, bool) and c == 0 for c in codes)


def _extract_all_immutable_uids_from_payload(payload: Any) -> tuple[set[str], str | None]:
    """P1 #9: Collect ALL canonical sec_uid/sec_user_id values across ALL candidate objects in one payload
    so intra-payload conflicts NEVER escape consistency verification."""
    if not isinstance(payload, dict):
        return set(), None
    if not _has_explicit_success_code(payload):
        return set(), None

    data = payload.get("data")
    candidates = [
        payload.get("user"),
        payload.get("user_info"),
        payload.get("user_profile"),
        data.get("user") if isinstance(data, dict) else None,
        data.get("user_info") if isinstance(data, dict) else None,
        data.get("user_profile") if isinstance(data, dict) else None,
        data if isinstance(data, dict) else None,
        payload,
    ]
    uids: set[str] = set()
    best_nick: str | None = None
    for obj in candidates:
        if not isinstance(obj, dict):
            continue
        for key in _CANONICAL_SEC_UID_KEYS:
            val = obj.get(key)
            if isinstance(val, str):
                uid = val.strip()
                if uid and uid != "0" and len(uid) >= 4:
                    uids.add(uid)
                    if not best_nick:
                        best_nick = str(obj.get("nickname") or obj.get("name") or obj.get("nick_name") or "").strip() or None
    return uids, best_nick


def extract_immutable_uid_from_payload(payload: Any) -> tuple[str | None, str | None]:
    """Extract ONLY a single consistent canonical sec_uid/sec_user_id from an explicitly successful
    authenticated self-user API payload; fails closed to (None, None) if conflicting UIDs appear."""
    uids, nick = _extract_all_immutable_uids_from_payload(payload)
    if len(uids) != 1:
        return None, None
    return next(iter(uids)), nick


def extract_immutable_uid_from_raw_json(raw_text: str) -> tuple[str | None, str | None]:
    """Parse raw JSON text in Python before extracting canonical sec_uid."""
    try:
        payload = json.loads(raw_text)
    except Exception:
        return None, None
    return extract_immutable_uid_from_payload(payload)


def resolve_consistent_identity(raw_texts: list[str]) -> tuple[str | None, str | None]:
    """Evaluate ALL returned authenticated user-info payloads and FAIL CLOSED on ANY intra-payload
    or cross-endpoint UID conflict!"""
    uids: set[str] = set()
    best_nick: str | None = None
    for raw in raw_texts:
        if not isinstance(raw, str):
            continue
        try:
            payload = json.loads(raw)
        except Exception:
            continue
        p_uids, nick = _extract_all_immutable_uids_from_payload(payload)
        uids.update(p_uids)
        if nick and not best_nick:
            best_nick = nick
    if len(uids) != 1:
        return None, None
    return next(iter(uids)), best_nick


_TOAST_NEGATION_TOKENS: tuple[str, ...] = (
    "没",
    "未",
    "不",
    "非",
    "失败",
    "不能",
    "无法",
    "异常",
    "错误",
    "出错",
    "报错",
    "稍后",
    "繁忙",
    "限流",
    "风控",
    "封禁",
    "过期",
    "失效",
    "中断",
    "断开",
    "警告",
    "问题",
    "校验",
    "验证",
    "登录",
    "取消",
    "超时",
    "拒绝",
    "无效",
    "重试",
    "请先",
    "违规",
    "拦截",
    "禁止",
    "驳回",
    "受限",
)
_TOAST_PUNCT_STRIP = " \t\r\n。！!.,，~～:："
_EXACT_MODE_TOASTS: dict[str, frozenset[str]] = {
    "draft": frozenset({"暂存成功", "已暂存", "已存草稿", "草稿保存成功", "已保存到草稿箱", "保存草稿成功"}),
    "scheduled": frozenset({"定时发布设置成功", "定时发布成功", "已设置定时发布", "定时发布已设置"}),
    "immediate": frozenset({"发布成功", "作品发布成功", "视频发布成功", "立即发布成功"}),
}


def _normalize_toast_text(raw: Any) -> str:
    return "".join(str(raw or "").split()).strip(_TOAST_PUNCT_STRIP)


def has_negative_or_contradictory_toast(mode: str, toast_texts: list[str]) -> bool:
    """P0 #2 & #3: Return True if ANY visible toast contains failure/negation/error tokens OR contradicts mode."""
    for raw in toast_texts:
        txt = _normalize_toast_text(raw)
        if not txt:
            continue
        if any(neg in txt for neg in _TOAST_NEGATION_TOKENS):
            return True
        if mode == "draft":
            if "定时" in txt or "立即发布" in txt or "发布成功" in txt:
                return True
        elif mode == "scheduled":
            if "草稿" in txt or "暂存" in txt or "立即发布" in txt:
                return True
            if "发布成功" in txt and "定时" not in txt:
                return True
        elif mode == "immediate":
            if "定时" in txt or "草稿" in txt or "暂存" in txt:
                return True
    return False


def match_mode_confirmation(
    mode: str,
    current_url: str,
    pre_click_url: str,
    toast_texts: list[str],
    *,
    saw_negative_evidence: bool = False,
) -> bool:
    """P0 #2 & #3: Confirm Douyin post-submit success ONLY when:
    1. No negative/contradictory evidence was ever observed (current or earlier polls),
    2. BOTH pre_click_url and current_url belong to https://creator.douyin.com and current_url is not login/passport/error,
    3. Either an EXACT mode-specific toast allowlist match (never informational substrings!)
       OR a strictly mode-specific post-click redirect WITH ZERO unrecognized post-click toasts!"""
    if saw_negative_evidence:
        return False

    cur_raw = str(current_url or "").strip()
    pre_raw = str(pre_click_url or "").strip()
    if not is_trusted_creator_origin(cur_raw) or not is_trusted_creator_origin(pre_raw):
        return False
    cur_p = urlparse(cur_raw)
    pre_p = urlparse(pre_raw)
    cur_path = (cur_p.path or "").lower()
    pre_path = (pre_p.path or "").lower()
    cur_query = (cur_p.query or "").lower()
    if (
        "login" in cur_path
        or "passport" in cur_path
        or "error" in cur_path
        or "error=" in cur_query
    ):
        return False

    cleaned_toasts = [_normalize_toast_text(t) for t in toast_texts if _normalize_toast_text(t)]

    # Veto ANY negative or contradictory cross-mode toast BEFORE evaluating toast or redirect confirmation!
    if has_negative_or_contradictory_toast(mode, cleaned_toasts):
        return False

    # Strict EXACT full-toast match (never substring matching informational messages like "发布成功后可查看数据"!)
    exact_set = _EXACT_MODE_TOASTS.get(mode, frozenset())
    for txt in cleaned_toasts:
        if txt in exact_set:
            return True

    # P0 #2: NEVER allow a redirect to override ANY unrecognized non-empty post-click toast!
    if cleaned_toasts:
        return False

    # Strict post-click same-origin navigation match (only when zero unrecognized/contradictory toasts exist!)
    if (
        cur_raw.lower() != pre_raw.lower()
        and "/creator-micro/content/upload" in pre_path
        and "/content/upload" not in cur_path
    ):
        if mode == "draft" and cur_path.startswith("/creator-micro/content/draft"):
            return True
        if mode in ("immediate", "scheduled") and cur_path.startswith("/creator-micro/content/manage"):
            return True

    return False


def _stamp_pre_click_toasts(page: Any, btn_handle: Any | None = None) -> bool:
    """P0 #2: Stamp ONLY ALREADY-VISIBLE non-empty toast DOM nodes AND attach capture-phase click/pointerdown
    stamping on btn_handle so hidden containers reused after click remain fresh & visible to confirmation."""
    try:
        stamp_ok = bool(
            page.evaluate(
                """() => {
                    const isVisible = (el) => {
                        if (!el) return false;
                        const style = window.getComputedStyle(el);
                        const rect = el.getBoundingClientRect();
                        return !!style && style.display !== 'none' && style.visibility !== 'hidden'
                            && style.opacity !== '0' && rect.width > 0 && rect.height > 0;
                    };
                    const selectors = [
                        '[role="alert"]',
                        '[role="status"]',
                        '.semi-toast',
                        '.semi-notification',
                        '.arco-message',
                        '.byted-toast',
                        '[class*="toast-content"]',
                        '[class*="toast-text"]'
                    ];
                    for (const sel of selectors) {
                        for (const el of document.querySelectorAll(sel)) {
                            const txt = (el.innerText || el.textContent || '').trim();
                            if (isVisible(el) && txt) {
                                el.setAttribute('data-vf-preclick-toast', '1');
                            } else {
                                el.removeAttribute('data-vf-preclick-toast');
                            }
                        }
                    }
                    return true;
                }"""
            )
        )
        if not stamp_ok:
            return False
        if btn_handle is not None:
            hook_ok = bool(
                btn_handle.evaluate(
                    """(el) => {
                        if (!el || !el.isConnected) return false;
                        const isVisible = (n) => {
                            if (!n) return false;
                            const style = window.getComputedStyle(n);
                            const rect = n.getBoundingClientRect();
                            return !!style && style.display !== 'none' && style.visibility !== 'hidden'
                                && style.opacity !== '0' && rect.width > 0 && rect.height > 0;
                        };
                        const selectors = [
                            '[role="alert"]',
                            '[role="status"]',
                            '.semi-toast',
                            '.semi-notification',
                            '.arco-message',
                            '.byted-toast',
                            '[class*="toast-content"]',
                            '[class*="toast-text"]'
                        ];
                        const stampNow = () => {
                            for (const sel of selectors) {
                                for (const n of document.querySelectorAll(sel)) {
                                    const txt = (n.innerText || n.textContent || '').trim();
                                    if (isVisible(n) && txt) {
                                        n.setAttribute('data-vf-preclick-toast', '1');
                                    } else {
                                        n.removeAttribute('data-vf-preclick-toast');
                                    }
                                }
                            }
                        };
                        el.addEventListener('pointerdown', stampNow, { capture: true, once: true });
                        el.addEventListener('click', stampNow, { capture: true, once: true });
                        return true;
                    }"""
                )
            )
            if not hook_ok:
                return False
        return True
    except Exception:
        return False


def _collect_visible_toast_snapshot(page: Any) -> tuple[bool, list[str], list[str]]:
    """P0 #2: Return (snapshot_ok, all_visible_toasts, fresh_node_toasts).
    On evaluation failure returns (False, [], []) so post-click confirmation NEVER fails open on redirect!"""
    try:
        res = page.evaluate(
            """() => {
                const selectors = [
                    '[role="alert"]',
                    '[role="status"]',
                    '.semi-toast',
                    '.semi-notification',
                    '.arco-message',
                    '.byted-toast',
                    '[class*="toast-content"]',
                    '[class*="toast-text"]'
                ];
                const allOut = [];
                const freshOut = [];
                const seen = new Set();
                for (const sel of selectors) {
                    for (const el of document.querySelectorAll(sel)) {
                        if (seen.has(el)) continue;
                        seen.add(el);
                        const style = window.getComputedStyle(el);
                        if (!style || style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') continue;
                        const rect = el.getBoundingClientRect();
                        if (rect.width <= 0 || rect.height <= 0) continue;
                        const txt = (el.innerText || el.textContent || '').trim();
                        if (!txt) continue;
                        const clipped = txt.slice(0, 200);
                        allOut.push(clipped);
                        if (el.getAttribute('data-vf-preclick-toast') !== '1') {
                            freshOut.push(clipped);
                        }
                    }
                }
                return { all: allOut, fresh: freshOut };
            }"""
        )
        if isinstance(res, dict) and isinstance(res.get("all"), list) and isinstance(res.get("fresh"), list):
            return True, [str(x) for x in res["all"]], [str(x) for x in res["fresh"]]
    except Exception:
        pass
    return False, [], []


def evaluate_post_click_confirmation(
    mode: str,
    current_url: str,
    pre_click_url: str,
    all_visible_toasts: list[str],
    fresh_node_toasts: list[str],
    *,
    saw_negative_evidence: bool = False,
    toast_snapshot_ok: bool = True,
) -> tuple[bool, bool]:
    """P0 #2: Evaluate post-click evidence returning (confirmed_success, updated_saw_negative_evidence).
    - If toast_snapshot_ok is False: NEVER confirm success (fail closed; wait for clean snapshot or reconcile!).
    - ALL visible toasts unconditionally veto negative/contradictory outcomes.
    - ANY unrecognized non-empty fresh post-click toast ALSO vetoes confirmation & latches negative evidence
      so unexpected error phrasings can NEVER combine with a redirect to produce false success!
    - ONLY fresh post-click toast nodes in _EXACT_MODE_TOASTS[mode] can positively confirm by toast."""
    if saw_negative_evidence:
        return False, True
    if not toast_snapshot_ok:
        return False, False
    if has_negative_or_contradictory_toast(mode, all_visible_toasts):
        return False, True
    exact_set = _EXACT_MODE_TOASTS.get(mode, frozenset())
    # P0 #2: ANY unrecognized visible toast (even on a reused pre-click container!) vetoes redirect confirmation!
    cleaned_all = [_normalize_toast_text(t) for t in all_visible_toasts if _normalize_toast_text(t)]
    if any(t not in exact_set for t in cleaned_all):
        return False, True
    cleaned_fresh = [_normalize_toast_text(t) for t in fresh_node_toasts if _normalize_toast_text(t)]
    if any(t not in exact_set for t in cleaned_fresh):
        return False, True
    ok = match_mode_confirmation(
        mode,
        current_url,
        pre_click_url,
        cleaned_fresh,
        saw_negative_evidence=False,
    )
    return ok, False


def _extract_creator_identity(page: Any) -> tuple[str | None, str | None]:
    """Fetch ALL authoritative authenticated creator user-info endpoints strictly on https://creator.douyin.com
    and require consistent single sec_uid across all succeeding endpoints."""
    if not is_trusted_creator_origin(str(getattr(page, "url", "") or "")):
        return None, None
    try:
        raw_texts = page.evaluate(
            """async () => {
                if (window.location.origin !== 'https://creator.douyin.com') return [];
                const results = [];
                const endpoints = [
                    'https://creator.douyin.com/web/api/media/user/info/?device_platform=web',
                    'https://creator.douyin.com/aweme/v1/creator/user/info/',
                    'https://creator.douyin.com/aweme/v1/creator/pc/user/info/',
                    'https://creator.douyin.com/creator/user/info/'
                ];
                for (const ep of endpoints) {
                    try {
                        const r = await fetch(ep, { credentials: 'include', redirect: 'error' });
                        if (!r.ok) continue;
                        if (new URL(r.url).origin !== 'https://creator.douyin.com') continue;
                        const txt = await r.text();
                        if (txt && txt.length < 131072) results.push(txt);
                    } catch (_) {}
                }
                return results;
            }"""
        )
        if isinstance(raw_texts, list):
            return resolve_consistent_identity([t for t in raw_texts if isinstance(t, str)])
    except Exception:
        pass
    return None, None


def _launch_browser(pw: Any, chromium_path: str | None) -> Any:
    """Launch standard headless Chromium without anti-detection or automation evasion flags."""
    launch_opts: dict[str, Any] = {
        "headless": True,
        "args": [
            "--headless=new",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            "--disable-gpu",
        ],
    }
    if chromium_path and Path(chromium_path).is_file():
        launch_opts["executable_path"] = chromium_path
    browser = pw.chromium.launch(**launch_opts)
    _active_browser_close.append(browser.close)
    return browser


def _dispose_handle(handle: Any) -> None:
    if handle is None:
        return
    try:
        handle.dispose()
    except Exception:
        pass


def _run_login(req: dict[str, Any]) -> None:
    from playwright.sync_api import sync_playwright

    qr_path = Path(req["qr_path"])
    storage_out = Path(req["storage_output_path"])
    timeout_sec = max(30, int(req.get("timeout_sec") or 180))
    chromium_path = req.get("chromium_path")

    with sync_playwright() as pw:
        browser = _launch_browser(pw, chromium_path)
        context = browser.new_context(viewport={"width": 1280, "height": 860}, locale="zh-CN")
        page = context.new_page()

        qr_state: dict[str, Any] = {
            "status": "new",
            "scanned": False,
            "confirmed": False,
            "refused": False,
            "expired": False,
            "verify_required": False,
            "redirect_url": None,
            "last_err": 0,
        }

        def _on_response(resp: Any) -> None:
            try:
                u = str(resp.url or "")
                if "check_qrconnect" not in u or not is_trusted_creator_origin(u):
                    return
                if resp.status != 200:
                    return
                data = resp.json()
                info = classify_qrconnect_payload(data)
                st = info["status"]
                if st != "unknown":
                    if st != qr_state["status"]:
                        _diag(f"op=login qr_status={st} verify={'true' if info['verify_required'] else 'false'}")
                    qr_state["status"] = st
                if st == "scanned":
                    qr_state["scanned"] = True
                elif st == "confirmed":
                    qr_state["confirmed"] = True
                elif st == "refused":
                    qr_state["refused"] = True
                elif st == "expired":
                    qr_state["expired"] = True
                if info["verify_required"]:
                    qr_state["verify_required"] = True
                if info["redirect_url"]:
                    qr_state["redirect_url"] = info["redirect_url"]
                raw_err = (data.get("data") or {}).get("error_code") if isinstance(data, dict) else 0
                if isinstance(raw_err, int) and not isinstance(raw_err, bool) and raw_err != 0:
                    qr_state["last_err"] = raw_err
            except Exception:
                pass

        page.on("response", _on_response)
        page.goto(CREATOR_LOGIN_URL, wait_until="domcontentloaded", timeout=45_000)
        page.wait_for_timeout(2000)

        if is_trusted_creator_origin(str(page.url or "")):
            try:
                creator_btn = page.locator("text=我是创作者").first
                if creator_btn.count() > 0 and creator_btn.is_visible():
                    creator_btn.click(timeout=5000)
                    page.wait_for_timeout(1500)
            except Exception:
                pass

        deadline = time.monotonic() + timeout_sec
        last_qr_at = 0.0
        last_qr_seen_at = 0.0
        seen_qr = False
        scanned_emitted = False
        post_scan_started_at: float | None = None
        navigated_home = False

        while time.monotonic() < deadline:
            active_page = page
            for candidate in list(context.pages):
                try:
                    if is_creator_logged_in_url(str(candidate.url or "")):
                        active_page = candidate
                        break
                except Exception:
                    continue

            cur_url = str(active_page.url or "")
            url_logged_in = is_creator_logged_in_url(cur_url)
            try:
                cookie_logged_in = has_creator_auth_cookie(context.cookies([CREATOR_ORIGIN]))
            except Exception:
                cookie_logged_in = False

            if not scanned_emitted:
                dom_scanned = False
                if is_trusted_creator_origin(str(active_page.url or "")):
                    try:
                        dom_scanned = (
                            active_page.locator("text=扫码成功").first.is_visible()
                            or active_page.locator("text=扫描成功").first.is_visible()
                            or active_page.locator("text=请在手机上确认").first.is_visible()
                        )
                    except Exception:
                        pass
                if qr_state["scanned"] or dom_scanned:
                    scanned_emitted = True
                    _emit({"event": "scanned"})

            if qr_state["refused"]:
                _diag("op=login outcome=refused")
                _emit({"event": "error", "error_code": "DOUYIN_LOGIN_EXPIRED", "has_screenshot": False})
                return

            qr_gone_after_seen = seen_qr and (time.monotonic() - last_qr_seen_at >= 2.5)
            post_scan_active = url_logged_in or qr_state["confirmed"] or cookie_logged_in or qr_gone_after_seen

            if qr_state["verify_required"] or (post_scan_active and _detect_login_verification_prompt(active_page)):
                active_page.wait_for_timeout(1000)
                if qr_state["verify_required"] or _detect_login_verification_prompt(active_page):
                    _diag(
                        f"op=login outcome=verification_required route={_classify_diag_route(cur_url)} "
                        f"qr_status={qr_state['status']} err={qr_state['last_err']}"
                    )
                    _emit({"event": "verification_required", "has_screenshot": False})
                    return

            if post_scan_active:
                if post_scan_started_at is None:
                    post_scan_started_at = time.monotonic()
                    active_page.wait_for_timeout(1200)

                uid, nick = _extract_creator_identity(active_page)
                if qr_state["verify_required"] or _detect_login_verification_prompt(active_page):
                    _diag(
                        f"op=login outcome=verification_late route={_classify_diag_route(str(active_page.url or ''))} "
                        f"err={qr_state['last_err']}"
                    )
                    _emit({"event": "verification_required", "has_screenshot": False})
                    return
                if uid:
                    if not url_logged_in:
                        active_page.wait_for_timeout(800)
                    if qr_state["verify_required"] or _detect_login_verification_prompt(active_page):
                        _emit({"event": "verification_required", "has_screenshot": False})
                        return
                    state = context.storage_state()
                    _atomic_write_json(storage_out, state)
                    _diag(f"op=login outcome=succeeded route={_classify_diag_route(str(active_page.url or ''))}")
                    _emit({"event": "login_succeeded", "platform_uid": uid, "platform_nickname": nick or ""})
                    return

                if (qr_state["confirmed"] or cookie_logged_in) and not url_logged_in and not navigated_home:
                    navigated_home = True
                    target = str(qr_state["redirect_url"] or CREATOR_HOME_URL)
                    _diag(
                        f"op=login action=goto_home qr_status={qr_state['status']} "
                        f"cookie={'true' if cookie_logged_in else 'false'} route={_classify_diag_route(cur_url)}"
                    )
                    try:
                        active_page.goto(target, wait_until="domcontentloaded", timeout=25_000)
                        active_page.wait_for_timeout(2000)
                    except Exception:
                        pass
                    if qr_state["verify_required"] or _detect_login_verification_prompt(active_page):
                        _diag(f"op=login outcome=verification_after_goto route={_classify_diag_route(str(active_page.url or ''))}")
                        _emit({"event": "verification_required", "has_screenshot": False})
                        return
                    uid, nick = _extract_creator_identity(active_page)
                    if qr_state["verify_required"] or _detect_login_verification_prompt(active_page):
                        _emit({"event": "verification_required", "has_screenshot": False})
                        return
                    if uid:
                        state = context.storage_state()
                        _atomic_write_json(storage_out, state)
                        _diag(f"op=login outcome=succeeded_after_goto route={_classify_diag_route(str(active_page.url or ''))}")
                        _emit({"event": "login_succeeded", "platform_uid": uid, "platform_nickname": nick or ""})
                        return

                if (qr_state["confirmed"] or url_logged_in) and (time.monotonic() - post_scan_started_at >= 20.0):
                    _diag(
                        f"op=login outcome=no_uid route={_classify_diag_route(str(active_page.url or ''))} "
                        f"qr_status={qr_state['status']} err={qr_state['last_err']}"
                    )
                    _emit({"event": "error", "error_code": "DOUYIN_LOGIN_EXPIRED", "has_screenshot": False})
                    return

            # P2 #3: Revalidate LIVE origin immediately before clicking QR refresh!
            if not qr_state["confirmed"] and is_trusted_creator_origin(str(active_page.url or "")):
                try:
                    refresh_btn = active_page.locator("text=点击刷新").or_(active_page.locator("text=刷新二维码")).first
                    if refresh_btn.count() > 0 and refresh_btn.is_visible() and is_trusted_creator_origin(str(active_page.url or "")):
                        refresh_btn.click(timeout=2000)
                        qr_state["expired"] = False
                        active_page.wait_for_timeout(1200)
                except Exception:
                    pass

            if not qr_state["confirmed"] and time.monotonic() - last_qr_at >= 2.0 and is_trusted_creator_origin(str(active_page.url or "")):
                saved = False
                qr_selectors = (
                    "#douyin_login_comp_scan_code_qrcode",
                    "[id*='qrcode']",
                    "img[src*='qrcode']",
                    "img[alt*='二维码']",
                    "[class*='qrcode'] img",
                )
                for sel in qr_selectors:
                    try:
                        loc = active_page.locator(sel).first
                        if loc.count() == 0 or not loc.is_visible():
                            continue
                        box = loc.bounding_box(timeout=2000)
                        if not box or box["width"] < 100 or box["height"] < 100 or box["width"] > 450 or box["height"] > 450:
                            continue
                        img_ready = loc.evaluate(
                            """(el) => {
                                const img = el.tagName === 'IMG' ? el : el.querySelector('img');
                                return !!(img && img.complete && img.naturalWidth >= 100 && (img.getAttribute('src') || '').length > 20);
                            }""",
                            timeout=2000,
                        )
                        if not img_ready:
                            continue
                        if not is_trusted_creator_origin(str(active_page.url or "")):
                            break
                        tmp = qr_path.parent / f".{qr_path.name}.{os.getpid()}.tmp.png"
                        qr_path.parent.mkdir(parents=True, exist_ok=True)
                        loc.screenshot(path=str(tmp), type="png", timeout=5000)
                        if os.name != "nt":
                            os.chmod(tmp, 0o600)
                        os.replace(tmp, qr_path)
                        saved = True
                        break
                    except Exception:
                        continue
                if saved:
                    now_m = time.monotonic()
                    last_qr_at = now_m
                    last_qr_seen_at = now_m
                    seen_qr = True
                    post_scan_started_at = None
                    _emit({"event": "qr_ready"})

            active_page.wait_for_timeout(1000)

        _diag(
            f"op=login outcome=timeout route={_classify_diag_route(str(page.url or ''))} "
            f"qr_status={qr_state['status']} err={qr_state['last_err']}"
        )
        _emit({"event": "error", "error_code": "DOUYIN_TIMEOUT", "has_screenshot": False})


def _run_verify(req: dict[str, Any]) -> None:
    from playwright.sync_api import sync_playwright

    storage_path = Path(req["storage_path"])
    refreshed_out_raw = req.get("refreshed_storage_output_path")
    refreshed_out = Path(refreshed_out_raw) if refreshed_out_raw else None
    screenshot_path = req.get("screenshot_path")
    chromium_path = req.get("chromium_path")

    if not storage_path.is_file():
        _emit({"event": "verify_result", "account_status": "expired", "platform_uid": None, "platform_nickname": None, "has_screenshot": False})
        return

    with sync_playwright() as pw:
        browser = _launch_browser(pw, chromium_path)
        context = browser.new_context(storage_state=str(storage_path), viewport={"width": 1280, "height": 860}, locale="zh-CN")
        page = context.new_page()
        page.goto(CREATOR_HOME_URL, wait_until="domcontentloaded", timeout=35_000)
        page.wait_for_timeout(2500)

        route = _classify_diag_route(str(page.url or ""))

        if _detect_login_verification_prompt(page):
            shot = _save_screenshot(page, screenshot_path)
            _diag(f"op=verify outcome=needs_verification route={route}")
            _emit({"event": "verify_result", "account_status": "needs_verification", "platform_uid": None, "platform_nickname": None, "has_screenshot": shot})
            return

        if not is_trusted_creator_origin(str(page.url or "")) or _is_login_page(page):
            _diag(f"op=verify outcome=expired_login route={route}")
            _emit({"event": "verify_result", "account_status": "expired", "platform_uid": None, "platform_nickname": None, "has_screenshot": False})
            return

        if _detect_verification_prompt(page):
            shot = _save_screenshot(page, screenshot_path)
            _diag(f"op=verify outcome=needs_verification_post route={route}")
            _emit({"event": "verify_result", "account_status": "needs_verification", "platform_uid": None, "platform_nickname": None, "has_screenshot": shot})
            return

        uid, nick = _extract_creator_identity(page)

        if _detect_login_verification_prompt(page) or _detect_verification_prompt(page):
            shot = _save_screenshot(page, screenshot_path)
            _diag(f"op=verify outcome=needs_verification_late route={_classify_diag_route(str(page.url or ''))}")
            _emit({"event": "verify_result", "account_status": "needs_verification", "platform_uid": None, "platform_nickname": None, "has_screenshot": shot})
            return

        if not uid or not is_trusted_creator_origin(str(page.url or "")) or _is_login_page(page):
            _diag(f"op=verify outcome=expired_no_uid route={_classify_diag_route(str(page.url or ''))}")
            _emit({"event": "verify_result", "account_status": "expired", "platform_uid": None, "platform_nickname": None, "has_screenshot": False})
            return

        if refreshed_out is not None:
            try:
                _atomic_write_json(refreshed_out, context.storage_state())
            except Exception:
                pass
        _diag(f"op=verify outcome=ready route={route}")
        _emit({"event": "verify_result", "account_status": "ready", "platform_uid": uid, "platform_nickname": nick, "has_screenshot": False})


def _format_shanghai_schedule(schedule_at_utc: str) -> str:
    dt = datetime.fromisoformat(schedule_at_utc.replace("Z", "+00:00"))
    return dt.astimezone(TZ_SHANGHAI).strftime("%Y-%m-%d %H:%M")


def match_retained_schedule_datetime(retained: str, expected_shanghai_hm: str) -> bool:
    """P1 #1: Require exact normalized schedule datetime equality (YYYY-MM-DD HH:MM or YYYY-MM-DD HH:MM:00)."""
    norm = " ".join(str(retained or "").replace("/", "-").split()).strip()
    exp = str(expected_shanghai_hm or "").strip()
    if not exp:
        return False
    return norm == exp or norm == f"{exp}:00"


def _is_upload_page_trusted(page: Any) -> bool:
    u = str(getattr(page, "url", "") or "")
    if not is_trusted_creator_origin(u):
        return False
    return "/creator-micro/content/upload" in (urlparse(u).path or "").lower()


def _check_session_guards(page: Any, screenshot_path: str | None) -> bool:
    """P1 #3: Check ALL verification indicators (both upload & login-specific) BEFORE login_expired!"""
    if _detect_verification_prompt(page) or _detect_login_verification_prompt(page):
        shot = _save_screenshot(page, screenshot_path)
        _emit({"event": "verification_required", "has_screenshot": shot})
        return True
    if _is_login_page(page):
        shot = _save_screenshot(page, screenshot_path)
        _emit({"event": "login_expired", "has_screenshot": shot})
        return True
    return False


def _check_upload_page_guards(page: Any, screenshot_path: str | None) -> bool:
    """Enforce session/verification guards AND trusted upload origin before every pre-click action."""
    if _check_session_guards(page, screenshot_path):
        return True
    if not _is_upload_page_trusted(page):
        shot = _save_screenshot(page, screenshot_path)
        _emit({"event": "login_expired", "has_screenshot": shot})
        return True
    return False


def select_radio_index(expected_label: str, candidates: list[dict[str, Any]]) -> int | None:
    """P0 #1 & P1 #1: First require EXACTLY ONE visible element matching exact label text (rejecting ambiguous
    duplicate labels even when one is unsafe/disabled!), then require that single element to be enabled,
    backed ONLY by a radio control, and free of any button/submit/unsafe association!"""
    target = "".join(str(expected_label or "").split())
    if not target:
        return None
    visible_matches: list[tuple[int, dict[str, Any]]] = []
    for idx, item in enumerate(candidates):
        if not isinstance(item, dict) or not item.get("visible"):
            continue
        norm_text = "".join(str(item.get("text") or "").split())
        if norm_text == target:
            visible_matches.append((idx, item))
    if len(visible_matches) != 1:
        return None
    idx, item = visible_matches[0]
    if item.get("disabled") or not item.get("is_radio_control") or item.get("has_button_or_submit"):
        return None
    return idx


def _locate_radio_handle_strict(page: Any, expected_label: str) -> tuple[str, Any | None]:
    """P0 #1 & P1 #3: Return ('found', handle) | ('absent', None) | ('invalid', None).
    Validates ALL labels related to the candidate (self, enclosing closest('label'), AND EVERY descendant label!)
    plus their htmlFor/.control targets and all ancestor/descendant interactive controls so NO click can activate
    any submit button or non-radio control. Distinguishes cleanly absent from ambiguous/unsafe/error ('invalid')."""
    handles: list[Any] = []
    chosen_handle: Any = None
    target = "".join(str(expected_label or "").split())
    if not target:
        return "invalid", None
    try:
        handles = page.query_selector_all("label, [role='radio']")
        candidates: list[dict[str, Any]] = []
        any_text_matched = False
        for h in handles:
            meta = h.evaluate(
                """(el) => {
                    const style = window.getComputedStyle(el);
                    const rect = el.getBoundingClientRect();
                    const visible = !!style && style.display !== 'none' && style.visibility !== 'hidden'
                        && style.opacity !== '0' && rect.width > 0 && rect.height > 0;
                    const text = (el.innerText || el.textContent || '').trim();
                    const isRadioInput = (node) => !!(node && node.tagName === 'INPUT' && String(node.type || '').toLowerCase() === 'radio');
                    const unsafeInteractiveSel = 'button, a[href], [role="button"], input:not([type="radio"]), select, textarea, [type="submit"]';
                    const isBtn = el.matches(unsafeInteractiveSel)
                        || !!el.closest('button, a[href], [role="button"]')
                        || !!el.querySelector(unsafeInteractiveSel);
                    let associatedIsRadio = false;
                    let associatedIsUnsafe = false;

                    const relatedLabels = new Set();
                    if (el.tagName === 'LABEL') relatedLabels.add(el);
                    const enc = el.closest('label');
                    if (enc) relatedLabels.add(enc);
                    for (const dl of el.querySelectorAll('label')) relatedLabels.add(dl);

                    for (const lbl of relatedLabels) {
                        if (lbl.querySelector(unsafeInteractiveSel)) {
                            associatedIsUnsafe = true;
                        }
                        const forEl = lbl.htmlFor ? document.getElementById(lbl.htmlFor) : null;
                        if (lbl.htmlFor && (!forEl || !isRadioInput(forEl))) {
                            associatedIsUnsafe = true;
                        }
                        if (lbl.control && !isRadioInput(lbl.control)) {
                            associatedIsUnsafe = true;
                        }
                        const ctrl = lbl.control || forEl || lbl.querySelector('input, button, select, textarea');
                        if (ctrl) {
                            if (isRadioInput(ctrl)) {
                                associatedIsRadio = true;
                            } else {
                                associatedIsUnsafe = true;
                            }
                        } else if (lbl.getAttribute('role') === 'radio' || el.getAttribute('role') === 'radio') {
                            associatedIsRadio = true;
                        }
                    }

                    if (relatedLabels.size === 0 && el.getAttribute('role') === 'radio') {
                        associatedIsRadio = true;
                    }

                    const disabled = !!el.disabled || el.getAttribute('aria-disabled') === 'true'
                        || !!(el.querySelector && el.querySelector('input[type="radio"]:disabled'))
                        || Array.from(relatedLabels).some((lbl) => !!(lbl.control && lbl.control.disabled));
                    return {
                        text,
                        visible,
                        disabled,
                        is_radio_control: associatedIsRadio,
                        has_button_or_submit: isBtn || associatedIsUnsafe
                    };
                }"""
            )
            item = meta if isinstance(meta, dict) else {}
            if "".join(str(item.get("text") or "").split()) == target and item.get("visible"):
                any_text_matched = True
            candidates.append(item)
        chosen = select_radio_index(expected_label, candidates)
        if chosen is not None:
            chosen_handle = handles[chosen]
            return "found", chosen_handle
        return ("invalid" if any_text_matched else "absent"), None
    except Exception:
        return "invalid", None
    finally:
        for h in handles:
            if h is not chosen_handle:
                _dispose_handle(h)


def _locate_radio_handle(page: Any, expected_label: str) -> Any | None:
    status, handle = _locate_radio_handle_strict(page, expected_label)
    return handle if status == "found" else None


def _locate_schedule_radio(page: Any) -> Any | None:
    return _locate_radio_handle(page, "定时发布")


def _locate_immediate_radio(page: Any) -> Any | None:
    return _locate_radio_handle(page, "立即发布")


def _is_radio_selected(radio_handle: Any) -> bool | None:
    """P1 #2: Inspect radio checked state on the exact ElementHandle returning True, False, or None (unknown/error).
    NEVER returns False on evaluation failure or unrecognized DOM state!"""
    try:
        val = radio_handle.evaluate(
            """(el) => {
                const root = el.closest('label, [role="radio"], .semi-radio') || el;
                const inp = (el.tagName === 'LABEL' && el.control && el.control.type === 'radio')
                    ? el.control
                    : root.querySelector('input[type="radio"]');
                if (inp) return !!inp.checked;
                if (root.hasAttribute('aria-checked')) {
                    const ac = String(root.getAttribute('aria-checked') || '').toLowerCase();
                    if (ac === 'true') return true;
                    if (ac === 'false') return false;
                    return null;
                }
                const tokens = String(root.className || '').toLowerCase().split(/\\s+/).filter(Boolean);
                if (tokens.some(t => t.includes('unchecked') || t.includes('inactive'))) return false;
                if (tokens.some(t => t === 'checked' || t === 'active' || t.endsWith('-checked') || t.endsWith('-active'))) return true;
                return null;
            }"""
        )
        return val if isinstance(val, bool) else None
    except Exception:
        return None


_EXACT_BUTTON_LABELS: dict[str, frozenset[str]] = {
    "draft": frozenset({"暂存离开", "存草稿", "存为草稿"}),
    "scheduled": frozenset({"定时发布", "发布"}),
    "immediate": frozenset({"发布", "立即发布"}),
}


def select_action_button_index(mode: str, candidates: list[dict[str, Any]]) -> int | None:
    """Strictly select the UNIQUE visible, enabled, non-radio button matching the exact mode label allowlist."""
    allowed = _EXACT_BUTTON_LABELS.get(mode)
    if not allowed:
        return None
    matched_indices: list[int] = []
    for idx, item in enumerate(candidates):
        if not isinstance(item, dict):
            continue
        if not item.get("visible") or item.get("disabled") or item.get("in_radio"):
            continue
        norm_text = "".join(str(item.get("text") or "").split())
        if norm_text in allowed:
            matched_indices.append(idx)
    if len(matched_indices) != 1:
        return None
    return matched_indices[0]


def _locate_action_button_handle(page: Any, mode: str) -> Any | None:
    """P0 #2: Return a live ElementHandle to the exact validated DOM <button> node (NEVER re-resolved via .nth())."""
    handles: list[Any] = []
    chosen_handle: Any = None
    try:
        handles = page.query_selector_all("button")
        candidates: list[dict[str, Any]] = []
        for h in handles:
            meta = h.evaluate(
                """(el) => {
                    const style = window.getComputedStyle(el);
                    const rect = el.getBoundingClientRect();
                    const visible = !!style && style.display !== 'none' && style.visibility !== 'hidden'
                        && style.opacity !== '0' && rect.width > 0 && rect.height > 0;
                    const disabled = !!el.disabled || el.getAttribute('aria-disabled') === 'true';
                    const in_radio = el.getAttribute('role') === 'radio'
                        || !!el.closest('label, [role="radio"], [role="radiogroup"]');
                    const text = (el.innerText || el.textContent || '').trim();
                    return { text, visible, disabled, in_radio };
                }"""
            )
            candidates.append(meta if isinstance(meta, dict) else {})
        chosen = select_action_button_index(mode, candidates)
        if chosen is not None:
            chosen_handle = handles[chosen]
        return chosen_handle
    except Exception:
        return None
    finally:
        for h in handles:
            if h is not chosen_handle:
                _dispose_handle(h)


def _is_action_button_handle_still_valid(btn_handle: Any, mode: str) -> bool:
    """Re-verify the exact ElementHandle immediately before clicking."""
    allowed = _EXACT_BUTTON_LABELS.get(mode)
    if not allowed or btn_handle is None:
        return False
    try:
        meta = btn_handle.evaluate(
            """(el) => {
                if (!el || !el.isConnected) return null;
                const style = window.getComputedStyle(el);
                const rect = el.getBoundingClientRect();
                const visible = !!style && style.display !== 'none' && style.visibility !== 'hidden'
                    && style.opacity !== '0' && rect.width > 0 && rect.height > 0;
                const disabled = !!el.disabled || el.getAttribute('aria-disabled') === 'true';
                const in_radio = el.getAttribute('role') === 'radio'
                    || !!el.closest('label, [role="radio"], [role="radiogroup"]');
                const text = (el.innerText || el.textContent || '').trim();
                return { text, visible, disabled, in_radio };
            }"""
        )
        if not isinstance(meta, dict):
            return False
        return select_action_button_index(mode, [meta]) == 0
    except Exception:
        return False


def verify_editor_metadata_readback(
    editor_text: str,
    expected_description: str,
    expected_hashtags: list[str],
) -> bool:
    """Strictly verify description editor content matches operator-approved description and #hashtags."""
    actual = " ".join(str(editor_text or "").split()).strip()
    exp_desc = " ".join(str(expected_description or "").strip()[:300].split()).strip()
    exp_tags = [str(t).strip().lstrip("#") for t in (expected_hashtags or [])[:5] if str(t).strip().lstrip("#")]

    if not exp_desc and not exp_tags:
        return actual == ""

    remaining = actual
    for tag in exp_tags:
        tok = f"#{tag}"
        pattern = re.compile(r"(?:^|\s)" + re.escape(tok) + r"(?=\s|$)")
        m = pattern.search(remaining)
        if not m:
            return False
        remaining = (remaining[: m.start()] + " " + remaining[m.end() :]).strip()

    remaining_norm = " ".join(remaining.split()).strip()
    return remaining_norm == exp_desc


def _verify_form_state_before_submit(
    page: Any,
    *,
    mode: str,
    expected_title: str,
    description: str,
    hashtags: list[str],
    sh_time: str | None,
    pre_upload_video_srcs: set[str] | None = None,
) -> bool:
    """P1 #1, #2, #3: Fail-closed verification of trusted upload URL, completed video attachment (no upload error/progress),
    retained title/description/hashtags, and unambiguous publish-mode radio state (requiring strict True/False, never None!)."""
    if not _is_upload_page_trusted(page):
        return False
    if _has_upload_error(page) or _is_upload_in_progress(page):
        return False
    if not _has_video_attachment_confirmed(page, pre_upload_video_srcs or set()):
        return False
    sched_radio: Any = None
    imm_radio: Any = None
    try:
        title_input = page.locator("input[placeholder*='填写作品标题'], input[placeholder*='标题']").first
        if title_input.count() == 0 or not title_input.is_visible():
            return False
        if title_input.input_value().strip() != expected_title:
            return False

        desc_box = page.locator(".zone-container, div[data-placeholder*='作品简介'], div[contenteditable='true']").first
        if desc_box.count() == 0 or not desc_box.is_visible():
            return False
        editor_text = str(desc_box.inner_text() or "")
        if not verify_editor_metadata_readback(editor_text, description, hashtags):
            return False

        if mode == "scheduled":
            sched_st, sched_radio = _locate_radio_handle_strict(page, "定时发布")
            if sched_st != "found" or sched_radio is None or _is_radio_selected(sched_radio) is not True:
                return False
            # P1 #3: Fail closed when '立即发布' is invalid/ambiguous/error (ONLY tolerate cleanly 'absent'!)
            imm_st, imm_radio = _locate_radio_handle_strict(page, "立即发布")
            if imm_st == "invalid":
                return False
            if imm_st == "found" and (imm_radio is None or _is_radio_selected(imm_radio) is not False):
                return False
            dt_input = page.locator("input[placeholder*='日期和时间'], input[placeholder*='选择发布时间'], .semi-datepicker-input input").first
            if dt_input.count() == 0 or not dt_input.is_visible():
                return False
            if not sh_time or not match_retained_schedule_datetime(dt_input.input_value(), sh_time):
                return False
        elif mode == "immediate":
            # P1 #2: Fail closed on ANY missing or unreadable (None) schedule OR immediate radio state!
            sched_st, sched_radio = _locate_radio_handle_strict(page, "定时发布")
            if sched_st != "found" or sched_radio is None or _is_radio_selected(sched_radio) is not False:
                return False
            imm_st, imm_radio = _locate_radio_handle_strict(page, "立即发布")
            if imm_st != "found" or imm_radio is None or _is_radio_selected(imm_radio) is not True:
                return False
    except Exception:
        return False
    finally:
        _dispose_handle(sched_radio)
        _dispose_handle(imm_radio)
    return True


def _verify_expected_identity(page: Any, expected_uid: str, screenshot_path: str | None) -> bool:
    """Verify consistent creator identity; classify ALL verification prompts BEFORE login_expired."""
    actual_uid, _nick = _extract_creator_identity(page)
    if _check_session_guards(page, screenshot_path):
        return False
    if not _is_upload_page_trusted(page):
        shot = _save_screenshot(page, screenshot_path)
        _emit({"event": "login_expired", "has_screenshot": shot})
        return False
    if not actual_uid:
        shot = _save_screenshot(page, screenshot_path)
        _emit({"event": "login_expired", "has_screenshot": shot})
        return False
    if actual_uid != expected_uid:
        _emit({"event": "error", "error_code": "ACCOUNT_IDENTITY_MISMATCH", "has_screenshot": False})
        return False
    return True


_UPLOAD_ERROR_PHRASES: tuple[str, ...] = (
    "上传失败",
    "未上传成功",
    "上传未成功",
    "没上传成功",
    "没有上传成功",
    "上传异常",
    "上传中断",
    "格式不支持",
    "视频解析失败",
    "转码失败",
    "文件过大",
    "请删除视频重试",
    "请重新上传",
)


def _is_safe_editable_input_handle(handle: Any) -> bool:
    """P0 #1: Validate a live ElementHandle (NEVER re-resolved locator!) is a visible, enabled text/date input."""
    if handle is None:
        return False
    try:
        return bool(
            handle.evaluate(
                """(el) => {
                    if (!el || !el.isConnected) return false;
                    const style = window.getComputedStyle(el);
                    const rect = el.getBoundingClientRect();
                    if (!style || style.display === 'none' || style.visibility === 'hidden' || rect.width <= 0 || rect.height <= 0) return false;
                    if (el.tagName !== 'INPUT' && el.tagName !== 'TEXTAREA') return false;
                    if (el.disabled || el.readOnly) return false;
                    if (el.closest('button, a[href], [role="button"]')) return false;
                    if (el.tagName === 'INPUT') {
                        const t = String(el.type || 'text').toLowerCase();
                        const allowed = new Set(['', 'text', 'search', 'datetime-local', 'date', 'time']);
                        if (!allowed.has(t)) return false;
                    }
                    return true;
                }"""
            )
        )
    except Exception:
        return False


def _locate_safe_editable_input_handle(page: Any, selector: str) -> Any | None:
    """P0 #1: Return a live validated ElementHandle for a text/date input (never re-resolved on click/fill!)."""
    handle: Any = None
    try:
        handle = page.query_selector(selector)
        if handle is not None and _is_safe_editable_input_handle(handle):
            return handle
    except Exception:
        pass
    _dispose_handle(handle)
    return None


def _is_safe_editable_input(locator: Any) -> bool:
    """Backward-compatible wrapper validating the first element of a locator."""
    handle: Any = None
    try:
        if locator.count() == 0:
            return False
        handle = locator.element_handle(timeout=2000)
        return _is_safe_editable_input_handle(handle)
    except Exception:
        return False
    finally:
        _dispose_handle(handle)


def _is_desc_handle_focused(desc_handle: Any) -> bool:
    """P0 #1: Verify document.activeElement still sits inside the validated contenteditable ElementHandle."""
    if desc_handle is None:
        return False
    try:
        return bool(
            desc_handle.evaluate(
                """(el) => {
                    if (!el || !el.isConnected) return false;
                    const editable = el.isContentEditable ? el : el.querySelector('[contenteditable="true"]');
                    if (!editable || !editable.isContentEditable) return false;
                    const active = document.activeElement;
                    return !!(active && (active === editable || editable.contains(active)));
                }"""
            )
        )
    except Exception:
        return False


def _validate_and_focus_desc_handle(desc_handle: Any) -> bool:
    if desc_handle is None:
        return False
    try:
        return bool(
            desc_handle.evaluate(
                """(el) => {
                    if (!el || !el.isConnected) return false;
                    const style = window.getComputedStyle(el);
                    const rect = el.getBoundingClientRect();
                    if (!style || style.display === 'none' || style.visibility === 'hidden' || rect.width <= 0 || rect.height <= 0) return false;
                    if (el.tagName === 'BUTTON' || el.tagName === 'A') return false;
                    if (el.closest('button, a[href], [role="button"]')) return false;
                    if (el.querySelector('button, input[type="submit"], [role="button"]')) return false;
                    const editable = el.isContentEditable ? el : el.querySelector('[contenteditable="true"]');
                    if (!editable || !editable.isContentEditable) return false;
                    editable.focus();
                    const active = document.activeElement;
                    return !!(active && (active === editable || editable.contains(active)));
                }"""
            )
        )
    except Exception:
        return False


def _validate_and_focus_desc_editor(locator: Any) -> bool:
    """P0 #1: Validate and focus a contenteditable description editor."""
    handle: Any = None
    try:
        if locator.count() == 0:
            return False
        handle = locator.element_handle(timeout=2000)
        return _validate_and_focus_desc_handle(handle)
    except Exception:
        return False
    finally:
        _dispose_handle(handle)


def _has_upload_error(page: Any) -> bool:
    """P1 #2: Detect explicit & negated upload errors across split DOM child spans (element-level concatenated
    non-editable text), never skipping containers solely because they also hold hidden/file inputs!"""
    try:
        return bool(
            page.evaluate(
                """(phrases) => {
                    const isVisible = (el) => {
                        if (!el) return false;
                        const style = window.getComputedStyle(el);
                        const rect = el.getBoundingClientRect();
                        return !!style && style.display !== 'none' && style.visibility !== 'hidden'
                            && style.opacity !== '0' && rect.width > 0 && rect.height > 0;
                    };
                    const editableSelector = 'input:not([type="hidden"]):not([type="file"]), textarea, [contenteditable="true"], .zone-container';
                    const blockSelector = 'div, p, li, section, article, span, [role="alert"], [role="status"], td, dd';
                    const collectNonEditableText = (root) => {
                        const parts = [];
                        const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
                        let node;
                        while ((node = walker.nextNode())) {
                            const parentEl = node.parentElement;
                            if (!parentEl || !isVisible(parentEl)) continue;
                            if (parentEl.closest(editableSelector)) continue;
                            const v = (node.nodeValue || '').trim();
                            if (v) parts.push(v);
                        }
                        return parts.join('');
                    };
                    for (const box of document.querySelectorAll(blockSelector)) {
                        if (!isVisible(box) || box.closest(editableSelector)) continue;
                        if (box.querySelector(editableSelector)) continue;
                        const txt = collectNonEditableText(box).replace(/\\s+/g, '');
                        if (!txt || txt.length > 400) continue;
                        for (const p of phrases) {
                            if (txt.includes(p)) return true;
                        }
                    }
                    return false;
                }""",
                list(_UPLOAD_ERROR_PHRASES),
            )
        )
    except Exception:
        return False


def _collect_video_preview_srcs(page: Any) -> set[str]:
    """Snapshot any decorative/placeholder <video> sources present BEFORE uploading our file."""
    try:
        srcs = page.evaluate(
            """() => {
                const out = [];
                for (const v of document.querySelectorAll('video')) {
                    const s = String(v.currentSrc || v.src || '').trim();
                    if (s) out.push(s);
                }
                return out;
            }"""
        )
        return {str(s) for s in srcs if isinstance(s, str) and s} if isinstance(srcs, list) else set()
    except Exception:
        return set()


def evaluate_video_attachment_state(
    videos: list[dict[str, Any]],
    pre_upload_video_srcs: set[str],
    *,
    has_upload_success_text: bool,
    has_replace_video_control: bool,
) -> bool:
    """P1 #3: Confirm a REAL newly uploaded video finished loading (NEVER accepting unloaded src,
    pre-existing decorative videos, or generic retry controls!)."""
    for v in videos:
        if not isinstance(v, dict):
            continue
        if not v.get("visible"):
            continue
        src = str(v.get("src") or "").strip()
        ready_state = int(v.get("ready_state") or 0)
        vw = int(v.get("video_width") or 0)
        vh = int(v.get("video_height") or 0)
        if src and src not in pre_upload_video_srcs and ready_state >= 1 and vw > 0 and vh > 0:
            return True
    if has_upload_success_text and has_replace_video_control:
        return True
    return False


def _has_video_attachment_confirmed(page: Any, pre_upload_video_srcs: set[str]) -> bool:
    """P1 #2 & #3: Verify positive decoded new <video> preview OR EXACT upload-success status + EXACT replace-video
    button control (NEVER matching negated error messages like '视频未上传成功，请删除视频重试'!)."""
    if _has_upload_error(page):
        return False
    videos: list[dict[str, Any]] = []
    has_success = False
    has_replace = False
    try:
        snap = page.evaluate(
            """() => {
                const isVisible = (el) => {
                    if (!el) return false;
                    const style = window.getComputedStyle(el);
                    const rect = el.getBoundingClientRect();
                    return !!style && style.display !== 'none' && style.visibility !== 'hidden'
                        && style.opacity !== '0' && rect.width > 0 && rect.height > 0;
                };
                const editableSelector = 'input:not([type="hidden"]):not([type="file"]), textarea, [contenteditable="true"], .zone-container';
                const videos = [];
                for (const v of document.querySelectorAll('video')) {
                    const src = String(v.currentSrc || v.src || '').trim();
                    videos.push({
                        visible: isVisible(v),
                        src,
                        ready_state: Number(v.readyState || 0),
                        video_width: Number(v.videoWidth || 0),
                        video_height: Number(v.videoHeight || 0)
                    });
                }
                const norm = (s) => String(s || '').replace(/\\s+/g, '').replace(/[。！!.,，~～:：]+$/g, '');
                const blockSelector = 'div, p, li, section, [role="status"], [role="alert"], td, dd';
                const collectNonEditableText = (root) => {
                    const parts = [];
                    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
                    let node;
                    while ((node = walker.nextNode())) {
                        const parentEl = node.parentElement;
                        if (!parentEl || !isVisible(parentEl)) continue;
                        if (parentEl.closest(editableSelector)) continue;
                        const v = (node.nodeValue || '').trim();
                        if (v) parts.push(v);
                    }
                    return parts.join('');
                };
                // P1 #2: Require enclosing block container's FULL concatenated non-editable text to equal exact success
                // (prevents split '未' + '<span>上传成功</span>' from ever satisfying exactSuccess!)
                let exactSuccess = false;
                for (const box of document.querySelectorAll(blockSelector)) {
                    if (!isVisible(box) || box.closest(editableSelector) || box.querySelector(editableSelector)) continue;
                    const t = norm(collectNonEditableText(box));
                    if (t === '上传成功' || t === '视频上传成功') {
                        exactSuccess = true;
                        break;
                    }
                }
                let exactReplaceBtn = false;
                for (const ctrl of document.querySelectorAll('button, [role="button"], a')) {
                    if (!isVisible(ctrl) || ctrl.closest(editableSelector)) continue;
                    const t = norm(ctrl.innerText || ctrl.textContent || '');
                    if (t === '替换视频' || t === '更换视频') {
                        exactReplaceBtn = true;
                        break;
                    }
                }
                return { videos, exactSuccess, exactReplaceBtn };
            }"""
        )
        if isinstance(snap, dict):
            raw_vids = snap.get("videos")
            if isinstance(raw_vids, list):
                videos = [x for x in raw_vids if isinstance(x, dict)]
            has_success = bool(snap.get("exactSuccess"))
            has_replace = bool(snap.get("exactReplaceBtn"))
    except Exception:
        pass

    return evaluate_video_attachment_state(
        videos,
        pre_upload_video_srcs,
        has_upload_success_text=has_success,
        has_replace_video_control=has_replace,
    )


def _emit_interaction_failure(page: Any, screenshot_path: str | None, fallback_code: str) -> None:
    """P1 #4: Before emitting a generic selector/upload failure on interaction exception, ALWAYS re-run
    session & verification guards so mid-click risk modals trigger verification_required & account degradation!"""
    if _check_session_guards(page, screenshot_path):
        return
    shot = _save_screenshot(page, screenshot_path)
    _emit({"event": "error", "error_code": fallback_code, "has_screenshot": shot})


_UPLOAD_IN_PROGRESS_PHRASES: tuple[str, ...] = (
    "上传中",
    "正在上传",
    "转码中",
    "解析中",
    "处理中",
    "上传进度",
)


def _is_upload_in_progress(page: Any) -> bool:
    """P2 #2: Detect visible upload/transcoding progress text or non-100% progressbars OUTSIDE editable metadata inputs!"""
    try:
        return bool(
            page.evaluate(
                """(phrases) => {
                    const isVisible = (el) => {
                        if (!el) return false;
                        const style = window.getComputedStyle(el);
                        const rect = el.getBoundingClientRect();
                        return !!style && style.display !== 'none' && style.visibility !== 'hidden'
                            && style.opacity !== '0' && rect.width > 0 && rect.height > 0;
                    };
                    const editableSelector = 'input:not([type="hidden"]):not([type="file"]), textarea, [contenteditable="true"], .zone-container';
                    for (const bar of document.querySelectorAll('[role="progressbar"]')) {
                        if (!isVisible(bar) || bar.closest(editableSelector)) continue;
                        const now = Number(bar.getAttribute('aria-valuenow'));
                        if (Number.isNaN(now) || now < 100) return true;
                    }
                    const blockSelector = 'div, p, li, section, span, [role="status"], [role="alert"]';
                    for (const box of document.querySelectorAll(blockSelector)) {
                        if (!isVisible(box) || box.closest(editableSelector) || box.querySelector(editableSelector)) continue;
                        const parts = [];
                        const walker = document.createTreeWalker(box, NodeFilter.SHOW_TEXT);
                        let node;
                        while ((node = walker.nextNode())) {
                            const pe = node.parentElement;
                            if (!pe || !isVisible(pe) || pe.closest(editableSelector)) continue;
                            const v = (node.nodeValue || '').trim();
                            if (v) parts.push(v);
                        }
                        const txt = parts.join('').replace(/\\s+/g, '');
                        if (!txt || txt.length > 200) continue;
                        for (const p of phrases) {
                            if (txt.includes(p)) return true;
                        }
                    }
                    return false;
                }""",
                list(_UPLOAD_IN_PROGRESS_PHRASES),
            )
        )
    except Exception:
        return False


def _run_publish(req: dict[str, Any], cmd_q: queue.Queue[dict[str, Any] | None]) -> None:
    from playwright.sync_api import sync_playwright

    storage_path = Path(req["storage_path"])
    video_path = Path(req["video_path"])
    expected_video_sha256 = str(req.get("expected_video_sha256") or "").strip().lower()
    screenshot_path = req.get("screenshot_path")
    chromium_path = req.get("chromium_path")
    expected_uid = str(req["expected_platform_uid"]).strip()
    mode = str(req["mode"])
    title = str(req["title"])
    description = str(req.get("description") or "")
    hashtags = [str(h) for h in (req.get("hashtags") or [])]
    schedule_at = req.get("schedule_at")

    if not storage_path.is_file():
        _emit({"event": "login_expired", "has_screenshot": False})
        return

    with sync_playwright() as pw:
        browser = _launch_browser(pw, chromium_path)
        context = browser.new_context(storage_state=str(storage_path), viewport={"width": 1366, "height": 900}, locale="zh-CN")
        page = context.new_page()

        try:
            _emit({"event": "stage", "stage_code": "CHECKING_SESSION", "progress": 20})
            page.goto(CREATOR_UPLOAD_URL, wait_until="domcontentloaded", timeout=45_000)
            page.wait_for_timeout(2500)

            if _check_upload_page_guards(page, screenshot_path):
                return
            if not _verify_expected_identity(page, expected_uid, screenshot_path):
                return

            # 1. P1 #1 & #6: Verify private staged/packaged video SHA-256 in place (zero duplicate disk copy!),
            # then RE-VERIFY trusted upload origin + creator identity IMMEDIATELY before set_input_files!
            _emit({"event": "stage", "stage_code": "DOUYIN_UPLOADING_VIDEO", "progress": 35})
            if expected_video_sha256 and not _verify_file_sha256_in_place(video_path, expected_video_sha256):
                _emit({"event": "error", "error_code": "RELEASE_NOT_READY", "has_screenshot": False})
                return
            if _check_upload_page_guards(page, screenshot_path):
                return
            if not _verify_expected_identity(page, expected_uid, screenshot_path):
                return

            pre_upload_video_srcs = _collect_video_preview_srcs(page)
            video_input_sel = "input[type='file'][accept*='video'], input[type='file'][accept*='.mp4']"
            try:
                file_input = page.locator(video_input_sel).first
                if file_input.count() == 0:
                    _emit_interaction_failure(page, screenshot_path, "DOUYIN_SELECTOR_CHANGED")
                    return
                file_input.set_input_files(str(video_path))
            except Exception:
                _emit_interaction_failure(page, screenshot_path, "DOUYIN_UPLOAD_FAILED")
                return

            # Wait for BOTH metadata controls AND confirmed new video attachment with zero upload errors/in-progress flags
            upload_deadline = time.monotonic() + 180
            form_ready = False
            while time.monotonic() < upload_deadline:
                if _check_upload_page_guards(page, screenshot_path):
                    return
                if _has_upload_error(page):
                    shot = _save_screenshot(page, screenshot_path)
                    _emit({"event": "error", "error_code": "DOUYIN_UPLOAD_FAILED", "has_screenshot": shot})
                    return
                try:
                    title_ok = page.locator("input[placeholder*='填写作品标题'], input[placeholder*='标题']").first.is_visible()
                    desc_ok = page.locator(".zone-container, div[data-placeholder*='作品简介'], div[contenteditable='true']").first.is_visible()
                    uploading_vis = _is_upload_in_progress(page)
                    video_attached = _has_video_attachment_confirmed(page, pre_upload_video_srcs)
                    if title_ok and desc_ok and not uploading_vis and video_attached:
                        form_ready = True
                        break
                except Exception:
                    pass
                page.wait_for_timeout(1500)

            if not form_ready:
                _emit_interaction_failure(page, screenshot_path, "DOUYIN_UPLOAD_FAILED")
                return

            # 2. Fill metadata — bind exact live ElementHandles (NEVER re-resolved locators!) & verify editor focus before EVERY keystroke!
            _emit({"event": "stage", "stage_code": "DOUYIN_FILLING_METADATA", "progress": 70})
            if _check_upload_page_guards(page, screenshot_path):
                return
            expected_title = title[:30].strip()
            title_handle: Any = None
            desc_handle: Any = None
            try:
                title_handle = _locate_safe_editable_input_handle(
                    page, "input[placeholder*='填写作品标题'], input[placeholder*='标题']"
                )
                if title_handle is None:
                    _emit_interaction_failure(page, screenshot_path, "DOUYIN_SELECTOR_CHANGED")
                    return
                title_handle.fill(expected_title)
                if str(title_handle.input_value() or "").strip() != expected_title:
                    _emit_interaction_failure(page, screenshot_path, "DOUYIN_SELECTOR_CHANGED")
                    return

                desc_handle = page.query_selector(".zone-container, div[data-placeholder*='作品简介'], div[contenteditable='true']")
                if not _validate_and_focus_desc_handle(desc_handle):
                    _emit_interaction_failure(page, screenshot_path, "DOUYIN_SELECTOR_CHANGED")
                    return
                page.keyboard.press("Control+A")
                page.keyboard.press("Backspace")
                if description.strip():
                    if not _is_desc_handle_focused(desc_handle):
                        _emit_interaction_failure(page, screenshot_path, "DOUYIN_SELECTOR_CHANGED")
                        return
                    page.keyboard.type(description.strip()[:300], delay=10)
                for tag in hashtags[:5]:
                    if not _is_desc_handle_focused(desc_handle):
                        _emit_interaction_failure(page, screenshot_path, "DOUYIN_SELECTOR_CHANGED")
                        return
                    page.keyboard.type(f" #{tag}", delay=15)
                    page.wait_for_timeout(300)
                    if not _is_desc_handle_focused(desc_handle):
                        _emit_interaction_failure(page, screenshot_path, "DOUYIN_SELECTOR_CHANGED")
                        return
                    page.keyboard.press("Space")
            except Exception:
                _emit_interaction_failure(page, screenshot_path, "DOUYIN_SELECTOR_CHANGED")
                return
            finally:
                _dispose_handle(title_handle)
                _dispose_handle(desc_handle)

            if _check_upload_page_guards(page, screenshot_path):
                return

            # 3. Configure schedule if mode == 'scheduled' (live ElementHandle ONLY for BOTH radio AND date input!)
            sh_time: str | None = None
            if mode == "scheduled":
                if not schedule_at:
                    _emit({"event": "error", "error_code": "INVALID_SCHEDULE_TIME", "has_screenshot": False})
                    return
                sh_time = _format_shanghai_schedule(str(schedule_at))
                sched_radio: Any = None
                dt_handle: Any = None
                try:
                    sched_radio = _locate_schedule_radio(page)
                    if sched_radio is None:
                        _emit_interaction_failure(page, screenshot_path, "DOUYIN_SELECTOR_CHANGED")
                        return
                    sched_radio.click()
                    page.wait_for_timeout(500)
                    if _is_radio_selected(sched_radio) is not True:
                        _emit_interaction_failure(page, screenshot_path, "DOUYIN_SELECTOR_CHANGED")
                        return
                    dt_handle = _locate_safe_editable_input_handle(
                        page, "input[placeholder*='日期和时间'], input[placeholder*='选择发布时间'], .semi-datepicker-input input"
                    )
                    if dt_handle is None:
                        _emit_interaction_failure(page, screenshot_path, "DOUYIN_SELECTOR_CHANGED")
                        return
                    if not _is_safe_editable_input_handle(dt_handle):
                        _emit_interaction_failure(page, screenshot_path, "DOUYIN_SELECTOR_CHANGED")
                        return
                    dt_handle.click()
                    dt_handle.fill(sh_time)
                    page.keyboard.press("Escape")
                    dt_handle.evaluate("el => el.blur()")
                    page.wait_for_timeout(500)
                except Exception:
                    _emit_interaction_failure(page, screenshot_path, "DOUYIN_SELECTOR_CHANGED")
                    return
                finally:
                    _dispose_handle(sched_radio)
                    _dispose_handle(dt_handle)

            if _check_upload_page_guards(page, screenshot_path):
                return

            # Re-verify creator identity AFTER upload + metadata fill immediately before requesting authorization!
            if not _verify_expected_identity(page, expected_uid, screenshot_path):
                return

            # Verify ALL upload state, metadata, mode, schedule retention, and UNIQUE action button BEFORE asking for authorization!
            if not _verify_form_state_before_submit(
                page,
                mode=mode,
                expected_title=expected_title,
                description=description,
                hashtags=hashtags,
                sh_time=sh_time,
                pre_upload_video_srcs=pre_upload_video_srcs,
            ):
                _emit_interaction_failure(page, screenshot_path, "DOUYIN_SELECTOR_CHANGED")
                return

            pre_btn = _locate_action_button_handle(page, mode)
            if pre_btn is None:
                _emit_interaction_failure(page, screenshot_path, "DOUYIN_SELECTOR_CHANGED")
                return
            _dispose_handle(pre_btn)

            # 4. Pre-click two-phase authorization fence!
            _emit({"event": "stage", "stage_code": "DOUYIN_AWAITING_SUBMIT_AUTH", "progress": 85})
            _emit({"event": "submit_ready"})
            try:
                reply = cmd_q.get(timeout=30)
            except queue.Empty:
                _emit({"event": "error", "error_code": "PUBLISH_CANCELLED", "has_screenshot": False})
                return
            auth_ok, deadline_epoch = validate_submit_authorization_reply(reply)
            if not auth_ok:
                _emit({"event": "error", "error_code": "PUBLISH_CANCELLED", "has_screenshot": False})
                return

            # P1 #1: Re-verify session guards, trusted upload origin, creator UID identity, upload completion,
            # mode/schedule/metadata retention, and bind exact live ElementHandle post-authorization!
            if _check_upload_page_guards(page, screenshot_path):
                return
            if not _verify_expected_identity(page, expected_uid, screenshot_path):
                return
            if not _verify_form_state_before_submit(
                page,
                mode=mode,
                expected_title=expected_title,
                description=description,
                hashtags=hashtags,
                sh_time=sh_time,
                pre_upload_video_srcs=pre_upload_video_srcs,
            ):
                _emit_interaction_failure(page, screenshot_path, "DOUYIN_SELECTOR_CHANGED")
                return

            btn_handle = _locate_action_button_handle(page, mode)
            if btn_handle is None:
                _emit_interaction_failure(page, screenshot_path, "DOUYIN_SELECTOR_CHANGED")
                return

            try:
                # 5. Re-validate exact ElementHandle, stamp pre-click toast nodes + capture hook, & enforce deadline BEFORE click!
                pre_click_url = str(getattr(page, "url", "") or "")
                if not _is_action_button_handle_still_valid(btn_handle, mode):
                    _emit_interaction_failure(page, screenshot_path, "DOUYIN_SELECTOR_CHANGED")
                    return
                if not _stamp_pre_click_toasts(page, btn_handle=btn_handle):
                    _emit_interaction_failure(page, screenshot_path, "DOUYIN_SELECTOR_CHANGED")
                    return

                _emit({"event": "stage", "stage_code": "DOUYIN_SUBMITTING", "progress": 92})

                click_timeout_ms = 15_000
                if deadline_epoch is not None:
                    remaining_ms = int((deadline_epoch - time.time()) * 1000.0)
                    if remaining_ms <= 200:
                        _emit({"event": "error", "error_code": "DOUYIN_TIMEOUT", "has_screenshot": False})
                        return
                    click_timeout_ms = min(15_000, remaining_ms)

                try:
                    btn_handle.click(timeout=click_timeout_ms)
                except Exception:
                    _emit_interaction_failure(page, screenshot_path, "NEEDS_RECONCILIATION")
                    return
            finally:
                _dispose_handle(btn_handle)

            # Wait for explicit mode-specific post-submit confirmation — NEVER fail open when toast inspection fails!
            confirm_deadline = time.monotonic() + 45
            saw_negative_evidence = False
            while time.monotonic() < confirm_deadline:
                if _check_session_guards(page, screenshot_path):
                    return
                cur_url = str(getattr(page, "url", "") or "")
                snap_ok, all_toasts, fresh_toasts = _collect_visible_toast_snapshot(page)
                confirmed, saw_negative_evidence = evaluate_post_click_confirmation(
                    mode,
                    cur_url,
                    pre_click_url,
                    all_toasts,
                    fresh_toasts,
                    saw_negative_evidence=saw_negative_evidence,
                    toast_snapshot_ok=snap_ok,
                )
                if saw_negative_evidence:
                    break
                if confirmed:
                    _emit({"event": "publish_succeeded", "remote_item_id": None})
                    return
                page.wait_for_timeout(1000)

            shot = _save_screenshot(page, screenshot_path)
            _emit({"event": "error", "error_code": "NEEDS_RECONCILIATION", "has_screenshot": shot})
        except Exception:
            _emit_interaction_failure(page, screenshot_path, "DOUYIN_UPLOAD_FAILED")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VisionFlow isolated Douyin Playwright worker")
    parser.add_argument("--request", type=str, default="")
    parser.add_argument("--watchdog-self-test", action="store_true")
    args = parser.parse_args(argv)

    _install_linux_pdeathsig()
    cmd_q = _start_stdin_reader()

    if args.watchdog_self_test:
        sys.stdout.write("WATCHDOG_ARMED\n")
        sys.stdout.flush()
        time.sleep(60)
        return 0

    if not args.request:
        _emit({"event": "error", "error_code": "DOUYIN_UPLOAD_FAILED", "has_screenshot": False})
        return 2

    req = json.loads(Path(args.request).read_text(encoding="utf-8"))
    op = str(req.get("operation") or "").strip()
    try:
        if op == "login":
            _run_login(req)
        elif op == "verify":
            _run_verify(req)
        elif op == "publish":
            _run_publish(req, cmd_q)
        else:
            _emit({"event": "error", "error_code": "DOUYIN_UPLOAD_FAILED", "has_screenshot": False})
            return 2
        return 0
    except ModuleNotFoundError:
        _emit({"event": "error", "error_code": "DOUYIN_RUNTIME_UNAVAILABLE", "has_screenshot": False})
        return 1
    except Exception:
        _emit({"event": "error", "error_code": "DOUYIN_UPLOAD_FAILED", "has_screenshot": False})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
