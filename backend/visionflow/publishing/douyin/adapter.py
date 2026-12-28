from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from visionflow.config import _atomic_write_text
from visionflow.publishing.douyin.runtime import build_scrubbed_worker_env, terminate_process_group
from visionflow.publishing.models import PUBLISH_STAGE_CODES, SAFE_PUBLISH_ERROR_MESSAGES

MAX_IPC_LINE_BYTES = 16 * 1024  # 16 KiB
MAX_STDERR_BYTES = 32 * 1024  # 32 KiB
PROTOCOL_VERSION = 1
logger = logging.getLogger("uvicorn.error")
_STRICT_DIAG_LINE_RE = re.compile(r"^\[VF_SAFE_DIAG\] [a-z_]+=[a-z0-9_]+(?: [a-z_]+=[a-z0-9_]+){0,8}$")


@dataclass
class WorkerCallbacks:
    on_spawn: Callable[[int, int | None], None] | None = None
    on_stage: Callable[[str, int], None] | None = None
    on_qr_ready: Callable[[], None] | None = None
    on_scanned: Callable[[], None] | None = None
    on_submit_ready: Callable[[], bool | float | None] | None = None


@dataclass
class WorkerResult:
    ok: bool
    event: str
    error_code: str | None = None
    platform_uid: str | None = None
    platform_nickname: str | None = None
    account_status: str | None = None
    remote_item_id: str | None = None
    has_screenshot: bool = False
    authorized: bool = False
    terminated: bool = True
    extra: dict[str, Any] = field(default_factory=dict)


class DouyinWorkerAdapter(Protocol):
    def run_operation(
        self,
        *,
        operation: str,
        request_payload: dict[str, Any],
        request_dir: Path,
        timeout_sec: int,
        callbacks: WorkerCallbacks | None = None,
        cancel_event: threading.Event | None = None,
    ) -> WorkerResult: ...


class SubprocessDouyinAdapter:
    """Runs isolated short-lived Douyin Playwright worker_cli subprocesses with strict protocol v1 IPC."""

    def __init__(self, *, worker_cmd_override: list[str] | None = None) -> None:
        self._worker_cmd_override = list(worker_cmd_override) if worker_cmd_override else None

    def _build_cmd(self, req_path: Path) -> list[str]:
        if self._worker_cmd_override is not None:
            return [*self._worker_cmd_override, "--request", str(req_path)]
        return [sys.executable, "-m", "visionflow.publishing.douyin.worker_cli", "--request", str(req_path)]

    def run_operation(
        self,
        *,
        operation: str,
        request_payload: dict[str, Any],
        request_dir: Path,
        timeout_sec: int,
        callbacks: WorkerCallbacks | None = None,
        cancel_event: threading.Event | None = None,
    ) -> WorkerResult:
        cb = callbacks or WorkerCallbacks()
        request_dir.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            try:
                os.chmod(request_dir, 0o700)
            except OSError:
                pass
        req_path = request_dir / f"req_{uuid.uuid4().hex[:10]}.json"
        _atomic_write_text(
            req_path,
            json.dumps(request_payload, ensure_ascii=False, separators=(",", ":")),
            mode=0o600,
        )

        worker_run_id = str(request_payload.get("worker_run_id") or "").strip() or None
        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "env": build_scrubbed_worker_env(worker_run_id=worker_run_id),
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_kwargs["start_new_session"] = True

        proc: subprocess.Popen[bytes] | None = None
        err_thread: threading.Thread | None = None
        authorized = False
        timed_out = threading.Event()
        cancelled_triggered = threading.Event()
        stop_watch = threading.Event()
        stderr_chunks: list[bytes] = []
        result: WorkerResult | None = None

        def _drain_stderr(pipe: Any) -> None:
            total = 0
            try:
                while True:
                    chunk = pipe.read(4096)
                    if not chunk:
                        break
                    if total < MAX_STDERR_BYTES:
                        take = chunk[: MAX_STDERR_BYTES - total]
                        stderr_chunks.append(take)
                        total += len(take)
            except Exception:
                pass

        def _protocol_error(default_err: str) -> WorkerResult:
            return WorkerResult(
                ok=False,
                event="error",
                error_code="NEEDS_RECONCILIATION" if authorized else default_err,
                authorized=authorized,
                terminated=False,
            )

        try:
            proc = subprocess.Popen(self._build_cmd(req_path), **popen_kwargs)
            pgid = proc.pid if os.name != "nt" else None
            if cb.on_spawn is not None:
                cb.on_spawn(proc.pid, pgid)

            err_thread = threading.Thread(target=_drain_stderr, args=(proc.stderr,), daemon=True)
            err_thread.start()

            def _watchdog() -> None:
                deadline = max(1.0, float(timeout_sec))
                elapsed = 0.0
                while not stop_watch.wait(0.15):
                    elapsed += 0.15
                    if cancel_event is not None and cancel_event.is_set() and not authorized:
                        cancelled_triggered.set()
                        terminate_process_group(proc, pgid=pgid, wait_sec=2.0)
                        return
                    if elapsed >= deadline:
                        timed_out.set()
                        terminate_process_group(proc, pgid=pgid, wait_sec=2.0)
                        return

            watch_thread = threading.Thread(target=_watchdog, daemon=True)
            watch_thread.start()

            last_seq = 0
            assert proc.stdout is not None and proc.stdin is not None
            default_err = "DOUYIN_UPLOAD_FAILED" if operation == "publish" else "DOUYIN_TIMEOUT"

            while True:
                raw_line = proc.stdout.readline(MAX_IPC_LINE_BYTES + 1)
                if not raw_line:
                    break
                if len(raw_line) > MAX_IPC_LINE_BYTES or (
                    len(raw_line) == MAX_IPC_LINE_BYTES and not raw_line.endswith(b"\n")
                ):
                    result = _protocol_error(default_err)
                    break
                try:
                    msg = json.loads(raw_line.decode("utf-8"))
                except Exception:
                    result = _protocol_error(default_err)
                    break
                if not isinstance(msg, dict):
                    result = _protocol_error(default_err)
                    break
                ver = msg.get("v")
                # P1 #7: Strictly reject JSON bool (True == 1 in Python!) for protocol version!
                if isinstance(ver, bool) or not isinstance(ver, int) or ver != PROTOCOL_VERSION:
                    result = _protocol_error(default_err)
                    break
                seq = msg.get("seq")
                if not isinstance(seq, int) or isinstance(seq, bool) or seq <= last_seq:
                    result = _protocol_error(default_err)
                    break
                last_seq = seq
                ev_raw = msg.get("event")
                if not isinstance(ev_raw, str) or not ev_raw.strip():
                    result = _protocol_error(default_err)
                    break
                ev = ev_raw.strip()

                if ev == "stage":
                    if operation != "publish":
                        result = _protocol_error(default_err)
                        break
                    sc = msg.get("stage_code")
                    prog = msg.get("progress")
                    if (
                        not isinstance(sc, str)
                        or sc.strip() not in PUBLISH_STAGE_CODES
                        or not isinstance(prog, int)
                        or isinstance(prog, bool)
                        or prog < 0
                        or prog > 99
                    ):
                        result = _protocol_error(default_err)
                        break
                    if cb.on_stage is not None:
                        cb.on_stage(sc.strip(), prog)
                elif ev == "qr_ready":
                    if operation != "login":
                        result = _protocol_error(default_err)
                        break
                    if cb.on_qr_ready is not None:
                        cb.on_qr_ready()
                elif ev == "scanned":
                    if operation != "login":
                        result = _protocol_error(default_err)
                        break
                    if cb.on_scanned is not None:
                        cb.on_scanned()
                elif ev == "submit_ready":
                    if operation != "publish" or authorized:
                        result = _protocol_error(default_err)
                        break
                    auth_ret: bool | float | None = False
                    if cb.on_submit_ready is not None and not (cancel_event and cancel_event.is_set()):
                        auth_ret = cb.on_submit_ready()
                    allow = bool(auth_ret)
                    if allow:
                        authorized = True
                        reply_obj: dict[str, Any] = {"v": PROTOCOL_VERSION, "cmd": "submit_authorized"}
                        if isinstance(auth_ret, (int, float)) and not isinstance(auth_ret, bool) and auth_ret > 0:
                            reply_obj["deadline_epoch"] = float(auth_ret)
                        cmd_line = json.dumps(reply_obj) + "\n"
                    else:
                        cmd_line = json.dumps({"v": PROTOCOL_VERSION, "cmd": "abort"}) + "\n"
                    try:
                        proc.stdin.write(cmd_line.encode("utf-8"))
                        proc.stdin.flush()
                    except Exception:
                        result = WorkerResult(
                            ok=False,
                            event="error",
                            error_code="NEEDS_RECONCILIATION" if authorized else "PUBLISH_CANCELLED",
                            authorized=authorized,
                            terminated=False,
                        )
                        break
                elif ev == "login_succeeded":
                    if operation != "login":
                        result = _protocol_error(default_err)
                        break
                    raw_uid = msg.get("platform_uid")
                    raw_nick = msg.get("platform_nickname")
                    if not isinstance(raw_uid, str) or (raw_nick is not None and not isinstance(raw_nick, str)):
                        result = _protocol_error(default_err)
                        break
                    uid = raw_uid.strip()
                    nick = raw_nick.strip() or None if isinstance(raw_nick, str) else None
                    if not uid:
                        result = WorkerResult(ok=False, event="error", error_code="DOUYIN_LOGIN_EXPIRED", terminated=False)
                    else:
                        result = WorkerResult(
                            ok=True,
                            event="login_succeeded",
                            platform_uid=uid,
                            platform_nickname=nick,
                            terminated=False,
                        )
                    break
                elif ev == "verify_result":
                    if operation != "verify":
                        result = _protocol_error(default_err)
                        break
                    raw_st = msg.get("account_status")
                    raw_uid = msg.get("platform_uid")
                    raw_nick = msg.get("platform_nickname")
                    raw_shot = msg.get("has_screenshot", False)
                    if (
                        not isinstance(raw_st, str)
                        or raw_st.strip() not in ("ready", "expired", "needs_verification")
                        or (raw_uid is not None and not isinstance(raw_uid, str))
                        or (raw_nick is not None and not isinstance(raw_nick, str))
                        or not isinstance(raw_shot, bool)
                    ):
                        result = _protocol_error(default_err)
                        break
                    result = WorkerResult(
                        ok=True,
                        event="verify_result",
                        account_status=raw_st.strip(),
                        platform_uid=raw_uid.strip() or None if isinstance(raw_uid, str) else None,
                        platform_nickname=raw_nick.strip() or None if isinstance(raw_nick, str) else None,
                        has_screenshot=raw_shot,
                        terminated=False,
                    )
                    break
                elif ev == "publish_succeeded":
                    if operation != "publish" or not authorized:
                        result = _protocol_error(default_err)
                        break
                    if "remote_item_id" not in msg:
                        result = _protocol_error(default_err)
                        break
                    raw_rid = msg.get("remote_item_id")
                    if raw_rid is not None and not isinstance(raw_rid, str):
                        # Malformed terminal IPC post-authorization MUST fail closed to NEEDS_RECONCILIATION!
                        result = _protocol_error(default_err)
                        break
                    rid = raw_rid.strip() or None if isinstance(raw_rid, str) else None
                    result = WorkerResult(
                        ok=True,
                        event="publish_succeeded",
                        remote_item_id=rid,
                        authorized=True,
                        terminated=False,
                    )
                    break
                elif ev == "verification_required":
                    raw_shot = msg.get("has_screenshot", False)
                    if not isinstance(raw_shot, bool):
                        result = _protocol_error(default_err)
                        break
                    result = WorkerResult(
                        ok=False,
                        event="verification_required",
                        error_code="NEEDS_RECONCILIATION" if authorized else "DOUYIN_VERIFICATION_REQUIRED",
                        has_screenshot=raw_shot,
                        authorized=authorized,
                        terminated=False,
                    )
                    break
                elif ev == "login_expired":
                    raw_shot = msg.get("has_screenshot", False)
                    if not isinstance(raw_shot, bool):
                        result = _protocol_error(default_err)
                        break
                    result = WorkerResult(
                        ok=False,
                        event="login_expired",
                        error_code="NEEDS_RECONCILIATION" if authorized else "DOUYIN_LOGIN_EXPIRED",
                        has_screenshot=raw_shot,
                        authorized=authorized,
                        terminated=False,
                    )
                    break
                elif ev == "error":
                    raw_code_val = msg.get("error_code")
                    raw_shot = msg.get("has_screenshot", False)
                    if not isinstance(raw_code_val, str) or not isinstance(raw_shot, bool):
                        result = _protocol_error(default_err)
                        break
                    raw_code = raw_code_val.strip()
                    safe_code = raw_code if raw_code in SAFE_PUBLISH_ERROR_MESSAGES else default_err
                    if authorized:
                        safe_code = "NEEDS_RECONCILIATION"
                    result = WorkerResult(
                        ok=False,
                        event="error",
                        error_code=safe_code,
                        has_screenshot=raw_shot,
                        authorized=authorized,
                        terminated=False,
                    )
                    break
                else:
                    # Unknown event name MUST fail closed immediately (never ignored!)
                    result = _protocol_error(default_err)
                    break

            if result is None:
                if cancelled_triggered.is_set() and not authorized:
                    result = WorkerResult(ok=False, event="error", error_code="PUBLISH_CANCELLED", authorized=False, terminated=False)
                elif timed_out.is_set():
                    result = WorkerResult(
                        ok=False,
                        event="error",
                        error_code="NEEDS_RECONCILIATION" if authorized else "DOUYIN_TIMEOUT",
                        authorized=authorized,
                        terminated=False,
                    )
                else:
                    result = _protocol_error(default_err)
        finally:
            stop_watch.set()
            reaped = True
            if proc is not None:
                try:
                    reaped = bool(terminate_process_group(proc, pgid=(proc.pid if os.name != "nt" else None), wait_sec=2.0))
                except Exception:
                    reaped = False
            if err_thread is not None:
                try:
                    err_thread.join(timeout=0.5)
                except Exception:
                    pass
            # P1 #4: Never let cleanup or diagnostic logging exceptions discard an already-received WorkerResult!
            try:
                req_path.unlink(missing_ok=True)
            except Exception:
                pass
            if stderr_chunks:
                try:
                    raw_err_text = b"".join(stderr_chunks).decode("utf-8", errors="replace")
                    for line in raw_err_text.splitlines():
                        stripped = line.strip()
                        if _STRICT_DIAG_LINE_RE.match(stripped):
                            logger.info("%s", stripped[:200])
                except Exception:
                    pass

        assert result is not None
        result.terminated = reaped
        return result
