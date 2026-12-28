from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from visionflow.config import AppConfig
from visionflow.db.database import new_id, utc_now_iso
from visionflow.db.repositories import Repository
from visionflow.errors import ApiError
from visionflow.jobs.events import EventBus
from visionflow.media.thumbnails import file_sha256, safe_resolve_under
from visionflow.publishing.douyin.adapter import DouyinWorkerAdapter, SubprocessDouyinAdapter, WorkerCallbacks
from visionflow.publishing.douyin.runtime import (
    detect_douyin_runtime,
    is_verified_worker_pid_alive,
    terminate_process_group,
    validate_artifact_png,
)
from visionflow.publishing.douyin.session_import import parse_imported_douyin_session
from visionflow.publishing.models import (
    CANCELLABLE_PUBLISH_STATUSES,
    project_publish_account_public,
    project_publish_job_public,
    safe_publish_error_text,
    safe_stage_text,
)
from visionflow.publishing.packager import PackageError, ensure_douyin_disk_space, package_video_for_douyin
from visionflow.publishing.provenance import verify_publishable_release

MIN_SCHEDULE_LEAD_MINUTES = 125
MAX_SCHEDULE_LEAD_DAYS = 14
LOGIN_SESSION_RETENTION_SEC = 600.0
SCREENSHOT_RETENTION_DAYS = 7


def parse_and_normalize_schedule_at(raw: str) -> str:
    """Deterministic (clock-independent) ISO-8601 parser requiring explicit tz offset and minute alignment."""
    text = str(raw or "").strip()
    if not text:
        raise ApiError(422, "INVALID_SCHEDULE_TIME", safe_publish_error_text("INVALID_SCHEDULE_TIME") or "Invalid schedule time.")
    try:
        iso = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
        dt = datetime.fromisoformat(iso)
    except ValueError as exc:
        raise ApiError(422, "INVALID_SCHEDULE_TIME", safe_publish_error_text("INVALID_SCHEDULE_TIME") or "Invalid schedule time.") from exc
    if dt.tzinfo is None:
        raise ApiError(422, "INVALID_SCHEDULE_TIME", "Schedule time must include an explicit timezone offset or Z.")
    if dt.second != 0 or dt.microsecond != 0:
        raise ApiError(422, "INVALID_SCHEDULE_TIME", "Schedule time must be aligned to whole minutes (seconds=00).")
    dt_utc = dt.astimezone(timezone.utc)
    if dt_utc.second != 0 or dt_utc.microsecond != 0:
        raise ApiError(422, "INVALID_SCHEDULE_TIME", "Schedule time must be aligned to whole minutes (seconds=00).")
    return dt_utc.strftime("%Y-%m-%dT%H:%M:00Z")


def validate_schedule_window(canonical_utc: str, *, now_utc: datetime | None = None, code: str = "INVALID_SCHEDULE_TIME") -> None:
    """Validate inclusive schedule bounds [now + 125m, now + 14d] against server UTC clock."""
    now = now_utc or datetime.now(timezone.utc)
    dt = datetime.fromisoformat(canonical_utc.replace("Z", "+00:00")).astimezone(timezone.utc)
    low = now + timedelta(minutes=MIN_SCHEDULE_LEAD_MINUTES)
    high = now + timedelta(days=MAX_SCHEDULE_LEAD_DAYS)
    if dt < low or dt > high:
        status = 422 if code == "INVALID_SCHEDULE_TIME" else 409
        raise ApiError(status, code, safe_publish_error_text(code) or "Invalid schedule window.")


@dataclass
class _LoginSession:
    id: str
    target_account_id: str | None
    account_id: str | None
    label: str
    status: str  # starting|qr_ready|scanned|succeeded|expired|failed|cancelled
    qr_path: Path
    qr_seq: int = 0
    qr_updated_at: str | None = None
    expires_at: str = ""
    error_code: str | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    commit_lock: threading.Lock = field(default_factory=threading.Lock)
    finished_at_mono: float | None = None

    def to_dto(self) -> dict[str, Any]:
        qr_url = (
            f"/api/publish/douyin/login-sessions/{self.id}/qr?v={self.qr_seq}"
            if self.status in ("qr_ready", "scanned") and self.qr_seq > 0 and self.qr_path.is_file()
            else None
        )
        return {
            "id": self.id,
            "account_id": self.account_id,
            "label": self.label,
            "status": self.status,
            "qr_url": qr_url,
            "qr_updated_at": self.qr_updated_at,
            "expires_at": self.expires_at,
            "error_code": self.error_code,
            "error": safe_publish_error_text(self.error_code),
        }


class PublishManager:
    """Supervised Douyin publishing orchestrator with per-account locks, pre-click CAS fence, and orphan GC."""

    def __init__(
        self,
        config: AppConfig,
        repo: Repository,
        event_bus: EventBus,
        *,
        owner_id: str,
        adapter: DouyinWorkerAdapter | None = None,
        enabled: bool = True,
        lease_ttl_sec: float = 60.0,
    ) -> None:
        self.config = config
        self.repo = repo
        self.event_bus = event_bus
        self.owner_id = owner_id
        self.adapter: DouyinWorkerAdapter = adapter or SubprocessDouyinAdapter()
        self.enabled = enabled
        self.lease_ttl_sec = max(5.0, float(lease_ttl_sec))

        self._state_lock = threading.Lock()
        self._uid_bind_lock = threading.Lock()
        self._max_browser_concurrency = max(1, int(config.douyin_max_concurrency))
        self._browser_sem = threading.BoundedSemaphore(self._max_browser_concurrency)
        self._active_browser_sessions = 0
        self._active_account_ops: set[str] = set()
        self._account_locks: dict[str, threading.Lock] = {}
        self._login_sessions: dict[str, _LoginSession] = {}
        self._job_cancels: dict[str, threading.Event] = {}
        self._job_ffmpeg_procs: dict[str, subprocess.Popen[Any] | None] = {}
        self._pending_publishes: set[str] = set()
        self._shutting_down = threading.Event()
        self._pool = ThreadPoolExecutor(
            max_workers=max(2, config.douyin_max_concurrency + 1),
            thread_name_prefix="vf-publish",
        )
        # P0 #3 & P1 #6: Run periodic lease-aware orphan sweep ONLY when auth is configured & enabled!
        self._sweep_thread: threading.Thread | None = None
        if enabled and config.auth_required:
            self._sweep_thread = threading.Thread(
                target=self._periodic_orphan_sweep,
                daemon=True,
                name="vf-publish-sweep",
            )
            self._sweep_thread.start()

    def _periodic_orphan_sweep(self) -> None:
        interval = max(2.0, self.lease_ttl_sec / 3.0)
        while not self._shutting_down.wait(interval):
            if not self.config.auth_required:
                continue
            try:
                self.converge_orphaned_publishes_and_gc(startup=False)
            except Exception:
                pass

    def _emit(self, event: str, payload: dict[str, Any]) -> None:
        # P0 #3: Fail-closed egress gate — NEVER disclose publishing DTOs over SSE when auth is unconfigured!
        if not self.config.auth_required:
            return
        self.event_bus.publish(event, payload)

    @staticmethod
    def _safe_unlink(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except Exception:
            pass

    @staticmethod
    def _safe_rmtree(path: Path) -> None:
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass

    def _replace_cred_file_with_backup(self, src_path: Path, dest_abs: Path) -> tuple[bool, bytes | None]:
        """Atomically replace dest_abs from src_path (0600) while returning prior state for rollback on DB commit failure."""
        dest_abs.parent.mkdir(parents=True, exist_ok=True)
        existed = dest_abs.is_file()
        prev_bytes = dest_abs.read_bytes() if existed else None
        if os.name != "nt":
            os.chmod(src_path, 0o600)
        os.replace(src_path, dest_abs)
        if os.name != "nt":
            try:
                os.chmod(dest_abs, 0o600)
            except Exception:
                self._restore_cred_backup(dest_abs, existed, prev_bytes)
                raise
        return existed, prev_bytes

    def _restore_cred_backup(self, dest_abs: Path, existed: bool, prev_bytes: bytes | None) -> None:
        try:
            if not existed:
                dest_abs.unlink(missing_ok=True)
                return
            if prev_bytes is not None:
                tmp = dest_abs.parent / f".{dest_abs.name}.rollback.tmp"
                flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
                if hasattr(os, "O_BINARY"):
                    flags |= os.O_BINARY
                fd = os.open(str(tmp), flags, 0o600)
                with os.fdopen(fd, "wb") as fh:
                    fh.write(prev_bytes)
                    fh.flush()
                    os.fsync(fh.fileno())
                if os.name != "nt":
                    os.chmod(tmp, 0o600)
                os.replace(tmp, dest_abs)
                if os.name != "nt":
                    os.chmod(dest_abs, 0o600)
        except Exception:
            pass

    def _acquire_db_lock(self, lock_key: str, *, ttl_sec: float = 900.0) -> str | None:
        """P1 #7: SQLite-backed cross-owner lock shared across peer PublishManager instances."""
        now_ts = time.time()
        lease_cutoff = now_ts - self.lease_ttl_sec
        token = new_id("lck")
        try:
            with self.repo.db.transaction() as conn:
                conn.execute(
                    """
                    DELETE FROM publish_locks
                    WHERE lock_key = ?
                      AND (
                        expires_at < ?
                        OR owner_id IN (SELECT owner_id FROM worker_leases WHERE heartbeat_at < ?)
                      )
                    """,
                    (lock_key, now_ts, lease_cutoff),
                )
                cur = conn.execute(
                    "INSERT OR IGNORE INTO publish_locks(lock_key, owner_id, holder_token, expires_at) VALUES (?, ?, ?, ?)",
                    (lock_key, self.owner_id, token, now_ts + max(10.0, float(ttl_sec))),
                )
                return token if cur.rowcount == 1 else None
        except Exception:
            return None

    def _renew_db_lock(self, lock_key: str, holder_token: str | None, *, ttl_sec: float = 900.0) -> bool:
        """P1 #4 & #5: Extend active SQLite cross-owner lock lease; return True ONLY if we still hold the token."""
        if not holder_token:
            return False
        try:
            with self.repo.db.transaction() as conn:
                cur = conn.execute(
                    "UPDATE publish_locks SET expires_at = ? WHERE lock_key = ? AND holder_token = ?",
                    (time.time() + max(10.0, float(ttl_sec)), lock_key, holder_token),
                )
                return cur.rowcount == 1
        except Exception:
            return False

    def _release_db_lock(self, lock_key: str, holder_token: str | None) -> None:
        if not holder_token:
            return
        try:
            with self.repo.db.transaction() as conn:
                conn.execute(
                    "DELETE FROM publish_locks WHERE lock_key = ? AND holder_token = ?",
                    (lock_key, holder_token),
                )
        except Exception:
            pass

    def _get_account_lock(self, account_id: str) -> threading.Lock:
        with self._state_lock:
            lock = self._account_locks.get(account_id)
            if lock is None:
                lock = threading.Lock()
                self._account_locks[account_id] = lock
            return lock

    def _try_acquire_account(
        self,
        account_id: str,
        *,
        ttl_sec: float = 900.0,
    ) -> tuple[threading.Lock, str] | None:
        """Non-blocking unified per-account lock serialized across BOTH local threads AND peer SQLite managers."""
        lock = self._get_account_lock(account_id)
        if not lock.acquire(blocking=False):
            return None
        with self._state_lock:
            if account_id in self._active_account_ops:
                lock.release()
                return None
            self._active_account_ops.add(account_id)
        db_token = self._acquire_db_lock(f"account:{account_id}", ttl_sec=ttl_sec)
        if db_token is None:
            with self._state_lock:
                self._active_account_ops.discard(account_id)
            lock.release()
            return None
        return lock, db_token

    def _release_account(self, account_id: str, handle: tuple[threading.Lock, str] | None) -> None:
        if handle is None:
            return
        lock, db_token = handle
        self._release_db_lock(f"account:{account_id}", db_token)
        with self._state_lock:
            self._active_account_ops.discard(account_id)
        lock.release()

    def _try_acquire_browser_slot(self, *, ttl_sec: float = 900.0) -> tuple[int, str] | None:
        """P1 #7: Acquire BOTH local semaphore permit AND a global SQLite browser slot across peers."""
        if not self._browser_sem.acquire(blocking=False):
            return None
        now_ts = time.time()
        lease_cutoff = now_ts - self.lease_ttl_sec
        token = new_id("bsl")
        chosen_slot: int | None = None
        try:
            with self.repo.db.transaction() as conn:
                conn.execute(
                    """
                    DELETE FROM publish_locks
                    WHERE lock_key LIKE 'browser_slot:%'
                      AND (
                        expires_at < ?
                        OR owner_id IN (SELECT owner_id FROM worker_leases WHERE heartbeat_at < ?)
                      )
                    """,
                    (now_ts, lease_cutoff),
                )
                for idx in range(self._max_browser_concurrency):
                    cur = conn.execute(
                        "INSERT OR IGNORE INTO publish_locks(lock_key, owner_id, holder_token, expires_at) VALUES (?, ?, ?, ?)",
                        (f"browser_slot:{idx}", self.owner_id, token, now_ts + max(10.0, float(ttl_sec))),
                    )
                    if cur.rowcount == 1:
                        chosen_slot = idx
                        break
        except Exception:
            chosen_slot = None
        if chosen_slot is None:
            self._browser_sem.release()
            return None
        with self._state_lock:
            self._active_browser_sessions += 1
        return chosen_slot, token

    def _release_browser_slot(self, slot: tuple[int, str] | None) -> None:
        if slot is None:
            return
        slot_idx, token = slot
        self._release_db_lock(f"browser_slot:{slot_idx}", token)
        with self._state_lock:
            self._active_browser_sessions = max(0, self._active_browser_sessions - 1)
        self._browser_sem.release()

    def _prune_old_login_sessions_locked(self) -> None:
        now_m = time.monotonic()
        stale = [
            sid
            for sid, sess in self._login_sessions.items()
            if sess.finished_at_mono is not None and (now_m - sess.finished_at_mono) > LOGIN_SESSION_RETENTION_SEC
        ]
        for sid in stale:
            self._login_sessions.pop(sid, None)

    def capabilities(self) -> dict[str, Any]:
        """Three-state capability descriptor enforcing fail-closed auth boundary (R2-P0-01)."""
        if not self.config.auth_required:
            return {
                "douyin_enabled": self.config.douyin_enabled,
                "auth_configured": False,
                "effective_enabled": False,
                "playwright_available": False,
                "chromium_available": False,
                "max_concurrency": self.config.douyin_max_concurrency,
                "active_browser_sessions": 0,
                "disabled_reason": "AUTH_REQUIRED",
            }
        pw_ok, chr_ok, _chr_path = detect_douyin_runtime(self.config)
        # When an injected test adapter is provided, treat runtime as available if enabled
        if not isinstance(self.adapter, SubprocessDouyinAdapter):
            pw_ok = True
            chr_ok = True
        with self._state_lock:
            active = self._active_browser_sessions
        if not self.config.douyin_enabled:
            return {
                "douyin_enabled": False,
                "auth_configured": True,
                "effective_enabled": False,
                "playwright_available": pw_ok,
                "chromium_available": chr_ok,
                "max_concurrency": self.config.douyin_max_concurrency,
                "active_browser_sessions": active,
                "disabled_reason": "FEATURE_DISABLED",
            }
        return {
            "douyin_enabled": True,
            "auth_configured": True,
            "effective_enabled": True,
            "playwright_available": pw_ok,
            "chromium_available": chr_ok,
            "max_concurrency": self.config.douyin_max_concurrency,
            "active_browser_sessions": active,
            "disabled_reason": None,
        }

    def require_auth_configured(self) -> None:
        if not self.config.auth_required:
            raise ApiError(503, "DOUYIN_AUTH_REQUIRED", safe_publish_error_text("DOUYIN_AUTH_REQUIRED") or "Auth required.")

    def require_execution_ready(self, *, require_runtime: bool = True) -> str | None:
        self.require_auth_configured()
        if not self.config.douyin_enabled:
            raise ApiError(503, "DOUYIN_DISABLED", safe_publish_error_text("DOUYIN_DISABLED") or "Douyin disabled.")
        if not require_runtime or not isinstance(self.adapter, SubprocessDouyinAdapter):
            return self.config.douyin_chromium_path
        pw_ok, chr_ok, chr_path = detect_douyin_runtime(self.config)
        if not pw_ok or not chr_ok:
            raise ApiError(
                503,
                "DOUYIN_RUNTIME_UNAVAILABLE",
                safe_publish_error_text("DOUYIN_RUNTIME_UNAVAILABLE") or "Runtime unavailable.",
            )
        return chr_path

    # ---------- QR Login Sessions ----------

    def start_login_session(self, *, label: str | None = None, account_id: str | None = None) -> dict[str, Any]:
        chromium_path = self.require_execution_ready(require_runtime=True)
        target_acc: dict[str, Any] | None = None
        if account_id:
            with self.repo.db.read() as conn:
                target_acc = self.repo.get_publish_account_raw(account_id, conn=conn)
                if target_acc is None:
                    raise ApiError(404, "ACCOUNT_NOT_FOUND", safe_publish_error_text("ACCOUNT_NOT_FOUND") or "Not found.")
                if self.repo.unresolved_publish_ids_for_account(account_id, conn=conn):
                    raise ApiError(409, "ACCOUNT_BUSY", safe_publish_error_text("ACCOUNT_BUSY") or "Account busy.")

        acct_lock: tuple[threading.Lock, str] | None = None
        if account_id:
            acct_lock = self._try_acquire_account(account_id, ttl_sec=float(self.config.douyin_login_timeout_sec) + 60.0)
            if acct_lock is None:
                raise ApiError(409, "ACCOUNT_BUSY", safe_publish_error_text("ACCOUNT_BUSY") or "Account busy.")

        with self._state_lock:
            self._prune_old_login_sessions_locked()
        browser_slot = self._try_acquire_browser_slot(ttl_sec=float(self.config.douyin_login_timeout_sec) + 60.0)
        if browser_slot is None:
            if account_id and acct_lock is not None:
                self._release_account(account_id, acct_lock)
            raise ApiError(409, "BROWSER_BUSY", safe_publish_error_text("BROWSER_BUSY") or "Browser busy.")

        sid = new_id("dls")
        sess_dir = self.config.publish_tmp_dir / f"login_{sid}"
        qr_path = sess_dir / "qr.png"
        tmp_storage = self.config.douyin_secrets_dir / f".tmp_{sid}.json"
        worker_started = False
        try:
            sess_dir.mkdir(parents=True, exist_ok=True)
            if os.name != "nt":
                os.chmod(sess_dir, 0o700)
            exp_dt = datetime.now(timezone.utc) + timedelta(seconds=self.config.douyin_login_timeout_sec)
            eff_label = (label or "").strip() or (str(target_acc["label"]) if target_acc else "抖音个人号")

            sess = _LoginSession(
                id=sid,
                target_account_id=account_id,
                account_id=account_id,
                label=eff_label[:60],
                status="starting",
                qr_path=qr_path,
                expires_at=exp_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            )
            with self._state_lock:
                self._login_sessions[sid] = sess

            def _worker() -> None:
                try:
                    def _on_qr() -> None:
                        try:
                            validate_artifact_png(qr_path, self.config.publish_tmp_dir)
                        except ValueError:
                            return
                        with self._state_lock:
                            if sess.status in ("starting", "qr_ready"):
                                sess.status = "qr_ready"
                                sess.qr_seq += 1
                                sess.qr_updated_at = utc_now_iso()

                    def _on_scanned() -> None:
                        with self._state_lock:
                            if sess.status in ("starting", "qr_ready"):
                                sess.status = "scanned"

                    res = self.adapter.run_operation(
                        operation="login",
                        request_payload={
                            "operation": "login",
                            "qr_path": str(qr_path),
                            "storage_output_path": str(tmp_storage),
                            "timeout_sec": self.config.douyin_login_timeout_sec,
                            "chromium_path": chromium_path,
                        },
                        request_dir=sess_dir,
                        timeout_sec=self.config.douyin_login_timeout_sec + 15,
                        callbacks=WorkerCallbacks(on_qr_ready=_on_qr, on_scanned=_on_scanned),
                        cancel_event=sess.cancel_event,
                    )

                    if sess.cancel_event.is_set():
                        with sess.commit_lock, self._state_lock:
                            sess.status = "cancelled"
                            sess.error_code = None
                        return

                    if res.ok and res.event == "login_succeeded" and res.platform_uid and tmp_storage.is_file():
                        try:
                            parsed_st = json.loads(tmp_storage.read_text(encoding="utf-8"))
                            if not isinstance(parsed_st, dict):
                                raise ValueError("invalid storage_state")
                        except Exception:
                            with sess.commit_lock, self._state_lock:
                                if sess.status != "cancelled":
                                    sess.status = "failed"
                                    sess.error_code = "DOUYIN_LOGIN_EXPIRED"
                            return

                        uid = res.platform_uid.strip()
                        nick = res.platform_nickname
                        # Serialize cancel vs credential persistence under sess.commit_lock!
                        with sess.commit_lock:
                            if sess.cancel_event.is_set() or sess.status == "cancelled":
                                with self._state_lock:
                                    sess.status = "cancelled"
                                    sess.error_code = None
                                return

                            extra_lock: tuple[threading.Lock, str] | None = None
                            extra_aid: str | None = None
                            try:
                                if target_acc is not None:
                                    if uid != str(target_acc["platform_uid"]):
                                        self._safe_unlink(tmp_storage)
                                        with self._state_lock:
                                            sess.status = "failed"
                                            sess.error_code = "ACCOUNT_IDENTITY_MISMATCH"
                                        return
                                    # P1 #5 & #8: Atomically verify existence + update DB + replace file inside ONE transaction!
                                    replaced_meta: tuple[Path, bool, bytes | None] | None = None
                                    updated: dict[str, Any] | None = None
                                    fail_code: str | None = None
                                    try:
                                        with self.repo.db.transaction() as conn:
                                            fresh_acc = self.repo.get_publish_account_raw(str(target_acc["id"]), conn=conn)
                                            if fresh_acc is None:
                                                fail_code = "ACCOUNT_NOT_FOUND"
                                            elif self.repo.unresolved_publish_ids_for_account(str(target_acc["id"]), conn=conn):
                                                fail_code = "ACCOUNT_BUSY"
                                            else:
                                                updated = self.repo.update_existing_publish_account(
                                                    str(fresh_acc["id"]),
                                                    expected_platform_uid=uid,
                                                    label=(label or "").strip() or str(fresh_acc["label"]),
                                                    platform_nickname=nick,
                                                    storage_rel_path=str(fresh_acc["storage_rel_path"]),
                                                    status="ready",
                                                    conn=conn,
                                                )
                                                if updated is None:
                                                    fail_code = "ACCOUNT_NOT_FOUND"
                                                else:
                                                    dest_abs = safe_resolve_under(self.config.data_dir, str(fresh_acc["storage_rel_path"]))
                                                    existed, prev_b = self._replace_cred_file_with_backup(tmp_storage, dest_abs)
                                                    replaced_meta = (dest_abs, existed, prev_b)
                                    except Exception:
                                        if replaced_meta is not None:
                                            self._restore_cred_backup(*replaced_meta)
                                        raise
                                    if fail_code is not None or updated is None:
                                        self._safe_unlink(tmp_storage)
                                        with self._state_lock:
                                            sess.status = "failed"
                                            sess.error_code = fail_code or "ACCOUNT_NOT_FOUND"
                                        return
                                else:
                                    # P1 #5, #8 & #9: Lock -> re-check inside transaction -> allocate fresh ID if deleted -> atomic DB+file!
                                    with self._uid_bind_lock:
                                        with self.repo.db.read() as conn:
                                            existing = self.repo.get_publish_account_by_uid("douyin", uid, conn=conn)
                                        if existing is not None:
                                            extra_aid = str(existing["id"])
                                            extra_lock = self._try_acquire_account(extra_aid)
                                            if extra_lock is None:
                                                self._safe_unlink(tmp_storage)
                                                with self._state_lock:
                                                    sess.status = "failed"
                                                    sess.error_code = "ACCOUNT_BUSY"
                                                return
                                        replaced_meta = None
                                        updated = None
                                        fail_code = None
                                        try:
                                            with self.repo.db.transaction() as conn:
                                                existing_now = self.repo.get_publish_account_by_uid("douyin", uid, conn=conn)
                                                if existing_now is not None:
                                                    if extra_aid != str(existing_now["id"]):
                                                        fail_code = "ACCOUNT_BUSY"
                                                    elif self.repo.unresolved_publish_ids_for_account(str(existing_now["id"]), conn=conn):
                                                        fail_code = "ACCOUNT_BUSY"
                                                    else:
                                                        acc_id = str(existing_now["id"])
                                                        rel_path = str(existing_now["storage_rel_path"])
                                                        updated = self.repo.update_existing_publish_account(
                                                            acc_id,
                                                            expected_platform_uid=uid,
                                                            label=(label or "").strip() or str(existing_now["label"]),
                                                            platform_nickname=nick,
                                                            storage_rel_path=rel_path,
                                                            status="ready",
                                                            conn=conn,
                                                        )
                                                else:
                                                    # Never resurrect a concurrently deleted account ID — allocate a fresh account!
                                                    acc_id = new_id("acc")
                                                    rel_path = f"secrets/douyin/{acc_id}.json"
                                                    updated = self.repo.upsert_publish_account(
                                                        platform="douyin",
                                                        label=(label or "").strip() or (nick or "抖音个人号"),
                                                        platform_uid=uid,
                                                        platform_nickname=nick,
                                                        storage_rel_path=rel_path,
                                                        status="ready",
                                                        account_id=acc_id,
                                                        conn=conn,
                                                    )
                                                if fail_code is None and updated is not None:
                                                    dest_abs = safe_resolve_under(self.config.data_dir, str(updated["storage_rel_path"]))
                                                    existed, prev_b = self._replace_cred_file_with_backup(tmp_storage, dest_abs)
                                                    replaced_meta = (dest_abs, existed, prev_b)
                                        except Exception:
                                            if replaced_meta is not None:
                                                self._restore_cred_backup(*replaced_meta)
                                            raise
                                        if fail_code is not None or updated is None:
                                            self._safe_unlink(tmp_storage)
                                            with self._state_lock:
                                                sess.status = "failed"
                                                sess.error_code = fail_code or "ACCOUNT_BUSY"
                                            return
                                self._emit("publish_account.updated", {"account": project_publish_account_public(updated)})
                                with self._state_lock:
                                    sess.account_id = str(updated["id"])
                                    sess.status = "succeeded"
                                    sess.error_code = None
                                return
                            finally:
                                if extra_aid is not None and extra_lock is not None:
                                    self._release_account(extra_aid, extra_lock)

                    with sess.commit_lock, self._state_lock:
                        if sess.status == "cancelled" or sess.cancel_event.is_set():
                            sess.status = "cancelled"
                            sess.error_code = None
                        elif res.error_code == "DOUYIN_TIMEOUT":
                            sess.status = "expired"
                            sess.error_code = "DOUYIN_TIMEOUT"
                        else:
                            sess.status = "failed"
                            sess.error_code = res.error_code or "DOUYIN_LOGIN_EXPIRED"
                except Exception:
                    with sess.commit_lock, self._state_lock:
                        if sess.status != "cancelled":
                            sess.status = "failed"
                            sess.error_code = "DOUYIN_LOGIN_EXPIRED"
                finally:
                    # P1 #10: Cleanup errors MUST NEVER skip releasing locks or browser slot!
                    self._safe_unlink(tmp_storage)
                    self._safe_rmtree(sess_dir)
                    with self._state_lock:
                        sess.finished_at_mono = time.monotonic()
                    if account_id and acct_lock is not None:
                        self._release_account(account_id, acct_lock)
                    self._release_browser_slot(browser_slot)

            threading.Thread(target=_worker, daemon=True, name=f"vf-dy-login-{sid[-6:]}").start()
            worker_started = True
            return sess.to_dto()
        finally:
            if not worker_started:
                self._safe_unlink(tmp_storage)
                self._safe_rmtree(sess_dir)
                with self._state_lock:
                    self._login_sessions.pop(sid, None)
                if account_id and acct_lock is not None:
                    self._release_account(account_id, acct_lock)
                self._release_browser_slot(browser_slot)

    def get_login_session(self, session_id: str) -> dict[str, Any]:
        with self._state_lock:
            self._prune_old_login_sessions_locked()
            sess = self._login_sessions.get(session_id)
            if sess is None:
                raise ApiError(404, "LOGIN_SESSION_NOT_FOUND", safe_publish_error_text("LOGIN_SESSION_NOT_FOUND") or "Not found.")
            return sess.to_dto()

    def get_login_qr_path(self, session_id: str) -> Path:
        with self._state_lock:
            sess = self._login_sessions.get(session_id)
            if sess is None or sess.status not in ("qr_ready", "scanned") or not sess.qr_path.is_file():
                raise ApiError(404, "LOGIN_SESSION_NOT_FOUND", safe_publish_error_text("LOGIN_SESSION_NOT_FOUND") or "QR not ready.")
            qr_p = sess.qr_path
        try:
            return validate_artifact_png(qr_p, self.config.publish_tmp_dir)
        except ValueError as exc:
            raise ApiError(404, "LOGIN_SESSION_NOT_FOUND", "QR image unavailable.") from exc

    def cancel_login_session(self, session_id: str) -> dict[str, Any]:
        with self._state_lock:
            sess = self._login_sessions.get(session_id)
            if sess is None:
                raise ApiError(404, "LOGIN_SESSION_NOT_FOUND", safe_publish_error_text("LOGIN_SESSION_NOT_FOUND") or "Not found.")
        with sess.commit_lock, self._state_lock:
            if sess.status in ("starting", "qr_ready", "scanned"):
                sess.cancel_event.set()
                sess.status = "cancelled"
                self._safe_unlink(sess.qr_path)
            return sess.to_dto()

    # ---------- Account Import, Verify & Delete ----------

    def import_douyin_session(
        self,
        *,
        raw_session: str,
        label: str | None = None,
        account_id: str | None = None,
    ) -> dict[str, Any]:
        chromium_path = self.require_execution_ready(require_runtime=True)
        parsed_state = parse_imported_douyin_session(raw_session)

        target_acc: dict[str, Any] | None = None
        if account_id:
            with self.repo.db.read() as conn:
                target_acc = self.repo.get_publish_account_raw(account_id, conn=conn)
                if target_acc is None:
                    raise ApiError(404, "ACCOUNT_NOT_FOUND", safe_publish_error_text("ACCOUNT_NOT_FOUND") or "Not found.")
                if self.repo.unresolved_publish_ids_for_account(account_id, conn=conn):
                    raise ApiError(409, "ACCOUNT_BUSY", safe_publish_error_text("ACCOUNT_BUSY") or "Account busy.")

        acct_lock: tuple[threading.Lock, str] | None = None
        if account_id:
            acct_lock = self._try_acquire_account(account_id, ttl_sec=120.0)
            if acct_lock is None:
                raise ApiError(409, "ACCOUNT_BUSY", safe_publish_error_text("ACCOUNT_BUSY") or "Account busy.")

        browser_slot = self._try_acquire_browser_slot(ttl_sec=120.0)
        if browser_slot is None:
            if account_id and acct_lock is not None:
                self._release_account(account_id, acct_lock)
            raise ApiError(409, "BROWSER_BUSY", safe_publish_error_text("BROWSER_BUSY") or "Browser busy.")

        imp_id = new_id("imp")
        req_dir = self.config.publish_tmp_dir / f"import_{imp_id}"
        tmp_storage = self.config.douyin_secrets_dir / f".tmp_imp_{imp_id}.json"
        refreshed_storage = self.config.douyin_secrets_dir / f".tmp_imp_ref_{imp_id}.json"
        extra_lock: tuple[threading.Lock, str] | None = None
        extra_aid: str | None = None

        try:
            self.config.douyin_secrets_dir.mkdir(parents=True, exist_ok=True)
            if os.name != "nt":
                os.chmod(self.config.douyin_secrets_dir, 0o700)
            flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
            if hasattr(os, "O_BINARY"):
                flags |= os.O_BINARY
            fd = os.open(str(tmp_storage), flags, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(json.dumps(parsed_state, ensure_ascii=False).encode("utf-8"))
                fh.flush()
                os.fsync(fh.fileno())
            if os.name != "nt":
                os.chmod(tmp_storage, 0o600)

            res = self.adapter.run_operation(
                operation="verify",
                request_payload={
                    "operation": "verify",
                    "storage_path": str(tmp_storage),
                    "refreshed_storage_output_path": str(refreshed_storage),
                    "screenshot_path": str(req_dir / "verify.png"),
                    "chromium_path": chromium_path,
                },
                request_dir=req_dir,
                timeout_sec=45,
            )

            if res.event == "verification_required" or res.account_status == "needs_verification":
                raise ApiError(
                    409,
                    "DOUYIN_VERIFICATION_REQUIRED",
                    safe_publish_error_text("DOUYIN_VERIFICATION_REQUIRED") or "Verification required.",
                )
            if not (res.ok and res.event == "verify_result" and res.account_status == "ready" and res.platform_uid):
                raise ApiError(
                    422,
                    "DOUYIN_LOGIN_EXPIRED",
                    safe_publish_error_text("DOUYIN_LOGIN_EXPIRED") or "Session invalid or expired.",
                )

            uid = res.platform_uid.strip()
            nick = res.platform_nickname
            now = utc_now_iso()
            src_to_commit = refreshed_storage if refreshed_storage.is_file() else tmp_storage

            if target_acc is not None:
                if uid != str(target_acc["platform_uid"]):
                    raise ApiError(
                        409,
                        "ACCOUNT_IDENTITY_MISMATCH",
                        safe_publish_error_text("ACCOUNT_IDENTITY_MISMATCH") or "Identity mismatch.",
                    )
                replaced_meta: tuple[Path, bool, bytes | None] | None = None
                try:
                    with self.repo.db.transaction() as conn:
                        fresh_acc = self.repo.get_publish_account_raw(str(target_acc["id"]), conn=conn)
                        if fresh_acc is None:
                            raise ApiError(404, "ACCOUNT_NOT_FOUND", safe_publish_error_text("ACCOUNT_NOT_FOUND") or "Not found.")
                        if self.repo.unresolved_publish_ids_for_account(str(target_acc["id"]), conn=conn):
                            raise ApiError(409, "ACCOUNT_BUSY", safe_publish_error_text("ACCOUNT_BUSY") or "Account busy.")
                        updated = self.repo.update_existing_publish_account(
                            str(fresh_acc["id"]),
                            expected_platform_uid=uid,
                            label=(label or "").strip()[:60] or str(fresh_acc["label"]),
                            platform_nickname=nick,
                            storage_rel_path=str(fresh_acc["storage_rel_path"]),
                            status="ready",
                            last_verified_at=now,
                            conn=conn,
                        )
                        if updated is None:
                            raise ApiError(404, "ACCOUNT_NOT_FOUND", safe_publish_error_text("ACCOUNT_NOT_FOUND") or "Not found.")
                        dest_abs = safe_resolve_under(self.config.data_dir, str(fresh_acc["storage_rel_path"]))
                        existed, prev_b = self._replace_cred_file_with_backup(src_to_commit, dest_abs)
                        replaced_meta = (dest_abs, existed, prev_b)
                except Exception:
                    if replaced_meta is not None:
                        self._restore_cred_backup(*replaced_meta)
                    raise
            else:
                with self._uid_bind_lock:
                    with self.repo.db.read() as conn:
                        existing = self.repo.get_publish_account_by_uid("douyin", uid, conn=conn)
                    if existing is not None:
                        ex_id = str(existing["id"])
                        extra_lock = self._try_acquire_account(ex_id)
                        if extra_lock is None:
                            raise ApiError(409, "ACCOUNT_BUSY", safe_publish_error_text("ACCOUNT_BUSY") or "Account busy.")
                        extra_aid = ex_id
                    replaced_meta = None
                    try:
                        with self.repo.db.transaction() as conn:
                            existing_now = self.repo.get_publish_account_by_uid("douyin", uid, conn=conn)
                            if existing_now is not None:
                                if extra_aid != str(existing_now["id"]):
                                    raise ApiError(409, "ACCOUNT_BUSY", safe_publish_error_text("ACCOUNT_BUSY") or "Account busy.")
                                if self.repo.unresolved_publish_ids_for_account(str(existing_now["id"]), conn=conn):
                                    raise ApiError(409, "ACCOUNT_BUSY", safe_publish_error_text("ACCOUNT_BUSY") or "Account busy.")
                                acc_id = str(existing_now["id"])
                                rel_path = str(existing_now["storage_rel_path"])
                                updated = self.repo.update_existing_publish_account(
                                    acc_id,
                                    expected_platform_uid=uid,
                                    label=(label or "").strip()[:60] or str(existing_now["label"]),
                                    platform_nickname=nick,
                                    storage_rel_path=rel_path,
                                    status="ready",
                                    last_verified_at=now,
                                    conn=conn,
                                )
                                if updated is None:
                                    raise ApiError(404, "ACCOUNT_NOT_FOUND", safe_publish_error_text("ACCOUNT_NOT_FOUND") or "Not found.")
                            else:
                                # Never resurrect a concurrently deleted account ID — allocate a fresh account!
                                acc_id = new_id("acc")
                                rel_path = f"secrets/douyin/{acc_id}.json"
                                updated = self.repo.upsert_publish_account(
                                    platform="douyin",
                                    label=(label or "").strip()[:60] or (nick or "抖音个人号"),
                                    platform_uid=uid,
                                    platform_nickname=nick,
                                    storage_rel_path=rel_path,
                                    status="ready",
                                    account_id=acc_id,
                                    last_verified_at=now,
                                    conn=conn,
                                )
                            dest_abs = safe_resolve_under(self.config.data_dir, str(updated["storage_rel_path"]))
                            existed, prev_b = self._replace_cred_file_with_backup(src_to_commit, dest_abs)
                            replaced_meta = (dest_abs, existed, prev_b)
                    except Exception:
                        if replaced_meta is not None:
                            self._restore_cred_backup(*replaced_meta)
                        raise

            dto = project_publish_account_public(updated)
            self._emit("publish_account.updated", {"account": dto})
            return dto
        finally:
            self._safe_unlink(tmp_storage)
            self._safe_unlink(refreshed_storage)
            self._safe_rmtree(req_dir)
            if extra_aid is not None and extra_lock is not None:
                self._release_account(extra_aid, extra_lock)
            if account_id and acct_lock is not None:
                self._release_account(account_id, acct_lock)
            self._release_browser_slot(browser_slot)

    def verify_account(self, account_id: str) -> dict[str, Any]:
        chromium_path = self.require_execution_ready(require_runtime=True)
        with self.repo.db.read() as conn:
            acc = self.repo.get_publish_account_raw(account_id, conn=conn)
            if acc is None:
                raise ApiError(404, "ACCOUNT_NOT_FOUND", safe_publish_error_text("ACCOUNT_NOT_FOUND") or "Not found.")
            if self.repo.unresolved_publish_ids_for_account(account_id, conn=conn):
                raise ApiError(409, "ACCOUNT_BUSY", safe_publish_error_text("ACCOUNT_BUSY") or "Account busy.")

        acct_lock = self._try_acquire_account(account_id, ttl_sec=120.0)
        if acct_lock is None:
            raise ApiError(409, "ACCOUNT_BUSY", safe_publish_error_text("ACCOUNT_BUSY") or "Account busy.")

        browser_slot = self._try_acquire_browser_slot(ttl_sec=120.0)
        if browser_slot is None:
            self._release_account(account_id, acct_lock)
            raise ApiError(409, "BROWSER_BUSY", safe_publish_error_text("BROWSER_BUSY") or "Browser busy.")

        vid = new_id("v")[-6:]
        req_dir = self.config.publish_tmp_dir / f"verify_{account_id}_{vid}"
        refreshed_tmp = self.config.douyin_secrets_dir / f".tmp_ver_{account_id}_{vid}.json"
        try:
            with self.repo.db.read() as conn:
                acc = self.repo.get_publish_account_raw(account_id, conn=conn)
                if acc is None:
                    raise ApiError(404, "ACCOUNT_NOT_FOUND", safe_publish_error_text("ACCOUNT_NOT_FOUND") or "Not found.")
                if self.repo.unresolved_publish_ids_for_account(account_id, conn=conn):
                    raise ApiError(409, "ACCOUNT_BUSY", safe_publish_error_text("ACCOUNT_BUSY") or "Account busy.")
            storage_abs = safe_resolve_under(self.config.data_dir, str(acc["storage_rel_path"]))
            res = self.adapter.run_operation(
                operation="verify",
                request_payload={
                    "operation": "verify",
                    "storage_path": str(storage_abs),
                    "refreshed_storage_output_path": str(refreshed_tmp),
                    "screenshot_path": str(req_dir / "verify.png"),
                    "chromium_path": chromium_path,
                },
                request_dir=req_dir,
                timeout_sec=45,
            )
            now = utc_now_iso()
            commit_refreshed = False
            if res.ok and res.event == "verify_result":
                new_status = res.account_status or "expired"
                if new_status == "ready":
                    uid = (res.platform_uid or "").strip()
                    if not uid:
                        new_status = "expired"
                    elif uid != str(acc["platform_uid"]):
                        updated = self.repo.update_publish_account_status(account_id, status="expired", last_verified_at=now)
                        if updated:
                            self._emit("publish_account.updated", {"account": project_publish_account_public(updated)})
                        raise ApiError(
                            409,
                            "ACCOUNT_IDENTITY_MISMATCH",
                            safe_publish_error_text("ACCOUNT_IDENTITY_MISMATCH") or "Identity mismatch.",
                        )
                    else:
                        commit_refreshed = True
            else:
                new_status = "needs_verification" if res.event == "verification_required" else "expired"

            replaced_meta: tuple[Path, bool, bytes | None] | None = None
            try:
                with self.repo.db.transaction() as conn:
                    updated = self.repo.update_publish_account_status(
                        account_id,
                        status=new_status,
                        platform_nickname=res.platform_nickname if (res.ok and new_status == "ready") else None,
                        last_verified_at=now,
                        conn=conn,
                    )
                    if updated is None:
                        raise ApiError(404, "ACCOUNT_NOT_FOUND", safe_publish_error_text("ACCOUNT_NOT_FOUND") or "Not found.")
                    if commit_refreshed and refreshed_tmp.is_file():
                        try:
                            parsed_ref = json.loads(refreshed_tmp.read_text(encoding="utf-8"))
                        except Exception:
                            parsed_ref = None
                        if isinstance(parsed_ref, dict):
                            existed, prev_b = self._replace_cred_file_with_backup(refreshed_tmp, storage_abs)
                            replaced_meta = (storage_abs, existed, prev_b)
            except Exception:
                if replaced_meta is not None:
                    self._restore_cred_backup(*replaced_meta)
                raise

            dto = project_publish_account_public(updated)
            self._emit("publish_account.updated", {"account": dto})
            return dto
        finally:
            self._safe_unlink(refreshed_tmp)
            self._safe_rmtree(req_dir)
            self._release_account(account_id, acct_lock)
            self._release_browser_slot(browser_slot)

    def delete_account(self, account_id: str) -> dict[str, Any]:
        self.require_auth_configured()
        acct_lock = self._try_acquire_account(account_id)
        if acct_lock is None:
            raise ApiError(409, "ACCOUNT_BUSY", safe_publish_error_text("ACCOUNT_BUSY") or "Account busy.")

        storage_rel = ""
        try:
            with self.repo.db.transaction() as conn:
                acc = self.repo.get_publish_account_raw(account_id, conn=conn)
                if acc is None:
                    raise ApiError(404, "ACCOUNT_NOT_FOUND", safe_publish_error_text("ACCOUNT_NOT_FOUND") or "Not found.")
                if self.repo.unresolved_publish_ids_for_account(account_id, conn=conn):
                    raise ApiError(409, "ACCOUNT_BUSY", safe_publish_error_text("ACCOUNT_BUSY") or "Account busy.")
                storage_rel = str(acc["storage_rel_path"])
                self.repo.delete_publish_account(account_id, conn=conn)
        finally:
            self._release_account(account_id, acct_lock)

        if storage_rel:
            try:
                safe_resolve_under(self.config.data_dir, storage_rel).unlink(missing_ok=True)
            except Exception:
                pass
        self._emit("publish_account.deleted", {"account_id": account_id})
        return {"ok": True, "deleted_id": account_id}

    # ---------- Publish Execution, Cancel & Reconcile ----------

    def enqueue_publish(self, publish_id: str) -> None:
        if not self.enabled or self._shutting_down.is_set():
            return
        with self._state_lock:
            if publish_id in self._pending_publishes:
                return
            self._pending_publishes.add(publish_id)
            self._job_cancels.setdefault(publish_id, threading.Event())
        fut = self._pool.submit(self._run_publish_job, publish_id)

        def _on_done(f: Any) -> None:
            with self._state_lock:
                self._pending_publishes.discard(publish_id)
            try:
                exc = f.exception()
            except Exception:
                exc = RuntimeError("publish future cancelled")
            if exc is not None:
                self._recover_stranded_publish(publish_id)

        fut.add_done_callback(_on_done)

    def _recover_stranded_publish(self, publish_id: str) -> None:
        """P1 #8: Fail-closed fallback fenced strictly to self.owner_id so a live peer's job is NEVER affected!"""
        updated_row: dict[str, Any] | None = None
        try:
            with self.repo.db.transaction() as conn:
                row = self.repo.get_publish_job_raw(publish_id, conn=conn)
                if row is None or str(row.get("worker_owner") or "") != self.owner_id:
                    return
                st = str(row["status"])
                if st == "submitting":
                    cur = conn.execute(
                        """
                        UPDATE publish_jobs
                        SET status = 'needs_reconciliation', stage_code = 'NEEDS_RECONCILIATION', stage_text = ?,
                            error_code = 'NEEDS_RECONCILIATION', error_message = ?,
                            state_revision = state_revision + 1, updated_at = ?
                        WHERE id = ? AND status = 'submitting' AND worker_owner = ?
                        """,
                        (
                            safe_stage_text("NEEDS_RECONCILIATION"),
                            safe_publish_error_text("NEEDS_RECONCILIATION"),
                            utc_now_iso(),
                            publish_id,
                            self.owner_id,
                        ),
                    )
                    if cur.rowcount == 1:
                        updated_row = self.repo.get_publish_job_raw(publish_id, conn=conn)
                elif st in ("queued", "preparing", "uploading"):
                    cur = conn.execute(
                        """
                        UPDATE publish_jobs
                        SET status = 'failed', stage_code = 'FAILED', stage_text = ?,
                            error_code = 'DOUYIN_UPLOAD_FAILED', error_message = ?,
                            state_revision = state_revision + 1, updated_at = ?
                        WHERE id = ? AND status IN ('queued', 'preparing', 'uploading') AND worker_owner = ?
                        """,
                        (
                            safe_stage_text("FAILED"),
                            safe_publish_error_text("DOUYIN_UPLOAD_FAILED"),
                            utc_now_iso(),
                            publish_id,
                            self.owner_id,
                        ),
                    )
                    if cur.rowcount == 1:
                        updated_row = self.repo.get_publish_job_raw(publish_id, conn=conn)
            if updated_row is not None:
                self._emit("publish.updated", {"publish_job": project_publish_job_public(updated_row)})
        except Exception:
            pass

    def _cleanup_packaged(self, publish_id: str, packaged_rel: str | None) -> None:
        if not packaged_rel:
            return
        try:
            safe_resolve_under(self.config.data_dir, packaged_rel).unlink(missing_ok=True)
        except Exception:
            pass
        try:
            with self.repo.db.transaction() as conn:
                conn.execute("UPDATE publish_jobs SET packaged_rel_path = NULL WHERE id = ?", (publish_id,))
        except Exception:
            pass

    def _mark_account_degraded(self, account_id: str, new_status: str) -> None:
        updated = self.repo.update_publish_account_status(account_id, status=new_status)
        if updated is not None:
            self._emit("publish_account.updated", {"account": project_publish_account_public(updated)})

    def _fail_pre_auth(
        self,
        publish_id: str,
        dispatch_id: str,
        allowed_statuses: tuple[str, ...],
        error_code: str,
        *,
        screenshot_rel: str | None = None,
        worker_terminated: bool = True,
        degrade_account_id: str | None = None,
        degrade_account_status: str | None = None,
    ) -> None:
        placeholders = ",".join("?" for _ in allowed_statuses)
        now_iso = utc_now_iso()
        term_ts = time.time() if worker_terminated else None
        updated_row: dict[str, Any] | None = None
        updated_acc: dict[str, Any] | None = None
        with self.repo.db.transaction() as conn:
            cur = conn.execute(
                f"""
                UPDATE publish_jobs
                SET status = 'failed', stage_code = 'FAILED', stage_text = ?,
                    error_code = ?, error_message = ?,
                    screenshot_rel_path = COALESCE(?, screenshot_rel_path),
                    worker_terminated_at = COALESCE(?, worker_terminated_at),
                    state_revision = state_revision + 1, updated_at = ?
                WHERE id = ? AND dispatch_id = ? AND worker_owner = ? AND status IN ({placeholders})
                """,
                (
                    safe_stage_text("FAILED"),
                    error_code,
                    safe_publish_error_text(error_code),
                    screenshot_rel,
                    term_ts,
                    now_iso,
                    publish_id,
                    dispatch_id,
                    self.owner_id,
                    *allowed_statuses,
                ),
            )
            if cur.rowcount == 1:
                updated_row = self.repo.get_publish_job_raw(publish_id, conn=conn)
            if degrade_account_id and degrade_account_status:
                updated_acc = self.repo.update_publish_account_status(
                    degrade_account_id,
                    status=degrade_account_status,
                    conn=conn,
                )
        if updated_acc is not None:
            self._emit("publish_account.updated", {"account": project_publish_account_public(updated_acc)})
        if updated_row is not None:
            self._emit("publish.updated", {"publish_job": project_publish_job_public(updated_row)})

    def _run_publish_job(self, publish_id: str) -> None:
        with self._state_lock:
            cancel_ev = self._job_cancels.setdefault(publish_id, threading.Event())

        dispatch_id = ""
        account_id = ""
        project_id = ""
        packaged_rel: str | None = None
        browser_slot: tuple[int, str] | None = None
        acct_handle: tuple[threading.Lock, str] | None = None
        req_dir = self.config.publish_tmp_dir / f"pub_{publish_id}"
        authorized_in_parent = False
        stop_cancel_watch = threading.Event()
        cancel_watch_thread: threading.Thread | None = None

        try:
            # Step 1: Claim queued -> preparing (INSIDE encompassing recovery boundary!)
            claimed: dict[str, Any] | None = None
            with self.repo.db.transaction() as conn:
                cur = conn.execute(
                    """
                    UPDATE publish_jobs
                    SET status = 'preparing', progress = 10, stage_code = 'PREPARING_MEDIA',
                        stage_text = ?, worker_owner = ?, state_revision = state_revision + 1, updated_at = ?
                    WHERE id = ? AND status = 'queued' AND (worker_owner IS NULL OR worker_owner = ?)
                    """,
                    (safe_stage_text("PREPARING_MEDIA"), self.owner_id, utc_now_iso(), publish_id, self.owner_id),
                )
                if cur.rowcount == 1:
                    claimed = self.repo.get_publish_job_raw(publish_id, conn=conn)
            if claimed is None:
                return
            dispatch_id = str(claimed["dispatch_id"])
            account_id = str(claimed["account_id"])
            project_id = str(claimed["project_id"])
            pub_dir = self.config.projects_dir / project_id / "publishes" / publish_id
            self._emit("publish.updated", {"publish_job": project_publish_job_public(claimed)})

            # P1 #5 & #8: Watch SQLite for cross-owner cancellations during pre-auth AND continuously renew
            # held cross-owner account/browser SQLite locks so legitimate waits/uploads NEVER expire!
            pub_lock_ttl = float(self.config.douyin_publish_timeout_sec) + 120.0

            def _db_cancel_watcher() -> None:
                last_renew = time.monotonic()
                while not stop_cancel_watch.wait(0.25):
                    now_m = time.monotonic()
                    if now_m - last_renew >= 5.0:
                        last_renew = now_m
                        if acct_handle is not None:
                            self._renew_db_lock(f"account:{account_id}", acct_handle[1], ttl_sec=pub_lock_ttl)
                        if browser_slot is not None:
                            self._renew_db_lock(f"browser_slot:{browser_slot[0]}", browser_slot[1], ttl_sec=pub_lock_ttl)
                    if cancel_ev.is_set() or authorized_in_parent:
                        continue
                    try:
                        with self.repo.db.read() as rconn:
                            cur_row = self.repo.get_publish_job_raw(publish_id, conn=rconn)
                        if cur_row is None or str(cur_row.get("status") or "") == "cancelled":
                            cancel_ev.set()
                            with self._state_lock:
                                active_ff = self._job_ffmpeg_procs.get(publish_id)
                            if active_ff is not None:
                                terminate_process_group(active_ff, pgid=(active_ff.pid if os.name != "nt" else None), wait_sec=1.5)
                    except Exception:
                        pass

            cancel_watch_thread = threading.Thread(
                target=_db_cancel_watcher,
                daemon=True,
                name=f"vf-pub-cwatch-{publish_id[-6:]}",
            )
            cancel_watch_thread.start()

            # Step 2 (BEFORE browser semaphore): Revalidate account, provenance, schedule, and run FFmpeg packaging
            with self.repo.db.read() as conn:
                acc = self.repo.get_publish_account_raw(account_id, conn=conn)
                if acc is None or acc["status"] != "ready":
                    self._fail_pre_auth(publish_id, dispatch_id, ("preparing",), "ACCOUNT_NOT_READY")
                    return
                if str(acc["platform_uid"]) != str(claimed["expected_platform_uid"]):
                    self._fail_pre_auth(publish_id, dispatch_id, ("preparing",), "ACCOUNT_IDENTITY_MISMATCH")
                    return
                src_job = self.repo.get_job_raw(str(claimed["source_job_id"]), conn=conn)
                if src_job is None:
                    self._fail_pre_auth(publish_id, dispatch_id, ("preparing",), "RELEASE_NOT_READY")
                    return
                try:
                    verified_rel = verify_publishable_release(
                        conn,
                        self.config.data_dir,
                        src_job,
                        expected_media_revision=int(claimed["source_media_revision"]),
                    )
                except ApiError as exc:
                    self._fail_pre_auth(publish_id, dispatch_id, ("preparing",), exc.code)
                    return
                if (
                    verified_rel["asset_id"] != str(claimed["source_asset_id"])
                    or verified_rel["sha256"] != str(claimed["source_asset_sha256"])
                ):
                    self._fail_pre_auth(publish_id, dispatch_id, ("preparing",), "RELEASE_NOT_READY")
                    return

            if claimed["mode"] == "scheduled" and claimed.get("schedule_at"):
                try:
                    validate_schedule_window(str(claimed["schedule_at"]), code="DOUYIN_SCHEDULE_EXPIRED")
                except ApiError:
                    self._fail_pre_auth(publish_id, dispatch_id, ("preparing",), "DOUYIN_SCHEDULE_EXPIRED")
                    return

            if cancel_ev.is_set():
                return

            pub_dir.mkdir(parents=True, exist_ok=True)
            pkg_dest = pub_dir / "packaged_9_16.mp4"

            def _set_ffmpeg_proc(p: subprocess.Popen[Any] | None) -> None:
                # P1 #12: Atomically check cancel/shutdown under _state_lock so a cancelled encode NEVER runs!
                should_kill = False
                with self._state_lock:
                    self._job_ffmpeg_procs[publish_id] = p
                    if p is not None and (cancel_ev.is_set() or self._shutting_down.is_set()):
                        should_kill = True
                if should_kill and p is not None:
                    terminate_process_group(p, pgid=(p.pid if os.name != "nt" else None), wait_sec=1.5)

            try:
                video_to_upload = package_video_for_douyin(
                    verified_rel["abs_path"],
                    pkg_dest,
                    framing=claimed["framing"],
                    data_dir=self.config.data_dir,
                    cancel_proc_hook=_set_ffmpeg_proc,
                )
            except PackageError as exc:
                if cancel_ev.is_set():
                    return
                self._fail_pre_auth(publish_id, dispatch_id, ("preparing",), exc.code)
                return

            pinned_packaged_sha256 = ""
            if video_to_upload == pkg_dest:
                # P1 #5: Pin packaged MP4 SHA-256 IMMEDIATELY after FFmpeg finishes (BEFORE waiting on locks!)
                pinned_packaged_sha256 = file_sha256(pkg_dest)
                if os.name != "nt":
                    try:
                        os.chmod(pkg_dest, 0o600)
                    except Exception:
                        pass
                packaged_rel = f"projects/{project_id}/publishes/{publish_id}/packaged_9_16.mp4"
                with self.repo.db.transaction() as conn:
                    conn.execute("UPDATE publish_jobs SET packaged_rel_path = ? WHERE id = ?", (packaged_rel, publish_id))

            # Step 3: Acquire unified cross-owner per-account lock & global browser slot (interruptible by cancel/shutdown;
            # _db_cancel_watcher continuously renews account lock while waiting on browser_slot!)
            while True:
                if cancel_ev.is_set() or self._shutting_down.is_set():
                    return
                acct_handle = self._try_acquire_account(account_id, ttl_sec=pub_lock_ttl)
                if acct_handle is not None:
                    break
                time.sleep(0.15)

            while True:
                if cancel_ev.is_set() or self._shutting_down.is_set():
                    return
                browser_slot = self._try_acquire_browser_slot(ttl_sec=pub_lock_ttl)
                if browser_slot is not None:
                    break
                time.sleep(0.15)

            if cancel_ev.is_set() or self._shutting_down.is_set():
                return

            # P0 #5: Re-verify account, schedule, AND live release provenance + SHA-256 right before browser upload!
            with self.repo.db.read() as conn:
                acc_now = self.repo.get_publish_account_raw(account_id, conn=conn)
                if acc_now is None or acc_now["status"] != "ready":
                    self._fail_pre_auth(publish_id, dispatch_id, ("preparing",), "ACCOUNT_NOT_READY")
                    return
                if str(acc_now["platform_uid"]) != str(claimed["expected_platform_uid"]):
                    self._fail_pre_auth(publish_id, dispatch_id, ("preparing",), "ACCOUNT_IDENTITY_MISMATCH")
                    return
                src_job_now = self.repo.get_job_raw(str(claimed["source_job_id"]), conn=conn)
                if src_job_now is None:
                    self._fail_pre_auth(publish_id, dispatch_id, ("preparing",), "RELEASE_NOT_READY")
                    return
                try:
                    verified_now = verify_publishable_release(
                        conn,
                        self.config.data_dir,
                        src_job_now,
                        expected_media_revision=int(claimed["source_media_revision"]),
                    )
                except ApiError as exc:
                    self._fail_pre_auth(publish_id, dispatch_id, ("preparing",), exc.code)
                    return
                if (
                    verified_now["asset_id"] != str(claimed["source_asset_id"])
                    or verified_now["sha256"] != str(claimed["source_asset_sha256"])
                ):
                    self._fail_pre_auth(publish_id, dispatch_id, ("preparing",), "RELEASE_NOT_READY")
                    return

            # P1 #5, P1 #6 & P2 #3: Verify pinned packaged SHA-256 OR preflight-check disk & stage original video
            # into a single private 0600 copy while verifying SHA-256 (zero redundant second worker copy!).
            expected_upload_sha256 = ""
            if video_to_upload == pkg_dest:
                if not video_to_upload.is_file() or file_sha256(video_to_upload) != pinned_packaged_sha256:
                    self._fail_pre_auth(publish_id, dispatch_id, ("preparing",), "DOUYIN_PACKAGE_FAILED")
                    return
                expected_upload_sha256 = pinned_packaged_sha256
            else:
                if not video_to_upload.is_file():
                    self._fail_pre_auth(publish_id, dispatch_id, ("preparing",), "RELEASE_NOT_READY")
                    return
                try:
                    ensure_douyin_disk_space(video_to_upload, self.config.data_dir, multiplier=1)
                except PackageError as exc:
                    self._fail_pre_auth(publish_id, dispatch_id, ("preparing",), exc.code)
                    return
                staged_dest = pub_dir / "staged_upload.mp4"
                import hashlib as _hashlib

                h_snap = _hashlib.sha256()
                try:
                    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
                    if hasattr(os, "O_BINARY"):
                        flags |= os.O_BINARY
                    fd = os.open(str(staged_dest), flags, 0o600)
                    with video_to_upload.open("rb") as rf, os.fdopen(fd, "wb") as wf:
                        for chunk in iter(lambda: rf.read(256 * 1024), b""):
                            h_snap.update(chunk)
                            wf.write(chunk)
                        wf.flush()
                    if os.name != "nt":
                        os.chmod(staged_dest, 0o600)
                except Exception:
                    self._safe_unlink(staged_dest)
                    self._fail_pre_auth(publish_id, dispatch_id, ("preparing",), "RELEASE_NOT_READY")
                    return
                snap_sha = h_snap.hexdigest()
                if snap_sha != str(claimed["source_asset_sha256"]):
                    self._safe_unlink(staged_dest)
                    self._fail_pre_auth(publish_id, dispatch_id, ("preparing",), "RELEASE_NOT_READY")
                    return
                video_to_upload = staged_dest
                expected_upload_sha256 = snap_sha
                packaged_rel = f"projects/{project_id}/publishes/{publish_id}/staged_upload.mp4"
                with self.repo.db.transaction() as conn:
                    conn.execute("UPDATE publish_jobs SET packaged_rel_path = ? WHERE id = ?", (packaged_rel, publish_id))

            storage_abs = safe_resolve_under(self.config.data_dir, str(acc_now["storage_rel_path"]))
            if not storage_abs.is_file():
                self._fail_pre_auth(publish_id, dispatch_id, ("preparing",), "ACCOUNT_NOT_READY")
                return
            if claimed["mode"] == "scheduled" and claimed.get("schedule_at"):
                try:
                    validate_schedule_window(str(claimed["schedule_at"]), code="DOUYIN_SCHEDULE_EXPIRED")
                except ApiError:
                    self._fail_pre_auth(publish_id, dispatch_id, ("preparing",), "DOUYIN_SCHEDULE_EXPIRED")
                    return

            # CAS preparing -> uploading
            uploading_row: dict[str, Any] | None = None
            with self.repo.db.transaction() as conn:
                cur = conn.execute(
                    """
                    UPDATE publish_jobs
                    SET status = 'uploading', progress = 20, stage_code = 'CHECKING_SESSION',
                        stage_text = ?, state_revision = state_revision + 1, updated_at = ?
                    WHERE id = ? AND status = 'preparing' AND dispatch_id = ? AND worker_owner = ?
                    """,
                    (safe_stage_text("CHECKING_SESSION"), utc_now_iso(), publish_id, dispatch_id, self.owner_id),
                )
                if cur.rowcount == 1:
                    uploading_row = self.repo.get_publish_job_raw(publish_id, conn=conn)
            if uploading_row is None:
                return
            self._emit("publish.updated", {"publish_job": project_publish_job_public(uploading_row)})

            shot_abs = pub_dir / "diagnostic.png"
            shot_rel = f"projects/{project_id}/publishes/{publish_id}/diagnostic.png"
            _pw_ok, _chr_ok, chromium_path = detect_douyin_runtime(self.config)

            def _on_spawn(pid: int, pgid: int | None) -> None:
                with self.repo.db.transaction() as conn:
                    conn.execute(
                        "UPDATE publish_jobs SET worker_pid = ?, worker_pgid = ?, worker_started_at = ? WHERE id = ? AND dispatch_id = ?",
                        (int(pid), int(pgid) if pgid is not None else None, time.time(), publish_id, dispatch_id),
                    )

            def _on_stage(sc: str, prog: int) -> None:
                upd: dict[str, Any] | None = None
                with self.repo.db.transaction() as conn:
                    cur = conn.execute(
                        """
                        UPDATE publish_jobs
                        SET stage_code = ?, stage_text = ?, progress = ?,
                            state_revision = state_revision + 1, updated_at = ?
                        WHERE id = ? AND dispatch_id = ? AND worker_owner = ? AND status IN ('uploading', 'submitting')
                        """,
                        (sc, safe_stage_text(sc), prog, utc_now_iso(), publish_id, dispatch_id, self.owner_id),
                    )
                    if cur.rowcount == 1:
                        upd = self.repo.get_publish_job_raw(publish_id, conn=conn)
                if upd is not None:
                    self._emit("publish.updated", {"publish_job": project_publish_job_public(upd)})

            def _on_submit_ready() -> bool | float:
                nonlocal authorized_in_parent
                # P0-01 & P1 #5: Validate schedule window AND commit CAS uploading -> submitting inside ONE write transaction!
                sub_row: dict[str, Any] | None = None
                expired_row: dict[str, Any] | None = None
                worker_click_deadline = 0.0
                with self.repo.db.transaction() as conn:
                    now_auth = time.time()
                    # P1 #4: Verify BOTH SQLite account & browser-slot lock tokens are still held by us BEFORE authorizing!
                    if acct_handle is None or browser_slot is None:
                        return False
                    acct_held = conn.execute(
                        "SELECT 1 FROM publish_locks WHERE lock_key = ? AND holder_token = ? AND expires_at >= ?",
                        (f"account:{account_id}", acct_handle[1], now_auth),
                    ).fetchone()
                    slot_held = conn.execute(
                        "SELECT 1 FROM publish_locks WHERE lock_key = ? AND holder_token = ? AND expires_at >= ?",
                        (f"browser_slot:{browser_slot[0]}", browser_slot[1], now_auth),
                    ).fetchone()
                    if acct_held is None or slot_held is None:
                        return False
                    latest = self.repo.get_publish_job_raw(publish_id, conn=conn)
                    if latest is None or latest["status"] != "uploading":
                        return False
                    if latest["mode"] == "scheduled" and latest.get("schedule_at"):
                        try:
                            validate_schedule_window(str(latest["schedule_at"]), code="DOUYIN_SCHEDULE_EXPIRED")
                        except ApiError:
                            cur_exp = conn.execute(
                                """
                                UPDATE publish_jobs
                                SET status = 'failed', stage_code = 'FAILED', stage_text = ?,
                                    error_code = 'DOUYIN_SCHEDULE_EXPIRED', error_message = ?,
                                    state_revision = state_revision + 1, updated_at = ?
                                WHERE id = ? AND status = 'uploading' AND dispatch_id = ? AND worker_owner = ?
                                """,
                                (
                                    safe_stage_text("FAILED"),
                                    safe_publish_error_text("DOUYIN_SCHEDULE_EXPIRED"),
                                    utc_now_iso(),
                                    publish_id,
                                    dispatch_id,
                                    self.owner_id,
                                ),
                            )
                            if cur_exp.rowcount == 1:
                                expired_row = self.repo.get_publish_job_raw(publish_id, conn=conn)
                            break_expired = True
                        else:
                            break_expired = False
                    else:
                        break_expired = False

                    if not break_expired:
                        now_ts = time.time()
                        deadline_ts = now_ts + float(self.config.douyin_publish_timeout_sec) + 15.0
                        worker_click_deadline = deadline_ts - 15.0
                        cur = conn.execute(
                            """
                            UPDATE publish_jobs
                            SET status = 'submitting', stage_code = 'DOUYIN_SUBMITTING', progress = 90,
                                authorized_at = ?, quiescence_deadline = ?,
                                state_revision = state_revision + 1, updated_at = ?
                            WHERE id = ? AND status = 'uploading' AND dispatch_id = ? AND worker_owner = ?
                            """,
                            (now_ts, deadline_ts, utc_now_iso(), publish_id, dispatch_id, self.owner_id),
                        )
                        if cur.rowcount == 1:
                            sub_row = self.repo.get_publish_job_raw(publish_id, conn=conn)

                if expired_row is not None:
                    self._emit("publish.updated", {"publish_job": project_publish_job_public(expired_row)})
                    return False
                if sub_row is None:
                    return False
                authorized_in_parent = True
                self._emit("publish.updated", {"publish_job": project_publish_job_public(sub_row)})
                return worker_click_deadline

            res = self.adapter.run_operation(
                operation="publish",
                request_payload={
                    "operation": "publish",
                    "worker_run_id": dispatch_id,
                    "worker_tmp_dir": str(req_dir),
                    "storage_path": str(storage_abs),
                    "video_path": str(video_to_upload),
                    "expected_video_sha256": expected_upload_sha256,
                    "screenshot_path": str(shot_abs),
                    "chromium_path": chromium_path,
                    "expected_platform_uid": str(claimed["expected_platform_uid"]),
                    "mode": str(claimed["mode"]),
                    "schedule_at": claimed.get("schedule_at"),
                    "title": str(claimed["title"]),
                    "description": str(claimed["description"]),
                    "hashtags": list(claimed["hashtags"]),
                },
                request_dir=req_dir,
                timeout_sec=self.config.douyin_publish_timeout_sec,
                callbacks=WorkerCallbacks(on_spawn=_on_spawn, on_stage=_on_stage, on_submit_ready=_on_submit_ready),
                cancel_event=cancel_ev,
            )

            # P1 #5: Guard ALL screenshot filesystem/validation/unlink errors so they NEVER discard verification_required
            # or login_expired outcomes or skip required account degradation!
            valid_shot_rel: str | None = None
            if res.has_screenshot:
                try:
                    if shot_abs.is_file():
                        validate_artifact_png(shot_abs, pub_dir)
                        valid_shot_rel = shot_rel
                except Exception:
                    self._safe_unlink(shot_abs)
                    valid_shot_rel = None

            term_ts = time.time() if res.terminated else None
            post_auth = authorized_in_parent or res.authorized

            if res.ok and res.event == "publish_succeeded" and post_auth:
                done_row: dict[str, Any] | None = None
                with self.repo.db.transaction() as conn:
                    cur = conn.execute(
                        """
                        UPDATE publish_jobs
                        SET status = 'done', progress = 100, stage_code = 'DONE', stage_text = ?,
                            remote_item_id = ?, error_code = NULL, error_message = NULL,
                            worker_terminated_at = COALESCE(?, worker_terminated_at),
                            state_revision = state_revision + 1, updated_at = ?
                        WHERE id = ? AND status = 'submitting' AND dispatch_id = ? AND worker_owner = ?
                        """,
                        (safe_stage_text("DONE"), res.remote_item_id, term_ts, utc_now_iso(), publish_id, dispatch_id, self.owner_id),
                    )
                    if cur.rowcount == 1:
                        done_row = self.repo.get_publish_job_raw(publish_id, conn=conn)
                if done_row is not None:
                    self._emit("publish.updated", {"publish_job": project_publish_job_public(done_row)})
                return

            if post_auth:
                rec_row: dict[str, Any] | None = None
                degraded_acc: dict[str, Any] | None = None
                degrade_to = (
                    "needs_verification"
                    if res.event == "verification_required"
                    else ("expired" if res.event == "login_expired" else None)
                )
                with self.repo.db.transaction() as conn:
                    cur = conn.execute(
                        """
                        UPDATE publish_jobs
                        SET status = 'needs_reconciliation', stage_code = 'NEEDS_RECONCILIATION', stage_text = ?,
                            error_code = 'NEEDS_RECONCILIATION', error_message = ?,
                            screenshot_rel_path = COALESCE(?, screenshot_rel_path),
                            worker_terminated_at = COALESCE(?, worker_terminated_at),
                            state_revision = state_revision + 1, updated_at = ?
                        WHERE id = ? AND status = 'submitting' AND dispatch_id = ? AND worker_owner = ?
                        """,
                        (
                            safe_stage_text("NEEDS_RECONCILIATION"),
                            safe_publish_error_text("NEEDS_RECONCILIATION"),
                            valid_shot_rel,
                            term_ts,
                            utc_now_iso(),
                            publish_id,
                            dispatch_id,
                            self.owner_id,
                        ),
                    )
                    if cur.rowcount == 1:
                        rec_row = self.repo.get_publish_job_raw(publish_id, conn=conn)
                    if degrade_to is not None:
                        degraded_acc = self.repo.update_publish_account_status(account_id, status=degrade_to, conn=conn)
                if degraded_acc is not None:
                    self._emit("publish_account.updated", {"account": project_publish_account_public(degraded_acc)})
                if rec_row is not None:
                    self._emit("publish.updated", {"publish_job": project_publish_job_public(rec_row)})
                return

            # Pre-authorization failure / cancel
            if res.event == "verification_required":
                self._fail_pre_auth(
                    publish_id, dispatch_id, ("uploading",), "DOUYIN_VERIFICATION_REQUIRED",
                    screenshot_rel=valid_shot_rel, worker_terminated=res.terminated,
                    degrade_account_id=account_id, degrade_account_status="needs_verification",
                )
            elif res.event == "login_expired":
                self._fail_pre_auth(
                    publish_id, dispatch_id, ("uploading",), "DOUYIN_LOGIN_EXPIRED",
                    screenshot_rel=valid_shot_rel, worker_terminated=res.terminated,
                    degrade_account_id=account_id, degrade_account_status="expired",
                )
            else:
                if term_ts is not None:
                    with self.repo.db.transaction() as conn:
                        conn.execute(
                            "UPDATE publish_jobs SET worker_terminated_at = COALESCE(worker_terminated_at, ?) WHERE id = ?",
                            (term_ts, publish_id),
                        )
                self._fail_pre_auth(
                    publish_id,
                    dispatch_id,
                    ("uploading",),
                    res.error_code or "DOUYIN_UPLOAD_FAILED",
                    screenshot_rel=valid_shot_rel,
                    worker_terminated=res.terminated,
                )
        except Exception:
            # P1 #6 & P1 #7: Never strand a publish job in queued/preparing/uploading/submitting on unexpected exception!
            if authorized_in_parent or not dispatch_id:
                self._recover_stranded_publish(publish_id)
            else:
                try:
                    self._fail_pre_auth(
                        publish_id,
                        dispatch_id,
                        ("preparing", "uploading"),
                        "DOUYIN_UPLOAD_FAILED",
                        worker_terminated=False,
                    )
                except Exception:
                    self._recover_stranded_publish(publish_id)
        finally:
            stop_cancel_watch.set()
            if cancel_watch_thread is not None and cancel_watch_thread.is_alive():
                cancel_watch_thread.join(timeout=1.0)
            self._cleanup_packaged(publish_id, packaged_rel)
            shutil.rmtree(req_dir, ignore_errors=True)
            with self._state_lock:
                self._job_ffmpeg_procs.pop(publish_id, None)
                self._job_cancels.pop(publish_id, None)
            if browser_slot is not None:
                self._release_browser_slot(browser_slot)
            if acct_handle is not None:
                self._release_account(account_id, acct_handle)

    def cancel_publish(self, publish_id: str) -> dict[str, Any]:
        self.require_auth_configured()
        updated_row: dict[str, Any] | None = None
        packaged_rel: str | None = None
        with self.repo.db.transaction() as conn:
            row = self.repo.get_publish_job_raw(publish_id, conn=conn)
            if row is None:
                raise ApiError(404, "PUBLISH_JOB_NOT_FOUND", safe_publish_error_text("PUBLISH_JOB_NOT_FOUND") or "Not found.")
            st = str(row["status"])
            if st == "submitting":
                raise ApiError(409, "CANNOT_CANCEL_SUBMITTING", safe_publish_error_text("CANNOT_CANCEL_SUBMITTING") or "Cannot cancel submitting.")
            if st not in CANCELLABLE_PUBLISH_STATUSES:
                raise ApiError(409, "PUBLISH_ALREADY_TERMINAL", safe_publish_error_text("PUBLISH_ALREADY_TERMINAL") or "Already terminal.")
            packaged_rel = row.get("packaged_rel_path")
            placeholders = ",".join("?" for _ in CANCELLABLE_PUBLISH_STATUSES)
            cur = conn.execute(
                f"""
                UPDATE publish_jobs
                SET status = 'cancelled', stage_code = 'CANCELLED', stage_text = ?,
                    error_code = 'PUBLISH_CANCELLED', error_message = ?,
                    state_revision = state_revision + 1, updated_at = ?
                WHERE id = ? AND status IN ({placeholders})
                """,
                (
                    safe_stage_text("CANCELLED"),
                    safe_publish_error_text("PUBLISH_CANCELLED"),
                    utc_now_iso(),
                    publish_id,
                    *CANCELLABLE_PUBLISH_STATUSES,
                ),
            )
            if cur.rowcount != 1:
                # Lost race against pre-click CAS uploading -> submitting!
                fresh = self.repo.get_publish_job_raw(publish_id, conn=conn)
                if fresh and fresh["status"] == "submitting":
                    raise ApiError(409, "CANNOT_CANCEL_SUBMITTING", safe_publish_error_text("CANNOT_CANCEL_SUBMITTING") or "Cannot cancel submitting.")
                raise ApiError(409, "PUBLISH_ALREADY_TERMINAL", safe_publish_error_text("PUBLISH_ALREADY_TERMINAL") or "Already terminal.")
            updated_row = self.repo.get_publish_job_raw(publish_id, conn=conn)

        with self._state_lock:
            ev = self._job_cancels.setdefault(publish_id, threading.Event())
            ev.set()
            ff_proc = self._job_ffmpeg_procs.get(publish_id)
        if ff_proc is not None:
            terminate_process_group(ff_proc, pgid=(ff_proc.pid if os.name != "nt" else None), wait_sec=1.5)
        self._cleanup_packaged(publish_id, packaged_rel)

        assert updated_row is not None
        dto = project_publish_job_public(updated_row)
        self._emit("publish.updated", {"publish_job": dto})
        return dto

    def reconcile_publish(self, publish_id: str, resolution: str, *, note: str | None = None) -> dict[str, Any]:
        self.require_auth_configured()
        clean_note = str(note or "").strip()[:200] or None
        now_iso = utc_now_iso()
        now_ts = time.time()
        updated_row: dict[str, Any] | None = None

        with self.repo.db.transaction() as conn:
            row = self.repo.get_publish_job_raw(publish_id, conn=conn)
            if row is None:
                raise ApiError(404, "PUBLISH_JOB_NOT_FOUND", safe_publish_error_text("PUBLISH_JOB_NOT_FOUND") or "Not found.")
            if row["status"] != "needs_reconciliation":
                raise ApiError(409, "PUBLISH_NOT_RECONCILING", safe_publish_error_text("PUBLISH_NOT_RECONCILING") or "Not reconciling.")

            if resolution == "confirmed_not_published":
                # R2-P0-03 & P1 #6: Verify BOTH PID, POSIX process group, AND persisted start-time identity!
                term_at = row.get("worker_terminated_at")
                if term_at is None:
                    pid_check = row.get("worker_pid")
                    pgid_check = row.get("worker_pgid")
                    started_check = row.get("worker_started_at")
                    run_id_check = row.get("dispatch_id")
                    alive = (
                        is_verified_worker_pid_alive(
                            pid_check,
                            pgid=pgid_check,
                            started_at=started_check,
                            run_id=str(run_id_check) if run_id_check else None,
                        )
                        if pid_check is not None
                        else None
                    )
                    if alive is True:
                        raise ApiError(
                            409,
                            "PUBLISH_WORKER_STILL_ACTIVE",
                            safe_publish_error_text("PUBLISH_WORKER_STILL_ACTIVE") or "Worker still active.",
                        )
                    if alive is False:
                        term_at = now_ts
                    else:
                        deadline = row.get("quiescence_deadline")
                        if deadline is None or now_ts < float(deadline):
                            raise ApiError(
                                409,
                                "PUBLISH_WORKER_STILL_ACTIVE",
                                safe_publish_error_text("PUBLISH_WORKER_STILL_ACTIVE") or "Worker still active.",
                            )
                        term_at = now_ts

                conn.execute(
                    """
                    UPDATE publish_jobs
                    SET status = 'failed', stage_code = 'FAILED', stage_text = ?,
                        error_code = 'RECONCILED_NOT_PUBLISHED', error_message = ?,
                        reconciled_at = ?, reconcile_outcome = 'confirmed_not_published', reconcile_note = ?,
                        worker_terminated_at = COALESCE(worker_terminated_at, ?),
                        state_revision = state_revision + 1, updated_at = ?
                    WHERE id = ? AND status = 'needs_reconciliation'
                    """,
                    (
                        safe_stage_text("FAILED"),
                        safe_publish_error_text("RECONCILED_NOT_PUBLISHED"),
                        now_iso,
                        clean_note,
                        term_at,
                        now_iso,
                        publish_id,
                    ),
                )
            elif resolution == "confirmed_published":
                conn.execute(
                    """
                    UPDATE publish_jobs
                    SET status = 'done', progress = 100, stage_code = 'DONE', stage_text = ?,
                        error_code = NULL, error_message = NULL,
                        reconciled_at = ?, reconcile_outcome = 'confirmed_published', reconcile_note = ?,
                        state_revision = state_revision + 1, updated_at = ?
                    WHERE id = ? AND status = 'needs_reconciliation'
                    """,
                    (safe_stage_text("DONE"), now_iso, clean_note, now_iso, publish_id),
                )
            else:
                raise ApiError(422, "VALIDATION_ERROR", "Invalid reconciliation resolution.")

            updated_row = self.repo.get_publish_job_raw(publish_id, conn=conn)

        assert updated_row is not None
        dto = project_publish_job_public(updated_row)
        self._emit("publish.updated", {"publish_job": dto})
        return dto

    # ---------- Startup Orphan Convergence & Deterministic GC ----------

    def converge_orphaned_publishes_and_gc(self, *, startup: bool = True) -> None:
        now_iso = utc_now_iso()
        now_ts = time.time()
        lease_cutoff = now_ts - self.lease_ttl_sec
        to_emit: list[dict[str, Any]] = []
        packaged_to_delete: list[str] = []
        live_owners: set[str] = set()
        other_live_owners: set[str] = set()

        with self.repo.db.transaction() as conn:
            # Respect live worker_leases; distinguish peer live owners from self!
            live_owners = {
                str(r["owner_id"])
                for r in conn.execute("SELECT owner_id FROM worker_leases WHERE heartbeat_at >= ?", (lease_cutoff,)).fetchall()
            }
            other_live_owners = live_owners - {self.owner_id}
            if startup:
                live_owners.discard(self.owner_id)

            rows = conn.execute(
                "SELECT * FROM publish_jobs WHERE status IN ('queued', 'preparing', 'uploading', 'submitting')"
            ).fetchall()
            for r in rows:
                d = self.repo._publish_job_row_to_dict(r)
                owner = str(d.get("worker_owner") or "").strip()
                if owner and owner in live_owners:
                    continue
                if d["status"] == "queued" and not owner:
                    # P1 #5: Unowned queued rows are converged on clean startup (no peers) OR once older than lease_ttl_sec!
                    if not startup or bool(other_live_owners):
                        try:
                            created_dt = datetime.fromisoformat(str(d["created_at"]).replace("Z", "+00:00"))
                            age_sec = max(0.0, now_ts - created_dt.timestamp())
                        except Exception:
                            age_sec = self.lease_ttl_sec + 1.0
                        if age_sec < self.lease_ttl_sec:
                            continue
                pid_val = d.get("worker_pid")
                pgid_val = d.get("worker_pgid")
                started_val = d.get("worker_started_at")
                run_id_val = d.get("dispatch_id")
                confirmed_dead = False
                if pid_val is not None:
                    alive = is_verified_worker_pid_alive(
                        pid_val,
                        pgid=pgid_val,
                        started_at=started_val,
                        run_id=str(run_id_val) if run_id_val else None,
                    )
                    if alive is True:
                        confirmed_dead = terminate_process_group(pid=pid_val, pgid=pgid_val, wait_sec=2.0)
                    elif alive is False:
                        confirmed_dead = True
                else:
                    confirmed_dead = d["status"] != "submitting"

                term_ts = now_ts if confirmed_dead else None
                fallback_deadline = now_ts + float(self.config.douyin_publish_timeout_sec) + 15.0
                if d.get("packaged_rel_path"):
                    packaged_to_delete.append(str(d["packaged_rel_path"]))

                if d["status"] == "submitting":
                    conn.execute(
                        """
                        UPDATE publish_jobs
                        SET status = 'needs_reconciliation', stage_code = 'NEEDS_RECONCILIATION', stage_text = ?,
                            error_code = 'NEEDS_RECONCILIATION', error_message = ?,
                            packaged_rel_path = NULL,
                            quiescence_deadline = COALESCE(quiescence_deadline, ?),
                            worker_terminated_at = COALESCE(worker_terminated_at, ?),
                            state_revision = state_revision + 1, updated_at = ?
                        WHERE id = ? AND status = 'submitting'
                        """,
                        (
                            safe_stage_text("NEEDS_RECONCILIATION"),
                            safe_publish_error_text("NEEDS_RECONCILIATION"),
                            fallback_deadline,
                            term_ts,
                            now_iso,
                            d["id"],
                        ),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE publish_jobs
                        SET status = 'failed', stage_code = 'FAILED', stage_text = ?,
                            error_code = 'WORKER_INTERRUPTED', error_message = ?,
                            packaged_rel_path = NULL,
                            worker_terminated_at = COALESCE(worker_terminated_at, ?),
                            state_revision = state_revision + 1, updated_at = ?
                        WHERE id = ? AND status IN ('queued', 'preparing', 'uploading')
                        """,
                        (
                            safe_stage_text("FAILED"),
                            safe_publish_error_text("WORKER_INTERRUPTED"),
                            term_ts,
                            now_iso,
                            d["id"],
                        ),
                    )
                upd = self.repo.get_publish_job_raw(d["id"], conn=conn)
                if upd is not None:
                    to_emit.append(upd)

            # Reclaim packaged_rel_path from terminal/reconciling/stale rows
            stale_pkg_rows = conn.execute(
                "SELECT id, worker_owner, packaged_rel_path FROM publish_jobs WHERE packaged_rel_path IS NOT NULL"
            ).fetchall()
            for pr in stale_pkg_rows:
                p_owner = str(pr["worker_owner"] or "").strip()
                if p_owner and p_owner in live_owners:
                    continue
                packaged_to_delete.append(str(pr["packaged_rel_path"]))
                conn.execute("UPDATE publish_jobs SET packaged_rel_path = NULL WHERE id = ?", (pr["id"],))

            # P2 #1: GC old diagnostic screenshots (> 7 days), bump state_revision, AND emit publish.updated!
            cutoff_iso = (datetime.now(timezone.utc) - timedelta(days=SCREENSHOT_RETENTION_DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
            old_shots = conn.execute(
                "SELECT id, screenshot_rel_path FROM publish_jobs WHERE screenshot_rel_path IS NOT NULL AND updated_at < ?",
                (cutoff_iso,),
            ).fetchall()
            for sr in old_shots:
                try:
                    safe_resolve_under(self.config.data_dir, str(sr["screenshot_rel_path"])).unlink(missing_ok=True)
                except Exception:
                    pass
                cur_os = conn.execute(
                    """
                    UPDATE publish_jobs
                    SET screenshot_rel_path = NULL, state_revision = state_revision + 1, updated_at = ?
                    WHERE id = ? AND screenshot_rel_path IS NOT NULL
                    """,
                    (now_iso, sr["id"]),
                )
                if cur_os.rowcount == 1:
                    upd_os = self.repo.get_publish_job_raw(str(sr["id"]), conn=conn)
                    if upd_os is not None:
                        to_emit.append(upd_os)

        for rel in packaged_to_delete:
            try:
                safe_resolve_under(self.config.data_dir, rel).unlink(missing_ok=True)
            except Exception:
                pass

        # P1 #7 & P2 #2: Acquire ALL local semaphore permits AND verify ZERO live cross-owner publish_locks
        # inside SQLite before sweeping shared tmp / orphan credentials / disk artifacts!
        total_permits = self._max_browser_concurrency
        acquired_permits = 0
        try:
            while acquired_permits < total_permits:
                if not self._browser_sem.acquire(blocking=False):
                    break
                acquired_permits += 1

            if acquired_permits == total_permits:
                with self._uid_bind_lock:
                    with self._state_lock:
                        self_idle = (
                            self._active_browser_sessions == 0
                            and not self._active_account_ops
                            and not self._pending_publishes
                        )
                    if self_idle:
                        with self.repo.db.transaction() as conn:
                            gc_now = time.time()
                            gc_lease_cutoff = gc_now - self.lease_ttl_sec
                            # Clean expired / dead-owner locks first
                            conn.execute(
                                """
                                DELETE FROM publish_locks
                                WHERE expires_at < ?
                                   OR owner_id IN (SELECT owner_id FROM worker_leases WHERE heartbeat_at < ?)
                                """,
                                (gc_now, gc_lease_cutoff),
                            )
                            fresh_live_owners = {
                                str(r["owner_id"])
                                for r in conn.execute(
                                    "SELECT owner_id FROM worker_leases WHERE heartbeat_at >= ?",
                                    (gc_lease_cutoff,),
                                ).fetchall()
                            }
                            active_db_locks = conn.execute(
                                "SELECT COUNT(1) AS c FROM publish_locks WHERE expires_at >= ?",
                                (gc_now,),
                            ).fetchone()
                            has_active_db_locks = bool(active_db_locks and int(active_db_locks["c"]) > 0)
                            if not (fresh_live_owners - {self.owner_id}) and not has_active_db_locks:
                                fresh_referenced_creds = {
                                    str(r["storage_rel_path"])
                                    for r in conn.execute("SELECT storage_rel_path FROM publish_accounts").fetchall()
                                }
                                fresh_publish_ids = {
                                    str(r["id"])
                                    for r in conn.execute("SELECT id FROM publish_jobs").fetchall()
                                }
                                active_publish_ids = {
                                    str(r["id"])
                                    for r in conn.execute(
                                        "SELECT id FROM publish_jobs WHERE status IN ('queued', 'preparing', 'uploading', 'submitting')"
                                    ).fetchall()
                                }
                                if self.config.publish_tmp_dir.is_dir():
                                    for child in self.config.publish_tmp_dir.iterdir():
                                        try:
                                            if child.is_dir():
                                                shutil.rmtree(child, ignore_errors=True)
                                            else:
                                                child.unlink(missing_ok=True)
                                        except Exception:
                                            pass

                                if self.config.douyin_secrets_dir.is_dir():
                                    for cred in self.config.douyin_secrets_dir.iterdir():
                                        if not cred.is_file():
                                            continue
                                        rel = f"secrets/douyin/{cred.name}"
                                        if rel not in fresh_referenced_creds:
                                            self._safe_unlink(cred)

                                shot_cutoff_epoch = now_ts - float(SCREENSHOT_RETENTION_DAYS * 86400)
                                if self.config.projects_dir.is_dir():
                                    for pub_dir in self.config.projects_dir.glob("*/publishes/*"):
                                        if not pub_dir.is_dir():
                                            continue
                                        if pub_dir.name not in fresh_publish_ids:
                                            self._safe_rmtree(pub_dir)
                                            continue
                                        if pub_dir.name not in active_publish_ids:
                                            for stale in (
                                                list(pub_dir.glob("packaged_9_16.mp4"))
                                                + list(pub_dir.glob("staged_upload.mp4"))
                                                + list(pub_dir.glob(".packaged_*.mp4"))
                                                + list(pub_dir.glob(".*.tmp.mp4"))
                                                + list(pub_dir.glob(".diagnostic.png.*.tmp.png"))
                                            ):
                                                self._safe_unlink(stale)
                                        # P2 #2: Enforce 7-day physical mtime retention AND clear DB screenshot_rel_path together!
                                        diag_png = pub_dir / "diagnostic.png"
                                        if diag_png.is_file():
                                            try:
                                                if diag_png.stat().st_mtime < shot_cutoff_epoch:
                                                    diag_png.unlink(missing_ok=True)
                                                    cur_clr = conn.execute(
                                                        """
                                                        UPDATE publish_jobs
                                                        SET screenshot_rel_path = NULL, state_revision = state_revision + 1, updated_at = ?
                                                        WHERE id = ? AND screenshot_rel_path IS NOT NULL
                                                        """,
                                                        (now_iso, pub_dir.name),
                                                    )
                                                    if cur_clr.rowcount == 1:
                                                        upd_clr = self.repo.get_publish_job_raw(pub_dir.name, conn=conn)
                                                        if upd_clr is not None:
                                                            to_emit.append(upd_clr)
                                            except Exception:
                                                pass
        finally:
            for _ in range(acquired_permits):
                self._browser_sem.release()

        for row in to_emit:
            self._emit("publish.updated", {"publish_job": project_publish_job_public(row)})

    def shutdown(self) -> None:
        self._shutting_down.set()
        if self._sweep_thread is not None and self._sweep_thread.is_alive():
            self._sweep_thread.join(timeout=2.0)
        with self._state_lock:
            for sess in self._login_sessions.values():
                sess.cancel_event.set()
            for ev in self._job_cancels.values():
                ev.set()
            ff_procs = [p for p in self._job_ffmpeg_procs.values() if p is not None]
        for p in ff_procs:
            terminate_process_group(p, pgid=(p.pid if os.name != "nt" else None), wait_sec=1.0)
        self._pool.shutdown(wait=True, cancel_futures=True)
        # P1 #5: Converge any unstarted queued publish jobs whose pending futures were cancelled on shutdown!
        with self._state_lock:
            cancelled_pending = list(self._pending_publishes)
            self._pending_publishes.clear()
        for pub_id in cancelled_pending:
            self._recover_stranded_publish(pub_id)
        try:
            with self.repo.db.transaction() as conn:
                conn.execute("DELETE FROM publish_locks WHERE owner_id = ?", (self.owner_id,))
        except Exception:
            pass
