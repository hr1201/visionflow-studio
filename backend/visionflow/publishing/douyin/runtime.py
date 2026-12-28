from __future__ import annotations

import importlib.util
import os
import shutil
import signal
import stat
import subprocess
import time
from pathlib import Path
from typing import Any

from visionflow.config import AppConfig
from visionflow.media.thumbnails import safe_resolve_under

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
MAX_ARTIFACT_PNG_BYTES = 5 * 1024 * 1024  # 5 MiB

_ALLOWED_ENV_KEYS: tuple[str, ...] = (
    "PATH",
    "HOME",
    "USERPROFILE",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "LOCALAPPDATA",
    "APPDATA",
    "TEMP",
    "TMP",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "DISPLAY",
    "XDG_RUNTIME_DIR",
    "PLAYWRIGHT_BROWSERS_PATH",
)


def _is_executable_file(path: Path) -> bool:
    """P2 #2: Verify path is a regular executable file (executable bit on POSIX, executable suffix on Windows)."""
    if not path.is_file():
        return False
    if os.name == "nt":
        return path.suffix.lower() in (".exe", ".cmd", ".bat", ".com")
    return os.access(path, os.X_OK)


_BUNDLED_CHROMIUM_BIN_NAMES: tuple[str, ...] = (
    "chrome.exe",
    "headless_shell.exe",
    "chrome",
    "chrome-headless-shell",
    "headless_shell",
    "chromium",
)


def _find_bundled_chromium_executable(base: Path) -> str | None:
    if not str(base) or not base.is_dir():
        return None
    for ch_dir in sorted(base.glob("chromium*")):
        if not ch_dir.is_dir():
            continue
        for bin_name in _BUNDLED_CHROMIUM_BIN_NAMES:
            for cand in ch_dir.rglob(bin_name):
                if _is_executable_file(cand):
                    return str(cand)
    return None


def detect_douyin_runtime(config: AppConfig) -> tuple[bool, bool, str | None]:
    """Static detection of Playwright package & real executable Chromium binary (never launches a browser)."""
    pw_ok = importlib.util.find_spec("playwright") is not None
    chromium_path: str | None = None
    if config.douyin_chromium_path:
        cand = Path(config.douyin_chromium_path)
        if _is_executable_file(cand):
            chromium_path = str(cand)
    if chromium_path is None:
        for name in ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable"):
            found = shutil.which(name)
            if found and _is_executable_file(Path(found)):
                chromium_path = found
                break
    chromium_ok = chromium_path is not None
    # Note: Playwright may also have its own downloaded Chromium executable when pw_ok is True (P2 #1: return its path!)
    if not chromium_ok and pw_ok:
        for base in (
            Path(os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "") or ""),
            Path.home() / ".cache" / "ms-playwright",
            Path(os.environ.get("LOCALAPPDATA", "") or "") / "ms-playwright",
        ):
            found_bundled = _find_bundled_chromium_executable(base)
            if found_bundled is not None:
                chromium_path = found_bundled
                chromium_ok = True
                break
    return pw_ok, chromium_ok, chromium_path


def build_scrubbed_worker_env(*, worker_run_id: str | None = None) -> dict[str, str]:
    """Build minimal worker environment excluding VF_ACCESS_TOKEN and all AI provider secrets.
    Optionally stamps non-secret VF_WORKER_RUN_ID (publish dispatch UUID) inherited by Playwright/Chromium
    descendants for cryptographically unique Linux /proc/<pid>/environ process-tree ownership proof."""
    env: dict[str, str] = {}
    for key in _ALLOWED_ENV_KEYS:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    env["TZ"] = "Asia/Shanghai"
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    clean_rid = str(worker_run_id or "").strip()
    if clean_rid:
        env["VF_WORKER_RUN_ID"] = clean_rid
    return env


def validate_artifact_png(
    path: Path,
    root: Path,
    *,
    max_bytes: int = MAX_ARTIFACT_PNG_BYTES,
) -> Path:
    """Strictly verify a worker-written PNG artifact stays under root, is not a symlink,
    has valid PNG magic bytes, and is within size bounds."""
    resolved_root = root.resolve()
    if path.is_symlink():
        raise ValueError("Symlink artifact is forbidden.")
    try:
        rel = path.resolve().relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError("Artifact path escapes allowed root directory.") from exc
    resolved = safe_resolve_under(resolved_root, rel.as_posix())
    if resolved.is_symlink() or not resolved.is_file():
        raise ValueError("Artifact is missing or not a regular file.")
    st = os.lstat(resolved)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("Artifact is not a regular file.")
    if st.st_size <= len(PNG_MAGIC) or st.st_size > max_bytes:
        raise ValueError("Artifact size is invalid or exceeds limit.")
    with resolved.open("rb") as fh:
        head = fh.read(len(PNG_MAGIC))
    if head != PNG_MAGIC:
        raise ValueError("Artifact does not start with valid PNG header.")
    return resolved


def terminate_process_group(
    proc: subprocess.Popen[Any] | None = None,
    *,
    pid: int | None = None,
    pgid: int | None = None,
    wait_sec: float = 3.0,
) -> bool:
    """Terminate and reap a worker subprocess group cleanly. Returns True when confirmed terminated."""
    target_pid = proc.pid if proc is not None else pid
    if target_pid is None or target_pid <= 0:
        return True

    if os.name == "nt":
        # P1 #6: Require taskkill /PID <pid> /T /F exit code 0 to confirm tree termination.
        # Exit code 128 ("process not found") means the parent PID already vanished before taskkill could
        # enumerate & kill descendants, so we MUST fail closed (False) and let quiescence_deadline govern!
        tk_ok = False
        try:
            tk = subprocess.run(
                ["taskkill", "/PID", str(target_pid), "/T", "/F"],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            tk_ok = tk.returncode == 0
        except Exception:
            tk_ok = False
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=wait_sec)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                        proc.wait(timeout=2.0)
                    except Exception:
                        pass
                except Exception:
                    pass
            return proc.poll() is not None and tk_ok
        return tk_ok

    # POSIX: terminate & verify the ENTIRE process group (worker + Chromium descendants!),
    # never returning early just because the direct parent exited while descendants remain!
    target_pgid = pgid if (pgid is not None and pgid > 0) else target_pid

    def _pgroup_alive() -> bool:
        try:
            os.killpg(target_pgid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def _pid_alive() -> bool:
        if proc is not None:
            return proc.poll() is None
        try:
            os.kill(target_pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    pg_existed = False
    try:
        os.killpg(target_pgid, signal.SIGTERM)
        pg_existed = True
    except ProcessLookupError:
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
        elif proc is None:
            try:
                os.kill(target_pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except Exception:
                pass
    except Exception:
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    deadline = time.monotonic() + max(0.2, wait_sec)
    while time.monotonic() < deadline:
        if proc is not None:
            proc.poll()
        if not _pid_alive() and (not pg_existed or not _pgroup_alive()):
            return True
        time.sleep(0.05)

    # Escalate to SIGKILL on entire process group and direct PID
    try:
        os.killpg(target_pgid, signal.SIGKILL)
        pg_existed = True
    except ProcessLookupError:
        pass
    except Exception:
        pass

    if proc is not None:
        if proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            proc.wait(timeout=2.0)
        except Exception:
            pass
    else:
        try:
            os.kill(target_pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except Exception:
            pass

    kill_deadline = time.monotonic() + 2.0
    while time.monotonic() < kill_deadline:
        if proc is not None:
            proc.poll()
        if not _pid_alive() and (not pg_existed or not _pgroup_alive()):
            return True
        time.sleep(0.05)

    return (not _pid_alive()) and (not pg_existed or not _pgroup_alive())


_WORKER_GROUP_CMDLINE_TOKENS: tuple[str, ...] = (
    "visionflow.publishing.douyin.worker_cli",
    "playwright",
    "chromium",
    "chrome",
)


def _parse_proc_stat_fields(stat_txt: str) -> tuple[int | None, bool, int | None]:
    """Parse (pgrp, is_zombie, starttime_ticks) from Linux /proc/<pid>/stat safely (handles spaces/parens in comm)."""
    rparen = stat_txt.rfind(")")
    if rparen < 0:
        return None, False, None
    tail = stat_txt[rparen + 1 :].strip().split()
    # After ')': index 0=state, 1=ppid, 2=pgrp, ..., 19=starttime (field 22)
    if len(tail) < 20:
        return None, False, None
    is_zombie = tail[0] == "Z"
    try:
        return int(tail[2]), is_zombie, int(tail[19])
    except ValueError:
        return None, is_zombie, None


def _linux_boot_time_and_clk_tck() -> tuple[float | None, float | None]:
    try:
        clk = float(os.sysconf("SC_CLK_TCK"))
        if clk <= 0:
            return None, None
        for line in Path("/proc/stat").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("btime "):
                parts = line.split()
                if len(parts) >= 2:
                    return float(parts[1]), clk
    except Exception:
        pass
    return None, None


def _proc_entry_identity(proc_dir: Path, btime: float | None, clk_tck: float | None) -> tuple[bool, int | None, bool, float | None]:
    """Return (readable, pgrp, is_zombie, start_epoch); distinguishes vanished process vs unreadable permission error."""
    try:
        stat_txt = (proc_dir / "stat").read_text(encoding="utf-8", errors="replace")
    except (FileNotFoundError, ProcessLookupError):
        return True, None, False, None
    except Exception:
        return False, None, False, None
    pgrp, is_zombie, start_ticks = _parse_proc_stat_fields(stat_txt)
    start_epoch: float | None = None
    if start_ticks is not None and btime is not None and clk_tck is not None:
        start_epoch = btime + (float(start_ticks) / clk_tck)
    return True, pgrp, is_zombie, start_epoch


def _proc_environ_has_run_id(proc_dir: Path, run_id: str) -> bool:
    """Verify /proc/<pid>/environ contains exact NUL-delimited VF_WORKER_RUN_ID=<run_id>."""
    expected = f"VF_WORKER_RUN_ID={run_id}".encode("utf-8")
    try:
        raw_env = (proc_dir / "environ").read_bytes()
    except Exception:
        return False
    return expected in raw_env.split(b"\x00")


def is_verified_worker_pid_alive(
    pid: int | None,
    *,
    pgid: int | None = None,
    started_at: float | None = None,
    run_id: str | None = None,
) -> bool | None:
    """P1 #6 & P2 #2: Verify worker PID and ENTIRE POSIX process-group liveness + start-time + VF_WORKER_RUN_ID!"""
    if pid is None or pid <= 0:
        return None
    if os.name == "posix" and Path("/proc").is_dir():
        target_pgid = pgid if (pgid is not None and pgid > 0) else None
        if target_pgid is None:
            return None

        try:
            os.killpg(target_pgid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return None
        except Exception:
            return None

        clean_run_id = str(run_id or "").strip()
        if started_at is None or started_at <= 0 or not clean_run_id:
            return None
        btime, clk_tck = _linux_boot_time_and_clk_tck()
        if btime is None or clk_tck is None:
            return None

        my_uid = os.getuid() if hasattr(os, "getuid") else None
        found_verified_member = False
        found_unrelated_member = False
        try:
            for entry in Path("/proc").iterdir():
                if not entry.name.isdigit():
                    continue
                stat_ok, pgrp, is_zombie, proc_start = _proc_entry_identity(entry, btime, clk_tck)
                if not stat_ok:
                    # Unreadable /proc/<pid>/stat (e.g. hidepid/permission) -> cannot rule out unrelated member!
                    found_unrelated_member = True
                    continue
                if pgrp != target_pgid or is_zombie:
                    continue
                entry_pid = int(entry.name)
                try:
                    est = entry.stat()
                    cmd = (entry / "cmdline").read_bytes().decode("utf-8", errors="replace").lower()
                except (FileNotFoundError, ProcessLookupError):
                    continue
                except PermissionError:
                    found_unrelated_member = True
                    continue
                if my_uid is not None and est.st_uid != my_uid:
                    found_unrelated_member = True
                    continue
                if proc_start is None or not _proc_environ_has_run_id(entry, clean_run_id):
                    found_unrelated_member = True
                    continue
                is_worker = "visionflow.publishing.douyin.worker_cli" in cmd
                is_child_browser = any(tok in cmd for tok in _WORKER_GROUP_CMDLINE_TOKENS[1:])
                if entry_pid == target_pgid:
                    # Group leader MUST be worker_cli started at started_at (NEVER a generic browser leader!)
                    if is_worker and abs(proc_start - float(started_at)) <= 10.0:
                        found_verified_member = True
                    else:
                        found_unrelated_member = True
                elif is_worker:
                    if abs(proc_start - float(started_at)) <= 10.0:
                        found_verified_member = True
                    else:
                        found_unrelated_member = True
                elif is_child_browser:
                    if float(started_at) - 5.0 <= proc_start <= float(started_at) + 900.0:
                        found_verified_member = True
                    else:
                        found_unrelated_member = True
                else:
                    found_unrelated_member = True
        except Exception:
            return None

        if found_unrelated_member:
            # PGID was reused by or contains an unrelated/unverified process -> NEVER kill; fail closed as None!
            return None
        if found_verified_member:
            return True
        # Re-check whether group vanished during scan
        try:
            os.killpg(target_pgid, 0)
            return None
        except ProcessLookupError:
            return False
        except Exception:
            return None
    # Non-/proc OS (Windows/macOS): cannot independently prove descendant process tree exit -> fail-closed None
    return None
