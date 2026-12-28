from __future__ import annotations

import json
import os
import re
import stat
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

MASK_PLACEHOLDER = "********"


def parse_csv_or_lines(raw: str | list[str] | None) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        tokens = [str(x).strip() for x in raw]
    else:
        tokens = [x.strip() for x in re.split(r"[\r\n,;]+", str(raw))]
    out: list[str] = []
    for tok in tokens:
        if tok and tok not in out:
            out.append(tok)
    return out


def sanitize_api_base(url: str | None) -> str:
    raw = str(url or "").strip()
    if not raw:
        return ""
    parts = urlsplit(raw)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("API base URL must be a valid http(s) URL")
    netloc = parts.hostname
    if ":" in netloc and not netloc.startswith("["):
        netloc = f"[{netloc}]"
    if parts.port:
        netloc = f"{netloc}:{parts.port}"
    path = parts.path.rstrip("/")
    return urlunsplit((parts.scheme, netloc, path, "", ""))


def url_origin(url: str | None) -> str:
    """Return normalized lowercase 'scheme://host[:port]' origin for credential binding."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    parts = urlsplit(raw)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return ""
    scheme = parts.scheme.lower()
    host = parts.hostname.lower()
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port = parts.port
    default_port = 443 if scheme == "https" else 80
    if port is not None and port != default_port:
        return f"{scheme}://{host}:{port}"
    return f"{scheme}://{host}"


def _atomic_write_text(path: Path, text: str, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
    file_mode = mode if mode is not None else 0o600
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    fd = os.open(str(tmp), flags, file_mode)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(text.encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

    if mode is not None:
        try:
            os.chmod(tmp, mode)
        except OSError:
            if os.name != "nt":
                tmp.unlink(missing_ok=True)
                raise
        if os.name != "nt":
            actual_mode = stat.S_IMODE(os.stat(tmp).st_mode)
            if actual_mode != mode:
                tmp.unlink(missing_ok=True)
                raise PermissionError(f"Failed to enforce secure permissions ({oct(mode)}) on {path.name}")

    os.replace(tmp, path)
    if mode is not None:
        try:
            os.chmod(path, mode)
        except OSError:
            if os.name != "nt":
                raise


@dataclass
class AppConfig:
    # P1-01: safe loopback default when launched without explicit host override
    host: str = "127.0.0.1"
    port: int = 8000
    data_dir: Path = field(default_factory=lambda: Path("./data"))
    public_base_url: str = ""
    access_token: str = ""
    worker_concurrency: int = 1

    env_gemini_keys: list[str] = field(default_factory=list)
    env_gemini_model: str = "gemini-3.5-flash"
    env_gemini_proxies: list[str] = field(default_factory=list)

    env_video_api_base: str = "http://127.0.0.1:18610"
    env_video_api_key: str = ""
    env_video_model: str = "muse-video-2.0"
    env_video_cooldown_sec: int = 60
    env_video_poll_interval_sec: float = 3.0

    env_llm_api_base: str | None = None
    env_llm_api_key: str | None = None
    env_llm_model: str = "muse-spark"

    env_tts_bin: str = "edge-tts"
    env_tts_proxy: str | None = None

    douyin_enabled: bool = False
    douyin_chromium_path: str | None = None
    douyin_max_concurrency: int = 1
    douyin_login_timeout_sec: int = 180
    douyin_publish_timeout_sec: int = 420

    web_dist_dir: Path | None = None

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir).resolve()
        if self.web_dist_dir is not None:
            self.web_dist_dir = Path(self.web_dist_dir).resolve()
        self.worker_concurrency = max(1, min(8, int(self.worker_concurrency or 1)))
        self.env_video_cooldown_sec = max(1, min(3600, int(self.env_video_cooldown_sec or 60)))
        self.env_video_poll_interval_sec = max(0.01, min(30.0, float(self.env_video_poll_interval_sec or 3.0)))
        self.douyin_enabled = bool(self.douyin_enabled)
        self.douyin_chromium_path = str(self.douyin_chromium_path).strip() or None if self.douyin_chromium_path else None
        self.douyin_max_concurrency = max(1, min(2, int(self.douyin_max_concurrency or 1)))
        self.douyin_login_timeout_sec = max(30, min(300, int(self.douyin_login_timeout_sec or 180)))
        self.douyin_publish_timeout_sec = max(60, min(900, int(self.douyin_publish_timeout_sec or 420)))

    @property
    def db_path(self) -> Path:
        return self.data_dir / "visionflow.db"

    @property
    def secrets_path(self) -> Path:
        return self.data_dir / "secrets.json"

    @property
    def assets_dir(self) -> Path:
        return self.data_dir / "assets"

    @property
    def projects_dir(self) -> Path:
        return self.data_dir / "projects"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def douyin_secrets_dir(self) -> Path:
        return self.data_dir / "secrets" / "douyin"

    @property
    def publish_tmp_dir(self) -> Path:
        return self.data_dir / "tmp" / "publish"

    @property
    def auth_required(self) -> bool:
        return bool(self.access_token.strip())

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.assets_dir, self.projects_dir, self.uploads_dir):
            d.mkdir(parents=True, exist_ok=True)
        for priv_dir in (
            self.data_dir / "secrets",
            self.douyin_secrets_dir,
            self.data_dir / "tmp",
            self.publish_tmp_dir,
        ):
            priv_dir.mkdir(parents=True, exist_ok=True)
            if os.name != "nt":
                os.chmod(priv_dir, 0o700)


def load_config() -> AppConfig:
    def _int_env(name: str, default: int) -> int:
        val = os.environ.get(name, "").strip()
        try:
            return int(val) if val else default
        except ValueError:
            return default

    def _float_env(name: str, default: float) -> float:
        val = os.environ.get(name, "").strip()
        try:
            return float(val) if val else default
        except ValueError:
            return default

    def _bool_env(name: str, default: bool = False) -> bool:
        val = os.environ.get(name, "").strip().lower()
        if not val:
            return default
        return val in ("1", "true", "yes", "on")

    llm_base_raw = os.environ.get("VF_LLM_API_BASE", "").strip()
    llm_key_raw = os.environ.get("VF_LLM_API_KEY", "").strip()
    tts_proxy_raw = os.environ.get("VF_TTS_PROXY", "").strip()
    douyin_chromium_raw = os.environ.get("VF_DOUYIN_CHROMIUM_PATH", "").strip()
    web_dist_env = os.environ.get("VF_WEB_DIST_DIR", "").strip()
    if web_dist_env:
        web_dist: Path | None = Path(web_dist_env)
    else:
        cand = Path(__file__).resolve().parents[2] / "web" / "dist"
        web_dist = cand if cand.is_dir() else None

    return AppConfig(
        host=os.environ.get("VF_HOST", "127.0.0.1").strip() or "127.0.0.1",
        port=_int_env("VF_PORT", 8000),
        data_dir=Path(os.environ.get("VF_DATA_DIR", "./data").strip() or "./data"),
        public_base_url=os.environ.get("VF_PUBLIC_BASE_URL", "").strip().rstrip("/"),
        access_token=os.environ.get("VF_ACCESS_TOKEN", "").strip(),
        worker_concurrency=_int_env("VF_WORKER_CONCURRENCY", 1),
        env_gemini_keys=parse_csv_or_lines(os.environ.get("VF_GEMINI_API_KEYS", "")),
        env_gemini_model=os.environ.get("VF_GEMINI_MODEL", "gemini-3.5-flash").strip() or "gemini-3.5-flash",
        env_gemini_proxies=parse_csv_or_lines(os.environ.get("VF_GEMINI_PROXIES", "")),
        env_video_api_base=os.environ.get("VF_VIDEO_API_BASE", "http://127.0.0.1:18610").strip() or "http://127.0.0.1:18610",
        env_video_api_key=os.environ.get("VF_VIDEO_API_KEY", "").strip(),
        env_video_model=os.environ.get("VF_VIDEO_MODEL", "muse-video-2.0").strip() or "muse-video-2.0",
        env_video_cooldown_sec=_int_env("VF_VIDEO_COOLDOWN_SEC", 60),
        env_video_poll_interval_sec=_float_env("VF_VIDEO_POLL_INTERVAL_SEC", 3.0),
        env_llm_api_base=llm_base_raw or None,
        env_llm_api_key=llm_key_raw or None,
        env_llm_model=os.environ.get("VF_LLM_MODEL", "muse-spark").strip() or "muse-spark",
        env_tts_bin=os.environ.get("VF_TTS_BIN", "edge-tts").strip() or "edge-tts",
        env_tts_proxy=tts_proxy_raw or None,
        douyin_enabled=_bool_env("VF_DOUYIN_ENABLED", False),
        douyin_chromium_path=douyin_chromium_raw or None,
        douyin_max_concurrency=_int_env("VF_DOUYIN_MAX_CONCURRENCY", 1),
        douyin_login_timeout_sec=_int_env("VF_DOUYIN_LOGIN_TIMEOUT_SEC", 180),
        douyin_publish_timeout_sec=_int_env("VF_DOUYIN_PUBLISH_TIMEOUT_SEC", 420),
        web_dist_dir=web_dist,
    )


class SecretsStore:
    """Thread-safe 0o600 persistence for runtime provider credentials and overrides."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._lock = threading.Lock()

    def _read_raw(self) -> dict[str, Any]:
        p = self._config.secrets_path
        if not p.is_file():
            return {}
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _write_raw(self, data: dict[str, Any]) -> None:
        _atomic_write_text(
            self._config.secrets_path,
            json.dumps(data, ensure_ascii=False, indent=2),
            mode=stat.S_IRUSR | stat.S_IWUSR,
        )

    def get_effective(self) -> dict[str, Any]:
        with self._lock:
            saved = self._read_raw()
        cfg = self._config

        # Gemini
        gem_cleared = bool(saved.get("gemini_cleared"))
        if gem_cleared:
            gem_keys: list[str] = []
        elif "gemini_keys" in saved:
            gem_keys = [str(k).strip() for k in (saved.get("gemini_keys") or []) if str(k).strip()]
        else:
            gem_keys = list(cfg.env_gemini_keys)

        gem_model = str(saved.get("gemini_model") or cfg.env_gemini_model or "gemini-3.5-flash").strip()
        if "gemini_proxies" in saved:
            gem_proxies = [str(p).strip() for p in (saved.get("gemini_proxies") or []) if str(p).strip()]
        else:
            gem_proxies = list(cfg.env_gemini_proxies)

        # Video provider — P0-R3-02: NEVER reactivate any originless persisted credential!
        video_base = sanitize_api_base(str(saved.get("video_api_base") or cfg.env_video_api_base or "http://127.0.0.1:18610").strip())
        eff_video_origin = url_origin(video_base)
        if "video_api_key" in saved:
            saved_vkey = saved.get("video_api_key") or None
            saved_vorig = str(saved.get("video_api_key_origin") or "").strip()
            # Must have an explicit persisted origin binding matching eff_video_origin
            video_key = saved_vkey if (saved_vkey and saved_vorig and saved_vorig == eff_video_origin) else None
        else:
            env_vorig = url_origin(cfg.env_video_api_base)
            video_key = (cfg.env_video_api_key or None) if eff_video_origin == env_vorig else None
        video_model = str(saved.get("video_model") or cfg.env_video_model or "muse-video-2.0").strip()
        video_cooldown = int(saved.get("video_cooldown_sec") or cfg.env_video_cooldown_sec or 60)

        # Optional independent LLM fallback — P0-R3-02: strict persisted origin requirement
        if "llm_api_base" in saved:
            llm_base_raw = saved.get("llm_api_base") or None
        else:
            llm_base_raw = cfg.env_llm_api_base or None
        llm_base = sanitize_api_base(llm_base_raw) if llm_base_raw else None
        if llm_base is None:
            llm_key = None
        else:
            eff_llm_origin = url_origin(llm_base)
            if "llm_api_key" in saved:
                saved_lkey = saved.get("llm_api_key") or None
                saved_lorig = str(saved.get("llm_api_key_origin") or "").strip()
                llm_key = saved_lkey if (saved_lkey and saved_lorig and saved_lorig == eff_llm_origin) else None
            else:
                env_lorig = url_origin(cfg.env_llm_api_base)
                llm_key = (cfg.env_llm_api_key or None) if eff_llm_origin == env_lorig else None
        llm_model = str(saved.get("llm_model") or cfg.env_llm_model or "muse-spark").strip()

        # TTS
        if "tts_proxy" in saved:
            tts_proxy = saved.get("tts_proxy") or None
        else:
            tts_proxy = cfg.env_tts_proxy or None

        return {
            "gemini": {
                "model": gem_model,
                "keys": gem_keys,
                "proxies": gem_proxies,
                "cleared": gem_cleared,
            },
            "video": {
                "api_base": sanitize_api_base(video_base),
                "api_key": video_key,
                "model": video_model,
                "cooldown_sec": max(1, min(3600, video_cooldown)),
            },
            "llm": {
                "api_base": sanitize_api_base(llm_base) if llm_base else None,
                "api_key": llm_key,
                "model": llm_model,
            },
            "tts": {
                "bin": cfg.env_tts_bin,
                "proxy": tts_proxy,
            },
        }

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            saved = self._read_raw()

            gem = patch.get("gemini")
            if isinstance(gem, dict):
                if "model" in gem and gem["model"] is not None:
                    saved["gemini_model"] = str(gem["model"]).strip()
                if "keys" in gem and gem["keys"] is not None:
                    keys = [str(k).strip() for k in gem["keys"] if str(k).strip()]
                    saved["gemini_keys"] = keys
                    saved["gemini_cleared"] = len(keys) == 0
                if "proxies" in gem and gem["proxies"] is not None:
                    saved["gemini_proxies"] = [str(p).strip() for p in gem["proxies"] if str(p).strip()]

            vid = patch.get("video")
            if isinstance(vid, dict):
                old_vid_base = str(saved.get("video_api_base") or self._config.env_video_api_base or "")
                old_vid_origin = url_origin(old_vid_base)
                # P0-R3-02: purge any legacy originless key when saving without explicit replacement
                if "api_key" not in vid and saved.get("video_api_key") and not str(saved.get("video_api_key_origin") or "").strip():
                    saved["video_api_key"] = None
                    saved["video_api_key_origin"] = None
                if "api_base" in vid and vid["api_base"] is not None:
                    new_vid_base = sanitize_api_base(str(vid["api_base"]))
                    saved["video_api_base"] = new_vid_base
                    if url_origin(new_vid_base) != old_vid_origin and "api_key" not in vid:
                        saved["video_api_key"] = None
                        saved["video_api_key_origin"] = None
                eff_vbase_now = str(saved.get("video_api_base") or self._config.env_video_api_base or "")
                if "api_key" in vid:
                    new_vkey = (str(vid["api_key"]).strip() or None) if vid["api_key"] is not None else None
                    saved["video_api_key"] = new_vkey
                    saved["video_api_key_origin"] = url_origin(eff_vbase_now) if new_vkey else None
                if "model" in vid and vid["model"] is not None:
                    saved["video_model"] = str(vid["model"]).strip()
                if "cooldown_sec" in vid and vid["cooldown_sec"] is not None:
                    saved["video_cooldown_sec"] = int(vid["cooldown_sec"])

            llm = patch.get("llm")
            if isinstance(llm, dict):
                eff_old_llm_base = saved.get("llm_api_base") if "llm_api_base" in saved else self._config.env_llm_api_base
                old_llm_origin = url_origin(eff_old_llm_base)
                if "api_key" not in llm and saved.get("llm_api_key") and not str(saved.get("llm_api_key_origin") or "").strip():
                    saved["llm_api_key"] = None
                    saved["llm_api_key_origin"] = None
                if "api_base" in llm:
                    if llm["api_base"] is None or not str(llm["api_base"]).strip():
                        saved["llm_api_base"] = None
                        saved["llm_api_key"] = None
                        saved["llm_api_key_origin"] = None
                    else:
                        new_llm_base = sanitize_api_base(str(llm["api_base"]))
                        saved["llm_api_base"] = new_llm_base
                        if url_origin(new_llm_base) != old_llm_origin and "api_key" not in llm:
                            saved["llm_api_key"] = None
                            saved["llm_api_key_origin"] = None
                eff_new_llm_base = saved.get("llm_api_base") if "llm_api_base" in saved else self._config.env_llm_api_base
                if "api_key" in llm and eff_new_llm_base is not None:
                    new_lkey = (str(llm["api_key"]).strip() or None) if llm["api_key"] is not None else None
                    saved["llm_api_key"] = new_lkey
                    saved["llm_api_key_origin"] = url_origin(str(eff_new_llm_base)) if new_lkey else None
                if "model" in llm and llm["model"] is not None:
                    saved["llm_model"] = str(llm["model"]).strip()

            tts = patch.get("tts")
            if isinstance(tts, dict) and "proxy" in tts:
                saved["tts_proxy"] = (str(tts["proxy"]).strip() or None) if tts["proxy"] is not None else None

            self._write_raw(saved)
        return self.get_effective()

    def clear_gemini(self) -> dict[str, Any]:
        with self._lock:
            saved = self._read_raw()
            saved["gemini_keys"] = []
            saved["gemini_cleared"] = True
            self._write_raw(saved)
        return self.get_effective()
