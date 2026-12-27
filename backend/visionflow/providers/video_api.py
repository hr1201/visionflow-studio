from __future__ import annotations

import base64
import json
import math
import os
import stat
import threading
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import requests

from visionflow.config import SecretsStore, sanitize_api_base, url_origin
from visionflow.errors import ApiError
from visionflow.providers.gemini import extract_json_object


class VideoProviderError(RuntimeError):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int = 503,
        retry_after_sec: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.retry_after_sec = retry_after_sec


class VideoSubmissionAmbiguousError(VideoProviderError):
    """Raised when a POST /v1/videos outcome is uncertain and MUST enter needs_reconciliation."""

    def __init__(self, message: str = "Upstream video submission outcome is ambiguous.") -> None:
        super().__init__("NEEDS_RECONCILIATION", message, status_code=503)


class VideoTaskExpiredError(VideoProviderError):
    """Raised when polling an existing remote task returns HTTP 404."""

    def __init__(self, message: str = "Upstream video task expired or was not found.") -> None:
        super().__init__("TASK_EXPIRED", message, status_code=404)


def _safe_progress(raw: Any) -> int:
    """P1-R4-03: Parse numeric progress safely without raising OverflowError on 1e309/inf/nan."""
    if raw is None or isinstance(raw, bool):
        return 0
    try:
        fv = float(raw)
        if not math.isfinite(fv):
            return 0
        return max(0, min(100, int(fv)))
    except (TypeError, ValueError, OverflowError):
        return 0


def _auth_headers(api_key: str | None) -> dict[str, str]:
    headers: dict[str, str] = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _sniff_attachment_mime(raw: bytes, default_mime: str) -> str:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    if len(raw) >= 12 and raw[4:8] == b"ftyp":
        return "video/mp4"
    return default_mime


class OpenAICompatVideoProvider:
    """Generic OpenAI-compatible Video, Image & Chat Completions provider with optional Muse2API pool detection."""

    def __init__(self, secrets: SecretsStore) -> None:
        self._secrets = secrets
        self._lock = threading.Lock()
        self._cooldown_until: float = 0.0
        self._last_video_state: str = "unknown"
        self._pool_supported: bool | None = None
        self._total_accounts: int | None = None
        self._available_accounts: int | None = None
        self._last_llm_state: str = "unknown"
        self._json_attachment_origins: set[str] = set()

    def resolve_video_endpoint(
        self,
        api_base_override: str | None = None,
        api_key_override: str | None = None,
        model_override: str | None = None,
    ) -> tuple[str, str | None, str, int]:
        eff = self._secrets.get_effective()["video"]
        stored_base = eff["api_base"]
        base = sanitize_api_base(api_base_override) if api_base_override is not None else stored_base
        # P0-01: NEVER send stored credential to a different override origin!
        if api_key_override is not None:
            key = api_key_override.strip() or None
        elif api_base_override is not None and url_origin(base) != url_origin(stored_base):
            key = None
        else:
            key = eff["api_key"]
        model = (model_override or eff["model"] or "muse-video-2.0").strip()
        cooldown_sec = int(eff.get("cooldown_sec") or 60)
        return base, key, model, cooldown_sec

    def _headers_for_url(self, target_url: str, approved_base: str, api_key: str | None) -> dict[str, str]:
        """P0-01: Send provider Authorization header ONLY when target_url matches approved_base origin."""
        if api_key and url_origin(target_url) == url_origin(approved_base):
            return _auth_headers(api_key)
        return {"Accept": "application/json"}

    def resolve_llm_endpoint(self) -> tuple[str, str | None, str]:
        """Resolve LLM endpoint with strict credential isolation when an independent base is configured."""
        eff = self._secrets.get_effective()
        llm = eff["llm"]
        video = eff["video"]
        if llm["api_base"] is not None:
            # Independent LLM base NEVER inherits video_api_key implicitly.
            return llm["api_base"], llm["api_key"], llm["model"]
        return video["api_base"], video["api_key"], llm["model"]

    def record_rate_limit(self, retry_after_sec: int | None = None) -> int:
        eff_cd = int(self._secrets.get_effective()["video"].get("cooldown_sec") or 60)
        sec = max(1, min(3600, int(retry_after_sec or eff_cd)))
        with self._lock:
            self._cooldown_until = max(self._cooldown_until, time.monotonic() + sec)
        return sec

    def cooldown_remaining_sec(self) -> int:
        with self._lock:
            rem = self._cooldown_until - time.monotonic()
        return max(0, int(math.ceil(rem))) if rem > 0 else 0

    def reset_probe_state(self) -> None:
        with self._lock:
            self._last_video_state = "unknown"
            self._pool_supported = None
            self._total_accounts = None
            self._available_accounts = None
            self._last_llm_state = "unknown"
            self._json_attachment_origins.clear()

    def _probe_accounts_pool(self, base: str, key: str | None, timeout: int = 10) -> tuple[bool, int | None, int | None]:
        """Optionally probe Muse2API /admin/accounts; 404/405/501 simply marks pool_supported=False."""
        try:
            resp = requests.get(f"{base}/admin/accounts", headers=_auth_headers(key), timeout=timeout)
        except requests.RequestException:
            return False, None, None

        if resp.status_code != 200:
            return False, None, None
        try:
            data = resp.json()
        except Exception:
            return False, None, None

        accounts: list[Any] | None = None
        if isinstance(data, list):
            accounts = data
        elif isinstance(data, dict):
            if isinstance(data.get("accounts"), list):
                accounts = data["accounts"]
            elif isinstance(data.get("data"), list):
                accounts = data["data"]
        if accounts is None:
            return False, None, None

        total = len(accounts)
        available = 0
        now_ts = time.time()
        for acc in accounts:
            if not isinstance(acc, dict):
                continue
            if acc.get("disabled") or acc.get("enabled") is False:
                continue
            status = str(acc.get("status") or "active").lower()
            if status in ("disabled", "invalid", "expired", "banned", "cooldown", "exhausted", "error"):
                continue
            cd_until = acc.get("cooldown_until") or acc.get("video_cooldown_until") or 0
            try:
                if float(cd_until) > now_ts:
                    continue
            except (TypeError, ValueError):
                pass
            available += 1
        return True, total, available

    def probe_status(self, *, network: bool = False) -> dict[str, Any]:
        base, key, _model, _cd = self.resolve_video_endpoint()
        if not base:
            return {
                "status": "unconfigured",
                "pool_supported": None,
                "total_accounts": None,
                "available_accounts": None,
                "cooldown_remaining_sec": 0,
            }

        if network:
            try:
                resp = requests.get(f"{base}/v1/models", headers=_auth_headers(key), timeout=10)
                if resp.status_code == 200:
                    pool_ok, total, avail = self._probe_accounts_pool(base, key, timeout=8)
                    with self._lock:
                        self._pool_supported = pool_ok
                        self._total_accounts = total
                        self._available_accounts = avail
                        if pool_ok and total is not None and total > 0 and (avail or 0) == 0:
                            self._last_video_state = "cooldown"
                        else:
                            self._last_video_state = "ready"
                elif resp.status_code in (429, 503):
                    self.record_rate_limit()
                    with self._lock:
                        self._last_video_state = "cooldown"
                else:
                    with self._lock:
                        self._last_video_state = "unavailable"
            except requests.RequestException:
                with self._lock:
                    self._last_video_state = "unavailable"

        rem = self.cooldown_remaining_sec()
        with self._lock:
            state = self._last_video_state
            pool_supported = self._pool_supported
            total_acc = self._total_accounts
            avail_acc = self._available_accounts

        if rem > 0:
            state = "cooldown"
        return {
            "status": state,
            "pool_supported": pool_supported,
            "total_accounts": total_acc,
            "available_accounts": avail_acc,
            "cooldown_remaining_sec": rem,
        }

    def llm_status(self) -> dict[str, Any]:
        eff = self._secrets.get_effective()
        uses_video = eff["llm"]["api_base"] is None
        base, _key, _model = self.resolve_llm_endpoint()
        if not base:
            status = "unconfigured"
        else:
            with self._lock:
                status = self._last_llm_state
                if status == "unknown" and uses_video and self._last_video_state in ("ready", "degraded", "unavailable"):
                    status = self._last_video_state
        return {
            "status": status,
            "uses_video_credentials": uses_video,
        }

    def test_connection(
        self,
        *,
        api_base_override: str | None = None,
        api_key_override: str | None = None,
        model_override: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Test Video provider via GET /v1/models (+ optional /admin/accounts). Performs ZERO video POSTs."""
        is_override = any(v is not None for v in (api_base_override, api_key_override, model_override))
        try:
            base, key, _model, _cd = self.resolve_video_endpoint(
                api_base_override=api_base_override,
                api_key_override=api_key_override,
                model_override=model_override,
            )
        except ValueError as exc:
            raise ApiError(422, "INVALID_SETTINGS", str(exc)) from exc

        if not base:
            raise ApiError(503, "PROVIDER_UNCONFIGURED", "Video API base URL is not configured.")

        t0 = time.monotonic()
        try:
            resp = requests.get(f"{base}/v1/models", headers=_auth_headers(key), timeout=15)
        except requests.Timeout as exc:
            raise ApiError(504, "PROVIDER_TIMEOUT", "Video provider health check timed out.") from exc
        except requests.RequestException as exc:
            if not is_override:
                with self._lock:
                    self._last_video_state = "unavailable"
            raise ApiError(503, "PROVIDER_UNAVAILABLE", "Unable to reach Video provider.") from exc

        latency_ms = max(1, int((time.monotonic() - t0) * 1000))
        if resp.status_code in (429, 503):
            rem = self.record_rate_limit() if not is_override else 60
            raise ApiError(
                503,
                "PROVIDER_RATE_LIMITED",
                "Video provider is currently rate-limited.",
                {"retry_after_sec": rem},
            )
        if resp.status_code != 200:
            if not is_override:
                with self._lock:
                    self._last_video_state = "unavailable"
            raise ApiError(
                503,
                "PROVIDER_UNAVAILABLE",
                f"Video provider rejected model listing with HTTP {resp.status_code}.",
            )

        pool_ok, total, avail = self._probe_accounts_pool(base, key, timeout=8)
        if not is_override:
            with self._lock:
                self._pool_supported = pool_ok
                self._total_accounts = total
                self._available_accounts = avail
                self._last_video_state = "ready"
            return latency_ms, self.probe_status(network=False)

        rem = self.cooldown_remaining_sec()
        return latency_ms, {
            "status": "cooldown" if rem > 0 else "ready",
            "pool_supported": pool_ok,
            "total_accounts": total,
            "available_accounts": avail,
            "cooldown_remaining_sec": rem,
        }

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0.4,
        max_tokens: int = 4096,
        timeout: int = 90,
    ) -> tuple[dict[str, Any], str]:
        base, key, default_model = self.resolve_llm_endpoint()
        if not base:
            raise VideoProviderError("PROVIDER_UNCONFIGURED", "OpenAI-compatible LLM endpoint is not configured.")
        use_model = (model or default_model or "muse-spark").strip()
        payload = {
            "model": use_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        try:
            resp = requests.post(
                f"{base}/v1/chat/completions",
                headers={**_auth_headers(key), "Content-Type": "application/json"},
                json=payload,
                timeout=timeout,
            )
        except requests.Timeout as exc:
            raise VideoProviderError("PROVIDER_TIMEOUT", "LLM request timed out.", status_code=504) from exc
        except requests.RequestException as exc:
            with self._lock:
                self._last_llm_state = "unavailable"
            raise VideoProviderError("PROVIDER_UNAVAILABLE", "Unable to reach LLM endpoint.", status_code=503) from exc

        if resp.status_code in (429, 503):
            raise VideoProviderError("PROVIDER_RATE_LIMITED", "LLM endpoint rate limited.", status_code=503, retry_after_sec=30)
        if resp.status_code != 200:
            with self._lock:
                self._last_llm_state = "unavailable"
            raise VideoProviderError("PROVIDER_UNAVAILABLE", f"LLM endpoint returned HTTP {resp.status_code}.", status_code=503)

        try:
            data = resp.json()
            choices = data.get("choices") or []
            content = choices[0]["message"]["content"] if choices else ""
            parsed = extract_json_object(str(content))
        except Exception as exc:
            raise VideoProviderError("PROVIDER_UNAVAILABLE", f"LLM returned invalid JSON: {exc}", status_code=503) from exc

        with self._lock:
            self._last_llm_state = "ready"
        return parsed, use_model

    def generate_image(
        self,
        prompt: str,
        *,
        size: str = "1280x720",
        model: str = "muse-image-2.0",
        timeout: int = 180,
    ) -> bytes:
        base, key, _vid_model, _cd = self.resolve_video_endpoint()
        if not base:
            raise VideoProviderError("PROVIDER_UNCONFIGURED", "Video/Image API base URL is not configured.")
        try:
            resp = requests.post(
                f"{base}/v1/images/generations",
                headers={**_auth_headers(key), "Content-Type": "application/json"},
                json={"model": model, "prompt": prompt, "size": size, "response_format": "b64_json"},
                timeout=timeout,
            )
        except requests.Timeout as exc:
            raise VideoProviderError("PROVIDER_TIMEOUT", "Image generation timed out.", status_code=504) from exc
        except requests.RequestException as exc:
            raise VideoProviderError("IMAGE_GENERATION_FAILED", "Image generation request failed.", status_code=503) from exc

        if resp.status_code != 200:
            raise VideoProviderError("IMAGE_GENERATION_FAILED", f"Image generation returned HTTP {resp.status_code}.", status_code=503)

        try:
            data = resp.json()
            item = (data.get("data") or [])[0]
            if item.get("b64_json"):
                import base64
                return base64.b64decode(item["b64_json"])
            if item.get("url"):
                img_url = str(item["url"])
                if not img_url.startswith(("http://", "https://")):
                    img_url = urljoin(base + "/", img_url.lstrip("/"))
                # P0-01: never forward provider Authorization to unrelated origin or cross-origin redirects!
                img_headers = self._headers_for_url(img_url, base, key)
                img_resp = requests.get(img_url, headers=img_headers, timeout=60, allow_redirects=False)
                if img_resp.status_code in (301, 302, 303, 307, 308) and img_resp.headers.get("location"):
                    redir = urljoin(img_url, img_resp.headers["location"])
                    img_resp = requests.get(redir, headers=self._headers_for_url(redir, base, key), timeout=60, allow_redirects=False)
                if img_resp.status_code == 200 and img_resp.content:
                    return img_resp.content
        except Exception as exc:
            raise VideoProviderError("IMAGE_GENERATION_FAILED", f"Malformed image payload: {exc}", status_code=503) from exc
        raise VideoProviderError("IMAGE_GENERATION_FAILED", "Image provider returned empty output.", status_code=503)

    def submit_video(
        self,
        *,
        prompt: str,
        seconds: int,
        size: str,
        model: str | None = None,
        input_reference: Path | None = None,
        reference_images: list[Path] | None = None,
        reference_videos: list[Path] | None = None,
        timeout: int = 120,
    ) -> dict[str, Any]:
        """Submit exactly one POST /v1/videos request.

        Ambiguous outcomes (network failure/timeout, HTTP 5xx, missing task id) raise
        VideoSubmissionAmbiguousError so callers mark needs_reconciliation without retrying.
        """
        base, key, default_model, _cd = self.resolve_video_endpoint()
        if not base:
            raise VideoProviderError("PROVIDER_UNCONFIGURED", "Video API base URL is not configured.")
        use_model = (model or default_model or "muse-video-2.0").strip()

        files_to_close: list[Any] = []
        opened_attachments: list[tuple[str, Path, Any, str]] = []
        multipart_files: list[tuple[str, tuple[str, Any, str]]] = []
        form_data: dict[str, str] = {
            "model": use_model,
            "prompt": prompt,
            "seconds": str(int(seconds)),
            "size": size,
        }

        try:
            # P1-R10-04: Strictly open and validate EVERY required multipart attachment BEFORE issuing any POST!
            # Never silently omit a missing/vanished file (which would shift @Image2 to @Image1!).
            def _open_required(path: Path | None, field: str, mime: str) -> None:
                if path is None or not isinstance(path, Path) or not path.is_file():
                    raise VideoProviderError("CHECKPOINT_INVALID", f"Required {field} attachment is missing on disk.")
                try:
                    fh = path.open("rb")
                    files_to_close.append(fh)
                    st_file = os.fstat(fh.fileno())
                    if not stat.S_ISREG(st_file.st_mode) or st_file.st_size <= 0:
                        raise VideoProviderError("CHECKPOINT_INVALID", f"Required {field} attachment is empty or not a regular file.")
                except VideoProviderError:
                    raise
                except OSError as exc:
                    raise VideoProviderError("CHECKPOINT_INVALID", f"Required {field} attachment could not be opened.") from exc
                opened_attachments.append((field, path, fh, mime))
                multipart_files.append((field, (path.name, fh, mime)))

            if input_reference is not None:
                _open_required(input_reference, "input_reference", "image/jpeg")
            for img in (reference_images or []):
                _open_required(img, "reference_images", "image/jpeg")
            for vid in (reference_videos or []):
                _open_required(vid, "reference_videos", "video/mp4")

            def _build_json_attachment_payload() -> dict[str, Any]:
                body: dict[str, Any] = {
                    "model": use_model,
                    "prompt": prompt,
                    "seconds": int(seconds),
                    "size": size,
                }
                imgs_b64: list[str] = []
                vids_b64: list[str] = []
                for field, _p, fh, default_mime in opened_attachments:
                    fh.seek(0)
                    raw = fh.read()
                    if not raw:
                        raise VideoProviderError("CHECKPOINT_INVALID", f"Required {field} attachment is empty.")
                    mime = _sniff_attachment_mime(raw, default_mime)
                    data_url = f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"
                    if field == "reference_videos":
                        vids_b64.append(data_url)
                    else:
                        imgs_b64.append(data_url)
                if imgs_b64:
                    body["images"] = imgs_b64
                if vids_b64:
                    body["videos"] = vids_b64
                    body["video_mode"] = "extend"
                return body

            headers = _auth_headers(key)
            base_origin = url_origin(base)
            # P0-03: forbid automatic 307/308 redirects so a claimed dispatch issues AT MOST ONE billable POST!
            if opened_attachments:
                with self._lock:
                    prefer_json = (self._pool_supported is True) or (base_origin in self._json_attachment_origins)
                if prefer_json:
                    resp = requests.post(
                        f"{base}/v1/videos",
                        headers={**headers, "Content-Type": "application/json"},
                        json=_build_json_attachment_payload(),
                        timeout=timeout,
                        allow_redirects=False,
                    )
                else:
                    resp = requests.post(
                        f"{base}/v1/videos",
                        headers=headers,
                        data=form_data,
                        files=multipart_files,
                        timeout=timeout,
                        allow_redirects=False,
                    )
                    # HTTP 415/422 is a definite request-schema rejection (e.g. FastAPI JSON-only VideoRequest
                    # rejecting multipart before handler execution; zero task created). Retry once as JSON data URLs.
                    if int(getattr(resp, "status_code", 0) or 0) in (415, 422):
                        resp = requests.post(
                            f"{base}/v1/videos",
                            headers={**headers, "Content-Type": "application/json"},
                            json=_build_json_attachment_payload(),
                            timeout=timeout,
                            allow_redirects=False,
                        )
                        if int(getattr(resp, "status_code", 0) or 0) in (200, 201, 202):
                            with self._lock:
                                self._json_attachment_origins.add(base_origin)
            else:
                resp = requests.post(
                    f"{base}/v1/videos",
                    headers={**headers, "Content-Type": "application/json"},
                    json={
                        "model": use_model,
                        "prompt": prompt,
                        "seconds": int(seconds),
                        "size": size,
                    },
                    timeout=timeout,
                    allow_redirects=False,
                )
        except (requests.Timeout, requests.RequestException) as exc:
            raise VideoSubmissionAmbiguousError("Video submission network outcome was uncertain.") from exc
        finally:
            for fh in files_to_close:
                try:
                    fh.close()
                except Exception:
                    pass

        status_code = int(getattr(resp, "status_code", 0) or 0)
        if 300 <= status_code < 400:
            raise VideoSubmissionAmbiguousError("Video submission returned an unexpected redirect; reconciliation required.")
        if status_code == 429:
            rem = self.record_rate_limit()
            raise VideoProviderError("PROVIDER_RATE_LIMITED", "Video provider rate limited.", status_code=503, retry_after_sec=rem)
        if status_code == 503:
            self.record_rate_limit()
            raise VideoSubmissionAmbiguousError("Video submission returned HTTP 503; reconciliation required.")
        if status_code >= 500:
            raise VideoSubmissionAmbiguousError(f"Video submission returned HTTP {status_code}; reconciliation required.")
        # P0-R2-04: ANY 2xx success status (including 204 No Content!) lacking a task receipt is ambiguous -> reconcile!
        if 200 <= status_code < 300:
            if status_code not in (200, 201, 202):
                raise VideoSubmissionAmbiguousError(
                    f"Video submission returned HTTP {status_code} without a task receipt; reconciliation required."
                )
        else:
            raise VideoProviderError("VIDEO_SUBMISSION_FAILED", f"Video submission rejected with HTTP {status_code}.", status_code=503)

        try:
            payload = resp.json()
        except Exception as exc:
            raise VideoSubmissionAmbiguousError("Video submission returned non-JSON response.") from exc

        # P1-R3-02: Strictly validate 2xx receipt types so malformed JSON (list/null/non-string id/bad progress)
        # ALWAYS raises VideoSubmissionAmbiguousError instead of AttributeError/ValueError!
        if not isinstance(payload, dict):
            raise VideoSubmissionAmbiguousError("Video submission returned non-object JSON receipt.")
        raw_tid = payload.get("id") if payload.get("id") is not None else payload.get("task_id")
        if not isinstance(raw_tid, str) or not raw_tid.strip():
            raise VideoSubmissionAmbiguousError("Video submission succeeded without returning a valid string task ID.")
        task_id = raw_tid.strip()
        raw_status = payload.get("status")
        status_str = raw_status.strip().lower() if isinstance(raw_status, str) and raw_status.strip() else "queued"
        progress_val = _safe_progress(payload.get("progress"))
        raw_vurl = payload.get("video_url") if isinstance(payload.get("video_url"), str) else payload.get("url")
        video_url = raw_vurl.strip() if isinstance(raw_vurl, str) and raw_vurl.strip() else None

        return {
            "id": task_id,
            "status": status_str,
            "progress": progress_val,
            "video_url": video_url,
        }

    def poll_video(self, task_id: str, *, timeout: int = 30) -> dict[str, Any]:
        base, key, _model, _cd = self.resolve_video_endpoint()
        if not base:
            raise VideoProviderError("PROVIDER_UNCONFIGURED", "Video API base URL is not configured.")
        try:
            resp = requests.get(f"{base}/v1/videos/{task_id}", headers=_auth_headers(key), timeout=timeout)
        except requests.Timeout as exc:
            raise VideoProviderError("PROVIDER_TIMEOUT", "Polling video task timed out.", status_code=504) from exc
        except requests.RequestException as exc:
            raise VideoProviderError("PROVIDER_UNAVAILABLE", "Polling video task failed.", status_code=503) from exc

        if resp.status_code == 404:
            raise VideoTaskExpiredError("Upstream video task returned 404.")
        if resp.status_code in (429, 503):
            rem = self.record_rate_limit()
            raise VideoProviderError("PROVIDER_RATE_LIMITED", "Polling rate limited.", status_code=503, retry_after_sec=rem)
        if resp.status_code != 200:
            raise VideoProviderError("PROVIDER_UNAVAILABLE", f"Polling returned HTTP {resp.status_code}.", status_code=503)

        try:
            data = resp.json()
        except Exception as exc:
            raise VideoProviderError("PROVIDER_UNAVAILABLE", "Polling returned invalid JSON.", status_code=503) from exc

        if not isinstance(data, dict):
            raise VideoProviderError("PROVIDER_UNAVAILABLE", "Polling returned non-object JSON.", status_code=503)

        raw_vurl = data.get("video_url") if isinstance(data.get("video_url"), str) else data.get("url")
        return {
            "id": str(data.get("id") or task_id),
            "status": str(data.get("status") or "processing").lower(),
            "progress": _safe_progress(data.get("progress")),
            "video_url": raw_vurl.strip() if isinstance(raw_vurl, str) and raw_vurl.strip() else None,
            # P1-05: sanitize upstream error string; never leak raw upstream bodies/URLs/credentials
            "error": "Upstream video task failed." if data.get("error") else "",
        }

    def download_video(self, task_id: str, dest_path: Path, *, video_url: str | None = None, timeout: int = 240) -> Path:
        base, key, _model, _cd = self.resolve_video_endpoint()
        if not base:
            raise VideoProviderError("PROVIDER_UNCONFIGURED", "Video API base URL is not configured.")
        content_url = f"{base}/v1/videos/{task_id}/content"
        candidates: list[str] = []
        if video_url:
            if video_url.startswith(("http://", "https://")):
                primary = video_url
            else:
                primary = urljoin(base + "/", video_url.lstrip("/"))
            candidates.append(primary)
            if url_origin(primary) != url_origin(base) and content_url not in candidates:
                candidates.append(content_url)
        else:
            candidates.append(content_url)

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        last_exc: Exception | None = None
        for idx_c, url in enumerate(candidates):
            has_fallback = idx_c + 1 < len(candidates)
            tmp_path = dest_path.parent / f".{dest_path.name}.{uuid.uuid4().hex[:6]}.part"
            try:
                # P0-01: confine provider Authorization strictly to approved_base origin even across redirects!
                req_url = url
                for _hop in range(3):
                    hdrs = self._headers_for_url(req_url, base, key)
                    resp = requests.get(req_url, headers=hdrs, stream=True, timeout=timeout, allow_redirects=False)
                    if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):
                        redir = urljoin(req_url, resp.headers["location"])
                        resp.close()
                        req_url = redir
                        continue
                    break
                with resp:
                    if resp.status_code == 404:
                        raise VideoTaskExpiredError("Upstream video media returned 404.")
                    if resp.status_code != 200:
                        if has_fallback and resp.status_code in (403, 500, 502, 503, 504):
                            last_exc = VideoProviderError("VIDEO_DOWNLOAD_FAILED", f"Video download returned HTTP {resp.status_code}.")
                            tmp_path.unlink(missing_ok=True)
                            continue
                        raise VideoProviderError("VIDEO_DOWNLOAD_FAILED", f"Video download returned HTTP {resp.status_code}.")
                    total_written = 0
                    with tmp_path.open("wb") as fh:
                        for chunk in resp.iter_content(chunk_size=131072):
                            if chunk:
                                fh.write(chunk)
                                total_written += len(chunk)
                    if total_written <= 0:
                        raise VideoProviderError("VIDEO_DOWNLOAD_FAILED", "Downloaded video was empty.")
                os.replace(tmp_path, dest_path)
                return dest_path
            except VideoTaskExpiredError:
                tmp_path.unlink(missing_ok=True)
                raise
            except VideoProviderError:
                tmp_path.unlink(missing_ok=True)
                raise
            except requests.Timeout as exc:
                tmp_path.unlink(missing_ok=True)
                if has_fallback:
                    last_exc = VideoProviderError("PROVIDER_TIMEOUT", "Video download timed out.", status_code=504)
                    continue
                raise VideoProviderError("PROVIDER_TIMEOUT", "Video download timed out.", status_code=504) from exc
            except requests.RequestException as exc:
                tmp_path.unlink(missing_ok=True)
                if has_fallback:
                    last_exc = VideoProviderError("VIDEO_DOWNLOAD_FAILED", "Video download failed.")
                    continue
                raise VideoProviderError("VIDEO_DOWNLOAD_FAILED", "Video download failed.") from exc
        if isinstance(last_exc, VideoProviderError):
            raise last_exc
        raise VideoProviderError("VIDEO_DOWNLOAD_FAILED", "Video download failed.")
