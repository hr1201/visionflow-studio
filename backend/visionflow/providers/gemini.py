from __future__ import annotations

import base64
import json
import re
import threading
import time
from pathlib import Path
from typing import Any

import requests

from visionflow.config import SecretsStore
from visionflow.errors import ApiError

DEFAULT_GEMINI_MODEL_CASCADE = [
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
]

GEMINI_API_ORIGIN = "https://generativelanguage.googleapis.com"


def _strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from model text, tolerating fenced blocks or light wrapper prose."""
    cleaned = _strip_code_fences(raw_text)
    if not cleaned:
        raise ValueError("empty response text")
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    if start < 0:
        raise ValueError("no JSON object found in model output")
    depth = 0
    in_str = False
    escape = False
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = cleaned[start : idx + 1]
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return parsed
                break
    raise ValueError("failed to extract valid JSON object")


def extract_non_thought_text(payload: dict[str, Any]) -> str:
    """Extract text parts from a Gemini response while strictly skipping thought parts."""
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return ""
    content = candidates[0].get("content") if isinstance(candidates[0], dict) else None
    parts = content.get("parts") if isinstance(content, dict) else None
    if not isinstance(parts, list):
        return ""
    texts: list[str] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if part.get("thought") is True:
            continue
        text = part.get("text")
        if isinstance(text, str) and text.strip():
            texts.append(text)
    return "\n".join(texts).strip()


def _make_proxies(proxy_url: str | None) -> dict[str, str] | None:
    if not proxy_url:
        return None
    return {"http": proxy_url, "https": proxy_url}


class GeminiError(RuntimeError):
    def __init__(self, code: str, message: str, *, status_code: int = 503, retry_after_sec: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.retry_after_sec = retry_after_sec


class GeminiClient:
    """Multi-key, multi-model Gemini REST client with thought-part filtering."""

    def __init__(self, secrets: SecretsStore) -> None:
        self._secrets = secrets
        self._lock = threading.Lock()
        self._last_status: str = "unknown"
        self._available_keys: int | None = None

    def _effective_keys_and_model(
        self,
        requested_model: str | None = None,
        keys_override: list[str] | None = None,
    ) -> tuple[list[str], list[str], list[str | None]]:
        eff = self._secrets.get_effective()["gemini"]
        keys = list(keys_override) if keys_override is not None else list(eff["keys"])
        primary_model = (requested_model or eff["model"] or DEFAULT_GEMINI_MODEL_CASCADE[0]).strip()
        models: list[str] = [primary_model]
        for m in DEFAULT_GEMINI_MODEL_CASCADE:
            if m not in models:
                models.append(m)
        proxies_raw: list[str] = list(eff.get("proxies") or [])
        proxy_attempts: list[str | None] = proxies_raw if proxies_raw else [None]
        return keys, models, proxy_attempts

    def get_status(self) -> dict[str, Any]:
        keys = self._secrets.get_effective()["gemini"]["keys"]
        key_count = len(keys)
        with self._lock:
            if key_count == 0:
                return {"status": "unconfigured", "key_count": 0, "available_keys": 0}
            status = self._last_status
            avail = self._available_keys
        if status == "unconfigured":
            status = "unknown"
        return {
            "status": status,
            "key_count": key_count,
            "available_keys": min(avail, key_count) if avail is not None else None,
        }

    def reset_probe_state(self) -> None:
        with self._lock:
            self._last_status = "unknown"
            self._available_keys = None

    def call_text(
        self,
        contents: list[dict[str, Any]],
        *,
        requested_model: str | None = None,
        system_instruction: str | None = None,
        response_mime_type: str | None = None,
        temperature: float = 0.4,
        max_output_tokens: int = 4096,
        keys_override: list[str] | None = None,
        timeout: int = 90,
    ) -> tuple[str, str]:
        keys, models, proxy_attempts = self._effective_keys_and_model(requested_model, keys_override)
        if not keys:
            raise GeminiError("PROVIDER_UNCONFIGURED", "No Gemini API keys configured.", status_code=503)

        body: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_output_tokens,
            },
        }
        if response_mime_type:
            body["generationConfig"]["responseMimeType"] = response_mime_type
        if system_instruction:
            body["systemInstruction"] = {"parts": [{"text": system_instruction}]}

        last_err: GeminiError | None = None
        saw_rate_limit = False
        saw_timeout = False
        working_keys = 0
        is_override = keys_override is not None

        for model in models:
            for key in keys:
                for proxy_url in proxy_attempts:
                    # P2-09: send Gemini API key via x-goog-api-key header, never in URL query string
                    url = f"{GEMINI_API_ORIGIN}/v1beta/models/{model}:generateContent"
                    kwargs: dict[str, Any] = {
                        "json": body,
                        "timeout": timeout,
                        "headers": {"Content-Type": "application/json", "x-goog-api-key": key},
                    }
                    proxies = _make_proxies(proxy_url)
                    if proxies is not None:
                        kwargs["proxies"] = proxies
                    try:
                        resp = requests.post(url, **kwargs)
                    except requests.Timeout:
                        saw_timeout = True
                        last_err = GeminiError("PROVIDER_TIMEOUT", "Gemini request timed out.", status_code=504)
                        continue
                    except requests.RequestException:
                        last_err = GeminiError("PROVIDER_UNAVAILABLE", "Unable to reach Gemini API.", status_code=503)
                        continue

                    status_code = int(getattr(resp, "status_code", 0) or 0)
                    if status_code == 200:
                        try:
                            payload = resp.json()
                        except Exception:
                            last_err = GeminiError("PROVIDER_UNAVAILABLE", "Gemini returned malformed JSON.", status_code=503)
                            continue
                        text = extract_non_thought_text(payload)
                        if text:
                            working_keys += 1
                            if not is_override:
                                with self._lock:
                                    self._last_status = "ready" if working_keys == len(keys) or len(keys) == 1 else "degraded"
                                    self._available_keys = max(working_keys, self._available_keys or 0)
                            return text, model
                        last_err = GeminiError("PROVIDER_UNAVAILABLE", "Gemini returned an empty response.", status_code=503)
                        break  # Try next key/model rather than another proxy

                    if status_code == 429:
                        saw_rate_limit = True
                        last_err = GeminiError(
                            "PROVIDER_RATE_LIMITED",
                            "Gemini rate limit exceeded.",
                            status_code=503,
                            retry_after_sec=60,
                        )
                        break  # Key exhausted; try next key

                    if status_code in (401, 403):
                        last_err = GeminiError("PROVIDER_UNAVAILABLE", "Gemini API key was rejected.", status_code=503)
                        break  # Key invalid; try next key

                    if status_code == 404:
                        last_err = GeminiError("PROVIDER_UNAVAILABLE", f"Gemini model {model} unavailable.", status_code=503)
                        break

                    last_err = GeminiError(
                        "PROVIDER_UNAVAILABLE",
                        f"Gemini API returned HTTP {status_code}.",
                        status_code=503,
                    )
                    if status_code < 500:
                        break

        if not is_override:
            with self._lock:
                self._last_status = "cooldown" if saw_rate_limit else "unavailable"
                self._available_keys = 0

        if last_err is not None:
            raise last_err
        if saw_timeout:
            raise GeminiError("PROVIDER_TIMEOUT", "Gemini request timed out.", status_code=504)
        raise GeminiError("PROVIDER_UNAVAILABLE", "All Gemini keys and models failed.", status_code=503)

    def call_json(
        self,
        contents: list[dict[str, Any]],
        *,
        requested_model: str | None = None,
        system_instruction: str | None = None,
        temperature: float = 0.35,
        max_output_tokens: int = 4096,
        keys_override: list[str] | None = None,
        timeout: int = 90,
    ) -> tuple[dict[str, Any], str]:
        text, used_model = self.call_text(
            contents,
            requested_model=requested_model,
            system_instruction=system_instruction,
            response_mime_type="application/json",
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            keys_override=keys_override,
            timeout=timeout,
        )
        try:
            parsed = extract_json_object(text)
        except ValueError as exc:
            raise GeminiError("PROVIDER_UNAVAILABLE", f"Gemini output was not valid JSON: {exc}", status_code=503) from exc
        return parsed, used_model

    def analyze_video_json(
        self,
        video_path: Path,
        prompt: str,
        *,
        requested_model: str | None = None,
        timeout: int = 180,
    ) -> tuple[dict[str, Any], str]:
        """Analyze a video file with Gemini (inline base64 for small clips, Files API for large)."""
        size_bytes = video_path.stat().st_size
        if size_bytes <= 15 * 1024 * 1024:
            b64 = base64.b64encode(video_path.read_bytes()).decode("ascii")
            contents = [
                {
                    "role": "user",
                    "parts": [
                        {"inlineData": {"mimeType": "video/mp4", "data": b64}},
                        {"text": prompt},
                    ],
                }
            ]
            return self.call_json(contents, requested_model=requested_model, timeout=timeout)

        keys, models, proxy_attempts = self._effective_keys_and_model(requested_model)
        if not keys:
            raise GeminiError("PROVIDER_UNCONFIGURED", "No Gemini API keys configured.", status_code=503)

        proxy = _make_proxies(proxy_attempts[0])
        last_err: GeminiError | None = None
        for key in keys:
            file_uri: str | None = None
            file_name: str | None = None
            try:
                upload_url = f"{GEMINI_API_ORIGIN}/upload/v1beta/files?uploadType=media"
                with video_path.open("rb") as fh:
                    up_kwargs: dict[str, Any] = {
                        "data": fh,
                        "headers": {
                            "Content-Type": "video/mp4",
                            "X-Goog-Upload-Protocol": "raw",
                            "x-goog-api-key": key,
                        },
                        "timeout": timeout,
                    }
                    if proxy is not None:
                        up_kwargs["proxies"] = proxy
                    up_resp = requests.post(upload_url, **up_kwargs)
                if up_resp.status_code != 200:
                    last_err = GeminiError("PROVIDER_UNAVAILABLE", f"Gemini file upload returned HTTP {up_resp.status_code}.")
                    continue
                finfo = (up_resp.json() or {}).get("file") or {}
                file_uri = finfo.get("uri")
                file_name = finfo.get("name")
                if not file_uri:
                    last_err = GeminiError("PROVIDER_UNAVAILABLE", "Gemini file upload did not return a URI.")
                    continue

                # Wait briefly for ACTIVE processing state
                state = str(finfo.get("state") or "ACTIVE")
                deadline = time.monotonic() + min(120, timeout)
                while state == "PROCESSING" and time.monotonic() < deadline and file_name:
                    time.sleep(2.0)
                    poll_kwargs: dict[str, Any] = {"timeout": 30, "headers": {"x-goog-api-key": key}}
                    if proxy is not None:
                        poll_kwargs["proxies"] = proxy
                    pr = requests.get(f"{GEMINI_API_ORIGIN}/v1beta/{file_name}", **poll_kwargs)
                    if pr.status_code == 200:
                        state = str((pr.json() or {}).get("state") or "ACTIVE")
                    else:
                        break
                if state != "ACTIVE":
                    last_err = GeminiError("PROVIDER_UNAVAILABLE", "Uploaded video did not become active in Gemini.")
                    continue

                contents = [
                    {
                        "role": "user",
                        "parts": [
                            {"fileData": {"mimeType": "video/mp4", "fileUri": file_uri}},
                            {"text": prompt},
                        ],
                    }
                ]
                return self.call_json(
                    contents,
                    requested_model=models[0],
                    keys_override=[key],
                    timeout=timeout,
                )
            except GeminiError as exc:
                last_err = exc
            except requests.Timeout:
                last_err = GeminiError("PROVIDER_TIMEOUT", "Gemini video upload timed out.", status_code=504)
            except requests.RequestException:
                last_err = GeminiError("PROVIDER_UNAVAILABLE", "Unable to upload video to Gemini.", status_code=503)
            finally:
                if file_name:
                    try:
                        del_kwargs: dict[str, Any] = {"timeout": 15, "headers": {"x-goog-api-key": key}}
                        if proxy is not None:
                            del_kwargs["proxies"] = proxy
                        requests.delete(f"{GEMINI_API_ORIGIN}/v1beta/{file_name}", **del_kwargs)
                    except Exception:
                        pass

        raise last_err or GeminiError("PROVIDER_UNAVAILABLE", "Gemini video analysis failed.")

    def test_connection(
        self,
        *,
        model_override: str | None = None,
        keys_override: list[str] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        t0 = time.monotonic()
        keys, models, _ = self._effective_keys_and_model(model_override, keys_override)
        if not keys:
            raise ApiError(503, "PROVIDER_UNCONFIGURED", "Gemini API keys are not configured.")

        try:
            self.call_json(
                contents=[{"role": "user", "parts": [{"text": 'Return JSON {"ok": true}'}]}],
                requested_model=models[0],
                keys_override=keys_override,
                max_output_tokens=64,
                timeout=30,
            )
        except GeminiError as exc:
            details: dict[str, Any] = {}
            if exc.code == "PROVIDER_RATE_LIMITED" and exc.retry_after_sec:
                details["retry_after_sec"] = exc.retry_after_sec
            raise ApiError(exc.status_code, exc.code, exc.message, details) from exc

        latency_ms = max(1, int((time.monotonic() - t0) * 1000))
        if keys_override is None:
            # P2-09: report only verified availability (at least 1 key passed; never overclaim untested keys)
            with self._lock:
                self._last_status = "ready" if len(keys) == 1 else "ready"
                self._available_keys = 1 if len(keys) > 1 else len(keys)
        return latency_ms, self.get_status()
