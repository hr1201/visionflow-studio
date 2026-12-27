from __future__ import annotations

import re
from typing import Any, Callable

from fastapi import APIRouter, Depends, Response

from visionflow.api.auth import AuthManager, create_auth_dependency
from visionflow.api.schemas import EmptyBody, GeminiTestRequest, SettingsPutRequest, VideoTestRequest
from visionflow.config import MASK_PLACEHOLDER, SecretsStore, sanitize_api_base
from visionflow.db.database import utc_now_iso
from visionflow.errors import ApiError
from visionflow.providers.gemini import GeminiClient
from visionflow.providers.video_api import OpenAICompatVideoProvider

_MASK_ONLY_RE = re.compile(r"^\*{4,}$")


def _is_mask_value(val: Any) -> bool:
    if not isinstance(val, str):
        return False
    stripped = val.strip()
    return stripped == MASK_PLACEHOLDER or bool(_MASK_ONLY_RE.match(stripped))


def _reject_masks_and_validate(patch: dict[str, Any]) -> None:
    gem = patch.get("gemini")
    if isinstance(gem, dict):
        for non_null in ("model", "keys", "proxies"):
            if non_null in gem and gem[non_null] is None:
                raise ApiError(422, "INVALID_SETTINGS", f"gemini.{non_null} cannot be null.")
        if "model" in gem and not str(gem["model"]).strip():
            raise ApiError(422, "INVALID_SETTINGS", "gemini.model cannot be empty.")
        for key in gem.get("keys") or []:
            if _is_mask_value(key):
                raise ApiError(422, "INVALID_SETTINGS", "Masked placeholder cannot be saved as a Gemini API key.")
        for proxy in gem.get("proxies") or []:
            if _is_mask_value(proxy):
                raise ApiError(422, "INVALID_SETTINGS", "Masked placeholder cannot be saved as a proxy URL.")

    vid = patch.get("video")
    if isinstance(vid, dict):
        for non_null in ("api_base", "model", "cooldown_sec"):
            if non_null in vid and vid[non_null] is None:
                raise ApiError(422, "INVALID_SETTINGS", f"video.{non_null} cannot be null.")
        if "api_base" in vid:
            try:
                sanitize_api_base(vid["api_base"])
            except ValueError as exc:
                raise ApiError(422, "INVALID_SETTINGS", str(exc)) from exc
        if "api_key" in vid and _is_mask_value(vid["api_key"]):
            raise ApiError(422, "INVALID_SETTINGS", "Masked placeholder cannot be saved as Video API key.")
        if "model" in vid and not str(vid["model"]).strip():
            raise ApiError(422, "INVALID_SETTINGS", "video.model cannot be empty.")

    llm = patch.get("llm")
    if isinstance(llm, dict):
        if "model" in llm and (llm["model"] is None or not str(llm["model"]).strip()):
            raise ApiError(422, "INVALID_SETTINGS", "llm.model cannot be null or empty.")
        if "api_base" in llm and llm["api_base"] is not None:
            if str(llm["api_base"]).strip():
                try:
                    sanitize_api_base(llm["api_base"])
                except ValueError as exc:
                    raise ApiError(422, "INVALID_SETTINGS", str(exc)) from exc
        if "api_key" in llm and _is_mask_value(llm["api_key"]):
            raise ApiError(422, "INVALID_SETTINGS", "Masked placeholder cannot be saved as LLM API key.")

    tts = patch.get("tts")
    if isinstance(tts, dict) and "proxy" in tts and _is_mask_value(tts["proxy"]):
        raise ApiError(422, "INVALID_SETTINGS", "Masked placeholder cannot be saved as TTS proxy.")


def build_provider_status(gemini: GeminiClient, video_provider: OpenAICompatVideoProvider) -> dict[str, Any]:
    return {
        "gemini": gemini.get_status(),
        "video": video_provider.probe_status(network=False),
        "llm": video_provider.llm_status(),
        "updated_at": utc_now_iso(),
    }


def build_settings_public(
    secrets: SecretsStore,
    gemini: GeminiClient,
    video_provider: OpenAICompatVideoProvider,
) -> dict[str, Any]:
    eff = secrets.get_effective()
    return {
        "gemini": {
            "model": eff["gemini"]["model"],
            "keys_masked": [MASK_PLACEHOLDER for _ in eff["gemini"]["keys"]],
            "proxies_masked": [MASK_PLACEHOLDER for _ in eff["gemini"]["proxies"]],
        },
        "video": {
            "api_base": eff["video"]["api_base"],
            "api_key_masked": MASK_PLACEHOLDER if eff["video"]["api_key"] else None,
            "model": eff["video"]["model"],
            "cooldown_sec": eff["video"]["cooldown_sec"],
        },
        "llm": {
            "api_base": eff["llm"]["api_base"],
            "api_key_masked": MASK_PLACEHOLDER if eff["llm"]["api_key"] else None,
            "model": eff["llm"]["model"],
        },
        "tts": {
            "proxy_masked": MASK_PLACEHOLDER if eff["tts"]["proxy"] else None,
        },
        "provider_status": build_provider_status(gemini, video_provider),
    }


def build_settings_router(
    secrets: SecretsStore,
    gemini: GeminiClient,
    video_provider: OpenAICompatVideoProvider,
    auth: AuthManager,
    *,
    on_status_change: Callable[[dict[str, Any]], None] | None = None,
) -> APIRouter:
    auth_dep = Depends(create_auth_dependency(auth))
    router = APIRouter(prefix="/api/settings", tags=["settings"], dependencies=[auth_dep])

    def _emit_status(provider_status: dict[str, Any]) -> None:
        if on_status_change is not None:
            on_status_change(provider_status)

    @router.get("")
    def get_settings(response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        return build_settings_public(secrets, gemini, video_provider)

    @router.put("")
    def put_settings(
        body: SettingsPutRequest,
        response: Response,
    ) -> dict[str, Any]:
        patch = body.model_dump(exclude_unset=True)
        for section in ("gemini", "video", "llm", "tts"):
            if section in patch and patch[section] is None:
                raise ApiError(422, "INVALID_SETTINGS", f"{section} cannot be null.")
        _reject_masks_and_validate(patch)
        secrets.update(patch)
        if "gemini" in patch:
            gemini.reset_probe_state()
        if "video" in patch or "llm" in patch:
            video_provider.reset_probe_state()
        public = build_settings_public(secrets, gemini, video_provider)
        _emit_status(public["provider_status"])
        response.headers["Cache-Control"] = "no-store"
        return public

    @router.post("/clear-gemini")
    def clear_gemini(
        _body: EmptyBody,
        response: Response,
    ) -> dict[str, Any]:
        secrets.clear_gemini()
        gemini.reset_probe_state()
        public = build_settings_public(secrets, gemini, video_provider)
        _emit_status(public["provider_status"])
        response.headers["Cache-Control"] = "no-store"
        return public

    @router.post("/test-gemini")
    def test_gemini(
        body: GeminiTestRequest,
        response: Response,
    ) -> dict[str, Any]:
        if body.keys is not None:
            for key in body.keys:
                if _is_mask_value(key):
                    raise ApiError(422, "INVALID_SETTINGS", "Masked placeholder cannot be tested as a Gemini key.")
        latency_ms, _ = gemini.test_connection(model_override=body.model, keys_override=body.keys)
        provider_status = build_provider_status(gemini, video_provider)
        _emit_status(provider_status)
        response.headers["Cache-Control"] = "no-store"
        return {
            "ok": True,
            "provider": "gemini",
            "latency_ms": latency_ms,
            "provider_status": provider_status,
        }

    @router.post("/test-video-provider")
    def test_video_provider(
        body: VideoTestRequest,
        response: Response,
    ) -> dict[str, Any]:
        if body.api_key is not None and _is_mask_value(body.api_key):
            raise ApiError(422, "INVALID_SETTINGS", "Masked placeholder cannot be tested as a Video API key.")
        latency_ms, video_st = video_provider.test_connection(
            api_base_override=body.api_base,
            api_key_override=body.api_key,
            model_override=body.model,
        )
        provider_status = build_provider_status(gemini, video_provider)
        provider_status["video"] = video_st
        _emit_status(provider_status)
        response.headers["Cache-Control"] = "no-store"
        return {
            "ok": True,
            "provider": "video",
            "latency_ms": latency_ms,
            "provider_status": provider_status,
        }

    return router
