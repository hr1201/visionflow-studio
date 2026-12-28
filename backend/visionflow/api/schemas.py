from __future__ import annotations

import math
import re
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

UUID4_RE = re.compile(r"\A[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\Z")

Locale = Literal["zh-CN", "en-US"]
ProjectType = Literal["cinema", "screen_dub"]
ProjectStatus = Literal["active", "archived"]
CinemaMode = Literal["native_extend", "storyboard_i2v"]
AspectRatio = Literal["16:9", "9:16", "1:1", "4:3", "3:4", "21:9"]
AssetScope = Literal["global", "project"]
AssetKind = Literal["character_ref", "scene_ref", "source_video", "final_video", "thumbnail"]
AssetRole = Literal["character", "scene", "media"]
JobOperation = Literal["new_film", "extend_film", "screen_dub"]
JobStatus = Literal[
    "queued", "scripting", "imaging", "videoing", "rendering",
    "awaiting_review", "done", "failed", "cancelled",
]
NodeCode = Literal["plan", "script", "images", "video", "audio", "render", "upload", "analyze", "review"]
StepStatus = Literal["pending", "running", "done", "failed", "skipped"]
ProviderState = Literal["unknown", "ready", "degraded", "cooldown", "unavailable", "unconfigured"]

StageCode = Literal[
    "QUEUED", "PLANNING", "WRITING_SCRIPT", "USING_APPROVED_BLUEPRINT",
    "PREPARING_REFERENCES", "GENERATING_IMAGES", "WAIT_FOR_CAPACITY",
    "SUBMITTING_VIDEO", "POLLING_VIDEO", "DOWNLOADING_VIDEO", "EXTENDING_VIDEO",
    "VERIFYING_CLIPS", "PREPARING_AUDIO", "UPLOADING_SOURCE", "ANALYZING_SCREEN",
    "SCANNING_PRIVACY", "AWAITING_REVIEW", "GENERATING_NARRATION",
    "APPLYING_PRIVACY", "RENDERING", "PUBLISHING", "DONE", "FAILED", "CANCELLED",
]

StepDetailCode = Literal[
    "PENDING", "RUNNING", "REEL_PLAN_READY", "WRITER_GEMINI", "WRITER_OPENAI",
    "WRITER_TEMPLATE", "APPROVED_BLUEPRINT", "REFERENCE_READY", "IMAGE_GENERATING",
    "IMAGE_READY", "CAPACITY_WAIT", "VIDEO_SUBMITTING", "VIDEO_POLLING",
    "VIDEO_DOWNLOADING", "VIDEO_EXTENDING", "CLIP_VERIFIED",
    "CLOUD_CHECKPOINT_REUSED", "LOCAL_CLIP_REUSED", "NATIVE_AUDIO",
    "SOURCE_UPLOADED", "SCREEN_ANALYZING", "PRIVACY_SCANNING", "REVIEW_REQUIRED",
    "NARRATION_GENERATING", "CUTS_APPLIED", "MASKS_APPLIED", "RENDERING",
    "PUBLISHED", "DONE", "SKIPPED", "FAILED",
]

ResumeMode = Literal[
    "render_only",
    "poll_existing",
    "redownload_existing",
    "generate_remaining",
    "reanalyze",
    "rerender_dub",
]

ErrorCode = Literal[
    "BAD_REQUEST", "INVALID_JSON", "INVALID_RANGE",
    "AUTH_REQUIRED", "INVALID_TOKEN", "FORBIDDEN",
    "PROJECT_NOT_FOUND", "ASSET_NOT_FOUND", "STORYBOARD_NOT_FOUND", "JOB_NOT_FOUND", "UPLOAD_NOT_FOUND",
    "JOB_BUSY", "PROJECT_ARCHIVED", "PROJECT_TYPE_MISMATCH", "ASSET_IN_USE", "ASSET_NOT_PROMOTABLE",
    "STORYBOARD_LOCKED", "STORYBOARD_MISMATCH", "STORYBOARD_REVISION_MISMATCH",
    "PARENT_REVISION_MISMATCH", "PARENT_NOT_EXTENDABLE",
    "STATE_REVISION_MISMATCH", "RESUME_MODE_MISMATCH", "RESUME_NOT_ALLOWED",
    "IDEMPOTENCY_CONFLICT", "UPLOAD_CONFLICT", "CHUNK_OUT_OF_ORDER",
    "REVIEW_NOT_ALLOWED", "RENDER_NOT_ALLOWED", "CHECKPOINT_INVALID", "NEEDS_RECONCILIATION",
    "PAYLOAD_TOO_LARGE", "RANGE_NOT_SATISFIABLE",
    "VALIDATION_ERROR", "INVALID_IMAGE", "INVALID_MEDIA", "INVALID_DURATION",
    "INVALID_ASPECT_RATIO", "INVALID_BLUEPRINT", "INVALID_DIALOGUE",
    "INVALID_ASSET_REFERENCE", "INVALID_DUB_PLAN", "INVALID_SETTINGS",
    "PROVIDER_UNCONFIGURED", "PROVIDER_UNAVAILABLE", "PROVIDER_RATE_LIMITED",
    "CAPACITY_UNAVAILABLE", "WORKER_UNAVAILABLE", "DATABASE_BUSY", "SERVICE_UNAVAILABLE",
    "PROVIDER_TIMEOUT", "REQUEST_TIMEOUT",
    "SCRIPT_FAILED", "IMAGE_GENERATION_FAILED", "VIDEO_SUBMISSION_FAILED",
    "TASK_EXPIRED", "REMOTE_FAILED", "VIDEO_DOWNLOAD_FAILED",
    "CHECKPOINT_MISSING", "RESUME_MODE_BOUNDARY", "PARENT_MEDIA_INVALID",
    "MEDIA_PROBE_FAILED", "SCREEN_ANALYSIS_FAILED", "PRIVACY_SCAN_FAILED",
    "TTS_FAILED", "RENDER_FAILED", "PUBLISH_FAILED", "WORKER_INTERRUPTED", "INTERNAL_ERROR",
]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _validate_uuid4(v: str) -> str:
    if not isinstance(v, str) or not UUID4_RE.fullmatch(v):
        raise ValueError("must be a canonical lowercase UUID v4")
    return v


def _validate_finite(v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError("must be a finite number")
    fv = float(v)
    if not math.isfinite(fv):
        raise ValueError("must be a finite number")
    return fv


class LoginRequest(StrictModel):
    token: str = Field(min_length=1)


class EmptyBody(StrictModel):
    pass


class ProjectDefaultsPatch(StrictModel):
    aspect_ratio: AspectRatio | None = None
    director_preset: str | None = None
    style_bible: str | None = None
    protagonist: str | None = None
    voice: str | None = None
    locale: Locale | None = None

    @model_validator(mode="before")
    @classmethod
    def _reject_explicit_nulls(cls, data: Any) -> Any:
        if isinstance(data, dict):
            for k, v in data.items():
                if v is None:
                    raise ValueError(f"{k} cannot be null")
        return data


class ProjectCreateRequest(StrictModel):
    type: ProjectType
    title: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=2000)
    default_settings: ProjectDefaultsPatch | None = None


class ProjectPatchRequest(StrictModel):
    title: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=2000)
    status: ProjectStatus | None = None
    cover_asset_id: str | None = None
    default_settings: ProjectDefaultsPatch | None = None

    @model_validator(mode="after")
    def _non_empty(self) -> "ProjectPatchRequest":
        if not self.model_fields_set:
            raise ValueError("patch must supply at least one field")
        for non_null in ("title", "description", "status", "default_settings"):
            if non_null in self.model_fields_set and getattr(self, non_null) is None:
                raise ValueError(f"{non_null} cannot be null")
        return self


class ProjectDuplicateRequest(StrictModel):
    title: str = Field(min_length=1, max_length=120)


class ImageUploadJSONRequest(StrictModel):
    name: str = Field(min_length=1, max_length=120)
    role: Literal["character", "scene"]
    image_base64: str = Field(min_length=16)


class AssetRenameRequest(StrictModel):
    name: str = Field(min_length=1, max_length=120)


class CinemaSettingsIn(StrictModel):
    title: str = Field(max_length=120)
    script: str = Field(min_length=1, max_length=20000)
    duration_sec: int = Field(ge=4, le=90)
    aspect_ratio: AspectRatio
    director_preset: str = Field(default="auto", max_length=64)
    style_bible: str = Field(default="", max_length=4000)
    protagonist: str = Field(default="", max_length=4000)
    character_asset_id: str | None = None
    scene_asset_id: str | None = None
    cinema_mode: CinemaMode = "native_extend"
    locale: Locale = "zh-CN"

    @field_validator("duration_sec", mode="before")
    @classmethod
    def _strict_int(cls, v: Any) -> int:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError("duration_sec must be an integer")
        return v

    @model_validator(mode="after")
    def _reject_unsupported_i2v_refs(self) -> "CinemaSettingsIn":
        # P1-R8-04: Classic storyboard_i2v generates per-shot keyframes and does not consume character/scene reference slots.
        if self.cinema_mode == "storyboard_i2v" and (self.character_asset_id is not None or self.scene_asset_id is not None):
            raise ValueError("character_asset_id and scene_asset_id are only supported in native_extend cinema mode")
        return self


class DialogueItemIn(StrictModel):
    start_sec: float
    end_sec: float
    speaker: str = Field(default="", max_length=80)
    text: str = Field(min_length=1, max_length=300)

    @field_validator("start_sec", "end_sec", mode="before")
    @classmethod
    def _check_finite(cls, v: Any) -> float:
        return _validate_finite(v)


class BlueprintReelIn(StrictModel):
    reel: int = Field(ge=1)
    duration_sec: int = Field(ge=4, le=30)
    subject: str = Field(default="", max_length=4000)
    environment: str = Field(default="", max_length=4000)
    action: str = Field(default="", max_length=4000)
    camera: str = Field(default="", max_length=4000)
    lighting: str = Field(default="", max_length=4000)
    sound: str = Field(default="", max_length=4000)
    dialogue: list[DialogueItemIn] = Field(default_factory=list)


class BlueprintIn(StrictModel):
    title: str = Field(min_length=1, max_length=120)
    synopsis: str = Field(default="", max_length=4000)
    reels: list[BlueprintReelIn] = Field(min_length=1, max_length=12)


class PreviewRequest(StrictModel):
    settings: CinemaSettingsIn


class StoryboardPatchRequest(StrictModel):
    expected_revision: int = Field(ge=1)
    blueprint: BlueprintIn


class ShootDirectRequest(StrictModel):
    request_id: str
    mode: Literal["direct"]
    settings: CinemaSettingsIn
    batch: bool

    @field_validator("request_id")
    @classmethod
    def _v_req(cls, v: str) -> str:
        return _validate_uuid4(v)


class ShootStoryboardRequest(StrictModel):
    request_id: str
    mode: Literal["storyboard"]
    storyboard_id: str = Field(min_length=4, max_length=128)
    expected_revision: int = Field(ge=1)
    approved_blueprint: BlueprintIn

    @field_validator("request_id")
    @classmethod
    def _v_req(cls, v: str) -> str:
        return _validate_uuid4(v)


ShootRequest = Annotated[Union[ShootDirectRequest, ShootStoryboardRequest], Field(discriminator="mode")]


class SequelRequest(StrictModel):
    request_id: str
    parent_revision: int = Field(ge=1)
    title: str = Field(min_length=1, max_length=120)
    script: str = Field(min_length=1, max_length=20000)
    extension_duration: int = Field(ge=4, le=30)
    character_asset_id: str | None = None
    scene_asset_id: str | None = None

    @field_validator("request_id")
    @classmethod
    def _v_req(cls, v: str) -> str:
        return _validate_uuid4(v)

    @field_validator("extension_duration", mode="before")
    @classmethod
    def _strict_int(cls, v: Any) -> int:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError("extension_duration must be an integer")
        return v


class ResumeRequest(StrictModel):
    request_id: str
    expected_state_revision: int = Field(ge=0)
    expected_resume_mode: ResumeMode

    @field_validator("request_id")
    @classmethod
    def _v_req(cls, v: str) -> str:
        return _validate_uuid4(v)


class TimeRangeIn(StrictModel):
    start_sec: float
    end_sec: float

    @field_validator("start_sec", "end_sec", mode="before")
    @classmethod
    def _check_finite(cls, v: Any) -> float:
        return _validate_finite(v)


class PrivacyItemIn(TimeRangeIn):
    id: str = Field(min_length=1, max_length=64)
    label: str = Field(default="", max_length=120)
    action: Literal["mosaic", "blur", "cut", "ignore"]
    x: float
    y: float
    width: float
    height: float

    @field_validator("x", "y", "width", "height", mode="before")
    @classmethod
    def _check_norm(cls, v: Any) -> float:
        return _validate_finite(v)


class DubStepIn(TimeRangeIn):
    id: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=120)
    narration: str = Field(min_length=1, max_length=2000)


class DubReviewRequest(StrictModel):
    expected_state_revision: int = Field(ge=0)
    context: str = Field(default="", max_length=4000)
    voice: str = Field(min_length=1, max_length=120)
    locale: Locale
    show_hud: bool
    privacy_items: list[PrivacyItemIn]
    cuts: list[TimeRangeIn]
    steps: list[DubStepIn] = Field(min_length=1)


class DubRenderRequest(StrictModel):
    request_id: str
    expected_state_revision: int = Field(ge=0)

    @field_validator("request_id")
    @classmethod
    def _v_req(cls, v: str) -> str:
        return _validate_uuid4(v)


class SettingsGeminiPatch(StrictModel):
    model: str | None = None
    keys: list[str] | None = None
    proxies: list[str] | None = None


class SettingsVideoPatch(StrictModel):
    api_base: str | None = None
    api_key: str | None = None
    model: str | None = None
    cooldown_sec: int | None = Field(default=None, ge=1, le=3600)


class SettingsLlmPatch(StrictModel):
    api_base: str | None = None
    api_key: str | None = None
    model: str | None = None


class SettingsTtsPatch(StrictModel):
    proxy: str | None = None


class SettingsPutRequest(StrictModel):
    gemini: SettingsGeminiPatch | None = None
    video: SettingsVideoPatch | None = None
    llm: SettingsLlmPatch | None = None
    tts: SettingsTtsPatch | None = None


class GeminiTestRequest(StrictModel):
    model: str | None = None
    keys: list[str] | None = None


class VideoTestRequest(StrictModel):
    api_base: str | None = None
    api_key: str | None = None
    model: str | None = None


DouyinPublishMode = Literal["draft", "scheduled", "immediate"]
DouyinFraming = Literal["original", "letterbox_9_16"]
PublishReconcileResolution = Literal["confirmed_published", "confirmed_not_published"]


class DouyinLoginSessionCreateRequest(StrictModel):
    label: str | None = Field(default=None, min_length=1, max_length=60)
    account_id: str | None = Field(default=None, min_length=4, max_length=128)


class DouyinImportSessionRequest(StrictModel):
    raw_session: str = Field(min_length=1, max_length=524_288)
    label: str | None = Field(default=None, min_length=1, max_length=60)
    account_id: str | None = Field(default=None, min_length=4, max_length=128)


class DouyinDraftCopyRequest(StrictModel):
    media_revision: int = Field(ge=1)

    @field_validator("media_revision", mode="before")
    @classmethod
    def _strict_rev(cls, v: Any) -> int:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError("media_revision must be an integer")
        return v


class DouyinPublishRequest(StrictModel):
    request_id: str
    media_revision: int = Field(ge=1)
    account_id: str = Field(min_length=4, max_length=128)
    mode: DouyinPublishMode = "draft"
    schedule_at: str | None = Field(default=None, max_length=64)
    framing: DouyinFraming = "original"
    title: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=600)
    hashtags: list[str] = Field(default_factory=list, max_length=10)

    @field_validator("request_id")
    @classmethod
    def _v_req(cls, v: str) -> str:
        return _validate_uuid4(v)

    @field_validator("media_revision", mode="before")
    @classmethod
    def _strict_rev(cls, v: Any) -> int:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError("media_revision must be an integer")
        return v


class PublishReconcileRequest(StrictModel):
    resolution: PublishReconcileResolution
    note: str | None = Field(default=None, max_length=200)
