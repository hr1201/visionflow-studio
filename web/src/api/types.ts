// CONTRACT LOCK VFS-STUDIO-1.0

export type Int = number;
export type Timestamp = string;
export type UUIDv4 = string;
export type Locale = "zh-CN" | "en-US";
export type Params = Record<string, string | number | boolean | null>;

export type ListResponse<T> = { items: T[] };
export type OkResponse = { ok: true };
export type AcceptedResponse = { ok: true; job_ids: string[] };

export interface ErrorResponse {
  ok: false;
  code: ErrorCode;
  error: string;
  details: ErrorDetails;
}

export type ErrorDetails =
  | Record<string, never>
  | { issues: { field: string; reason: string }[] }
  | { references: AssetReferenceDTO[] }
  | { job_ids: string[] }
  | { current_state_revision: Int; current_resume_mode: ResumeMode | null }
  | { current_parent_revision: Int }
  | { current_storyboard_revision: Int }
  | { retry_after_sec: Int }
  | { expected_chunk_index: Int };

export interface AuthDTO {
  auth_required: boolean;
  authenticated: boolean;
}

export type ProjectType = "cinema" | "screen_dub";
export type ProjectStatus = "active" | "archived";
export type CinemaMode = "native_extend" | "storyboard_i2v";

export type AspectRatio =
  | "16:9" | "9:16" | "1:1"
  | "4:3" | "3:4" | "21:9";

export interface ProjectDefaults {
  aspect_ratio: AspectRatio;
  director_preset: string;
  style_bible: string;
  protagonist: string;
  voice: string;
  locale: Locale;
}

export interface CinemaSettings {
  title: string;
  script: string;
  duration_sec: Int;
  aspect_ratio: AspectRatio;
  director_preset: string;
  style_bible: string;
  protagonist: string;
  character_asset_id: string | null;
  scene_asset_id: string | null;
  cinema_mode: CinemaMode;
  locale: Locale;
}

export interface ProjectDTO {
  id: string;
  type: ProjectType;
  title: string;
  description: string;
  status: ProjectStatus;
  cover_asset_id: string | null;
  cover_url: string | null;
  default_settings: ProjectDefaults;
  counts: {
    total_jobs: Int;
    running_jobs: Int;
    done_jobs: Int;
    failed_jobs: Int;
  };
  created_at: Timestamp;
  updated_at: Timestamp;
}

export type AssetScope = "global" | "project";

export type AssetKind =
  | "character_ref"
  | "scene_ref"
  | "source_video"
  | "final_video"
  | "thumbnail";

export type AssetRole = "character" | "scene" | "media";

export interface AssetDTO {
  id: string;
  project_id: string | null;
  scope: AssetScope;
  kind: AssetKind;
  role: AssetRole;
  name: string;
  url: string;
  size_bytes: Int;
  width: Int | null;
  height: Int | null;
  duration_sec: number | null;
  usage_count: Int;
  created_at: Timestamp;
}

export interface AssetReferenceDTO {
  project_id: string;
  project_title: string;
  job_ids: string[];
  storyboard_ids: string[];
  is_cover: boolean;
}

export interface ReelPlanItem {
  reel: Int;
  duration_sec: Int;
  mode: "generate" | "extend";
}

export interface DialogueItem {
  start_sec: number;
  end_sec: number;
  speaker: string;
  text: string;
}

export interface BlueprintReel {
  reel: Int;
  duration_sec: Int;
  subject: string;
  environment: string;
  action: string;
  camera: string;
  lighting: string;
  sound: string;
  dialogue: DialogueItem[];
}

export interface Blueprint {
  title: string;
  synopsis: string;
  reels: BlueprintReel[];
}

export interface StoryboardDTO {
  id: string;
  project_id: string;
  status: "draft" | "approved" | "superseded";
  revision: Int;
  writer_used: "gemini" | "openai" | "template";
  is_fallback: boolean;
  writer_note: string | null;
  effective_aspect_ratio: AspectRatio;
  reel_plan: ReelPlanItem[];
  settings: CinemaSettings;
  blueprint: Blueprint;
  created_at: Timestamp;
  updated_at: Timestamp;
}

export interface TimeRange {
  start_sec: number;
  end_sec: number;
}

export interface PrivacyItem extends TimeRange {
  id: string;
  label: string;
  action: "mosaic" | "blur" | "cut" | "ignore";
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface DubStep extends TimeRange {
  id: string;
  title: string;
  narration: string;
}

export interface DubPlan {
  source_asset_id: string;
  source_url: string;
  source_duration_sec: number;
  source_width: Int;
  source_height: Int;
  source_fps: number;
  context: string;
  voice: string;
  locale: Locale;
  show_hud: boolean;
  privacy_items: PrivacyItem[];
  cuts: TimeRange[];
  steps: DubStep[];
}

export type JobOperation = "new_film" | "extend_film" | "screen_dub";

export type JobStatus =
  | "queued"
  | "scripting"
  | "imaging"
  | "videoing"
  | "rendering"
  | "awaiting_review"
  | "done"
  | "failed"
  | "cancelled";

export type NodeCode =
  | "plan"
  | "script"
  | "images"
  | "video"
  | "audio"
  | "render"
  | "upload"
  | "analyze"
  | "review";

export type StepStatus =
  | "pending"
  | "running"
  | "done"
  | "failed"
  | "skipped";

export interface JobStepDTO {
  node: NodeCode;
  status: StepStatus;
  progress: Int;
  detail_code: StepDetailCode;
  detail_params: Params;
  detail: string;
}

export interface ShotItemDTO {
  reel: Int;
  duration_sec: number;
  status: StepStatus;
  video_ok: boolean;
  preview_url: string | null;
}

export interface JobPublicDTO {
  id: string;
  project_id: string;
  title: string;
  operation: JobOperation;
  cinema_mode: CinemaMode | null;
  storyboard_id: string | null;

  status: JobStatus;
  active_node: NodeCode | null;
  progress: Int;
  stage_code: StageCode;
  stage_params: Params;
  stage_text: string;
  steps: JobStepDTO[];
  shot_items: ShotItemDTO[];
  dub_plan: DubPlan | null;

  can_extend: boolean;
  can_resume: boolean;
  resume_mode: ResumeMode | null;
  has_cloud_checkpoint: boolean;
  state_revision: Int;
  media_revision: Int;

  media_url: string | null;
  preview_url: string | null;
  parent_job_id: string | null;
  parent_title: string | null;
  parent_revision: Int | null;
  base_duration: number | null;
  extension_duration: number | null;
  target_duration: number | null;
  actual_duration: number | null;

  error_code: ErrorCode | null;
  error: string | null;
  failed_stage: NodeCode | null;
  failed_reel: Int | null;

  created_at: Timestamp;
  updated_at: Timestamp;
}

export type ProviderState =
  | "unknown"
  | "ready"
  | "degraded"
  | "cooldown"
  | "unavailable"
  | "unconfigured";

export interface ProviderStatusDTO {
  gemini: {
    status: ProviderState;
    key_count: Int;
    available_keys: Int | null;
  };
  video: {
    status: ProviderState;
    pool_supported: boolean | null;
    total_accounts: Int | null;
    available_accounts: Int | null;
    cooldown_remaining_sec: Int;
  };
  llm: {
    status: ProviderState;
    uses_video_credentials: boolean;
  };
  updated_at: Timestamp;
}

export interface SettingsPublicDTO {
  gemini: {
    model: string;
    keys_masked: string[];
    proxies_masked: string[];
  };
  video: {
    api_base: string;
    api_key_masked: string | null;
    model: string;
    cooldown_sec: Int;
  };
  llm: {
    api_base: string | null;
    api_key_masked: string | null;
    model: string;
  };
  tts: {
    proxy_masked: string | null;
  };
  provider_status: ProviderStatusDTO;
}

export interface ProjectCreate {
  type: ProjectType;
  title: string;
  description?: string;
  default_settings?: Partial<ProjectDefaults>;
}

export interface ProjectPatch {
  title?: string;
  description?: string;
  status?: ProjectStatus;
  cover_asset_id?: string | null;
  default_settings?: Partial<ProjectDefaults>;
}

export interface ProjectQuery {
  type?: ProjectType;
  status?: ProjectStatus | "all";
  q?: string;
}

export interface AssetQuery {
  scope?: "global" | "all";
  role?: AssetRole;
  q?: string;
}

export interface ProjectAssetQuery {
  role?: AssetRole;
  kind?: AssetKind;
  q?: string;
}

export interface ImageUploadJSON {
  name: string;
  role: "character" | "scene";
  image_base64: string;
}

export interface PreviewRequest {
  settings: CinemaSettings;
}

export type PreviewResponse = StoryboardDTO & {
  storyboard_id: string;
};

export interface StoryboardPatch {
  expected_revision: Int;
  blueprint: Blueprint;
}

export type ShootRequest =
  | {
      request_id: UUIDv4;
      mode: "direct";
      settings: CinemaSettings;
      batch: boolean;
    }
  | {
      request_id: UUIDv4;
      mode: "storyboard";
      storyboard_id: string;
      expected_revision: Int;
      approved_blueprint: Blueprint;
    };

export interface SequelRequest {
  request_id: UUIDv4;
  parent_revision: Int;
  title: string;
  script: string;
  extension_duration: Int;
  character_asset_id?: string | null;
  scene_asset_id?: string | null;
}

export interface ResumeRequest {
  request_id: UUIDv4;
  expected_state_revision: Int;
  expected_resume_mode: ResumeMode;
}

export interface ChunkResponse {
  ok: true;
  upload_id: UUIDv4;
  received_chunks: Int;
  total_chunks: Int;
  received_bytes: Int;
  complete: false;
}

export interface DubReviewRequest {
  expected_state_revision: Int;
  context: string;
  voice: string;
  locale: Locale;
  show_hud: boolean;
  privacy_items: PrivacyItem[];
  cuts: TimeRange[];
  steps: DubStep[];
}

export interface DubRenderRequest {
  request_id: UUIDv4;
  expected_state_revision: Int;
}

export interface JobQuery {
  project_id?: string;
  status?: JobStatus;
  operation?: JobOperation;
  parent_job_id?: string;
}

export interface SettingsPut {
  gemini?: {
    model?: string;
    keys?: string[];
    proxies?: string[];
  };
  video?: {
    api_base?: string;
    api_key?: string | null;
    model?: string;
    cooldown_sec?: Int;
  };
  llm?: {
    api_base?: string | null;
    api_key?: string | null;
    model?: string;
  };
  tts?: {
    proxy?: string | null;
  };
}

export interface GeminiTestRequest {
  model?: string;
  keys?: string[];
}

export interface VideoTestRequest {
  api_base?: string;
  api_key?: string;
  model?: string;
}

export interface ProviderTestResponse {
  ok: true;
  provider: "gemini" | "video";
  latency_ms: Int;
  provider_status: ProviderStatusDTO;
}

export interface PublishCapabilitiesDTO {
  douyin_enabled: boolean;
  auth_configured: boolean;
  effective_enabled: boolean;
  playwright_available: boolean;
  chromium_available: boolean;
  max_concurrency: Int;
  active_browser_sessions: Int;
  disabled_reason: "FEATURE_DISABLED" | "AUTH_REQUIRED" | null;
}

export interface PublishAccountPublicDTO {
  id: string;
  platform: "douyin";
  label: string;
  platform_uid: string;
  platform_nickname: string | null;
  status: "ready" | "expired" | "needs_verification";
  state_revision: Int;
  last_verified_at: Timestamp | null;
  created_at: Timestamp;
  updated_at: Timestamp;
}

export interface DouyinLoginSessionDTO {
  id: string;
  account_id: string | null;
  label: string | null;
  status: "starting" | "qr_ready" | "scanned" | "succeeded" | "expired" | "failed" | "cancelled";
  qr_url: string | null;
  qr_updated_at: Timestamp | null;
  expires_at: Timestamp;
  error_code: ErrorCode | null;
  error: string | null;
}

export type PublishStageCode =
  | "QUEUED" | "PREPARING_MEDIA" | "CHECKING_SESSION" | "DOUYIN_UPLOADING_VIDEO"
  | "DOUYIN_FILLING_METADATA" | "DOUYIN_AWAITING_SUBMIT_AUTH" | "DOUYIN_SUBMITTING"
  | "DONE" | "NEEDS_RECONCILIATION" | "FAILED" | "CANCELLED";
export type PublishStatus = "queued" | "preparing" | "uploading" | "submitting"
  | "done" | "failed" | "needs_reconciliation" | "cancelled";
export type PublishMode = "draft" | "scheduled" | "immediate";
export type PublishFraming = "original" | "letterbox_9_16";
export type PublishResolution = "confirmed_published" | "confirmed_not_published";

export interface DouyinCopy {
  title: string;
  description: string;
  hashtags: string[];
}

export interface DouyinPublishRequest extends DouyinCopy {
  request_id: UUIDv4;
  media_revision: Int;
  account_id: string;
  mode: PublishMode;
  schedule_at: Timestamp | null;
  framing: PublishFraming;
}

export interface PublishJobPublicDTO extends Omit<DouyinPublishRequest, "request_id" | "media_revision"> {
  id: string;
  platform: "douyin";
  project_id: string;
  source_job_id: string;
  source_media_revision: Int;
  account_label: string;
  status: PublishStatus;
  progress: Int;
  stage_code: PublishStageCode;
  stage_text: string;
  has_diagnostic_screenshot: boolean;
  screenshot_url: string | null;
  remote_item_id: string | null;
  error_code: ErrorCode | null;
  error: string | null;
  reconciled_at: Timestamp | null;
  reconcile_outcome: PublishResolution | null;
  reconcile_note: string | null;
  state_revision: Int;
  created_at: Timestamp;
  updated_at: Timestamp;
}

export type PublishAcceptedResponse = AcceptedResponse & {
  publish_job_id: string;
  publish_job: PublishJobPublicDTO;
};

export interface SnapshotPayload {
  publish_capabilities?: PublishCapabilitiesDTO;
  publish_accounts?: PublishAccountPublicDTO[];
  publish_jobs?: PublishJobPublicDTO[];
  projects: ProjectDTO[];
  jobs: JobPublicDTO[];
  assets: AssetDTO[];
  provider_status: ProviderStatusDTO;
  server_time: Timestamp;
}

export interface EventMap {
  snapshot: SnapshotPayload;
  "publish.updated": { publish_job: PublishJobPublicDTO };
  "publish_account.updated": { account: PublishAccountPublicDTO };
  "publish_account.deleted": { account_id: string };

  "job.updated": {
    job: JobPublicDTO;
  };

  "job.deleted": {
    job_id: string;
    project_id: string;
  };

  "project.updated": {
    project: ProjectDTO;
  };

  "project.deleted": {
    project_id: string;
  };

  "asset.updated":
    | { action: "upsert"; asset: AssetDTO }
    | {
        action: "deleted";
        asset_id: string;
        project_id: string | null;
      };

  "provider.status": {
    provider_status: ProviderStatusDTO;
  };

  ping: {
    server_time: Timestamp;
  };
}

export type StageCode =
  | "QUEUED"
  | "PLANNING"
  | "WRITING_SCRIPT"
  | "USING_APPROVED_BLUEPRINT"
  | "PREPARING_REFERENCES"
  | "GENERATING_IMAGES"
  | "WAIT_FOR_CAPACITY"
  | "SUBMITTING_VIDEO"
  | "POLLING_VIDEO"
  | "DOWNLOADING_VIDEO"
  | "EXTENDING_VIDEO"
  | "VERIFYING_CLIPS"
  | "PREPARING_AUDIO"
  | "UPLOADING_SOURCE"
  | "ANALYZING_SCREEN"
  | "SCANNING_PRIVACY"
  | "AWAITING_REVIEW"
  | "GENERATING_NARRATION"
  | "APPLYING_PRIVACY"
  | "RENDERING"
  | "PUBLISHING"
  | "DONE"
  | "FAILED"
  | "CANCELLED";

export type StepDetailCode =
  | "PENDING"
  | "RUNNING"
  | "REEL_PLAN_READY"
  | "WRITER_GEMINI"
  | "WRITER_OPENAI"
  | "WRITER_TEMPLATE"
  | "APPROVED_BLUEPRINT"
  | "REFERENCE_READY"
  | "IMAGE_GENERATING"
  | "IMAGE_READY"
  | "CAPACITY_WAIT"
  | "VIDEO_SUBMITTING"
  | "VIDEO_POLLING"
  | "VIDEO_DOWNLOADING"
  | "VIDEO_EXTENDING"
  | "CLIP_VERIFIED"
  | "CLOUD_CHECKPOINT_REUSED"
  | "LOCAL_CLIP_REUSED"
  | "NATIVE_AUDIO"
  | "SOURCE_UPLOADED"
  | "SCREEN_ANALYZING"
  | "PRIVACY_SCANNING"
  | "REVIEW_REQUIRED"
  | "NARRATION_GENERATING"
  | "CUTS_APPLIED"
  | "MASKS_APPLIED"
  | "RENDERING"
  | "PUBLISHED"
  | "DONE"
  | "SKIPPED"
  | "FAILED";

export type ResumeMode =
  | "render_only"
  | "poll_existing"
  | "redownload_existing"
  | "generate_remaining"
  | "reanalyze"
  | "rerender_dub";

export type JobFailureCode =
  | "SCRIPT_FAILED"
  | "IMAGE_GENERATION_FAILED"
  | "VIDEO_SUBMISSION_FAILED"
  | "NEEDS_RECONCILIATION"
  | "TASK_EXPIRED"
  | "REMOTE_FAILED"
  | "VIDEO_DOWNLOAD_FAILED"
  | "CHECKPOINT_INVALID"
  | "CHECKPOINT_MISSING"
  | "RESUME_MODE_BOUNDARY"
  | "PARENT_MEDIA_INVALID"
  | "MEDIA_PROBE_FAILED"
  | "SCREEN_ANALYSIS_FAILED"
  | "PRIVACY_SCAN_FAILED"
  | "TTS_FAILED"
  | "RENDER_FAILED"
  | "PUBLISH_FAILED"
  | "WORKER_INTERRUPTED"
  | "INTERNAL_ERROR";

export interface WireLocaleCatalog {
  publishStage: Record<PublishStageCode, string>;
  publishStatus: Record<PublishStatus, string>;
  stage: Record<StageCode, string>;
  step: Record<StepDetailCode, string>;
  resume: Record<ResumeMode, string>;
  error: Record<ErrorCode, string>;
  jobStatus: Record<JobStatus, string>;
  node: Record<NodeCode, string>;
  providerStatus: Record<ProviderState, string>;
}

export type ErrorCode =
  | JobFailureCode
  | "DOUYIN_DISABLED"
  | "DOUYIN_AUTH_REQUIRED"
  | "DOUYIN_RUNTIME_UNAVAILABLE"
  | "BROWSER_BUSY"
  | "ACCOUNT_BUSY"
  | "PUBLISH_BUSY"
  | "ACCOUNT_NOT_FOUND"
  | "ACCOUNT_NOT_READY"
  | "ACCOUNT_IDENTITY_MISMATCH"
  | "LOGIN_SESSION_NOT_FOUND"
  | "PUBLISH_JOB_NOT_FOUND"
  | "PUBLISH_CONFLICT_UNRESOLVED"
  | "INVALID_SCHEDULE_TIME"
  | "CANNOT_CANCEL_SUBMITTING"
  | "PUBLISH_ALREADY_TERMINAL"
  | "PUBLISH_NOT_RECONCILING"
  | "PUBLISH_WORKER_STILL_ACTIVE"
  | "MEDIA_REVISION_MISMATCH"
  | "RELEASE_NOT_READY"
  | "DOUYIN_LOGIN_EXPIRED"
  | "INVALID_SESSION_DATA"
  | "DOUYIN_VERIFICATION_REQUIRED"
  | "DOUYIN_SCHEDULE_EXPIRED"
  | "DOUYIN_UPLOAD_FAILED"
  | "DOUYIN_SELECTOR_CHANGED"
  | "DOUYIN_TIMEOUT"
  | "DOUYIN_PACKAGE_FAILED"
  | "DOUYIN_DISK_LOW"
  | "RECONCILED_NOT_PUBLISHED"
  | "PUBLISH_CANCELLED"
  | "BAD_REQUEST"
  | "INVALID_JSON"
  | "INVALID_RANGE"
  | "AUTH_REQUIRED"
  | "INVALID_TOKEN"
  | "FORBIDDEN"
  | "PROJECT_NOT_FOUND"
  | "ASSET_NOT_FOUND"
  | "STORYBOARD_NOT_FOUND"
  | "JOB_NOT_FOUND"
  | "UPLOAD_NOT_FOUND"
  | "JOB_BUSY"
  | "PROJECT_ARCHIVED"
  | "PROJECT_TYPE_MISMATCH"
  | "ASSET_IN_USE"
  | "ASSET_NOT_PROMOTABLE"
  | "STORYBOARD_LOCKED"
  | "STORYBOARD_MISMATCH"
  | "STORYBOARD_REVISION_MISMATCH"
  | "PARENT_REVISION_MISMATCH"
  | "PARENT_NOT_EXTENDABLE"
  | "STATE_REVISION_MISMATCH"
  | "RESUME_MODE_MISMATCH"
  | "RESUME_NOT_ALLOWED"
  | "IDEMPOTENCY_CONFLICT"
  | "UPLOAD_CONFLICT"
  | "CHUNK_OUT_OF_ORDER"
  | "REVIEW_NOT_ALLOWED"
  | "RENDER_NOT_ALLOWED"
  | "CHECKPOINT_INVALID"
  | "NEEDS_RECONCILIATION"
  | "PAYLOAD_TOO_LARGE"
  | "RANGE_NOT_SATISFIABLE"
  | "VALIDATION_ERROR"
  | "INVALID_IMAGE"
  | "INVALID_MEDIA"
  | "INVALID_DURATION"
  | "INVALID_ASPECT_RATIO"
  | "INVALID_BLUEPRINT"
  | "INVALID_DIALOGUE"
  | "INVALID_ASSET_REFERENCE"
  | "INVALID_DUB_PLAN"
  | "INVALID_SETTINGS"
  | "PROVIDER_UNCONFIGURED"
  | "PROVIDER_UNAVAILABLE"
  | "PROVIDER_RATE_LIMITED"
  | "CAPACITY_UNAVAILABLE"
  | "WORKER_UNAVAILABLE"
  | "DATABASE_BUSY"
  | "SERVICE_UNAVAILABLE"
  | "PROVIDER_TIMEOUT"
  | "REQUEST_TIMEOUT";
