CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    type TEXT NOT NULL CHECK(type IN ('cinema', 'screen_dub')),
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active', 'archived')),
    cover_asset_id TEXT,
    default_settings_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_projects_status_created ON projects(status, created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_projects_type ON projects(type);

CREATE TABLE IF NOT EXISTS assets (
    id TEXT PRIMARY KEY,
    project_id TEXT,
    kind TEXT NOT NULL CHECK(kind IN ('character_ref', 'scene_ref', 'source_video', 'final_video', 'thumbnail')),
    role TEXT NOT NULL CHECK(role IN ('character', 'scene', 'media')),
    name TEXT NOT NULL,
    mime_type TEXT NOT NULL,
    rel_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    width INTEGER,
    height INTEGER,
    duration_sec REAL,
    derived_from_asset_id TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_assets_project_created ON assets(project_id, created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_assets_kind_role ON assets(kind, role);

CREATE TABLE IF NOT EXISTS storyboards (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'draft' CHECK(status IN ('draft', 'approved', 'superseded')),
    revision INTEGER NOT NULL DEFAULT 1,
    writer_used TEXT NOT NULL CHECK(writer_used IN ('gemini', 'openai', 'template')),
    is_fallback INTEGER NOT NULL DEFAULT 0,
    writer_note TEXT,
    effective_aspect_ratio TEXT NOT NULL,
    reel_plan_json TEXT NOT NULL,
    settings_json TEXT NOT NULL,
    blueprint_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_storyboards_project_created ON storyboards(project_id, created_at DESC, id DESC);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    title TEXT NOT NULL,
    operation TEXT NOT NULL CHECK(operation IN ('new_film', 'extend_film', 'screen_dub')),
    cinema_mode TEXT CHECK(cinema_mode IS NULL OR cinema_mode IN ('native_extend', 'storyboard_i2v')),
    storyboard_id TEXT,
    status TEXT NOT NULL CHECK(status IN (
        'queued', 'scripting', 'imaging', 'videoing', 'rendering',
        'awaiting_review', 'done', 'failed', 'cancelled'
    )),
    active_node TEXT,
    progress INTEGER NOT NULL DEFAULT 0,
    stage_code TEXT NOT NULL DEFAULT 'QUEUED',
    stage_params_json TEXT NOT NULL DEFAULT '{}',
    stage_text TEXT NOT NULL DEFAULT '',
    steps_json TEXT NOT NULL,
    spec_json TEXT NOT NULL,
    shots_json TEXT NOT NULL DEFAULT '[]',
    dub_plan_json TEXT,
    dispatch_id TEXT NOT NULL,
    dispatch_claimed_at REAL,
    worker_owner TEXT,
    claimed_dispatches_json TEXT NOT NULL DEFAULT '[]',
    selected_resume_mode TEXT,
    state_revision INTEGER NOT NULL DEFAULT 1,
    media_revision INTEGER NOT NULL DEFAULT 0,
    output_asset_id TEXT,
    preview_asset_id TEXT,
    parent_job_id TEXT,
    parent_title TEXT,
    parent_revision INTEGER,
    base_duration REAL,
    extension_duration REAL,
    target_duration REAL,
    actual_duration REAL,
    error_code TEXT,
    error_message TEXT,
    failed_stage TEXT,
    failed_reel INTEGER,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_jobs_project_created ON jobs(project_id, created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
CREATE INDEX IF NOT EXISTS idx_jobs_parent ON jobs(parent_job_id);

CREATE TABLE IF NOT EXISTS screen_dub_publications (
    asset_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    source_asset_id TEXT NOT NULL,
    media_revision INTEGER NOT NULL CHECK(media_revision >= 1),
    thumbnail_asset_id TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_sdp_project_job ON screen_dub_publications(project_id, job_id);
CREATE INDEX IF NOT EXISTS idx_sdp_project_thumb ON screen_dub_publications(project_id, thumbnail_asset_id);

CREATE TABLE IF NOT EXISTS idempotency_keys (
    request_id TEXT PRIMARY KEY,
    method TEXT NOT NULL,
    canonical_path TEXT NOT NULL,
    payload_sha256 TEXT NOT NULL,
    job_ids_json TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    expires_at TEXT,
    token_fingerprint TEXT,
    revoked_at TEXT
);

CREATE TABLE IF NOT EXISTS worker_leases (
    owner_id TEXT PRIMARY KEY,
    pid INTEGER NOT NULL,
    heartbeat_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS upload_sessions (
    upload_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    request_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    total_chunks INTEGER NOT NULL,
    total_size INTEGER NOT NULL,
    received_chunks INTEGER NOT NULL DEFAULT 0,
    received_bytes INTEGER NOT NULL DEFAULT 0,
    meta_json TEXT NOT NULL,
    chunk_hashes_json TEXT NOT NULL DEFAULT '{}',
    completed_job_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS upload_receipts (
    upload_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    request_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    total_chunks INTEGER NOT NULL,
    total_size INTEGER NOT NULL,
    meta_json TEXT NOT NULL,
    chunk_hashes_json TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS publish_accounts (
    id TEXT PRIMARY KEY,
    platform TEXT NOT NULL CHECK(platform IN ('douyin')),
    label TEXT NOT NULL,
    platform_uid TEXT NOT NULL,
    platform_nickname TEXT,
    storage_rel_path TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('ready', 'expired', 'needs_verification')),
    state_revision INTEGER NOT NULL DEFAULT 1,
    last_verified_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(platform, platform_uid)
);

CREATE INDEX IF NOT EXISTS idx_publish_accounts_platform_created
    ON publish_accounts(platform, created_at DESC, id DESC);

CREATE TABLE IF NOT EXISTS publish_jobs (
    id TEXT PRIMARY KEY,
    platform TEXT NOT NULL CHECK(platform IN ('douyin')),
    project_id TEXT NOT NULL,
    source_job_id TEXT NOT NULL,
    source_media_revision INTEGER NOT NULL CHECK(source_media_revision >= 1),
    source_asset_id TEXT NOT NULL,
    source_asset_sha256 TEXT NOT NULL,
    account_id TEXT NOT NULL,
    account_label TEXT NOT NULL,
    expected_platform_uid TEXT NOT NULL,
    mode TEXT NOT NULL CHECK(mode IN ('draft', 'scheduled', 'immediate')),
    schedule_at TEXT,
    framing TEXT NOT NULL CHECK(framing IN ('original', 'letterbox_9_16')),
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    hashtags_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL CHECK(status IN (
        'queued', 'preparing', 'uploading', 'submitting',
        'done', 'failed', 'needs_reconciliation', 'cancelled'
    )),
    progress INTEGER NOT NULL DEFAULT 0,
    stage_code TEXT NOT NULL DEFAULT 'QUEUED',
    stage_text TEXT NOT NULL DEFAULT '',
    dispatch_id TEXT NOT NULL,
    worker_owner TEXT,
    worker_pid INTEGER,
    worker_pgid INTEGER,
    worker_started_at REAL,
    authorized_at REAL,
    quiescence_deadline REAL,
    worker_terminated_at REAL,
    packaged_rel_path TEXT,
    screenshot_rel_path TEXT,
    remote_item_id TEXT,
    error_code TEXT,
    error_message TEXT,
    reconciled_at TEXT,
    reconcile_outcome TEXT CHECK(reconcile_outcome IS NULL OR reconcile_outcome IN ('confirmed_published', 'confirmed_not_published')),
    reconcile_note TEXT,
    state_revision INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE,
    FOREIGN KEY(source_job_id) REFERENCES jobs(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_publish_jobs_project_created
    ON publish_jobs(project_id, created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_publish_jobs_source_job
    ON publish_jobs(source_job_id, created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_publish_jobs_status
    ON publish_jobs(status);
CREATE UNIQUE INDEX IF NOT EXISTS idx_publish_jobs_unresolved_unique
    ON publish_jobs(account_id, source_job_id, source_media_revision)
    WHERE status IN ('queued', 'preparing', 'uploading', 'submitting', 'needs_reconciliation');

CREATE TABLE IF NOT EXISTS publish_locks (
    lock_key TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    holder_token TEXT NOT NULL,
    expires_at REAL NOT NULL
);
