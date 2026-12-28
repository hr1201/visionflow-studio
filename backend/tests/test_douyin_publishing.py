from __future__ import annotations

import os
import sqlite3
import stat
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from visionflow.api.app import create_app
from visionflow.config import AppConfig
from visionflow.db.database import new_id, utc_now_iso


def test_config_schema_and_delete_archive_publish_busy_guards(tmp_path: Path) -> None:
    """Task 1: Config defaults, private dirs, publish_accounts/publish_jobs schema,
    partial unique unresolved index, and 409 PUBLISH_BUSY guards on job/project delete & archive."""
    cfg_default = AppConfig(data_dir=tmp_path / "default_data")
    assert cfg_default.douyin_enabled is False
    assert cfg_default.douyin_max_concurrency == 1
    assert cfg_default.douyin_login_timeout_sec == 180
    assert cfg_default.douyin_publish_timeout_sec == 420
    cfg_default.ensure_dirs()
    assert cfg_default.douyin_secrets_dir.is_dir()
    assert cfg_default.publish_tmp_dir.is_dir()
    if os.name != "nt":
        assert stat.S_IMODE(cfg_default.douyin_secrets_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(cfg_default.publish_tmp_dir.stat().st_mode) == 0o700

    cfg = AppConfig(
        data_dir=tmp_path / "live_data",
        access_token="tok-task1-secret",
        douyin_enabled=True,
    )
    app = create_app(cfg, start_worker=False)
    client = TestClient(app)
    hdrs = {"Authorization": "Bearer tok-task1-secret"}

    # Create project + done job + publish account + unresolved publish job
    prj = client.post("/api/projects", headers=hdrs, json={"type": "cinema", "title": "Publish Guard Film"}).json()
    pid = prj["id"]
    repo = app.state.repo
    now = utc_now_iso()
    jid = new_id("job")
    with repo.db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO jobs(
                id, project_id, title, operation, cinema_mode, status, progress,
                stage_code, stage_params_json, stage_text, steps_json, spec_json,
                shots_json, dispatch_id, state_revision, media_revision, created_at, updated_at
            ) VALUES (?, ?, ?, 'new_film', 'native_extend', 'done', 100,
                      'DONE', '{}', 'Done', '[]', '{}', '[]', 'disp-1', 1, 1, ?, ?)
            """,
            (jid, pid, "Final Cut", now, now),
        )
        acc = repo.upsert_publish_account(
            platform="douyin",
            label="My Douyin",
            platform_uid="dy_uid_001",
            platform_nickname="CinemaOwner",
            storage_rel_path="secrets/douyin/acc_test1.json",
            status="ready",
            conn=conn,
        )
        acc_id = acc["id"]
        pub1 = repo.insert_publish_job(
            {
                "id": new_id("pub"),
                "platform": "douyin",
                "project_id": pid,
                "source_job_id": jid,
                "source_media_revision": 1,
                "source_asset_id": "ast_dummy_1",
                "source_asset_sha256": "a" * 64,
                "account_id": acc_id,
                "account_label": "My Douyin",
                "expected_platform_uid": "dy_uid_001",
                "mode": "draft",
                "schedule_at": None,
                "framing": "original",
                "title": "Lighthouse",
                "description": "Test desc",
                "hashtags": ["AI"],
                "status": "needs_reconciliation",
                "progress": 80,
                "stage_code": "NEEDS_RECONCILIATION",
                "stage_text": "Uncertain",
                "dispatch_id": "pdisp-1",
            },
            conn=conn,
        )

    # Partial unique index MUST reject a second unresolved publish job for the same (account, source_job, rev)
    with pytest.raises(sqlite3.IntegrityError):
        with repo.db.transaction() as conn:
            repo.insert_publish_job(
                {
                    "id": new_id("pub"),
                    "platform": "douyin",
                    "project_id": pid,
                    "source_job_id": jid,
                    "source_media_revision": 1,
                    "source_asset_id": "ast_dummy_1",
                    "source_asset_sha256": "a" * 64,
                    "account_id": acc_id,
                    "account_label": "My Douyin",
                    "expected_platform_uid": "dy_uid_001",
                    "mode": "draft",
                    "schedule_at": None,
                    "framing": "original",
                    "title": "Duplicate",
                    "description": "",
                    "hashtags": [],
                    "status": "queued",
                    "progress": 0,
                    "stage_code": "QUEUED",
                    "stage_text": "Queued",
                    "dispatch_id": "pdisp-2",
                },
                conn=conn,
            )

    # Job delete, project archive, and project delete MUST all reject with 409 PUBLISH_BUSY!
    r_del_job = client.delete(f"/api/jobs/{jid}", headers=hdrs)
    assert r_del_job.status_code == 409
    assert r_del_job.json()["code"] == "PUBLISH_BUSY"

    r_arch = client.patch(f"/api/projects/{pid}", headers=hdrs, json={"status": "archived"})
    assert r_arch.status_code == 409
    assert r_arch.json()["code"] == "PUBLISH_BUSY"

    r_del_prj = client.delete(f"/api/projects/{pid}", headers=hdrs)
    assert r_del_prj.status_code == 409
    assert r_del_prj.json()["code"] == "PUBLISH_BUSY"

    # Once publish job becomes terminal ('done'), another publish job is allowed AND idle job/project can be deleted!
    with repo.db.transaction() as conn:
        conn.execute(
            "UPDATE publish_jobs SET status = 'done', stage_code = 'DONE', state_revision = state_revision + 1 WHERE id = ?",
            (pub1["id"],),
        )
        pub2 = repo.insert_publish_job(
            {
                "id": new_id("pub"),
                "platform": "douyin",
                "project_id": pid,
                "source_job_id": jid,
                "source_media_revision": 1,
                "source_asset_id": "ast_dummy_1",
                "source_asset_sha256": "a" * 64,
                "account_id": acc_id,
                "account_label": "My Douyin",
                "expected_platform_uid": "dy_uid_001",
                "mode": "draft",
                "schedule_at": None,
                "framing": "original",
                "title": "Second Deliberate Publish",
                "description": "",
                "hashtags": [],
                "status": "done",
                "progress": 100,
                "stage_code": "DONE",
                "stage_text": "Done",
                "dispatch_id": "pdisp-3",
            },
            conn=conn,
        )
        assert pub2["id"] != pub1["id"]

    # Now project archive and job delete succeed cleanly!
    assert client.patch(f"/api/projects/{pid}", headers=hdrs, json={"status": "archived"}).status_code == 200
    assert client.delete(f"/api/jobs/{jid}", headers=hdrs).status_code == 200
    # Terminal publish_jobs cascaded cleanly with source job deletion
    assert repo.get_publish_job_raw(pub1["id"]) is None


def _make_mp4(dest: Path, *, duration: float = 2.0, width: int = 1280, height: int = 548, with_audio: bool = True, color: str = "0x1e3a5f") -> Path:
    import subprocess
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", f"color=c={color}:s={width}x{height}:d={duration}:r=24",
    ]
    if with_audio:
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}:sample_rate=48000"])
    cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast"])
    if with_audio:
        cmd.extend(["-c:a", "aac", "-ac", "2", "-ar", "48000", "-shortest"])
    else:
        cmd.append("-an")
    cmd.extend(["-movflags", "+faststart", str(dest)])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == 0, proc.stderr
    return dest


def test_release_provenance_copywriter_and_9_16_packager(tmp_path: Path) -> None:
    """Task 2: verify_publishable_release (incl. forged screen_dub rejection),
    draft_douyin_copy cascade & clamping, and 9:16 safe-area packaging + disk-low preflight."""
    from unittest.mock import MagicMock, patch
    from visionflow.db.database import record_screen_dub_publication
    from visionflow.errors import ApiError
    from visionflow.media.ffmpeg import probe_av_streams
    from visionflow.media.thumbnails import file_sha256
    from visionflow.publishing.copywriter import draft_douyin_copy
    from visionflow.publishing.packager import PackageError, package_video_for_douyin
    from visionflow.publishing.provenance import verify_publishable_release

    cfg = AppConfig(data_dir=tmp_path / "task2_data", access_token="tok-t2", douyin_enabled=True)
    app = create_app(cfg, start_worker=False)
    repo = app.state.repo
    client = TestClient(app)
    hdrs = {"Authorization": "Bearer tok-t2"}

    # 1. Screen-dub provenance: forged same-project final_video without screen_dub_publications row MUST fail!
    prj = client.post("/api/projects", headers=hdrs, json={"type": "screen_dub", "title": "Dub Demo"}).json()
    pid = prj["id"]
    src_mp4 = _make_mp4(cfg.projects_dir / pid / "source.mp4", duration=2.0, width=640, height=360, color="0x1e3a5f")
    out_mp4 = _make_mp4(cfg.projects_dir / pid / "outputs" / "dub_v1.mp4", duration=2.0, width=640, height=360, color="0x2c6e49")
    src_sha = file_sha256(src_mp4)
    out_sha = file_sha256(out_mp4)
    now = utc_now_iso()
    jid = new_id("job")
    with repo.db.transaction() as conn:
        src_ast = repo.create_asset(
            project_id=pid, kind="source_video", role="media", name="source.mp4",
            mime_type="video/mp4", rel_path=f"projects/{pid}/source.mp4",
            sha256=src_sha, size_bytes=src_mp4.stat().st_size, width=640, height=360, duration_sec=2.0, conn=conn,
        )
        out_ast = repo.create_asset(
            project_id=pid, kind="final_video", role="media", name="dub_v1.mp4",
            mime_type="video/mp4", rel_path=f"projects/{pid}/outputs/dub_v1.mp4",
            sha256=out_sha, size_bytes=out_mp4.stat().st_size, width=640, height=360, duration_sec=2.0,
            derived_from_asset_id=src_ast["id"], conn=conn,
        )
        conn.execute(
            """
            INSERT INTO jobs(
                id, project_id, title, operation, status, progress,
                stage_code, stage_params_json, stage_text, steps_json, spec_json,
                shots_json, dispatch_id, state_revision, media_revision, output_asset_id, created_at, updated_at
            ) VALUES (?, ?, 'Dub V1', 'screen_dub', 'awaiting_review', 100,
                      'AWAITING_REVIEW', '{}', 'Reviewing v2', '[]', ?, '[]', 'd-dub', 2, 1, ?, ?, ?)
            """,
            (jid, pid, f'{{"source_asset_id":"{src_ast["id"]}"}}', out_ast["id"], now, now),
        )
        job_row = repo.get_job_raw(jid, conn)
        assert job_row is not None
        # Missing screen_dub_publications row -> MUST raise 409 RELEASE_NOT_READY!
        with pytest.raises(ApiError) as exc_forged:
            verify_publishable_release(conn, cfg.data_dir, job_row, expected_media_revision=1)
        assert exc_forged.value.code == "RELEASE_NOT_READY"

        # Recording authoritative screen_dub_publications row makes v1 publishable even while job is awaiting_review for v2!
        record_screen_dub_publication(
            conn,
            asset_id=out_ast["id"],
            job_id=jid,
            project_id=pid,
            source_asset_id=src_ast["id"],
            media_revision=1,
            thumbnail_asset_id=None,
        )
        verified = verify_publishable_release(conn, cfg.data_dir, job_row, expected_media_revision=1)
        assert verified["asset_id"] == out_ast["id"]
        assert verified["sha256"] == out_sha

        # Wrong media_revision -> MEDIA_REVISION_MISMATCH
        with pytest.raises(ApiError) as exc_rev:
            verify_publishable_release(conn, cfg.data_dir, job_row, expected_media_revision=2)
        assert exc_rev.value.code == "MEDIA_REVISION_MISMATCH"

    # 2. Copywriter cascade: Gemini -> OpenAI -> deterministic template + strict Unicode clamping & dedup
    gem_ok = MagicMock()
    gem_ok.generate_json.return_value = (
        {
            "title": "这是一段超过三十个字符限制的超级长标题用来测试自动截断功能是否准确无误",
            "description": "蓝调灯塔烟火短片",
            "hashtags": ["#AI电影", "ai电影", " 治愈短片 ", "#灯塔", "海边", "夜景", "多余第六个"],
        },
        "gemini-3.5-flash",
    )
    vp_mock = MagicMock()
    copy_gem = draft_douyin_copy({"title": "灯塔", "operation": "new_film", "actual_duration": 120.0, "spec": {}}, gem_ok, vp_mock)
    assert copy_gem["writer_used"] == "gemini"
    assert len(copy_gem["title"]) <= 30
    assert len(copy_gem["hashtags"]) == 5
    assert all(not tag.startswith("#") for tag in copy_gem["hashtags"])
    assert copy_gem["hashtags"][0] == "AI电影"
    assert "ai电影" not in copy_gem["hashtags"]

    # Fallback to template when both Gemini & OpenAI fail
    gem_fail = MagicMock()
    gem_fail.generate_json.side_effect = RuntimeError("no gemini")
    vp_fail = MagicMock()
    vp_fail.chat_json.side_effect = RuntimeError("no openai")
    copy_tpl = draft_douyin_copy({"title": "海边旧灯塔的最后一场烟火", "operation": "new_film", "actual_duration": 120.0, "spec": {}}, gem_fail, vp_fail)
    assert copy_tpl["writer_used"] == "template"
    assert 1 <= len(copy_tpl["title"]) <= 30
    assert 1 <= len(copy_tpl["hashtags"]) <= 5

    # 3. 9:16 Safe-area packaging for wide 21:9, tall 4:5, and vertical 9:16 passthrough + disk-low preflight
    wide_mp4 = _make_mp4(tmp_path / "wide_21_9.mp4", duration=1.5, width=1008, height=432, with_audio=True)
    tall_mp4 = _make_mp4(tmp_path / "tall_4_5.mp4", duration=1.5, width=480, height=600, with_audio=False)
    vert_mp4 = _make_mp4(tmp_path / "vert_9_16.mp4", duration=1.5, width=360, height=640, with_audio=True)

    wide_out = package_video_for_douyin(wide_mp4, tmp_path / "out_wide.mp4", framing="letterbox_9_16", data_dir=cfg.data_dir)
    info_w = probe_av_streams(wide_out)
    assert info_w["valid_video"] is True and (info_w["width"], info_w["height"]) == (1080, 1920)
    assert info_w["has_audio"] is True

    tall_out = package_video_for_douyin(tall_mp4, tmp_path / "out_tall.mp4", framing="letterbox_9_16", data_dir=cfg.data_dir)
    info_t = probe_av_streams(tall_out)
    assert info_t["valid_video"] is True and (info_t["width"], info_t["height"]) == (1080, 1920)

    # Vertical 9:16 passes through read-only without re-encoding
    vert_out = package_video_for_douyin(vert_mp4, tmp_path / "out_vert.mp4", framing="letterbox_9_16", data_dir=cfg.data_dir)
    assert vert_out == vert_mp4
    assert not (tmp_path / "out_vert.mp4").exists()

    # Disk-low preflight MUST fail cleanly with DOUYIN_DISK_LOW
    with patch("shutil.disk_usage", return_value=(1000, 999, 1024)):
        with pytest.raises(PackageError) as exc_disk:
            package_video_for_douyin(wide_mp4, tmp_path / "out_lowdisk.mp4", framing="letterbox_9_16", data_dir=cfg.data_dir)
        assert exc_disk.value.code == "DOUYIN_DISK_LOW"


def test_subprocess_ipc_security_handshake_and_watchdog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Task 3: Scrubbed env, PNG artifact validation, protocol v1 pre-click handshake,
    oversized/malformed line abort, and stdin-EOF watchdog containment."""
    import json
    import subprocess
    import sys
    import time
    from visionflow.publishing.douyin.adapter import SubprocessDouyinAdapter, WorkerCallbacks
    from visionflow.publishing.douyin.runtime import build_scrubbed_worker_env, validate_artifact_png

    # 1. Scrubbed env MUST strip VisionFlow & AI provider secrets
    monkeypatch.setenv("VF_ACCESS_TOKEN", "top-secret-token")
    monkeypatch.setenv("VF_GEMINI_API_KEYS", "secret-gemini-key")
    monkeypatch.setenv("VF_VIDEO_API_KEY", "secret-video-key")
    env = build_scrubbed_worker_env()
    assert "VF_ACCESS_TOKEN" not in env
    assert "VF_GEMINI_API_KEYS" not in env
    assert "VF_VIDEO_API_KEY" not in env
    assert env.get("TZ") == "Asia/Shanghai"

    # 2. PNG validation rejects bad magic, oversized files, and traversal outside root
    root = tmp_path / "artifacts"
    root.mkdir()
    good_png = root / "ok.png"
    good_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    assert validate_artifact_png(good_png, root) == good_png.resolve()

    bad_magic = root / "fake.png"
    bad_magic.write_bytes(b"NOT_A_PNG_FILE")
    with pytest.raises(ValueError):
        validate_artifact_png(bad_magic, root)

    big_png = root / "big.png"
    big_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 1024)
    with pytest.raises(ValueError):
        validate_artifact_png(big_png, root, max_bytes=128)

    outside = tmp_path / "outside.png"
    outside.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
    with pytest.raises(ValueError):
        validate_artifact_png(outside, root)

    # 3. Real subprocess IPC handshake (authorized vs abort vs malformed/oversized)
    mock_worker = tmp_path / "mock_worker.py"
    mock_worker.write_text(
        """
import json, os, sys
req_path = sys.argv[sys.argv.index("--request") + 1]
req = json.loads(open(req_path, "r", encoding="utf-8").read())
mode = req.get("test_case", "ok")
assert "VF_ACCESS_TOKEN" not in os.environ, "Secret leaked into worker env!"
if mode == "oversized":
    print(json.dumps({"v": 1, "seq": 1, "event": "stage", "pad": "x" * 20000}), flush=True)
    sys.exit(0)
if mode == "malformed":
    print("{bad json line", flush=True)
    sys.exit(0)
print(json.dumps({"v": 1, "seq": 1, "event": "stage", "stage_code": "DOUYIN_UPLOADING_VIDEO", "progress": 50}), flush=True)
print(json.dumps({"v": 1, "seq": 2, "event": "submit_ready"}), flush=True)
line = sys.stdin.readline()
cmd = json.loads(line).get("cmd") if line else "abort"
if cmd == "submit_authorized":
    print(json.dumps({"v": 1, "seq": 3, "event": "publish_succeeded", "remote_item_id": "dy_item_99"}), flush=True)
else:
    print(json.dumps({"v": 1, "seq": 3, "event": "error", "error_code": "PUBLISH_CANCELLED", "has_screenshot": False}), flush=True)
""",
        encoding="utf-8",
    )

    adapter = SubprocessDouyinAdapter(worker_cmd_override=[sys.executable, str(mock_worker)])

    # 3a. Authorized publish succeeds and captures worker_pid
    seen_stages: list[tuple[str, int]] = []
    seen_pids: list[int] = []
    res_ok = adapter.run_operation(
        operation="publish",
        request_payload={"operation": "publish", "test_case": "ok"},
        request_dir=tmp_path / "req_ok",
        timeout_sec=15,
        callbacks=WorkerCallbacks(
            on_spawn=lambda pid, pgid: seen_pids.append(pid),
            on_stage=lambda sc, prog: seen_stages.append((sc, prog)),
            on_submit_ready=lambda: True,
        ),
    )
    assert res_ok.ok is True
    assert res_ok.event == "publish_succeeded"
    assert res_ok.remote_item_id == "dy_item_99"
    assert seen_stages == [("DOUYIN_UPLOADING_VIDEO", 50)]
    assert len(seen_pids) == 1 and seen_pids[0] > 0

    # 3b. Pre-click abort rejects click cleanly
    res_abort = adapter.run_operation(
        operation="publish",
        request_payload={"operation": "publish", "test_case": "ok"},
        request_dir=tmp_path / "req_abort",
        timeout_sec=15,
        callbacks=WorkerCallbacks(on_submit_ready=lambda: False),
    )
    assert res_abort.ok is False
    assert res_abort.error_code == "PUBLISH_CANCELLED"

    # 3c. Oversized / malformed JSON line fails closed
    res_over = adapter.run_operation(
        operation="publish",
        request_payload={"operation": "publish", "test_case": "oversized"},
        request_dir=tmp_path / "req_over",
        timeout_sec=15,
    )
    assert res_over.ok is False and res_over.error_code == "DOUYIN_UPLOAD_FAILED"

    res_bad = adapter.run_operation(
        operation="publish",
        request_payload={"operation": "publish", "test_case": "malformed"},
        request_dir=tmp_path / "req_bad",
        timeout_sec=15,
    )
    assert res_bad.ok is False and res_bad.error_code == "DOUYIN_UPLOAD_FAILED"

    # 4. Stdin-EOF orphan watchdog in real worker_cli terminates child promptly when parent pipe closes!
    # P1 #1: Isolate child into its own session/process-group so POSIX killpg NEVER targets pytest's group!
    popen_kw: dict[str, Any] = {"start_new_session": True} if os.name != "nt" else {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    probe_proc = subprocess.Popen(
        [sys.executable, "-m", "visionflow.publishing.douyin.worker_cli", "--watchdog-self-test"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **popen_kw,
    )
    assert probe_proc.stdout is not None and probe_proc.stdin is not None
    ready_line = probe_proc.stdout.readline().decode("utf-8", errors="replace").strip()
    assert ready_line == "WATCHDOG_ARMED"
    t0 = time.monotonic()
    probe_proc.stdin.close()
    rc = probe_proc.wait(timeout=5)
    assert rc != 0
    assert (time.monotonic() - t0) < 4.0


def test_publish_manager_state_machine_fences_identity_and_recovery(tmp_path: Path) -> None:
    """Task 4: Pre-click fence, cancel vs auth race, quiescence guard on negative reconcile,
    re-auth identity mismatch preserving credentials, schedule expiry before CAS,
    verification_required account degradation, and startup orphan recovery + GC."""
    import threading
    import time
    from datetime import datetime, timedelta, timezone
    from visionflow.errors import ApiError
    from visionflow.jobs.events import EventBus
    from visionflow.media.thumbnails import file_sha256
    from visionflow.publishing.douyin.adapter import WorkerCallbacks, WorkerResult
    from visionflow.publishing.manager import PublishManager

    cfg = AppConfig(data_dir=tmp_path / "task4_data", access_token="tok-t4", douyin_enabled=True)
    app = create_app(cfg, start_worker=False)
    repo = app.state.repo
    bus = EventBus()

    # Seed project + verified cinema job
    prj = repo.create_project(project_type="cinema", title="Manager Fence Film")
    pid = prj["id"]
    out_mp4 = _make_mp4(cfg.projects_dir / pid / "outputs" / "film_v1.mp4", duration=2.0, width=640, height=360)
    out_sha = file_sha256(out_mp4)
    now = utc_now_iso()
    jid = new_id("job")
    with repo.db.transaction() as conn:
        ast = repo.create_asset(
            project_id=pid, kind="final_video", role="media", name="film_v1.mp4",
            mime_type="video/mp4", rel_path=f"projects/{pid}/outputs/film_v1.mp4",
            sha256=out_sha, size_bytes=out_mp4.stat().st_size, width=640, height=360, duration_sec=2.0, conn=conn,
        )
        conn.execute(
            """
            INSERT INTO jobs(
                id, project_id, title, operation, cinema_mode, status, progress,
                stage_code, stage_params_json, stage_text, steps_json, spec_json,
                shots_json, dispatch_id, state_revision, media_revision, output_asset_id, created_at, updated_at
            ) VALUES (?, ?, 'Film V1', 'new_film', 'native_extend', 'done', 100,
                      'DONE', '{}', 'Done', '[]', '{}', '[]', 'd-1', 1, 1, ?, ?, ?)
            """,
            (jid, pid, ast["id"], now, now),
        )

    class _FakeAdapter:
        def __init__(self) -> None:
            self.behavior: str = "login_uid1"
            self.gate_hit = threading.Event()
            self.gate_release = threading.Event()
            self.auth_checked = threading.Event()
            self.last_auth_decision: bool | None = None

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
            if cb.on_spawn:
                cb.on_spawn(999999, 999999)
            if operation == "login":
                qr_p = Path(request_payload["qr_path"])
                qr_p.parent.mkdir(parents=True, exist_ok=True)
                qr_p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
                if cb.on_qr_ready:
                    cb.on_qr_ready()
                st_out = Path(request_payload["storage_output_path"])
                st_out.parent.mkdir(parents=True, exist_ok=True)
                uid = "uid_alpha" if self.behavior in ("login_uid1", "login_uid1_dup") else "uid_beta"
                st_out.write_text(f'{{"cookies":[{{"name":"sid","value":"{uid}"}}]}}', encoding="utf-8")
                return WorkerResult(ok=True, event="login_succeeded", platform_uid=uid, platform_nickname=f"Nick_{uid}", terminated=True)

            if operation == "publish":
                if self.behavior == "crash_before_auth":
                    return WorkerResult(ok=False, event="error", error_code="DOUYIN_UPLOAD_FAILED", authorized=False, terminated=True)
                if self.behavior == "verify_pre_auth":
                    shot = Path(request_payload["screenshot_path"])
                    shot.parent.mkdir(parents=True, exist_ok=True)
                    shot.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 40)
                    return WorkerResult(ok=False, event="verification_required", error_code="DOUYIN_VERIFICATION_REQUIRED", has_screenshot=True, authorized=False, terminated=True)
                if self.behavior == "wait_for_cancel_before_auth":
                    self.gate_hit.set()
                    self.gate_release.wait(timeout=5.0)
                    allow = cb.on_submit_ready() if cb.on_submit_ready else False
                    self.last_auth_decision = allow
                    self.auth_checked.set()
                    if not allow:
                        return WorkerResult(ok=False, event="error", error_code="PUBLISH_CANCELLED", authorized=False, terminated=True)
                    return WorkerResult(ok=True, event="publish_succeeded", authorized=True, terminated=True)
                if self.behavior == "crash_after_auth_unterminated":
                    allow = cb.on_submit_ready() if cb.on_submit_ready else False
                    self.last_auth_decision = bool(allow)
                    self.auth_checked.set()
                    assert bool(allow) is True
                    return WorkerResult(ok=False, event="error", error_code="NEEDS_RECONCILIATION", authorized=True, terminated=False)
                if self.behavior == "verify_post_auth":
                    allow = cb.on_submit_ready() if cb.on_submit_ready else False
                    self.last_auth_decision = bool(allow)
                    self.auth_checked.set()
                    assert bool(allow) is True
                    shot = Path(request_payload["screenshot_path"])
                    shot.parent.mkdir(parents=True, exist_ok=True)
                    shot.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 40)
                    return WorkerResult(ok=False, event="verification_required", error_code="NEEDS_RECONCILIATION", has_screenshot=True, authorized=True, terminated=True)
                if self.behavior == "schedule_expire_at_auth":
                    # Expire schedule_at RIGHT BEFORE pre-CAS on_submit_ready() while status is 'uploading'!
                    exp_now = (datetime.now(timezone.utc) + timedelta(minutes=10)).replace(second=0, microsecond=0).strftime("%Y-%m-%dT%H:%M:00Z")
                    with repo.db.transaction() as conn:
                        conn.execute("UPDATE publish_jobs SET schedule_at = ? WHERE status = 'uploading'", (exp_now,))
                    allow = cb.on_submit_ready() if cb.on_submit_ready else False
                    self.last_auth_decision = bool(allow)
                    self.auth_checked.set()
                    assert bool(allow) is False
                    return WorkerResult(ok=False, event="error", error_code="PUBLISH_CANCELLED", authorized=False, terminated=True)
                if self.behavior == "publish_identity_mismatch":
                    return WorkerResult(ok=False, event="error", error_code="ACCOUNT_IDENTITY_MISMATCH", authorized=False, terminated=True)
                allow = cb.on_submit_ready() if cb.on_submit_ready else False
                self.last_auth_decision = bool(allow)
                if allow:
                    return WorkerResult(ok=True, event="publish_succeeded", remote_item_id="dy_1", authorized=True, terminated=True)
                return WorkerResult(ok=False, event="error", error_code="PUBLISH_CANCELLED", authorized=False, terminated=True)
            return WorkerResult(ok=True, event="verify_result", account_status="ready", platform_uid="uid_alpha", terminated=True)

    fake = _FakeAdapter()
    mgr = PublishManager(cfg, repo, bus, owner_id=app.state.worker.owner_id, adapter=fake, enabled=True)

    def _wait_login(sid: str) -> dict[str, Any]:
        for _ in range(100):
            s = mgr.get_login_session(sid)
            if s["status"] in ("succeeded", "failed", "expired", "cancelled"):
                return s
            time.sleep(0.02)
        raise AssertionError("login session did not finish")

    def _wait_pub(pub_id: str) -> dict[str, Any]:
        for _ in range(150):
            r = repo.get_publish_job_raw(pub_id)
            assert r is not None
            if r["status"] in ("done", "failed", "cancelled", "needs_reconciliation"):
                return r
            time.sleep(0.02)
        raise AssertionError("publish job did not finish")

    def _make_pub(acc_id: str, mode: str = "draft", schedule_at: str | None = None) -> str:
        pub_id = new_id("pub")
        with repo.db.transaction() as conn:
            repo.insert_publish_job(
                {
                    "id": pub_id,
                    "platform": "douyin",
                    "project_id": pid,
                    "source_job_id": jid,
                    "source_media_revision": 1,
                    "source_asset_id": ast["id"],
                    "source_asset_sha256": out_sha,
                    "account_id": acc_id,
                    "account_label": "Alpha",
                    "expected_platform_uid": "uid_alpha",
                    "mode": mode,
                    "schedule_at": schedule_at,
                    "framing": "original",
                    "title": "Test",
                    "description": "Desc",
                    "hashtags": ["AI"],
                    "status": "queued",
                    "progress": 0,
                    "stage_code": "QUEUED",
                    "dispatch_id": new_id("disp"),
                },
                conn=conn,
            )
        return pub_id

    try:
        # 1. Bind uid_alpha -> succeeds; duplicate new bind -> clean upsert (same account_id); re-auth with uid_beta -> ACCOUNT_IDENTITY_MISMATCH preserving original storage!
        fake.behavior = "login_uid1"
        s1 = mgr.start_login_session(label="Alpha")
        r1 = _wait_login(s1["id"])
        assert r1["status"] == "succeeded" and r1["account_id"] is not None
        acc_id = r1["account_id"]
        acc_row = repo.get_publish_account_raw(acc_id)
        assert acc_row is not None
        orig_storage = (cfg.data_dir / acc_row["storage_rel_path"]).read_text(encoding="utf-8")
        assert "uid_alpha" in orig_storage

        # Duplicate new bind with same uid_alpha -> upserts same acc_id (no duplicate row)
        fake.behavior = "login_uid1_dup"
        s_dup = mgr.start_login_session(label="Alpha Updated")
        r_dup = _wait_login(s_dup["id"])
        assert r_dup["status"] == "succeeded" and r_dup["account_id"] == acc_id
        assert len(repo.list_publish_accounts_raw()) == 1

        # Re-auth targeting acc_id with wrong uid_beta -> ACCOUNT_IDENTITY_MISMATCH & original storage preserved!
        fake.behavior = "login_uid2"
        s_bad = mgr.start_login_session(account_id=acc_id)
        r_bad = _wait_login(s_bad["id"])
        assert r_bad["status"] == "failed" and r_bad["error_code"] == "ACCOUNT_IDENTITY_MISMATCH"
        assert (cfg.data_dir / acc_row["storage_rel_path"]).read_text(encoding="utf-8") == orig_storage

        # 2. Pre-auth verification_required -> failed + diagnostic screenshot + account degraded to needs_verification
        fake.behavior = "verify_pre_auth"
        p_ver = _make_pub(acc_id)
        mgr.enqueue_publish(p_ver)
        done_ver = _wait_pub(p_ver)
        assert done_ver["status"] == "failed" and done_ver["error_code"] == "DOUYIN_VERIFICATION_REQUIRED"
        assert done_ver["screenshot_rel_path"] is not None
        assert repo.get_publish_account_raw(acc_id)["status"] == "needs_verification"
        # Restore account ready
        repo.update_publish_account_status(acc_id, status="ready")

        # 3. Cancel racing pre-click auth: cancel wins -> worker gets abort, never submits!
        fake.behavior = "wait_for_cancel_before_auth"
        fake.gate_hit.clear()
        fake.gate_release.clear()
        fake.auth_checked.clear()
        p_can = _make_pub(acc_id)
        mgr.enqueue_publish(p_can)
        assert fake.gate_hit.wait(timeout=5.0)
        cancelled_dto = mgr.cancel_publish(p_can)
        assert cancelled_dto["status"] == "cancelled"
        fake.gate_release.set()
        assert fake.auth_checked.wait(timeout=5.0)
        done_can = _wait_pub(p_can)
        assert done_can["status"] == "cancelled"
        assert fake.last_auth_decision is False

        # 4. Schedule valid at enqueue & prepare, expiring right BEFORE pre-CAS -> aborted with DOUYIN_SCHEDULE_EXPIRED (zero click!)
        fake.behavior = "schedule_expire_at_auth"
        sched_iso = (datetime.now(timezone.utc) + timedelta(minutes=130)).replace(second=0, microsecond=0).strftime("%Y-%m-%dT%H:%M:00Z")
        p_sched = _make_pub(acc_id, mode="scheduled", schedule_at=sched_iso)
        mgr.enqueue_publish(p_sched)
        done_sched = _wait_pub(p_sched)
        assert done_sched["status"] == "failed" and done_sched["error_code"] == "DOUYIN_SCHEDULE_EXPIRED"

        # 4b. Publish-time account identity mismatch fails pre-auth cleanly with ACCOUNT_IDENTITY_MISMATCH
        fake.behavior = "publish_identity_mismatch"
        p_mis = _make_pub(acc_id)
        mgr.enqueue_publish(p_mis)
        done_mis = _wait_pub(p_mis)
        assert done_mis["status"] == "failed" and done_mis["error_code"] == "ACCOUNT_IDENTITY_MISMATCH"

        # 5. Crash after submit_authorized with unterminated worker -> needs_reconciliation & quiescence blocks confirmed_not_published!
        fake.behavior = "crash_after_auth_unterminated"
        p_rec = _make_pub(acc_id)
        mgr.enqueue_publish(p_rec)
        done_rec = _wait_pub(p_rec)
        assert done_rec["status"] == "needs_reconciliation"
        # Simulate uncertain/still-active worker (worker_terminated_at NULL, quiescence_deadline in future)
        with repo.db.transaction() as conn:
            conn.execute(
                "UPDATE publish_jobs SET worker_terminated_at = NULL, quiescence_deadline = ? WHERE id = ?",
                (time.time() + 3600.0, p_rec),
            )
        from unittest.mock import patch
        with patch("visionflow.publishing.manager.is_verified_worker_pid_alive", return_value=True):
            with pytest.raises(ApiError) as exc_active:
                mgr.reconcile_publish(p_rec, "confirmed_not_published", note="checked")
            assert exc_active.value.code == "PUBLISH_WORKER_STILL_ACTIVE"
        # Once worker confirmed dead -> confirmed_not_published succeeds and unlocks new publish!
        with patch("visionflow.publishing.manager.is_verified_worker_pid_alive", return_value=False):
            reconciled = mgr.reconcile_publish(p_rec, "confirmed_not_published", note="not on douyin")
        assert reconciled["status"] == "failed" and reconciled["error_code"] == "RECONCILED_NOT_PUBLISHED"
        assert reconciled["reconcile_outcome"] == "confirmed_not_published"

        # 6. Post-auth verification_required -> needs_reconciliation (NEVER downgraded to failed!) + account needs_verification
        fake.behavior = "verify_post_auth"
        p_pv = _make_pub(acc_id)
        mgr.enqueue_publish(p_pv)
        done_pv = _wait_pub(p_pv)
        assert done_pv["status"] == "needs_reconciliation"
        assert done_pv["screenshot_rel_path"] is not None
        assert repo.get_publish_account_raw(acc_id)["status"] == "needs_verification"
        # Positive reconciliation finalizes done
        done_pos = mgr.reconcile_publish(p_pv, "confirmed_published", note="found in drafts")
        assert done_pos["status"] == "done" and done_pos["reconcile_outcome"] == "confirmed_published"

        # 7. Startup orphan convergence + orphan credential file GC
        orphan_cred = cfg.douyin_secrets_dir / "acc_orphan_stale.json"
        orphan_cred.write_text("{}", encoding="utf-8")
        p_sub = _make_pub(acc_id)
        p_upl = _make_pub(acc_id) if False else None  # unique index allows 1 unresolved per triple; test separately!
        with repo.db.transaction() as conn:
            conn.execute("UPDATE publish_jobs SET status = 'submitting', authorized_at = ?, quiescence_deadline = ? WHERE id = ?", (time.time() - 5, time.time() + 100, p_sub))
        mgr.converge_orphaned_publishes_and_gc()
        assert repo.get_publish_job_raw(p_sub)["status"] == "needs_reconciliation"
        assert not orphan_cred.exists()
        # Reconcile p_sub and test uploading orphan -> failed / WORKER_INTERRUPTED
        with repo.db.transaction() as conn:
            conn.execute("UPDATE publish_jobs SET worker_terminated_at = ? WHERE id = ?", (time.time(), p_sub))
        mgr.reconcile_publish(p_sub, "confirmed_not_published")
        p_upl2 = _make_pub(acc_id)
        with repo.db.transaction() as conn:
            conn.execute("UPDATE publish_jobs SET status = 'uploading' WHERE id = ?", (p_upl2,))
        mgr.converge_orphaned_publishes_and_gc()
        r_upl2 = repo.get_publish_job_raw(p_upl2)
        assert r_upl2["status"] == "failed" and r_upl2["error_code"] == "WORKER_INTERRUPTED"
    finally:
        mgr.shutdown()


def test_publish_api_auth_idempotency_precedence_and_sse(tmp_path: Path) -> None:
    """Task 5: 3-state auth matrix, cookie CSRF 403, unauthenticated 401, schedule minute-alignment,
    replay-before-clock-validation, duplicate-conflict-before-account-ready precedence,
    screen_dub pinned v1 provenance, private field stripping, screenshot auth, and SSE snapshot/events."""
    import json
    import time
    import uuid
    from datetime import datetime, timedelta, timezone
    from unittest.mock import patch
    from visionflow.db.database import record_screen_dub_publication
    from visionflow.media.thumbnails import file_sha256
    from visionflow.publishing.douyin.adapter import WorkerCallbacks, WorkerResult

    # --- A. auth_required=False MUST fail closed even when douyin_enabled=True ---
    cfg_noauth = AppConfig(data_dir=tmp_path / "noauth", access_token="", douyin_enabled=True)
    app_noauth = create_app(cfg_noauth, start_worker=False)
    cl_noauth = TestClient(app_noauth)
    r_cap0 = cl_noauth.get("/api/publish/capabilities")
    assert r_cap0.status_code == 200
    cap0 = r_cap0.json()
    assert cap0["effective_enabled"] is False
    assert cap0["auth_configured"] is False
    assert cap0["playwright_available"] is False
    assert cap0["disabled_reason"] == "AUTH_REQUIRED"
    assert cl_noauth.get("/api/publish/accounts").status_code == 503
    assert cl_noauth.get("/api/publish/accounts").json()["code"] == "DOUYIN_AUTH_REQUIRED"
    assert cl_noauth.get("/api/publish/jobs").status_code == 503
    assert cl_noauth.post("/api/publish/douyin/login-sessions", json={}).status_code == 503

    # Verify SSE snapshot suppresses publish_accounts & publish_jobs when auth_required=False
    snap_noauth = app_noauth.state.build_snapshot()
    assert snap_noauth["publish_capabilities"]["effective_enabled"] is False
    assert "publish_accounts" not in snap_noauth
    assert "publish_jobs" not in snap_noauth

    # --- B. auth_required=True, douyin_enabled=False -> read/reconcile/delete allowed, execution 503 DOUYIN_DISABLED ---
    cfg_dis = AppConfig(data_dir=tmp_path / "disabled", access_token="tok-dis", douyin_enabled=False)
    app_dis = create_app(cfg_dis, start_worker=False)
    cl_dis = TestClient(app_dis)
    hdrs_dis = {"Authorization": "Bearer tok-dis"}
    assert cl_dis.get("/api/publish/capabilities").status_code == 401
    cap_dis = cl_dis.get("/api/publish/capabilities", headers=hdrs_dis).json()
    assert cap_dis["effective_enabled"] is False and cap_dis["disabled_reason"] == "FEATURE_DISABLED"
    assert cl_dis.get("/api/publish/accounts", headers=hdrs_dis).status_code == 200
    assert cl_dis.get("/api/publish/jobs", headers=hdrs_dis).status_code == 200
    r_login_dis = cl_dis.post("/api/publish/douyin/login-sessions", headers=hdrs_dis, json={})
    assert r_login_dis.status_code == 503 and r_login_dis.json()["code"] == "DOUYIN_DISABLED"

    # --- C. Full enabled flow with cookie CSRF, idempotency replay, precedence, and provenance ---
    cfg = AppConfig(data_dir=tmp_path / "full", access_token="tok-full", douyin_enabled=True)
    app = create_app(cfg, start_worker=False)

    class _NoopAdapter:
        def run_operation(self, *, operation, request_payload, request_dir, timeout_sec, callbacks=None, cancel_event=None):
            return WorkerResult(ok=True, event="verify_result", account_status="ready", platform_uid="uid_full_1", terminated=True)

    app.state.publish_manager.adapter = _NoopAdapter()
    cl = TestClient(app)
    hdrs = {"Authorization": "Bearer tok-full"}

    # Login via cookie to test same-origin CSRF enforcement (403 on cross-origin Origin)
    assert cl.post("/api/auth/login", json={"token": "tok-full"}).status_code == 200
    r_csrf = cl.post("/api/publish/douyin/login-sessions", headers={"Origin": "https://evil.example"}, json={})
    assert r_csrf.status_code == 403

    # Seed verified screen_dub v1 (with job back in awaiting_review for v2) + ready account
    prj = cl.post("/api/projects", headers=hdrs, json={"type": "screen_dub", "title": "Dub Pub"}).json()
    pid = prj["id"]
    src_mp4 = _make_mp4(cfg.projects_dir / pid / "src.mp4", duration=2.0, width=640, height=360, color="0x112233")
    out_mp4 = _make_mp4(cfg.projects_dir / pid / "outputs" / "v1.mp4", duration=2.0, width=640, height=360, color="0x336644")
    src_sha = file_sha256(src_mp4)
    out_sha = file_sha256(out_mp4)
    now = utc_now_iso()
    jid = new_id("job")
    repo = app.state.repo
    with repo.db.transaction() as conn:
        src_ast = repo.create_asset(
            project_id=pid, kind="source_video", role="media", name="src.mp4",
            mime_type="video/mp4", rel_path=f"projects/{pid}/src.mp4",
            sha256=src_sha, size_bytes=src_mp4.stat().st_size, width=640, height=360, duration_sec=2.0, conn=conn,
        )
        out_ast = repo.create_asset(
            project_id=pid, kind="final_video", role="media", name="v1.mp4",
            mime_type="video/mp4", rel_path=f"projects/{pid}/outputs/v1.mp4",
            sha256=out_sha, size_bytes=out_mp4.stat().st_size, width=640, height=360, duration_sec=2.0,
            derived_from_asset_id=src_ast["id"], conn=conn,
        )
        conn.execute(
            """
            INSERT INTO jobs(
                id, project_id, title, operation, status, progress,
                stage_code, stage_params_json, stage_text, steps_json, spec_json,
                shots_json, dispatch_id, state_revision, media_revision, output_asset_id, created_at, updated_at
            ) VALUES (?, ?, 'Dub Guide', 'screen_dub', 'awaiting_review', 100,
                      'AWAITING_REVIEW', '{}', 'Re-editing v2', '[]', ?, '[]', 'd-dub2', 2, 1, ?, ?, ?)
            """,
            (jid, pid, json.dumps({"source_asset_id": src_ast["id"]}), out_ast["id"], now, now),
        )
        acc = repo.upsert_publish_account(
            platform="douyin", label="Main DY", platform_uid="uid_full_1",
            platform_nickname="MainNick", storage_rel_path="secrets/douyin/acc_main.json", status="ready", conn=conn,
        )
        acc_id = acc["id"]
    (cfg.douyin_secrets_dir / "acc_main.json").write_text('{"cookies":[]}', encoding="utf-8")

    # Without screen_dub_publications row -> draft-copy and publish MUST fail 409 RELEASE_NOT_READY
    r_dc_bad = cl.post(f"/api/jobs/{jid}/publish/douyin/draft-copy", headers=hdrs, json={"media_revision": 1})
    assert r_dc_bad.status_code == 409 and r_dc_bad.json()["code"] == "RELEASE_NOT_READY"

    with repo.db.transaction() as conn:
        record_screen_dub_publication(
            conn, asset_id=out_ast["id"], job_id=jid, project_id=pid,
            source_asset_id=src_ast["id"], media_revision=1, thumbnail_asset_id=None,
        )

    # Draft-copy succeeds via template fallback when Gemini unconfigured
    r_dc = cl.post(f"/api/jobs/{jid}/publish/douyin/draft-copy", headers=hdrs, json={"media_revision": 1})
    assert r_dc.status_code == 200
    assert r_dc.json()["writer_used"] == "template"

    # Non-zero seconds in schedule_at -> 422 INVALID_SCHEDULE_TIME
    bad_sec_iso = (datetime.now(timezone.utc) + timedelta(hours=4)).replace(second=30, microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")
    r_bad_sec = cl.post(
        f"/api/jobs/{jid}/publish/douyin",
        headers=hdrs,
        json={
            "request_id": str(uuid.uuid4()),
            "media_revision": 1,
            "account_id": acc_id,
            "mode": "scheduled",
            "schedule_at": bad_sec_iso,
            "framing": "original",
            "title": "My Video",
            "description": "Desc",
            "hashtags": ["#AI"],
        },
    )
    assert r_bad_sec.status_code == 422 and r_bad_sec.json()["code"] == "INVALID_SCHEDULE_TIME"

    # Valid minute-aligned scheduled admission -> 202 Accepted with job_ids + publish_job_id + publish_job
    req_id_1 = str(uuid.uuid4())
    sched_utc = (datetime.now(timezone.utc) + timedelta(hours=3)).replace(second=0, microsecond=0).strftime("%Y-%m-%dT%H:%M:00Z")
    payload_1 = {
        "request_id": req_id_1,
        "media_revision": 1,
        "account_id": acc_id,
        "mode": "scheduled",
        "schedule_at": sched_utc,
        "framing": "original",
        "title": "My Video",
        "description": "Desc",
        "hashtags": ["#AI", "ai", "教程"],
    }
    r_pub1 = cl.post(f"/api/jobs/{jid}/publish/douyin", headers=hdrs, json=payload_1)
    assert r_pub1.status_code == 202
    body1 = r_pub1.json()
    pub_id = body1["publish_job_id"]
    assert body1["ok"] is True and body1["job_ids"] == [pub_id]
    assert body1["publish_job"]["hashtags"] == ["AI", "教程"]
    # Strict private-field strip check
    for forbidden in ("storage_rel_path", "packaged_rel_path", "screenshot_rel_path", "expected_platform_uid", "source_asset_sha256", "worker_pid"):
        assert forbidden not in body1["publish_job"]

    # R2-P1-02: Replaying exact UUID AFTER clock advances past schedule_at window MUST still return cached 202!
    future_now = datetime.fromisoformat(sched_utc.replace("Z", "+00:00")) - timedelta(minutes=10)
    with patch("visionflow.publishing.manager.datetime") as mock_dt:
        mock_dt.now.return_value = future_now
        mock_dt.fromisoformat.side_effect = datetime.fromisoformat
        r_replay = cl.post(f"/api/jobs/{jid}/publish/douyin", headers=hdrs, json=payload_1)
    assert r_replay.status_code == 202 and r_replay.json()["publish_job_id"] == pub_id

    # Same UUID with mutated payload -> 409 IDEMPOTENCY_CONFLICT
    r_idem_bad = cl.post(f"/api/jobs/{jid}/publish/douyin", headers=hdrs, json={**payload_1, "title": "Other"})
    assert r_idem_bad.status_code == 409 and r_idem_bad.json()["code"] == "IDEMPOTENCY_CONFLICT"

    # R2-P1-05: Move job to needs_reconciliation AND degrade account to needs_verification;
    # distinct UUID MUST return 409 PUBLISH_CONFLICT_UNRESOLVED (BEFORE ACCOUNT_NOT_READY)!
    pub_dir = cfg.projects_dir / pid / "publishes" / pub_id
    pub_dir.mkdir(parents=True, exist_ok=True)
    shot_file = pub_dir / "diagnostic.png"
    shot_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    with repo.db.transaction() as conn:
        conn.execute(
            "UPDATE publish_jobs SET status = 'needs_reconciliation', stage_code = 'NEEDS_RECONCILIATION', screenshot_rel_path = ?, worker_terminated_at = ? WHERE id = ?",
            (f"projects/{pid}/publishes/{pub_id}/diagnostic.png", time.time(), pub_id),
        )
        repo.update_publish_account_status(acc_id, status="needs_verification", conn=conn)

    r_prec = cl.post(f"/api/jobs/{jid}/publish/douyin", headers=hdrs, json={**payload_1, "request_id": str(uuid.uuid4()), "mode": "draft", "schedule_at": None})
    assert r_prec.status_code == 409 and r_prec.json()["code"] == "PUBLISH_CONFLICT_UNRESOLVED"

    # Diagnostic screenshot requires auth and serves image/png with Cache-Control: no-store
    cl_anon = TestClient(app)
    assert cl_anon.get(f"/api/publish/jobs/{pub_id}/screenshot").status_code == 401
    r_shot = cl.get(f"/api/publish/jobs/{pub_id}/screenshot", headers=hdrs)
    assert r_shot.status_code == 200 and r_shot.headers["content-type"].startswith("image/png")
    assert "no-store" in r_shot.headers.get("cache-control", "")

    # Account delete blocked while needs_reconciliation exists -> 409 ACCOUNT_BUSY
    r_del_busy = cl.delete(f"/api/publish/accounts/{acc_id}", headers=hdrs)
    assert r_del_busy.status_code == 409 and r_del_busy.json()["code"] == "ACCOUNT_BUSY"

    # Reconcile confirmed_not_published -> unlocks account deletion & succeeds!
    r_rec_ok = cl.post(f"/api/publish/jobs/{pub_id}/reconcile", headers=hdrs, json={"resolution": "confirmed_not_published", "note": "absent"})
    assert r_rec_ok.status_code == 200 and r_rec_ok.json()["status"] == "failed"

    # SSE snapshot includes publish_capabilities, publish_accounts (stripped), and publish_jobs (stripped)
    snap = app.state.build_snapshot()
    assert snap["publish_capabilities"]["effective_enabled"] is True
    assert len(snap["publish_accounts"]) == 1 and "storage_rel_path" not in snap["publish_accounts"][0]
    assert any(j["id"] == pub_id for j in snap["publish_jobs"])

    # Delete account succeeds cleanly and removes credential file
    r_del_ok = cl.delete(f"/api/publish/accounts/{acc_id}", headers=hdrs)
    assert r_del_ok.status_code == 200 and r_del_ok.json()["deleted_id"] == acc_id
    assert not (cfg.douyin_secrets_dir / "acc_main.json").exists()


def test_xhigh_gate_hardening_confirmation_identity_and_quiescence(tmp_path: Path) -> None:
    """Regression tests for xhigh audit findings:
    1. Worker confirmation MUST ignore user form text and enforce mode-specific URL/toast evidence.
    2. Identity extraction MUST reject mutable unique_id/short_id and require immutable sec_uid/uid/user_id.
    3. Adapter MUST report actual reaped termination status (never hardcoded True), and submitting orphans
       without worker_pid MUST NOT mark worker_terminated_at until quiescence_deadline."""
    import time
    from unittest.mock import patch
    from visionflow.errors import ApiError
    from visionflow.jobs.events import EventBus
    from visionflow.publishing.douyin.adapter import SubprocessDouyinAdapter, WorkerCallbacks
    from visionflow.publishing.douyin.worker_cli import (
        extract_immutable_uid_from_payload,
        match_mode_confirmation,
    )
    from visionflow.publishing.manager import PublishManager

    # 1. Mode-specific confirmation rules (never mistake form text or wrong mode toast for success!)
    upload_url = "https://creator.douyin.com/creator-micro/content/upload"
    assert match_mode_confirmation("draft", upload_url, upload_url, []) is False
    # Draft mode MUST NOT match immediate-only toast "发布成功"
    assert match_mode_confirmation("draft", upload_url, upload_url, ["发布成功"]) is False
    assert match_mode_confirmation("draft", upload_url, upload_url, ["暂存成功"]) is True
    assert match_mode_confirmation("draft", "https://creator.douyin.com/creator-micro/content/draft", upload_url, []) is True
    # Immediate/scheduled MUST NOT match draft toast or draft URL
    assert match_mode_confirmation("immediate", upload_url, upload_url, ["暂存成功"]) is False
    assert match_mode_confirmation("immediate", "https://creator.douyin.com/creator-micro/content/draft", upload_url, []) is False
    assert match_mode_confirmation("immediate", upload_url, upload_url, ["发布成功"]) is True
    assert match_mode_confirmation("scheduled", upload_url, upload_url, ["定时发布设置成功"]) is True
    assert match_mode_confirmation("scheduled", "https://creator.douyin.com/creator-micro/content/manage", upload_url, []) is True

    # 2. Immutable platform_uid extraction MUST reject mutable unique_id/short_id & missing status_code
    uid_mutable_only, _ = extract_immutable_uid_from_payload({"status_code": 0, "user": {"unique_id": "my_editable_handle", "short_id": "999", "nickname": "Alice"}})
    assert uid_mutable_only is None
    uid_missing_code, _ = extract_immutable_uid_from_payload({"data": {"user_info": {"sec_uid": "MS4wLjAB_stable", "nickname": "Alice"}}})
    assert uid_missing_code is None
    uid_immutable, nick = extract_immutable_uid_from_payload({"status_code": 0, "data": {"user_info": {"sec_uid": "MS4wLjAB_stable", "unique_id": "editable", "nickname": "Alice"}}})
    assert uid_immutable == "MS4wLjAB_stable" and nick == "Alice"

    # 3. Adapter MUST propagate terminate_process_group()==False into result.terminated==False!
    import sys
    mock_w = tmp_path / "mock_term.py"
    mock_w.write_text(
        """
import json, sys
print(json.dumps({"v": 1, "seq": 1, "event": "submit_ready"}), flush=True)
sys.stdin.readline()
print(json.dumps({"v": 1, "seq": 2, "event": "error", "error_code": "NEEDS_RECONCILIATION", "has_screenshot": False}), flush=True)
""",
        encoding="utf-8",
    )
    adapter = SubprocessDouyinAdapter(worker_cmd_override=[sys.executable, str(mock_w)])
    with patch("visionflow.publishing.douyin.adapter.terminate_process_group", return_value=False):
        res_unreaped = adapter.run_operation(
            operation="publish",
            request_payload={"operation": "publish"},
            request_dir=tmp_path / "req_unreaped",
            timeout_sec=10,
            callbacks=WorkerCallbacks(on_submit_ready=lambda: True),
        )
    assert res_unreaped.ok is False
    assert res_unreaped.authorized is True
    assert res_unreaped.terminated is False

    # 4. Submitting orphan WITHOUT persisted worker_pid MUST remain non-quiescent until quiescence_deadline!
    cfg = AppConfig(data_dir=tmp_path / "quiesce_data", access_token="tok-q", douyin_enabled=True)
    app = create_app(cfg, start_worker=False)
    repo = app.state.repo
    mgr = PublishManager(cfg, repo, EventBus(), owner_id="wrk_q", enabled=True)
    try:
        prj = repo.create_project(project_type="cinema", title="Quiesce Film")
        pid = prj["id"]
        now = utc_now_iso()
        jid = new_id("job")
        pub_id = new_id("pub")
        with repo.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO jobs(
                    id, project_id, title, operation, cinema_mode, status, progress,
                    stage_code, stage_params_json, stage_text, steps_json, spec_json,
                    shots_json, dispatch_id, state_revision, media_revision, created_at, updated_at
                ) VALUES (?, ?, 'Q', 'new_film', 'native_extend', 'done', 100,
                          'DONE', '{}', 'Done', '[]', '{}', '[]', 'dq', 1, 1, ?, ?)
                """,
                (jid, pid, now, now),
            )
            acc = repo.upsert_publish_account(
                platform="douyin", label="QAcc", platform_uid="uid_q_1",
                platform_nickname="Q", storage_rel_path="secrets/douyin/q.json", status="ready", conn=conn,
            )
            repo.insert_publish_job(
                {
                    "id": pub_id,
                    "platform": "douyin",
                    "project_id": pid,
                    "source_job_id": jid,
                    "source_media_revision": 1,
                    "source_asset_id": "ast_q",
                    "source_asset_sha256": "b" * 64,
                    "account_id": acc["id"],
                    "account_label": "QAcc",
                    "expected_platform_uid": "uid_q_1",
                    "mode": "immediate",
                    "schedule_at": None,
                    "framing": "original",
                    "title": "Q",
                    "description": "",
                    "hashtags": [],
                    "status": "submitting",
                    "progress": 90,
                    "stage_code": "DOUYIN_SUBMITTING",
                    "dispatch_id": "disp-q",
                    "worker_pid": None,
                    "authorized_at": time.time(),
                    "quiescence_deadline": time.time() + 600.0,
                },
                conn=conn,
            )
        mgr.converge_orphaned_publishes_and_gc()
        row = repo.get_publish_job_raw(pub_id)
        assert row is not None and row["status"] == "needs_reconciliation"
        assert row["worker_terminated_at"] is None
        with pytest.raises(ApiError) as exc_q:
            mgr.reconcile_publish(pub_id, "confirmed_not_published")
        assert exc_q.value.code == "PUBLISH_WORKER_STILL_ACTIVE"
    finally:
        mgr.shutdown()


def test_douyin_login_qrconnect_cookies_and_verification_helpers() -> None:
    """TDD regression for real creator.douyin.com QR login flow:
    1. classify_qrconnect_payload recognizes new/scanned/confirmed/refused/expired and risk verification.
    2. is_creator_logged_in_url covers all /creator-micro/* routes while excluding login/passport pages.
    3. has_creator_auth_cookie detects valid session cookies on douyin.com.
    4. extract_immutable_uid_from_payload ignores error status_code!=0 and supports user_profile/sec_user_id."""
    from visionflow.publishing.douyin.worker_cli import (
        classify_qrconnect_payload,
        extract_immutable_uid_from_payload,
        has_creator_auth_cookie,
        is_creator_logged_in_url,
    )

    assert classify_qrconnect_payload({"data": {"status": "new", "error_code": 0}}) == {
        "status": "new",
        "verify_required": False,
        "redirect_url": None,
    }
    assert classify_qrconnect_payload({"data": {"status": "scanned", "error_code": 0}})["status"] == "scanned"
    confirmed = classify_qrconnect_payload(
        {
            "data": {
                "status": "confirmed",
                "error_code": 0,
                "redirect_url": "https://creator.douyin.com/creator-micro/data/stats/overview",
            }
        }
    )
    assert confirmed["status"] == "confirmed"
    assert confirmed["verify_required"] is False
    assert confirmed["redirect_url"] == "https://creator.douyin.com/creator-micro/data/stats/overview"

    # Untrusted redirect host must be ignored
    evil_redir = classify_qrconnect_payload(
        {"data": {"status": "confirmed", "error_code": 0, "redirect_url": "https://evil.example/steal"}}
    )
    assert evil_redir["redirect_url"] is None

    # Risk verification / SMS challenge must be surfaced as verify_required=True
    risk = classify_qrconnect_payload(
        {"data": {"status": "confirmed", "error_code": 1105, "verify_decision": "{\"type\":\"sms\"}", "description": "请完成安全验证"}}
    )
    assert risk["verify_required"] is True

    # Logged-in URL detection covers all /creator-micro/ sub-routes, never login/passport
    assert is_creator_logged_in_url("https://creator.douyin.com/creator-micro/home") is True
    assert is_creator_logged_in_url("https://creator.douyin.com/creator-micro/data/stats/overview") is True
    assert is_creator_logged_in_url("https://creator.douyin.com/") is False
    assert is_creator_logged_in_url("https://creator.douyin.com/passport/web/login") is False

    # Auth cookie detection
    assert has_creator_auth_cookie([{"name": "ttwid", "value": "abc", "domain": ".douyin.com"}]) is False
    assert has_creator_auth_cookie([{"name": "sessionid", "value": "nonempty", "domain": ".douyin.com"}]) is True
    assert has_creator_auth_cookie([{"name": "sessionid", "value": "nonempty", "domain": "other.example"}]) is False

    # Non-zero status_code payload must not produce a fake uid; user_profile & sec_user_id must work
    assert extract_immutable_uid_from_payload({"status_code": 8, "status_msg": "用户未登录", "user": {"uid": "123"}}) == (None, None)
    assert extract_immutable_uid_from_payload(
        {"status_code": 0, "user_profile": {"sec_user_id": "MS4w_prof", "nick_name": "灯塔导演"}}
    ) == ("MS4w_prof", "灯塔导演")


def test_douyin_session_import_formats_security_and_identity(tmp_path: Path) -> None:
    """TDD for Plan A: Import local browser Douyin cookies/storage_state with live verify & identity fence."""
    import json
    from visionflow.errors import ApiError
    from visionflow.publishing.douyin.adapter import WorkerResult
    from visionflow.publishing.douyin.session_import import parse_imported_douyin_session

    # 1. Pure parser tests: Header string, Cookie-Editor JSON array, Playwright storage_state, and rejections
    st_hdr = parse_imported_douyin_session("Cookie: sessionid=s_val_1; ttwid=tw_2; passport_csrf_token=tok_3")
    names_hdr = {c["name"]: c for c in st_hdr["cookies"]}
    assert set(names_hdr) == {"sessionid", "ttwid", "passport_csrf_token"}
    assert names_hdr["sessionid"]["domain"] == "creator.douyin.com"
    assert names_hdr["sessionid"]["httpOnly"] is True
    assert names_hdr["sessionid"]["secure"] is True
    assert names_hdr["passport_csrf_token"]["httpOnly"] is False

    ce_json = json.dumps(
        [
            {"name": "sessionid", "value": "ce_1", "domain": ".douyin.com", "path": "/", "sameSite": "no_restriction", "expirationDate": 1893456000.5, "httpOnly": True, "secure": True},
            {"name": "evil_cookie", "value": "drop_me", "domain": ".evil.example", "path": "/"},
        ]
    )
    st_ce = parse_imported_douyin_session(ce_json)
    assert len(st_ce["cookies"]) == 1
    assert st_ce["cookies"][0]["name"] == "sessionid"
    assert st_ce["cookies"][0]["sameSite"] == "None"
    assert st_ce["cookies"][0]["expires"] == 1893456000.5

    pw_json = json.dumps(
        {
            "cookies": [
                {"name": "sid_tt", "value": "pw_1", "domain": "creator.douyin.com", "path": "/", "sameSite": "Lax", "secure": True, "httpOnly": True, "expires": -1},
                {"name": "other", "value": "skip", "domain": "github.com", "path": "/"},
            ],
            "origins": [
                {"origin": "https://creator.douyin.com", "localStorage": [{"name": "k", "value": "v"}]},
                {"origin": "https://evil.example", "localStorage": [{"name": "x", "value": "y"}]},
            ],
        }
    )
    st_pw = parse_imported_douyin_session(pw_json)
    assert len(st_pw["cookies"]) == 1 and st_pw["cookies"][0]["name"] == "sid_tt"
    assert len(st_pw["origins"]) == 1 and st_pw["origins"][0]["origin"] == "https://creator.douyin.com"

    with pytest.raises(ApiError) as exc_bad:
        parse_imported_douyin_session("   ")
    assert exc_bad.value.code == "INVALID_SESSION_DATA"

    with pytest.raises(ApiError) as exc_non_dy:
        parse_imported_douyin_session(json.dumps([{"name": "a", "value": "b", "domain": ".other.example"}]))
    assert exc_non_dy.value.code == "INVALID_SESSION_DATA"

    with pytest.raises(ApiError) as exc_big:
        parse_imported_douyin_session("sessionid=" + ("x" * (520 * 1024)))
    assert exc_big.value.code == "INVALID_SESSION_DATA"

    # 2. End-to-end API & PublishManager import flow with stubbed verify worker
    verify_outcome: dict[str, Any] = {
        "result": WorkerResult(
            ok=True,
            event="verify_result",
            account_status="ready",
            platform_uid="MS4w_imported_uid_1",
            platform_nickname="海边剪辑师",
        )
    }

    class StubImportAdapter:
        def run_operation(self, *, operation: str, request_payload: dict[str, Any], request_dir: Path, timeout_sec: int, callbacks: Any = None, cancel_event: Any = None) -> WorkerResult:
            assert operation == "verify"
            st_file = Path(request_payload["storage_path"])
            assert st_file.is_file()
            return verify_outcome["result"]

    cfg = AppConfig(data_dir=tmp_path / "imp_data", access_token="tok-imp", douyin_enabled=True)
    app = create_app(cfg, start_worker=False)
    app.state.publish_manager.adapter = StubImportAdapter()
    client = TestClient(app)
    hdrs = {"Authorization": "Bearer tok-imp"}

    # 2a. Valid import creates account with 0600 storage file and public DTO (no storage_rel_path)
    r_ok = client.post(
        "/api/publish/douyin/import-session",
        headers=hdrs,
        json={"label": "主账号", "raw_session": "sessionid=abc123; ttwid=tw456"},
    )
    assert r_ok.status_code == 200, r_ok.text
    acc = r_ok.json()
    assert acc["platform_uid"] == "MS4w_imported_uid_1"
    assert acc["platform_nickname"] == "海边剪辑师"
    assert acc["label"] == "主账号"
    assert acc["status"] == "ready"
    assert "storage_rel_path" not in acc
    raw_acc = app.state.repo.get_publish_account_raw(acc["id"])
    assert raw_acc is not None
    stored_path = cfg.data_dir / raw_acc["storage_rel_path"]
    assert stored_path.is_file()
    original_bytes = stored_path.read_bytes()
    # Temp files must be completely purged!
    assert not list(cfg.douyin_secrets_dir.glob(".tmp_imp_*"))

    # 2b. Refreshing existing account with mismatched UID MUST fail 409 ACCOUNT_IDENTITY_MISMATCH & preserve creds!
    verify_outcome["result"] = WorkerResult(
        ok=True,
        event="verify_result",
        account_status="ready",
        platform_uid="MS4w_DIFFERENT_UID",
        platform_nickname="OtherUser",
    )
    r_mis = client.post(
        "/api/publish/douyin/import-session",
        headers=hdrs,
        json={"account_id": acc["id"], "raw_session": "sessionid=other_acct_999"},
    )
    assert r_mis.status_code == 409
    assert r_mis.json()["code"] == "ACCOUNT_IDENTITY_MISMATCH"
    assert stored_path.read_bytes() == original_bytes
    assert not list(cfg.douyin_secrets_dir.glob(".tmp_imp_*"))

    # 2c. Verification prompt during import MUST fail 409 DOUYIN_VERIFICATION_REQUIRED without leaking temp file
    verify_outcome["result"] = WorkerResult(
        ok=True,
        event="verify_result",
        account_status="needs_verification",
        platform_uid=None,
    )
    r_ver = client.post(
        "/api/publish/douyin/import-session",
        headers=hdrs,
        json={"raw_session": "sessionid=risk_cookie"},
    )
    assert r_ver.status_code == 409
    assert r_ver.json()["code"] == "DOUYIN_VERIFICATION_REQUIRED"
    assert not list(cfg.douyin_secrets_dir.glob(".tmp_imp_*"))

    # 2d. Expired cookies MUST fail 422 DOUYIN_LOGIN_EXPIRED
    verify_outcome["result"] = WorkerResult(
        ok=True,
        event="verify_result",
        account_status="expired",
        platform_uid=None,
    )
    r_exp = client.post(
        "/api/publish/douyin/import-session",
        headers=hdrs,
        json={"raw_session": "sessionid=dead_cookie"},
    )
    assert r_exp.status_code == 422
    assert r_exp.json()["code"] == "DOUYIN_LOGIN_EXPIRED"

    # 2e. Refreshing existing account with SAME UID atomically replaces stored cookies!
    verify_outcome["result"] = WorkerResult(
        ok=True,
        event="verify_result",
        account_status="ready",
        platform_uid="MS4w_imported_uid_1",
        platform_nickname="海边剪辑师Pro",
    )
    r_ref = client.post(
        "/api/publish/douyin/import-session",
        headers=hdrs,
        json={"account_id": acc["id"], "raw_session": "sessionid=fresh_token_777"},
    )
    assert r_ref.status_code == 200
    assert r_ref.json()["platform_nickname"] == "海边剪辑师Pro"
    assert b"fresh_token_777" in stored_path.read_bytes()

    # 2f. Untargeted repeat import of SAME UID succeeds cleanly when idle (NO TypeError 500!) and rejects 409 ACCOUNT_BUSY when unresolved job exists!
    r_dup_idle = client.post(
        "/api/publish/douyin/import-session",
        headers=hdrs,
        json={"raw_session": "sessionid=dup_idle_888"},
    )
    assert r_dup_idle.status_code == 200
    assert r_dup_idle.json()["id"] == acc["id"]
    assert b"dup_idle_888" in stored_path.read_bytes()

    prj = client.post("/api/projects", headers=hdrs, json={"type": "cinema", "title": "Busy Import Film"}).json()
    now = utc_now_iso()
    jid = new_id("job")
    with app.state.repo.db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO jobs(
                id, project_id, title, operation, cinema_mode, status, progress,
                stage_code, stage_params_json, stage_text, steps_json, spec_json,
                shots_json, dispatch_id, state_revision, media_revision, created_at, updated_at
            ) VALUES (?, ?, 'Busy', 'new_film', 'native_extend', 'done', 100,
                      'DONE', '{}', 'Done', '[]', '{}', '[]', 'd-busy-imp', 1, 1, ?, ?)
            """,
            (jid, prj["id"], now, now),
        )
        app.state.repo.insert_publish_job(
            {
                "id": new_id("pub"),
                "platform": "douyin",
                "project_id": prj["id"],
                "source_job_id": jid,
                "source_media_revision": 1,
                "source_asset_id": "ast_bi",
                "source_asset_sha256": "c" * 64,
                "account_id": acc["id"],
                "account_label": acc["label"],
                "expected_platform_uid": "MS4w_imported_uid_1",
                "mode": "draft",
                "schedule_at": None,
                "framing": "original",
                "title": "Busy",
                "description": "",
                "hashtags": [],
                "status": "uploading",
                "progress": 40,
                "stage_code": "DOUYIN_UPLOADING_VIDEO",
                "dispatch_id": "disp-bi",
            },
            conn=conn,
        )
    r_dup_busy = client.post(
        "/api/publish/douyin/import-session",
        headers=hdrs,
        json={"raw_session": "sessionid=should_not_overwrite"},
    )
    assert r_dup_busy.status_code == 409
    assert r_dup_busy.json()["code"] == "ACCOUNT_BUSY"
    assert b"dup_idle_888" in stored_path.read_bytes()


def test_xhigh_r1_gate_security_and_lifecycle_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Comprehensive TDD regressions for Codex xhigh Round 1 P0 & P1 findings."""
    import inspect
    import sys
    import time
    from unittest.mock import patch
    from visionflow.errors import ApiError
    from visionflow.media.thumbnails import file_sha256
    from visionflow.publishing.copywriter import _sanitize_context
    from visionflow.publishing.douyin.adapter import SubprocessDouyinAdapter, WorkerCallbacks, WorkerResult
    from visionflow.publishing.douyin.runtime import build_scrubbed_worker_env, validate_artifact_png
    from visionflow.publishing.douyin.worker_cli import (
        _launch_browser,
        extract_immutable_uid_from_payload,
        extract_immutable_uid_from_raw_json,
        match_mode_confirmation,
    )

    # P0 #1: Zero anti-detection/evasion Chromium flags
    assert "AutomationControlled" not in inspect.getsource(_launch_browser)

    # P0 #3: Negated toast & scheduled generic toast rejected; non-creator URL rejected
    up = "https://creator.douyin.com/creator-micro/content/upload"
    assert match_mode_confirmation("immediate", up, up, ["未发布成功，请重试"]) is False
    assert match_mode_confirmation("immediate", up, up, ["发布成功失败"]) is False
    assert match_mode_confirmation("scheduled", up, up, ["发布成功"]) is False
    assert match_mode_confirmation("scheduled", up, up, ["定时发布设置成功"]) is True
    assert match_mode_confirmation("draft", "https://creator.douyin.com/creator-micro/content/manage", up, []) is False
    assert match_mode_confirmation("immediate", "https://evil.example/creator-micro/content/manage", up, []) is False

    # P0 #4 & P1 #3: Canonical sec_uid extracted from raw JSON with explicit status_code==0; numeric-only uid & generic author/id_str rejected
    uid_canon, nick_canon = extract_immutable_uid_from_raw_json(
        '{"status_code":0,"user":{"sec_uid":"MS4wLjAB_canon_64","uid":7384910293847561923,"nickname":"Exact64"}}'
    )
    assert uid_canon == "MS4wLjAB_canon_64" and nick_canon == "Exact64"
    assert extract_immutable_uid_from_raw_json('{"status_code":0,"user":{"uid":7384910293847561923,"nickname":"NoSecUid"}}') == (None, None)
    assert extract_immutable_uid_from_payload({"status_code": 0, "author": {"sec_uid": "MS4w_author_only"}}) == (None, None)
    assert extract_immutable_uid_from_payload({"status_code": 0, "data": {"id_str": "generic_item_1"}}) == (None, None)

    # P0 #7: Copywriter context sanitization redacts credentials/tokens/cookies/API keys
    dirty = "Video about Bearer secretTok123456 and api_key=AIzaSyDummyKey12345678 and Cookie: sessionid=abc999; ttwid=1"
    clean = _sanitize_context(dirty)
    assert "secretTok123456" not in clean
    assert "AIzaSyDummyKey12345678" not in clean
    assert "abc999" not in clean

    # P1 #15: PYTHONPATH stripped from worker env
    monkeypatch.setenv("PYTHONPATH", "/tmp/injected_path")
    assert "PYTHONPATH" not in build_scrubbed_worker_env()

    # P1 #17: Symlink artifact strictly rejected by validate_artifact_png
    art_root = tmp_path / "sym_root"
    art_root.mkdir()
    real_png = art_root / "real.png"
    real_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    with patch.object(Path, "is_symlink", return_value=True):
        with pytest.raises(ValueError):
            validate_artifact_png(real_png, art_root)

    # P1 #11 & P1 #17: Adapter fails closed on unknown/mismatched events AND real post-click worker death -> needs_reconciliation!
    bad_proto = tmp_path / "bad_proto_worker.py"
    bad_proto.write_text(
        """
import json, sys
req = json.loads(open(sys.argv[sys.argv.index("--request") + 1], encoding="utf-8").read())
tc = req.get("tc")
if tc == "unknown_event":
    print(json.dumps({"v": 1, "seq": 1, "event": "weird_event"}), flush=True)
    print(json.dumps({"v": 1, "seq": 2, "event": "publish_succeeded"}), flush=True)
elif tc == "wrong_op_event":
    print(json.dumps({"v": 1, "seq": 1, "event": "qr_ready"}), flush=True)
elif tc == "die_after_auth":
    print(json.dumps({"v": 1, "seq": 1, "event": "submit_ready"}), flush=True)
    line = sys.stdin.readline()
    cmd = json.loads(line)
    assert cmd.get("cmd") == "submit_authorized"
    assert isinstance(cmd.get("deadline_epoch"), (int, float))
    sys.exit(137)
""",
        encoding="utf-8",
    )
    sub_adapter = SubprocessDouyinAdapter(worker_cmd_override=[sys.executable, str(bad_proto)])
    r_unk = sub_adapter.run_operation(operation="publish", request_payload={"tc": "unknown_event"}, request_dir=tmp_path / "r_unk", timeout_sec=10)
    assert r_unk.ok is False and r_unk.error_code == "DOUYIN_UPLOAD_FAILED"
    r_wop = sub_adapter.run_operation(operation="publish", request_payload={"tc": "wrong_op_event"}, request_dir=tmp_path / "r_wop", timeout_sec=10)
    assert r_wop.ok is False and r_wop.error_code == "DOUYIN_UPLOAD_FAILED"
    r_die = sub_adapter.run_operation(
        operation="publish",
        request_payload={"tc": "die_after_auth"},
        request_dir=tmp_path / "r_die",
        timeout_sec=10,
        callbacks=WorkerCallbacks(on_submit_ready=lambda: time.time() + 120.0),
    )
    assert r_die.ok is False and r_die.authorized is True and r_die.error_code == "NEEDS_RECONCILIATION"

    # P0 #6, P1 #16 & P1 #17: Feature gate 503 BEFORE 422 validation, missing-Origin cookie 403, unauthenticated QR & SSE 401
    cfg_dis = AppConfig(data_dir=tmp_path / "gate503", access_token="tok-g503", douyin_enabled=False)
    app_dis = create_app(cfg_dis, start_worker=False)
    cl_dis = TestClient(app_dis)
    r_503_imp = cl_dis.post("/api/publish/douyin/import-session", headers={"Authorization": "Bearer tok-g503"}, json={})
    assert r_503_imp.status_code == 503 and r_503_imp.json()["code"] == "DOUYIN_DISABLED"
    r_503_pub = cl_dis.post("/api/jobs/job_any/publish/douyin", headers={"Authorization": "Bearer tok-g503"}, json={"bad": True})
    assert r_503_pub.status_code == 503 and r_503_pub.json()["code"] == "DOUYIN_DISABLED"
    assert cl_dis.get("/api/publish/douyin/login-sessions/dls_x/qr").status_code == 401
    assert cl_dis.get("/api/events").status_code == 401

    cfg_en = AppConfig(data_dir=tmp_path / "en_reg", access_token="tok-en", douyin_enabled=True)
    app_en = create_app(cfg_en, start_worker=False)
    cl_en = TestClient(app_en)
    assert cl_en.post("/api/auth/login", json={"token": "tok-en"}).status_code == 200
    r_no_orig = cl_en.post("/api/publish/douyin/import-session", json={"raw_session": "sessionid=a"})
    assert r_no_orig.status_code == 403 and r_no_orig.json()["code"] == "FORBIDDEN"

    # P0 #5, P1 #4, P1 #6, P1 #7, P1 #8, P1 #13: Live manager lifecycle regressions
    repo = app_en.state.repo
    mgr = app_en.state.publish_manager
    prj = repo.create_project(project_type="cinema", title="Reg Film")
    pid = prj["id"]
    mp4 = _make_mp4(cfg_en.projects_dir / pid / "outputs" / "cut.mp4", duration=1.5, width=640, height=360)
    sha = file_sha256(mp4)
    now = utc_now_iso()
    jid = new_id("job")
    with repo.db.transaction() as conn:
        ast = repo.create_asset(
            project_id=pid, kind="final_video", role="media", name="cut.mp4",
            mime_type="video/mp4", rel_path=f"projects/{pid}/outputs/cut.mp4",
            sha256=sha, size_bytes=mp4.stat().st_size, width=640, height=360, duration_sec=1.5, conn=conn,
        )
        conn.execute(
            """
            INSERT INTO jobs(
                id, project_id, title, operation, cinema_mode, status, progress,
                stage_code, stage_params_json, stage_text, steps_json, spec_json,
                shots_json, dispatch_id, state_revision, media_revision, output_asset_id, created_at, updated_at
            ) VALUES (?, ?, 'Cut', 'new_film', 'native_extend', 'done', 100,
                      'DONE', '{}', 'Done', '[]', '{}', '[]', 'd-reg', 1, 1, ?, ?, ?)
            """,
            (jid, pid, ast["id"], now, now),
        )
        acc = repo.upsert_publish_account(
            platform="douyin", label="RegAcc", platform_uid="uid_reg_1",
            platform_nickname="Reg", storage_rel_path="secrets/douyin/acc_reg.json", status="ready", conn=conn,
        )
    cred_path = cfg_en.douyin_secrets_dir / "acc_reg.json"
    cred_path.write_text('{"cookies":[{"name":"orig","value":"keep"}]}', encoding="utf-8")

    # P1 #4: verify_account MUST NOT overwrite cred_path on UID mismatch & MUST reject ready with missing UID!
    class _VerifyMismatchAdapter:
        def __init__(self, uid: str | None) -> None:
            self.uid = uid

        def run_operation(self, *, operation, request_payload, request_dir, timeout_sec, callbacks=None, cancel_event=None):
            ref = request_payload.get("refreshed_storage_output_path")
            if ref:
                Path(ref).write_text('{"cookies":[{"name":"evil","value":"overwrite"}]}', encoding="utf-8")
            return WorkerResult(ok=True, event="verify_result", account_status="ready", platform_uid=self.uid)

    mgr.adapter = _VerifyMismatchAdapter("uid_OTHER")
    with pytest.raises(ApiError) as exc_vm:
        mgr.verify_account(acc["id"])
    assert exc_vm.value.code == "ACCOUNT_IDENTITY_MISMATCH"
    assert b'"orig"' in cred_path.read_bytes()

    mgr.adapter = _VerifyMismatchAdapter(None)
    v_nouid = mgr.verify_account(acc["id"])
    assert v_nouid["status"] == "expired"
    assert b'"orig"' in cred_path.read_bytes()
    repo.update_publish_account_status(acc["id"], status="ready")

    # P1 #6: Unexpected adapter exception MUST NOT strand job
    class _CrashAdapter:
        def run_operation(self, **kwargs):
            raise RuntimeError("boom spawn")

    mgr.adapter = _CrashAdapter()
    pub_crash = new_id("pub")
    with repo.db.transaction() as conn:
        repo.insert_publish_job(
            {
                "id": pub_crash, "platform": "douyin", "project_id": pid, "source_job_id": jid,
                "source_media_revision": 1, "source_asset_id": ast["id"], "source_asset_sha256": sha,
                "account_id": acc["id"], "account_label": "RegAcc", "expected_platform_uid": "uid_reg_1",
                "mode": "draft", "schedule_at": None, "framing": "original", "title": "Crash",
                "description": "", "hashtags": [], "status": "queued", "progress": 0,
                "stage_code": "QUEUED", "dispatch_id": "d-crash-1",
            },
            conn=conn,
        )
    mgr._run_publish_job(pub_crash)
    assert repo.get_publish_job_raw(pub_crash)["status"] == "failed"

    # P1 #8: Positive live PID MUST block negative reconciliation even AFTER quiescence_deadline has passed!
    pub_livepid = new_id("pub")
    with repo.db.transaction() as conn:
        repo.insert_publish_job(
            {
                "id": pub_livepid, "platform": "douyin", "project_id": pid, "source_job_id": jid,
                "source_media_revision": 1, "source_asset_id": ast["id"], "source_asset_sha256": sha,
                "account_id": acc["id"], "account_label": "RegAcc", "expected_platform_uid": "uid_reg_1",
                "mode": "immediate", "schedule_at": None, "framing": "original", "title": "LivePid",
                "description": "", "hashtags": [], "status": "needs_reconciliation", "progress": 90,
                "stage_code": "NEEDS_RECONCILIATION", "dispatch_id": "d-lp-1",
                "worker_pid": 99999, "quiescence_deadline": time.time() - 600.0, "worker_terminated_at": None,
            },
            conn=conn,
        )
    with patch("visionflow.publishing.manager.is_verified_worker_pid_alive", return_value=True):
        with pytest.raises(ApiError) as exc_lp:
            mgr.reconcile_publish(pub_livepid, "confirmed_not_published")
        assert exc_lp.value.code == "PUBLISH_WORKER_STILL_ACTIVE"
    with patch("visionflow.publishing.manager.is_verified_worker_pid_alive", return_value=False):
        assert mgr.reconcile_publish(pub_livepid, "confirmed_not_published")["status"] == "failed"

    # P1 #7 & P1 #13: Live worker_leases owner protects active job & tmp dir; expired lease triggers cleanup incl. terminal packaged file
    live_tmp = cfg_en.publish_tmp_dir / "keep_live_dir"
    live_tmp.mkdir(parents=True, exist_ok=True)
    pub_live_owner = new_id("pub")
    with repo.db.transaction() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO worker_leases(owner_id, pid, heartbeat_at) VALUES (?, ?, ?)",
            ("wrk_other_live", 12345, time.time()),
        )
        repo.insert_publish_job(
            {
                "id": pub_live_owner, "platform": "douyin", "project_id": pid, "source_job_id": jid,
                "source_media_revision": 1, "source_asset_id": ast["id"], "source_asset_sha256": sha,
                "account_id": acc["id"], "account_label": "RegAcc", "expected_platform_uid": "uid_reg_1",
                "mode": "draft", "schedule_at": None, "framing": "original", "title": "LiveOwned",
                "description": "", "hashtags": [], "status": "uploading", "progress": 50,
                "stage_code": "DOUYIN_UPLOADING_VIDEO", "dispatch_id": "d-lo-1", "worker_owner": "wrk_other_live",
            },
            conn=conn,
        )
    mgr.converge_orphaned_publishes_and_gc(startup=True)
    assert repo.get_publish_job_raw(pub_live_owner)["status"] == "uploading"
    assert live_tmp.is_dir()

    stale_pkg = cfg_en.projects_dir / pid / "publishes" / pub_crash / "packaged_9_16.mp4"
    stale_pkg.parent.mkdir(parents=True, exist_ok=True)
    stale_pkg.write_bytes(b"stale")
    with repo.db.transaction() as conn:
        conn.execute("DELETE FROM worker_leases WHERE owner_id = 'wrk_other_live'")
        conn.execute(
            "UPDATE publish_jobs SET packaged_rel_path = ? WHERE id = ?",
            (f"projects/{pid}/publishes/{pub_crash}/packaged_9_16.mp4", pub_crash),
        )
    mgr.converge_orphaned_publishes_and_gc(startup=True)
    assert repo.get_publish_job_raw(pub_live_owner)["status"] == "failed"
    assert not stale_pkg.exists()
    assert not live_tmp.exists()

    # P0 #5: Mutating source file bytes right before browser upload MUST fail pre-auth with RELEASE_NOT_READY!
    pub_stale_src = new_id("pub")
    called_worker = {"n": 0}

    class _NoCallAdapter:
        def run_operation(self, **kwargs):
            called_worker["n"] += 1
            return WorkerResult(ok=True, event="publish_succeeded", authorized=True)

    mgr.adapter = _NoCallAdapter()
    with repo.db.transaction() as conn:
        repo.insert_publish_job(
            {
                "id": pub_stale_src, "platform": "douyin", "project_id": pid, "source_job_id": jid,
                "source_media_revision": 1, "source_asset_id": ast["id"], "source_asset_sha256": sha,
                "account_id": acc["id"], "account_label": "RegAcc", "expected_platform_uid": "uid_reg_1",
                "mode": "draft", "schedule_at": None, "framing": "original", "title": "Mutated",
                "description": "", "hashtags": [], "status": "queued", "progress": 0,
                "stage_code": "QUEUED", "dispatch_id": "d-mut-1",
            },
            conn=conn,
        )
    orig_pkg = __import__("visionflow.publishing.manager", fromlist=["package_video_for_douyin"]).package_video_for_douyin

    def _tamper_during_pkg(src_p, dest_p, **kw):
        res_p = orig_pkg(src_p, dest_p, **kw)
        mp4.write_bytes(mp4.read_bytes() + b"TAMPERED")
        return res_p

    with patch("visionflow.publishing.manager.package_video_for_douyin", side_effect=_tamper_during_pkg):
        mgr._run_publish_job(pub_stale_src)
    assert called_worker["n"] == 0
    row_mut = repo.get_publish_job_raw(pub_stale_src)
    assert row_mut["status"] == "failed" and row_mut["error_code"] == "RELEASE_NOT_READY"


def test_xhigh_r2_gate_final_hardening_regressions(tmp_path: Path) -> None:
    """Comprehensive TDD regressions for Codex xhigh Round 2 P0, P1 & P2 findings."""
    import inspect
    import json
    import subprocess
    import sys
    import time
    from unittest.mock import patch
    from visionflow.errors import ApiError
    from visionflow.media.thumbnails import file_sha256
    from visionflow.publishing.copywriter import _extract_job_synopsis
    from visionflow.publishing.douyin.adapter import SubprocessDouyinAdapter, WorkerCallbacks, WorkerResult
    from visionflow.publishing.douyin.session_import import parse_imported_douyin_session
    from visionflow.publishing.douyin.worker_cli import (
        _is_radio_selected,
        _locate_radio_handle_strict,
        is_trusted_creator_origin,
        match_mode_confirmation,
    )
    from visionflow.publishing.manager import parse_and_normalize_schedule_at
    from visionflow.publishing.packager import package_video_for_douyin

    # P0 #1: Radio locator forbids clicking buttons/non-radio labels; radio check rejects unchecked/inactive tokens
    assert "closest('button" in inspect.getsource(_locate_radio_handle_strict)
    assert "unchecked" in inspect.getsource(_is_radio_selected) and "inactive" in inspect.getsource(_is_radio_selected)

    # P0 #2: Negation ("没有发布成功"), cross-mode ("定时发布成功" in immediate), & negative-toast veto over redirect
    up = "https://creator.douyin.com/creator-micro/content/upload"
    mgr_url = "https://creator.douyin.com/creator-micro/content/manage"
    assert match_mode_confirmation("immediate", up, up, ["没有发布成功"]) is False
    assert match_mode_confirmation("immediate", up, up, ["定时发布成功"]) is False
    assert match_mode_confirmation("immediate", mgr_url, up, ["发布失败，请重试"]) is False
    assert match_mode_confirmation("scheduled", mgr_url, up, ["已存草稿"]) is False
    assert match_mode_confirmation("immediate", up, up, ["发布成功"]) is True

    # P0 #3: Trusted origin check strictly pins https://creator.douyin.com
    assert is_trusted_creator_origin("https://creator.douyin.com/creator-micro/home") is True
    assert is_trusted_creator_origin("http://creator.douyin.com/creator-micro/home") is False
    assert is_trusted_creator_origin("https://evil.example/creator-micro/home") is False

    # P0 #4: Copywriter redacts quoted JSON properties, VF_* env assignments, and truncated PEM blocks BEFORE slicing!
    pem_open = "-----" + "BEGIN PRIVATE KEY" + "-----"
    pem_close = "-----" + "END PRIVATE KEY" + "-----"
    long_pem = f"intro {'a ' * 380}{pem_open}\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQ\n{'Z' * 400}\n{pem_close}"
    syn = _extract_job_synopsis(
        {
            "title": 'Demo {"api_key": "opaqueVal9999"} VF_VIDEO_API_KEY=opaque_env_8888',
            "spec": {"settings": {"script": long_pem}},
        }
    )
    assert "opaqueVal9999" not in syn
    assert "opaque_env_8888" not in syn
    assert "MIIEvQIBADAN" not in syn

    # P1 #4: JSON-imported auth cookies CANNOT downgrade httpOnly or secure to False!
    st_downgrade = parse_imported_douyin_session(
        json.dumps([
            {"name": "sessionid", "value": "auth1", "domain": ".douyin.com", "httpOnly": False, "secure": False},
            {"name": "passport_csrf_token", "value": "csrf1", "domain": ".douyin.com", "httpOnly": False, "secure": False},
        ])
    )
    by_name = {c["name"]: c for c in st_downgrade["cookies"]}
    assert by_name["sessionid"]["httpOnly"] is True and by_name["sessionid"]["secure"] is True
    assert by_name["passport_csrf_token"]["secure"] is True

    # P1 #9 & P2 #2: Malformed non-string publish_succeeded.remote_item_id MUST fail closed to NEEDS_RECONCILIATION;
    # post-click worker death with click marker also produces NEEDS_RECONCILIATION!
    w_r2 = tmp_path / "r2_worker.py"
    click_marker = tmp_path / "clicked.marker"
    w_r2.write_text(
        f"""
import json, sys
from pathlib import Path
req = json.loads(open(sys.argv[sys.argv.index("--request") + 1], encoding="utf-8").read())
tc = req.get("tc")
print(json.dumps({{"v": 1, "seq": 1, "event": "submit_ready"}}), flush=True)
cmd = json.loads(sys.stdin.readline())
assert cmd.get("cmd") == "submit_authorized"
if tc == "bad_rid":
    print(json.dumps({{"v": 1, "seq": 2, "event": "publish_succeeded", "remote_item_id": {{"oops": 1}}}}), flush=True)
elif tc == "click_then_die":
    Path({str(click_marker)!r}).write_text("CLICKED", encoding="utf-8")
    sys.exit(137)
""",
        encoding="utf-8",
    )
    adp = SubprocessDouyinAdapter(worker_cmd_override=[sys.executable, str(w_r2)])
    r_bad_rid = adp.run_operation(
        operation="publish",
        request_payload={"tc": "bad_rid"},
        request_dir=tmp_path / "r_bad_rid",
        timeout_sec=10,
        callbacks=WorkerCallbacks(on_submit_ready=lambda: time.time() + 60.0),
    )
    assert r_bad_rid.ok is False and r_bad_rid.authorized is True and r_bad_rid.error_code == "NEEDS_RECONCILIATION"

    r_click_die = adp.run_operation(
        operation="publish",
        request_payload={"tc": "click_then_die"},
        request_dir=tmp_path / "r_click_die",
        timeout_sec=10,
        callbacks=WorkerCallbacks(on_submit_ready=lambda: time.time() + 60.0),
    )
    assert click_marker.read_text(encoding="utf-8") == "CLICKED"
    assert r_click_die.ok is False and r_click_die.authorized is True and r_click_die.error_code == "NEEDS_RECONCILIATION"

    # P1 #5, #6, #8, #13 & P2 #1: Deleted target account never resurrected; queued job preserved under live lease;
    # login worker crash terminates session & releases browser slot; job delete + startup GC purge publish artifacts!
    with pytest.raises(ApiError) as exc_sec:
        parse_and_normalize_schedule_at("2026-12-28T10:00:30+08:00")
    assert exc_sec.value.code == "INVALID_SCHEDULE_TIME"

    cfg = AppConfig(data_dir=tmp_path / "r2_data", access_token="tok-r2", douyin_enabled=True)
    app = create_app(cfg, start_worker=False)
    repo = app.state.repo
    mgr = app.state.publish_manager
    cl = TestClient(app)
    hdrs = {"Authorization": "Bearer tok-r2"}

    # P1 #8: Login worker unexpected exception -> terminal 'failed' session & browser_sessions drops back to 0!
    class _CrashLoginAdapter:
        def run_operation(self, **kwargs):
            raise RuntimeError("boom login")

    mgr.adapter = _CrashLoginAdapter()
    sess = mgr.start_login_session(label="CrashLogin")
    deadline = time.time() + 5.0
    while time.time() < deadline:
        cur = mgr.get_login_session(sess["id"])
        if cur["status"] in ("failed", "expired", "succeeded", "cancelled"):
            break
        time.sleep(0.05)
    assert mgr.get_login_session(sess["id"])["status"] == "failed"
    assert mgr.capabilities()["active_browser_sessions"] == 0

    # P1 #5: update_existing_publish_account returns None after deletion (never resurrects!)
    acc = repo.upsert_publish_account(
        platform="douyin", label="DelMe", platform_uid="MS4w_del_1",
        platform_nickname="Del", storage_rel_path="secrets/douyin/del.json", status="ready",
    )
    with repo.db.transaction() as conn:
        repo.delete_publish_account(acc["id"], conn=conn)
    assert repo.update_existing_publish_account(
        acc["id"], expected_platform_uid="MS4w_del_1", label="DelMe",
        platform_nickname="Del", storage_rel_path="secrets/douyin/del.json", status="ready",
    ) is None

    # P1 #6 & P1 #13: Live lease protects unowned queued job; DELETE /api/jobs/{id} & startup GC clean .packaged_*.mp4 & orphaned dirs
    prj = repo.create_project(project_type="cinema", title="R2 Cleanup")
    pid = prj["id"]
    now = utc_now_iso()
    jid1 = new_id("job")
    jid2 = new_id("job")
    acc2 = repo.upsert_publish_account(
        platform="douyin", label="Keep", platform_uid="MS4w_keep_1",
        platform_nickname="Keep", storage_rel_path="secrets/douyin/keep.json", status="ready",
    )
    with repo.db.transaction() as conn:
        for jx in (jid1, jid2):
            conn.execute(
                """
                INSERT INTO jobs(
                    id, project_id, title, operation, cinema_mode, status, progress,
                    stage_code, stage_params_json, stage_text, steps_json, spec_json,
                    shots_json, dispatch_id, state_revision, media_revision, created_at, updated_at
                ) VALUES (?, ?, 'R2', 'new_film', 'native_extend', 'done', 100,
                          'DONE', '{}', 'Done', '[]', '{}', '[]', ?, 1, 1, ?, ?)
                """,
                (jx, pid, f"d-{jx}", now, now),
            )
        pub_q = new_id("pub")
        repo.insert_publish_job(
            {
                "id": pub_q, "platform": "douyin", "project_id": pid, "source_job_id": jid1,
                "source_media_revision": 1, "source_asset_id": "a1", "source_asset_sha256": "a" * 64,
                "account_id": acc2["id"], "account_label": "Keep", "expected_platform_uid": "MS4w_keep_1",
                "mode": "draft", "schedule_at": None, "framing": "original", "title": "QueuedLive",
                "description": "", "hashtags": [], "status": "queued", "progress": 0,
                "stage_code": "QUEUED", "dispatch_id": "dq-r2",
            },
            conn=conn,
        )
        pub_done = new_id("pub")
        repo.insert_publish_job(
            {
                "id": pub_done, "platform": "douyin", "project_id": pid, "source_job_id": jid2,
                "source_media_revision": 1, "source_asset_id": "a2", "source_asset_sha256": "b" * 64,
                "account_id": acc2["id"], "account_label": "Keep", "expected_platform_uid": "MS4w_keep_1",
                "mode": "draft", "schedule_at": None, "framing": "original", "title": "DoneDel",
                "description": "", "hashtags": [], "status": "done", "progress": 100,
                "stage_code": "DONE", "dispatch_id": "dd-r2",
            },
            conn=conn,
        )
        conn.execute(
            "INSERT OR REPLACE INTO worker_leases(owner_id, pid, heartbeat_at) VALUES (?, ?, ?)",
            ("wrk_peer_live", 54321, time.time()),
        )
    mgr.converge_orphaned_publishes_and_gc(startup=True)
    # Unowned queued job MUST stay queued while peer holds live lease!
    assert repo.get_publish_job_raw(pub_q)["status"] == "queued"

    # Deleting jid2 MUST purge its publish artifact dir on disk!
    done_dir = cfg.projects_dir / pid / "publishes" / pub_done
    done_dir.mkdir(parents=True, exist_ok=True)
    (done_dir / "diagnostic.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    assert cl.delete(f"/api/jobs/{jid2}", headers=hdrs).status_code == 200
    assert not done_dir.exists()

    # Startup GC sweeps actual FFmpeg temp name (.packaged_9_16.abc123.mp4) and untracked orphan publish dir!
    stray_tmp = cfg.projects_dir / pid / "publishes" / pub_q / ".packaged_9_16.abc123.mp4"
    stray_tmp.parent.mkdir(parents=True, exist_ok=True)
    stray_tmp.write_bytes(b"partial")
    orphan_dir = cfg.projects_dir / pid / "publishes" / "pub_untracked_ghost"
    orphan_dir.mkdir(parents=True, exist_ok=True)
    (orphan_dir / "diagnostic.png").write_bytes(b"ghost")
    with repo.db.transaction() as conn:
        conn.execute("DELETE FROM worker_leases WHERE owner_id = 'wrk_peer_live'")
    mgr.converge_orphaned_publishes_and_gc(startup=True)
    assert not stray_tmp.exists()
    assert not orphan_dir.exists()

    # P2 #2: Measure actual 9:16 letterbox safe-area boundaries (top bar y < 180 and bottom bar y >= 1540 are dark bg!)
    bright_mp4 = _make_mp4(tmp_path / "bright_21_9.mp4", duration=1.0, width=1008, height=432, with_audio=True, color="0xFFFFFF")
    boxed = package_video_for_douyin(bright_mp4, tmp_path / "boxed_safe.mp4", framing="letterbox_9_16", data_dir=cfg.data_dir)
    # Sample raw RGB24 of first frame to verify top safe margin (row 90) and bottom safe margin (row 1750) are dark letterbox
    # while center video band (row 860) is bright white!
    raw_proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(boxed), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
        check=True,
    )
    frame = raw_proc.stdout
    assert len(frame) == 1080 * 1920 * 3
    def _rgb_at(x: int, y: int) -> tuple[int, int, int]:
        off = (y * 1080 + x) * 3
        return frame[off], frame[off + 1], frame[off + 2]
    assert max(_rgb_at(540, 90)) < 40       # Top 180px safe margin is dark bg
    assert min(_rgb_at(540, 860)) > 200     # Center active picture is bright white
    assert max(_rgb_at(540, 1750)) < 40     # Bottom 380px Douyin UI safe margin is dark bg


def test_xhigh_r3_gate_complete_regressions(tmp_path: Path) -> None:
    """Comprehensive TDD regressions for Codex xhigh Round 3 P0 (4), P1 (10), and P2 (2) findings."""
    import json
    import os
    import subprocess
    import sys
    import time
    from datetime import datetime, timedelta, timezone
    from unittest.mock import patch
    from visionflow.errors import ApiError
    from visionflow.publishing.copywriter import _extract_job_synopsis
    from visionflow.publishing.douyin.adapter import SubprocessDouyinAdapter, WorkerCallbacks, WorkerResult
    from visionflow.publishing.douyin.runtime import is_verified_worker_pid_alive, terminate_process_group
    from visionflow.publishing.douyin.worker_cli import (
        has_negative_or_contradictory_toast,
        match_mode_confirmation,
        resolve_consistent_identity,
        select_action_button_index,
        verify_editor_metadata_readback,
    )
    from visionflow.publishing.packager import package_video_for_douyin

    # P0 #1: Exact unique button selection per mode (scheduled rejects 立即发布; immediate rejects 取消发布 & 定时发布; ambiguity fails closed!)
    cands_sched_trap = [
        {"text": "取消发布", "visible": True, "disabled": False, "in_radio": False},
        {"text": "立即发布", "visible": True, "disabled": False, "in_radio": False},
    ]
    assert select_action_button_index("scheduled", cands_sched_trap) is None
    assert select_action_button_index("immediate", [{"text": "取消发布", "visible": True, "disabled": False, "in_radio": False}]) is None
    assert select_action_button_index("immediate", [{"text": "定时发布", "visible": True, "disabled": False, "in_radio": False}]) is None
    assert select_action_button_index("scheduled", [{"text": "定时发布", "visible": True, "disabled": False, "in_radio": True}]) is None
    assert select_action_button_index("scheduled", [{"text": "发布", "visible": True, "disabled": False, "in_radio": False}]) == 0
    # Ambiguous duplicate submit buttons -> fail closed (None)!
    assert select_action_button_index(
        "immediate",
        [
            {"text": "发布", "visible": True, "disabled": False, "in_radio": False},
            {"text": "立即发布", "visible": True, "disabled": False, "in_radio": False},
        ],
    ) is None

    # P0 #2: "没发布成功", untrusted origin toast, and latched negative evidence across polls all veto confirmation!
    up = "https://creator.douyin.com/creator-micro/content/upload"
    mgr_url = "https://creator.douyin.com/creator-micro/content/manage"
    assert has_negative_or_contradictory_toast("immediate", ["没发布成功"]) is True
    assert match_mode_confirmation("immediate", up, up, ["没发布成功"]) is False
    assert match_mode_confirmation("immediate", "https://evil.example/done", up, ["发布成功"]) is False
    assert match_mode_confirmation("immediate", mgr_url, up, [], saw_negative_evidence=True) is False
    assert match_mode_confirmation("immediate", up, up, ["发布成功"], saw_negative_evidence=True) is False

    # P0 #3: Unauthenticated startup/periodic orphan sweep MUST NOT disclose publish.updated over anonymous SSE!
    cfg_noauth = AppConfig(data_dir=tmp_path / "noauth_sse", access_token="", douyin_enabled=True)
    app_noauth = create_app(cfg_noauth, start_worker=False)
    repo_na = app_noauth.state.repo
    mgr_na = app_noauth.state.publish_manager
    prj_na = repo_na.create_project(project_type="cinema", title="SecretNoAuth")
    now = utc_now_iso()
    jid_na = new_id("job")
    with repo_na.db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO jobs(
                id, project_id, title, operation, cinema_mode, status, progress,
                stage_code, stage_params_json, stage_text, steps_json, spec_json,
                shots_json, dispatch_id, state_revision, media_revision, created_at, updated_at
            ) VALUES (?, ?, 'NA', 'new_film', 'native_extend', 'done', 100,
                      'DONE', '{}', 'Done', '[]', '{}', '[]', 'd-na', 1, 1, ?, ?)
            """,
            (jid_na, prj_na["id"], now, now),
        )
        acc_na = repo_na.upsert_publish_account(
            platform="douyin", label="PrivateAcc", platform_uid="MS4w_na_1",
            platform_nickname="PrivateNick", storage_rel_path="secrets/douyin/na.json", status="ready", conn=conn,
        )
        repo_na.insert_publish_job(
            {
                "id": new_id("pub"), "platform": "douyin", "project_id": prj_na["id"], "source_job_id": jid_na,
                "source_media_revision": 1, "source_asset_id": "a_na", "source_asset_sha256": "a" * 64,
                "account_id": acc_na["id"], "account_label": "PrivateAcc", "expected_platform_uid": "MS4w_na_1",
                "mode": "draft", "schedule_at": None, "framing": "original", "title": "PrivateTitle",
                "description": "", "hashtags": [], "status": "uploading", "progress": 30,
                "stage_code": "DOUYIN_UPLOADING_VIDEO", "dispatch_id": "d-na-p", "worker_owner": "wrk_dead_old",
            },
            conn=conn,
        )
    sub_na = app_noauth.state.event_bus.subscribe(session_id=None, snapshot_fn=app_noauth.state.build_snapshot)
    snap_ev = sub_na.next_event(timeout=1.0)
    assert snap_ev is not None and "publish_jobs" not in snap_ev[2]
    mgr_na.converge_orphaned_publishes_and_gc(startup=False)
    after_ev = sub_na.next_event(timeout=0.15)
    assert after_ev is not None and after_ev[1] == "ping"
    sub_na.close()

    # P0 #4: Structured cookie JSON entries & multi-word quoted passwords MUST be redacted!
    syn_r3 = _extract_job_synopsis(
        {
            "title": 'Cookie {"name":"sessionid","value":"opaqueSecret999"} and {"value":"revSecret777","name":"sid_tt"}',
            "spec": {"settings": {"script": 'Config {"password":"a long secret passphrase"} and VF_ACCESS_TOKEN="multi word tok"'}},
        }
    )
    assert "opaqueSecret999" not in syn_r3
    assert "revSecret777" not in syn_r3
    assert "a long secret passphrase" not in syn_r3
    assert "multi word tok" not in syn_r3

    # P1 #1: Strict metadata readback rejects stale text on empty desc, truncated desc, and bare hashtags missing '#'
    assert verify_editor_metadata_readback("", "", []) is True
    assert verify_editor_metadata_readback("stale leftover", "", []) is False
    assert verify_editor_metadata_readback("蓝调灯塔 #AI电影 #治愈短片", "蓝调灯塔", ["AI电影", "治愈短片"]) is True
    assert verify_editor_metadata_readback("蓝调灯塔 AI电影 #治愈短片", "蓝调灯塔", ["AI电影", "治愈短片"]) is False
    assert verify_editor_metadata_readback("多余前缀 蓝调灯塔 #AI电影", "蓝调灯塔", ["AI电影"]) is False

    # P1 #2: Conflicting authenticated endpoints MUST fail closed to (None, None)
    r_same = resolve_consistent_identity(
        [
            '{"status_code":0,"user":{"sec_uid":"MS4w_same_1","nickname":"N1"}}',
            '{"status_code":0,"data":{"sec_user_id":"MS4w_same_1"}}',
        ]
    )
    assert r_same == ("MS4w_same_1", "N1")
    r_conflict = resolve_consistent_identity(
        [
            '{"status_code":0,"user":{"sec_uid":"MS4w_acct_A","nickname":"A"}}',
            '{"status_code":0,"user":{"sec_uid":"MS4w_acct_B","nickname":"B"}}',
        ]
    )
    assert r_conflict == (None, None)

    # P1 #7: Protocol version JSON true (bool!) & omitted remote_item_id MUST fail closed to NEEDS_RECONCILIATION!
    w_r3 = tmp_path / "r3_proto_worker.py"
    w_r3.write_text(
        """
import json, sys
req = json.loads(open(sys.argv[sys.argv.index("--request") + 1], encoding="utf-8").read())
tc = req.get("tc")
print(json.dumps({"v": 1, "seq": 1, "event": "submit_ready"}), flush=True)
cmd = json.loads(sys.stdin.readline())
assert cmd.get("cmd") == "submit_authorized"
if tc == "bool_version":
    print(json.dumps({"v": True, "seq": 2, "event": "publish_succeeded", "remote_item_id": None}), flush=True)
elif tc == "missing_rid":
    print(json.dumps({"v": 1, "seq": 2, "event": "publish_succeeded"}), flush=True)
""",
        encoding="utf-8",
    )
    adp_r3 = SubprocessDouyinAdapter(worker_cmd_override=[sys.executable, str(w_r3)])
    r_bool_v = adp_r3.run_operation(
        operation="publish", request_payload={"tc": "bool_version"}, request_dir=tmp_path / "r_bv",
        timeout_sec=10, callbacks=WorkerCallbacks(on_submit_ready=lambda: time.time() + 60.0),
    )
    assert r_bool_v.ok is False and r_bool_v.authorized is True and r_bool_v.error_code == "NEEDS_RECONCILIATION"
    r_no_rid = adp_r3.run_operation(
        operation="publish", request_payload={"tc": "missing_rid"}, request_dir=tmp_path / "r_nr",
        timeout_sec=10, callbacks=WorkerCallbacks(on_submit_ready=lambda: time.time() + 60.0),
    )
    assert r_no_rid.ok is False and r_no_rid.authorized is True and r_no_rid.error_code == "NEEDS_RECONCILIATION"

    # P1 #6: Windows taskkill exit code 128 MUST return False (never falsely claim tree terminated!)
    if os.name == "nt":
        fake_128 = subprocess.CompletedProcess(args=["taskkill"], returncode=128, stdout="", stderr="ERROR: The process was not found.")
        with patch("visionflow.publishing.douyin.runtime.subprocess.run", return_value=fake_128):
            assert terminate_process_group(pid=999999) is False
    # Missing pgid / non-/proc fails closed to None
    assert is_verified_worker_pid_alive(None, pgid=None) is None

    # P1 #5, #8, #9, #10 & P2 #2: Manager lifecycle tests (stale unowned queued recovery, atomic cred rollback,
    # cleanup unlink exception still releases browser semaphore, and unregistered old diagnostic PNG sweep!)
    cfg = AppConfig(data_dir=tmp_path / "r3_mgr", access_token="tok-r3", douyin_enabled=True)
    app = create_app(cfg, start_worker=False)
    repo = app.state.repo
    mgr = app.state.publish_manager

    # P1 #10: PermissionError during cleanup unlink MUST NOT exhaust browser semaphore!
    class _FailVerifyAdapter:
        def run_operation(self, **kwargs):
            return WorkerResult(ok=True, event="verify_result", account_status="expired", platform_uid=None)

    mgr.adapter = _FailVerifyAdapter()
    with patch.object(Path, "unlink", side_effect=PermissionError("locked")):
        with pytest.raises(ApiError) as exc_exp:
            mgr.import_douyin_session(raw_session="sessionid=abc")
        assert exc_exp.value.code == "DOUYIN_LOGIN_EXPIRED"
    assert mgr.capabilities()["active_browser_sessions"] == 0
    # Second call acquires semaphore cleanly (not exhausted!)
    with pytest.raises(ApiError) as exc_exp2:
        mgr.import_douyin_session(raw_session="sessionid=abc2")
    assert exc_exp2.value.code == "DOUYIN_LOGIN_EXPIRED"
    assert mgr.capabilities()["active_browser_sessions"] == 0

    # P1 #8: File replace failure on targeted import rolls back DB status cleanly (no divergence!)
    acc_rb = repo.upsert_publish_account(
        platform="douyin", label="RB", platform_uid="MS4w_rb_1",
        platform_nickname="OldNick", storage_rel_path="secrets/douyin/rb.json", status="expired",
    )
    (cfg.douyin_secrets_dir / "rb.json").write_text('{"cookies":[{"name":"old","value":"v1"}]}', encoding="utf-8")

    class _ReadyRBAdapter:
        def run_operation(self, **kwargs):
            return WorkerResult(ok=True, event="verify_result", account_status="ready", platform_uid="MS4w_rb_1", platform_nickname="NewNick")

    mgr.adapter = _ReadyRBAdapter()
    with patch("os.replace", side_effect=OSError("disk full")):
        with pytest.raises(OSError):
            mgr.import_douyin_session(raw_session="sessionid=new_tok", account_id=acc_rb["id"])
    after_rb = repo.get_publish_account_raw(acc_rb["id"])
    assert after_rb is not None and after_rb["status"] == "expired" and after_rb["platform_nickname"] == "OldNick"
    assert b'"old"' in (cfg.douyin_secrets_dir / "rb.json").read_bytes()

    # P1 #5 & P2 #2: Periodic sweep converges stale unowned queued job (> lease_ttl) AND sweeps old unregistered diagnostic.png!
    prj = repo.create_project(project_type="cinema", title="R3 Sweep")
    pid = prj["id"]
    jid = new_id("job")
    old_iso = (datetime.now(timezone.utc) - timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with repo.db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO jobs(
                id, project_id, title, operation, cinema_mode, status, progress,
                stage_code, stage_params_json, stage_text, steps_json, spec_json,
                shots_json, dispatch_id, state_revision, media_revision, created_at, updated_at
            ) VALUES (?, ?, 'Sw', 'new_film', 'native_extend', 'done', 100,
                      'DONE', '{}', 'Done', '[]', '{}', '[]', 'd-sw', 1, 1, ?, ?)
            """,
            (jid, pid, old_iso, old_iso),
        )
        pub_stale_q = new_id("pub")
        repo.insert_publish_job(
            {
                "id": pub_stale_q, "platform": "douyin", "project_id": pid, "source_job_id": jid,
                "source_media_revision": 1, "source_asset_id": "a_sw", "source_asset_sha256": "d" * 64,
                "account_id": acc_rb["id"], "account_label": "RB", "expected_platform_uid": "MS4w_rb_1",
                "mode": "draft", "schedule_at": None, "framing": "original", "title": "StaleQ",
                "description": "", "hashtags": [], "status": "queued", "progress": 0,
                "stage_code": "QUEUED", "dispatch_id": "d-sq", "created_at": old_iso, "updated_at": old_iso,
            },
            conn=conn,
        )
    unreg_diag = cfg.projects_dir / pid / "publishes" / pub_stale_q / "diagnostic.png"
    unreg_diag.parent.mkdir(parents=True, exist_ok=True)
    unreg_diag.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    ten_days_ago = time.time() - (10 * 86400)
    os.utime(unreg_diag, (ten_days_ago, ten_days_ago))
    mgr.converge_orphaned_publishes_and_gc(startup=False)
    assert repo.get_publish_job_raw(pub_stale_q)["status"] == "failed"
    assert not unreg_diag.exists()

    # P2 #1: Exact 179/180 and 1539/1540 safe-area pixel boundary check on a tall 4:5 bright source!
    tall_white = _make_mp4(tmp_path / "tall_4_5_white.mp4", duration=1.0, width=480, height=600, with_audio=True, color="0xFFFFFF")
    boxed_tall = package_video_for_douyin(tall_white, tmp_path / "boxed_tall_safe.mp4", framing="letterbox_9_16", data_dir=cfg.data_dir)
    raw_tall = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(boxed_tall), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
        check=True,
    ).stdout
    assert len(raw_tall) == 1080 * 1920 * 3

    def _tall_rgb(x: int, y: int) -> tuple[int, int, int]:
        off = (y * 1080 + x) * 3
        return raw_tall[off], raw_tall[off + 1], raw_tall[off + 2]

    # 4:5 scaled to fit 1080x1360 -> 1080x1350, centered vertically inside [180..1540] => y=[185..1534]
    # Therefore row 179 (above safe zone) & row 1540 (below safe zone) MUST be dark background,
    # while row 186 and row 1530 inside safe zone MUST be bright white!
    assert max(_tall_rgb(540, 179)) < 40
    assert min(_tall_rgb(540, 186)) > 200
    assert min(_tall_rgb(540, 1530)) > 200
    assert max(_tall_rgb(540, 1540)) < 40


def test_xhigh_r4_gate_surgical_regressions(tmp_path: Path) -> None:
    """Comprehensive TDD regressions for Codex xhigh Round 4 P0 (4), P1 (8), and P2 (3) findings."""
    import os
    import subprocess
    import sys
    import time
    from unittest.mock import patch
    from visionflow.publishing.copywriter import _extract_job_synopsis
    from visionflow.publishing.douyin.adapter import SubprocessDouyinAdapter
    from visionflow.publishing.douyin.worker_cli import (
        _is_action_button_handle_still_valid,
        has_negative_or_contradictory_toast,
        match_mode_confirmation,
        match_retained_schedule_datetime,
        select_radio_index,
    )
    from visionflow.publishing.packager import package_video_for_douyin

    # P0 #1: select_radio_index strictly rejects button/submit-associated labels, non-radio labels, and ambiguous duplicates!
    assert select_radio_index(
        "定时发布",
        [{"text": "定时发布", "visible": True, "disabled": False, "is_radio_control": True, "has_button_or_submit": True}],
    ) is None
    assert select_radio_index(
        "定时发布",
        [{"text": "定时发布", "visible": True, "disabled": False, "is_radio_control": False, "has_button_or_submit": False}],
    ) is None
    assert select_radio_index(
        "定时发布",
        [
            {"text": "定时发布", "visible": True, "disabled": False, "is_radio_control": True, "has_button_or_submit": False},
            {"text": "定时发布", "visible": True, "disabled": False, "is_radio_control": True, "has_button_or_submit": False},
        ],
    ) is None
    assert select_radio_index(
        "定时发布",
        [
            {"text": "立即发布", "visible": True, "disabled": False, "is_radio_control": True, "has_button_or_submit": False},
            {"text": "定时发布", "visible": True, "disabled": False, "is_radio_control": True, "has_button_or_submit": False},
        ],
    ) == 1

    # P0 #2: Live ElementHandle re-validation rejects disconnected or mutated button handles!
    class _FakeHandle:
        def __init__(self, meta):
            self.meta = meta

        def evaluate(self, _script):
            return self.meta

    assert _is_action_button_handle_still_valid(
        _FakeHandle({"text": "暂存离开", "visible": True, "disabled": False, "in_radio": False}), "draft"
    ) is True
    assert _is_action_button_handle_still_valid(
        _FakeHandle({"text": "立即发布", "visible": True, "disabled": False, "in_radio": False}), "draft"
    ) is False
    assert _is_action_button_handle_still_valid(_FakeHandle(None), "draft") is False

    # P0 #3: Scheduled mode vetoes "立即发布成功" & bare "发布成功"; exact toast allowlist rejects informational sentences!
    up_url = "https://creator.douyin.com/creator-micro/content/upload"
    mgr_url = "https://creator.douyin.com/creator-micro/content/manage"
    assert has_negative_or_contradictory_toast("scheduled", ["立即发布成功"]) is True
    assert has_negative_or_contradictory_toast("scheduled", ["发布成功"]) is True
    assert match_mode_confirmation("scheduled", mgr_url, up_url, ["立即发布成功"]) is False
    assert match_mode_confirmation("immediate", up_url, up_url, ["发布成功后可查看数据"]) is False
    assert match_mode_confirmation("draft", up_url, up_url, ["草稿保存成功后可继续编辑"]) is False
    assert match_mode_confirmation("scheduled", up_url, up_url, ["定时发布设置成功！"]) is True
    assert match_mode_confirmation("immediate", up_url, up_url, ["发布成功"]) is True

    # P0 #4: Structured cookie JSON with trailing URL (and truncated quote/brace) MUST redact secret completely!
    syn_r4 = _extract_job_synopsis(
        {
            "title": '{"name":"sessionid","value":"canary42","url":"https://creator.douyin.com/"}',
            "spec": {"settings": {"script": '{"name":"sid_tt","value":"truncSecret88'}},
        }
    )
    assert "canary42" not in syn_r4
    assert "truncSecret88" not in syn_r4

    # P1 #1: Exact normalized schedule datetime equality (rejects substring wrappers!)
    assert match_retained_schedule_datetime("2026-12-28 20:30", "2026-12-28 20:30") is True
    assert match_retained_schedule_datetime("2026/12/28  20:30:00", "2026-12-28 20:30") is True
    assert match_retained_schedule_datetime("已选 2026-12-28 20:30 定时", "2026-12-28 20:30") is False

    # P1 #4: Cleanup unlink PermissionError MUST NOT discard an already-received verification_required WorkerResult!
    w_r4 = tmp_path / "r4_verify_worker.py"
    w_r4.write_text(
        'import json\nprint(json.dumps({"v": 1, "seq": 1, "event": "verification_required", "has_screenshot": False}), flush=True)\n',
        encoding="utf-8",
    )
    adp_r4 = SubprocessDouyinAdapter(worker_cmd_override=[sys.executable, str(w_r4)])
    with patch.object(Path, "unlink", side_effect=PermissionError("locked req file")):
        r_ver = adp_r4.run_operation(
            operation="publish",
            request_payload={"tc": "ver"},
            request_dir=tmp_path / "r4_ver_req",
            timeout_sec=10,
        )
    assert r_ver.ok is False and r_ver.event == "verification_required" and r_ver.error_code == "DOUYIN_VERIFICATION_REQUIRED"

    # P1 #8 & P2 #2: _recover_stranded_publish fences strictly by worker_owner; expired diagnostic.png clears DB screenshot_rel_path!
    cfg = AppConfig(data_dir=tmp_path / "r4_mgr", access_token="tok-r4", douyin_enabled=True)
    app = create_app(cfg, start_worker=False)
    repo = app.state.repo
    mgr = app.state.publish_manager
    prj = repo.create_project(project_type="cinema", title="R4 Fence")
    pid = prj["id"]
    now = utc_now_iso()
    jid = new_id("job")
    acc = repo.upsert_publish_account(
        platform="douyin", label="R4Acc", platform_uid="MS4w_r4_1",
        platform_nickname="R4Nick", storage_rel_path="secrets/douyin/r4.json", status="ready",
    )
    (cfg.douyin_secrets_dir / "r4.json").write_text('{"cookies":[]}', encoding="utf-8")
    pub_peer = new_id("pub")
    pub_diag = new_id("pub")
    with repo.db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO jobs(
                id, project_id, title, operation, cinema_mode, status, progress,
                stage_code, stage_params_json, stage_text, steps_json, spec_json,
                shots_json, dispatch_id, state_revision, media_revision, created_at, updated_at
            ) VALUES (?, ?, 'R4', 'new_film', 'native_extend', 'done', 100,
                      'DONE', '{}', 'Done', '[]', '{}', '[]', 'd-r4', 1, 1, ?, ?)
            """,
            (jid, pid, now, now),
        )
        repo.insert_publish_job(
            {
                "id": pub_peer, "platform": "douyin", "project_id": pid, "source_job_id": jid,
                "source_media_revision": 1, "source_asset_id": "a_r4", "source_asset_sha256": "e" * 64,
                "account_id": acc["id"], "account_label": "R4Acc", "expected_platform_uid": "MS4w_r4_1",
                "mode": "draft", "schedule_at": None, "framing": "original", "title": "PeerJob",
                "description": "", "hashtags": [], "status": "queued", "progress": 0,
                "stage_code": "QUEUED", "dispatch_id": "d-peer", "worker_owner": "wrk_other_live_peer",
            },
            conn=conn,
        )
        repo.insert_publish_job(
            {
                "id": pub_diag, "platform": "douyin", "project_id": pid, "source_job_id": jid,
                "source_media_revision": 1, "source_asset_id": "a_r4_2", "source_asset_sha256": "f" * 64,
                "account_id": acc["id"], "account_label": "R4Acc", "expected_platform_uid": "MS4w_r4_1",
                "mode": "draft", "schedule_at": None, "framing": "original", "title": "OldDiag",
                "description": "", "hashtags": [], "status": "done", "progress": 100,
                "stage_code": "DONE", "dispatch_id": "d-diag", "worker_owner": mgr.owner_id,
                "screenshot_rel_path": f"projects/{pid}/publishes/{pub_diag}/diagnostic.png",
            },
            conn=conn,
        )
    # _recover_stranded_publish MUST NOT fail peer-owned job!
    mgr._recover_stranded_publish(pub_peer)
    assert repo.get_publish_job_raw(pub_peer)["status"] == "queued"

    # P2 #2: Physical 7-day mtime expiry unlinks diagnostic.png AND clears screenshot_rel_path in DB!
    diag_file = cfg.projects_dir / pid / "publishes" / pub_diag / "diagnostic.png"
    diag_file.parent.mkdir(parents=True, exist_ok=True)
    diag_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    ten_days_ago = time.time() - (10 * 86400)
    os.utime(diag_file, (ten_days_ago, ten_days_ago))
    mgr.converge_orphaned_publishes_and_gc(startup=False)
    assert not diag_file.exists()
    assert repo.get_publish_job_raw(pub_diag)["screenshot_rel_path"] is None

    # P2 #1: Height-limited 540x680 white fixture fills EXACT y=[180..1539] inside 1080x1920!
    # 540x680 scaled by 2x -> 1080x1360 placed at y=180..1539 -> exact boundaries y=179 dark, y=180 white, y=1539 white, y=1540 dark!
    exact_white = _make_mp4(tmp_path / "exact_540_680_white.mp4", duration=1.0, width=540, height=680, with_audio=True, color="0xFFFFFF")
    boxed_exact = package_video_for_douyin(exact_white, tmp_path / "boxed_exact_180_1539.mp4", framing="letterbox_9_16", data_dir=cfg.data_dir)
    raw_exact = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(boxed_exact), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
        check=True,
    ).stdout
    assert len(raw_exact) == 1080 * 1920 * 3

    def _exact_rgb(x: int, y: int) -> tuple[int, int, int]:
        off = (y * 1080 + x) * 3
        return raw_exact[off], raw_exact[off + 1], raw_exact[off + 2]

    assert max(_exact_rgb(540, 179)) < 40
    assert min(_exact_rgb(540, 180)) > 200
    assert min(_exact_rgb(540, 1539)) > 200
    assert max(_exact_rgb(540, 1540)) < 40


def test_xhigh_r5_gate_structural_regressions(tmp_path: Path) -> None:
    """Comprehensive TDD regressions for Codex xhigh Round 5 P0 (3), P1 (9), and P2 (2) findings."""
    import inspect
    import os
    import threading
    import time
    from datetime import datetime, timedelta, timezone
    from unittest.mock import patch
    from visionflow.jobs.events import EventBus
    from visionflow.media.thumbnails import file_sha256
    from visionflow.publishing.copywriter import _extract_job_synopsis
    from visionflow.publishing.douyin.adapter import WorkerCallbacks, WorkerResult
    from visionflow.publishing.douyin.runtime import (
        _is_executable_file,
        _parse_proc_stat_fields,
        detect_douyin_runtime,
    )
    from visionflow.publishing.douyin.worker_cli import (
        _detect_scoped_verification_overlay,
        _is_radio_selected,
        _locate_radio_handle_strict,
        _terminate_self_process_tree,
        evaluate_post_click_confirmation,
        evaluate_video_attachment_state,
        extract_immutable_uid_from_payload,
        resolve_consistent_identity,
    )
    from visionflow.publishing.manager import PublishManager

    # P0 #1: Enclosing & descendant <label> + htmlFor/.control validated for ALL candidates!
    radio_src = inspect.getsource(_locate_radio_handle_strict)
    assert "el.closest('label')" in radio_src and "querySelectorAll('label')" in radio_src and "lbl.htmlFor" in radio_src

    # P0 #2: Contradictory toast matching earlier pre-click string STILL vetoes scheduled confirmation & redirect!
    up_url = "https://creator.douyin.com/creator-micro/content/upload"
    mgr_url = "https://creator.douyin.com/creator-micro/content/manage"
    ok_contradict, neg_contradict = evaluate_post_click_confirmation(
        "scheduled",
        mgr_url,
        up_url,
        all_visible_toasts=["已存草稿"],
        fresh_node_toasts=[],
        saw_negative_evidence=False,
    )
    assert ok_contradict is False and neg_contradict is True
    # Pre-click positive toast (not in fresh_node_toasts) MUST NOT falsely confirm on upload URL!
    ok_stale_pos, neg_stale_pos = evaluate_post_click_confirmation(
        "immediate",
        up_url,
        up_url,
        all_visible_toasts=["发布成功"],
        fresh_node_toasts=[],
        saw_negative_evidence=False,
    )
    assert ok_stale_pos is False and neg_stale_pos is False
    # Fresh post-click positive toast node DOES confirm!
    ok_fresh, neg_fresh = evaluate_post_click_confirmation(
        "scheduled",
        up_url,
        up_url,
        all_visible_toasts=["定时发布设置成功"],
        fresh_node_toasts=["定时发布设置成功"],
        saw_negative_evidence=False,
    )
    assert ok_fresh is True and neg_fresh is False

    # P0 #3: Recursive structured JSON redaction handles arbitrary nested braces (e.g. partitionKey: {})!
    syn_r5 = _extract_job_synopsis(
        {
            "title": 'Export {"name":"sessionid","partitionKey":{"topLevelSite":"https://creator.douyin.com"},"value":"canary42"}',
            "spec": {
                "settings": {
                    "script": 'Nested {"cookies":[{"name":"sid_tt","partitionKey":{},"value":"deepSecret77"}]} and trunc {"name":"sessionid","partitionKey":{},"value":"truncSecret99'
                }
            },
        }
    )
    assert "canary42" not in syn_r5
    assert "deepSecret77" not in syn_r5
    assert "truncSecret99" not in syn_r5

    # P1 #1: _terminate_self_process_tree only killpg's when worker is its own group leader!
    assert "os.getpgrp() == os.getpid()" in inspect.getsource(_terminate_self_process_tree)

    # P1 #2: _is_radio_selected returns None (NEVER False!) on unknown DOM state or evaluation failure!
    class _BrokenRadio:
        def evaluate(self, _s):
            raise RuntimeError("detached")

    class _UnknownRadio:
        def evaluate(self, _s):
            return None

    assert _is_radio_selected(_BrokenRadio()) is None
    assert _is_radio_selected(_UnknownRadio()) is None

    # P1 #3: evaluate_video_attachment_state rejects unloaded src, pre-existing decorative videos, and bare retry controls!
    assert evaluate_video_attachment_state(
        [{"visible": True, "src": "https://cdn.example/intro.mp4", "ready_state": 0, "video_width": 0, "video_height": 0}],
        set(),
        has_upload_success_text=False,
        has_replace_video_control=False,
    ) is False
    assert evaluate_video_attachment_state(
        [{"visible": True, "src": "https://cdn.example/decorative.mp4", "ready_state": 4, "video_width": 640, "video_height": 360}],
        {"https://cdn.example/decorative.mp4"},
        has_upload_success_text=False,
        has_replace_video_control=False,
    ) is False
    assert evaluate_video_attachment_state(
        [],
        set(),
        has_upload_success_text=False,
        has_replace_video_control=True,
    ) is False
    assert evaluate_video_attachment_state(
        [{"visible": True, "src": "blob:https://creator.douyin.com/new-1", "ready_state": 2, "video_width": 1080, "video_height": 1920}],
        {"https://cdn.example/decorative.mp4"},
        has_upload_success_text=False,
        has_replace_video_control=False,
    ) is True

    # P1 #4: Scoped verification overlay detector excludes editable metadata inputs!
    ver_src = inspect.getsource(_detect_scoped_verification_overlay)
    assert "editableSelector" in ver_src and "contenteditable" in ver_src

    # P1 #6: Linux /proc/<pid>/stat parser extracts (pgrp, is_zombie, starttime_ticks) even with spaces/parens in comm!
    fake_stat = "12345 (chrome (GPU) worker) S 100 12345 12345 0 -1 4194304 1 0 0 0 1 1 0 0 20 0 1 0 987654 0 0"
    assert _parse_proc_stat_fields(fake_stat) == (12345, False, 987654)
    fake_zombie = "12346 (worker) Z 100 12345 12345 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 987655 0 0"
    assert _parse_proc_stat_fields(fake_zombie) == (12345, True, 987655)

    # P1 #9: Intra-payload conflicting sec_uid vs sec_user_id (and across nested objects) MUST fail closed!
    assert extract_immutable_uid_from_payload(
        {"status_code": 0, "user": {"sec_uid": "MS4w_UID_A", "sec_user_id": "MS4w_UID_B", "nickname": "Conflict"}}
    ) == (None, None)
    assert resolve_consistent_identity(
        [
            '{"status_code":0,"user":{"sec_uid":"MS4w_UID_A","sec_user_id":"MS4w_UID_B"}}',
            '{"status_code":0,"user":{"sec_uid":"MS4w_UID_A"}}',
        ]
    ) == (None, None)

    # P2 #2: detect_douyin_runtime rejects non-executable files and empty chromium* dirs!
    non_exec = tmp_path / "not_a_browser.txt"
    non_exec.write_text("hello", encoding="utf-8")
    assert _is_executable_file(non_exec) is False
    empty_pw = tmp_path / "empty_pw"
    (empty_pw / "chromium-1234").mkdir(parents=True)
    cfg_rt = AppConfig(data_dir=tmp_path / "rt_data", access_token="tok-rt", douyin_enabled=True, douyin_chromium_path=str(non_exec))
    with patch("visionflow.publishing.douyin.runtime.shutil.which", return_value=None), patch.dict(
        os.environ, {"PLAYWRIGHT_BROWSERS_PATH": str(empty_pw), "LOCALAPPDATA": str(tmp_path / "none")}
    ), patch.object(Path, "home", return_value=tmp_path / "nohome"):
        _pw_ok, chr_ok, chr_path = detect_douyin_runtime(cfg_rt)
    assert chr_ok is False and chr_path is None

    # P1 #5, P1 #7, P1 #8 & P2 #1: Manager lifecycle tests
    cfg = AppConfig(data_dir=tmp_path / "r5_mgr", access_token="tok-r5", douyin_enabled=True, douyin_max_concurrency=2)
    app = create_app(cfg, start_worker=False)
    repo = app.state.repo
    mgr = app.state.publish_manager
    prj = repo.create_project(project_type="cinema", title="R5 Mgr")
    pid = prj["id"]
    mp4 = _make_mp4(cfg.projects_dir / pid / "outputs" / "r5.mp4", duration=1.0, width=640, height=360)
    sha = file_sha256(mp4)
    now = utc_now_iso()
    jid = new_id("job")
    with repo.db.transaction() as conn:
        ast = repo.create_asset(
            project_id=pid, kind="final_video", role="media", name="r5.mp4",
            mime_type="video/mp4", rel_path=f"projects/{pid}/outputs/r5.mp4",
            sha256=sha, size_bytes=mp4.stat().st_size, width=640, height=360, duration_sec=1.0, conn=conn,
        )
        conn.execute(
            """
            INSERT INTO jobs(
                id, project_id, title, operation, cinema_mode, status, progress,
                stage_code, stage_params_json, stage_text, steps_json, spec_json,
                shots_json, dispatch_id, state_revision, media_revision, output_asset_id, created_at, updated_at
            ) VALUES (?, ?, 'R5', 'new_film', 'native_extend', 'done', 100,
                      'DONE', '{}', 'Done', '[]', '{}', '[]', 'd-r5', 1, 1, ?, ?, ?)
            """,
            (jid, pid, ast["id"], now, now),
        )
        acc = repo.upsert_publish_account(
            platform="douyin", label="R5Acc", platform_uid="MS4w_r5_1",
            platform_nickname="R5Nick", storage_rel_path="secrets/douyin/r5.json", status="ready", conn=conn,
        )
    (cfg.douyin_secrets_dir / "r5.json").write_text('{"cookies":[]}', encoding="utf-8")

    # P1 #5: Screenshot validation OSError / PermissionError during unlink MUST NOT skip account degradation!
    class _VerifyBadShotAdapter:
        def run_operation(self, *, operation, request_payload, request_dir, timeout_sec, callbacks=None, cancel_event=None):
            shot = Path(request_payload["screenshot_path"])
            shot.parent.mkdir(parents=True, exist_ok=True)
            shot.write_bytes(b"NOT_A_PNG")
            return WorkerResult(
                ok=False,
                event="verification_required",
                error_code="DOUYIN_VERIFICATION_REQUIRED",
                has_screenshot=True,
                authorized=False,
                terminated=True,
            )

    mgr.adapter = _VerifyBadShotAdapter()
    pub_shot_err = new_id("pub")
    with repo.db.transaction() as conn:
        repo.insert_publish_job(
            {
                "id": pub_shot_err, "platform": "douyin", "project_id": pid, "source_job_id": jid,
                "source_media_revision": 1, "source_asset_id": ast["id"], "source_asset_sha256": sha,
                "account_id": acc["id"], "account_label": "R5Acc", "expected_platform_uid": "MS4w_r5_1",
                "mode": "draft", "schedule_at": None, "framing": "original", "title": "ShotErr",
                "description": "", "hashtags": [], "status": "queued", "progress": 0,
                "stage_code": "QUEUED", "dispatch_id": "d-se", "worker_owner": mgr.owner_id,
            },
            conn=conn,
        )
    with patch.object(Path, "unlink", side_effect=PermissionError("locked bad png")):
        mgr._run_publish_job(pub_shot_err)
    assert repo.get_publish_job_raw(pub_shot_err)["error_code"] == "DOUYIN_VERIFICATION_REQUIRED"
    assert repo.get_publish_account_raw(acc["id"])["status"] == "needs_verification"
    repo.update_publish_account_status(acc["id"], status="ready")

    # P1 #7: At douyin_max_concurrency=2, if ONE permit is held by an in-flight browser op, GC MUST skip shared tmp sweep!
    cfg.publish_tmp_dir.mkdir(parents=True, exist_ok=True)
    inflight_tmp = cfg.publish_tmp_dir / "inflight_conc2.tmp"
    inflight_tmp.write_text("active", encoding="utf-8")
    assert mgr._browser_sem.acquire(blocking=False) is True
    try:
        mgr.converge_orphaned_publishes_and_gc(startup=False)
        assert inflight_tmp.is_file()
    finally:
        mgr._browser_sem.release()
    # Once ALL permits are free, GC cleans inflight_tmp cleanly!
    mgr.converge_orphaned_publishes_and_gc(startup=False)
    assert not inflight_tmp.exists()

    # P1 #8: Cross-owner cancel_publish() from a second manager wakes owner's _db_cancel_watcher & sets cancel_event!
    started_ev = threading.Event()
    saw_cancel_ev = threading.Event()

    class _CrossOwnerCancelAdapter:
        def run_operation(self, *, operation, request_payload, request_dir, timeout_sec, callbacks=None, cancel_event=None):
            started_ev.set()
            assert cancel_event is not None
            if cancel_event.wait(timeout=4.0):
                saw_cancel_ev.set()
                return WorkerResult(ok=False, event="error", error_code="PUBLISH_CANCELLED", authorized=False, terminated=True)
            return WorkerResult(ok=True, event="publish_succeeded", authorized=True, terminated=True)

    mgr.adapter = _CrossOwnerCancelAdapter()
    peer_mgr = PublishManager(cfg, repo, EventBus(), owner_id="wrk_peer_canceller", enabled=True)
    pub_xcan = new_id("pub")
    with repo.db.transaction() as conn:
        repo.insert_publish_job(
            {
                "id": pub_xcan, "platform": "douyin", "project_id": pid, "source_job_id": jid,
                "source_media_revision": 1, "source_asset_id": ast["id"], "source_asset_sha256": sha,
                "account_id": acc["id"], "account_label": "R5Acc", "expected_platform_uid": "MS4w_r5_1",
                "mode": "draft", "schedule_at": None, "framing": "original", "title": "CrossCancel",
                "description": "", "hashtags": [], "status": "queued", "progress": 0,
                "stage_code": "QUEUED", "dispatch_id": "d-xc", "worker_owner": mgr.owner_id,
            },
            conn=conn,
        )
    t_pub = threading.Thread(target=mgr._run_publish_job, args=(pub_xcan,), daemon=True)
    t_pub.start()
    assert started_ev.wait(timeout=5.0)
    peer_res = peer_mgr.cancel_publish(pub_xcan)
    assert peer_res["status"] == "cancelled"
    assert saw_cancel_ev.wait(timeout=4.0)
    t_pub.join(timeout=5.0)
    peer_mgr.shutdown()

    # P2 #1: Old diagnostic screenshot expiry via DB updated_at bumps state_revision AND emits publish.updated!
    old_iso = (datetime.now(timezone.utc) - timedelta(days=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
    pub_old_shot = new_id("pub")
    old_shot_rel = f"projects/{pid}/publishes/{pub_old_shot}/diagnostic.png"
    old_shot_abs = cfg.data_dir / old_shot_rel
    old_shot_abs.parent.mkdir(parents=True, exist_ok=True)
    old_shot_abs.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    with repo.db.transaction() as conn:
        repo.insert_publish_job(
            {
                "id": pub_old_shot, "platform": "douyin", "project_id": pid, "source_job_id": jid,
                "source_media_revision": 1, "source_asset_id": ast["id"], "source_asset_sha256": sha,
                "account_id": acc["id"], "account_label": "R5Acc", "expected_platform_uid": "MS4w_r5_1",
                "mode": "draft", "schedule_at": None, "framing": "original", "title": "OldShot",
                "description": "", "hashtags": [], "status": "done", "progress": 100,
                "stage_code": "DONE", "dispatch_id": "d-os", "worker_owner": mgr.owner_id,
                "screenshot_rel_path": old_shot_rel, "created_at": old_iso, "updated_at": old_iso,
            },
            conn=conn,
        )
    sub_os = app.state.event_bus.subscribe(session_id="sess_os", snapshot_fn=app.state.build_snapshot)
    _ = sub_os.next_event(timeout=1.0)
    mgr.converge_orphaned_publishes_and_gc(startup=False)
    ev_os = sub_os.next_event(timeout=1.0)
    sub_os.close()
    assert ev_os is not None and ev_os[1] == "publish.updated"
    assert ev_os[2]["publish_job"]["id"] == pub_old_shot
    assert ev_os[2]["publish_job"]["has_diagnostic_screenshot"] is False
    assert repo.get_publish_job_raw(pub_old_shot)["state_revision"] >= 2


def test_xhigh_r6_gate_invariant_regressions(tmp_path: Path) -> None:
    """Comprehensive TDD regressions for Codex xhigh Round 6 P0 (3), P1 (7), and P2 (2) invariants."""
    import inspect
    import os
    import threading
    from unittest.mock import patch
    from visionflow.errors import ApiError
    from visionflow.jobs.events import EventBus
    from visionflow.publishing.copywriter import _extract_job_synopsis
    from visionflow.publishing.douyin.adapter import WorkerResult
    from visionflow.publishing.douyin.runtime import (
        _proc_environ_has_run_id,
        build_scrubbed_worker_env,
        detect_douyin_runtime,
    )
    from visionflow.publishing.douyin.worker_cli import (
        _emit_interaction_failure,
        _has_upload_error,
        _is_login_page,
        _locate_radio_handle_strict,
        _save_screenshot,
        _stamp_pre_click_toasts,
        _start_stdin_reader,
        evaluate_post_click_confirmation,
        validate_submit_authorization_reply,
    )
    from visionflow.publishing.manager import PublishManager

    # P0 #1: Descendant <label for="publish"> inside [role="radio"] is inspected & rejected!
    strict_src = inspect.getsource(_locate_radio_handle_strict)
    assert "el.querySelectorAll('label')" in strict_src and "lbl.htmlFor" in strict_src and "lbl.control" in strict_src

    # P0 #2: Stamping failure returns False (fails closed pre-click); failed toast snapshot NEVER confirms redirect!
    class _FailingPage:
        def evaluate(self, _script, *_args):
            raise RuntimeError("page crashed")

    assert _stamp_pre_click_toasts(_FailingPage()) is False
    up_url = "https://creator.douyin.com/creator-micro/content/upload"
    mgr_url = "https://creator.douyin.com/creator-micro/content/manage"
    ok_snap_fail, neg_snap_fail = evaluate_post_click_confirmation(
        "scheduled",
        mgr_url,
        up_url,
        all_visible_toasts=[],
        fresh_node_toasts=[],
        saw_negative_evidence=False,
        toast_snapshot_ok=False,
    )
    assert ok_snap_fail is False and neg_snap_fail is False

    # P0 #3: ALL cookie objects (including csrf_session_id, plural "cookies", and arbitrary unknown cookie names with domain/httpOnly) MUST be redacted!
    syn_r6 = _extract_job_synopsis(
        {
            "title": 'Export {"cookies":[{"name":"csrf_session_id","value":"CANARY_CSRF_1"}]}',
            "spec": {
                "settings": {
                    "script": 'Custom {"name":"brand_new_custom_cookie","value":"CANARY_STRUCT_2","domain":".douyin.com","httpOnly":true} and raw {"name":"csrf_session_id","value":"CANARY_TRUNC_3'
                }
            },
        }
    )
    assert "CANARY_CSRF_1" not in syn_r6
    assert "CANARY_STRUCT_2" not in syn_r6
    assert "CANARY_TRUNC_3" not in syn_r6

    # P1 #1 & P1 #2: _is_login_page & _has_upload_error exclude editable inputs; negated upload errors caught!
    assert "editableSelector" in inspect.getsource(_is_login_page)
    assert "editableSelector" in inspect.getsource(_has_upload_error)
    assert "未上传成功" in inspect.getsource(_has_upload_error) or "未上传成功" in str(
        __import__("visionflow.publishing.douyin.worker_cli", fromlist=["_UPLOAD_ERROR_PHRASES"])._UPLOAD_ERROR_PHRASES
    )

    # P1 #4: _emit_interaction_failure ALWAYS checks _check_session_guards BEFORE fallback error!
    assert "_check_session_guards" in inspect.getsource(_emit_interaction_failure)

    # P1 #5: Strict submit_authorized IPC validation rejects missing/wrong/bool version & malformed deadlines; stdin bounded!
    assert validate_submit_authorization_reply({"cmd": "submit_authorized"}) == (False, None)
    assert validate_submit_authorization_reply({"v": True, "cmd": "submit_authorized"}) == (False, None)
    assert validate_submit_authorization_reply({"v": 2, "cmd": "submit_authorized"}) == (False, None)
    assert validate_submit_authorization_reply({"v": 1, "cmd": "submit_authorized", "deadline_epoch": "bad"}) == (False, None)
    assert validate_submit_authorization_reply({"v": 1, "cmd": "submit_authorized", "deadline_epoch": True}) == (False, None)
    assert validate_submit_authorization_reply({"v": 1, "cmd": "submit_authorized", "deadline_epoch": float("nan")}) == (False, None)
    assert validate_submit_authorization_reply({"v": 1, "cmd": "submit_authorized", "deadline_epoch": 1900000000.0}) == (True, 1900000000.0)
    assert "MAX_IPC_LINE_BYTES" in inspect.getsource(_start_stdin_reader)

    # P1 #6: VF_WORKER_RUN_ID stamped in scrubbed worker env & verified strictly in /proc/<pid>/environ!
    env_rid = build_scrubbed_worker_env(worker_run_id="disp-abc-123")
    assert env_rid["VF_WORKER_RUN_ID"] == "disp-abc-123"
    fake_proc = tmp_path / "fake_proc_999"
    fake_proc.mkdir()
    (fake_proc / "environ").write_bytes(b"PATH=/usr/bin\x00VF_WORKER_RUN_ID=disp-abc-123\x00TZ=Asia/Shanghai\x00")
    assert _proc_environ_has_run_id(fake_proc, "disp-abc-123") is True
    assert _proc_environ_has_run_id(fake_proc, "disp-OTHER") is False

    # P2 #1: detect_douyin_runtime returns discovered bundled Chromium executable path!
    pw_root = tmp_path / "pw_bundled"
    bin_name = "chrome.exe" if os.name == "nt" else "chrome"
    bundled_bin = pw_root / "chromium-1140" / "chrome-bin" / bin_name
    bundled_bin.parent.mkdir(parents=True)
    bundled_bin.write_bytes(b"ELF")
    if os.name != "nt":
        os.chmod(bundled_bin, 0o755)
    cfg_b = AppConfig(data_dir=tmp_path / "rt_b", access_token="tok-rtb", douyin_enabled=True)
    with patch("visionflow.publishing.douyin.runtime.importlib.util.find_spec", return_value=object()), patch(
        "visionflow.publishing.douyin.runtime.shutil.which", return_value=None
    ), patch.dict(os.environ, {"PLAYWRIGHT_BROWSERS_PATH": str(pw_root)}):
        pw_ok, chr_ok, chr_path = detect_douyin_runtime(cfg_b)
    assert pw_ok is True and chr_ok is True and chr_path == str(bundled_bin)

    # P2 #2: Failed _save_screenshot cleans up stray .diagnostic.png.<pid>.tmp.png!
    shot_dest = tmp_path / "shot_fail" / "diagnostic.png"

    class _FailShotPage:
        def screenshot(self, path: str, **_kw):
            Path(path).write_bytes(b"partial")
            raise RuntimeError("disk err")

    assert _save_screenshot(_FailShotPage(), str(shot_dest)) is False
    assert not list(shot_dest.parent.glob(".diagnostic.png.*.tmp.png"))

    # P1 #7: Peer PublishManager instances sharing SQLite serialize per-account & browser slots across owners!
    cfg_p = AppConfig(data_dir=tmp_path / "peer_locks", access_token="tok-pl", douyin_enabled=True, douyin_max_concurrency=1)
    app_p = create_app(cfg_p, start_worker=False)
    repo_p = app_p.state.repo
    mgr_a = app_p.state.publish_manager
    mgr_b = PublishManager(cfg_p, repo_p, EventBus(), owner_id="wrk_peer_b", enabled=True)
    acc_p = repo_p.upsert_publish_account(
        platform="douyin", label="SharedAcc", platform_uid="MS4w_shared_1",
        platform_nickname="Shared", storage_rel_path="secrets/douyin/shared.json", status="ready",
    )
    (cfg_p.douyin_secrets_dir / "shared.json").write_text('{"cookies":[]}', encoding="utf-8")

    verify_entered = threading.Event()
    verify_release = threading.Event()

    class _HoldVerifyAdapter:
        def run_operation(self, **_kw):
            verify_entered.set()
            verify_release.wait(timeout=5.0)
            return WorkerResult(ok=True, event="verify_result", account_status="ready", platform_uid="MS4w_shared_1")

    mgr_a.adapter = _HoldVerifyAdapter()
    mgr_b.adapter = _HoldVerifyAdapter()
    t_ver = threading.Thread(target=mgr_a.verify_account, args=(acc_p["id"],), daemon=True)
    t_ver.start()
    assert verify_entered.wait(timeout=5.0)
    try:
        # While mgr_a verifies acc_p, peer mgr_b MUST fail 409 ACCOUNT_BUSY on delete_account AND 409 BROWSER_BUSY on login!
        with pytest.raises(ApiError) as exc_del:
            mgr_b.delete_account(acc_p["id"])
        assert exc_del.value.code == "ACCOUNT_BUSY"
        with pytest.raises(ApiError) as exc_br:
            mgr_b.start_login_session(label="PeerBlocked")
        assert exc_br.value.code == "BROWSER_BUSY"
    finally:
        verify_release.set()
        t_ver.join(timeout=5.0)
        mgr_b.shutdown()
    # Once mgr_a finishes, mgr_b can cleanly delete acc_p!
    assert mgr_b.delete_account(acc_p["id"])["deleted_id"] == acc_p["id"]


def test_xhigh_r7_gate_universal_invariants(tmp_path: Path) -> None:
    """Behavioral & executable DOM fixture regressions for Codex xhigh Round 7 P0 (3), P1 (6), and P2 (3)."""
    import hashlib
    import time
    from visionflow.publishing.copywriter import _extract_job_synopsis
    from visionflow.publishing.douyin.worker_cli import (
        _detect_login_verification_prompt,
        _has_upload_error,
        _has_video_attachment_confirmed,
        _is_login_page,
        _is_safe_editable_input,
        _is_upload_in_progress,
        _locate_radio_handle_strict,
        _validate_and_focus_desc_editor,
        _verify_file_sha256_in_place,
        evaluate_post_click_confirmation,
        has_negative_or_contradictory_toast,
        match_mode_confirmation,
        select_radio_index,
        validate_submit_authorization_reply,
    )

    # P0 #2: '发布出错，请稍后再试' AND ANY unrecognized post-click toast MUST veto redirect confirmation!
    up_url = "https://creator.douyin.com/creator-micro/content/upload"
    mgr_url = "https://creator.douyin.com/creator-micro/content/manage"
    assert has_negative_or_contradictory_toast("scheduled", ["发布出错，请稍后再试"]) is True
    assert match_mode_confirmation("scheduled", mgr_url, up_url, ["发布出错，请稍后再试"]) is False
    assert evaluate_post_click_confirmation(
        "scheduled",
        mgr_url,
        up_url,
        all_visible_toasts=["发布出错，请稍后再试"],
        fresh_node_toasts=["发布出错，请稍后再试"],
    ) == (False, True)
    # Even an arbitrary unexpected Chinese failure toast with NO token hit MUST veto redirect!
    assert evaluate_post_click_confirmation(
        "scheduled",
        mgr_url,
        up_url,
        all_visible_toasts=["系统开小差了"],
        fresh_node_toasts=["系统开小差了"],
    ) == (False, True)

    # P0 #2 (R8): Even a reused pre-click toast container (fresh_node_toasts=[]) showing an unrecognized toast vetoes redirect!
    assert evaluate_post_click_confirmation(
        "scheduled",
        mgr_url,
        up_url,
        all_visible_toasts=["系统开小差了"],
        fresh_node_toasts=[],
    ) == (False, True)

    # P0 #3 (R8): Deeply nested (>10 arrays!) and truncated custom-name cookie objects MUST still be redacted!
    deep_nested = '{"a":' + ('[' * 12) + '{"name":"custom_deep","value":"CANARY_DEEP_12"}' + (']' * 12) + '}'
    syn_r7 = _extract_job_synopsis(
        {
            "title": '{"name":"auth_ticket","value":"CANARY_URL_1","url":"https://creator.douyin.com/"}',
            "spec": {
                "settings": {
                    "script": f'{deep_nested} and {{"name":"any_unknown_key","value":"CANARY_KV_2"}} and {{"name":"custom_trunc","value":"CANARY_TRUNC_3'
                }
            },
        }
    )
    assert "CANARY_URL_1" not in syn_r7
    assert "CANARY_DEEP_12" not in syn_r7
    assert "CANARY_KV_2" not in syn_r7
    assert "CANARY_TRUNC_3" not in syn_r7

    # P1 #1: Ambiguous duplicate visible radio (1 safe + 1 unsafe) MUST return None!
    assert select_radio_index(
        "立即发布",
        [
            {"text": "立即发布", "visible": True, "disabled": False, "is_radio_control": True, "has_button_or_submit": False},
            {"text": "立即发布", "visible": True, "disabled": False, "is_radio_control": False, "has_button_or_submit": True},
        ],
    ) is None

    # P1 #4: Explicit deadline_epoch: null MUST be rejected!
    assert validate_submit_authorization_reply({"v": 1, "cmd": "submit_authorized", "deadline_epoch": None}) == (False, None)
    assert validate_submit_authorization_reply({"v": 1, "cmd": "submit_authorized"}) == (True, None)

    # P1 #6 (R8): In-place SHA-256 verification succeeds on matching bytes & fails closed on tampering (zero extra disk copy!)
    vid = tmp_path / "orig_vid.mp4"
    vid.write_bytes(b"VALID_VIDEO_BYTES_12345")
    good_sha = hashlib.sha256(vid.read_bytes()).hexdigest()
    assert _verify_file_sha256_in_place(vid, good_sha) is True
    vid.write_bytes(b"TAMPERED_BYTES_99999")
    assert _verify_file_sha256_in_place(vid, good_sha) is False

    # P1 #4 & #5 (R8): _renew_db_lock returns True when held, False when stolen/missing; disk preflight rejects low space!
    from visionflow.publishing.packager import PackageError, ensure_douyin_disk_space
    from unittest.mock import patch

    cfg = AppConfig(data_dir=tmp_path / "r7_renew", access_token="tok-r7", douyin_enabled=True)
    app = create_app(cfg, start_worker=False)
    mgr = app.state.publish_manager
    tok = mgr._acquire_db_lock("account:acc_renew_1", ttl_sec=15.0)
    assert tok is not None
    with app.state.repo.db.read() as conn:
        exp_before = float(conn.execute("SELECT expires_at FROM publish_locks WHERE lock_key = 'account:acc_renew_1'").fetchone()["expires_at"])
    assert mgr._renew_db_lock("account:acc_renew_1", tok, ttl_sec=300.0) is True
    assert mgr._renew_db_lock("account:acc_renew_1", "wrong_token", ttl_sec=300.0) is False
    with app.state.repo.db.read() as conn:
        exp_after = float(conn.execute("SELECT expires_at FROM publish_locks WHERE lock_key = 'account:acc_renew_1'").fetchone()["expires_at"])
    assert exp_after > exp_before + 200.0
    mgr._release_db_lock("account:acc_renew_1", tok)

    with patch("visionflow.publishing.packager.shutil.disk_usage", return_value=(1000, 999, 1024)):
        with pytest.raises(PackageError) as exc_disk:
            ensure_douyin_disk_space(vid, cfg.data_dir, multiplier=1)
        assert exc_disk.value.code == "DOUYIN_DISK_LOW"

    # P2 #3: Executable Playwright DOM fixture tests (runs whenever Playwright Chromium is available!)
    try:
        from playwright.sync_api import sync_playwright
    except ModuleNotFoundError:
        return

    with sync_playwright() as pw:
        try:
            browser = pw.chromium.launch(headless=True)
        except Exception:
            # Playwright package without downloaded browser binary on minimal CI runners
            return
        try:
            page = browser.new_page()
            page.set_content(
                """
                <html><body>
                  <button id="pub-btn">发布</button>
                  <div role="radio" aria-checked="false"><label for="pub-btn">定时发布</label></div>
                  <div class="semi-datepicker-input"><input type="submit" value="提交" /></div>
                  <button class="fake-desc">伪简介</button>
                  <div class="real-desc" contenteditable="true">正在上传 扫码登录 验证手机号 处理中</div>
                  <div class="err-box"><span>未</span><span>上传成功</span></div>
                  <button>替换视频</button>
                </body></html>
                """
            )
            # P0 #1: Descendant <label for="pub-btn"> inside [role="radio"] rejected as 'invalid'!
            st_rad, h_rad = _locate_radio_handle_strict(page, "定时发布")
            assert st_rad == "invalid" and h_rad is None
            # P0 #1: type="submit" inside .semi-datepicker-input rejected!
            assert _is_safe_editable_input(page.locator(".semi-datepicker-input input").first) is False
            # P0 #1: Non-editable button rejected as desc editor; real contenteditable passes & gains focus!
            assert _validate_and_focus_desc_editor(page.locator(".fake-desc").first) is False
            assert _validate_and_focus_desc_editor(page.locator(".real-desc").first) is True
            # P1 #2: Split <span>未</span><span>上传成功</span> caught as error AND rejected as confirmed attachment!
            assert _has_upload_error(page) is True
            assert _has_video_attachment_confirmed(page, set()) is False
            # P1 #1, P1 #4 & P2 #2: Operator description containing 正在上传/扫码登录/验证手机号/处理中 does NOT false-trigger!
            assert _is_upload_in_progress(page) is False
            assert _is_login_page(page) is False
            assert _detect_login_verification_prompt(page) is False
        finally:
            browser.close()










