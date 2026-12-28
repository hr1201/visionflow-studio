from __future__ import annotations

import json
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient


FORBIDDEN_KEYS = {
    "muse_task_id",
    "submission_phase",
    "dispatch_id",
    "dispatch_claimed_at",
    "claimed_dispatches",
    "claimed_dispatches_json",
    "selected_resume_mode",
    "generation_fingerprint",
    "clip_digest",
    "completed_task_id",
    "clip_file",
    "source_file",
    "video_fallback",
    "rel_path",
    "sha256",
    "spec_json",
    "shots_json",
}


def _assert_no_private_keys(obj: Any, path: str = "$") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert k not in FORBIDDEN_KEYS, f"Private key leaked at {path}.{k}"
            assert not (k.startswith("parent_") and k.endswith("_file")), f"Private parent file key leaked at {path}.{k}"
            _assert_no_private_keys(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            _assert_no_private_keys(item, f"{path}[{i}]")


def _make_mp4(path: Path, duration: float = 4.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", f"color=c=0x111624:s=640x360:r=24:d={duration:.2f}",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration:.2f}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
            "-c:a", "aac", "-shortest",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return path


def test_cinema_rest_idempotency_sequel_concurrency_resume_and_private_strip(tmp_path: Path) -> None:
    from visionflow.api.app import create_app
    from visionflow.config import AppConfig

    cfg = AppConfig(data_dir=tmp_path)
    app = create_app(cfg, start_worker=False)
    repo = app.state.repo
    client = TestClient(app)

    # Health check
    assert client.get("/api/health").json()["ok"] is True

    # Create Cinema project
    prj = client.post("/api/projects", json={"type": "cinema", "title": "Neon Noir"}).json()
    pid = prj["id"]

    # Preview storyboard (zero video POSTs, falls back cleanly to template when unconfigured)
    settings = {
        "title": "Rainy Neon",
        "script": "A detective walks through neon rain.",
        "duration_sec": 12,
        "aspect_ratio": "16:9",
        "director_preset": "auto",
        "style_bible": "noir",
        "protagonist": "detective",
        "character_asset_id": None,
        "scene_asset_id": None,
        "cinema_mode": "native_extend",
        "locale": "en-US",
    }
    r_prev = client.post(f"/api/projects/{pid}/cinema/preview", json={"settings": settings})
    assert r_prev.status_code == 200
    sb = r_prev.json()
    assert sb["storyboard_id"] == sb["id"]
    assert sb["revision"] == 1
    assert sb["writer_used"] == "template"

    # PATCH storyboard revision mismatch -> 409 STORYBOARD_REVISION_MISMATCH
    r_bad_rev = client.patch(
        f"/api/storyboards/{sb['id']}",
        json={"expected_revision": 99, "blueprint": sb["blueprint"]},
    )
    assert r_bad_rev.status_code == 409
    assert r_bad_rev.json()["code"] == "STORYBOARD_REVISION_MISMATCH"
    assert r_bad_rev.json()["details"] == {"current_storyboard_revision": 1}

    # PATCH storyboard valid -> revision 2
    edited_bp = {**sb["blueprint"], "title": "Rainy Neon Director Cut"}
    r_patch = client.patch(
        f"/api/storyboards/{sb['id']}",
        json={"expected_revision": 1, "blueprint": edited_bp},
    )
    assert r_patch.status_code == 200
    assert r_patch.json()["revision"] == 2

    # Shoot storyboard with mismatched blueprint -> 409 STORYBOARD_MISMATCH
    r_mm = client.post(
        f"/api/projects/{pid}/cinema/shoot",
        json={
            "request_id": str(uuid.uuid4()),
            "mode": "storyboard",
            "storyboard_id": sb["id"],
            "expected_revision": 2,
            "approved_blueprint": {**edited_bp, "title": "Tampered"},
        },
    )
    assert r_mm.status_code == 409
    assert r_mm.json()["code"] == "STORYBOARD_MISMATCH"

    # Shoot storyboard valid -> 202 + idempotency replay + 409 IDEMPOTENCY_CONFLICT
    shoot_req_id = str(uuid.uuid4())
    shoot_body = {
        "request_id": shoot_req_id,
        "mode": "storyboard",
        "storyboard_id": sb["id"],
        "expected_revision": 2,
        "approved_blueprint": edited_bp,
    }
    r_shoot = client.post(f"/api/projects/{pid}/cinema/shoot", json=shoot_body)
    assert r_shoot.status_code == 202
    job_id = r_shoot.json()["job_ids"][0]

    # Exact replay returns original 202 even though storyboard is now 'approved'!
    r_rep = client.post(f"/api/projects/{pid}/cinema/shoot", json=shoot_body)
    assert r_rep.status_code == 202
    assert r_rep.json()["job_ids"] == [job_id]

    # Reusing same request_id with different payload -> 409 IDEMPOTENCY_CONFLICT
    r_conf = client.post(
        f"/api/projects/{pid}/cinema/shoot",
        json={"request_id": shoot_req_id, "mode": "direct", "settings": settings, "batch": False},
    )
    assert r_conf.status_code == 409
    assert r_conf.json()["code"] == "IDEMPOTENCY_CONFLICT"

    # Mark parent job done with real published asset & inject private keys into shots to test recursive stripping
    pub_rel = f"projects/{pid}/outputs/parent.mp4"
    pub_abs = _make_mp4(cfg.data_dir / pub_rel, duration=4.0)
    from visionflow.media.thumbnails import file_sha256

    pub_asset = repo.create_asset(
        project_id=pid,
        kind="final_video",
        role="media",
        name="parent.mp4",
        mime_type="video/mp4",
        rel_path=pub_rel,
        sha256=file_sha256(pub_abs),
        size_bytes=pub_abs.stat().st_size,
        width=640,
        height=360,
        duration_sec=4.0,
    )
    repo.update_job_fields(
        job_id,
        {
            "status": "done",
            "stage_code": "DONE",
            "media_revision": 1,
            "output_asset_id": pub_asset["id"],
            "actual_duration": 4.0,
            "shots": [
                {
                    "reel": 1,
                    "duration_sec": 12,
                    "submission_phase": "committed",
                    "muse_task_id": "SECRET_TASK_123",
                    "completed_task_id": "SECRET_DONE_456",
                    "clip_file": str(pub_abs),
                    "clip_digest": file_sha256(pub_abs),
                    "generation_fingerprint": "fp_secret",
                    "video_ok": True,
                    "video_fallback": False,
                }
            ],
        },
    )

    # Recursive private-key check on GET /api/jobs & GET /api/jobs/{id}
    j_detail = client.get(f"/api/jobs/{job_id}").json()
    _assert_no_private_keys(j_detail)
    assert j_detail["can_extend"] is True
    assert j_detail["has_cloud_checkpoint"] is True
    _assert_no_private_keys(client.get("/api/jobs").json())

    # Multi-threaded concurrent identical sequel requests -> strictly 1 child job!
    seq_req_id = str(uuid.uuid4())
    seq_payload = {
        "request_id": seq_req_id,
        "parent_revision": 1,
        "title": "Rainy Neon Part 2",
        "script": "Detective boards the midnight train.",
        "extension_duration": 8,
    }

    def _fire_sequel(_: int):
        c = TestClient(app)
        return c.post(f"/api/jobs/{job_id}/sequel", json=seq_payload)

    with ThreadPoolExecutor(max_workers=6) as pool:
        responses = list(pool.map(_fire_sequel, range(6)))

    assert all(r.status_code == 202 for r in responses)
    unique_child_ids = {r.json()["job_ids"][0] for r in responses}
    assert len(unique_child_ids) == 1
    child_id = next(iter(unique_child_ids))

    # Wrong parent_revision -> 409 PARENT_REVISION_MISMATCH {current_parent_revision: 1}
    r_seq_bad = client.post(
        f"/api/jobs/{job_id}/sequel",
        json={**seq_payload, "request_id": str(uuid.uuid4()), "parent_revision": 9},
    )
    assert r_seq_bad.status_code == 409
    assert r_seq_bad.json()["code"] == "PARENT_REVISION_MISMATCH"
    assert r_seq_bad.json()["details"] == {"current_parent_revision": 1}

    # Resume conflict checks on child job after simulating failed pollable state (with valid blueprint per P1-12)
    child_raw = repo.get_job_raw(child_id)
    assert child_raw is not None
    child_spec = dict(child_raw["spec"])
    child_spec["blueprint"] = {
        "title": "Rainy Neon Part 2",
        "synopsis": "Sequel",
        "reels": [{"reel": 1, "duration_sec": 8, "subject": "detective", "environment": "train", "action": "boards", "camera": "", "lighting": "", "sound": "", "dialogue": []}],
    }
    failed_child = repo.update_job_fields(
        child_id,
        {
            "status": "failed",
            "stage_code": "FAILED",
            "error_code": "PROVIDER_TIMEOUT",
            "error_message": "poll timeout",
            "spec": child_spec,
            "shots": [{"reel": 1, "duration_sec": 8, "submission_phase": "submitted", "muse_task_id": "t_poll_1"}],
        },
    )
    assert failed_child is not None
    crev = failed_child["state_revision"]

    # Missing expected_resume_mode -> 422 VALIDATION_ERROR
    r_res_miss = client.post(
        f"/api/jobs/{child_id}/resume",
        json={"request_id": str(uuid.uuid4()), "expected_state_revision": crev},
    )
    assert r_res_miss.status_code == 422
    assert r_res_miss.json()["code"] == "VALIDATION_ERROR"

    # Wrong mode -> 409 RESUME_MODE_MISMATCH with exact details
    r_res_mm = client.post(
        f"/api/jobs/{child_id}/resume",
        json={"request_id": str(uuid.uuid4()), "expected_state_revision": crev, "expected_resume_mode": "generate_remaining"},
    )
    assert r_res_mm.status_code == 409
    assert r_res_mm.json()["code"] == "RESUME_MODE_MISMATCH"
    assert r_res_mm.json()["details"] == {"current_state_revision": crev, "current_resume_mode": "poll_existing"}

    # Stale state_revision -> 409 STATE_REVISION_MISMATCH
    r_res_rev = client.post(
        f"/api/jobs/{child_id}/resume",
        json={"request_id": str(uuid.uuid4()), "expected_state_revision": crev + 5, "expected_resume_mode": "poll_existing"},
    )
    assert r_res_rev.status_code == 409
    assert r_res_rev.json()["code"] == "STATE_REVISION_MISMATCH"
    assert r_res_rev.json()["details"] == {"current_state_revision": crev, "current_resume_mode": "poll_existing"}

    # Matching resume -> 202
    r_res_ok = client.post(
        f"/api/jobs/{child_id}/resume",
        json={"request_id": str(uuid.uuid4()), "expected_state_revision": crev, "expected_resume_mode": "poll_existing"},
    )
    assert r_res_ok.status_code == 202
    assert r_res_ok.json() == {"ok": True, "job_ids": [child_id]}


def test_sse_gapless_snapshot_private_strip_logout_termination_and_orphan_recovery(tmp_path: Path) -> None:
    from visionflow.api.app import create_app
    from visionflow.config import AppConfig

    cfg = AppConfig(data_dir=tmp_path, access_token="sse-secret-tok")
    app = create_app(cfg, start_worker=False, sse_heartbeat_sec=0.15)
    event_bus = app.state.event_bus

    # Gapless snapshot buffering test on EventBus directly:
    # A publish committed while snapshot_fn is in-flight MUST be delivered right after snapshot!
    def _slow_snapshot() -> dict[str, Any]:
        # Simulate concurrent commit occurring during snapshot acquisition
        event_bus.publish(
            "job.updated",
            {"job": {"id": "job_live_1", "muse_task_id": "MUST_STRIP", "status": "videoing"}},
        )
        return {"projects": [], "jobs": [], "assets": [], "provider_status": {}, "server_time": "2026-12-25T00:00:00.000Z"}

    sub = event_bus.subscribe(session_id="sess_test_1", snapshot_fn=_slow_snapshot)
    frames = []
    # Expect: snapshot -> buffered job.updated (stripped!) -> ping
    frames.append(sub.next_event(timeout=1.0))
    frames.append(sub.next_event(timeout=1.0))
    assert frames[0] is not None and frames[0][1] == "snapshot"
    assert frames[1] is not None and frames[1][1] == "job.updated"
    _assert_no_private_keys(frames[1][2])
    assert "muse_task_id" not in frames[1][2]["job"]

    # Revoking cookie session immediately terminates the SSE subscription!
    event_bus.revoke_session("sess_test_1")
    assert sub.next_event(timeout=1.0) is None

    # End-to-end HTTP logout revokes active cookie session in AuthManager -> EventBus
    client = TestClient(app)
    r_login = client.post("/api/auth/login", json={"token": "sse-secret-tok"})
    assert r_login.status_code == 200
    cookie_sid = r_login.cookies.get("vf_session")
    assert cookie_sid

    live_sub = event_bus.subscribe(session_id=cookie_sid, snapshot_fn=lambda: {"projects": [], "jobs": [], "assets": [], "provider_status": {}, "server_time": "2026-12-25T00:00:00.000Z"})
    snap = live_sub.next_event(timeout=1.0)
    assert snap is not None and snap[1] == "snapshot"
    # Cookie-authenticated state change without Origin MUST be rejected with 403 FORBIDDEN!
    assert client.post("/api/auth/logout", json={}).status_code == 403
    assert client.post("/api/auth/logout", json={}, headers={"Origin": "http://testserver"}).status_code == 200
    assert live_sub.next_event(timeout=1.0) is None

    # Startup orphan recovery converges stale 'videoing' job to 'failed' with ZERO video POSTs
    repo = app.state.repo
    prj = repo.create_project(project_type="cinema", title="Orphan Test")
    with repo.db.transaction() as conn:
        repo.insert_job(
            {
                "id": "job_orphan_1",
                "project_id": prj["id"],
                "title": "Orphaned",
                "operation": "new_film",
                "cinema_mode": "native_extend",
                "status": "videoing",
                "active_node": "video",
                "progress": 40,
                "stage_code": "SUBMITTING_VIDEO",
                "steps": [],
                "spec": {},
                "shots": [{"reel": 1, "duration_sec": 12, "submission_phase": "submitting", "muse_task_id": ""}],
                "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )
    # Re-open app -> triggers startup orphan convergence
    app2 = create_app(cfg, start_worker=False)
    recovered = app2.state.repo.get_job_raw("job_orphan_1")
    assert recovered is not None
    assert recovered["status"] == "failed"
    assert recovered["error_code"] == "WORKER_INTERRUPTED"
    assert recovered["shots"][0]["submission_phase"] == "needs_reconciliation"


def test_migrate_legacy_read_only_import(tmp_path: Path) -> None:
    from visionflow.api.app import create_app
    from visionflow.config import AppConfig
    from visionflow.migrate import migrate_legacy_data

    legacy_dir = tmp_path / "legacy_n8n_videos"
    legacy_dir.mkdir(parents=True)

    # 1. Global ref in _refs/ (minimal valid 4x4 PNG without Pillow dependency)
    refs_dir = legacy_dir / "_refs"
    refs_dir.mkdir()
    import struct
    import zlib

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw_rows = b"".join(b"\x00" + (b"\x22\xd3\xee" * 4) for _ in range(4))
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(raw_rows))
        + _chunk(b"IEND", b"")
    )
    ref_file = refs_dir / "hero_ref.png"
    ref_file.write_bytes(png_bytes)

    # 2. gemini_config.json & _admissions.json
    (legacy_dir / "gemini_config.json").write_text(
        json.dumps({"keys": ["AIzaLegacyTestKey123"], "model": "gemini-3.5-flash"}),
        encoding="utf-8",
    )
    idem_id = str(uuid.uuid4())
    (legacy_dir / "_admissions.json").write_text(
        json.dumps({idem_id: {"job_ids": ["job_legacy_root"], "payload_sha256": "abc123"}}),
        encoding="utf-8",
    )

    # 3. Root cinema job + sequel child + failed checkpoint job + awaiting_review screen_dub job
    from visionflow.media.thumbnails import file_sha256

    root_clip = _make_mp4(legacy_dir / "job_legacy_root" / "final.mp4", duration=4.0)
    dub_src = _make_mp4(legacy_dir / "job_legacy_dub" / "source.mp4", duration=4.0)
    (legacy_dir / "jobs_index.json").write_text(
        json.dumps(
            [
                {
                    "id": "job_legacy_root",
                    "title": "Legacy Root Film",
                    "operation": "new_film",
                    "cinema_mode": "native_extend",
                    "status": "done",
                    "output_file": str(root_clip),
                    "duration": 4,
                    "aspect_ratio": "16:9",
                },
                {
                    "id": "job_legacy_seq",
                    "title": "Legacy Sequel",
                    "operation": "extend_film",
                    "cinema_mode": "native_extend",
                    "parent_job_id": "job_legacy_root",
                    "parent_title": "Legacy Root Film",
                    "status": "failed",
                    "error_code": "PROVIDER_TIMEOUT",
                    "shots": [{"reel": 1, "duration_sec": 8, "submission_phase": "submitted", "muse_task_id": "legacy_tid_99"}],
                },
                {
                    "id": "job_legacy_dub",
                    "title": "Legacy Screen Dub",
                    "operation": "screen_dub",
                    "status": "awaiting_review",
                    "source_file": str(dub_src),
                    "dub_plan": {
                        "source_sha256": file_sha256(dub_src),
                        "source_fps": 24.0,
                        "context": "Demo",
                        "voice": "zh-CN-XiaoxiaoNeural",
                        "locale": "zh-CN",
                        "show_hud": True,
                        "privacy_items": [],
                        "cuts": [],
                        "steps": [{"id": "s1", "title": "Step 1", "narration": "Hello", "start_sec": 0.0, "end_sec": 4.0}],
                    },
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    before_snapshot = {str(p.relative_to(legacy_dir)): p.read_bytes() for p in sorted(legacy_dir.rglob("*")) if p.is_file()}

    target_data = tmp_path / "new_vfs_data"
    report = migrate_legacy_data(legacy_dir, target_data)
    assert report["global_assets"] == 1
    assert report["projects"] >= 2
    assert report["jobs"] == 3
    assert report["admissions"] == 1

    # Verify source directory was strictly READ-ONLY (zero bytes modified!)
    after_snapshot = {str(p.relative_to(legacy_dir)): p.read_bytes() for p in sorted(legacy_dir.rglob("*")) if p.is_file()}
    assert before_snapshot == after_snapshot

    # Verify imported data loads cleanly in VisionFlow Studio app!
    app = create_app(AppConfig(data_dir=target_data), start_worker=False)
    repo = app.state.repo
    assert len(repo.list_assets(scope="global")) == 1
    assert app.state.secrets.get_effective()["gemini"]["keys"] == ["AIzaLegacyTestKey123"]
    seq_job = repo.get_job_raw("job_legacy_seq")
    root_job = repo.get_job_raw("job_legacy_root")
    assert seq_job is not None and root_job is not None
    # Root film + sequel grouped into the SAME cinema project!
    assert seq_job["project_id"] == root_job["project_id"]
    assert seq_job["shots"][0]["muse_task_id"] == "legacy_tid_99"
    dub_job = repo.get_job_raw("job_legacy_dub")
    assert dub_job is not None and dub_job["status"] == "awaiting_review"
    assert dub_job["dub_plan"]["source_url"].startswith("/api/media/")
