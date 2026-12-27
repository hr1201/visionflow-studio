from __future__ import annotations

import math
import subprocess
import uuid
from pathlib import Path
from unittest.mock import MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient


def _make_screen_mp4(path: Path, duration: float = 6.0, width: int = 640, height: int = 360) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", f"testsrc2=size={width}x{height}:rate=24:duration={duration:.2f}",
        "-f", "lavfi", "-i", f"sine=frequency=520:duration={duration:.2f}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
        "-c:a", "aac", "-shortest",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == 0, f"ffmpeg failed: {proc.stderr}"
    return path


def _make_tts_mp3(path: Path, duration: float = 2.5) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", f"sine=frequency=660:duration={duration:.2f}",
        "-c:a", "libmp3lame", "-b:a", "96k",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, f"ffmpeg mp3 failed: {proc.stderr}"
    return path


def _build_dub_app(tmp_path: Path):
    from visionflow.api.auth import AuthManager
    from visionflow.api.routes_dubbing import build_dubbing_router
    from visionflow.api.routes_media import build_media_router
    from visionflow.api.routes_projects import build_projects_router
    from visionflow.config import AppConfig
    from visionflow.db.database import Database
    from visionflow.db.repositories import Repository
    from visionflow.dubbing.upload import ChunkedUploadManager
    from visionflow.errors import register_exception_handlers

    cfg = AppConfig(data_dir=tmp_path)
    cfg.ensure_dirs()
    db = Database(cfg.db_path)
    db.initialize()
    repo = Repository(db)
    auth = AuthManager(cfg, repo)
    dispatched: list[str] = []
    uploader = ChunkedUploadManager(cfg, repo, on_job_enqueued=lambda jid: dispatched.append(jid))

    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(build_projects_router(cfg, repo, auth))
    app.include_router(build_media_router(cfg, repo, auth))
    app.include_router(build_dubbing_router(cfg, repo, auth, uploader, on_job_enqueued=lambda jid: dispatched.append(jid)))
    return app, cfg, repo, dispatched


def test_chunked_upload_protocol_replay_conflicts_and_invalid_media(tmp_path: Path) -> None:
    from visionflow.dubbing.upload import CHUNK_SIZE_BYTES

    app, _cfg, repo, dispatched = _build_dub_app(tmp_path)
    client = TestClient(app)

    prj = client.post("/api/projects", json={"type": "screen_dub", "title": "CLI Demo"}).json()
    pid = prj["id"]

    # Create a real video padded past 3 MiB so we test authentic multi-chunk 3,145,728-byte protocol
    raw_mp4 = _make_screen_mp4(tmp_path / "src.mp4", duration=4.0)
    mp4_bytes = raw_mp4.read_bytes()
    # Append harmless trailing MP4 free-space bytes inside a valid 'free' box so FFprobe still validates it!
    pad_needed = max(0, (CHUNK_SIZE_BYTES + 4096) - len(mp4_bytes))
    if pad_needed > 8:
        free_box = pad_needed.to_bytes(4, "big") + b"free" + (b"\x00" * (pad_needed - 8))
        mp4_bytes = mp4_bytes + free_box
    total_size = len(mp4_bytes)
    total_chunks = math.ceil(total_size / CHUNK_SIZE_BYTES)
    assert total_chunks == 2

    c0 = mp4_bytes[:CHUNK_SIZE_BYTES]
    c1 = mp4_bytes[CHUNK_SIZE_BYTES:]
    up_id = str(uuid.uuid4())
    req_id = str(uuid.uuid4())

    def _send_chunk(idx: int, data: bytes, *, upload_id=up_id, request_id=req_id, filename="demo.mp4", tot_sz=total_size, tot_ch=total_chunks):
        fields = {
            "upload_id": upload_id,
            "request_id": request_id,
            "chunk_index": str(idx),
            "total_chunks": str(tot_ch),
            "total_size": str(tot_sz),
            "filename": filename,
        }
        if idx == 0:
            fields.update({"context": "Show CLI login", "voice": "zh-CN-XiaoxiaoNeural", "locale": "zh-CN", "show_hud": "true"})
        return client.post(
            f"/api/projects/{pid}/dubbing/upload-chunk",
            data=fields,
            files={"chunk": ("chunk.bin", data, "application/octet-stream")},
        )

    # Out-of-order chunk 1 before chunk 0 -> 409 CHUNK_OUT_OF_ORDER {expected_chunk_index: 0}
    r_ooo = _send_chunk(1, c1)
    assert r_ooo.status_code == 409
    assert r_ooo.json()["code"] == "CHUNK_OUT_OF_ORDER"
    assert r_ooo.json()["details"] == {"expected_chunk_index": 0}

    # Chunk 0 succeeds -> 200 ChunkResponse
    r0 = _send_chunk(0, c0)
    assert r0.status_code == 200
    assert r0.json() == {
        "ok": True,
        "upload_id": up_id,
        "received_chunks": 1,
        "total_chunks": 2,
        "received_bytes": len(c0),
        "complete": False,
    }

    # Identical chunk 0 replay -> 200 idempotent
    r0_rep = _send_chunk(0, c0)
    assert r0_rep.status_code == 200
    assert r0_rep.json()["received_chunks"] == 1

    # Tampered chunk 0 replay -> 409 UPLOAD_CONFLICT
    tampered_c0 = b"X" + c0[1:]
    r0_bad = _send_chunk(0, tampered_c0)
    assert r0_bad.status_code == 409
    assert r0_bad.json()["code"] == "UPLOAD_CONFLICT"

    # Final chunk 1 -> 202 AcceptedResponse + source_video asset + screen_dub job
    r1 = _send_chunk(1, c1)
    assert r1.status_code == 202
    job_ids = r1.json()["job_ids"]
    assert len(job_ids) == 1
    assert dispatched == job_ids

    # Identical final chunk replay -> same 202 AcceptedResponse, no duplicate dispatch!
    r1_rep = _send_chunk(1, c1)
    assert r1_rep.status_code == 202
    assert r1_rep.json()["job_ids"] == job_ids
    assert len(dispatched) == 1

    # Corrupt single-chunk upload -> 422 INVALID_MEDIA
    bad_bytes = b"definitely not an mp4 video stream" * 20
    r_bad = _send_chunk(
        0,
        bad_bytes,
        upload_id=str(uuid.uuid4()),
        request_id=str(uuid.uuid4()),
        filename="corrupt.mp4",
        tot_sz=len(bad_bytes),
        tot_ch=1,
    )
    assert r_bad.status_code == 422
    assert r_bad.json()["code"] == "INVALID_MEDIA"


def test_dub_vision_analysis_review_reedit_and_bilingual_ffmpeg_render(tmp_path: Path) -> None:
    from visionflow.dubbing.privacy_renderer import render_screen_dub
    from visionflow.dubbing.vision_analyzer import analyze_screen_recording
    from visionflow.media.ffmpeg import probe_av_streams

    app, cfg, repo, dispatched = _build_dub_app(tmp_path)
    client = TestClient(app)

    prj = client.post("/api/projects", json={"type": "screen_dub", "title": "Auth Tutorial"}).json()
    pid = prj["id"]
    src_mp4 = _make_screen_mp4(tmp_path / "rec.mp4", duration=6.0, width=640, height=360)
    raw_bytes = src_mp4.read_bytes()

    r_up = client.post(
        f"/api/projects/{pid}/dubbing/upload-chunk",
        data={
            "upload_id": str(uuid.uuid4()),
            "request_id": str(uuid.uuid4()),
            "chunk_index": "0",
            "total_chunks": "1",
            "total_size": str(len(raw_bytes)),
            "filename": "rec.mp4",
            "context": "Demo settings",
            "voice": "zh-CN-XiaoxiaoNeural",
            "locale": "zh-CN",
            "show_hud": "true",
        },
        files={"chunk": ("rec.mp4", raw_bytes, "application/octet-stream")},
    )
    assert r_up.status_code == 202
    job_id = r_up.json()["job_ids"][0]
    job_row = repo.get_job_raw(job_id)
    assert job_row is not None
    src_asset_id = job_row["spec"]["source_asset_id"]
    src_asset_row = repo.get_asset_row(src_asset_id)
    assert src_asset_row is not None
    stored_src = cfg.data_dir / src_asset_row["rel_path"]

    # Vision analysis (mocking Gemini Vision JSON response)
    fake_gemini = MagicMock()
    fake_gemini.analyze_video_json.return_value = (
        {
            "privacy_items": [
                {"id": "p1", "label": "API Key", "action": "mosaic", "start_sec": 0.5, "end_sec": 2.5, "x": 0.1, "y": 0.1, "width": 0.3, "height": 0.15},
                {"id": "p2", "label": "Email Popup", "action": "cut", "start_sec": 2.5, "end_sec": 3.5, "x": 0.5, "y": 0.5, "width": 0.4, "height": 0.2},
            ],
            "cuts": [],
            "steps": [
                {"id": "s1", "title": "打开设置", "narration": "第一步打开配置面板。", "start_sec": 0.0, "end_sec": 2.5},
                {"id": "s2", "title": "完成验证", "narration": "第二步验证通过。", "start_sec": 3.5, "end_sec": 6.0},
            ],
        },
        "gemini-3.5-flash",
    )
    plan = analyze_screen_recording(
        stored_src,
        src_asset_id,
        context="Demo settings",
        voice="zh-CN-XiaoxiaoNeural",
        locale="zh-CN",
        show_hud=True,
        gemini=fake_gemini,
        work_dir=tmp_path / "an",
    )
    assert plan["source_asset_id"] == src_asset_id
    assert len(plan["privacy_items"]) == 2
    assert len(plan["steps"]) == 2

    # Transition job to awaiting_review
    updated = repo.update_job_fields(job_id, {"status": "awaiting_review", "stage_code": "AWAITING_REVIEW", "dub_plan": plan})
    assert updated is not None
    rev = updated["state_revision"]

    # Review validation: removing entire recording -> 422 INVALID_DUB_PLAN
    r_all_cut = client.put(
        f"/api/jobs/{job_id}/dub-review",
        json={
            "expected_state_revision": rev,
            "context": "Demo",
            "voice": "zh-CN-XiaoxiaoNeural",
            "locale": "zh-CN",
            "show_hud": True,
            "privacy_items": [],
            "cuts": [{"start_sec": 0.0, "end_sec": plan["source_duration_sec"]}],
            "steps": plan["steps"],
        },
    )
    assert r_all_cut.status_code == 422
    assert r_all_cut.json()["code"] == "INVALID_DUB_PLAN"

    # Out-of-bounds box (x + width > 1) -> 422 INVALID_DUB_PLAN
    r_oob = client.put(
        f"/api/jobs/{job_id}/dub-review",
        json={
            "expected_state_revision": rev,
            "context": "Demo",
            "voice": "zh-CN-XiaoxiaoNeural",
            "locale": "zh-CN",
            "show_hud": True,
            "privacy_items": [{**plan["privacy_items"][0], "x": 0.8, "width": 0.4}],
            "cuts": [],
            "steps": plan["steps"],
        },
    )
    assert r_oob.status_code == 422
    assert r_oob.json()["code"] == "INVALID_DUB_PLAN"

    # Stale state_revision -> 409 STATE_REVISION_MISMATCH
    r_stale = client.put(
        f"/api/jobs/{job_id}/dub-review",
        json={
            "expected_state_revision": rev + 99,
            "context": "Demo",
            "voice": "zh-CN-XiaoxiaoNeural",
            "locale": "zh-CN",
            "show_hud": True,
            "privacy_items": plan["privacy_items"],
            "cuts": [],
            "steps": plan["steps"],
        },
    )
    assert r_stale.status_code == 409
    assert r_stale.json()["code"] == "STATE_REVISION_MISMATCH"

    # Valid review save -> 200 JobPublicDTO
    r_save = client.put(
        f"/api/jobs/{job_id}/dub-review",
        json={
            "expected_state_revision": rev,
            "context": "Updated",
            "voice": "zh-CN-XiaoxiaoNeural",
            "locale": "zh-CN",
            "show_hud": True,
            "privacy_items": plan["privacy_items"],
            "cuts": [],
            "steps": plan["steps"],
        },
    )
    assert r_save.status_code == 200
    saved_dto = r_save.json()
    assert saved_dto["state_revision"] == rev + 1

    # End-to-end FFmpeg cut + mosaic + tpad + bilingual HUD render (zh-CN & en-US)
    fake_tts = MagicMock()
    def _synth(text, voice, out_path, **kw):
        # Make step 1 narration 3.2s > 2.5s visual slot to verify tpad freeze-frame sync!
        dur = 3.2 if "一" in text or "First" in text else 1.8
        return _make_tts_mp3(out_path, duration=dur)
    fake_tts.synthesize.side_effect = _synth

    out_zh = tmp_path / "dub_zh.mp4"
    res_zh = render_screen_dub(stored_src, saved_dto["dub_plan"], tmp_path / "w_zh", out_zh, tts_provider=fake_tts)
    info_zh = probe_av_streams(out_zh)
    assert info_zh["valid_video"] is True
    assert info_zh["has_audio"] is True
    # 6s source - 1s cut = 5s, plus ~0.7s tpad extension -> >= 5.2s
    assert info_zh["duration"] >= 5.2
    assert "第 1/2 步" in (tmp_path / "w_zh" / "dub_hud.ass").read_text(encoding="utf-8")

    # English HUD render
    en_plan = {
        **saved_dto["dub_plan"],
        "locale": "en-US",
        "steps": [
            {"id": "s1", "title": "Open Settings", "narration": "First open the settings panel.", "start_sec": 0.0, "end_sec": 2.5},
            {"id": "s2", "title": "Verify Key", "narration": "Second verify the connection.", "start_sec": 3.5, "end_sec": 6.0},
        ],
    }
    out_en = tmp_path / "dub_en.mp4"
    render_screen_dub(stored_src, en_plan, tmp_path / "w_en", out_en, tts_provider=fake_tts)
    assert probe_av_streams(out_en)["valid_video"] is True
    assert "Step 1/2" in (tmp_path / "w_en" / "dub_hud.ass").read_text(encoding="utf-8")

    # Simulate completed publication (media_revision=1), then re-editing returns to awaiting_review preserving media_url!
    out_asset = repo.create_asset(
        project_id=pid,
        kind="final_video",
        role="media",
        name="dub_v1.mp4",
        mime_type="video/mp4",
        rel_path="projects/fake.mp4",
        sha256="a" * 64,
        size_bytes=out_zh.stat().st_size,
        width=info_zh["width"],
        height=info_zh["height"],
        duration_sec=info_zh["duration"],
    )
    done_job = repo.update_job_fields(
        job_id,
        {
            "status": "done",
            "stage_code": "DONE",
            "media_revision": 1,
            "output_asset_id": out_asset["id"],
            "actual_duration": res_zh["duration_sec"],
        },
    )
    assert done_job is not None
    r_reedit = client.put(
        f"/api/jobs/{job_id}/dub-review",
        json={
            "expected_state_revision": done_job["state_revision"],
            "context": "V2 polish",
            "voice": "en-US-AriaNeural",
            "locale": "en-US",
            "show_hud": True,
            "privacy_items": en_plan["privacy_items"],
            "cuts": [],
            "steps": en_plan["steps"],
        },
    )
    assert r_reedit.status_code == 200
    reedit_dto = r_reedit.json()
    assert reedit_dto["status"] == "awaiting_review"
    assert reedit_dto["media_url"] == f"/api/media/{out_asset['id']}"
    assert reedit_dto["media_revision"] == 1

    # Submit dub-render -> 202 AcceptedResponse + idempotent replay
    render_req_id = str(uuid.uuid4())
    r_ren = client.post(
        f"/api/jobs/{job_id}/dub-render",
        json={"request_id": render_req_id, "expected_state_revision": reedit_dto["state_revision"]},
    )
    assert r_ren.status_code == 202
    assert r_ren.json() == {"ok": True, "job_ids": [job_id]}

    r_ren_rep = client.post(
        f"/api/jobs/{job_id}/dub-render",
        json={"request_id": render_req_id, "expected_state_revision": reedit_dto["state_revision"]},
    )
    assert r_ren_rep.status_code == 202
    assert r_ren_rep.json() == {"ok": True, "job_ids": [job_id]}
