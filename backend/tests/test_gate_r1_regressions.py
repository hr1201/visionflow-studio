from __future__ import annotations

import json
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient


def _make_solid_or_box_mp4(
    path: Path,
    *,
    width: int,
    height: int,
    duration: float,
    fps: int = 24,
    box_spec: str | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-f", "lavfi", "-i", f"color=c=0x000000:s={width}x{height}:r={fps}:d={duration:.3f}"]
    if box_spec:
        cmd.extend(["-vf", box_spec])
    cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast", "-crf", "10", str(path)])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == 0, proc.stderr
    return path


def _sample_region_max_red(video_path: Path, *, t: float | None = None, frame_n: int | None = None, x: int, y: int, w: int, h: int) -> float:
    """Decode exact frame (by integer frame index or output-side timestamp) and compute average R channel inside crop(w,h,x,y)."""
    if frame_n is not None:
        cmd = [
            "ffmpeg", "-v", "error", "-i", str(video_path),
            "-vf", f"select='eq(n\\,{int(frame_n)})',crop={w}:{h}:{x}:{y}",
            "-fps_mode", "passthrough", "-frames:v", "1",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
    else:
        cmd = [
            "ffmpeg", "-v", "error", "-i", str(video_path), "-ss", f"{float(t or 0.0):.4f}",
            "-frames:v", "1", "-vf", f"crop={w}:{h}:{x}:{y}",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
    proc = subprocess.run(cmd, capture_output=True, timeout=30, check=False)
    assert proc.returncode == 0 and len(proc.stdout) >= w * h * 3
    raw = proc.stdout[: w * h * 3]
    reds = raw[0::3]
    return sum(reds) / float(len(reds))


def test_p0_01_credential_origin_binding_and_cross_origin_download_isolation(tmp_path: Path) -> None:
    from visionflow.api.app import create_app
    from visionflow.config import AppConfig

    cfg = AppConfig(
        data_dir=tmp_path,
        env_video_api_base="http://127.0.0.1:18610",
        env_video_api_key="origin-a-secret",
        env_llm_api_base="https://llm-a.example.com",
        env_llm_api_key="llm-a-secret",
    )
    app = create_app(cfg, start_worker=False)
    client = TestClient(app)
    vp = app.state.video_provider

    # 1. Override base with different origin WITHOUT override key MUST NOT inherit stored key!
    base, key, _m, _cd = vp.resolve_video_endpoint(api_base_override="https://evil.example.com")
    assert base == "https://evil.example.com"
    assert key is None

    # 2. Cross-origin image & video delivery MUST strip Authorization header (including across 302 redirects!)
    seen_headers: list[tuple[str, str | None]] = []

    def fake_get(url: str, **kwargs):
        hdrs = kwargs.get("headers") or {}
        seen_headers.append((url, hdrs.get("Authorization")))
        if url.startswith("http://127.0.0.1:18610/v1/videos/"):
            m = MagicMock(status_code=302, headers={"location": "https://cdn.other.example/signed.mp4"})
            return m
        resp = MagicMock(status_code=200, headers={}, content=b"fake-media-bytes")
        resp.__enter__.return_value = resp
        resp.__exit__.return_value = False
        resp.iter_content.return_value = [b"fake-media-bytes"]
        return resp

    with patch("requests.get", side_effect=fake_get):
        vp.download_video("tid1", tmp_path / "dl.mp4")

    assert seen_headers[0] == ("http://127.0.0.1:18610/v1/videos/tid1/content", "Bearer origin-a-secret")
    assert seen_headers[1] == ("https://cdn.other.example/signed.mp4", None)  # Stripped cross-origin!

    # 3. Changing stored video.api_base origin via PUT /api/settings without new api_key clears old key!
    r_ch = client.put("/api/settings", json={"video": {"api_base": "https://video-b.example.com"}})
    assert r_ch.status_code == 200
    assert r_ch.json()["video"]["api_key_masked"] is None
    assert app.state.secrets.get_effective()["video"]["api_key"] is None

    # 4. P2-03: key-only LLM update works when independent llm.api_base came from env var
    r_llm_k = client.put("/api/settings", json={"llm": {"api_key": "llm-a-rotated"}})
    assert r_llm_k.status_code == 200
    assert app.state.secrets.get_effective()["llm"]["api_key"] == "llm-a-rotated"

    # Changing LLM origin without replacement key clears stored LLM key
    r_llm_o = client.put("/api/settings", json={"llm": {"api_base": "https://llm-b.example.com"}})
    assert r_llm_o.status_code == 200
    assert r_llm_o.json()["llm"]["api_key_masked"] is None


def test_p0_03_video_submission_forbids_redirects_single_post_only(tmp_path: Path) -> None:
    from visionflow.config import AppConfig, SecretsStore
    from visionflow.providers.video_api import OpenAICompatVideoProvider, VideoSubmissionAmbiguousError

    cfg = AppConfig(data_dir=tmp_path, env_video_api_base="http://127.0.0.1:18610", env_video_api_key="tok")
    vp = OpenAICompatVideoProvider(SecretsStore(cfg))

    post_calls: list[dict[str, Any]] = []

    def fake_post(url: str, **kwargs):
        post_calls.append({"url": url, "allow_redirects": kwargs.get("allow_redirects")})
        return MagicMock(status_code=307, headers={"location": "http://127.0.0.1:18610/v1/videos-alt"})

    # JSON submission
    with patch("requests.post", side_effect=fake_post):
        with pytest.raises(VideoSubmissionAmbiguousError):
            vp.submit_video(prompt="test", seconds=8, size="1280x720")
    assert len(post_calls) == 1
    assert post_calls[0]["allow_redirects"] is False

    # Multipart submission
    dummy_img = tmp_path / "ref.jpg"
    dummy_img.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 64)
    post_calls.clear()
    with patch("requests.post", side_effect=fake_post):
        with pytest.raises(VideoSubmissionAmbiguousError):
            vp.submit_video(prompt="test", seconds=8, size="1280x720", reference_images=[dummy_img])
    assert len(post_calls) == 1
    assert post_calls[0]["allow_redirects"] is False


def test_p0_02_one_frame_privacy_mask_and_padded_640x180_geometry(tmp_path: Path) -> None:
    from visionflow.dubbing.privacy_renderer import (
        clamp_pixel_box,
        compute_canvas_transform,
        remap_privacy_intervals,
        render_screen_dub,
    )

    # 1. Single-frame exposures at 24fps (41.67ms), 30fps (33.33ms), 60fps (16.67ms) are ALL preserved!
    kept = [(0.0, 4.0)]
    for dur_s in (1 / 24.0, 1 / 30.0, 1 / 60.0):
        mapped = remap_privacy_intervals(1.0, 1.0 + dur_s, kept, fps=24.0, post_cut_dur=4.0)
        assert len(mapped) == 1
        assert mapped[0][1] - mapped[0][0] >= (1 / 24.0) - 1e-4

    # 2. Padded 640x180 recording (padded vertically to 640x320, pad_y=70):
    # Paint a bright pure-red secret stripe with checkered detail inside y=[0.05..0.15] (rows 9..27 of original -> rows 79..97 of padded!).
    tf = compute_canvas_transform(640, 180)
    assert tf["out_w"] == 640 and tf["out_h"] == 320 and tf["pad_y"] == 70
    rx, ry, rw, rh = clamp_pixel_box(0.10, 0.05, 0.30, 0.10, 640, 320, transform=tf)
    # Must cover padded vertical pixels 79..97 (NOT old buggy 16..48!)
    assert ry <= 79 and (ry + rh) >= 97

    # Real decoded-frame FFmpeg verification: bright red 2px stripes at original y=9..27 inside 640x180!
    # Blur will smear the 2px bright red stripe against black surrounding pixels, measurably dropping peak red inside the stripe.
    box_filter = (
        "drawbox=x=80:y=14:w=160:h=4:color=red:t=fill:enable='between(t,0.99,1.02)'"
    )
    src = _make_solid_or_box_mp4(tmp_path / "flat_640x180.mp4", width=640, height=180, duration=2.0, fps=24, box_spec=box_filter)

    plan_masked = {
        "source_asset_id": "ast_x",
        "source_url": "/api/media/ast_x",
        "source_duration_sec": 2.0,
        "source_width": 640,
        "source_height": 180,
        "source_fps": 24.0,
        "context": "",
        "voice": "en-US-AriaNeural",
        "locale": "en-US",
        "show_hud": False,
        "privacy_items": [
            # Ultra-short 20ms (~0.5 frame!) mask covering the flash on the padded 640x180 frame
            {"id": "p1", "label": "Secret", "action": "blur", "start_sec": 1.00, "end_sec": 1.02, "x": 0.10, "y": 0.05, "width": 0.30, "height": 0.10}
        ],
        "cuts": [],
        "steps": [{"id": "s1", "title": "S1", "narration": "Check", "start_sec": 0.0, "end_sec": 2.0}],
    }
    plan_unmasked = {**plan_masked, "privacy_items": []}

    out_unmasked = tmp_path / "unmasked.mp4"
    out_masked = tmp_path / "masked.mp4"
    render_screen_dub(src, plan_unmasked, tmp_path / "w_un", out_unmasked, tts_provider=None)
    render_screen_dub(src, plan_masked, tmp_path / "w_mk", out_masked, tts_provider=None)

    # Padded position of y=14..18 is y=84..88 (pad_y=70) at exact frame #24 (t=1.000s)
    red_unmasked = _sample_region_max_red(out_unmasked, t=1.000, x=90, y=84, w=120, h=4)
    red_masked = _sample_region_max_red(out_masked, t=1.000, x=90, y=84, w=120, h=4)
    assert red_unmasked > 140.0
    assert red_masked < red_unmasked * 0.55  # Sensitive pixels demonstrably obscured at the exact padded coordinates!


def test_p0_04_p1_11_p1_12_checkpoint_invariants_fingerprint_and_migration_recovery(tmp_path: Path) -> None:
    from visionflow.cinema.native_runner import CinemaExecutionError, evaluate_resume_mode, execute_native_cinema_job
    from visionflow.jobs.state_machine import project_job_public
    from visionflow.migrate import migrate_legacy_data

    # 1. P0-04: Shot with completed_task_id and missing/unsubmitted phase MUST NOT authorize generate_remaining!
    incomplete_state = {
        "shots": [
            {"reel": 1, "duration_sec": 12, "completed_task_id": "remote_billed_1", "muse_task_id": ""},
        ]
    }
    assert evaluate_resume_mode("failed", "cinema", incomplete_state) is None

    # 2. P1-11: Changed fingerprint with retained checkpoint refuses incompatible reuse & issues ZERO POSTs!
    clip1 = _make_solid_or_box_mp4(tmp_path / "c1.mp4", width=320, height=320, duration=4.0)
    from visionflow.media.thumbnails import file_sha256

    settings = {
        "title": "FP Test", "script": "Scene A", "duration_sec": 12, "aspect_ratio": "16:9",
        "director_preset": "auto", "style_bible": "", "protagonist": "",
        "character_asset_id": None, "scene_asset_id": None, "cinema_mode": "native_extend", "locale": "en-US",
    }
    bp = {"title": "FP Test", "synopsis": "", "reels": [{"reel": 1, "duration_sec": 12, "subject": "A", "environment": "B", "action": "C", "camera": "", "lighting": "", "sound": "", "dialogue": []}]}
    state_fp = {
        "shots": [
            {
                "reel": 1, "duration_sec": 12, "is_extend": False,
                "submission_phase": "committed", "completed_task_id": "t1", "muse_task_id": "",
                "clip_file": str(clip1), "clip_digest": file_sha256(clip1), "video_ok": True,
                "generation_fingerprint": "old_different_fingerprint_hash",
            }
        ]
    }
    vp = MagicMock()
    with pytest.raises(CinemaExecutionError) as ei:
        execute_native_cinema_job(
            work_dir=tmp_path / "fp_job", settings=settings, blueprint=bp,
            internal_state=state_fp, video_provider=vp, on_checkpoint=lambda s: None,
        )
    assert ei.value.error_code == "NEEDS_RECONCILIATION"
    vp.submit_video.assert_not_called()

    # 3. P1-12 & P1-04: Migration sanitizes traversal IDs, blocks incomplete billed shots, restores blueprint & parent isolation
    leg = tmp_path / "leg"
    leg.mkdir()
    root_mp4 = _make_solid_or_box_mp4(leg / "root.mp4", width=320, height=320, duration=4.0)
    (leg / "jobs_index.json").write_text(
        json.dumps([
            {"id": "job_root", "title": "Root", "operation": "new_film", "status": "done", "output_file": str(root_mp4), "duration": 4},
            {
                "id": "../../evil_id",
                "title": "Billed Incomplete",
                "operation": "new_film",
                "status": "failed",
                "shots": [{"reel": 1, "duration_sec": 12, "completed_task_id": "billed_99", "clip_file": "/etc/passwd"}],
            },
            {
                "id": "job_seq_rec",
                "title": "Recoverable Sequel",
                "operation": "extend_film",
                "parent_job_id": "job_root",
                "status": "failed",
                "shots": [{"reel": 1, "duration_sec": 8, "submission_phase": "submitted", "muse_task_id": "tid_ok"}],
            },
        ]),
        encoding="utf-8",
    )
    target = tmp_path / "migrated_data"
    migrate_legacy_data(leg, target)

    from visionflow.api.app import create_app
    from visionflow.config import AppConfig

    app = create_app(AppConfig(data_dir=target), start_worker=False)
    jobs = app.state.repo.list_jobs_raw()
    evil_job = next(j for j in jobs if j["title"] == "Billed Incomplete")
    assert ".." not in evil_job["id"] and "/" not in evil_job["id"]
    assert evil_job["shots"][0]["clip_file"] == ""
    assert evil_job["shots"][0]["submission_phase"] == "needs_reconciliation"
    assert project_job_public(evil_job)["resume_mode"] is None

    seq_job = next(j for j in jobs if j["id"] == "job_seq_rec")
    assert isinstance(seq_job["spec"].get("blueprint"), dict)
    assert Path(seq_job["spec"]["parent_isolated_file"]).is_file()
    assert project_job_public(seq_job)["resume_mode"] == "poll_existing"


def test_p1_06_p1_07_p1_09_p1_10_p1_13_p1_15_p1_16_p1_17_regressions(tmp_path: Path) -> None:
    from visionflow.api.app import create_app
    from visionflow.config import AppConfig

    cfg = AppConfig(data_dir=tmp_path, access_token="tok-v1")
    app = create_app(cfg, start_worker=False)
    repo = app.state.repo
    client = TestClient(app)
    hdr = {"Authorization": "Bearer tok-v1"}

    # P1-17: Invalid image JSON returns 422 VALIDATION_ERROR with structured details.issues (NOT 503!)
    r_inv_img = client.post("/api/assets", headers=hdr, json={"name": "", "role": "invalid_role", "image_base64": "short"})
    assert r_inv_img.status_code == 422
    assert r_inv_img.json()["code"] == "VALIDATION_ERROR"
    assert len(r_inv_img.json()["details"].get("issues") or []) >= 1

    # P1-03: Session token rotation invalidates previously issued cookies immediately
    r_login = client.post("/api/auth/login", json={"token": "tok-v1"})
    assert r_login.status_code == 200
    cookie = r_login.cookies.get("vf_session")
    assert cookie and app.state.auth.is_session_valid(cookie) is True
    cfg.access_token = "tok-v2-rotated"
    assert app.state.auth.is_session_valid(cookie) is False
    cfg.access_token = "tok-v1"

    # P1-13: Delete referenced cinema input asset (stored in spec.settings.*) & pre-analysis dubbing source -> 409 ASSET_IN_USE
    import base64, struct, zlib
    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0)) + _chunk(b"IDAT", zlib.compress(b"".join(b"\x00" + b"\xff\x00\x00" * 4 for _ in range(4)))) + _chunk(b"IEND", b"")

    c_prj = client.post("/api/projects", headers=hdr, json={"type": "cinema", "title": "Ref Guard"}).json()
    g_ast = client.post("/api/assets", headers=hdr, json={"name": "Hero", "role": "character", "image_base64": base64.b64encode(png).decode()}).json()
    r_shoot = client.post(
        f"/api/projects/{c_prj['id']}/cinema/shoot",
        headers=hdr,
        json={
            "request_id": str(uuid.uuid4()),
            "mode": "direct",
            "batch": False,
            "settings": {
                "title": "Active Film", "script": "Hero walks", "duration_sec": 8, "aspect_ratio": "16:9",
                "director_preset": "auto", "style_bible": "", "protagonist": "",
                "character_asset_id": g_ast["id"], "scene_asset_id": None,
                "cinema_mode": "native_extend", "locale": "en-US",
            },
        },
    )
    assert r_shoot.status_code == 202
    r_del_in_use = client.delete(f"/api/assets/{g_ast['id']}", headers=hdr)
    assert r_del_in_use.status_code == 409
    assert r_del_in_use.json()["code"] == "ASSET_IN_USE"

    # P1-07, P1-09, P1-10, P1-13: Dubbing upload cover hygiene, source protection before analysis, invalid media cleanup, and post-archive replay!
    d_prj = client.post("/api/projects", headers=hdr, json={"type": "screen_dub", "title": "Dub Guard"}).json()
    dpid = d_prj["id"]

    # Invalid media final chunk leaves clean DB + removed staging dir so upload_id can be cleanly reused
    reuse_uid = str(uuid.uuid4())
    bad_mp4 = b"not a valid video" * 10
    r_bad = client.post(
        f"/api/projects/{dpid}/dubbing/upload-chunk",
        headers=hdr,
        data={
            "upload_id": reuse_uid, "request_id": str(uuid.uuid4()), "chunk_index": "0",
            "total_chunks": "1", "total_size": str(len(bad_mp4)), "filename": "bad.mp4",
            "context": "", "voice": "zh-CN-XiaoxiaoNeural", "locale": "zh-CN", "show_hud": "true",
        },
        files={"chunk": ("bad.mp4", bad_mp4, "application/octet-stream")},
    )
    assert r_bad.status_code == 422 and r_bad.json()["code"] == "INVALID_MEDIA"
    assert not (cfg.uploads_dir / reuse_uid).exists()

    # Valid upload with empty context "" (P2-04) succeeds with reuse_uid!
    good_mp4 = _make_solid_or_box_mp4(tmp_path / "good_dub.mp4", width=320, height=320, duration=3.0).read_bytes()
    good_req = str(uuid.uuid4())
    r_ok = client.post(
        f"/api/projects/{dpid}/dubbing/upload-chunk",
        headers=hdr,
        data={
            "upload_id": reuse_uid, "request_id": good_req, "chunk_index": "0",
            "total_chunks": "1", "total_size": str(len(good_mp4)), "filename": "good.mp4",
            "context": "", "voice": "zh-CN-XiaoxiaoNeural", "locale": "zh-CN", "show_hud": "true",
        },
        files={"chunk": ("good.mp4", good_mp4, "application/octet-stream")},
    )
    assert r_ok.status_code == 202
    dub_jid = r_ok.json()["job_ids"][0]

    # P1-07: Project cover MUST NOT be set to unredacted source recording thumbnail!
    d_prj_after = client.get(f"/api/projects/{dpid}", headers=hdr).json()
    assert d_prj_after["cover_asset_id"] is None

    # P1-13: Source video is protected BEFORE analysis populates dub_plan!
    src_aid = repo.get_job_raw(dub_jid)["spec"]["source_asset_id"]
    r_del_src = client.delete(f"/api/assets/{src_aid}", headers=hdr)
    assert r_del_src.status_code == 409 and r_del_src.json()["code"] == "ASSET_IN_USE"

    # P1-06: Running screen_dub worker when both vision providers are unconfigured MUST fail explicitly with PRIVACY_SCAN_FAILED!
    app.state.worker.run_job(dub_jid)
    failed_dub = client.get(f"/api/jobs/{dub_jid}", headers=hdr).json()
    assert failed_dub["status"] == "failed"
    assert failed_dub["error_code"] == "PRIVACY_SCAN_FAILED"
    assert failed_dub["resume_mode"] == "reanalyze"

    # P1-09: Archive project, then replay identical final upload -> STILL returns original 202!
    assert client.patch(f"/api/projects/{dpid}", headers=hdr, json={"status": "archived"}).status_code == 200
    r_rep_arch = client.post(
        f"/api/projects/{dpid}/dubbing/upload-chunk",
        headers=hdr,
        data={
            "upload_id": reuse_uid, "request_id": good_req, "chunk_index": "0",
            "total_chunks": "1", "total_size": str(len(good_mp4)), "filename": "good.mp4",
            "context": "", "voice": "zh-CN-XiaoxiaoNeural", "locale": "zh-CN", "show_hud": "true",
        },
        files={"chunk": ("good.mp4", good_mp4, "application/octet-stream")},
    )
    assert r_rep_arch.status_code == 202
    assert r_rep_arch.json()["job_ids"] == [dub_jid]

    # Conflicting metadata on replay -> 409 UPLOAD_CONFLICT
    r_conf_meta = client.post(
        f"/api/projects/{dpid}/dubbing/upload-chunk",
        headers=hdr,
        data={
            "upload_id": reuse_uid, "request_id": good_req, "chunk_index": "0",
            "total_chunks": "1", "total_size": str(len(good_mp4)), "filename": "good.mp4",
            "context": "DIFFERENT CONTEXT", "voice": "zh-CN-XiaoxiaoNeural", "locale": "zh-CN", "show_hud": "true",
        },
        files={"chunk": ("good.mp4", good_mp4, "application/octet-stream")},
    )
    assert r_conf_meta.status_code == 409 and r_conf_meta.json()["code"] == "UPLOAD_CONFLICT"

    # P1-15: Logout during SSE snapshot construction MUST close stream with zero snapshot delivered!
    bus = app.state.event_bus
    def _snap_with_logout():
        bus.revoke_session("sess_race_1")
        return {"projects": [], "jobs": [], "assets": [], "provider_status": {}, "server_time": "2026-12-25T00:00:00.000Z"}
    sub_rev = bus.subscribe(session_id="sess_race_1", snapshot_fn=_snap_with_logout)
    assert sub_rev.is_closed is True
    assert sub_rev.next_event(timeout=0.2) is None

    # P1-16: Snapshot buffering beyond queue capacity MUST NOT deadlock EventBus or interrupt other active consumers!
    import threading
    healthy_sub = bus.subscribe(session_id=None, snapshot_fn=lambda: {"projects": [], "jobs": [], "assets": [], "provider_status": {}, "server_time": "t0"})
    assert healthy_sub.next_event(timeout=0.5)[1] == "snapshot"
    received_alive = threading.Event()

    def _drain_healthy():
        while not healthy_sub.is_closed:
            ev = healthy_sub.next_event(timeout=0.5)
            if ev is None:
                break
            if ev[1] == "project.deleted" and ev[2].get("project_id") == "prj_alive":
                received_alive.set()
                break

    drainer = threading.Thread(target=_drain_healthy, daemon=True)
    drainer.start()

    def _overflowing_snapshot():
        import time
        for i in range(300):
            bus.publish("job.deleted", {"job_id": f"j_{i}", "project_id": "p"})
            if i % 40 == 0:
                time.sleep(0.01)
        return {"projects": [], "jobs": [], "assets": [], "provider_status": {}, "server_time": "t1"}

    overflow_sub = bus.subscribe(session_id=None, snapshot_fn=_overflowing_snapshot)
    assert overflow_sub.is_closed is True
    # Global bus remains completely responsive for healthy active subscribers!
    bus.publish("project.deleted", {"project_id": "prj_alive"})
    assert received_alive.wait(timeout=3.0) is True
    healthy_sub.close()
    drainer.join(timeout=1.0)


def test_r2_all_remaining_p0_and_p1_blockers(tmp_path: Path) -> None:
    from visionflow.api.app import create_app
    from visionflow.cinema.legacy_runner import execute_legacy_cinema_job
    from visionflow.cinema.native_runner import CinemaExecutionError
    from visionflow.config import AppConfig, SecretsStore, load_config
    from visionflow.dubbing.privacy_renderer import remap_privacy_frame_ranges, render_screen_dub
    from visionflow.dubbing.upload import CHUNK_SIZE_BYTES
    from visionflow.dubbing.vision_analyzer import _normalize_vision_output
    from visionflow.jobs.state_machine import project_job_public
    from visionflow.jobs.worker import WorkerFencedError
    from visionflow.media.thumbnails import file_sha256
    from visionflow.migrate import migrate_legacy_data
    from visionflow.providers.video_api import OpenAICompatVideoProvider, VideoSubmissionAmbiguousError

    # 1. P1-01: Loopback defaults without env overrides
    assert AppConfig().host == "127.0.0.1"
    with patch.dict("os.environ", {}, clear=False):
        import os
        old_h = os.environ.pop("VF_HOST", None)
        try:
            assert load_config().host == "127.0.0.1"
        finally:
            if old_h is not None:
                os.environ["VF_HOST"] = old_h

    # 2. P0-R2-01: Exact 24fps frame 25 counterexample (1.0416667..1.0833333) masked via integer between(n,s,e)!
    fr = remap_privacy_frame_ranges(25 / 24.0, 26 / 24.0, [(0.0, 2.0)], fps=24.0, post_cut_dur=2.0)
    assert fr == [(25, 26)]
    box_f25 = "drawbox=x=80:y=14:w=160:h=4:color=red:t=fill:enable='eq(n,25)'"
    src_f25 = _make_solid_or_box_mp4(tmp_path / "f25.mp4", width=640, height=180, duration=2.0, fps=24, box_spec=box_f25)
    plan_f25 = {
        "source_asset_id": "ast_f25", "source_url": "/api/media/ast_f25",
        "source_duration_sec": 2.0, "source_width": 640, "source_height": 180, "source_fps": 24.0,
        "context": "", "voice": "en-US-AriaNeural", "locale": "en-US", "show_hud": False,
        "privacy_items": [{"id": "p25", "label": "F25", "action": "blur", "start_sec": 25 / 24.0, "end_sec": 26 / 24.0, "x": 0.10, "y": 0.05, "width": 0.30, "height": 0.10}],
        "cuts": [],
        "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 2.0}],
    }
    out_f25_un = tmp_path / "f25_un.mp4"
    out_f25_mk = tmp_path / "f25_mk.mp4"
    render_screen_dub(src_f25, {**plan_f25, "privacy_items": []}, tmp_path / "wf25u", out_f25_un, tts_provider=None)
    render_screen_dub(src_f25, plan_f25, tmp_path / "wf25m", out_f25_mk, tts_provider=None)
    r_un = _sample_region_max_red(out_f25_un, frame_n=25, x=90, y=84, w=120, h=4)
    r_mk = _sample_region_max_red(out_f25_mk, frame_n=25, x=90, y=84, w=120, h=4)
    assert r_un > 140.0 and r_mk < r_un * 0.55

    # 3. P0-R2-02: Persisted credential origin binding survives restarts & env base changes!
    sdir = tmp_path / "sec_restart"
    c1 = AppConfig(data_dir=sdir, env_video_api_base="https://provider-a.example.com")
    c1.ensure_dirs()
    SecretsStore(c1).update({"video": {"api_key": "secret-for-a"}})
    assert SecretsStore(c1).get_effective()["video"]["api_key"] == "secret-for-a"
    # Restart with changed env base -> saved key for provider-a MUST NOT pair with provider-b!
    c2 = AppConfig(data_dir=sdir, env_video_api_base="https://provider-b.example.com")
    assert SecretsStore(c2).get_effective()["video"]["api_key"] is None

    # 4. P0-R2-04: HTTP 204 No Content on submit_video MUST raise VideoSubmissionAmbiguousError!
    vp204 = OpenAICompatVideoProvider(SecretsStore(c1))
    with patch("requests.post", return_value=MagicMock(status_code=204, text="")):
        with pytest.raises(VideoSubmissionAmbiguousError):
            vp204.submit_video(prompt="p", seconds=8, size="1280x720")

    # 5. P1-06: Empty {} vision output MUST be rejected (never treated as zero-PII success!)
    with pytest.raises(ValueError):
        _normalize_vision_output(
            {}, source_asset_id="a1", probe={"duration": 4.0, "width": 640, "height": 360, "fps": 24.0},
            context="", voice="en-US-AriaNeural", locale="en-US", show_hud=True,
        )

    # 6. P1-05: project_job_public boundary strips dirty historical error_message / URLs / paths!
    dirty_pub = project_job_public({
        "id": "j_dirty", "project_id": "p1", "title": "T", "operation": "new_film", "cinema_mode": "native_extend",
        "status": "failed", "stage_code": "FAILED", "stage_text": "Crash at /var/secret/path Bearer secret123",
        "error_code": "RENDER_FAILED", "error_message": "FFmpeg failed at C:\\secret\\file.mp4 https://tok.example/?k=1",
        "steps": [], "shots": [], "spec": {}, "created_at": "2026-12-25T00:00:00.000Z", "updated_at": "2026-12-25T00:00:00.000Z",
    })
    assert "secret" not in (dirty_pub["error"] or "") and "secret" not in dirty_pub["stage_text"]

    # 7. P0-R2-03: Hard worker fencing aborts stale worker before issuing billable POST!
    app_w = create_app(AppConfig(data_dir=tmp_path / "fence"), start_worker=False)
    prj_w = app_w.state.repo.create_project(project_type="cinema", title="Fence")
    did_orig = str(uuid.uuid4())
    with app_w.state.repo.db.transaction() as conn:
        app_w.state.repo.insert_job(
            {
                "id": "job_fence_1", "project_id": prj_w["id"], "title": "F", "operation": "new_film",
                "cinema_mode": "native_extend", "status": "videoing", "active_node": "video",
                "steps": [], "spec": {}, "shots": [], "dispatch_id": did_orig,
            },
            conn,
        )
    app_w.state.repo.update_job_fields("job_fence_1", {"worker_owner": "dead_owner"}, bump_state_revision=False)
    assert app_w.state.worker.converge_orphaned_jobs(startup=True) == 1
    after_conv = app_w.state.repo.get_job_raw("job_fence_1")
    assert after_conv is not None and after_conv["dispatch_id"] != did_orig
    with pytest.raises(WorkerFencedError):
        app_w.state.worker._update_owned("job_fence_1", did_orig, {"progress": 50})

    # 8. P1-11: Legacy runner enforces generation_fingerprint on render_only!
    leg_c = _make_solid_or_box_mp4(tmp_path / "leg_fp.mp4", width=320, height=320, duration=4.0)
    leg_st = {
        "shots": [{
            "reel": 1, "duration_sec": 8, "submission_phase": "committed", "completed_task_id": "t1",
            "muse_task_id": "", "clip_file": str(leg_c), "clip_digest": file_sha256(leg_c),
            "video_ok": True, "generation_fingerprint": "wrong_legacy_fp",
        }]
    }
    with pytest.raises(CinemaExecutionError) as lei:
        execute_legacy_cinema_job(
            work_dir=tmp_path / "leg_w",
            settings={"title": "L", "script": "S", "duration_sec": 8, "aspect_ratio": "16:9", "cinema_mode": "storyboard_i2v", "locale": "en-US"},
            blueprint={"title": "L", "synopsis": "", "reels": [{"reel": 1, "duration_sec": 8, "subject": "S", "environment": "", "action": "", "camera": "", "lighting": "", "sound": "", "dialogue": []}]},
            internal_state=leg_st, video_provider=MagicMock(), selected_resume_mode="render_only", on_checkpoint=lambda s: None,
        )
    assert lei.value.error_code == "CHECKPOINT_INVALID"

    # 9. P0-R2-05, P1-04, P1-12: Protected phase wins over local clip; unmanaged image_file dropped; 2nd-gen sequel isolated!
    leg_r2 = tmp_path / "leg_r2"
    leg_r2.mkdir()
    r_mp4 = _make_solid_or_box_mp4(leg_r2 / "r.mp4", width=320, height=320, duration=4.0)
    g1_mp4 = _make_solid_or_box_mp4(leg_r2 / "g1.mp4", width=320, height=320, duration=4.0)
    (leg_r2 / "jobs_index.json").write_text(
        json.dumps([
            {"id": "job_r", "title": "Root", "operation": "new_film", "status": "done", "output_file": str(r_mp4), "duration": 4},
            {"id": "z_gen1", "title": "Gen1", "operation": "extend_film", "parent_job_id": "job_r", "status": "done", "output_file": str(g1_mp4), "duration": 4},
            # Alphabetically BEFORE z_gen1! Second-pass isolation MUST still isolate z_gen1 for a_gen2!
            {
                "id": "a_gen2", "title": "Gen2", "operation": "extend_film", "parent_job_id": "z_gen1", "status": "failed",
                "shots": [{"reel": 1, "duration_sec": 8, "submission_phase": "submitted", "muse_task_id": "t_g2", "image_file": "/etc/outside.png"}],
            },
            # Protected phase WITH valid local clip + video_ok=True MUST NOT become committed!
            {
                "id": "job_prot", "title": "Prot", "operation": "new_film", "status": "failed",
                "shots": [{"reel": 1, "duration_sec": 8, "submission_phase": "needs_reconciliation", "muse_task_id": "keep_me", "clip_file": str(r_mp4), "video_ok": True}],
            },
            # Missing clip with prior video_ok=True MUST NOT downgrade to unsubmitted!
            {
                "id": "job_missing_clip", "title": "MissingClip", "operation": "new_film", "status": "failed",
                "shots": [{"reel": 1, "duration_sec": 8, "clip_file": str(leg_r2 / "gone.mp4"), "video_ok": True}],
            },
        ]),
        encoding="utf-8",
    )
    mig_out = tmp_path / "mig_r2"
    migrate_legacy_data(leg_r2, mig_out)
    app_m = create_app(AppConfig(data_dir=mig_out), start_worker=False)
    j_g2 = app_m.state.repo.get_job_raw("a_gen2")
    assert j_g2 is not None and Path(j_g2["spec"]["parent_isolated_file"]).is_file()
    assert j_g2["shots"][0]["image_file"] == ""  # Unmanaged outside image_file stripped!
    j_prot = app_m.state.repo.get_job_raw("job_prot")
    assert j_prot is not None and j_prot["shots"][0]["submission_phase"] == "needs_reconciliation" and j_prot["shots"][0]["muse_task_id"] == "keep_me"
    j_mc = app_m.state.repo.get_job_raw("job_missing_clip")
    assert j_mc is not None and j_mc["shots"][0]["submission_phase"] == "needs_reconciliation"

    # 10. P1-07, P1-08, P1-09, P1-10: Historical dub cover cleanup, ASGI 413 limit, post-delete multi-chunk replay & staging cleanup!
    app_d = create_app(AppConfig(data_dir=tmp_path / "dub_r2"), start_worker=False)
    cl_d = TestClient(app_d)
    dp = cl_d.post("/api/projects", json={"type": "screen_dub", "title": "DelReplay"}).json()
    dpid = dp["id"]
    # Simulate historical unsafe cover on screen_dub project -> re-initializing DB clears it!
    app_d.state.repo.update_project(dpid, {"cover_asset_id": "ast_unsafe_src_thumb"})
    app_d.state.db.initialize()
    assert app_d.state.repo.get_project(dpid)["cover_asset_id"] is None

    # P1-08: ASGI middleware rejects oversized upload BEFORE multipart parsing with 413 PAYLOAD_TOO_LARGE
    huge = b"0" * (CHUNK_SIZE_BYTES + 300_000)
    r_413 = cl_d.post(f"/api/projects/{dpid}/dubbing/upload-chunk", content=huge, headers={"Content-Type": "application/octet-stream"})
    assert r_413.status_code == 413 and r_413.json()["code"] == "PAYLOAD_TOO_LARGE"

    # Multi-chunk upload (2 chunks) + partial staged upload -> delete project -> partial staging cleaned & completed replay returns 202!
    raw_v = _make_solid_or_box_mp4(tmp_path / "mc.mp4", width=320, height=320, duration=3.0).read_bytes()
    pad = (CHUNK_SIZE_BYTES + 2048) - len(raw_v)
    mc_bytes = raw_v + pad.to_bytes(4, "big") + b"free" + b"\x00" * (pad - 8)
    uid_done, rid_done = str(uuid.uuid4()), str(uuid.uuid4())
    c0, c1 = mc_bytes[:CHUNK_SIZE_BYTES], mc_bytes[CHUNK_SIZE_BYTES:]
    assert cl_d.post(
        f"/api/projects/{dpid}/dubbing/upload-chunk",
        data={"upload_id": uid_done, "request_id": rid_done, "chunk_index": "0", "total_chunks": "2", "total_size": str(len(mc_bytes)), "filename": "m.mp4", "context": "", "voice": "zh-CN-XiaoxiaoNeural", "locale": "zh-CN", "show_hud": "true"},
        files={"chunk": ("c0", c0, "application/octet-stream")},
    ).status_code == 200
    r_mc_done = cl_d.post(
        f"/api/projects/{dpid}/dubbing/upload-chunk",
        data={"upload_id": uid_done, "request_id": rid_done, "chunk_index": "1", "total_chunks": "2", "total_size": str(len(mc_bytes)), "filename": "m.mp4"},
        files={"chunk": ("c1", c1, "application/octet-stream")},
    )
    assert r_mc_done.status_code == 202
    done_jid = r_mc_done.json()["job_ids"][0]
    # Mark job failed so project can be deleted
    app_d.state.repo.update_job_fields(done_jid, {"status": "failed"})

    # Also start a partial upload (chunk 0 only)
    uid_part = str(uuid.uuid4())
    assert cl_d.post(
        f"/api/projects/{dpid}/dubbing/upload-chunk",
        data={"upload_id": uid_part, "request_id": str(uuid.uuid4()), "chunk_index": "0", "total_chunks": "2", "total_size": str(len(mc_bytes)), "filename": "p.mp4", "context": "", "voice": "zh-CN-XiaoxiaoNeural", "locale": "zh-CN", "show_hud": "true"},
        files={"chunk": ("c0", c0, "application/octet-stream")},
    ).status_code == 200
    assert (app_d.state.config.uploads_dir / uid_part).is_dir()

    # Delete project -> partial staging directory removed (P1-10) AND completed multi-chunk final replay STILL returns 202 (P1-09)!
    assert cl_d.delete(f"/api/projects/{dpid}").status_code == 200
    assert not (app_d.state.config.uploads_dir / uid_part).exists()
    r_mc_replay = cl_d.post(
        f"/api/projects/{dpid}/dubbing/upload-chunk",
        data={"upload_id": uid_done, "request_id": rid_done, "chunk_index": "1", "total_chunks": "2", "total_size": str(len(mc_bytes)), "filename": "m.mp4"},
        files={"chunk": ("c1", c1, "application/octet-stream")},
    )
    assert r_mc_replay.status_code == 202 and r_mc_replay.json()["job_ids"] == [done_jid]


def _scan_video_max_red(video_path: Path, x: int, y: int, w: int, h: int) -> float:
    """Decode EVERY frame of video_path and return the maximum R channel value inside crop(w,h,x,y)."""
    import subprocess
    proc = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(video_path),
            "-vf", f"crop={w}:{h}:{x}:{y},format=rgb24",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ],
        capture_output=True,
        check=True,
    )
    data = proc.stdout
    assert len(data) > 0 and len(data) % 3 == 0
    return float(max(data[0::3]))


def test_r3_all_remaining_p0_and_p1_blockers(tmp_path: Path) -> None:
    import asyncio
    import threading
    import time
    from visionflow.api.app import IngressBodyLimitMiddleware, create_app
    from visionflow.cinema.native_runner import evaluate_resume_mode
    from visionflow.cinema.prompt_compiler import compile_reel_prompt, compute_reel_fingerprint
    from visionflow.config import AppConfig, SecretsStore
    from visionflow.dubbing.privacy_renderer import compute_kept_frame_ranges, render_screen_dub
    from visionflow.dubbing.upload import CHUNK_SIZE_BYTES
    from visionflow.dubbing.vision_analyzer import _normalize_vision_output
    from visionflow.jobs.state_machine import project_job_public
    from visionflow.media.thumbnails import file_sha256
    from visionflow.migrate import migrate_legacy_data
    from visionflow.providers.video_api import OpenAICompatVideoProvider, VideoSubmissionAmbiguousError

    # 1. P0-R3-01 (Part A): 30fps source with FIVE 0.6s preceding kept segments + red PII at start of 6th segment!
    #    Redacting on single normalized source timeline BEFORE integer-frame cuts prevents ALL multi-cut drift!
    box_seg6 = "drawbox=x=80:y=60:w=160:h=80:color=red:t=fill:enable='between(t,4.00,4.25)'"
    src_30 = _make_solid_or_box_mp4(tmp_path / "drift30.mp4", width=320, height=320, duration=4.6, fps=30, box_spec=box_seg6)
    cuts_5 = [
        {"start_sec": 0.6, "end_sec": 0.8},
        {"start_sec": 1.4, "end_sec": 1.6},
        {"start_sec": 2.2, "end_sec": 2.4},
        {"start_sec": 3.0, "end_sec": 3.2},
        {"start_sec": 3.8, "end_sec": 4.0},
    ]
    plan_30 = {
        "source_asset_id": "ast_30", "source_url": "/api/media/ast_30",
        "source_duration_sec": 4.6, "source_width": 320, "source_height": 320, "source_fps": 30.0,
        "context": "", "voice": "en-US-AriaNeural", "locale": "en-US", "show_hud": False,
        "privacy_items": [{
            "id": "p_s6", "label": "Seg6Secret", "action": "mosaic",
            "start_sec": 4.00, "end_sec": 4.25, "x": 0.20, "y": 0.15, "width": 0.60, "height": 0.35,
        }],
        "cuts": cuts_5,
        "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 4.6}],
    }
    out_30_un = tmp_path / "out30_un.mp4"
    out_30_mk = tmp_path / "out30_mk.mp4"
    render_screen_dub(src_30, {**plan_30, "privacy_items": []}, tmp_path / "w30u", out_30_un, tts_provider=None)
    render_screen_dub(src_30, plan_30, tmp_path / "w30m", out_30_mk, tts_provider=None)
    # In unmasked video, red box appears at start of 6th kept segment; with mosaic it is broken across ALL frames!
    assert _scan_video_max_red(out_30_un, 90, 70, 120, 60) > 180.0
    # Use a high-contrast thin red line (4px) so blur/mosaic drops peak red dramatically across EVERY emitted frame!
    box_seg6_thin = "drawbox=x=80:y=80:w=160:h=4:color=red:t=fill:enable='between(t,4.00,4.25)'"
    src_30_thin = _make_solid_or_box_mp4(tmp_path / "drift30_thin.mp4", width=320, height=320, duration=4.6, fps=30, box_spec=box_seg6_thin)
    plan_30_blur = {
        **plan_30,
        "privacy_items": [{
            "id": "p_s6b", "label": "Seg6Thin", "action": "blur",
            "start_sec": 4.00, "end_sec": 4.25, "x": 0.20, "y": 0.20, "width": 0.60, "height": 0.16,
        }],
    }
    out_30_tu = tmp_path / "out30_tu.mp4"
    out_30_tm = tmp_path / "out30_tm.mp4"
    render_screen_dub(src_30_thin, {**plan_30_blur, "privacy_items": []}, tmp_path / "w30tu", out_30_tu, tts_provider=None)
    render_screen_dub(src_30_thin, plan_30_blur, tmp_path / "w30tm", out_30_tm, tts_provider=None)
    max_r_un = _scan_video_max_red(out_30_tu, 90, 80, 120, 4)
    max_r_mk = _scan_video_max_red(out_30_tm, 90, 80, 120, 4)
    assert max_r_un > 140.0 and max_r_mk < max_r_un * 0.55

    # 1b. P0-R3-01 (Part B): Privacy cut [0.980, 1.0004) MUST exclude the sensitive frame at exactly t=1.000s!
    kept_fr = compute_kept_frame_ranges(48, [(0.980, 1.0004)], fps=24.0)
    # Frame 24 (t=1.000s) MUST NOT be in any kept range!
    assert all(not (ks <= 24 < ke) for ks, ke in kept_fr)
    box_at_1s = "drawbox=x=40:y=40:w=240:h=240:color=red:t=fill:enable='eq(n,24)'"
    src_cut1s = _make_solid_or_box_mp4(tmp_path / "cut1s.mp4", width=320, height=320, duration=2.0, fps=24, box_spec=box_at_1s)
    plan_cut1s = {
        "source_asset_id": "ast_c1", "source_url": "/api/media/ast_c1",
        "source_duration_sec": 2.0, "source_width": 320, "source_height": 320, "source_fps": 24.0,
        "context": "", "voice": "en-US-AriaNeural", "locale": "en-US", "show_hud": False,
        "privacy_items": [{
            "id": "p_cut1", "label": "At1Sec", "action": "cut",
            "start_sec": 0.980, "end_sec": 1.0004, "x": 0.1, "y": 0.1, "width": 0.8, "height": 0.8,
        }],
        "cuts": [],
        "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 2.0}],
    }
    out_cut1s = tmp_path / "out_cut1s.mp4"
    render_screen_dub(src_cut1s, plan_cut1s, tmp_path / "wc1s", out_cut1s, tts_provider=None)
    assert _scan_video_max_red(out_cut1s, 60, 60, 200, 200) < 40.0  # Frame at t=1.000s completely excised!

    # 2. P0-R3-02: Legacy originless credentials MUST NOT be reactivated after saving settings without replacement key!
    leg_sec_dir = tmp_path / "leg_sec"
    leg_sec_dir.mkdir()
    (leg_sec_dir / "secrets.json").write_text(
        json.dumps({"video_api_key": "old-video-secret", "llm_api_key": "old-llm-secret"}),
        encoding="utf-8",
    )
    cfg_leg = AppConfig(
        data_dir=leg_sec_dir,
        env_video_api_base="https://other-video.example.com",
        env_llm_api_base="https://other-llm.example.com",
    )
    ss_leg = SecretsStore(cfg_leg)
    assert ss_leg.get_effective()["video"]["api_key"] is None
    assert ss_leg.get_effective()["llm"]["api_key"] is None
    # Save settings with current base but WITHOUT entering replacement keys -> legacy keys MUST stay suppressed & purged!
    ss_leg.update({"video": {"api_base": "https://other-video.example.com"}, "llm": {"api_base": "https://other-llm.example.com"}})
    assert ss_leg.get_effective()["video"]["api_key"] is None
    assert ss_leg.get_effective()["llm"]["api_key"] is None

    # 3. P0-R3-03: Job-level NEEDS_RECONCILIATION with shots=[] MUST NOT return generate_remaining!
    assert evaluate_resume_mode("failed", "cinema", {"shots": []}, error_code="NEEDS_RECONCILIATION") is None
    assert evaluate_resume_mode("failed", "cinema", {"shots": []}, error_code="TASK_EXPIRED") is None
    assert evaluate_resume_mode("failed", "cinema", {"shots": []}, error_code="REMOTE_FAILED") is None

    # 4. P1-R3-01: Worker shutdown keeps heartbeat alive while draining + per-dispatch working directory isolation!
    app_hb = create_app(AppConfig(data_dir=tmp_path / "hb_shut"), start_worker=False)
    from visionflow.jobs.worker import JobWorker
    w_hb = JobWorker(
        app_hb.state.config, app_hb.state.repo, app_hb.state.event_bus,
        app_hb.state.gemini, app_hb.state.video_provider, app_hb.state.tts_provider,
        enabled=True, lease_ttl_sec=5.0,
    )
    started = threading.Event()
    lease_seen_during_drain: list[bool] = []
    def _slow_future() -> None:
        started.set()
        time.sleep(0.35)
        with app_hb.state.db.read() as conn:
            row = conn.execute("SELECT owner_id FROM worker_leases WHERE owner_id = ?", (w_hb.owner_id,)).fetchone()
            lease_seen_during_drain.append(row is not None and not w_hb._stop_hb.is_set())
    w_hb._pool.submit(_slow_future)
    assert started.wait(timeout=2.0)
    w_hb.shutdown()
    assert lease_seen_during_drain == [True]
    with app_hb.state.db.read() as conn:
        assert conn.execute("SELECT owner_id FROM worker_leases WHERE owner_id = ?", (w_hb.owner_id,)).fetchone() is None

    # 5. P1-R3-02: Malformed 2xx JSON receipts (list / null / non-string id / bad progress) MUST raise VideoSubmissionAmbiguousError!
    vp_m = OpenAICompatVideoProvider(ss_leg)
    for bad_body in ([1, 2, 3], None, {"id": 12345}, {"id": ""}, {"id": ["x"]}):
        mock_r = MagicMock(status_code=200)
        mock_r.json.return_value = bad_body
        with patch("requests.post", return_value=mock_r):
            with pytest.raises(VideoSubmissionAmbiguousError):
                vp_m.submit_video(prompt="p", seconds=8, size="1280x720")
    # Bad progress field with valid string id gracefully defaults to 0 instead of ValueError!
    ok_r = MagicMock(status_code=200)
    ok_r.json.return_value = {"id": "vid_ok_1", "status": "queued", "progress": "not-an-int"}
    with patch("requests.post", return_value=ok_r):
        res_ok = vp_m.submit_video(prompt="p", seconds=8, size="1280x720")
        assert res_ok["id"] == "vid_ok_1" and res_ok["progress"] == 0

    # 6. P1-R3-03: Malformed privacy item {"x": "invalid"} MUST fail normalization (never silently drop to 0 masks!)
    with pytest.raises(ValueError):
        _normalize_vision_output(
            {
                "privacy_items": [{"x": "invalid"}],
                "steps": [{"id": "s1", "title": "T", "narration": "N", "start_sec": 0.0, "end_sec": 3.0}],
            },
            source_asset_id="a1", probe={"duration": 4.0, "width": 640, "height": 360, "fps": 24.0},
            context="", voice="en-US-AriaNeural", locale="en-US", show_hud=True,
        )

    # 7. P0-R3-03 + P1-R3-04 + P1-R3-05: Migration preserves job-level reconciliation, video_url/fp evidence,
    #    original shot 6-layer prompts for blueprint reconstruction, and rejects mismatched clip_digest!
    leg_r3 = tmp_path / "leg_r3"
    leg_r3.mkdir()
    c_real = _make_solid_or_box_mp4(leg_r3 / "c_real.mp4", width=320, height=320, duration=4.0)
    real_digest = file_sha256(c_real)
    s_settings = {
        "title": "PromptCheck", "script": "Fallback script", "duration_sec": 8, "aspect_ratio": "16:9",
        "director_preset": "auto", "style_bible": "", "protagonist": "",
        "character_asset_id": None, "scene_asset_id": None, "cinema_mode": "native_extend", "locale": "zh-CN",
    }
    orig_reel = {
        "reel": 1, "duration_sec": 8, "subject": "Cyber Detective", "environment": "Neon Alley",
        "action": "Draws umbrella in pouring rain", "camera": "Slow dolly in",
        "lighting": "Magenta rim light", "sound": "Rain hiss", "dialogue": [],
    }
    expected_fp = compute_reel_fingerprint(
        compile_reel_prompt(orig_reel, s_settings, is_extend=False), 8, "16:9", False
    )
    (leg_r3 / "jobs_index.json").write_text(
        json.dumps([
            {"id": "job_uncertain_empty", "operation": "new_film", "status": "failed", "error_code": "NEEDS_RECONCILIATION", "duration": 8, "script": "Ex", "shots": []},
            {"id": "job_vurl_only", "operation": "new_film", "status": "failed", "duration": 8, "shots": [{"reel": 1, "duration_sec": 8, "video_url": "https://cdn.example/v.mp4"}]},
            {"id": "job_fp_only", "operation": "new_film", "status": "failed", "duration": 8, "shots": [{"reel": 1, "duration_sec": 8, "generation_fingerprint": "abc123"}]},
            {
                "id": "job_bad_digest", "operation": "new_film", "status": "failed", "duration": 8,
                "shots": [{"reel": 1, "duration_sec": 8, "submission_phase": "committed", "video_ok": True, "clip_file": str(c_real), "clip_digest": "0" * 64}],
            },
            {
                "id": "job_good_prompts", "operation": "new_film", "status": "failed", "title": "PromptCheck", "script": "Fallback script", "duration": 8,
                "shots": [{**orig_reel, "submission_phase": "committed", "video_ok": True, "clip_file": str(c_real), "clip_digest": real_digest, "generation_fingerprint": expected_fp}],
            },
        ]),
        encoding="utf-8",
    )
    mig_r3_out = tmp_path / "mig_r3"
    migrate_legacy_data(leg_r3, mig_r3_out)
    app_m3 = create_app(AppConfig(data_dir=mig_r3_out), start_worker=False)
    # Job-level NEEDS_RECONCILIATION with shots=[] -> can_resume MUST be False!
    pub_unc = project_job_public(app_m3.state.repo.get_job_raw("job_uncertain_empty"))
    assert pub_unc["can_resume"] is False and pub_unc["resume_mode"] is None
    # video_url and generation_fingerprint evidence -> needs_reconciliation!
    assert app_m3.state.repo.get_job_raw("job_vurl_only")["shots"][0]["submission_phase"] == "needs_reconciliation"
    assert app_m3.state.repo.get_job_raw("job_fp_only")["shots"][0]["submission_phase"] == "needs_reconciliation"
    # Mismatched clip_digest -> rejected into needs_reconciliation (NEVER accepted as committed!)
    j_bd = app_m3.state.repo.get_job_raw("job_bad_digest")
    assert j_bd["shots"][0]["submission_phase"] == "needs_reconciliation" and j_bd["shots"][0]["video_ok"] is False
    # Reconstructed blueprint preserves ALL 6 prompt layers so historical fingerprint matches!
    j_gp = app_m3.state.repo.get_job_raw("job_good_prompts")
    reconstructed_reel = j_gp["spec"]["blueprint"]["reels"][0]
    assert reconstructed_reel["subject"] == "Cyber Detective" and reconstructed_reel["lighting"] == "Magenta rim light"
    assert compute_reel_fingerprint(compile_reel_prompt(reconstructed_reel, j_gp["spec"]["settings"], is_extend=False), 8, "16:9", False) == expected_fp

    # 8. P1-R3-06: Explicit nested DTO allowlists strip extra params, video_url, image_file, api_key, dirty step details!
    pub_san = project_job_public({
        "id": "j_san", "project_id": "p1", "title": "S", "operation": "screen_dub", "cinema_mode": None,
        "status": "awaiting_review", "stage_code": "AWAITING_REVIEW", "stage_text": "ok",
        "stage_params": {"privacy_count": 1, "api_key": "sk-secret1234567890", "video_url": "https://leak.example/v.mp4"},
        "steps": [{"node": "analyze", "status": "done", "progress": 100, "detail_code": "DONE", "detail_params": {"image_file": "/etc/passwd", "progress": 100}, "detail": "Fetched https://leak.example/token?k=1"}],
        "shots": [], "spec": {},
        "dub_plan": {
            "source_asset_id": "ast_1", "source_duration_sec": 3.0, "source_width": 640, "source_height": 360, "source_fps": 24.0,
            "context": "ctx", "voice": "en-US-AriaNeural", "locale": "en-US", "show_hud": True,
            "api_key": "sk-secret1234567890", "video_url": "https://leak.example/raw.mp4",
            "privacy_items": [{"id": "p1", "label": "L", "action": "mosaic", "start_sec": 0.0, "end_sec": 1.0, "x": 0.1, "y": 0.1, "width": 0.2, "height": 0.2, "image_file": "/var/secret.png"}],
            "cuts": [], "steps": [],
        },
        "created_at": "2026-12-25T00:00:00.000Z", "updated_at": "2026-12-25T00:00:00.000Z",
    })
    dumped = json.dumps(pub_san)
    assert "api_key" not in dumped and "video_url" not in dumped and "image_file" not in dumped and "leak.example" not in dumped
    assert pub_san["stage_params"] == {"privacy_count": 1}

    # 9. P1-R3-07: Screen dub cover provenance enforced on DB init, thumbnail-failure publish, and PATCH /api/projects!
    app_cov = create_app(AppConfig(data_dir=tmp_path / "cov_r3"), start_worker=False)
    cl_cov = TestClient(app_cov)
    dp_cov = cl_cov.post("/api/projects", json={"type": "screen_dub", "title": "CovProv"}).json()
    dp_cid = dp_cov["id"]
    # Create an unverified thumbnail (NOT derived from a final_video) and a done job pointing to it
    from visionflow.media.thumbnails import extract_video_thumbnail as _r3_extract_thumb, file_sha256 as _r3_sha256
    src_v_path = app_cov.state.config.data_dir / f"projects/{dp_cid}/source/src.mp4"
    _make_solid_or_box_mp4(src_v_path, width=320, height=320, duration=1.5, box_spec="drawbox=x=10:y=10:w=100:h=100:color=green@1.0:t=fill")
    out_v_path = app_cov.state.config.data_dir / f"projects/{dp_cid}/outputs/out.mp4"
    _make_solid_or_box_mp4(out_v_path, width=320, height=320, duration=1.5)
    ver_t_path = app_cov.state.config.data_dir / f"projects/{dp_cid}/thumbs/v1.jpg"
    assert _r3_extract_thumb(out_v_path, ver_t_path)
    src_v = app_cov.state.repo.create_asset(
        project_id=dp_cid, kind="source_video", role="media", name="src.mp4",
        mime_type="video/mp4", rel_path=f"projects/{dp_cid}/source/src.mp4", sha256=_r3_sha256(src_v_path), size_bytes=src_v_path.stat().st_size,
    )
    unver_t = app_cov.state.repo.create_asset(
        project_id=dp_cid, kind="thumbnail", role="media", name="raw_src_thumb.jpg",
        mime_type="image/jpeg", rel_path=f"projects/{dp_cid}/thumbs/raw.jpg", sha256="aa", size_bytes=10,
    )
    out_v = app_cov.state.repo.create_asset(
        project_id=dp_cid, kind="final_video", role="media", name="out.mp4",
        mime_type="video/mp4", rel_path=f"projects/{dp_cid}/outputs/out.mp4", sha256=_r3_sha256(out_v_path), size_bytes=out_v_path.stat().st_size,
    )
    # PATCH MUST reject unverified thumbnail on screen_dub project with 422!
    assert cl_cov.patch(f"/api/projects/{dp_cid}", json={"cover_asset_id": unver_t["id"]}).status_code == 422
    # Simulate legacy DB state where cover & done job preview pointed to unverified thumbnail -> db.initialize() clears it!
    with app_cov.state.db.transaction() as conn:
        app_cov.state.repo.insert_job(
            {
                "id": "job_unver_cov", "project_id": dp_cid, "title": "D", "operation": "screen_dub",
                "cinema_mode": None, "status": "done", "steps": [], "spec": {"source_asset_id": src_v["id"]}, "shots": [],
                "dispatch_id": str(uuid.uuid4()), "media_revision": 1,
                "output_asset_id": out_v["id"], "preview_asset_id": unver_t["id"],
            },
            conn,
        )
    app_cov.state.repo.update_project(dp_cid, {"cover_asset_id": unver_t["id"]})
    app_cov.state.db.initialize()
    assert app_cov.state.repo.get_project(dp_cid)["cover_asset_id"] is None
    # Now create a provenance-verified thumbnail (derived_from_asset_id = out_v["id"]) -> PATCH accepts it!
    ver_t = app_cov.state.repo.create_asset(
        project_id=dp_cid, kind="thumbnail", role="media", name="out_v1.jpg",
        mime_type="image/jpeg", rel_path=f"projects/{dp_cid}/thumbs/v1.jpg", sha256=_r3_sha256(ver_t_path), size_bytes=ver_t_path.stat().st_size,
        derived_from_asset_id=out_v["id"],
    )
    app_cov.state.repo.update_job_fields("job_unver_cov", {"preview_asset_id": ver_t["id"]})
    assert cl_cov.patch(f"/api/projects/{dp_cid}", json={"cover_asset_id": ver_t["id"]}).status_code == 200
    # When _publish_output_video fails thumbnail extraction on screen_dub -> clears cover & preview_asset_id!
    did_pub = str(uuid.uuid4())
    app_cov.state.repo.update_job_fields("job_unver_cov", {"dispatch_id": did_pub, "worker_owner": app_cov.state.worker.owner_id})
    dummy_out = _make_solid_or_box_mp4(tmp_path / "pub_fail_thumb.mp4", width=320, height=320, duration=1.5)
    with patch("visionflow.jobs.worker.extract_video_thumbnail", return_value=False):
        done_j = app_cov.state.worker._publish_output_video(
            app_cov.state.repo.get_job_raw("job_unver_cov"),
            did_pub,
            {"output_path": str(dummy_out), "width": 320, "height": 320, "duration_sec": 1.5},
            steps=[],
        )
    assert done_j is not None and done_j["preview_asset_id"] is None
    assert app_cov.state.repo.get_project(dp_cid)["cover_asset_id"] is None

    # 10. P1-R3-08: Second upload_id completing via existing_idem branch gets durable receipt + DB upgrade backfills receipts!
    app_up = create_app(AppConfig(data_dir=tmp_path / "up_r3"), start_worker=False)
    cl_up = TestClient(app_up)
    up_prj = cl_up.post("/api/projects", json={"type": "screen_dub", "title": "UpIdem"}).json()["id"]
    raw_up = _make_solid_or_box_mp4(tmp_path / "up_r3.mp4", width=320, height=320, duration=2.0).read_bytes()
    pad_up = (CHUNK_SIZE_BYTES + 1024) - len(raw_up)
    mc_up = raw_up + pad_up.to_bytes(4, "big") + b"free" + b"\x00" * (pad_up - 8)
    uc0, uc1 = mc_up[:CHUNK_SIZE_BYTES], mc_up[CHUNK_SIZE_BYTES:]
    shared_rid = str(uuid.uuid4())
    uid_1, uid_2 = str(uuid.uuid4()), str(uuid.uuid4())
    for uid_cur in (uid_1, uid_2):
        assert cl_up.post(
            f"/api/projects/{up_prj}/dubbing/upload-chunk",
            data={"upload_id": uid_cur, "request_id": shared_rid, "chunk_index": "0", "total_chunks": "2", "total_size": str(len(mc_up)), "filename": "u.mp4", "context": "", "voice": "zh-CN-XiaoxiaoNeural", "locale": "zh-CN", "show_hud": "true"},
            files={"chunk": ("c0", uc0, "application/octet-stream")},
        ).status_code == 200
        r_u = cl_up.post(
            f"/api/projects/{up_prj}/dubbing/upload-chunk",
            data={"upload_id": uid_cur, "request_id": shared_rid, "chunk_index": "1", "total_chunks": "2", "total_size": str(len(mc_up)), "filename": "u.mp4"},
            files={"chunk": ("c1", uc1, "application/octet-stream")},
        )
        assert r_u.status_code == 202
    first_jid = r_u.json()["job_ids"][0]
    # Simulate pre-upgrade DB missing upload_receipts for uid_1 -> db.initialize() backfills it!
    with app_up.state.db.transaction() as conn:
        conn.execute("DELETE FROM upload_receipts WHERE upload_id = ?", (uid_1,))
    app_up.state.db.initialize()
    app_up.state.repo.update_job_fields(first_jid, {"status": "failed"})
    assert cl_up.delete(f"/api/projects/{up_prj}").status_code == 200
    # BOTH uid_1 (backfilled) and uid_2 (existing_idem branch) replay 202 even AFTER project deletion!
    for uid_cur in (uid_1, uid_2):
        r_rep = cl_up.post(
            f"/api/projects/{up_prj}/dubbing/upload-chunk",
            data={"upload_id": uid_cur, "request_id": shared_rid, "chunk_index": "1", "total_chunks": "2", "total_size": str(len(mc_up)), "filename": "u.mp4"},
            files={"chunk": ("c1", uc1, "application/octet-stream")},
        )
        assert r_rep.status_code == 202 and r_rep.json()["job_ids"] == [first_jid]

    # 11. P1-08: Streaming multipart upload WITHOUT Content-Length header returns 413 PAYLOAD_TOO_LARGE (NOT FastAPI 400!)
    async def _run_streaming_413() -> tuple[int, dict]:
        # Send chunked multipart stream exceeding _MAX_CHUNK_BODY_BYTES with NO Content-Length header
        sent_messages: list[dict] = []
        chunks = [
            b"--bnd\r\nContent-Disposition: form-data; name=\"chunk\"; filename=\"c.bin\"\r\nContent-Type: application/octet-stream\r\n\r\n",
            b"A" * (1024 * 1024),
            b"B" * (1024 * 1024),
            b"C" * (1024 * 1024),
            b"D" * (512 * 1024),  # pushes total > 3 MiB + 256 KiB!
            b"\r\n--bnd--\r\n",
        ]
        idx_box = [0]
        async def _recv():
            i = idx_box[0]
            if i < len(chunks):
                idx_box[0] += 1
                return {"type": "http.request", "body": chunks[i], "more_body": i < len(chunks) - 1}
            return {"type": "http.request", "body": b"", "more_body": False}
        async def _send(msg):
            sent_messages.append(msg)
        scope = {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
            "method": "POST", "scheme": "http",
            "path": f"/api/projects/{dp_cid}/dubbing/upload-chunk",
            "raw_path": f"/api/projects/{dp_cid}/dubbing/upload-chunk".encode(),
            "query_string": b"",
            "headers": [(b"content-type", b"multipart/form-data; boundary=bnd")],  # NO content-length!
            "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8000),
        }
        await app_cov(scope, _recv, _send)
        st_code = next(m["status"] for m in sent_messages if m["type"] == "http.response.start")
        body_bytes = b"".join(m.get("body", b"") for m in sent_messages if m["type"] == "http.response.body")
        return st_code, json.loads(body_bytes.decode("utf-8"))

    stream_status, stream_json = asyncio.run(_run_streaming_413())
    assert stream_status == 413 and stream_json["code"] == "PAYLOAD_TOO_LARGE"


def test_r4_all_remaining_p0_and_p1_blockers(tmp_path: Path) -> None:
    import shutil
    import threading
    import time
    from visionflow.api.app import create_app
    from visionflow.cinema.legacy_runner import execute_legacy_cinema_job
    from visionflow.cinema.native_runner import evaluate_resume_mode
    from visionflow.cinema.prompt_compiler import compile_reel_prompt, compute_reel_fingerprint
    from visionflow.config import AppConfig, SecretsStore
    from visionflow.dubbing.privacy_renderer import render_screen_dub
    from visionflow.dubbing.vision_analyzer import _normalize_vision_output, analyze_screen_recording
    from visionflow.jobs.state_machine import project_job_public
    from visionflow.jobs.worker import JobWorker
    from visionflow.media.thumbnails import file_sha256
    from visionflow.migrate import migrate_legacy_data
    from visionflow.providers.video_api import OpenAICompatVideoProvider

    # 1. P0-R4-01: Exact 30fps frame-31 (t=1.033333s) counterexample with cut [0.980, 1.034) MUST NOT survive fps=24!
    box_f31 = "drawbox=x=40:y=40:w=240:h=240:color=red:t=fill:enable='eq(n,31)'"
    src_f31 = _make_solid_or_box_mp4(tmp_path / "f31_30fps.mp4", width=320, height=320, duration=2.0, fps=30, box_spec=box_f31)
    plan_f31 = {
        "source_asset_id": "ast_f31", "source_url": "/api/media/ast_f31",
        "source_duration_sec": 2.0, "source_width": 320, "source_height": 320, "source_fps": 30.0,
        "context": "", "voice": "en-US-AriaNeural", "locale": "en-US", "show_hud": False,
        "privacy_items": [{
            "id": "p_f31", "label": "Frame31", "action": "cut",
            "start_sec": 0.980, "end_sec": 1.034, "x": 0.1, "y": 0.1, "width": 0.8, "height": 0.8,
        }],
        "cuts": [],
        "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 2.0}],
    }
    out_f31 = tmp_path / "out_f31.mp4"
    render_screen_dub(src_f31, plan_f31, tmp_path / "wf31", out_f31, tts_provider=None)
    assert _scan_video_max_red(out_f31, 60, 60, 200, 200) < 40.0  # Frame 31 excised BEFORE fps=24!

    # 2. P0-R4-02: Analyzer-to-renderer pipeline preserves [0.900, 1.0004) without millisecond shrinking -> frame 24 excised!
    box_f24 = "drawbox=x=40:y=40:w=240:h=240:color=red:t=fill:enable='eq(n,24)'"
    src_f24 = _make_solid_or_box_mp4(tmp_path / "f24_24fps.mp4", width=320, height=320, duration=2.0, fps=24, box_spec=box_f24)
    mock_gem = MagicMock()
    mock_gem.analyze_video_json.return_value = (
        {
            "privacy_items": [{
                "id": "p_f24", "label": "At1s", "action": "cut",
                "start_sec": 0.900, "end_sec": 1.0004, "x": 0.1, "y": 0.1, "width": 0.8, "height": 0.8,
            }],
            "cuts": [],
            "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 2.0}],
        },
        "gemini-2.5-flash",
    )
    analyzed_plan = analyze_screen_recording(
        src_f24, "ast_f24", context="", voice="en-US-AriaNeural", locale="en-US", show_hud=False, gemini=mock_gem
    )
    assert analyzed_plan["privacy_items"][0]["end_sec"] == pytest.approx(1.0004)
    out_f24 = tmp_path / "out_f24.mp4"
    render_screen_dub(src_f24, analyzed_plan, tmp_path / "wf24", out_f24, tts_provider=None)
    assert _scan_video_max_red(out_f24, 60, 60, 200, 200) < 40.0

    # 3. P1-R4-04: Pixel coordinates (x=320, y=180, w=64, h=64) AND reversed timestamps MUST raise ValueError!
    probe_dummy = {"duration": 4.0, "width": 640, "height": 360, "fps": 24.0}
    with pytest.raises(ValueError):
        _normalize_vision_output(
            {
                "privacy_items": [{"id": "p1", "action": "mosaic", "start_sec": 0.5, "end_sec": 1.5, "x": 320, "y": 180, "width": 64, "height": 64}],
                "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 4.0}],
            },
            source_asset_id="a1", probe=probe_dummy, context="", voice="en-US-AriaNeural", locale="en-US", show_hud=True,
        )
    with pytest.raises(ValueError):
        _normalize_vision_output(
            {
                "privacy_items": [{"id": "p2", "action": "mosaic", "start_sec": 3.0, "end_sec": 1.0, "x": 0.1, "y": 0.1, "width": 0.2, "height": 0.2}],
                "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 4.0}],
            },
            source_asset_id="a1", probe=probe_dummy, context="", voice="en-US-AriaNeural", locale="en-US", show_hud=True,
        )

    # 4. P0-R4-03 + P1-R4-05: Prior finished output with empty shots blocks generate_remaining; shot with video_url blocks
    #    generate_remaining; migration preserves empty action="" AND 3,500-char style_bible!
    leg_r4 = tmp_path / "leg_r4"
    leg_r4.mkdir()
    done_film = _make_solid_or_box_mp4(leg_r4 / "completed-film.mp4", width=320, height=320, duration=4.0)
    long_sb = "S" * 3500
    s_set_r4 = {
        "title": "EmptyAction", "script": "Should NOT replace empty action", "duration_sec": 8, "aspect_ratio": "16:9",
        "director_preset": "auto", "style_bible": long_sb, "protagonist": "",
        "character_asset_id": None, "scene_asset_id": None, "cinema_mode": "native_extend", "locale": "zh-CN",
    }
    reel_empty_act = {
        "reel": 1, "duration_sec": 8, "subject": "Lone Lighthouse", "environment": "Stormy Coast",
        "action": "", "camera": "Static wide", "lighting": "Moonlit", "sound": "Waves", "dialogue": [],
    }
    fp_r4 = compute_reel_fingerprint(compile_reel_prompt(reel_empty_act, s_set_r4, is_extend=False), 8, "16:9", False)
    (leg_r4 / "jobs_index.json").write_text(
        json.dumps([
            {
                "id": "job_prior_output", "operation": "new_film", "status": "failed",
                "error_code": "PUBLISH_FAILED", "output_file": str(done_film), "duration": 8, "shots": [],
            },
            {
                "id": "job_empty_act", "operation": "new_film", "status": "failed",
                "title": "EmptyAction", "script": "Should NOT replace empty action", "style_bible": long_sb, "duration": 8,
                "shots": [{**reel_empty_act, "submission_phase": "committed", "video_ok": True, "clip_file": str(done_film), "clip_digest": file_sha256(done_film), "generation_fingerprint": fp_r4}],
            },
        ]),
        encoding="utf-8",
    )
    mig_r4_out = tmp_path / "mig_r4"
    migrate_legacy_data(leg_r4, mig_r4_out)
    app_m4 = create_app(AppConfig(data_dir=mig_r4_out), start_worker=False)
    pub_prior = project_job_public(app_m4.state.repo.get_job_raw("job_prior_output"))
    assert pub_prior["can_resume"] is False and pub_prior["resume_mode"] is None
    # Existing SQLite shot with unsubmitted phase + retained video_url MUST NOT authorize generate_remaining!
    assert evaluate_resume_mode(
        "failed", "cinema",
        {"shots": [{"reel": 1, "submission_phase": "unsubmitted", "muse_task_id": "", "completed_task_id": "", "video_url": "https://cdn.example/clip.mp4"}]},
    ) is None
    # Migration preserved empty action="" AND 3,500-char style_bible so fingerprint matches!
    j_ea = app_m4.state.repo.get_job_raw("job_empty_act")
    assert j_ea["spec"]["blueprint"]["reels"][0]["action"] == ""
    assert len(j_ea["spec"]["settings"]["style_bible"]) == 3500
    assert compute_reel_fingerprint(compile_reel_prompt(j_ea["spec"]["blueprint"]["reels"][0], j_ea["spec"]["settings"], is_extend=False), 8, "16:9", False) == fp_r4

    # 5. P1-R4-01: Shutdown converges cancelled pending queued futures so they are NEVER stranded in queued!
    app_q = create_app(AppConfig(data_dir=tmp_path / "q_shut", worker_concurrency=1), start_worker=False)
    p_q = app_q.state.repo.create_project(project_type="cinema", title="ShutQ")
    w_q = JobWorker(
        app_q.state.config, app_q.state.repo, app_q.state.event_bus,
        app_q.state.gemini, app_q.state.video_provider, app_q.state.tts_provider,
        enabled=True, lease_ttl_sec=10.0,
    )
    with app_q.state.db.transaction() as conn:
        app_q.state.repo.insert_job(
            {
                "id": "job_q_pending", "project_id": p_q["id"], "title": "Pending", "operation": "new_film",
                "cinema_mode": "native_extend", "status": "queued", "active_node": "plan",
                "steps": [], "spec": {}, "shots": [], "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )
    block_ev = threading.Event()
    entered_ev = threading.Event()
    def _blocker() -> None:
        entered_ev.set()
        block_ev.wait(timeout=3.0)
    w_q._pool.submit(_blocker)
    assert entered_ev.wait(timeout=2.0)
    # Enqueue job_q_pending behind _blocker (concurrency=1 -> stays pending in pool queue!)
    w_q.enqueue("job_q_pending")
    threading.Timer(0.15, block_ev.set).start()
    w_q.shutdown()
    after_q = app_q.state.repo.get_job_raw("job_q_pending")
    assert after_q is not None and after_q["status"] == "failed" and after_q["error_code"] == "WORKER_INTERRUPTED"

    # 6. P1-R4-02: Missing retained image_file regenerates into CURRENT dispatch's work_dir, NOT stale dispatch path!
    stale_dir = tmp_path / "dispatch_old"
    stale_dir.mkdir()
    cur_dir = tmp_path / "dispatch_new"
    cur_dir.mkdir()
    stale_missing = stale_dir / "shot_01.png"
    valid_clip = _make_solid_or_box_mp4(tmp_path / "leg_clip_r4.mp4", width=320, height=320, duration=4.0)
    vp_leg = MagicMock()
    vp_leg.generate_image.return_value = b"\x89PNG\r\n\x1a\n" + b"0" * 64
    vp_leg.submit_video.return_value = {"id": "t_leg_1", "status": "completed", "progress": 100, "video_url": None}
    vp_leg.download_video.side_effect = lambda tid, dest, video_url=None: shutil.copy2(valid_clip, dest) or dest
    leg_state_r4 = {"shots": [{"reel": 1, "duration_sec": 4, "submission_phase": "unsubmitted", "image_file": str(stale_missing)}]}
    execute_legacy_cinema_job(
        work_dir=cur_dir,
        settings={"title": "Iso", "script": "S", "duration_sec": 4, "aspect_ratio": "16:9", "cinema_mode": "storyboard_i2v", "locale": "en-US"},
        blueprint={"title": "Iso", "synopsis": "", "reels": [{"reel": 1, "duration_sec": 4, "subject": "S", "environment": "", "action": "A", "camera": "", "lighting": "", "sound": "", "dialogue": []}]},
        internal_state=leg_state_r4, video_provider=vp_leg, on_checkpoint=lambda s: None,
    )
    assert not stale_missing.exists()
    assert Path(leg_state_r4["shots"][0]["image_file"]).parent == cur_dir

    # 7. P1-R4-03: 1e309 (Infinity) progress in 202 receipt MUST NOT raise OverflowError!
    cfg_inf = AppConfig(data_dir=tmp_path / "inf_cfg", env_video_api_base="https://vid.example.com")
    cfg_inf.ensure_dirs()
    vp_inf = OpenAICompatVideoProvider(SecretsStore(cfg_inf))
    mock_inf = MagicMock(status_code=202)
    mock_inf.json.return_value = json.loads('{"id":"vid_inf_1","status":"queued","progress":1e309}')
    with patch("requests.post", return_value=mock_inf):
        res_inf = vp_inf.submit_video(prompt="p", seconds=8, size="1280x720")
    assert res_inf["id"] == "vid_inf_1" and res_inf["progress"] == 0

    # 8. P1-R4-06: Structured values like steps[].detail = {"access_token": "..."} MUST NOT be stringified!
    pub_struct = project_job_public({
        "id": "j_struct", "project_id": "p1", "title": "S", "operation": "new_film", "cinema_mode": "native_extend",
        "status": "running", "stage_code": "VIDEO", "stage_text": {"access_token": "leak-stage-tok"},
        "steps": [{"node": "video", "status": "running", "progress": 50, "detail_code": "RUNNING", "detail": {"access_token": "legacy-example"}}],
        "shots": [], "spec": {},
        "created_at": "2026-12-25T00:00:00.000Z", "updated_at": "2026-12-25T00:00:00.000Z",
    })
    s_dump = json.dumps(pub_struct)
    assert "legacy-example" not in s_dump and "leak-stage-tok" not in s_dump and "access_token" not in s_dump

    # 9. P1-R4-07: Historical unverified screen_dub job preview_asset_id cleared by db.initialize() AND blocked by project_job_public()!
    app_p7 = create_app(AppConfig(data_dir=tmp_path / "p7_prev"), start_worker=False)
    cl_p7 = TestClient(app_p7)
    dp7 = cl_p7.post("/api/projects", json={"type": "screen_dub", "title": "PosterProv"}).json()["id"]
    unver_p7 = app_p7.state.repo.create_asset(
        project_id=dp7, kind="thumbnail", role="media", name="raw_poster.jpg",
        mime_type="image/jpeg", rel_path=f"projects/{dp7}/thumbs/raw.jpg", sha256="aa", size_bytes=10,
    )
    out_p7 = app_p7.state.repo.create_asset(
        project_id=dp7, kind="final_video", role="media", name="out.mp4",
        mime_type="video/mp4", rel_path=f"projects/{dp7}/outputs/out.mp4", sha256="bb", size_bytes=20,
    )
    with app_p7.state.db.transaction() as conn:
        app_p7.state.repo.insert_job(
            {
                "id": "job_unver_poster", "project_id": dp7, "title": "P", "operation": "screen_dub",
                "cinema_mode": None, "status": "done", "steps": [], "spec": {}, "shots": [],
                "dispatch_id": str(uuid.uuid4()), "media_revision": 1,
                "output_asset_id": out_p7["id"], "preview_asset_id": unver_p7["id"],
            },
            conn,
        )
    # Even BEFORE db.initialize(), runtime get_job_raw + project_job_public MUST suppress unverified preview_url!
    assert project_job_public(app_p7.state.repo.get_job_raw("job_unver_poster"))["preview_url"] is None
    # AND db.initialize() permanently clears the unverified preview_asset_id in SQLite!
    app_p7.state.db.initialize()
    assert app_p7.state.repo.get_job_raw("job_unver_poster")["preview_asset_id"] is None


def test_r5_all_remaining_p0_and_p1_blockers(tmp_path: Path) -> None:
    import shutil
    import subprocess
    from visionflow.api.app import create_app
    from visionflow.cinema.legacy_runner import execute_legacy_cinema_job
    from visionflow.cinema.native_runner import CinemaExecutionError, evaluate_resume_mode, execute_native_cinema_job
    from visionflow.config import AppConfig
    from visionflow.dubbing.privacy_renderer import _probe_source_frame_intervals, render_screen_dub
    from visionflow.dubbing.vision_analyzer import _normalize_vision_output, validate_dub_plan
    from visionflow.errors import ApiError
    from visionflow.jobs.state_machine import project_job_public
    from visionflow.media.ffmpeg import FFmpegError
    from visionflow.media.thumbnails import file_sha256
    from visionflow.migrate import migrate_legacy_data
    from visionflow.providers.video_api import VideoProviderError, VideoSubmissionAmbiguousError

    # 1a. P0-R5-01 (Part A): 24fps frame 25 (actual t=25/24=1.0416666667s, ffprobe rounded 1.041667s)
    #     with privacy cut [0.900, 1.041667) MUST be excised!
    box_f25_cut = "drawbox=x=40:y=40:w=240:h=240:color=red:t=fill:enable='eq(n,25)'"
    src_f25_cut = _make_solid_or_box_mp4(tmp_path / "f25_cut.mp4", width=320, height=320, duration=2.0, fps=24, box_spec=box_f25_cut)
    plan_f25_cut = {
        "source_asset_id": "ast_f25c", "source_url": "/api/media/ast_f25c",
        "source_duration_sec": 2.0, "source_width": 320, "source_height": 320, "source_fps": 24.0,
        "context": "", "voice": "en-US-AriaNeural", "locale": "en-US", "show_hud": False,
        "privacy_items": [{
            "id": "p_f25c", "label": "F25Cut", "action": "cut",
            "start_sec": 0.900, "end_sec": 1.041667, "x": 0.1, "y": 0.1, "width": 0.8, "height": 0.8,
        }],
        "cuts": [],
        "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 2.0}],
    }
    out_f25_cut = tmp_path / "out_f25_cut.mp4"
    render_screen_dub(src_f25_cut, plan_f25_cut, tmp_path / "wf25c", out_f25_cut, tts_provider=None)
    assert _scan_video_max_red(out_f25_cut, 60, 60, 200, 200) < 40.0

    # 1b. P0-R5-01 (Part B): 24fps frame 25 with mask endpoint 1.0416668 MUST be blurred!
    box_f25_thin = "drawbox=x=80:y=80:w=160:h=4:color=red:t=fill:enable='eq(n,25)'"
    src_f25_mk = _make_solid_or_box_mp4(tmp_path / "f25_mk.mp4", width=320, height=320, duration=2.0, fps=24, box_spec=box_f25_thin)
    plan_f25_mk = {
        "source_asset_id": "ast_f25m", "source_url": "/api/media/ast_f25m",
        "source_duration_sec": 2.0, "source_width": 320, "source_height": 320, "source_fps": 24.0,
        "context": "", "voice": "en-US-AriaNeural", "locale": "en-US", "show_hud": False,
        "privacy_items": [{
            "id": "p_f25m", "label": "F25Mask", "action": "blur",
            "start_sec": 0.900, "end_sec": 1.0416668, "x": 0.20, "y": 0.20, "width": 0.60, "height": 0.16,
        }],
        "cuts": [],
        "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 2.0}],
    }
    out_f25_mk_un = tmp_path / "out_f25_mk_un.mp4"
    out_f25_mk = tmp_path / "out_f25_mk.mp4"
    render_screen_dub(src_f25_mk, {**plan_f25_mk, "privacy_items": []}, tmp_path / "wf25mu", out_f25_mk_un, tts_provider=None)
    render_screen_dub(src_f25_mk, plan_f25_mk, tmp_path / "wf25mm", out_f25_mk, tts_provider=None)
    r_f25_un = _scan_video_max_red(out_f25_mk_un, 90, 80, 120, 4)
    r_f25_mk = _scan_video_max_red(out_f25_mk, 90, 80, 120, 4)
    assert r_f25_un > 140.0 and r_f25_mk < r_f25_un * 0.55

    # 1c. P0-R5-01 (Part C): Recording whose video starts at +0.5s after audio (t=0.0s) with PII on frame 12 (t=1.0s)!
    #     Masking [1.0, 1.15) MUST blur frame 12 (not misalign by -0.5s)!
    src_vdelay = tmp_path / "vdelay_audio0.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=blue:s=320x320:r=24:d=1.5",
            "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo:d=2.0",
            "-filter_complex",
            "[0:v]drawbox=x=80:y=80:w=160:h=4:color=red:t=fill:enable='eq(n,12)',setpts=PTS+0.5/TB[v]",
            "-map", "[v]", "-map", "1:a",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            str(src_vdelay),
        ],
        check=True,
    )
    plan_vdelay = {
        "source_asset_id": "ast_vd", "source_url": "/api/media/ast_vd",
        "source_duration_sec": 2.0, "source_width": 320, "source_height": 320, "source_fps": 24.0,
        "context": "", "voice": "en-US-AriaNeural", "locale": "en-US", "show_hud": False,
        "privacy_items": [{
            "id": "p_vd", "label": "DelayedMask", "action": "blur",
            "start_sec": 1.00, "end_sec": 1.15, "x": 0.20, "y": 0.20, "width": 0.60, "height": 0.16,
        }],
        "cuts": [],
        "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 2.0}],
    }
    out_vd_un = tmp_path / "out_vd_un.mp4"
    out_vd_mk = tmp_path / "out_vd_mk.mp4"
    render_screen_dub(src_vdelay, {**plan_vdelay, "privacy_items": []}, tmp_path / "wvdu", out_vd_un, tts_provider=None)
    render_screen_dub(src_vdelay, plan_vdelay, tmp_path / "wvdm", out_vd_mk, tts_provider=None)
    r_vd_un = _scan_video_max_red(out_vd_un, 90, 80, 120, 4)
    r_vd_mk = _scan_video_max_red(out_vd_mk, 90, 80, 120, 4)
    assert r_vd_un > 140.0 and r_vd_mk < r_vd_un * 0.55

    # 1d. P0-R5-01 (Part D): Incomplete timestamp probe MUST raise FFmpegError rather than estimating positions!
    bad_probe_stream = MagicMock(returncode=0, stdout=json.dumps({
        "format": {"start_time": "0.000000"},
        "streams": [{"index": 0, "codec_type": "video", "time_base": "1/12288", "start_pts": 0, "r_frame_rate": "24/1"}],
    }))
    bad_probe_frames = MagicMock(returncode=0, stdout=json.dumps({
        "frames": [{"best_effort_timestamp": 0, "duration": 512}, {"duration": 512}],  # missing timestamp on frame 1!
    }))
    with patch("subprocess.run", side_effect=[bad_probe_stream, bad_probe_frames]):
        with pytest.raises(FFmpegError):
            _probe_source_frame_intervals(src_f25_cut)

    # 2. P0-R5-02: Nonempty placeholder unsubmitted shots MUST NOT bypass finished-output/post-gen billing protection,
    #    while verified render_only and GET-only redownload_existing remain preserved!
    placeholder_shots = [{"reel": 1, "duration_sec": 8, "submission_phase": "unsubmitted"}]
    assert evaluate_resume_mode(
        "failed", "cinema", {"shots": placeholder_shots},
        error_code="PUBLISH_FAILED", output_asset_id="ast_finished", media_revision=1,
    ) is None
    assert evaluate_resume_mode(
        "failed", "cinema", {"shots": placeholder_shots},
        error_code="RENDER_FAILED", output_asset_id=None, media_revision=0,
    ) is None
    # Verified committed clip with PUBLISH_FAILED -> render_only still allowed (zero billable POSTs)!
    clip_ok = _make_solid_or_box_mp4(tmp_path / "r5_ok_clip.mp4", width=320, height=320, duration=4.0)
    committed_shot = {
        "reel": 1, "duration_sec": 4, "submission_phase": "committed", "completed_task_id": "t_ok",
        "muse_task_id": "", "clip_file": str(clip_ok), "clip_digest": file_sha256(clip_ok), "video_ok": True,
    }
    assert evaluate_resume_mode(
        "failed", "cinema", {"shots": [committed_shot]},
        error_code="PUBLISH_FAILED", output_asset_id="ast_finished", media_revision=1,
    ) == "render_only"
    # GET-only redownload_existing after VIDEO_DOWNLOAD_FAILED still preserved!
    assert evaluate_resume_mode(
        "failed", "cinema",
        {"shots": [committed_shot, {"reel": 2, "duration_sec": 4, "submission_phase": "remote_completed", "muse_task_id": "t_dl_2"}]},
        error_code="VIDEO_DOWNLOAD_FAILED",
    ) == "redownload_existing"

    # 3. P1-R5-02: Definitively rejected (HTTP 429) reel 2 clears tentative fingerprint so film remains resumable,
    #    while ambiguous submission failure preserves needs_reconciliation!
    bp2 = {
        "title": "TwoReels", "synopsis": "S",
        "reels": [
            {"reel": 1, "duration_sec": 4, "subject": "A", "environment": "E", "action": "Act1", "camera": "C", "lighting": "L", "sound": "S", "dialogue": []},
            {"reel": 2, "duration_sec": 4, "subject": "B", "environment": "E", "action": "Act2", "camera": "C", "lighting": "L", "sound": "S", "dialogue": []},
        ],
    }
    sets_nat = {"title": "TwoReels", "script": "S", "duration_sec": 8, "aspect_ratio": "16:9", "cinema_mode": "native_extend", "locale": "en-US"}
    # 3a. Native runner: reel 1 succeeds, reel 2 hits 429 -> resumable with generate_remaining & reel 1 NOT re-POSTed!
    nat_state: dict = {"shots": []}
    vp_nat = MagicMock()
    vp_nat.submit_video.side_effect = [
        {"id": "t_nat_1", "status": "completed", "progress": 100, "video_url": None},
        VideoProviderError("PROVIDER_RATE_LIMITED", "Rate limited", status_code=503, retry_after_sec=30),
        {"id": "t_nat_2", "status": "completed", "progress": 100, "video_url": None},
    ]
    vp_nat.download_video.side_effect = lambda tid, dest, video_url=None: shutil.copy2(clip_ok, dest) or dest
    with pytest.raises(CinemaExecutionError) as exc_429:
        execute_native_cinema_job(
            work_dir=tmp_path / "nat_r5_1", settings=sets_nat, blueprint=bp2, internal_state=nat_state,
            video_provider=vp_nat, on_checkpoint=lambda s: None,
        )
    assert exc_429.value.error_code == "PROVIDER_RATE_LIMITED"
    assert nat_state["shots"][0]["submission_phase"] == "committed"
    assert nat_state["shots"][1]["submission_phase"] == "unsubmitted"
    assert evaluate_resume_mode("failed", "cinema", nat_state, error_code="PROVIDER_RATE_LIMITED") == "generate_remaining"
    # Resume succeeds and submits ONLY reel 2 (total submit calls = 3: R1 + R2-429 + R2-ok)!
    execute_native_cinema_job(
        work_dir=tmp_path / "nat_r5_2", settings=sets_nat, blueprint=bp2, internal_state=nat_state,
        video_provider=vp_nat, on_checkpoint=lambda s: None, selected_resume_mode="generate_remaining",
    )
    assert vp_nat.submit_video.call_count == 3
    assert all(s["submission_phase"] == "committed" for s in nat_state["shots"])

    # 3b. Legacy runner: reel 1 succeeds, reel 2 hits 429 -> resumable with generate_remaining; ambiguous locks reconciliation!
    sets_leg = {**sets_nat, "cinema_mode": "storyboard_i2v"}
    leg_state: dict = {"shots": []}
    vp_leg = MagicMock()
    vp_leg.generate_image.return_value = b"\x89PNG\r\n\x1a\n" + b"0" * 64
    vp_leg.submit_video.side_effect = [
        {"id": "t_leg_1", "status": "completed", "progress": 100, "video_url": None},
        VideoProviderError("PROVIDER_RATE_LIMITED", "Rate limited", status_code=503, retry_after_sec=30),
        VideoSubmissionAmbiguousError("Timeout after POST"),
    ]
    vp_leg.download_video.side_effect = lambda tid, dest, video_url=None: shutil.copy2(clip_ok, dest) or dest
    with pytest.raises(CinemaExecutionError) as exc_leg_429:
        execute_legacy_cinema_job(
            work_dir=tmp_path / "leg_r5_1", settings=sets_leg, blueprint=bp2, internal_state=leg_state,
            video_provider=vp_leg, on_checkpoint=lambda s: None,
        )
    assert exc_leg_429.value.error_code == "PROVIDER_RATE_LIMITED"
    assert evaluate_resume_mode("failed", "cinema", leg_state, error_code="PROVIDER_RATE_LIMITED") == "generate_remaining"
    # On retry, ambiguous failure MUST lock reel 2 in needs_reconciliation!
    with pytest.raises(CinemaExecutionError) as exc_leg_amb:
        execute_legacy_cinema_job(
            work_dir=tmp_path / "leg_r5_2", settings=sets_leg, blueprint=bp2, internal_state=leg_state,
            video_provider=vp_leg, on_checkpoint=lambda s: None, selected_resume_mode="generate_remaining",
        )
    assert exc_leg_amb.value.error_code == "NEEDS_RECONCILIATION"
    assert leg_state["shots"][1]["submission_phase"] == "needs_reconciliation"
    assert evaluate_resume_mode("failed", "cinema", leg_state, error_code="NEEDS_RECONCILIATION") is None

    # 4. P1-R5-03: Structured private values in preview_asset_id / output_asset_id / legacy dub_plan MUST NOT stringify!
    pub_shot_leak = project_job_public({
        "id": "j_r5_leak", "project_id": "p1", "title": {"access_token": "leak-title"},
        "operation": "new_film", "cinema_mode": "native_extend",
        "status": "running", "stage_code": "VIDEO", "stage_text": "ok",
        "output_asset_id": {"api_key": "leak-out"}, "preview_asset_id": {"access_token": "leak-prev"},
        "steps": [],
        "shots": [{"reel": 1, "duration_sec": 8, "submission_phase": "submitted", "preview_asset_id": {"access_token": "private-value"}}],
        "spec": {}, "created_at": "2026-12-25T00:00:00.000Z", "updated_at": "2026-12-25T00:00:00.000Z",
    })
    dumped_leak = json.dumps(pub_shot_leak)
    assert "private-value" not in dumped_leak and "leak-out" not in dumped_leak and "leak-prev" not in dumped_leak and "leak-title" not in dumped_leak
    assert pub_shot_leak["shot_items"][0]["preview_url"] is None
    assert pub_shot_leak["media_url"] is None and pub_shot_leak["preview_url"] is None

    # 5. P1-R5-04: Boolean privacy coordinates & timestamps MUST be rejected by BOTH analyzer and validate_dub_plan!
    probe_b = {"duration": 4.0, "width": 640, "height": 360, "fps": 24.0}
    for bad_item in (
        {"id": "p_bool_xy", "action": "mosaic", "start_sec": 0.5, "end_sec": 1.5, "x": False, "y": False, "width": 0.2, "height": 0.1},
        {"id": "p_bool_ts", "action": "mosaic", "start_sec": False, "end_sec": True, "x": 0.1, "y": 0.1, "width": 0.2, "height": 0.1},
    ):
        with pytest.raises(ValueError):
            _normalize_vision_output(
                {"privacy_items": [bad_item], "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 4.0}]},
                source_asset_id="a1", probe=probe_b, context="", voice="en-US-AriaNeural", locale="en-US", show_hud=True,
            )
        with pytest.raises(ApiError):
            validate_dub_plan(
                {"privacy_items": [bad_item], "cuts": [], "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 4.0}]},
                4.0,
            )

    # 6. P1-R5-05 + P1-R5-03 (migration): Preserves validated remote video_url internally for remote_completed recovery
    #    while excluding it from public DTOs, rejects unsafe schemes, and never stringifies structured dub_plan fields!
    leg_r5 = tmp_path / "leg_r5"
    leg_r5.mkdir()
    src_dub_r5 = _make_solid_or_box_mp4(leg_r5 / "dub_src.mp4", width=320, height=320, duration=3.0)
    (leg_r5 / "jobs_index.json").write_text(
        json.dumps([
            {
                "id": "job_rem_url", "operation": "new_film", "status": "failed", "duration": 4,
                "shots": [{
                    "reel": 1, "duration_sec": 4, "submission_phase": "remote_completed",
                    "muse_task_id": "t_rem_1", "video_url": "https://cdn.provider.example/downloads/clip1.mp4",
                }],
            },
            {
                "id": "job_bad_scheme_url", "operation": "new_film", "status": "failed", "duration": 4,
                "shots": [{
                    "reel": 1, "duration_sec": 4, "submission_phase": "remote_completed",
                    "muse_task_id": "t_rem_2", "video_url": "file:///etc/passwd",
                }],
            },
            {
                "id": "job_dub_struct_leak", "operation": "screen_dub", "status": "awaiting_review",
                "source_file": str(src_dub_r5),
                "dub_plan": {
                    "context": {"access_token": "leak-ctx"},
                    "privacy_items": [{"id": "p1", "label": {"api_key": "leak-lbl"}, "action": "mosaic", "start_sec": 0.0, "end_sec": 1.0, "x": 0.1, "y": 0.1, "width": 0.2, "height": 0.2}],
                    "cuts": [],
                    "steps": [{"id": "s1", "title": {"access_token": "leak-st"}, "narration": {"api_key": "leak-nar"}, "start_sec": 0.0, "end_sec": 2.0}],
                },
            },
        ]),
        encoding="utf-8",
    )
    mig_r5_out = tmp_path / "mig_r5"
    migrate_legacy_data(leg_r5, mig_r5_out)
    app_m5 = create_app(AppConfig(data_dir=mig_r5_out), start_worker=False)
    j_rem = app_m5.state.repo.get_job_raw("job_rem_url")
    assert j_rem is not None
    assert j_rem["shots"][0]["video_url"] == "https://cdn.provider.example/downloads/clip1.mp4"
    pub_rem = project_job_public(j_rem)
    assert pub_rem["resume_mode"] == "redownload_existing"
    assert "cdn.provider.example" not in json.dumps(pub_rem)
    # Unsafe file:// scheme MUST be dropped!
    j_bad_u = app_m5.state.repo.get_job_raw("job_bad_scheme_url")
    assert j_bad_u is not None and j_bad_u["shots"][0].get("video_url") is None
    # Migrated dub_plan MUST NOT contain stringified dicts!
    j_dub_s = app_m5.state.repo.get_job_raw("job_dub_struct_leak")
    dumped_dub_raw = json.dumps(j_dub_s["dub_plan"])
    for secret_tok in ("leak-ctx", "leak-lbl", "leak-st", "leak-nar", "access_token", "api_key"):
        assert secret_tok not in dumped_dub_raw


def test_r6_all_remaining_p0_and_p1_blockers(tmp_path: Path) -> None:
    import shutil
    import subprocess
    from visionflow.api.app import create_app
    from visionflow.cinema.planner import _normalize_ai_blueprint
    from visionflow.cinema.prompt_compiler import compile_reel_prompt, compute_reel_fingerprint
    from visionflow.config import AppConfig
    from visionflow.dubbing.privacy_renderer import _probe_source_frame_intervals, render_screen_dub
    from visionflow.jobs.state_machine import project_job_public
    from visionflow.media.ffmpeg import FFmpegError
    from visionflow.media.thumbnails import file_sha256
    from visionflow.migrate import migrate_legacy_data

    # 1. P0-R6-01: Multi-video stream recording (track 0: 640x360 @0.0s, track 1: 1920x1080 @0.5s) MUST be rejected!
    multi_vid = tmp_path / "multi_video.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=blue:s=320x180:r=24:d=2.0",
            "-f", "lavfi", "-i", "color=c=green:s=640x360:r=24:d=1.5",
            "-filter_complex", "[1:v]setpts=PTS+0.5/TB[v1]",
            "-map", "0:v", "-map", "[v1]",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(multi_vid),
        ],
        check=True,
    )
    with pytest.raises(FFmpegError):
        _probe_source_frame_intervals(multi_vid)

    # 2. P0-R6-02: Variable-frame-rate terminal hold frame (last frame at t=1.0s held until t=1.5s)
    #    MUST cover [1.2, 1.3) using authoritative duration_ts, and missing ALL terminal durations MUST fail closed!
    # 2a. Mocked VFR probe: frame 0 [0, 1/24), ..., frame 24 starts at 1.0s with NO frame.duration, stream duration_ts=1.5s!
    vfr_stream = MagicMock(returncode=0, stdout=json.dumps({
        "format": {"start_time": "0.000000", "duration": "1.500000"},
        "streams": [{
            "index": 0, "codec_type": "video", "time_base": "1/24",
            "start_pts": 0, "duration_ts": 36, "r_frame_rate": "24/1",
            "disposition": {"attached_pic": 0},
        }],
    }))
    vfr_frames = MagicMock(returncode=0, stdout=json.dumps({
        "frames": [{"best_effort_timestamp": i, "duration": 1} for i in range(24)] + [{"best_effort_timestamp": 24}],
    }))
    with patch("subprocess.run", side_effect=[vfr_stream, vfr_frames]):
        vfr_intervals = _probe_source_frame_intervals(multi_vid)
    # Terminal frame 24 starts at 1.0s and MUST extend to 1.5s (covering [1.2, 1.3)!)
    assert float(vfr_intervals[-1][0]) == pytest.approx(1.0)
    assert float(vfr_intervals[-1][1]) == pytest.approx(1.5)

    # 2b. Missing BOTH frame duration AND stream duration_ts -> MUST fail closed with FFmpegError (NO estimation)!
    nodur_stream = MagicMock(returncode=0, stdout=json.dumps({
        "format": {"start_time": "0.000000"},
        "streams": [{
            "index": 0, "codec_type": "video", "time_base": "1/24",
            "start_pts": 0, "r_frame_rate": "24/1",
            "disposition": {"attached_pic": 0},
        }],
    }))
    nodur_frames = MagicMock(returncode=0, stdout=json.dumps({
        "frames": [{"best_effort_timestamp": 0, "duration": 1}, {"best_effort_timestamp": 1}],
    }))
    with patch("subprocess.run", side_effect=[nodur_stream, nodur_frames]):
        with pytest.raises(FFmpegError):
            _probe_source_frame_intervals(multi_vid)

    # 3. P0-R6-03: GET-only redownload_existing on a PUBLISH_FAILED job that hits RESUME_MODE_BOUNDARY on reel 2
    #    MUST NOT erase post-generation billing protection and authorize generate_remaining!
    app_r6 = create_app(AppConfig(data_dir=tmp_path / "r6_sticky"), start_worker=False)
    cl_r6 = TestClient(app_r6)
    prj_r6 = cl_r6.post("/api/projects", json={"type": "cinema", "title": "StickyBilling"}).json()["id"]
    clip_r6 = _make_solid_or_box_mp4(tmp_path / "r6_dl_clip.mp4", width=320, height=320, duration=4.0)
    bp_r6 = {
        "title": "Sticky", "synopsis": "S",
        "reels": [
            {"reel": 1, "duration_sec": 4, "subject": "A", "environment": "E", "action": "Act1", "camera": "C", "lighting": "L", "sound": "S", "dialogue": []},
            {"reel": 2, "duration_sec": 4, "subject": "B", "environment": "E", "action": "Act2", "camera": "C", "lighting": "L", "sound": "S", "dialogue": []},
        ],
    }
    with app_r6.state.db.transaction() as conn:
        app_r6.state.repo.insert_job(
            {
                "id": "job_sticky_1", "project_id": prj_r6, "title": "Sticky", "operation": "new_film",
                "cinema_mode": "native_extend", "status": "failed", "error_code": "PUBLISH_FAILED",
                "steps": [], "dispatch_id": str(uuid.uuid4()),
                "spec": {
                    "settings": {"title": "Sticky", "script": "S", "duration_sec": 8, "aspect_ratio": "16:9", "cinema_mode": "native_extend", "locale": "en-US"},
                    "blueprint": bp_r6,
                },
                "shots": [
                    {"reel": 1, "duration_sec": 4, "submission_phase": "remote_completed", "muse_task_id": "t_r6_1"},
                    {"reel": 2, "duration_sec": 4, "submission_phase": "unsubmitted"},
                ],
            },
            conn,
        )
    pub_before = cl_r6.get("/api/jobs/job_sticky_1").json()
    assert pub_before["resume_mode"] == "redownload_existing"
    # Authorize GET-only redownload_existing resume (which clears job.error_code = None!)
    r_res = cl_r6.post(
        "/api/jobs/job_sticky_1/resume",
        json={
            "request_id": str(uuid.uuid4()),
            "expected_state_revision": pub_before["state_revision"],
            "expected_resume_mode": "redownload_existing",
        },
    )
    assert r_res.status_code == 202
    # Worker runs redownload_existing: downloads reel 1 -> committed, hits reel 2 unsubmitted -> RESUME_MODE_BOUNDARY!
    app_r6.state.video_provider.download_video = MagicMock(side_effect=lambda tid, dest, video_url=None: shutil.copy2(clip_r6, dest) or dest)
    app_r6.state.worker.run_job("job_sticky_1")
    pub_after = cl_r6.get("/api/jobs/job_sticky_1").json()
    assert pub_after["status"] == "failed" and pub_after["error_code"] == "RESUME_MODE_BOUNDARY"
    assert pub_after["can_resume"] is False and pub_after["resume_mode"] is None

    # 4. P0-R6-04 + P1-R6-02 + P1-R6-03 + P1-R6-04 + P1-R6-05: Migration hardening!
    leg_r6 = tmp_path / "leg_r6"
    leg_r6.mkdir()
    src_dub_r6 = _make_solid_or_box_mp4(leg_r6 / "dub6.mp4", width=320, height=320, duration=3.0)
    clip_dlg = _make_solid_or_box_mp4(leg_r6 / "dlg_clip.mp4", width=320, height=320, duration=4.0)
    dlg_settings = {
        "title": "DialogueFilm", "script": "Fallback", "duration_sec": 4, "aspect_ratio": "16:9",
        "director_preset": "auto", "style_bible": "", "protagonist": "",
        "character_asset_id": None, "scene_asset_id": None, "cinema_mode": "native_extend", "locale": "en-US",
    }
    dlg_reel = {
        "reel": 1, "duration_sec": 4, "subject": "Pilot", "environment": "Cockpit", "action": "Checks dials",
        "camera": "Close up", "lighting": "Amber glow", "sound": "Radio hum",
        "dialogue": [{"speaker": "Pilot", "text": "Cleared for takeoff.", "start_sec": 0.5, "end_sec": 2.5}],
    }
    dlg_fp = compute_reel_fingerprint(compile_reel_prompt(dlg_reel, dlg_settings, is_extend=False), 4, "16:9", False)

    # P1-R6-03: Malformed admission with structured job_id containing secret MUST be rejected (never persisted!)
    (leg_r6 / "_admissions.json").write_text(
        json.dumps({
            "req_bad_struct": {"job_id": {"access_token": "leak-admission-tok"}},
            "req_bad_list": {"job_ids": ["job_ok", {"api_key": "leak-list-tok"}]},
            "req_good": {"job_ids": ["job_valid_1"]},
        }),
        encoding="utf-8",
    )
    (leg_r6 / "jobs_index.json").write_text(
        json.dumps([
            # P0-R6-04: Historical finished-output evidence with missing output file -> MUST NOT offer generate_remaining!
            {
                "id": "job_prior_release", "operation": "new_film", "status": "failed",
                "error_code": "WORKER_INTERRUPTED", "media_revision": 2,
                "output_asset_id": "ast_previous_release", "output_file": "missing.mp4",
                "shots": [{"reel": 1, "duration_sec": 8, "submission_phase": "unsubmitted"}],
            },
            # P1-R6-02: Malformed legacy dub_plan (width: true + non-object privacy item) -> MUST NOT advertise rerender_dub!
            {
                "id": "job_bad_dub_priv", "operation": "screen_dub", "status": "failed",
                "source_file": str(src_dub_r6),
                "dub_plan": {
                    "privacy_items": [
                        {"id": "p1", "action": "mosaic", "start_sec": 0.0, "end_sec": 1.0, "x": 0.1, "y": 0.1, "width": True, "height": 0.2},
                        "corrupt-non-object",
                    ],
                    "cuts": [],
                    "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 2.0}],
                },
            },
            # P1-R6-04: Malformed IPv6 URL 'https://[broken/path' & invalid port MUST NOT abort migration!
            {
                "id": "job_malformed_url", "operation": "new_film", "status": "failed", "duration": 4,
                "shots": [
                    {"reel": 1, "duration_sec": 4, "submission_phase": "remote_completed", "muse_task_id": "t_u1", "video_url": "https://[broken/path"},
                    {"reel": 2, "duration_sec": 4, "submission_phase": "remote_completed", "muse_task_id": "t_u2", "video_url": "https://cdn.example:99999/v.mp4"},
                ],
            },
            # P1-R6-05: Timed dialogue with canonical 'text' AND legacy 'line' MUST preserve canonical 'text' & match fingerprint!
            {
                "id": "job_dlg_text", "operation": "new_film", "status": "failed", "title": "DialogueFilm", "script": "Fallback", "duration": 4,
                "shots": [{**dlg_reel, "submission_phase": "committed", "video_ok": True, "clip_file": str(clip_dlg), "clip_digest": file_sha256(clip_dlg), "generation_fingerprint": dlg_fp}],
            },
            {
                "id": "job_dlg_line", "operation": "new_film", "status": "failed", "title": "DialogueFilm", "script": "Fallback", "duration": 4,
                "shots": [{
                    **dlg_reel,
                    "dialogue": [{"speaker": "Pilot", "line": "Cleared for takeoff.", "start_sec": 0.5, "end_sec": 2.5}],
                    "submission_phase": "remote_completed", "muse_task_id": "t_dlg_2",
                    "video_url": "https://cdn.example/dlg2.mp4", "generation_fingerprint": dlg_fp,
                }],
            },
        ]),
        encoding="utf-8",
    )
    mig_r6_out = tmp_path / "mig_r6"
    mig_rep = migrate_legacy_data(leg_r6, mig_r6_out)
    assert mig_rep["admissions"] == 1  # Only req_good persisted; structured leaks rejected!
    app_m6 = create_app(AppConfig(data_dir=mig_r6_out), start_worker=False)
    with app_m6.state.db.read() as conn:
        assert app_m6.state.repo.get_idempotency("req_bad_struct", conn) is None
        assert app_m6.state.repo.get_idempotency("req_bad_list", conn) is None
        assert app_m6.state.repo.get_idempotency("req_good", conn) is not None

    # P0-R6-04 verified:
    pub_prior_rel = project_job_public(app_m6.state.repo.get_job_raw("job_prior_release"))
    assert pub_prior_rel["can_resume"] is False and pub_prior_rel["resume_mode"] is None

    # P1-R6-02 verified: malformed legacy dub_plan dropped -> offers reanalyze, NEVER rerender_dub!
    j_bdub = app_m6.state.repo.get_job_raw("job_bad_dub_priv")
    assert j_bdub is not None and j_bdub["dub_plan"] is None
    pub_bdub = project_job_public(j_bdub)
    assert pub_bdub["resume_mode"] == "reanalyze"

    # P1-R6-04 verified: malformed URLs discarded cleanly without crashing migration!
    j_murl = app_m6.state.repo.get_job_raw("job_malformed_url")
    assert j_murl is not None
    assert j_murl["shots"][0]["video_url"] is None and j_murl["shots"][1]["video_url"] is None
    assert j_murl["shots"][0]["submission_phase"] == "remote_completed"

    # P1-R6-05 verified: BOTH 'text' and legacy 'line' reconstruct canonical 'text' and match retained fingerprint!
    for jid_dlg in ("job_dlg_text", "job_dlg_line"):
        jd = app_m6.state.repo.get_job_raw(jid_dlg)
        assert jd is not None
        rec_r = jd["spec"]["blueprint"]["reels"][0]
        assert rec_r["dialogue"] == [{"speaker": "Pilot", "text": "Cleared for takeoff.", "start_sec": 0.5, "end_sec": 2.5}]
        assert compute_reel_fingerprint(compile_reel_prompt(rec_r, jd["spec"]["settings"], is_extend=False), 4, "16:9", False) == dlg_fp

    # 5. P1-R6-03 (planner): _normalize_ai_blueprint MUST NOT stringify structured private dicts!
    bp_ai = _normalize_ai_blueprint(
        {
            "title": {"access_token": "leak-bp-title"},
            "synopsis": {"api_key": "leak-bp-syn"},
            "reels": [{
                "subject": {"access_token": "leak-subj"},
                "environment": "Room",
                "action": "Walks",
                "camera": {"api_key": "leak-cam"},
                "lighting": "Soft",
                "sound": "Quiet",
                "dialogue": [{"speaker": {"access_token": "leak-spk"}, "text": {"api_key": "leak-txt"}, "start_sec": 0.5, "end_sec": 2.0}],
            }],
        },
        settings={"title": "SafeTitle", "script": "Safe script", "duration_sec": 4, "aspect_ratio": "16:9", "locale": "en-US"},
        reel_plan=[{"reel": 1, "duration_sec": 4}],
    )
    dumped_bp = json.dumps(bp_ai)
    for tok in ("leak-bp-title", "leak-bp-syn", "leak-subj", "leak-cam", "leak-spk", "leak-txt", "access_token", "api_key"):
        assert tok not in dumped_bp


def test_r7_all_remaining_p0_and_p1_blockers(tmp_path: Path) -> None:
    import shutil
    import subprocess
    from visionflow.api.app import create_app
    from visionflow.cinema.native_runner import evaluate_resume_mode
    from visionflow.cinema.prompt_compiler import compile_reel_prompt, compute_reel_fingerprint
    from visionflow.config import AppConfig
    from visionflow.dubbing.privacy_renderer import _probe_source_frame_intervals, render_screen_dub
    from visionflow.dubbing.vision_analyzer import _normalize_vision_output, extract_keyframes
    from visionflow.jobs.state_machine import project_job_public, sanitize_public_dub_plan
    from visionflow.media.ffmpeg import FFmpegError, probe_av_streams
    from visionflow.media.thumbnails import file_sha256
    from visionflow.migrate import migrate_legacy_data

    def _make_jpg(dest: Path, w: int, h: int, color: str) -> Path:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=c={color}:s={w}x{h}:d=0.1", "-frames:v", "1", str(dest)],
            check=True,
        )
        return dest

    def _probe_img_size(img_path: Path) -> tuple[int, int]:
        pr = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "stream=width,height", "-of", "json", str(img_path)],
            capture_output=True, text=True, check=True,
        )
        st = json.loads(pr.stdout)["streams"][0]
        return int(st["width"]), int(st["height"])

    # 1. P0-R7-01: Missing stream duration_ts with FFmpeg-synthesized frame.duration (e.g. 1/24s on terminal hold frame)
    #    MUST fail closed instead of trusting synthesized duration!
    synth_stream = MagicMock(returncode=0, stdout=json.dumps({
        "format": {"start_time": "0.000000", "duration": "1.041667"},
        "streams": [{
            "index": 0, "codec_type": "video", "time_base": "1/24",
            "start_pts": 0, "r_frame_rate": "24/1",
            "disposition": {"attached_pic": 0},
        }],
    }))
    synth_frames = MagicMock(returncode=0, stdout=json.dumps({
        "frames": [{"best_effort_timestamp": i, "duration": 1} for i in range(25)],
    }))
    dummy_vid = tmp_path / "dummy.mp4"
    dummy_vid.write_bytes(b"\x00" * 128)
    with patch("subprocess.run", side_effect=[synth_stream, synth_frames]):
        with pytest.raises(FFmpegError):
            _probe_source_frame_intervals(dummy_vid)

    # 2. P1-R7-01: Leading attached_pic cover-art stream at index 0 + actual recording at index 1
    #    MUST select absolute stream index 1 (NEVER lowercase v:0!) across probe_av_streams, _probe_source_frame_intervals, extract_keyframes, and render_screen_dub!
    lead_pic_stream = MagicMock(returncode=0, stdout=json.dumps({
        "format": {"start_time": "0.000000", "duration": "2.000000"},
        "streams": [
            {"index": 0, "codec_type": "video", "width": 320, "height": 180, "time_base": "1/90000", "disposition": {"attached_pic": 1}},
            {"index": 1, "codec_type": "video", "width": 640, "height": 360, "time_base": "1/24", "start_pts": 0, "duration_ts": 48, "r_frame_rate": "24/1", "disposition": {"attached_pic": 0}},
        ],
    }))
    lead_pic_frames = MagicMock(returncode=0, stdout=json.dumps({
        "frames": [{"best_effort_timestamp": i, "duration": 1} for i in range(48)],
    }))
    recorded_cmds: list[list[str]] = []
    def _capture_ffprobe(cmd, *a, **kw):
        recorded_cmds.append(list(cmd))
        return lead_pic_stream if len(recorded_cmds) == 1 else lead_pic_frames
    with patch("subprocess.run", side_effect=_capture_ffprobe):
        lp_intervals = _probe_source_frame_intervals(dummy_vid)
    assert len(lp_intervals) == 48
    assert "-select_streams" in recorded_cmds[1]
    assert recorded_cmds[1][recorded_cmds[1].index("-select_streams") + 1] == "1"

    # Real FFmpeg end-to-end with audio at stream 0:0, actual 640x360 recording at 0:1, and attached_pic cover at 0:2!
    cover_jpg = _make_jpg(tmp_path / "cover.jpg", 320, 180, "red")
    cover_first_mp4 = tmp_path / "cover_first.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2.0",
            "-f", "lavfi", "-i", "color=c=blue:s=640x360:r=24:d=2.0",
            "-i", str(cover_jpg),
            "-map", "0:a:0", "-map", "1:v:0", "-map", "2:v:0",
            "-c:a:0", "aac",
            "-c:v:0", "libx264", "-pix_fmt:v:0", "yuv420p",
            "-c:v:1", "mjpeg", "-disposition:v:1", "attached_pic",
            str(cover_first_mp4),
        ],
        check=True,
    )
    cf_probe = probe_av_streams(cover_first_mp4)
    assert cf_probe["valid_video"] is True
    assert cf_probe["video_stream_count"] == 1
    assert cf_probe["video_stream_index"] == 1
    assert cf_probe["width"] == 640 and cf_probe["height"] == 360
    cf_intervals = _probe_source_frame_intervals(cover_first_mp4)
    assert len(cf_intervals) >= 40
    kfs = extract_keyframes(cover_first_mp4, tmp_path / "cf_kfs", cf_probe["duration"], max_frames=3, video_stream_index=cf_probe["video_stream_index"])
    assert len(kfs) >= 2
    assert _probe_img_size(kfs[0][1]) == (640, 360)
    rendered_cf = render_screen_dub(
        cover_first_mp4,
        {
            "source_asset_id": "a_cf", "source_url": "/api/media/a_cf", "source_duration_sec": cf_probe["duration"],
            "source_width": 640, "source_height": 360, "source_fps": 24.0, "context": "", "voice": "en-US-AriaNeural",
            "locale": "en-US", "show_hud": False,
            "privacy_items": [{"id": "p1", "label": "Key", "action": "mosaic", "start_sec": 0.2, "end_sec": 0.8, "x": 0.1, "y": 0.1, "width": 0.2, "height": 0.2}],
            "cuts": [],
            "steps": [{"id": "s1", "title": "Intro", "narration": "Hello", "start_sec": 0.0, "end_sec": 1.5}],
        },
        tmp_path / "cf_work",
        tmp_path / "cf_out.mp4",
        tts_provider=None,
    )
    assert rendered_cf["width"] == 640 and rendered_cf["height"] == 360

    # 3. P0-R7-02 & P0-R7-03: Raw non-allowlisted SQLite output_asset_id="legacy.final" + MEDIA_PROBE_FAILED
    #    MUST block generate_remaining in project_job_public, /resume, AND worker execution!
    assert evaluate_resume_mode("failed", "cinema", {"shots": []}, error_code="MEDIA_PROBE_FAILED") is None

    app_r7 = create_app(AppConfig(data_dir=tmp_path / "r7_app"), start_worker=False)
    cl_r7 = TestClient(app_r7)
    prj_r7 = cl_r7.post("/api/projects", json={"type": "cinema", "title": "R7Guards"}).json()["id"]
    with app_r7.state.db.transaction() as conn:
        app_r7.state.repo.insert_job(
            {
                "id": "job_raw_out_dot", "project_id": prj_r7, "title": "DotOut", "operation": "new_film",
                "cinema_mode": "native_extend", "status": "failed", "error_code": "WORKER_INTERRUPTED",
                "output_asset_id": "legacy.final", "media_revision": 0,
                "steps": [], "dispatch_id": str(uuid.uuid4()),
                "spec": {"settings": {"title": "DotOut", "script": "S", "duration_sec": 4, "aspect_ratio": "16:9", "cinema_mode": "native_extend", "locale": "en-US"}},
                "shots": [],
            },
            conn,
        )
    pub_dot = cl_r7.get("/api/jobs/job_raw_out_dot").json()
    assert pub_dot["media_url"] is None  # Still sanitized for public URLs!
    assert pub_dot["resume_mode"] is None and pub_dot["can_resume"] is False
    resp_dot = cl_r7.post(
        "/api/jobs/job_raw_out_dot/resume",
        json={"request_id": str(uuid.uuid4()), "expected_state_revision": pub_dot["state_revision"], "expected_resume_mode": "generate_remaining"},
    )
    assert resp_dot.status_code == 409

    # Worker-level defense: even if queued with post_generation_billing_evidence=True, worker refuses fresh POST!
    with app_r7.state.db.transaction() as conn:
        app_r7.state.repo.insert_job(
            {
                "id": "job_worker_guard", "project_id": prj_r7, "title": "WGuard", "operation": "new_film",
                "cinema_mode": "native_extend", "status": "queued", "selected_resume_mode": "generate_remaining",
                "steps": [], "dispatch_id": str(uuid.uuid4()),
                "spec": {
                    "settings": {"title": "WGuard", "script": "S", "duration_sec": 4, "aspect_ratio": "16:9", "cinema_mode": "native_extend", "locale": "en-US"},
                    "blueprint": {"title": "W", "synopsis": "S", "reels": [{"reel": 1, "duration_sec": 4, "subject": "A", "environment": "E", "action": "Act", "camera": "C", "lighting": "L", "sound": "S", "dialogue": []}]},
                    "post_generation_billing_evidence": True,
                },
                "shots": [{"reel": 1, "duration_sec": 4, "submission_phase": "unsubmitted"}],
            },
            conn,
        )
    app_r7.state.video_provider.submit_video = MagicMock()
    app_r7.state.worker.run_job("job_worker_guard")
    assert app_r7.state.video_provider.submit_video.call_count == 0
    pub_wg = cl_r7.get("/api/jobs/job_worker_guard").json()
    assert pub_wg["status"] == "failed" and pub_wg["error_code"] == "NEEDS_RECONCILIATION"

    # 4. P1-R7-04: Long colliding privacy/step IDs (> 64 chars sharing first 64 chars) stay distinct within 64 chars!
    prefix64 = "p" * 64
    probe_id = {"duration": 5.0, "width": 640, "height": 360, "fps": 24.0}
    norm_id = _normalize_vision_output(
        {
            "privacy_items": [
                {"id": prefix64 + "_one", "label": "L1", "action": "mosaic", "start_sec": 0.1, "end_sec": 1.0, "x": 0.1, "y": 0.1, "width": 0.2, "height": 0.2},
                {"id": prefix64 + "_two", "label": "L2", "action": "blur", "start_sec": 1.1, "end_sec": 2.0, "x": 0.2, "y": 0.2, "width": 0.2, "height": 0.2},
            ],
            "cuts": [],
            "steps": [
                {"id": "s" * 64 + "_a", "title": "T1", "narration": "N1", "start_sec": 0.0, "end_sec": 2.0},
                {"id": "s" * 64 + "_b", "title": "T2", "narration": "N2", "start_sec": 2.0, "end_sec": 4.0},
            ],
        },
        source_asset_id="a_id", probe=probe_id, context="", voice="en-US-AriaNeural", locale="en-US", show_hud=True,
    )
    pub_id_plan = sanitize_public_dub_plan(norm_id)
    assert pub_id_plan is not None
    p_ids = [p["id"] for p in pub_id_plan["privacy_items"]]
    s_ids = [s["id"] for s in pub_id_plan["steps"]]
    assert len(set(p_ids)) == 2 and all(len(x) <= 64 for x in p_ids)
    assert len(set(s_ids)) == 2 and all(len(x) <= 64 for x in s_ids)

    # 5. P0-R7-03 (rendering status) + P0-R7-04 (dict shots) + P1-R7-02 (incomplete/clamped/non-dict dub_plan)
    #    + P1-R7-03 (401-digit overflow int) + P1-R7-05 (contradictory dub source/output) + P1-R7-06 (ref asset restore / suppress)!
    leg_r7 = tmp_path / "leg_r7"
    leg_r7.mkdir()
    src_dub_r7 = _make_solid_or_box_mp4(leg_r7 / "dub7_src.mp4", width=320, height=320, duration=3.0)
    dup_dub_out = leg_r7 / "dub7_same_bytes.mp4"
    shutil.copy2(src_dub_r7, dup_dub_out)
    clip_ref_ok = _make_solid_or_box_mp4(leg_r7 / "ref_clip.mp4", width=320, height=320, duration=4.0)
    char_ref_jpg = _make_jpg(leg_r7 / "hero_ref.jpg", 256, 256, "blue")
    ref_settings = {
        "title": "RefFilm", "script": "Fallback", "duration_sec": 4, "aspect_ratio": "16:9",
        "director_preset": "auto", "style_bible": "", "protagonist": "",
        "character_asset_id": "temp", "scene_asset_id": None, "cinema_mode": "native_extend", "locale": "zh-CN",
    }
    ref_reel = {
        "reel": 1, "duration_sec": 4, "subject": "Hero", "environment": "City", "action": "Walks",
        "camera": "Wide", "lighting": "Neon", "sound": "Rain", "dialogue": [],
    }
    ref_fp = compute_reel_fingerprint(
        compile_reel_prompt(ref_reel, ref_settings, is_extend=False, ref_image_role="character"),
        4, "16:9", False, ref_image_sha256=file_sha256(char_ref_jpg),
    )

    (leg_r7 / "jobs_index.json").write_text(
        json.dumps([
            # P0-R7-03: Interrupted rendering job with empty shots -> MUST NOT authorize generate_remaining!
            {"id": "job_interrupted_render", "operation": "new_film", "status": "rendering", "duration": 4, "shots": []},
            # P0-R7-04: Malformed dict-keyed shots containing remote task -> MUST require reconciliation!
            {
                "id": "job_dict_shots", "operation": "new_film", "status": "failed", "duration": 4,
                "shots": {"1": {"submission_phase": "submitted", "muse_task_id": "t_dict_99"}},
            },
            # P1-R7-02a: Missing privacy_items key -> MUST NOT advertise rerender_dub!
            {
                "id": "job_dub_no_priv_key", "operation": "screen_dub", "status": "failed",
                "source_file": str(src_dub_r7),
                "dub_plan": {"cuts": [], "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 2.0}]},
            },
            # P1-R7-02b: Out-of-range step timestamps -> MUST NOT be clamped into a valid plan!
            {
                "id": "job_dub_clamped_step", "operation": "screen_dub", "status": "failed",
                "source_file": str(src_dub_r7),
                "dub_plan": {"privacy_items": [], "cuts": [], "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": -10.0, "end_sec": 999.0}]},
            },
            # P1-R7-02c: Non-dict dub_plan on awaiting_review -> MUST convert to failed + PRIVACY_SCAN_FAILED + reanalyze!
            {
                "id": "job_dub_nondict_review", "operation": "screen_dub", "status": "awaiting_review",
                "source_file": str(src_dub_r7), "dub_plan": "corrupted-string",
            },
            # P1-R7-03: 401-digit integer coordinate -> MUST NOT abort migration with OverflowError!
            {
                "id": "job_dub_overflow_int", "operation": "screen_dub", "status": "failed",
                "source_file": str(src_dub_r7),
                "dub_plan": {
                    "privacy_items": [{"id": "p1", "action": "mosaic", "start_sec": 0.0, "end_sec": 1.0, "x": 10**400, "y": 0.1, "width": 0.2, "height": 0.2}],
                    "cuts": [], "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 2.0}],
                },
            },
            # P1-R7-05: Identical source_file and output_file bytes on screen_dub with cuts -> MUST NOT publish unredacted video/cover!
            {
                "id": "job_dub_same_out", "operation": "screen_dub", "status": "done",
                "source_file": str(src_dub_r7), "output_file": str(dup_dub_out),
                "dub_plan": {
                    "privacy_items": [{"id": "p1", "action": "cut", "start_sec": 0.5, "end_sec": 1.5, "x": 0.1, "y": 0.1, "width": 0.2, "height": 0.2}],
                    "cuts": [], "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 2.0}],
                },
            },
            # P1-R7-06a: Legacy native checkpoint WITH valid character_ref_file -> restores ref & preserves render_only!
            {
                "id": "job_ref_restored", "operation": "new_film", "status": "failed", "title": "RefFilm", "script": "Fallback", "duration": 4,
                "character_ref_file": str(char_ref_jpg),
                "shots": [{**ref_reel, "submission_phase": "committed", "video_ok": True, "clip_file": str(clip_ref_ok), "clip_digest": file_sha256(clip_ref_ok), "generation_fingerprint": ref_fp}],
            },
            # P1-R7-06b: Legacy native checkpoint whose reference file is MISSING -> MUST suppress incompatible render_only!
            {
                "id": "job_ref_missing", "operation": "new_film", "status": "failed", "title": "RefFilm", "script": "Fallback", "duration": 4,
                "character_ref_file": str(leg_r7 / "missing_hero.jpg"),
                "shots": [{**ref_reel, "submission_phase": "committed", "video_ok": True, "clip_file": str(clip_ref_ok), "clip_digest": file_sha256(clip_ref_ok), "generation_fingerprint": ref_fp}],
            },
        ]),
        encoding="utf-8",
    )
    mig_r7_out = tmp_path / "mig_r7"
    mig_r7_rep = migrate_legacy_data(leg_r7, mig_r7_out)
    assert mig_r7_rep["jobs"] == 9
    app_m7 = create_app(AppConfig(data_dir=mig_r7_out), start_worker=False)

    assert project_job_public(app_m7.state.repo.get_job_raw("job_interrupted_render"))["resume_mode"] is None
    pub_dict = project_job_public(app_m7.state.repo.get_job_raw("job_dict_shots"))
    assert pub_dict["resume_mode"] is None and pub_dict["can_resume"] is False

    for bad_dub_id in ("job_dub_no_priv_key", "job_dub_clamped_step", "job_dub_nondict_review", "job_dub_overflow_int"):
        jd = app_m7.state.repo.get_job_raw(bad_dub_id)
        assert jd is not None and jd["dub_plan"] is None and jd["status"] == "failed" and jd["error_code"] == "PRIVACY_SCAN_FAILED"
        assert project_job_public(jd)["resume_mode"] == "reanalyze"

    j_same = app_m7.state.repo.get_job_raw("job_dub_same_out")
    assert j_same is not None and j_same["output_asset_id"] is None and j_same["preview_asset_id"] is None and j_same["status"] == "failed"
    p_same = app_m7.state.repo.get_project(j_same["project_id"])
    assert p_same is not None and p_same["cover_asset_id"] is None

    j_ref_ok = app_m7.state.repo.get_job_raw("job_ref_restored")
    assert j_ref_ok is not None and j_ref_ok["spec"]["settings"]["character_asset_id"] is not None
    assert project_job_public(j_ref_ok)["resume_mode"] == "render_only"

    j_ref_miss = app_m7.state.repo.get_job_raw("job_ref_missing")
    assert j_ref_miss is not None and project_job_public(j_ref_miss)["resume_mode"] is None

    # 6. P1-R7-07: Dual reference (character + scene) submits BOTH images and compiles BOTH @Image1 & @Image2!
    app_dual = create_app(AppConfig(data_dir=tmp_path / "r7_dual"), start_worker=False)
    cl_dual = TestClient(app_dual)
    prj_dual = cl_dual.post("/api/projects", json={"type": "cinema", "title": "DualRef"}).json()["id"]
    scene_ref_jpg = _make_jpg(tmp_path / "scene_ref.jpg", 256, 256, "green")
    c_asset = cl_dual.post(
        f"/api/projects/{prj_dual}/assets",
        files={"file": ("hero.jpg", char_ref_jpg.read_bytes(), "image/jpeg")},
        data={"name": "Hero", "role": "character"},
    ).json()
    s_asset = cl_dual.post(
        f"/api/projects/{prj_dual}/assets",
        files={"file": ("city.jpg", scene_ref_jpg.read_bytes(), "image/jpeg")},
        data={"name": "City", "role": "scene"},
    ).json()
    with app_dual.state.db.transaction() as conn:
        app_dual.state.repo.insert_job(
            {
                "id": "job_dual_ref", "project_id": prj_dual, "title": "Dual", "operation": "new_film",
                "cinema_mode": "native_extend", "status": "queued", "steps": [], "dispatch_id": str(uuid.uuid4()),
                "spec": {
                    "settings": {
                        "title": "Dual", "script": "Hero walks through neon city.", "duration_sec": 4,
                        "aspect_ratio": "16:9", "cinema_mode": "native_extend", "locale": "en-US",
                        "character_asset_id": c_asset["id"], "scene_asset_id": s_asset["id"],
                    },
                    "blueprint": {"title": "Dual", "synopsis": "S", "reels": [ref_reel]},
                },
                "shots": [],
            },
            conn,
        )
    captured_calls: list[dict] = []
    def _fake_submit(**kwargs):
        captured_calls.append(kwargs)
        return {"id": "t_dual_1", "status": "completed", "progress": 100, "video_url": None}
    app_dual.state.video_provider.submit_video = MagicMock(side_effect=_fake_submit)
    app_dual.state.video_provider.download_video = MagicMock(side_effect=lambda tid, dest, video_url=None: shutil.copy2(clip_ref_ok, dest) or dest)
    app_dual.state.worker.run_job("job_dual_ref")
    assert len(captured_calls) == 1
    assert len(captured_calls[0]["reference_images"]) == 2
    assert "@Image1" in captured_calls[0]["prompt"] and "@Image2" in captured_calls[0]["prompt"]


def test_codex_gate_r8_all_3_p0_and_9_p1_regressions(tmp_path: Path) -> None:
    """Comprehensive TDD regression suite covering ALL 3 P0 + 9 P1 findings from Codex Round 8 xhigh Gate."""
    import struct
    import uuid
    import zlib
    from unittest.mock import MagicMock

    from fastapi.testclient import TestClient

    from visionflow.api.app import create_app
    from visionflow.cinema.native_runner import (
        CinemaExecutionError,
        evaluate_resume_mode,
        execute_native_cinema_job,
    )
    from visionflow.cinema.prompt_compiler import compile_reel_prompt, compute_reel_fingerprint
    from visionflow.config import AppConfig
    from visionflow.dubbing.vision_analyzer import validate_dub_plan
    from visionflow.errors import ApiError
    from visionflow.jobs.state_machine import project_job_public
    from visionflow.media.thumbnails import file_sha256
    from visionflow.migrate import migrate_legacy_data

    def _make_png(path: Path, r: int = 40, g: int = 180, b: int = 220) -> Path:
        def _chk(tag: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        rows = b"".join(b"\x00" + bytes([r, g, b]) * 32 for _ in range(32))
        png = (
            b"\x89PNG\r\n\x1a\n"
            + _chk(b"IHDR", struct.pack(">IIBBBBB", 32, 32, 8, 2, 0, 0, 0))
            + _chk(b"IDAT", zlib.compress(rows))
            + _chk(b"IEND", b"")
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(png)
        return path

    clip_ok = _make_solid_or_box_mp4(tmp_path / "r8_clip.mp4", width=320, height=180, duration=4.0)
    clip_ok_2 = _make_solid_or_box_mp4(tmp_path / "r8_clip2.mp4", width=320, height=180, duration=4.0, box_spec="drawbox=x=10:y=10:w=40:h=40:color=blue:t=fill")
    bp_1 = {
        "title": "Single", "synopsis": "S",
        "reels": [{"reel": 1, "duration_sec": 4, "subject": "Hero", "environment": "Alley", "action": "Walks", "camera": "Wide", "lighting": "Neon", "sound": "Rain", "dialogue": []}],
    }
    bp_2 = {
        "title": "TwoReel", "synopsis": "S",
        "reels": [
            {"reel": 1, "duration_sec": 4, "subject": "Hero", "environment": "Alley", "action": "Walks", "camera": "Wide", "lighting": "Neon", "sound": "Rain", "dialogue": []},
            {"reel": 2, "duration_sec": 4, "subject": "Hero", "environment": "Roof", "action": "Looks out", "camera": "Push", "lighting": "Dusk", "sound": "Wind", "dialogue": []},
        ],
    }
    base_settings = {
        "title": "R8Film", "script": "Hero walks in rain.", "duration_sec": 8,
        "aspect_ratio": "16:9", "cinema_mode": "native_extend", "locale": "en-US",
    }

    app = create_app(AppConfig(data_dir=tmp_path / "r8_app"), start_worker=False)
    client = TestClient(app)
    prj_id = client.post("/api/projects", json={"type": "cinema", "title": "R8 Cinema"}).json()["id"]
    dub_prj_id = client.post("/api/projects", json={"type": "screen_dub", "title": "R8 Dub"}).json()["id"]

    # =========================================================================
    # 1. P0-R8-01: SQLite orphan recovery & legacy failed_stage="render" MUST preserve post-gen evidence (0 POSTs!)
    # =========================================================================
    with app.state.db.transaction() as conn:
        app.state.repo.insert_job(
            {
                "id": "job_p0_r8_01_orphan", "project_id": prj_id, "title": "OrphanRender", "operation": "new_film",
                "cinema_mode": "native_extend", "status": "rendering", "active_node": None, "steps": [],
                "spec": {"settings": {**base_settings, "duration_sec": 4}, "blueprint": bp_1},
                "shots": [], "dispatch_id": str(uuid.uuid4()), "output_asset_id": None, "media_revision": 0,
            },
            conn,
        )
        app.state.repo.insert_job(
            {
                "id": "job_p0_r8_01_fstage", "project_id": prj_id, "title": "FailedRenderStage", "operation": "new_film",
                "cinema_mode": "native_extend", "status": "failed", "error_code": "WORKER_INTERRUPTED",
                "failed_stage": "render", "steps": [],
                "spec": {"settings": {**base_settings, "duration_sec": 4}, "blueprint": bp_1},
                "shots": [], "dispatch_id": str(uuid.uuid4()), "output_asset_id": None, "media_revision": 0,
            },
            conn,
        )
    assert app.state.worker.converge_orphaned_jobs(startup=True) >= 1

    submit_spy_p0_1 = MagicMock()
    app.state.video_provider.submit_video = submit_spy_p0_1
    for jid_p01 in ("job_p0_r8_01_orphan", "job_p0_r8_01_fstage"):
        raw_j = app.state.repo.get_job_raw(jid_p01)
        assert raw_j is not None and raw_j["status"] == "failed"
        pub_j = project_job_public(raw_j)
        assert pub_j["resume_mode"] is None and pub_j["can_resume"] is False
        res_409 = client.post(
            f"/api/jobs/{jid_p01}/resume",
            json={"request_id": str(uuid.uuid4()), "expected_state_revision": pub_j["state_revision"], "expected_resume_mode": "generate_remaining"},
        )
        assert res_409.status_code == 409
        # Even if queued directly into worker -> MUST refuse with 0 billable provider POSTs!
        app.state.repo.update_job_fields(
            jid_p01,
            {"status": "queued", "dispatch_id": str(uuid.uuid4()), "selected_resume_mode": "generate_remaining"},
        )
        app.state.worker.run_job(jid_p01)
        after_j = app.state.repo.get_job_raw(jid_p01)
        assert after_j is not None and after_j["status"] == "failed" and after_j["error_code"] == "NEEDS_RECONCILIATION"
    assert submit_spy_p0_1.call_count == 0

    # =========================================================================
    # 2. P0-R8-02: Malformed / truncated / dict shots_json in SQLite MUST block recovery & never crash listing (0 POSTs!)
    # =========================================================================
    with app.state.db.transaction() as conn:
        for jid_corrupt, raw_shots_json in (
            ("job_p0_r8_02_trunc", '[{"reel":1,"submission_phase":"submitted","muse_task_id":"t_lost"'),
            ("job_p0_r8_02_dict", '{"1":{"submission_phase":"committed","video_ok":true}}'),
        ):
            app.state.repo.insert_job(
                {
                    "id": jid_corrupt, "project_id": prj_id, "title": jid_corrupt, "operation": "new_film",
                    "cinema_mode": "native_extend", "status": "failed", "error_code": "PROVIDER_TIMEOUT",
                    "steps": [], "spec": {"settings": {**base_settings, "duration_sec": 4}, "blueprint": bp_1},
                    "shots": [], "dispatch_id": str(uuid.uuid4()),
                },
                conn,
            )
            conn.execute("UPDATE jobs SET shots_json = ? WHERE id = ?", (raw_shots_json, jid_corrupt))

    # Listing & single GET MUST succeed (HTTP 200, never crash _is_valid_committed_clip on dict keys!)
    list_resp = client.get(f"/api/jobs?project_id={prj_id}")
    assert list_resp.status_code == 200
    submit_spy_p0_2 = MagicMock()
    app.state.video_provider.submit_video = submit_spy_p0_2
    for jid_corrupt in ("job_p0_r8_02_trunc", "job_p0_r8_02_dict"):
        get_resp = client.get(f"/api/jobs/{jid_corrupt}")
        assert get_resp.status_code == 200
        dto = get_resp.json()
        assert dto["resume_mode"] is None and dto["can_resume"] is False
        r409 = client.post(
            f"/api/jobs/{jid_corrupt}/resume",
            json={"request_id": str(uuid.uuid4()), "expected_state_revision": dto["state_revision"], "expected_resume_mode": "generate_remaining"},
        )
        assert r409.status_code == 409
        app.state.repo.update_job_fields(
            jid_corrupt,
            {"status": "queued", "dispatch_id": str(uuid.uuid4()), "selected_resume_mode": "generate_remaining"},
        )
        app.state.worker.run_job(jid_corrupt)
        after_c = app.state.repo.get_job_raw(jid_corrupt)
        assert after_c is not None and after_c["status"] == "failed" and after_c["error_code"] == "NEEDS_RECONCILIATION"
    assert submit_spy_p0_2.call_count == 0

    # =========================================================================
    # 3. P0-R8-03: Reordered [reel 2, reel 1] & surplus checkpoints MUST reject with NEEDS_RECONCILIATION (0 POSTs!)
    # =========================================================================
    reordered_shots = [
        {"reel": 2, "duration_sec": 4, "submission_phase": "unsubmitted"},
        {
            "reel": 1, "duration_sec": 4, "submission_phase": "committed", "video_ok": True,
            "completed_task_id": "t_r1", "muse_task_id": "", "clip_file": str(clip_ok), "clip_digest": file_sha256(clip_ok),
        },
    ]
    assert evaluate_resume_mode("failed", "cinema", {"shots": reordered_shots}, blueprint=bp_2) is None
    submit_spy_p0_3 = MagicMock()
    prov_p0_3 = MagicMock()
    prov_p0_3.submit_video = submit_spy_p0_3
    with pytest.raises(CinemaExecutionError) as ei_reord:
        execute_native_cinema_job(
            work_dir=tmp_path / "r8_reord",
            settings=base_settings,
            blueprint=bp_2,
            internal_state={"shots": [dict(s) for s in reordered_shots]},
            video_provider=prov_p0_3,
            on_checkpoint=lambda st: None,
            selected_resume_mode="generate_remaining",
        )
    assert ei_reord.value.error_code == "NEEDS_RECONCILIATION"
    assert submit_spy_p0_3.call_count == 0

    surplus_shots = [
        {"reel": 1, "duration_sec": 4, "submission_phase": "unsubmitted"},
        {"reel": 2, "duration_sec": 4, "submission_phase": "submitted", "muse_task_id": "t_surplus"},
    ]
    assert evaluate_resume_mode("failed", "cinema", {"shots": surplus_shots}, blueprint=bp_1) is None
    surplus_state = {"shots": [dict(s) for s in surplus_shots]}
    with pytest.raises(CinemaExecutionError) as ei_surp:
        execute_native_cinema_job(
            work_dir=tmp_path / "r8_surp",
            settings={**base_settings, "duration_sec": 4},
            blueprint=bp_1,
            internal_state=surplus_state,
            video_provider=prov_p0_3,
            on_checkpoint=lambda st: None,
            selected_resume_mode="generate_remaining",
        )
    assert ei_surp.value.error_code == "NEEDS_RECONCILIATION"
    assert len(surplus_state["shots"]) == 2  # MUST NOT silently truncate surplus checkpoint!
    assert submit_spy_p0_3.call_count == 0

    # =========================================================================
    # 4. P1-R8-01: Existing SQLite dub_plan missing privacy_items MUST NOT qualify for rerender_dub; no 1ms endpoint slack!
    # =========================================================================
    src_dub_path = app.state.config.data_dir / f"projects/{dub_prj_id}/source/src_r8.mp4"
    src_dub_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(clip_ok, src_dub_path)
    src_dub_asset = app.state.repo.create_asset(
        project_id=dub_prj_id, kind="source_video", role="media", name="src_r8.mp4",
        mime_type="video/mp4", rel_path=f"projects/{dub_prj_id}/source/src_r8.mp4",
        sha256=file_sha256(src_dub_path), size_bytes=src_dub_path.stat().st_size,
        width=320, height=180, duration_sec=4.0,
    )
    malformed_plan_missing_priv = {
        "source_asset_id": src_dub_asset["id"],
        "source_url": f"/api/media/{src_dub_asset['id']}",
        "source_sha256": file_sha256(src_dub_path),
        "source_duration_sec": 4.0,
        "source_width": 320, "source_height": 180, "source_fps": 24.0,
        "cuts": [],
        "steps": [{"id": "s1", "title": "S1", "narration": "Narration", "start_sec": 0.0, "end_sec": 4.0}],
    }
    with pytest.raises(ApiError) as ei_vp:
        validate_dub_plan(malformed_plan_missing_priv, 4.0)
    assert ei_vp.value.code == "INVALID_DUB_PLAN"

    # Strict upper bound: 0.0008s past duration MUST fail (no 1ms slack!)
    with pytest.raises(ApiError) as ei_slack:
        validate_dub_plan(
            {**malformed_plan_missing_priv, "privacy_items": [], "steps": [{"id": "s1", "title": "S1", "narration": "N", "start_sec": 0.0, "end_sec": 4.0008}]},
            4.0,
        )
    assert ei_slack.value.code == "INVALID_DUB_PLAN"

    with app.state.db.transaction() as conn:
        app.state.repo.insert_job(
            {
                "id": "job_p1_r8_01_fail", "project_id": dub_prj_id, "title": "BadDubFail", "operation": "screen_dub",
                "cinema_mode": None, "status": "failed", "error_code": "RENDER_FAILED", "steps": [],
                "spec": {"source_asset_id": src_dub_asset["id"]}, "shots": [],
                "dub_plan": malformed_plan_missing_priv, "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )
        app.state.repo.insert_job(
            {
                "id": "job_p1_r8_01_rev", "project_id": dub_prj_id, "title": "BadDubRev", "operation": "screen_dub",
                "cinema_mode": None, "status": "awaiting_review", "steps": [],
                "spec": {"source_asset_id": src_dub_asset["id"]}, "shots": [],
                "dub_plan": malformed_plan_missing_priv, "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )
    pub_bad_dub = project_job_public(app.state.repo.get_job_raw("job_p1_r8_01_fail"))
    assert pub_bad_dub["resume_mode"] == "reanalyze"  # NEVER rerender_dub!
    r_bad_ren = client.post(
        "/api/jobs/job_p1_r8_01_rev/dub-render",
        json={"request_id": str(uuid.uuid4()), "expected_state_revision": 1},
    )
    assert r_bad_ren.status_code == 422

    # =========================================================================
    # 5. P1-R8-03: 2-reel job where reel 1 hits MEDIA_PROBE_FAILED -> redownload_existing -> RESUME_MODE_BOUNDARY -> generate_remaining for reel 2!
    # =========================================================================
    with app.state.db.transaction() as conn:
        app.state.repo.insert_job(
            {
                "id": "job_p1_r8_03_2reel", "project_id": prj_id, "title": "TwoReelRecover", "operation": "new_film",
                "cinema_mode": "native_extend", "status": "queued", "steps": [],
                "spec": {"settings": base_settings, "blueprint": bp_2},
                "shots": [], "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )
    post_calls_r803: list[dict] = []
    dl_attempt = {"n": 0}
    def _sub_r803(**kw):
        post_calls_r803.append(kw)
        return {"id": f"task_r803_{len(post_calls_r803)}", "status": "completed", "progress": 100, "video_url": None}
    def _dl_r803(tid, dest, video_url=None):
        dl_attempt["n"] += 1
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dl_attempt["n"] == 1:
            dest.write_bytes(b"corrupt-mp4-bytes")  # Triggers MEDIA_PROBE_FAILED on reel 1!
        elif tid == "task_r803_1":
            shutil.copy2(clip_ok, dest)
        else:
            shutil.copy2(clip_ok_2, dest)
        return dest
    app.state.video_provider.submit_video = MagicMock(side_effect=_sub_r803)
    app.state.video_provider.download_video = MagicMock(side_effect=_dl_r803)

    # Attempt 1: submits reel 1 -> corrupt download -> MEDIA_PROBE_FAILED
    app.state.worker.run_job("job_p1_r8_03_2reel")
    j_step1 = app.state.repo.get_job_raw("job_p1_r8_03_2reel")
    assert j_step1 is not None and j_step1["error_code"] == "MEDIA_PROBE_FAILED" and j_step1["failed_reel"] == 1
    pub_step1 = project_job_public(j_step1)
    assert pub_step1["resume_mode"] == "redownload_existing"
    assert len(post_calls_r803) == 1

    # Attempt 2: redownload_existing -> commits reel 1 -> hits RESUME_MODE_BOUNDARY on untouched reel 2
    r_redl = client.post(
        "/api/jobs/job_p1_r8_03_2reel/resume",
        json={"request_id": str(uuid.uuid4()), "expected_state_revision": pub_step1["state_revision"], "expected_resume_mode": "redownload_existing"},
    )
    assert r_redl.status_code == 202
    app.state.worker.run_job("job_p1_r8_03_2reel")
    j_step2 = app.state.repo.get_job_raw("job_p1_r8_03_2reel")
    assert j_step2 is not None and j_step2["error_code"] == "RESUME_MODE_BOUNDARY"
    assert len(post_calls_r803) == 1  # Still ZERO extra POST!
    pub_step2 = project_job_public(j_step2)
    assert pub_step2["resume_mode"] == "generate_remaining"  # Untouched reel 2 MUST NOT be permanently blocked!

    # Attempt 3: generate_remaining -> reuses reel 1, submits ONLY reel 2 -> done!
    r_gen = client.post(
        "/api/jobs/job_p1_r8_03_2reel/resume",
        json={"request_id": str(uuid.uuid4()), "expected_state_revision": pub_step2["state_revision"], "expected_resume_mode": "generate_remaining"},
    )
    assert r_gen.status_code == 202
    app.state.worker.run_job("job_p1_r8_03_2reel")
    j_step3 = app.state.repo.get_job_raw("job_p1_r8_03_2reel")
    assert j_step3 is not None and j_step3["status"] == "done"
    assert len(post_calls_r803) == 2  # Exactly 1 POST for reel 1 + 1 POST for reel 2!

    # =========================================================================
    # 6. P1-R8-04 & P1-R8-05: storyboard_i2v MUST reject ref assets; missing declared ref MUST fail closed (never renumber!)
    # =========================================================================
    char_png = _make_png(tmp_path / "r8_char.png", 200, 50, 50)
    scene_png = _make_png(tmp_path / "r8_scene.png", 40, 120, 200)
    c_up = client.post(
        f"/api/projects/{prj_id}/assets",
        files={"file": ("char.png", char_png.read_bytes(), "image/png")},
        data={"name": "R8 Hero", "role": "character"},
    ).json()
    s_up = client.post(
        f"/api/projects/{prj_id}/assets",
        files={"file": ("scene.png", scene_png.read_bytes(), "image/png")},
        data={"name": "R8 Alley", "role": "scene"},
    ).json()

    # P1-R8-04: storyboard_i2v preview & direct shoot MUST reject reference assets with 422!
    r_prev_i2v = client.post(
        f"/api/projects/{prj_id}/cinema/preview",
        json={"settings": {**base_settings, "cinema_mode": "storyboard_i2v", "character_asset_id": c_up["id"]}},
    )
    assert r_prev_i2v.status_code == 422
    r_shoot_i2v = client.post(
        f"/api/projects/{prj_id}/cinema/shoot",
        json={"request_id": str(uuid.uuid4()), "mode": "direct", "batch": False, "settings": {**base_settings, "cinema_mode": "storyboard_i2v", "scene_asset_id": s_up["id"]}},
    )
    assert r_shoot_i2v.status_code == 422
    with app.state.db.transaction() as conn:
        app.state.repo.insert_job(
            {
                "id": "job_p1_r8_04_i2v", "project_id": prj_id, "title": "I2VRef", "operation": "new_film",
                "cinema_mode": "storyboard_i2v", "status": "queued", "steps": [],
                "spec": {"settings": {**base_settings, "duration_sec": 4, "cinema_mode": "storyboard_i2v", "character_asset_id": c_up["id"]}, "blueprint": bp_1},
                "shots": [], "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )
    spy_i2v = MagicMock()
    app.state.video_provider.submit_video = spy_i2v
    app.state.worker.run_job("job_p1_r8_04_i2v")
    assert app.state.repo.get_job_raw("job_p1_r8_04_i2v")["error_code"] == "CHECKPOINT_INVALID"
    assert spy_i2v.call_count == 0

    # P1-R8-05: Missing declared character_asset_id (after archive -> delete -> unarchive) MUST fail closed (0 POSTs, never renumber scene to @Image1!)
    prj_miss = client.post("/api/projects", json={"type": "cinema", "title": "MissRefProj"}).json()["id"]
    cm_up = client.post(
        f"/api/projects/{prj_miss}/assets",
        files={"file": ("cm.png", char_png.read_bytes(), "image/png")},
        data={"name": "Gone Hero", "role": "character"},
    ).json()
    sm_up = client.post(
        f"/api/projects/{prj_miss}/assets",
        files={"file": ("sm.png", scene_png.read_bytes(), "image/png")},
        data={"name": "Kept Scene", "role": "scene"},
    ).json()
    with app.state.db.transaction() as conn:
        app.state.repo.insert_job(
            {
                "id": "job_p1_r8_05_miss", "project_id": prj_miss, "title": "MissRef", "operation": "new_film",
                "cinema_mode": "native_extend", "status": "failed", "error_code": "PROVIDER_RATE_LIMITED", "steps": [],
                "spec": {"settings": {**base_settings, "duration_sec": 4, "character_asset_id": cm_up["id"], "scene_asset_id": sm_up["id"]}, "blueprint": bp_1},
                "shots": [], "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )
    assert client.patch(f"/api/projects/{prj_miss}", json={"status": "archived"}).status_code == 200
    assert client.delete(f"/api/assets/{cm_up['id']}").status_code == 200
    assert client.patch(f"/api/projects/{prj_miss}", json={"status": "active"}).status_code == 200
    pub_miss = project_job_public(app.state.repo.get_job_raw("job_p1_r8_05_miss"))
    assert pub_miss["resume_mode"] is None
    assert client.post(
        "/api/jobs/job_p1_r8_05_miss/resume",
        json={"request_id": str(uuid.uuid4()), "expected_state_revision": pub_miss["state_revision"], "expected_resume_mode": "generate_remaining"},
    ).status_code == 409
    spy_miss = MagicMock()
    app.state.video_provider.submit_video = spy_miss
    app.state.repo.update_job_fields("job_p1_r8_05_miss", {"status": "queued", "dispatch_id": str(uuid.uuid4()), "selected_resume_mode": "generate_remaining"})
    app.state.worker.run_job("job_p1_r8_05_miss")
    assert app.state.repo.get_job_raw("job_p1_r8_05_miss")["error_code"] == "CHECKPOINT_INVALID"
    assert spy_miss.call_count == 0

    # =========================================================================
    # 7. P1-R8-02, P1-R8-06, P1-R8-07, P1-R8-08, P1-R8-09 & P0-R8-01 legacy migration tests
    # =========================================================================
    leg_r8 = tmp_path / "leg_r8"
    (leg_r8 / "_refs").mkdir(parents=True)
    # _refs/scene_alley.png for P1-R8-07
    refs_alley = _make_png(leg_r8 / "_refs" / "scene_alley.png", 30, 80, 140)
    # Project-scoped char ref (outside _refs/) for P1-R8-06
    proj_char_ref = _make_png(leg_r8 / "local_hero.png", 210, 90, 40)
    # Legacy storyboard_i2v PNG keyframe for P1-R8-09
    i2v_kf_png = _make_png(leg_r8 / "kf_shot1.png", 120, 220, 80)

    # P1-R8-02: Source MP4 + output MP4 with appended valid MP4 `free` container box (different file SHA-256, identical video stream!)
    dub_src_r8 = _make_solid_or_box_mp4(leg_r8 / "dub_src.mp4", width=320, height=180, duration=3.0)
    dub_free_out = leg_r8 / "dub_out_freebox.mp4"
    free_box = struct.pack(">I", 16) + b"free" + b"01234567"
    dub_free_out.write_bytes(dub_src_r8.read_bytes() + free_box)
    assert file_sha256(dub_free_out) != file_sha256(dub_src_r8)

    # P1-R8-08: Parent clip + sequel checkpoints (valid missing is_extend vs invalid is_extend=False fingerprint)
    parent_mp4 = _make_solid_or_box_mp4(leg_r8 / "parent_film.mp4", width=320, height=180, duration=4.0)
    seq_clip_mp4 = _make_solid_or_box_mp4(leg_r8 / "seq_clip.mp4", width=320, height=180, duration=4.0, box_spec="drawbox=x=20:y=20:w=40:h=40:color=green:t=fill")
    seq_reel = {"reel": 1, "duration_sec": 4, "subject": "Hero", "environment": "Alley", "action": "Runs", "camera": "Track", "lighting": "Neon", "sound": "Steps", "dialogue": []}
    seq_settings_ref = {"title": "Seq", "script": "Runs", "duration_sec": 4, "aspect_ratio": "16:9", "director_preset": "auto", "style_bible": "", "protagonist": "", "cinema_mode": "native_extend", "locale": "zh-CN"}
    seq_fp_true = compute_reel_fingerprint(
        compile_reel_prompt(seq_reel, seq_settings_ref, is_extend=True),
        4, "16:9", True, prev_clip_sha256=file_sha256(parent_mp4),
    )
    seq_fp_false = compute_reel_fingerprint(
        compile_reel_prompt(seq_reel, seq_settings_ref, is_extend=False),
        4, "16:9", False,
    )

    # P1-R8-09: Legacy storyboard_i2v checkpoint fingerprinted against exact PNG keyframe bytes
    i2v_reel = {"reel": 1, "duration_sec": 4, "subject": "Cat", "environment": "Desk", "action": "Jumps", "camera": "Static", "lighting": "Warm", "sound": "Meow", "dialogue": []}
    i2v_fp_png = compute_reel_fingerprint(
        compile_reel_prompt(i2v_reel, {**seq_settings_ref, "title": "I2VPNG", "script": "Jumps", "cinema_mode": "storyboard_i2v"}, is_extend=False),
        4, "16:9", False, ref_image_sha256=file_sha256(i2v_kf_png),
    )

    (leg_r8 / "jobs_index.json").write_text(
        json.dumps([
            # P0-R8-01 (legacy failed_stage="render")
            {"id": "leg_r8_fail_render", "operation": "new_film", "status": "failed", "failed_stage": "render", "error_code": "WORKER_INTERRUPTED", "duration": 4, "script": "S", "shots": []},
            # P1-R8-01 (legacy 1ms out-of-bounds step endpoint MUST be rejected -> reanalyze!)
            {
                "id": "leg_r8_dub_1ms", "operation": "screen_dub", "status": "failed", "source_file": str(dub_src_r8),
                "dub_plan": {
                    "privacy_items": [], "cuts": [],
                    "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 3.0008}],
                },
            },
            # P1-R8-02 (container-only `free` box appended -> identical video stream MUST be quarantined!)
            {
                "id": "leg_r8_dub_freebox", "operation": "screen_dub", "status": "done",
                "source_file": str(dub_src_r8), "output_file": str(dub_free_out),
                "dub_plan": {
                    "privacy_items": [{"id": "p1", "action": "cut", "start_sec": 0.5, "end_sec": 1.5, "x": 0.1, "y": 0.1, "width": 0.2, "height": 0.2}],
                    "cuts": [], "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 3.0}],
                },
            },
            # P1-R8-06 (project-scoped ref promoted -> original project deleted -> asset MUST survive!)
            {
                "id": "leg_r8_proj_ref", "operation": "new_film", "status": "done", "title": "ProjRef",
                "output_file": str(parent_mp4), "duration": 4, "character_ref_file": str(proj_char_ref),
            },
            # P1-R8-07 (scene ref resolved via _refs/ MUST get role="scene" so sequel creation succeeds!)
            {
                "id": "leg_r8_scene_global", "operation": "new_film", "status": "done", "title": "SceneParent",
                "output_file": str(parent_mp4), "duration": 4, "scene_ref_file": "scene_alley.png",
            },
            # P1-R8-08a (valid sequel checkpoint omitting is_extend -> MUST stay render_only!)
            {
                "id": "leg_r8_seq_parent", "operation": "new_film", "status": "done", "title": "SeqRoot",
                "output_file": str(parent_mp4), "duration": 4,
            },
            {
                "id": "leg_r8_seq_valid_no_flag", "operation": "extend_film", "parent_job_id": "leg_r8_seq_parent",
                "status": "failed", "title": "Seq", "script": "Runs", "duration": 4,
                "shots": [{**seq_reel, "submission_phase": "committed", "video_ok": True, "clip_file": str(seq_clip_mp4), "clip_digest": file_sha256(seq_clip_mp4), "generation_fingerprint": seq_fp_true}],
            },
            # P1-R8-08b (incompatible non-extension fingerprint on sequel -> MUST require reconciliation!)
            {
                "id": "leg_r8_seq_bad_fp", "operation": "extend_film", "parent_job_id": "leg_r8_seq_parent",
                "status": "failed", "title": "Seq", "script": "Runs", "duration": 4,
                "shots": [{**seq_reel, "submission_phase": "committed", "video_ok": True, "clip_file": str(seq_clip_mp4), "clip_digest": file_sha256(seq_clip_mp4), "generation_fingerprint": seq_fp_false}],
            },
            # P1-R8-09 (legacy storyboard_i2v PNG keyframe preserves exact digest -> render_only!)
            {
                "id": "leg_r8_i2v_png", "operation": "new_film", "cinema_mode": "storyboard_i2v",
                "status": "failed", "title": "I2VPNG", "script": "Jumps", "duration": 4,
                "shots": [{**i2v_reel, "submission_phase": "committed", "video_ok": True, "clip_file": str(seq_clip_mp4), "clip_digest": file_sha256(seq_clip_mp4), "image_file": str(i2v_kf_png), "generation_fingerprint": i2v_fp_png}],
            },
        ]),
        encoding="utf-8",
    )
    mig_r8_out = tmp_path / "mig_r8"
    mig_r8_rep = migrate_legacy_data(leg_r8, mig_r8_out)
    assert mig_r8_rep["jobs"] == 9
    app_m8 = create_app(AppConfig(data_dir=mig_r8_out), start_worker=False)
    cl_m8 = TestClient(app_m8)

    # Check P0-R8-01 legacy failed_stage="render"
    assert project_job_public(app_m8.state.repo.get_job_raw("leg_r8_fail_render"))["resume_mode"] is None

    # Check P1-R8-01 1ms out-of-bounds rejected
    j_1ms = app_m8.state.repo.get_job_raw("leg_r8_dub_1ms")
    assert j_1ms is not None and j_1ms["dub_plan"] is None and project_job_public(j_1ms)["resume_mode"] == "reanalyze"

    # Check P1-R8-02 container-only `free` box quarantined (no output, no preview, no cover!)
    j_fb = app_m8.state.repo.get_job_raw("leg_r8_dub_freebox")
    assert j_fb is not None and j_fb["output_asset_id"] is None and j_fb["preview_asset_id"] is None and j_fb["status"] == "failed"
    assert app_m8.state.repo.get_project(j_fb["project_id"])["cover_asset_id"] is None

    # Check P1-R8-06: promote migrated project ref -> delete original project -> promoted global asset survives & serves 200!
    j_pr = app_m8.state.repo.get_job_raw("leg_r8_proj_ref")
    assert j_pr is not None
    orig_ref_aid = j_pr["spec"]["settings"]["character_asset_id"]
    assert orig_ref_aid is not None
    r_prom = cl_m8.post(f"/api/assets/{orig_ref_aid}/promote", json={})
    assert r_prom.status_code == 200 and r_prom.json()["scope"] == "global"
    assert cl_m8.delete(f"/api/projects/{j_pr['project_id']}").status_code == 200
    assert cl_m8.get(f"/api/media/{orig_ref_aid}").status_code == 200

    # Also test promoting an existing SQLite asset whose rel_path is still under projects/{pid}/refs/
    legacy_pid = cl_m8.post("/api/projects", json={"type": "cinema", "title": "LegacyPathProj"}).json()["id"]
    leg_rel = f"projects/{legacy_pid}/refs/ref_old_loc.png"
    leg_abs = app_m8.state.config.data_dir / leg_rel
    _make_png(leg_abs, 99, 88, 77)
    old_asset = app_m8.state.repo.create_asset(
        asset_id="ref_old_loc", project_id=legacy_pid, kind="character_ref", role="character",
        name="OldLoc", mime_type="image/png", rel_path=leg_rel,
        sha256=file_sha256(leg_abs), size_bytes=leg_abs.stat().st_size, width=32, height=32,
    )
    assert cl_m8.post(f"/api/assets/{old_asset['id']}/promote", json={}).status_code == 200
    assert cl_m8.delete(f"/api/projects/{legacy_pid}").status_code == 200
    assert cl_m8.get(f"/api/media/{old_asset['id']}").status_code == 200

    # Check P1-R8-07: scene resolved via _refs/ has role="scene" AND sequel inheriting it returns 202!
    j_sg = app_m8.state.repo.get_job_raw("leg_r8_scene_global")
    assert j_sg is not None
    sg_scene_aid = j_sg["spec"]["settings"]["scene_asset_id"]
    assert sg_scene_aid is not None
    sg_asset_row = app_m8.state.repo.get_asset_row(sg_scene_aid)
    assert sg_asset_row is not None and sg_asset_row["role"] == "scene" and sg_asset_row["kind"] == "scene_ref"
    r_seq_sg = cl_m8.post(
        "/api/jobs/leg_r8_scene_global/sequel",
        json={"request_id": str(uuid.uuid4()), "parent_revision": 1, "title": "Part 2", "script": "Continue.", "extension_duration": 4},
    )
    assert r_seq_sg.status_code == 202

    # Check P1-R8-08: authoritative is_extend calculation across migration & execution
    assert project_job_public(app_m8.state.repo.get_job_raw("leg_r8_seq_valid_no_flag"))["resume_mode"] == "render_only"
    assert project_job_public(app_m8.state.repo.get_job_raw("leg_r8_seq_bad_fp"))["resume_mode"] is None

    # Check P1-R8-09: legacy storyboard_i2v PNG keyframe preserves exact digest -> render_only!
    j_i2v_png = app_m8.state.repo.get_job_raw("leg_r8_i2v_png")
    assert j_i2v_png is not None and j_i2v_png["shots"][0]["image_file"].endswith(".png")
    assert project_job_public(j_i2v_png)["resume_mode"] == "render_only"


def test_codex_gate_r9_all_5_p0_and_7_p1_regressions(tmp_path: Path) -> None:
    """Comprehensive TDD regression suite covering ALL 5 P0 + 7 P1 findings from Codex Round 9 xhigh Gate."""
    import struct
    import uuid
    import zlib
    from unittest.mock import MagicMock

    from fastapi.testclient import TestClient

    from visionflow.api.app import create_app
    from visionflow.cinema.native_runner import (
        CinemaExecutionError,
        evaluate_resume_mode,
        execute_native_cinema_job,
    )
    from visionflow.config import AppConfig
    from visionflow.dubbing.vision_analyzer import _normalize_vision_output
    from visionflow.jobs.state_machine import project_job_public
    from visionflow.media.thumbnails import file_sha256
    from visionflow.migrate import migrate_legacy_data

    def _make_png(path: Path, r: int = 50, g: int = 160, b: int = 210) -> Path:
        def _chk(tag: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        rows = b"".join(b"\x00" + bytes([r, g, b]) * 32 for _ in range(32))
        png = (
            b"\x89PNG\r\n\x1a\n"
            + _chk(b"IHDR", struct.pack(">IIBBBBB", 32, 32, 8, 2, 0, 0, 0))
            + _chk(b"IDAT", zlib.compress(rows))
            + _chk(b"IEND", b"")
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(png)
        return path

    clip_ok = _make_solid_or_box_mp4(tmp_path / "r9_clip.mp4", width=320, height=180, duration=4.0)
    clip_ok_b = _make_solid_or_box_mp4(tmp_path / "r9_clip_b.mp4", width=320, height=180, duration=4.0, box_spec="drawbox=x=5:y=5:w=50:h=50:color=red:t=fill")
    bp_1 = {
        "title": "One", "synopsis": "S",
        "reels": [{"reel": 1, "duration_sec": 4, "subject": "H", "environment": "E", "action": "A", "camera": "C", "lighting": "L", "sound": "S", "dialogue": []}],
    }
    bp_2 = {
        "title": "Two", "synopsis": "S",
        "reels": [
            {"reel": 1, "duration_sec": 4, "subject": "H", "environment": "E", "action": "A", "camera": "C", "lighting": "L", "sound": "S", "dialogue": []},
            {"reel": 2, "duration_sec": 4, "subject": "H", "environment": "E2", "action": "A2", "camera": "C", "lighting": "L", "sound": "S", "dialogue": []},
        ],
    }
    base_settings = {
        "title": "R9", "script": "Hero walks.", "duration_sec": 8,
        "aspect_ratio": "16:9", "cinema_mode": "native_extend", "locale": "en-US",
    }

    app = create_app(AppConfig(data_dir=tmp_path / "r9_app"), start_worker=False)
    client = TestClient(app)
    prj_id = client.post("/api/projects", json={"type": "cinema", "title": "R9 Cinema"}).json()["id"]
    dub_prj_id = client.post("/api/projects", json={"type": "screen_dub", "title": "R9 Dub"}).json()["id"]

    # =========================================================================
    # 1. P0-R9-01: Conflicting-stage orphan (status=queued, active_node=video, failed_stage=publish, shots=[]) MUST keep billing evidence (0 POSTs!)
    # =========================================================================
    with app.state.db.transaction() as conn:
        app.state.repo.insert_job(
            {
                "id": "job_p0_r9_01_conflict", "project_id": prj_id, "title": "ConflictStage", "operation": "new_film",
                "cinema_mode": "native_extend", "status": "queued", "active_node": "video", "failed_stage": "publish",
                "steps": [], "spec": {"settings": {**base_settings, "duration_sec": 4}, "blueprint": bp_1},
                "shots": [], "dispatch_id": str(uuid.uuid4()), "output_asset_id": None, "media_revision": 0,
            },
            conn,
        )
    assert app.state.worker.converge_orphaned_jobs(startup=True) >= 1
    j_p01 = app.state.repo.get_job_raw("job_p0_r9_01_conflict")
    assert j_p01 is not None and j_p01["status"] == "failed"
    assert j_p01["spec"].get("post_generation_billing_evidence") is True
    assert project_job_public(j_p01)["resume_mode"] is None
    spy_p01 = MagicMock()
    app.state.video_provider.submit_video = spy_p01
    app.state.repo.update_job_fields("job_p0_r9_01_conflict", {"status": "queued", "dispatch_id": str(uuid.uuid4()), "selected_resume_mode": "generate_remaining"})
    app.state.worker.run_job("job_p0_r9_01_conflict")
    assert app.state.repo.get_job_raw("job_p0_r9_01_conflict")["error_code"] == "NEEDS_RECONCILIATION"
    assert spy_p01.call_count == 0

    # =========================================================================
    # 2. P0-R9-02: Migration preserves failed_reel; missing/mismatched failed_reel MUST NOT relax MEDIA_PROBE_FAILED protection (0 POSTs!)
    # =========================================================================
    leg_p02 = tmp_path / "leg_r9_p02"
    leg_p02.mkdir()
    (leg_p02 / "jobs_index.json").write_text(
        json.dumps([
            {
                "id": "leg_r9_probe_r2", "operation": "new_film", "status": "failed",
                "error_code": "MEDIA_PROBE_FAILED", "failed_reel": 2, "duration": 8, "script": "Two",
                "shots": [
                    {"reel": 1, "duration_sec": 4, "submission_phase": "remote_completed", "muse_task_id": "t_r1"},
                    {"reel": 2, "duration_sec": 4, "submission_phase": "unsubmitted"},
                ],
            }
        ]),
        encoding="utf-8",
    )
    mig_p02_out = tmp_path / "mig_r9_p02"
    migrate_legacy_data(leg_p02, mig_p02_out)
    app_p02 = create_app(AppConfig(data_dir=mig_p02_out), start_worker=False)
    j_p02 = app_p02.state.repo.get_job_raw("leg_r9_probe_r2")
    assert j_p02 is not None and j_p02["failed_reel"] == 2
    assert j_p02["spec"].get("post_generation_billing_evidence") is True
    # Even after reel 1 is recovered and committed -> reel 2 MUST NOT authorize generate_remaining!
    shots_after_r1 = [
        {
            "reel": 1, "duration_sec": 4, "submission_phase": "committed", "video_ok": True,
            "completed_task_id": "t_r1", "muse_task_id": "", "clip_file": str(clip_ok), "clip_digest": file_sha256(clip_ok),
        },
        {"reel": 2, "duration_sec": 4, "submission_phase": "unsubmitted"},
    ]
    app_p02.state.repo.update_job_fields("leg_r9_probe_r2", {"shots": shots_after_r1, "error_code": "RESUME_MODE_BOUNDARY"})
    assert project_job_public(app_p02.state.repo.get_job_raw("leg_r9_probe_r2"))["resume_mode"] is None
    spy_p02 = MagicMock()
    app_p02.state.video_provider.submit_video = spy_p02
    app_p02.state.repo.update_job_fields("leg_r9_probe_r2", {"status": "queued", "dispatch_id": str(uuid.uuid4()), "selected_resume_mode": "generate_remaining"})
    app_p02.state.worker.run_job("leg_r9_probe_r2")
    assert app_p02.state.repo.get_job_raw("leg_r9_probe_r2")["error_code"] == "NEEDS_RECONCILIATION"
    assert spy_p02.call_count == 0
    # Ambiguous attribution (failed_reel=None) with MEDIA_PROBE_FAILED MUST ALSO remain protected (NOT relaxed)!
    assert evaluate_resume_mode(
        "failed", "cinema",
        {"shots": [{"reel": 1, "duration_sec": 4, "submission_phase": "unsubmitted"}, {"reel": 2, "duration_sec": 4, "submission_phase": "unsubmitted"}]},
        error_code="MEDIA_PROBE_FAILED", failed_reel=None, blueprint=bp_2,
    ) is None

    # =========================================================================
    # 3. P0-R9-03: Impossible dependency history [reel 1 unsubmitted, reel 2 committed] MUST reject (0 POSTs!)
    # =========================================================================
    gap_shots = [
        {"reel": 1, "duration_sec": 4, "submission_phase": "unsubmitted"},
        {
            "reel": 2, "duration_sec": 4, "submission_phase": "committed", "video_ok": True,
            "completed_task_id": "t_r2", "muse_task_id": "", "clip_file": str(clip_ok), "clip_digest": file_sha256(clip_ok),
        },
    ]
    assert evaluate_resume_mode("failed", "cinema", {"shots": gap_shots}, blueprint=bp_2) is None
    spy_p03 = MagicMock()
    prov_p03 = MagicMock()
    prov_p03.submit_video = spy_p03
    with pytest.raises(CinemaExecutionError) as ei_gap:
        execute_native_cinema_job(
            work_dir=tmp_path / "r9_gap",
            settings=base_settings,
            blueprint=bp_2,
            internal_state={"shots": [dict(s) for s in gap_shots]},
            video_provider=prov_p03,
            on_checkpoint=lambda st: None,
            selected_resume_mode="generate_remaining",
        )
    assert ei_gap.value.error_code == "NEEDS_RECONCILIATION"
    assert spy_p03.call_count == 0

    # =========================================================================
    # 4. P0-R9-04: Empty shots=[] with duplicate-reel blueprint [reel=1, reel=1] MUST be rejected (0 POSTs!)
    # =========================================================================
    bad_bp = {
        "title": "DupReels", "synopsis": "S",
        "reels": [
            {"reel": 1, "duration_sec": 4, "subject": "A", "environment": "E", "action": "X", "camera": "C", "lighting": "L", "sound": "S", "dialogue": []},
            {"reel": 1, "duration_sec": 4, "subject": "B", "environment": "E", "action": "Y", "camera": "C", "lighting": "L", "sound": "S", "dialogue": []},
        ],
    }
    assert evaluate_resume_mode("failed", "cinema", {"shots": []}, blueprint=bad_bp) is None
    spy_p04 = MagicMock()
    prov_p04 = MagicMock()
    prov_p04.submit_video = spy_p04
    with pytest.raises(CinemaExecutionError) as ei_bp:
        execute_native_cinema_job(
            work_dir=tmp_path / "r9_bad_bp",
            settings=base_settings,
            blueprint=bad_bp,
            internal_state={"shots": []},
            video_provider=prov_p04,
            on_checkpoint=lambda st: None,
            selected_resume_mode="generate_remaining",
        )
    assert ei_bp.value.error_code == "NEEDS_RECONCILIATION"
    assert spy_p04.call_count == 0

    # =========================================================================
    # 5. P0-R9-05 & P1-R9-02: Mismatched dub_plan.source_asset_id != spec.source_asset_id & malformed dub_plan MUST NOT expose editable review or publish!
    # =========================================================================
    src_a_path = app.state.config.data_dir / f"projects/{dub_prj_id}/source/rec_a.mp4"
    src_b_path = app.state.config.data_dir / f"projects/{dub_prj_id}/source/rec_b.mp4"
    src_a_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(clip_ok, src_a_path)
    shutil.copy2(clip_ok_b, src_b_path)
    ast_a = app.state.repo.create_asset(
        project_id=dub_prj_id, kind="source_video", role="media", name="rec_a.mp4",
        mime_type="video/mp4", rel_path=f"projects/{dub_prj_id}/source/rec_a.mp4",
        sha256=file_sha256(src_a_path), size_bytes=src_a_path.stat().st_size, width=320, height=180, duration_sec=4.0,
    )
    ast_b = app.state.repo.create_asset(
        project_id=dub_prj_id, kind="source_video", role="media", name="rec_b.mp4",
        mime_type="video/mp4", rel_path=f"projects/{dub_prj_id}/source/rec_b.mp4",
        sha256=file_sha256(src_b_path), size_bytes=src_b_path.stat().st_size, width=320, height=180, duration_sec=4.0,
    )
    plan_for_a = {
        "source_asset_id": ast_a["id"], "source_url": f"/api/media/{ast_a['id']}",
        "source_duration_sec": 4.0, "source_width": 320, "source_height": 180, "source_fps": 24.0,
        "context": "A", "voice": "zh-CN-XiaoxiaoNeural", "locale": "zh-CN", "show_hud": True,
        "privacy_items": [], "cuts": [],
        "steps": [{"id": "s1", "title": "S1", "narration": "N1", "start_sec": 0.0, "end_sec": 4.0}],
    }
    with app.state.db.transaction() as conn:
        # P0-R9-05: spec points to B, dub_plan points to A!
        app.state.repo.insert_job(
            {
                "id": "job_p0_r9_05_mismatch", "project_id": dub_prj_id, "title": "MismatchDub", "operation": "screen_dub",
                "cinema_mode": None, "status": "awaiting_review", "steps": [],
                "spec": {"source_asset_id": ast_b["id"], "dub_phase": "render"}, "shots": [],
                "dub_plan": plan_for_a, "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )
        # P1-R9-02: awaiting_review job whose stored dub_plan lacks privacy_items!
        app.state.repo.insert_job(
            {
                "id": "job_p1_r9_02_nopriv", "project_id": dub_prj_id, "title": "NoPrivReview", "operation": "screen_dub",
                "cinema_mode": None, "status": "awaiting_review", "steps": [],
                "spec": {"source_asset_id": ast_a["id"]}, "shots": [],
                "dub_plan": {k: v for k, v in plan_for_a.items() if k != "privacy_items"}, "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )
    # Public projection MUST quarantine BOTH (dub_plan=None, NOT editable with empty privacy_items)!
    pub_mis = client.get("/api/jobs/job_p0_r9_05_mismatch").json()
    assert pub_mis["dub_plan"] is None
    pub_np = client.get("/api/jobs/job_p1_r9_02_nopriv").json()
    assert pub_np["dub_plan"] is None
    # PUT /dub-review MUST reject saving over a mismatched or malformed stored plan!
    rev_payload = {
        "expected_state_revision": 1, "context": "A", "voice": "en-US-AriaNeural", "locale": "en-US",
        "show_hud": True, "privacy_items": [], "cuts": [],
        "steps": [{"id": "s1", "title": "S1", "narration": "N1", "start_sec": 0.0, "end_sec": 4.0}],
    }
    assert client.put("/api/jobs/job_p0_r9_05_mismatch/dub-review", json=rev_payload).status_code == 409
    assert client.put("/api/jobs/job_p1_r9_02_nopriv/dub-review", json=rev_payload).status_code == 409
    # POST /dub-render MUST reject mismatched source!
    assert client.post("/api/jobs/job_p0_r9_05_mismatch/dub-render", json={"request_id": str(uuid.uuid4()), "expected_state_revision": 1}).status_code == 409
    # Direct worker execution MUST fail closed with ZERO published output!
    app.state.repo.update_job_fields("job_p0_r9_05_mismatch", {"status": "queued", "dispatch_id": str(uuid.uuid4())})
    app.state.worker.run_job("job_p0_r9_05_mismatch")
    j_mis_after = app.state.repo.get_job_raw("job_p0_r9_05_mismatch")
    assert j_mis_after is not None and j_mis_after["status"] == "failed" and j_mis_after["output_asset_id"] is None

    # =========================================================================
    # 6. P1-R9-01: _normalize_vision_output & _sanitize_dub_plan MUST reject missing cuts & out-of-bounds narration steps!
    # =========================================================================
    probe4 = {"duration": 4.0, "width": 320, "height": 180, "fps": 24.0}
    with pytest.raises(ValueError):
        _normalize_vision_output(
            {"privacy_items": [], "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 4.0}]},
            source_asset_id="a1", probe=probe4, context="", voice="en-US-AriaNeural", locale="en-US", show_hud=True,
        )
    with pytest.raises(ValueError):
        _normalize_vision_output(
            {"privacy_items": [], "cuts": [], "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 9.0}]},
            source_asset_id="a1", probe=probe4, context="", voice="en-US-AriaNeural", locale="en-US", show_hud=True,
        )

    # =========================================================================
    # 7. P1-R9-03: Malformed JSON shapes (privacy_items: true, spec_json: "[]", dub_plan_json: "123") MUST NOT crash shared reads!
    # =========================================================================
    with app.state.db.transaction() as conn:
        app.state.repo.insert_job(
            {
                "id": "job_p1_r9_03_boolpriv", "project_id": dub_prj_id, "title": "BoolPriv", "operation": "screen_dub",
                "cinema_mode": None, "status": "failed", "steps": [], "spec": {"source_asset_id": ast_a["id"]},
                "shots": [], "dub_plan": {**plan_for_a, "privacy_items": True}, "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )
        app.state.repo.insert_job(
            {
                "id": "job_p1_r9_03_badjson", "project_id": prj_id, "title": "BadSpec", "operation": "new_film",
                "cinema_mode": "native_extend", "status": "failed", "steps": [], "spec": {}, "shots": [],
                "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )
        conn.execute("UPDATE jobs SET spec_json = '[]', dub_plan_json = '123' WHERE id = 'job_p1_r9_03_badjson'")
    assert client.get("/api/jobs").status_code == 200
    assert client.get("/api/assets?scope=all").status_code == 200
    assert client.get(f"/api/projects/{prj_id}/assets").status_code == 200

    # =========================================================================
    # 8. P1-R9-04 & P1-R9-06: Missing ref file on disk suppressed at projection & returns 409 (not 503!);
    #    concurrent /promote MUST NOT drop reference during running worker!
    # =========================================================================
    ref_png = _make_png(tmp_path / "r9_ref.png")
    c_ref_disk = client.post(
        f"/api/projects/{prj_id}/assets",
        files={"file": ("hero.png", ref_png.read_bytes(), "image/png")},
        data={"name": "DiskHero", "role": "character"},
    ).json()
    with app.state.db.transaction() as conn:
        app.state.repo.insert_job(
            {
                "id": "job_p1_r9_04_missing_disk", "project_id": prj_id, "title": "MissDisk", "operation": "new_film",
                "cinema_mode": "native_extend", "status": "failed", "error_code": "PROVIDER_RATE_LIMITED",
                "steps": [], "spec": {"settings": {**base_settings, "duration_sec": 4, "character_asset_id": c_ref_disk["id"]}, "blueprint": bp_1},
                "shots": [], "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )
    # Delete backing file on disk while DB row remains!
    c_row_disk = app.state.repo.get_asset_row(c_ref_disk["id"])
    assert c_row_disk is not None
    (app.state.config.data_dir / c_row_disk["rel_path"]).unlink()
    pub_disk = client.get("/api/jobs/job_p1_r9_04_missing_disk").json()
    assert pub_disk["resume_mode"] is None and pub_disk["can_resume"] is False
    r_disk_409 = client.post(
        "/api/jobs/job_p1_r9_04_missing_disk/resume",
        json={"request_id": str(uuid.uuid4()), "expected_state_revision": pub_disk["state_revision"], "expected_resume_mode": "generate_remaining"},
    )
    assert r_disk_409.status_code == 409  # MUST be 409 RESUME_NOT_ALLOWED, NEVER 503!

    # P1-R9-06: Direct runner call MUST abort with CHECKPOINT_INVALID (0 POSTs!) if a declared ref disappears before submit_video!
    gone_ref = tmp_path / "vanished_ref.png"
    spy_p106 = MagicMock()
    prov_p106 = MagicMock()
    prov_p106.submit_video = spy_p106
    with pytest.raises(CinemaExecutionError) as ei_vanish:
        execute_native_cinema_job(
            work_dir=tmp_path / "r9_vanish",
            settings={**base_settings, "duration_sec": 4},
            blueprint=bp_1,
            internal_state={"shots": []},
            video_provider=prov_p106,
            on_checkpoint=lambda st: None,
            ref_images=[("character", gone_ref)],
        )
    assert ei_vanish.value.error_code == "CHECKPOINT_INVALID"
    assert spy_p106.call_count == 0

    # =========================================================================
    # 9. P1-R9-05 & P1-R9-07 & P1-R9-01 (migration):
    #    - Unresolved legacy ref without stored fingerprint MUST still block recovery (0 POSTs!)
    #    - Legacy dub_plan missing cuts key MUST be rejected (-> reanalyze)
    #    - Multi-video-stream legacy dub source MUST NOT publish external output!
    # =========================================================================
    leg_r9 = tmp_path / "leg_r9"
    leg_r9.mkdir()
    kept_scene_png = _make_png(leg_r9 / "kept_scene.png", 10, 90, 180)
    leg_src_ok = leg_r9 / "src_ok.mp4"
    shutil.copy2(clip_ok, leg_src_ok)
    # Create a 2-video-stream source MP4 (stream 0 = clip_ok, stream 1 = clip_ok_b) and use stream 1 as output!
    multi_src = leg_r9 / "multi_stream_src.mp4"
    proc_ms = subprocess.run(
        ["ffmpeg", "-y", "-i", str(clip_ok), "-i", str(clip_ok_b), "-map", "0:v:0", "-map", "1:v:0", "-c:v", "copy", str(multi_src)],
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert proc_ms.returncode == 0, proc_ms.stderr
    remux_out = leg_r9 / "remux_second_track.mp4"
    shutil.copy2(clip_ok_b, remux_out)

    (leg_r9 / "jobs_index.json").write_text(
        json.dumps([
            # P1-R9-05: Missing character ref + present scene ref + NO stored fingerprint (shots=[])
            {
                "id": "leg_r9_miss_ref_nofp", "operation": "new_film", "status": "failed",
                "error_code": "PROVIDER_RATE_LIMITED", "duration": 4, "script": "S",
                "character_ref_file": str(leg_r9 / "gone_char.png"),
                "scene_ref_file": str(kept_scene_png),
                "shots": [],
            },
            # P1-R9-01 (migration): dub_plan omitting `cuts` key MUST be rejected!
            {
                "id": "leg_r9_dub_nocuts", "operation": "screen_dub", "status": "failed",
                "source_file": str(leg_src_ok),
                "dub_plan": {"privacy_items": [], "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 4.0}]},
            },
            # Control: same legacy source WITH explicit cuts: [], authentic source_sha256 & source_fps preserves dub_plan -> rerender_dub
            {
                "id": "leg_r9_dub_withcuts", "operation": "screen_dub", "status": "failed",
                "source_file": str(leg_src_ok),
                "dub_plan": {"source_sha256": file_sha256(leg_src_ok), "source_fps": 24.0, "privacy_items": [], "cuts": [], "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 4.0}]},
            },
            # P1-R9-07: Multi-video-stream source remuxed as output MUST NOT publish final_video/preview/cover!
            {
                "id": "leg_r9_dub_multistream", "operation": "screen_dub", "status": "done",
                "source_file": str(multi_src), "output_file": str(remux_out),
                "dub_plan": {"privacy_items": [], "cuts": [], "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 4.0}]},
            },
        ]),
        encoding="utf-8",
    )
    mig_r9_out = tmp_path / "mig_r9"
    migrate_legacy_data(leg_r9, mig_r9_out)
    app_m9 = create_app(AppConfig(data_dir=mig_r9_out), start_worker=False)

    # P1-R9-05 check
    j_mr = app_m9.state.repo.get_job_raw("leg_r9_miss_ref_nofp")
    assert j_mr is not None and project_job_public(j_mr)["resume_mode"] is None
    spy_mr = MagicMock()
    app_m9.state.video_provider.submit_video = spy_mr
    app_m9.state.repo.update_job_fields("leg_r9_miss_ref_nofp", {"status": "queued", "dispatch_id": str(uuid.uuid4()), "selected_resume_mode": "generate_remaining"})
    app_m9.state.worker.run_job("leg_r9_miss_ref_nofp")
    assert spy_mr.call_count == 0

    # P1-R9-01 migration check (missing cuts rejected -> reanalyze; explicit cuts preserved -> rerender_dub)
    j_nc = app_m9.state.repo.get_job_raw("leg_r9_dub_nocuts")
    assert j_nc is not None and j_nc["dub_plan"] is None and project_job_public(j_nc)["resume_mode"] == "reanalyze"
    j_wc = app_m9.state.repo.get_job_raw("leg_r9_dub_withcuts")
    assert j_wc is not None and j_wc["dub_plan"] is not None and project_job_public(j_wc)["resume_mode"] == "rerender_dub"

    # P1-R9-07 multi-stream dub source check (zero publication!)
    j_ms = app_m9.state.repo.get_job_raw("leg_r9_dub_multistream")
    assert j_ms is not None and j_ms["output_asset_id"] is None and j_ms["preview_asset_id"] is None and j_ms["status"] == "failed"
    assert app_m9.state.repo.get_project(j_ms["project_id"])["cover_asset_id"] is None


def test_codex_gate_r10_all_4_p0_and_4_p1_regressions(tmp_path: Path) -> None:
    """Strict TDD regressions covering ALL 4 P0 + 4 P1 findings from Codex Round 10 xhigh Gate."""
    import struct
    import uuid
    import zlib
    from unittest.mock import MagicMock

    from fastapi.testclient import TestClient

    from visionflow.api.app import create_app
    from visionflow.cinema.native_runner import CinemaExecutionError, execute_native_cinema_job
    from visionflow.config import AppConfig
    from visionflow.jobs.state_machine import project_job_public
    from visionflow.media.thumbnails import file_sha256
    from visionflow.migrate import migrate_legacy_data
    from visionflow.providers.video_api import VideoProviderError

    def _make_png(path: Path, r: int = 30, g: int = 120, b: int = 210) -> Path:
        def _chk(tag: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        rows = b"".join(b"\x00" + bytes([r, g, b]) * 4 for _ in range(4))
        png = (
            b"\x89PNG\r\n\x1a\n"
            + _chk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0))
            + _chk(b"IDAT", zlib.compress(rows))
            + _chk(b"IEND", b"")
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(png)
        return path

    clip_1 = tmp_path / "r10_clip1.mp4"
    clip_2 = tmp_path / "r10_clip2.mp4"
    _make_solid_or_box_mp4(clip_1, width=320, height=180, duration=4.0)
    _make_solid_or_box_mp4(clip_2, width=320, height=180, duration=4.0, box_spec="drawbox=x=10:y=10:w=50:h=50:color=green:t=fill")

    app = create_app(AppConfig(data_dir=tmp_path / "data_r10"), start_worker=False)
    client = TestClient(app)
    proj_c = app.state.repo.create_project(project_type="cinema", title="R10 Cinema")
    proj_d = app.state.repo.create_project(project_type="screen_dub", title="R10 Dub")
    proj_other = app.state.repo.create_project(project_type="screen_dub", title="R10 Other Dub")

    # =========================================================================
    # 1. P0-R10-01: Interrupted videoing job with stage_code=DOWNLOADING_VIDEO, stage_params={reel: 2}
    #    where reel 1 is committed and reel 2 lost its checkpoint (unsubmitted) MUST latch reconciliation
    #    on orphan convergence and allow 0 provider POSTs!
    # =========================================================================
    clip_r1_path = app.state.config.data_dir / "projects" / proj_c["id"] / "jobs" / "job_p0_r10_01" / "clip_01.mp4"
    clip_r1_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(clip_1, clip_r1_path)
    bp_2reel = {
        "title": "Two Reel",
        "synopsis": "S",
        "reels": [
            {"reel": 1, "duration_sec": 4, "subject": "A", "environment": "E", "action": "Act1", "camera": "C", "lighting": "L", "sound": "S", "dialogue": []},
            {"reel": 2, "duration_sec": 4, "subject": "A", "environment": "E", "action": "Act2", "camera": "C", "lighting": "L", "sound": "S", "dialogue": []},
        ],
    }
    with app.state.db.transaction() as conn:
        app.state.repo.insert_job(
            {
                "id": "job_p0_r10_01",
                "project_id": proj_c["id"],
                "title": "Lost Reel 2 Evidence",
                "operation": "new_film",
                "cinema_mode": "native_extend",
                "status": "videoing",
                "active_node": "video",
                "stage_code": "DOWNLOADING_VIDEO",
                "stage_params": {"reel": 2, "total_reels": 2},
                "dispatch_id": str(uuid.uuid4()),
                "target_duration": 8.0,
                "spec": {"settings": {"duration": 8, "aspect_ratio": "16:9", "cinema_mode": "native_extend"}, "approved_blueprint": bp_2reel},
                "shots": [
                    {
                        "reel": 1, "duration_sec": 4, "is_extend": False, "submission_phase": "committed",
                        "video_ok": True, "clip_file": str(clip_r1_path), "clip_digest": file_sha256(clip_r1_path),
                        "muse_task_id": "", "completed_task_id": "t_r1", "generation_fingerprint": "",
                    },
                    {
                        "reel": 2, "duration_sec": 4, "is_extend": True, "submission_phase": "unsubmitted",
                        "video_ok": False, "clip_file": "", "clip_digest": "",
                        "muse_task_id": "", "completed_task_id": "", "generation_fingerprint": "",
                    },
                ],
            },
            conn,
        )
    app.state.worker.converge_orphaned_jobs(startup=True)
    j1 = app.state.repo.get_job_raw("job_p0_r10_01")
    assert j1 is not None and j1["status"] == "failed"
    assert j1["spec"].get("reconciliation_required") is True
    assert project_job_public(j1)["resume_mode"] is None
    spy_p01 = MagicMock()
    app.state.video_provider.submit_video = spy_p01
    app.state.repo.update_job_fields("job_p0_r10_01", {"status": "queued", "dispatch_id": str(uuid.uuid4()), "selected_resume_mode": "generate_remaining"})
    app.state.worker.run_job("job_p0_r10_01")
    assert spy_p01.call_count == 0

    # =========================================================================
    # 2. P0-R10-02: 4-second film (empty shots) with recovered blueprint containing TWO 4-second reels (8s > 4s!)
    #    MUST fail budget consistency across projection, /resume, and worker dispatch (0 POSTs)!
    # =========================================================================
    with app.state.db.transaction() as conn:
        app.state.repo.insert_job(
            {
                "id": "job_p0_r10_02_overbudget",
                "project_id": proj_c["id"],
                "title": "Overbudget 4s Film",
                "operation": "new_film",
                "cinema_mode": "native_extend",
                "status": "failed",
                "error_code": "PROVIDER_RATE_LIMITED",
                "failed_stage": "video",
                "dispatch_id": str(uuid.uuid4()),
                "target_duration": 4.0,
                "spec": {"settings": {"duration": 4, "aspect_ratio": "16:9", "cinema_mode": "native_extend"}, "approved_blueprint": bp_2reel},
                "shots": [],
            },
            conn,
        )
    j2 = app.state.repo.get_job_raw("job_p0_r10_02_overbudget")
    assert j2 is not None and project_job_public(j2)["resume_mode"] is None
    res_r2 = client.post(
        "/api/jobs/job_p0_r10_02_overbudget/resume",
        json={"request_id": str(uuid.uuid4()), "expected_state_revision": j2["state_revision"], "expected_resume_mode": "generate_remaining"},
    )
    assert res_r2.status_code == 409
    spy_p02 = MagicMock()
    app.state.video_provider.submit_video = spy_p02
    app.state.repo.update_job_fields("job_p0_r10_02_overbudget", {"status": "queued", "dispatch_id": str(uuid.uuid4()), "selected_resume_mode": "generate_remaining"})
    app.state.worker.run_job("job_p0_r10_02_overbudget")
    assert spy_p02.call_count == 0
    j2_after = app.state.repo.get_job_raw("job_p0_r10_02_overbudget")
    assert j2_after is not None and j2_after["error_code"] == "NEEDS_RECONCILIATION"

    # Also verify sequel (`extend_film`) accounts separately for `extension_duration` (4s), NOT `target_duration` (16s)!
    with app.state.db.transaction() as conn:
        app.state.repo.insert_job(
            {
                "id": "job_p0_r10_02_sequel_over",
                "project_id": proj_c["id"],
                "title": "Overbudget 4s Sequel",
                "operation": "extend_film",
                "cinema_mode": "native_extend",
                "status": "failed",
                "error_code": "PROVIDER_RATE_LIMITED",
                "failed_stage": "video",
                "dispatch_id": str(uuid.uuid4()),
                "base_duration": 12.0,
                "extension_duration": 4.0,
                "target_duration": 16.0,
                "spec": {
                    "settings": {"duration_sec": 4, "aspect_ratio": "16:9", "cinema_mode": "native_extend"},
                    "parent_isolated_file": str(clip_r1_path),
                    "blueprint": bp_2reel,
                },
                "shots": [],
            },
            conn,
        )
    j2_seq = app.state.repo.get_job_raw("job_p0_r10_02_sequel_over")
    assert j2_seq is not None and project_job_public(j2_seq)["resume_mode"] is None
    app.state.repo.update_job_fields("job_p0_r10_02_sequel_over", {"status": "queued", "dispatch_id": str(uuid.uuid4()), "selected_resume_mode": "generate_remaining"})
    app.state.worker.run_job("job_p0_r10_02_sequel_over")
    assert spy_p02.call_count == 0
    assert app.state.repo.get_job_raw("job_p0_r10_02_sequel_over")["error_code"] == "NEEDS_RECONCILIATION"

    # =========================================================================
    # 3. P0-R10-04: Persisted screen_dub job with status=done, media_revision=1, output_asset_id pointing to raw source_video
    #    MUST NOT expose that source recording via media_url or preview_url!
    # =========================================================================
    src_rel = f"projects/{proj_d['id']}/source/src_raw_r10.mp4"
    src_disk = app.state.config.data_dir / src_rel
    src_disk.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(clip_1, src_disk)
    app.state.repo.create_asset(
        asset_id="ast_src_raw_r10", project_id=proj_d["id"], kind="source_video", role="media",
        name="raw.mp4", mime_type="video/mp4", rel_path=src_rel, sha256=file_sha256(src_disk),
        size_bytes=src_disk.stat().st_size, duration_sec=4.0,
    )
    with app.state.db.transaction() as conn:
        app.state.repo.insert_job(
            {
                "id": "job_p0_r10_04_raw_pub",
                "project_id": proj_d["id"],
                "title": "Unverified Raw Output",
                "operation": "screen_dub",
                "status": "done",
                "media_revision": 1,
                "output_asset_id": "ast_src_raw_r10",
                "dispatch_id": str(uuid.uuid4()),
                "spec": {"source_asset_id": "ast_src_raw_r10"},
            },
            conn,
        )
    r_raw_pub = client.get("/api/jobs/job_p0_r10_04_raw_pub")
    assert r_raw_pub.status_code == 200
    dto_raw = r_raw_pub.json()
    assert dto_raw["media_url"] is None and dto_raw["preview_url"] is None
    # Verify Database.initialize() ALSO quarantines invalid historical screen_dub output references on startup/upgrade!
    app.state.db.initialize()
    j_raw_after_init = app.state.repo.get_job_raw("job_p0_r10_04_raw_pub")
    assert j_raw_after_init is not None and j_raw_after_init["output_asset_id"] is None and j_raw_after_init["status"] == "failed"

    # =========================================================================
    # 4. P1-R10-01: update_job_fields() (used by worker SSE emissions) MUST apply identical provenance checks!
    # =========================================================================
    other_rel = f"projects/{proj_other['id']}/source/other_r10.mp4"
    other_disk = app.state.config.data_dir / other_rel
    other_disk.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(clip_2, other_disk)
    app.state.repo.create_asset(
        asset_id="ast_other_src_r10", project_id=proj_other["id"], kind="source_video", role="media",
        name="other.mp4", mime_type="video/mp4", rel_path=other_rel, sha256=file_sha256(other_disk),
        size_bytes=other_disk.stat().st_size, duration_sec=4.0,
    )
    cross_plan = {
        "source_asset_id": "ast_other_src_r10",
        "source_url": "/api/media/ast_other_src_r10",
        "source_duration_sec": 4.0, "source_width": 320, "source_height": 180, "source_fps": 24.0,
        "context": "", "voice": "zh-CN-XiaoxiaoNeural", "locale": "zh-CN", "show_hud": True,
        "privacy_items": [], "cuts": [],
        "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 4.0}],
    }
    with app.state.db.transaction() as conn:
        app.state.repo.insert_job(
            {
                "id": "job_p1_r10_01_sse",
                "project_id": proj_d["id"],
                "title": "SSE Provenance Check",
                "operation": "screen_dub",
                "status": "failed",
                "dispatch_id": str(uuid.uuid4()),
                "spec": {"source_asset_id": "ast_other_src_r10"},
                "dub_plan": cross_plan,
            },
            conn,
        )
    upd_row = app.state.repo.update_job_fields("job_p1_r10_01_sse", {"error_code": "PRIVACY_SCAN_FAILED"})
    assert upd_row is not None
    sse_dto = project_job_public(upd_row)
    assert sse_dto["dub_plan"] is None and sse_dto["resume_mode"] is None

    # =========================================================================
    # 5. P1-R10-02: steps_json = true AND PATCH /api/projects/{id} with default_settings_json = [] MUST NOT 500!
    # =========================================================================
    with app.state.db.transaction() as conn:
        conn.execute("UPDATE jobs SET steps_json = 'true' WHERE id = 'job_p1_r10_01_sse'")
        conn.execute("UPDATE projects SET default_settings_json = '[]' WHERE id = ?", (proj_c["id"],))
    assert client.get("/api/jobs/job_p1_r10_01_sse").status_code == 200
    r_patch = client.patch(f"/api/projects/{proj_c['id']}", json={"title": "Patched Safely"})
    assert r_patch.status_code == 200 and r_patch.json()["title"] == "Patched Safely"

    # =========================================================================
    # 6. P1-R10-04: Provider submit_video() MUST fail closed (0 HTTP POSTs) if ANY declared attachment vanishes right before POST!
    # =========================================================================
    from visionflow.providers.video_api import OpenAICompatVideoProvider
    real_provider = OpenAICompatVideoProvider(app.state.secrets)
    char_ref = _make_png(tmp_path / "r10_char.png", 200, 10, 10)
    scene_ref = _make_png(tmp_path / "r10_scene.png", 10, 200, 10)
    app.state.secrets.update({"video": {"api_base": "http://127.0.0.1:9999", "api_key": "k-test", "model": "muse-video-2.0"}})
    post_spy = MagicMock()
    import visionflow.providers.video_api as vapi_mod
    orig_post = vapi_mod.requests.post
    vapi_mod.requests.post = post_spy
    try:
        with pytest.raises(VideoProviderError) as ei_vp:
            real_provider.submit_video(
                prompt="Test @Image1 @Image2",
                seconds=4,
                size="1280x720",
                reference_images=[tmp_path / "vanished_char.png", scene_ref],
            )
        assert ei_vp.value.code == "CHECKPOINT_INVALID"
        assert post_spy.call_count == 0

        # Also simulate char_ref disappearing DURING on_checkpoint callback inside execute_native_cinema_job!
        def _unlink_during_cp(_st: dict[str, Any]) -> None:
            char_ref.unlink(missing_ok=True)
        bp_1reel = {"title": "One", "synopsis": "S", "reels": [bp_2reel["reels"][0]]}
        with pytest.raises(CinemaExecutionError) as ei_run:
            execute_native_cinema_job(
                work_dir=tmp_path / "work_r10_p104",
                settings={"duration": 4, "aspect_ratio": "16:9", "cinema_mode": "native_extend"},
                blueprint=bp_1reel,
                internal_state={"shots": []},
                video_provider=real_provider,
                on_checkpoint=_unlink_during_cp,
                ref_images=[("character", char_ref), ("scene", scene_ref)],
            )
        assert ei_run.value.error_code == "CHECKPOINT_INVALID"
        assert post_spy.call_count == 0
    finally:
        vapi_mod.requests.post = orig_post

    # =========================================================================
    # 7. P0-R10-03 & P1-R10-03 (migration):
    #    - Legacy dub job referencing source B with dub_plan declaring source A MUST quarantine dub_plan & output (0 publications)!
    #    - Legacy cinema job with non-string non-empty character_ref_file (e.g. ["char.png"]) + valid scene_ref_file
    #      MUST latch missing_declared_ref / reconciliation_required (0 POSTs, never promote scene to @Image1)!
    # =========================================================================
    leg_r10 = tmp_path / "leg_r10"
    leg_r10.mkdir()
    src_a = leg_r10 / "source_A.mp4"
    src_b = leg_r10 / "source_B.mp4"
    shutil.copy2(clip_1, src_a)
    shutil.copy2(clip_2, src_b)
    scene_leg = _make_png(leg_r10 / "scene_leg.png", 40, 80, 160)

    (leg_r10 / "jobs_index.json").write_text(
        json.dumps([
            # P0-R10-03a: source_file B with dub_plan.source_asset_id = "source_A"
            {
                "id": "leg_r10_dub_mismatch_id",
                "operation": "screen_dub",
                "status": "awaiting_review",
                "source_asset_id": "src_B_id",
                "source_file": str(src_b),
                "dub_plan": {
                    "source_asset_id": "src_A_id",
                    "privacy_items": [],
                    "cuts": [],
                    "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 4.0}],
                },
            },
            # P0-R10-03b: source_file B (no job source_asset_id) with dub_plan.source_file = source_A
            {
                "id": "leg_r10_dub_mismatch_file",
                "operation": "screen_dub",
                "status": "done",
                "source_file": str(src_b),
                "output_file": str(src_a),
                "dub_plan": {
                    "source_file": str(src_a),
                    "privacy_items": [],
                    "cuts": [],
                    "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 4.0}],
                },
            },
            # P1-R10-03: non-string non-empty character_ref_file + valid scene_ref_file
            {
                "id": "leg_r10_bad_ref_type",
                "operation": "new_film",
                "status": "failed",
                "error_code": "PROVIDER_RATE_LIMITED",
                "duration": 4,
                "script": "S",
                "character_ref_file": ["char_list.png"],
                "scene_ref_file": str(scene_leg),
                "shots": [],
            },
        ]),
        encoding="utf-8",
    )
    mig_r10_out = tmp_path / "mig_r10"
    migrate_legacy_data(leg_r10, mig_r10_out)
    app_m10 = create_app(AppConfig(data_dir=mig_r10_out), start_worker=False)

    jm_id = app_m10.state.repo.get_job_raw("leg_r10_dub_mismatch_id")
    assert jm_id is not None and jm_id["dub_plan"] is None and jm_id["status"] == "failed"
    assert project_job_public(jm_id)["resume_mode"] == "reanalyze"

    jm_file = app_m10.state.repo.get_job_raw("leg_r10_dub_mismatch_file")
    assert jm_file is not None and jm_file["dub_plan"] is None and jm_file["output_asset_id"] is None and jm_file["status"] == "failed"
    assert app_m10.state.repo.get_project(jm_file["project_id"])["cover_asset_id"] is None

    jm_ref = app_m10.state.repo.get_job_raw("leg_r10_bad_ref_type")
    assert jm_ref is not None and jm_ref["spec"].get("missing_declared_ref") is True
    assert project_job_public(jm_ref)["resume_mode"] is None
    spy_mref = MagicMock()
    app_m10.state.video_provider.submit_video = spy_mref
    app_m10.state.repo.update_job_fields("leg_r10_bad_ref_type", {"status": "queued", "dispatch_id": str(uuid.uuid4()), "selected_resume_mode": "generate_remaining"})
    app_m10.state.worker.run_job("leg_r10_bad_ref_type")
    assert spy_mref.call_count == 0


def test_codex_gate_r11_all_4_p0_and_2_p1_regressions(tmp_path: Path) -> None:
    """Strict TDD regressions covering ALL 4 P0 + 2 P1 findings from Codex Round 11 xhigh Gate."""
    import struct
    import uuid
    import zlib
    from unittest.mock import MagicMock

    from fastapi.testclient import TestClient

    from visionflow.api.app import create_app
    from visionflow.config import AppConfig
    from visionflow.jobs.state_machine import project_job_public
    from visionflow.media.thumbnails import file_sha256
    from visionflow.migrate import migrate_legacy_data

    def _make_png(path: Path, r: int = 80, g: int = 120, b: int = 220) -> Path:
        def _chk(tag: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        rows = b"".join(b"\x00" + bytes([r, g, b]) * 4 for _ in range(4))
        png = (
            b"\x89PNG\r\n\x1a\n"
            + _chk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0))
            + _chk(b"IDAT", zlib.compress(rows))
            + _chk(b"IEND", b"")
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(png)
        return path

    clip_4s = _make_solid_or_box_mp4(tmp_path / "r11_clip4s.mp4", width=320, height=180, duration=4.0)
    clip_8s = _make_solid_or_box_mp4(tmp_path / "r11_clip8s.mp4", width=320, height=180, duration=8.0)

    app = create_app(AppConfig(data_dir=tmp_path / "data_r11"), start_worker=False)
    client = TestClient(app)
    proj_c = app.state.repo.create_project(project_type="cinema", title="R11 Cinema")
    proj_d = app.state.repo.create_project(project_type="screen_dub", title="R11 Dub")

    # =========================================================================
    # 1. P0-R11-01: Post-generation stage codes PREPARING_AUDIO & VERIFYING_CLIPS
    #    with reel 1 committed and reel 2 unsubmitted (lost checkpoint) MUST latch reconciliation (0 POSTs)!
    # =========================================================================
    bp_2reel = {
        "title": "Two Reel",
        "synopsis": "S",
        "reels": [
            {"reel": 1, "duration_sec": 4, "subject": "A", "environment": "E", "action": "Act1", "camera": "C", "lighting": "L", "sound": "S", "dialogue": []},
            {"reel": 2, "duration_sec": 4, "subject": "A", "environment": "E", "action": "Act2", "camera": "C", "lighting": "L", "sound": "S", "dialogue": []},
        ],
    }
    for stage_code_val in ("PREPARING_AUDIO", "VERIFYING_CLIPS"):
        jid = f"job_p0_r11_01_{stage_code_val.lower()}"
        clip_path = app.state.config.data_dir / "projects" / proj_c["id"] / "jobs" / jid / "clip_01.mp4"
        clip_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(clip_4s, clip_path)
        with app.state.db.transaction() as conn:
            app.state.repo.insert_job(
                {
                    "id": jid,
                    "project_id": proj_c["id"],
                    "title": f"PostGen {stage_code_val}",
                    "operation": "new_film",
                    "cinema_mode": "native_extend",
                    "status": "videoing",
                    "active_node": "video",
                    "stage_code": stage_code_val,
                    "stage_params": {},
                    "dispatch_id": str(uuid.uuid4()),
                    "target_duration": 8.0,
                    "spec": {"settings": {"duration_sec": 8, "aspect_ratio": "16:9", "cinema_mode": "native_extend"}, "approved_blueprint": bp_2reel},
                    "shots": [
                        {
                            "reel": 1, "duration_sec": 4, "is_extend": False, "submission_phase": "committed",
                            "video_ok": True, "clip_file": str(clip_path), "clip_digest": file_sha256(clip_path),
                            "muse_task_id": "", "completed_task_id": "t_r1", "generation_fingerprint": "",
                        },
                        {
                            "reel": 2, "duration_sec": 4, "is_extend": True, "submission_phase": "unsubmitted",
                            "video_ok": False, "clip_file": "", "clip_digest": "",
                            "muse_task_id": "", "completed_task_id": "", "generation_fingerprint": "",
                        },
                    ],
                },
                conn,
            )
    app.state.worker.converge_orphaned_jobs(startup=True)
    spy_p01 = MagicMock()
    app.state.video_provider.submit_video = spy_p01
    for stage_code_val in ("PREPARING_AUDIO", "VERIFYING_CLIPS"):
        jid = f"job_p0_r11_01_{stage_code_val.lower()}"
        j = app.state.repo.get_job_raw(jid)
        assert j is not None and j["status"] == "failed"
        assert j["spec"].get("post_generation_billing_evidence") is True
        assert j["spec"].get("reconciliation_required") is True
        assert project_job_public(j)["resume_mode"] is None
        app.state.repo.update_job_fields(jid, {"status": "queued", "dispatch_id": str(uuid.uuid4()), "selected_resume_mode": "generate_remaining"})
        app.state.worker.run_job(jid)
    assert spy_p01.call_count == 0

    # =========================================================================
    # 2. P0-R11-04: Distinct asset IDs (`ast_src_col` vs `ast_fin_col`) pointing to SAME rel_path
    #    OR identical-content SHA-256 copy MUST be blocked in BOTH runtime projection AND Database.initialize()!
    # =========================================================================
    src_col_rel = f"projects/{proj_d['id']}/source/shared_raw.mp4"
    src_col_disk = app.state.config.data_dir / src_col_rel
    src_col_disk.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(clip_4s, src_col_disk)
    raw_sha = file_sha256(src_col_disk)

    copy_col_rel = f"projects/{proj_d['id']}/outputs/copied_raw.mp4"
    copy_col_disk = app.state.config.data_dir / copy_col_rel
    copy_col_disk.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(clip_4s, copy_col_disk)

    app.state.repo.create_asset(
        asset_id="ast_src_col", project_id=proj_d["id"], kind="source_video", role="media",
        name="shared_raw.mp4", mime_type="video/mp4", rel_path=src_col_rel, sha256=raw_sha,
        size_bytes=src_col_disk.stat().st_size, duration_sec=4.0,
    )
    app.state.repo.create_asset(
        asset_id="ast_fin_same_path", project_id=proj_d["id"], kind="final_video", role="media",
        name="final_alias.mp4", mime_type="video/mp4", rel_path=src_col_rel, sha256="different_stale_sha",
        size_bytes=src_col_disk.stat().st_size, duration_sec=4.0,
    )
    app.state.repo.create_asset(
        asset_id="ast_fin_same_bytes", project_id=proj_d["id"], kind="final_video", role="media",
        name="copied_raw.mp4", mime_type="video/mp4", rel_path=copy_col_rel, sha256=raw_sha,
        size_bytes=copy_col_disk.stat().st_size, duration_sec=4.0,
    )
    with app.state.db.transaction() as conn:
        app.state.repo.insert_job(
            {
                "id": "job_p0_r11_04_same_path", "project_id": proj_d["id"], "title": "SamePath",
                "operation": "screen_dub", "status": "done", "media_revision": 1,
                "output_asset_id": "ast_fin_same_path", "dispatch_id": str(uuid.uuid4()),
                "spec": {"source_asset_id": "ast_src_col"},
            },
            conn,
        )
        app.state.repo.insert_job(
            {
                "id": "job_p0_r11_04_same_bytes", "project_id": proj_d["id"], "title": "SameBytes",
                "operation": "screen_dub", "status": "done", "media_revision": 1,
                "output_asset_id": "ast_fin_same_bytes", "dispatch_id": str(uuid.uuid4()),
                "spec": {"source_asset_id": "ast_src_col"},
            },
            conn,
        )
    assert client.get("/api/jobs/job_p0_r11_04_same_path").json()["media_url"] is None
    assert client.get("/api/jobs/job_p0_r11_04_same_bytes").json()["media_url"] is None
    app.state.db.initialize()
    for jid_col in ("job_p0_r11_04_same_path", "job_p0_r11_04_same_bytes"):
        jc = app.state.repo.get_job_raw(jid_col)
        assert jc is not None and jc["output_asset_id"] is None and jc["status"] == "failed"

    # =========================================================================
    # 3. P1-R11-01 (backend): Malformed persisted storyboard JSON (`blueprint_json=true`,
    #    `reel_plan_json=[null]`, reel without `dialogue`) MUST normalize safely without missing `reels`/null items!
    # =========================================================================
    sb_ok = app.state.repo.create_storyboard(
        project_id=proj_c["id"],
        writer_used="template",
        is_fallback=True,
        writer_note=None,
        effective_aspect_ratio="16:9",
        reel_plan=[{"reel": 1, "duration_sec": 4, "mode": "generate"}],
        settings={"duration_sec": 4, "cinema_mode": "native_extend", "locale": "en-US"},
        blueprint={"title": "T", "synopsis": "S", "reels": [bp_2reel["reels"][0]]},
    )
    with app.state.db.transaction() as conn:
        conn.execute(
            "UPDATE storyboards SET blueprint_json = 'true', reel_plan_json = '[null]' WHERE id = ?",
            (sb_ok["id"],),
        )
    r_sb_bad = client.get(f"/api/storyboards/{sb_ok['id']}")
    assert r_sb_bad.status_code == 200
    sb_dto = r_sb_bad.json()
    assert isinstance(sb_dto["blueprint"], dict) and isinstance(sb_dto["blueprint"].get("reels"), list)
    assert sb_dto["reel_plan"] == []

    # =========================================================================
    # 4. P0-R11-02, P0-R11-03 & P1-R11-02 (migration + sequel inheritance):
    #    - P0-R11-02: Legacy failed film with nested `settings.duration_sec=4` (no top-level duration) MUST NOT inflate to 12s!
    #    - P0-R11-03: Legacy 4s dub_plan paired with replaced 8s recording under same filename MUST be quarantined (0 pubs)!
    #    - P1-R11-02: Done historical film with malformed character ref + valid scene ref MUST block blind sequel inheritance
    #                 until user explicitly replaces or clears `character_asset_id`!
    # =========================================================================
    leg_r11 = tmp_path / "leg_r11"
    leg_r11.mkdir()
    replaced_8s = leg_r11 / "rec_same_name.mp4"
    shutil.copy2(clip_8s, replaced_8s)
    pub_parent_4s = leg_r11 / "parent_done.mp4"
    shutil.copy2(clip_4s, pub_parent_4s)
    scene_png = _make_png(leg_r11 / "scene_ok.png", 20, 180, 90)
    char_new_png = _make_png(tmp_path / "char_new.png", 220, 40, 40)

    (leg_r11 / "jobs_index.json").write_text(
        json.dumps([
            # P0-R11-02a: nested settings.duration_sec=4 without top-level duration -> MUST preserve 4s budget!
            {
                "id": "leg_r11_nested_4s",
                "operation": "new_film",
                "status": "failed",
                "error_code": "PROVIDER_RATE_LIMITED",
                "settings": {"duration_sec": 4, "cinema_mode": "native_extend"},
                "script": "Short 4s film.",
                "shots": [],
            },
            # P0-R11-02b: failed film with NO duration anywhere (indeterminate budget) -> MUST require reconciliation!
            {
                "id": "leg_r11_indeterminate",
                "operation": "new_film",
                "status": "failed",
                "error_code": "PROVIDER_RATE_LIMITED",
                "script": "Unknown budget.",
                "shots": [],
            },
            # P0-R11-03: 4s privacy plan against 8s recording under same filename -> MUST quarantine plan & output!
            {
                "id": "leg_r11_dub_dur_mismatch",
                "operation": "screen_dub",
                "status": "awaiting_review",
                "source_file": str(replaced_8s),
                "dub_plan": {
                    "source_duration_sec": 4.0,
                    "source_width": 320,
                    "source_height": 180,
                    "privacy_items": [{"id": "p1", "action": "mosaic", "start_sec": 0.0, "end_sec": 4.0, "x": 0.1, "y": 0.1, "width": 0.2, "height": 0.2}],
                    "cuts": [],
                    "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 4.0}],
                },
            },
            # P1-R11-02: Done historical film with valid output + malformed character ref + valid scene ref
            {
                "id": "leg_r11_done_bad_char",
                "operation": "new_film",
                "status": "done",
                "title": "DoneWithBrokenChar",
                "duration": 4,
                "output_file": str(pub_parent_4s),
                "character_ref_file": ["malformed_char.png"],
                "scene_ref_file": str(scene_png),
            },
        ]),
        encoding="utf-8",
    )
    mig_r11_out = tmp_path / "mig_r11"
    migrate_legacy_data(leg_r11, mig_r11_out)
    app_m11 = create_app(AppConfig(data_dir=mig_r11_out), start_worker=False)
    cl_m11 = TestClient(app_m11)

    # Check P0-R11-02a: nested settings.duration_sec=4 preserved (NOT inflated to 12s!)
    j_n4 = app_m11.state.repo.get_job_raw("leg_r11_nested_4s")
    assert j_n4 is not None
    assert j_n4["spec"]["settings"]["duration_sec"] == 4
    assert j_n4["target_duration"] == 4.0
    assert sum(r["duration_sec"] for r in j_n4["spec"]["blueprint"]["reels"]) == 4

    # Check P0-R11-02b: indeterminate budget quarantined (resume_mode=None)
    j_ind = app_m11.state.repo.get_job_raw("leg_r11_indeterminate")
    assert j_ind is not None and j_ind["spec"].get("reconciliation_required") is True
    assert project_job_public(j_ind)["resume_mode"] is None

    # Check P0-R11-03: 4s plan vs 8s recording quarantined -> dub_plan=None, status=failed, resume_mode=reanalyze
    j_dm = app_m11.state.repo.get_job_raw("leg_r11_dub_dur_mismatch")
    assert j_dm is not None and j_dm["dub_plan"] is None and j_dm["status"] == "failed"
    assert project_job_public(j_dm)["resume_mode"] == "reanalyze"

    # Check P1-R11-02: Done historical film with missing_declared_ref blocks blind sequel inheritance,
    #                  and succeeds ONLY when user explicitly clears or replaces character_asset_id!
    j_bc = app_m11.state.repo.get_job_raw("leg_r11_done_bad_char")
    assert j_bc is not None and j_bc["status"] == "done" and j_bc["output_asset_id"] is not None
    assert project_job_public(j_bc)["can_extend"] is False
    # Blind sequel inheriting unresolved character ref -> MUST 409!
    r_seq_blind = cl_m11.post(
        "/api/jobs/leg_r11_done_bad_char/sequel",
        json={"request_id": str(uuid.uuid4()), "parent_revision": 1, "title": "BlindSeq", "script": "Go.", "extension_duration": 4},
    )
    assert r_seq_blind.status_code == 409
    # Explicitly clearing character_asset_id=None -> MUST succeed (202)!
    r_seq_clear = cl_m11.post(
        "/api/jobs/leg_r11_done_bad_char/sequel",
        json={"request_id": str(uuid.uuid4()), "parent_revision": 1, "title": "ClearedSeq", "script": "Go.", "extension_duration": 4, "character_asset_id": None},
    )
    assert r_seq_clear.status_code == 202
    # Explicitly replacing character_asset_id with a valid asset -> MUST succeed (202)!
    up_c = cl_m11.post(
        f"/api/projects/{j_bc['project_id']}/assets",
        files={"file": ("char_new.png", char_new_png.read_bytes(), "image/png")},
        data={"name": "NewHero", "role": "character"},
    ).json()
    r_seq_rep = cl_m11.post(
        "/api/jobs/leg_r11_done_bad_char/sequel",
        json={"request_id": str(uuid.uuid4()), "parent_revision": 1, "title": "ReplacedSeq", "script": "Go.", "extension_duration": 4, "character_asset_id": up_c["id"]},
    )
    assert r_seq_rep.status_code == 202


def test_codex_gate_r12_all_4_p0_and_4_p1_regressions(tmp_path: Path) -> None:
    """Strict TDD regressions covering ALL 4 P0 + 4 P1 findings from Codex Round 12 xhigh Gate."""
    import uuid
    from unittest.mock import MagicMock

    from fastapi.testclient import TestClient

    from visionflow.api.app import create_app
    from visionflow.cinema.prompt_compiler import compile_reel_prompt, compute_reel_fingerprint
    from visionflow.config import AppConfig
    from visionflow.db.database import Database
    from visionflow.jobs.state_machine import project_job_public
    from visionflow.media.thumbnails import extract_video_thumbnail, file_sha256
    from visionflow.migrate import migrate_legacy_data

    cfg = AppConfig(data_dir=tmp_path / "r12_app")
    app = create_app(cfg, start_worker=False)
    client = TestClient(app)

    clip_4s = _make_solid_or_box_mp4(tmp_path / "r12_clip_4s.mp4", width=320, height=180, duration=4.0)
    clip_8s = _make_solid_or_box_mp4(tmp_path / "r12_clip_8s.mp4", width=320, height=180, duration=8.0)

    # =========================================================================
    # 1. P0-R12-03: Existing SQLite screen_dub job with 4s reviewed plan against 8s source on disk
    #    MUST be rejected at review, render admission, direct worker execution, AND startup convergence
    #    and routed cleanly to PRIVACY_SCAN_FAILED -> reanalyze!
    # =========================================================================
    dub_prj = client.post("/api/projects", json={"type": "screen_dub", "title": "R12 Dub Duration Mismatch"}).json()
    src_rel = f"projects/{dub_prj['id']}/source/ast_r12_src8.mp4"
    src_abs = cfg.data_dir / src_rel
    src_abs.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(clip_8s, src_abs)
    with app.state.db.transaction() as conn:
        app.state.repo.create_asset(
            asset_id="ast_r12_src8", project_id=dub_prj["id"], kind="source_video", role="media",
            name="rec8.mp4", mime_type="video/mp4", rel_path=src_rel,
            sha256=file_sha256(src_abs), size_bytes=src_abs.stat().st_size,
            width=320, height=180, duration_sec=8.0, conn=conn,
        )
        mismatched_plan = {
            "source_asset_id": "ast_r12_src8",
            "source_url": "/api/media/ast_r12_src8",
            "source_duration_sec": 4.0,
            "source_width": 320,
            "source_height": 180,
            "source_fps": 24.0,
            "context": "Demo",
            "voice": "zh-CN-XiaoxiaoNeural",
            "locale": "zh-CN",
            "show_hud": True,
            "privacy_items": [
                {"id": "p1", "label": "Secret", "action": "mosaic", "start_sec": 0.0, "end_sec": 4.0, "x": 0.1, "y": 0.1, "width": 0.3, "height": 0.2},
            ],
            "cuts": [],
            "steps": [{"id": "s1", "title": "S1", "narration": "Narration", "start_sec": 0.0, "end_sec": 4.0}],
        }
        for jid_m in ("job_p0_r12_03_api", "job_p0_r12_03_worker", "job_p0_r12_03_startup"):
            app.state.repo.insert_job(
                {
                    "id": jid_m, "project_id": dub_prj["id"], "title": jid_m, "operation": "screen_dub",
                    "cinema_mode": None, "status": "awaiting_review", "active_node": "review",
                    "steps": [], "spec": {"source_asset_id": "ast_r12_src8", "dub_phase": "render"},
                    "shots": [], "dub_plan": mismatched_plan, "dispatch_id": str(uuid.uuid4()),
                },
                conn,
            )

    # PUT /dub-review MUST reject mismatched source metadata!
    r_rev = client.put(
        "/api/jobs/job_p0_r12_03_api/dub-review",
        json={
            "expected_state_revision": 1,
            "context": "Demo", "voice": "zh-CN-XiaoxiaoNeural", "locale": "zh-CN", "show_hud": True,
            "privacy_items": mismatched_plan["privacy_items"], "cuts": [], "steps": mismatched_plan["steps"],
        },
    )
    assert r_rev.status_code == 409

    # POST /dub-render MUST reject mismatched source duration AND route job to PRIVACY_SCAN_FAILED -> reanalyze!
    r_ren = client.post(
        "/api/jobs/job_p0_r12_03_api/dub-render",
        json={"request_id": str(uuid.uuid4()), "expected_state_revision": 1},
    )
    assert r_ren.status_code == 409
    j_api_after = client.get("/api/jobs/job_p0_r12_03_api").json()
    assert j_api_after["status"] == "failed" and j_api_after["error_code"] == "PRIVACY_SCAN_FAILED"
    assert j_api_after["resume_mode"] == "reanalyze"

    # Direct worker execution MUST refuse render with PRIVACY_SCAN_FAILED and 0 published output -> reanalyze!
    app.state.repo.update_job_fields("job_p0_r12_03_worker", {"status": "queued", "dispatch_id": str(uuid.uuid4())})
    app.state.worker.run_job("job_p0_r12_03_worker")
    j_wrk_after = client.get("/api/jobs/job_p0_r12_03_worker").json()
    assert j_wrk_after["status"] == "failed" and j_wrk_after["error_code"] == "PRIVACY_SCAN_FAILED"
    assert j_wrk_after["media_url"] is None and j_wrk_after["resume_mode"] == "reanalyze"

    # Startup convergence MUST quarantine awaiting_review job with mismatched source duration!
    app.state.worker.converge_orphaned_jobs(startup=True)
    j_st_after = client.get("/api/jobs/job_p0_r12_03_startup").json()
    assert j_st_after["status"] == "failed" and j_st_after["error_code"] == "PRIVACY_SCAN_FAILED"
    assert j_st_after["resume_mode"] == "reanalyze"

    # =========================================================================
    # 2. P0-R12-04: Distinct paths with identical raw bytes & stale differing DB sha256 MUST hide/reject
    #    project cover in _project_from_row(), patch_project(), AND Database.initialize()!
    # =========================================================================
    cov_prj = client.post("/api/projects", json={"type": "screen_dub", "title": "R12 Cover Collision"}).json()
    c_src_rel = f"projects/{cov_prj['id']}/source/ast_r12_csrc.mp4"
    c_out_rel = f"projects/{cov_prj['id']}/outputs/ast_r12_cout.mp4"
    c_thm_rel = f"projects/{cov_prj['id']}/thumbs/ast_r12_cthm.jpg"
    c_src_abs = cfg.data_dir / c_src_rel
    c_out_abs = cfg.data_dir / c_out_rel
    c_thm_abs = cfg.data_dir / c_thm_rel
    c_src_abs.parent.mkdir(parents=True, exist_ok=True)
    c_out_abs.parent.mkdir(parents=True, exist_ok=True)
    c_thm_abs.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(clip_4s, c_src_abs)
    shutil.copy2(clip_4s, c_out_abs)  # IDENTICAL bytes on disk at distinct rel_path!
    assert extract_video_thumbnail(c_out_abs, c_thm_abs)
    with app.state.db.transaction() as conn:
        app.state.repo.create_asset(
            asset_id="ast_r12_csrc", project_id=cov_prj["id"], kind="source_video", role="media",
            name="src.mp4", mime_type="video/mp4", rel_path=c_src_rel,
            sha256="stale_src_hash_aaa", size_bytes=c_src_abs.stat().st_size, conn=conn,
        )
        app.state.repo.create_asset(
            asset_id="ast_r12_cout", project_id=cov_prj["id"], kind="final_video", role="media",
            name="out.mp4", mime_type="video/mp4", rel_path=c_out_rel,
            sha256="stale_out_hash_bbb", size_bytes=c_out_abs.stat().st_size, conn=conn,
        )
        app.state.repo.create_asset(
            asset_id="ast_r12_cthm", project_id=cov_prj["id"], kind="thumbnail", role="media",
            name="thm.jpg", mime_type="image/jpeg", rel_path=c_thm_rel,
            sha256=file_sha256(c_thm_abs), size_bytes=c_thm_abs.stat().st_size,
            derived_from_asset_id="ast_r12_cout", conn=conn,
        )
        app.state.repo.insert_job(
            {
                "id": "job_p0_r12_04_cover", "project_id": cov_prj["id"], "title": "RawCover", "operation": "screen_dub",
                "cinema_mode": None, "status": "done", "media_revision": 1,
                "output_asset_id": "ast_r12_cout", "preview_asset_id": "ast_r12_cthm",
                "steps": [], "spec": {"source_asset_id": "ast_r12_csrc"}, "shots": [], "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )
        conn.execute("UPDATE projects SET cover_asset_id = 'ast_r12_cthm' WHERE id = ?", (cov_prj["id"],))

    # Project projection MUST NOT expose unredacted cover URL!
    p_cov = client.get(f"/api/projects/{cov_prj['id']}").json()
    assert p_cov["cover_url"] is None and p_cov["cover_asset_id"] is None
    # PATCH /api/projects/{id} MUST reject assigning that thumbnail as cover (422)!
    r_patch_cov = client.patch(f"/api/projects/{cov_prj['id']}", json={"cover_asset_id": "ast_r12_cthm"})
    assert r_patch_cov.status_code == 422
    # Database.initialize() MUST quarantine BOTH the completed job AND projects.cover_asset_id on startup!
    Database(cfg.db_path, data_dir=cfg.data_dir).initialize()
    j_cov = app.state.repo.get_job_raw("job_p0_r12_04_cover")
    assert j_cov is not None and j_cov["status"] == "failed" and j_cov["output_asset_id"] is None and j_cov["preview_asset_id"] is None
    with app.state.db.read() as conn:
        raw_cov_col = conn.execute("SELECT cover_asset_id FROM projects WHERE id = ?", (cov_prj["id"],)).fetchone()["cover_asset_id"]
    assert raw_cov_col is None

    # =========================================================================
    # 3. P1-R12-01 (backend): Persisted settings.duration_sec object + 10**400 dialogue timestamp
    #    MUST normalize safely without OverflowError or leaking non-numeric duration_sec!
    # =========================================================================
    cin_prj = client.post("/api/projects", json={"type": "cinema", "title": "R12 Malformed SB"}).json()
    sb_r12 = app.state.repo.create_storyboard(
        project_id=cin_prj["id"], writer_used="template", is_fallback=True, writer_note=None,
        effective_aspect_ratio="16:9",
        reel_plan=[{"reel": 1, "duration_sec": 4, "mode": "generate"}],
        settings={"duration_sec": 4, "cinema_mode": "native_extend", "locale": "en-US"},
        blueprint={"title": "T", "synopsis": "S", "reels": [{"reel": 1, "duration_sec": 4, "subject": "", "environment": "", "action": "Go", "camera": "", "lighting": "", "sound": "", "dialogue": []}]},
    )
    giant_bp = (
        '{"title":"Big","synopsis":"S","reels":[{"reel":1,"duration_sec":4,"subject":"","environment":"",'
        '"action":"Go","camera":"","lighting":"","sound":"","dialogue":[{"speaker":"A","text":"Hi","start_sec":'
        + ("9" * 400)
        + ',"end_sec":2}]}]}'
    )
    with app.state.db.transaction() as conn:
        conn.execute(
            "UPDATE storyboards SET settings_json = ?, blueprint_json = ? WHERE id = ?",
            ('{"duration_sec":{"bad":1},"cinema_mode":"native_extend","locale":"en-US"}', giant_bp, sb_r12["id"]),
        )
    r_sb_r12 = client.get(f"/api/storyboards/{sb_r12['id']}")
    assert r_sb_r12.status_code == 200
    sb_r12_dto = r_sb_r12.json()
    assert isinstance(sb_r12_dto["settings"].get("duration_sec"), int)
    assert isinstance(sb_r12_dto["blueprint"], dict) and isinstance(sb_r12_dto["blueprint"].get("reels"), list)

    # =========================================================================
    # 4. P0-R12-01, P0-R12-02, P1-R12-02, P1-R12-03 & P1-R12-04 (migration):
    # =========================================================================
    leg_r12 = tmp_path / "leg_r12"
    leg_r12.mkdir()
    parent_mp4 = leg_r12 / "parent_ok.mp4"
    shutil.copy2(clip_4s, parent_mp4)
    ap_clip = leg_r12 / "ap_clip1.mp4"
    shutil.copy2(clip_4s, ap_clip)

    # Build a committed shot whose generation_fingerprint was computed with from_approved_bp=True
    approved_bp_obj = {
        "title": "ApprovedFilm",
        "synopsis": "Quiet film",
        "reels": [
            {
                "reel": 1, "duration_sec": 4, "subject": "Hero", "environment": "Alley",
                "action": 'Hero walks and says "should be stripped when approved"',
                "camera": "Wide", "lighting": "Neon", "sound": "Rain", "dialogue": [],
            },
            {
                "reel": 2, "duration_sec": 4, "subject": "Hero", "environment": "Alley",
                "action": "Hero exits quietly",
                "camera": "Wide", "lighting": "Neon", "sound": "Rain", "dialogue": [],
            },
        ],
    }
    ap_settings = {"aspect_ratio": "16:9", "style_bible": "", "script": "Quiet film", "duration_sec": 8}
    ap_compiled_r1 = compile_reel_prompt(approved_bp_obj["reels"][0], ap_settings, is_extend=False, from_approved_bp=True)
    ap_fp_r1 = compute_reel_fingerprint(ap_compiled_r1, 4, "16:9", False, ref_image_sha256s=[], prev_clip_sha256="")

    (leg_r12 / "jobs_index.json").write_text(
        json.dumps([
            # P0-R12-01: Persisted spec.reconciliation_required & post_generation_billing_evidence MUST survive migration!
            {
                "id": "leg_r12_p0_01_recon",
                "operation": "new_film",
                "status": "failed",
                "error_code": "PROVIDER_RATE_LIMITED",
                "duration": 4,
                "script": "Paid reel already ran.",
                "shots": [],
                "spec": {"reconciliation_required": True, "post_generation_billing_evidence": True},
            },
            # P0-R12-02: Conflicting settings.duration_sec=12 vs spec.settings.duration_sec=4 MUST quarantine!
            {
                "id": "leg_r12_p0_02_conflict",
                "operation": "new_film",
                "status": "failed",
                "error_code": "PROVIDER_RATE_LIMITED",
                "shots": [],
                "settings": {"duration_sec": 12},
                "spec": {"settings": {"duration_sec": 4}},
            },
            # P1-R12-02a: Pre-existing spec.missing_declared_ref + missing_declared_ref_roles MUST survive migration!
            {
                "id": "leg_r12_p1_02a_spec_miss",
                "operation": "new_film",
                "status": "done",
                "title": "DoneSpecMiss",
                "duration": 4,
                "output_file": str(parent_mp4),
                "spec": {"missing_declared_ref": True, "missing_declared_ref_roles": ["character"]},
            },
            # P1-R12-02b: Flat spec.character_asset_id unresolved MUST survive migration & block blind sequel!
            {
                "id": "leg_r12_p1_02b_flat_ref",
                "operation": "new_film",
                "status": "done",
                "title": "DoneFlatRef",
                "duration": 4,
                "output_file": str(parent_mp4),
                "spec": {"character_asset_id": "missing_flat_char.png"},
            },
            # P1-R12-03: Empty-shot 45s legacy film without blueprint MUST preserve full 45s partition ([25, 20])!
            {
                "id": "leg_r12_p1_03_45s",
                "operation": "new_film",
                "status": "failed",
                "error_code": "PROVIDER_RATE_LIMITED",
                "duration": 45,
                "script": "45-second cinema narrative.",
                "shots": [],
            },
            # P1-R12-04: Migrated approved_blueprint MUST stay in spec['approved_blueprint'] (preserving approval & fingerprint)!
            {
                "id": "leg_r12_p1_04_approved_bp",
                "operation": "new_film",
                "status": "failed",
                "error_code": "PROVIDER_RATE_LIMITED",
                "failed_reel": 2,
                "duration": 8,
                "script": "Quiet film",
                "approved_blueprint": approved_bp_obj,
                "shots": [
                    {
                        "reel": 1, "duration_sec": 4, "submission_phase": "committed",
                        "completed_task_id": "tsk_ap1", "clip_file": str(ap_clip),
                        "clip_digest": file_sha256(ap_clip), "generation_fingerprint": ap_fp_r1, "video_ok": True,
                    },
                    {"reel": 2, "duration_sec": 4, "submission_phase": "unsubmitted"},
                ],
            },
        ]),
        encoding="utf-8",
    )
    mig_r12_out = tmp_path / "mig_r12"
    migrate_legacy_data(leg_r12, mig_r12_out)
    app_m12 = create_app(AppConfig(data_dir=mig_r12_out), start_worker=False)
    cl_m12 = TestClient(app_m12)

    # Verify P0-R12-01
    j_p01 = app_m12.state.repo.get_job_raw("leg_r12_p0_01_recon")
    assert j_p01 is not None
    assert j_p01["spec"].get("reconciliation_required") is True
    assert j_p01["spec"].get("post_generation_billing_evidence") is True
    assert project_job_public(j_p01)["resume_mode"] is None
    spy_r12 = MagicMock()
    app_m12.state.video_provider.submit_video = spy_r12
    assert cl_m12.post(
        "/api/jobs/leg_r12_p0_01_recon/resume",
        json={"request_id": str(uuid.uuid4()), "expected_state_revision": j_p01["state_revision"], "expected_resume_mode": "generate_remaining"},
    ).status_code == 409
    assert spy_r12.call_count == 0

    # Verify P0-R12-02
    j_p02 = app_m12.state.repo.get_job_raw("leg_r12_p0_02_conflict")
    assert j_p02 is not None
    assert j_p02["spec"].get("reconciliation_required") is True
    assert j_p02["spec"]["settings"]["duration_sec"] == 4
    assert project_job_public(j_p02)["resume_mode"] is None

    # Verify P1-R12-02a & b
    for jid_ref in ("leg_r12_p1_02a_spec_miss", "leg_r12_p1_02b_flat_ref"):
        jr = app_m12.state.repo.get_job_raw(jid_ref)
        assert jr is not None and jr["spec"].get("missing_declared_ref") is True
        assert project_job_public(jr)["can_extend"] is False
        assert cl_m12.post(
            f"/api/jobs/{jid_ref}/sequel",
            json={"request_id": str(uuid.uuid4()), "parent_revision": 1, "title": "Blind", "script": "Go.", "extension_duration": 4},
        ).status_code == 409

    # Verify P1-R12-03
    j_45 = app_m12.state.repo.get_job_raw("leg_r12_p1_03_45s")
    assert j_45 is not None
    bp_45 = j_45["spec"].get("blueprint") or {}
    assert [r["duration_sec"] for r in bp_45.get("reels") or []] == [25, 20]
    assert sum(r["duration_sec"] for r in bp_45.get("reels") or []) == 45
    assert [r["duration_sec"] for r in j_45["spec"].get("reel_plan") or []] == [25, 20]

    # Verify P1-R12-04
    j_ap = app_m12.state.repo.get_job_raw("leg_r12_p1_04_approved_bp")
    assert j_ap is not None
    assert isinstance(j_ap["spec"].get("approved_blueprint"), dict)
    assert j_ap["spec"].get("reconciliation_required") is not True
    assert project_job_public(j_ap)["resume_mode"] == "generate_remaining"


def test_codex_gate_r13_all_4_p0_and_3_p1_regressions(tmp_path: Path) -> None:
    """Strict TDD regressions covering ALL 4 P0 + 3 P1 findings from Codex Round 13 xhigh Gate."""
    import uuid
    from unittest.mock import MagicMock

    from fastapi.testclient import TestClient

    from visionflow.api.app import create_app
    from visionflow.config import AppConfig
    from visionflow.db.database import Database
    from visionflow.jobs.state_machine import project_job_public
    from visionflow.media.thumbnails import extract_video_thumbnail, file_sha256
    from visionflow.migrate import migrate_legacy_data

    cfg = AppConfig(data_dir=tmp_path / "r13_app")
    app = create_app(cfg, start_worker=False)
    client = TestClient(app)

    # Recording A (blue box, 4s 320x180 24fps) and Recording B (red box, 4s 320x180 24fps — IDENTICAL stream metadata, DIFFERENT content!)
    rec_a = _make_solid_or_box_mp4(tmp_path / "r13_rec_a.mp4", width=320, height=180, duration=4.0, box_spec="drawbox=x=10:y=10:w=120:h=80:color=blue@1.0:t=fill")
    rec_b = _make_solid_or_box_mp4(tmp_path / "r13_rec_b.mp4", width=320, height=180, duration=4.0, box_spec="drawbox=x=90:y=40:w=120:h=80:color=red@1.0:t=fill")

    # Remux of rec_a with different container metadata -> IDENTICAL video stream, DIFFERENT file SHA-256!
    rec_a_remux = tmp_path / "r13_rec_a_remux.mp4"
    proc_rmx = subprocess.run(
        ["ffmpeg", "-y", "-i", str(rec_a), "-c:v", "copy", "-c:a", "copy", "-metadata", "comment=remux-only-no-redaction", str(rec_a_remux)],
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert proc_rmx.returncode == 0, proc_rmx.stderr
    assert file_sha256(rec_a_remux) != file_sha256(rec_a)

    # =========================================================================
    # 1. P0-R13-02, P1-R13-01 & P1-R13-02:
    #    - Replace recording A on disk with recording B (identical duration/w/h/fps!)
    #    - PUT /dub-review alone MUST return 409 AND durably transition job to failed + PRIVACY_SCAN_FAILED -> reanalyze!
    #    - Missing source_fps in dub_plan MUST fail source-plan consistency & route to PRIVACY_SCAN_FAILED -> reanalyze!
    # =========================================================================
    dub_prj = client.post("/api/projects", json={"type": "screen_dub", "title": "R13 Digest Binding"}).json()
    src_rel = f"projects/{dub_prj['id']}/source/ast_r13_src.mp4"
    src_abs = cfg.data_dir / src_rel
    src_abs.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(rec_a, src_abs)
    sha_a = file_sha256(src_abs)

    with app.state.db.transaction() as conn:
        app.state.repo.create_asset(
            asset_id="ast_r13_src", project_id=dub_prj["id"], kind="source_video", role="media",
            name="rec_a.mp4", mime_type="video/mp4", rel_path=src_rel,
            sha256=sha_a, size_bytes=src_abs.stat().st_size,
            width=320, height=180, duration_sec=4.0, conn=conn,
        )
        plan_a = {
            "source_asset_id": "ast_r13_src",
            "source_url": "/api/media/ast_r13_src",
            "source_sha256": sha_a,
            "source_duration_sec": 4.0,
            "source_width": 320,
            "source_height": 180,
            "source_fps": 24.0,
            "context": "Demo",
            "voice": "zh-CN-XiaoxiaoNeural",
            "locale": "zh-CN",
            "show_hud": True,
            "privacy_items": [
                {"id": "p1", "label": "Secret", "action": "mosaic", "start_sec": 0.0, "end_sec": 4.0, "x": 0.1, "y": 0.1, "width": 0.3, "height": 0.2},
            ],
            "cuts": [],
            "steps": [{"id": "s1", "title": "S1", "narration": "Narration", "start_sec": 0.0, "end_sec": 4.0}],
        }
        plan_no_fps = {k: v for k, v in plan_a.items() if k != "source_fps"}
        for jid_d, dp_obj in (
            ("job_p0_r13_02_put", plan_a),
            ("job_p0_r13_02_render", plan_a),
            ("job_p0_r13_02_worker", plan_a),
            ("job_p1_r13_02_nofps", plan_no_fps),
        ):
            app.state.repo.insert_job(
                {
                    "id": jid_d, "project_id": dub_prj["id"], "title": jid_d, "operation": "screen_dub",
                    "cinema_mode": None, "status": "awaiting_review", "active_node": "review",
                    "steps": [], "spec": {"source_asset_id": "ast_r13_src", "dub_phase": "render"},
                    "shots": [], "dub_plan": dp_obj, "dispatch_id": str(uuid.uuid4()),
                },
                conn,
            )

    # P1-R13-02: Missing source_fps MUST fail PUT /dub-review with 409 AND quarantine immediately to reanalyze (no KeyError!)
    r_nofps = client.put(
        "/api/jobs/job_p1_r13_02_nofps/dub-review",
        json={
            "expected_state_revision": 1,
            "context": "Demo", "voice": "zh-CN-XiaoxiaoNeural", "locale": "zh-CN", "show_hud": True,
            "privacy_items": plan_a["privacy_items"], "cuts": [], "steps": plan_a["steps"],
        },
    )
    assert r_nofps.status_code == 409
    j_nofps = client.get("/api/jobs/job_p1_r13_02_nofps").json()
    assert j_nofps["status"] == "failed" and j_nofps["error_code"] == "PRIVACY_SCAN_FAILED"
    assert j_nofps["resume_mode"] == "reanalyze"

    # Now swap recording A on disk with recording B (IDENTICAL 4s 320x180 24fps metadata, DIFFERENT pixels & SHA-256!)
    shutil.copy2(rec_b, src_abs)
    # P0-R13-02 + P1-R13-01: PUT /dub-review alone MUST reject with 409 AND durably transition to failed + PRIVACY_SCAN_FAILED -> reanalyze!
    r_swap_put = client.put(
        "/api/jobs/job_p0_r13_02_put/dub-review",
        json={
            "expected_state_revision": 1,
            "context": "Demo", "voice": "zh-CN-XiaoxiaoNeural", "locale": "zh-CN", "show_hud": True,
            "privacy_items": plan_a["privacy_items"], "cuts": [], "steps": plan_a["steps"],
        },
    )
    assert r_swap_put.status_code == 409
    j_put_after = client.get("/api/jobs/job_p0_r13_02_put").json()
    assert j_put_after["status"] == "failed" and j_put_after["error_code"] == "PRIVACY_SCAN_FAILED"
    assert j_put_after["resume_mode"] == "reanalyze"

    # Even if DB assets.sha256 were also updated to rec_b's sha, plan_a.source_sha256 STILL mismatches rec_b!
    with app.state.db.transaction() as conn:
        conn.execute("UPDATE assets SET sha256 = ? WHERE id = 'ast_r13_src'", (file_sha256(src_abs),))
    assert client.post(
        "/api/jobs/job_p0_r13_02_render/dub-render",
        json={"request_id": str(uuid.uuid4()), "expected_state_revision": 1},
    ).status_code == 409
    j_ren_after = client.get("/api/jobs/job_p0_r13_02_render").json()
    assert j_ren_after["status"] == "failed" and j_ren_after["error_code"] == "PRIVACY_SCAN_FAILED"
    assert j_ren_after["resume_mode"] == "reanalyze"

    app.state.repo.update_job_fields("job_p0_r13_02_worker", {"status": "queued", "dispatch_id": str(uuid.uuid4())})
    app.state.worker.run_job("job_p0_r13_02_worker")
    j_wrk_after = client.get("/api/jobs/job_p0_r13_02_worker").json()
    assert j_wrk_after["status"] == "failed" and j_wrk_after["error_code"] == "PRIVACY_SCAN_FAILED"
    assert j_wrk_after["media_url"] is None and j_wrk_after["resume_mode"] == "reanalyze"

    # =========================================================================
    # 2. P0-R13-03: Container-only remux of unredacted source_video (different file SHA-256, identical video stream!)
    #    MUST be rejected by job projection, project cover projection, PATCH cover, AND Database.initialize()!
    # =========================================================================
    rmx_prj = client.post("/api/projects", json={"type": "screen_dub", "title": "R13 Remux"}).json()
    rmx_src_rel = f"projects/{rmx_prj['id']}/source/ast_r13_rmx_src.mp4"
    rmx_out_rel = f"projects/{rmx_prj['id']}/outputs/ast_r13_rmx_out.mp4"
    rmx_thm_rel = f"projects/{rmx_prj['id']}/thumbs/ast_r13_rmx_thm.jpg"
    rmx_src_abs = cfg.data_dir / rmx_src_rel
    rmx_out_abs = cfg.data_dir / rmx_out_rel
    rmx_thm_abs = cfg.data_dir / rmx_thm_rel
    rmx_src_abs.parent.mkdir(parents=True, exist_ok=True)
    rmx_out_abs.parent.mkdir(parents=True, exist_ok=True)
    rmx_thm_abs.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(rec_a, rmx_src_abs)
    shutil.copy2(rec_a_remux, rmx_out_abs)
    assert extract_video_thumbnail(rmx_out_abs, rmx_thm_abs)
    with app.state.db.transaction() as conn:
        app.state.repo.create_asset(
            asset_id="ast_r13_rmx_src", project_id=rmx_prj["id"], kind="source_video", role="media",
            name="src.mp4", mime_type="video/mp4", rel_path=rmx_src_rel,
            sha256=file_sha256(rmx_src_abs), size_bytes=rmx_src_abs.stat().st_size, conn=conn,
        )
        app.state.repo.create_asset(
            asset_id="ast_r13_rmx_out", project_id=rmx_prj["id"], kind="final_video", role="media",
            name="out.mp4", mime_type="video/mp4", rel_path=rmx_out_rel,
            sha256=file_sha256(rmx_out_abs), size_bytes=rmx_out_abs.stat().st_size, conn=conn,
        )
        app.state.repo.create_asset(
            asset_id="ast_r13_rmx_thm", project_id=rmx_prj["id"], kind="thumbnail", role="media",
            name="thm.jpg", mime_type="image/jpeg", rel_path=rmx_thm_rel,
            sha256=file_sha256(rmx_thm_abs), size_bytes=rmx_thm_abs.stat().st_size,
            derived_from_asset_id="ast_r13_rmx_out", conn=conn,
        )
        app.state.repo.insert_job(
            {
                "id": "job_p0_r13_03_remux", "project_id": rmx_prj["id"], "title": "RemuxOut", "operation": "screen_dub",
                "cinema_mode": None, "status": "done", "media_revision": 1,
                "output_asset_id": "ast_r13_rmx_out", "preview_asset_id": "ast_r13_rmx_thm",
                "steps": [], "spec": {"source_asset_id": "ast_r13_rmx_src"}, "shots": [],
                "dub_plan": {**plan_a, "source_asset_id": "ast_r13_rmx_src"}, "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )
        conn.execute("UPDATE projects SET cover_asset_id = 'ast_r13_rmx_thm' WHERE id = ?", (rmx_prj["id"],))

    j_rmx_pub = client.get("/api/jobs/job_p0_r13_03_remux").json()
    assert j_rmx_pub["media_url"] is None and j_rmx_pub["preview_url"] is None
    p_rmx_pub = client.get(f"/api/projects/{rmx_prj['id']}").json()
    assert p_rmx_pub["cover_url"] is None and p_rmx_pub["cover_asset_id"] is None
    assert client.patch(f"/api/projects/{rmx_prj['id']}", json={"cover_asset_id": "ast_r13_rmx_thm"}).status_code == 422
    Database(cfg.db_path, data_dir=cfg.data_dir).initialize()
    j_rmx_raw = app.state.repo.get_job_raw("job_p0_r13_03_remux")
    assert j_rmx_raw is not None and j_rmx_raw["status"] == "failed" and j_rmx_raw["output_asset_id"] is None

    # =========================================================================
    # 3. P0-R13-04: Valid redacted final_video whose published thumbnail JPEG on disk is replaced by a source-derived image
    #    (while preserving DB row) MUST hide preview & cover URLs AND return 422 on PATCH cover!
    # =========================================================================
    sub_prj = client.post("/api/projects", json={"type": "screen_dub", "title": "R13 Substituted Thumb"}).json()
    sub_src_rel = f"projects/{sub_prj['id']}/source/ast_r13_sub_src.mp4"
    sub_out_rel = f"projects/{sub_prj['id']}/outputs/ast_r13_sub_out.mp4"
    sub_thm_rel = f"projects/{sub_prj['id']}/thumbs/ast_r13_sub_thm.jpg"
    sub_src_abs = cfg.data_dir / sub_src_rel
    sub_out_abs = cfg.data_dir / sub_out_rel
    sub_thm_abs = cfg.data_dir / sub_thm_rel
    sub_src_abs.parent.mkdir(parents=True, exist_ok=True)
    sub_out_abs.parent.mkdir(parents=True, exist_ok=True)
    sub_thm_abs.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(rec_a, sub_src_abs)
    shutil.copy2(rec_b, sub_out_abs)  # Genuinely different redacted final video!
    assert extract_video_thumbnail(sub_out_abs, sub_thm_abs)
    orig_thm_sha = file_sha256(sub_thm_abs)
    with app.state.db.transaction() as conn:
        app.state.repo.create_asset(
            asset_id="ast_r13_sub_src", project_id=sub_prj["id"], kind="source_video", role="media",
            name="src.mp4", mime_type="video/mp4", rel_path=sub_src_rel,
            sha256=file_sha256(sub_src_abs), size_bytes=sub_src_abs.stat().st_size, conn=conn,
        )
        app.state.repo.create_asset(
            asset_id="ast_r13_sub_out", project_id=sub_prj["id"], kind="final_video", role="media",
            name="out.mp4", mime_type="video/mp4", rel_path=sub_out_rel,
            sha256=file_sha256(sub_out_abs), size_bytes=sub_out_abs.stat().st_size, conn=conn,
        )
        app.state.repo.create_asset(
            asset_id="ast_r13_sub_thm", project_id=sub_prj["id"], kind="thumbnail", role="media",
            name="thm.jpg", mime_type="image/jpeg", rel_path=sub_thm_rel,
            sha256=orig_thm_sha, size_bytes=sub_thm_abs.stat().st_size,
            derived_from_asset_id="ast_r13_sub_out", conn=conn,
        )
        app.state.repo.insert_job(
            {
                "id": "job_p0_r13_04_subthm", "project_id": sub_prj["id"], "title": "SubThumb", "operation": "screen_dub",
                "cinema_mode": None, "status": "done", "media_revision": 1,
                "output_asset_id": "ast_r13_sub_out", "preview_asset_id": "ast_r13_sub_thm",
                "steps": [], "spec": {"source_asset_id": "ast_r13_sub_src"}, "shots": [], "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )
        conn.execute("UPDATE projects SET cover_asset_id = 'ast_r13_sub_thm' WHERE id = ?", (sub_prj["id"],))

    # Control: before tampering, preview & cover ARE visible!
    assert client.get("/api/jobs/job_p0_r13_04_subthm").json()["preview_url"] == "/api/media/ast_r13_sub_thm"
    assert client.get(f"/api/projects/{sub_prj['id']}").json()["cover_url"] == "/api/media/ast_r13_sub_thm"

    # Now replace ONLY the thumbnail file on disk with a source-derived image while keeping the DB row!
    src_only_thm = tmp_path / "r13_unredacted_src_thumb.jpg"
    assert extract_video_thumbnail(sub_src_abs, src_only_thm)
    assert file_sha256(src_only_thm) != orig_thm_sha
    shutil.copy2(src_only_thm, sub_thm_abs)

    j_sub_pub = client.get("/api/jobs/job_p0_r13_04_subthm").json()
    assert j_sub_pub["preview_url"] is None
    p_sub_pub = client.get(f"/api/projects/{sub_prj['id']}").json()
    assert p_sub_pub["cover_url"] is None and p_sub_pub["cover_asset_id"] is None
    assert client.patch(f"/api/projects/{sub_prj['id']}", json={"cover_asset_id": "ast_r13_sub_thm"}).status_code == 422

    # Startup Database.initialize() MUST regenerate a fresh verified thumbnail from verified final_video while still rejecting the tampered asset!
    Database(cfg.db_path, data_dir=cfg.data_dir).initialize()
    assert client.patch(f"/api/projects/{sub_prj['id']}", json={"cover_asset_id": "ast_r13_sub_thm"}).status_code == 422
    j_sub_healed = client.get("/api/jobs/job_p0_r13_04_subthm").json()
    p_sub_healed = client.get(f"/api/projects/{sub_prj['id']}").json()
    assert j_sub_healed["preview_url"] is not None and j_sub_healed["preview_url"] != "/api/media/ast_r13_sub_thm"
    assert p_sub_healed["cover_url"] == j_sub_healed["preview_url"]
    healed_row = app.state.repo.get_asset_row(p_sub_healed["cover_asset_id"])
    assert healed_row is not None and healed_row["sha256"] != file_sha256(src_only_thm)

    # =========================================================================
    # 4. P0-R13-01 & P1-R13-03 (migration):
    #    - Sequel with extension_duration=12 vs spec.duration_sec=4 & spec.settings.extension_duration=4 -> quarantined, bounded 4s, 0 POSTs!
    #    - Empty-shot film with nested spec.settings.{duration_sec:45, script, cinema_mode:'storyboard_i2v'} -> preserves ALL three!
    # =========================================================================
    leg_r13 = tmp_path / "leg_r13"
    leg_r13.mkdir()
    p_done = leg_r13 / "parent_r13.mp4"
    shutil.copy2(rec_a, p_done)

    (leg_r13 / "jobs_index.json").write_text(
        json.dumps([
            {
                "id": "leg_r13_parent", "operation": "new_film", "status": "done",
                "title": "Parent", "duration": 4, "output_file": str(p_done),
            },
            # P0-R13-01: Conflicting sequel budget across extension_duration=12 vs spec.duration_sec=4 & spec.settings.extension_duration=4!
            {
                "id": "leg_r13_p0_01_seq",
                "operation": "extend_film",
                "parent_job_id": "leg_r13_parent",
                "status": "failed",
                "error_code": "PROVIDER_RATE_LIMITED",
                "extension_duration": 12,
                "shots": [],
                "spec": {
                    "duration_sec": 4,
                    "settings": {"extension_duration": 4},
                },
            },
            # P1-R13-03: Nested spec.settings.{duration_sec: 45, script, cinema_mode: storyboard_i2v}
            {
                "id": "leg_r13_p1_03_nested_creative",
                "title": "Crossing",
                "status": "failed",
                "error_code": "PROVIDER_RATE_LIMITED",
                "shots": [],
                "spec": {
                    "settings": {
                        "duration_sec": 45,
                        "script": "Follow the train through the mountains.",
                        "cinema_mode": "storyboard_i2v",
                    }
                },
            },
        ]),
        encoding="utf-8",
    )
    mig_r13_out = tmp_path / "mig_r13"
    migrate_legacy_data(leg_r13, mig_r13_out)
    app_m13 = create_app(AppConfig(data_dir=mig_r13_out), start_worker=False)
    cl_m13 = TestClient(app_m13)

    # Verify P0-R13-01
    j_seq = app_m13.state.repo.get_job_raw("leg_r13_p0_01_seq")
    assert j_seq is not None
    assert j_seq["spec"].get("reconciliation_required") is True
    assert j_seq["extension_duration"] == 4.0
    assert j_seq["spec"]["settings"]["duration_sec"] == 4
    assert project_job_public(j_seq)["resume_mode"] is None
    spy_r13 = MagicMock()
    app_m13.state.video_provider.submit_video = spy_r13
    assert cl_m13.post(
        "/api/jobs/leg_r13_p0_01_seq/resume",
        json={"request_id": str(uuid.uuid4()), "expected_state_revision": j_seq["state_revision"], "expected_resume_mode": "generate_remaining"},
    ).status_code == 409
    assert spy_r13.call_count == 0

    # Verify P1-R13-03
    j_cr = app_m13.state.repo.get_job_raw("leg_r13_p1_03_nested_creative")
    assert j_cr is not None
    assert j_cr["cinema_mode"] == "storyboard_i2v"
    assert j_cr["spec"]["settings"]["cinema_mode"] == "storyboard_i2v"
    assert j_cr["spec"]["settings"]["script"] == "Follow the train through the mountains."
    bp_cr = j_cr["spec"]["blueprint"]
    assert [r["duration_sec"] for r in bp_cr["reels"]] == [25, 20]
    assert bp_cr["reels"][0]["action"] == "Follow the train through the mountains."
    assert [r["mode"] for r in j_cr["spec"]["reel_plan"]] == ["generate", "generate"]


def test_codex_gate_r14_all_5_p0_and_3_backend_p1_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Strict TDD regressions covering ALL 5 P0 + 3 backend P1 findings from Codex Round 14 xhigh Gate."""
    import uuid
    from unittest.mock import MagicMock

    from fastapi.testclient import TestClient

    from visionflow.api.app import create_app
    from visionflow.config import AppConfig
    from visionflow.db.database import Database
    from visionflow.jobs.state_machine import project_job_public
    from visionflow.media.thumbnails import extract_video_thumbnail, file_sha256
    from visionflow.migrate import migrate_legacy_data

    cfg = AppConfig(data_dir=tmp_path / "r14_app")
    app = create_app(cfg, start_worker=False)
    client = TestClient(app)

    rec_a = _make_solid_or_box_mp4(tmp_path / "r14_rec_a.mp4", width=320, height=180, duration=4.0, box_spec="drawbox=x=10:y=10:w=120:h=80:color=blue@1.0:t=fill")
    rec_b = _make_solid_or_box_mp4(tmp_path / "r14_rec_b.mp4", width=320, height=180, duration=4.0, box_spec="drawbox=x=90:y=40:w=120:h=80:color=red@1.0:t=fill")
    rec_a_remux = tmp_path / "r14_rec_a_remux.mp4"
    proc_rmx = subprocess.run(
        ["ffmpeg", "-y", "-i", str(rec_a), "-c:v", "copy", "-c:a", "copy", "-metadata", "comment=remux-r14", str(rec_a_remux)],
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert proc_rmx.returncode == 0, proc_rmx.stderr

    # =========================================================================
    # 1. P0-R14-01:
    #    (a) Runtime persisted sequel with base_duration=4, target_duration=8, extension_duration=12,
    #        spec.settings.duration_sec=12, blueprint=12s -> MUST quarantine (resume_mode=None, 409, 0 submits)!
    #    (b) Migration sequel with target_duration=8, no explicit extension aliases, reel_plan=12s ->
    #        MUST quarantine AND NOT overwrite target_duration with 12!
    # =========================================================================
    cin_prj = client.post("/api/projects", json={"type": "cinema", "title": "R14 Sequel Budget"}).json()
    iso_parent = cfg.projects_dir / cin_prj["id"] / "jobs" / "job_p0_r14_01_seq" / "parent_isolated.mp4"
    iso_parent.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(rec_a, iso_parent)
    with app.state.db.transaction() as conn:
        app.state.repo.insert_job(
            {
                "id": "job_p0_r14_01_seq",
                "project_id": cin_prj["id"],
                "title": "Overbudget Sequel",
                "operation": "extend_film",
                "cinema_mode": "native_extend",
                "status": "failed",
                "error_code": "PROVIDER_RATE_LIMITED",
                "base_duration": 4.0,
                "extension_duration": 12.0,
                "target_duration": 8.0,
                "steps": [],
                "shots": [],
                "spec": {
                    "parent_isolated_file": str(iso_parent),
                    "settings": {"title": "Overbudget Sequel", "script": "Extend.", "duration_sec": 12, "aspect_ratio": "16:9", "cinema_mode": "native_extend"},
                    "blueprint": {
                        "title": "Overbudget Sequel",
                        "synopsis": "Extend.",
                        "reels": [
                            {"reel": 1, "duration_sec": 12, "subject": "S", "environment": "E", "action": "A", "camera": "C", "lighting": "L", "sound": "S", "dialogue": []},
                        ],
                    },
                },
                "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )
    j_seq_pub = client.get("/api/jobs/job_p0_r14_01_seq").json()
    assert j_seq_pub["resume_mode"] is None and j_seq_pub["can_resume"] is False
    spy_r14_seq = MagicMock()
    app.state.video_provider.submit_video = spy_r14_seq
    assert client.post(
        "/api/jobs/job_p0_r14_01_seq/resume",
        json={"request_id": str(uuid.uuid4()), "expected_state_revision": j_seq_pub["state_revision"], "expected_resume_mode": "generate_remaining"},
    ).status_code == 409
    app.state.repo.update_job_fields("job_p0_r14_01_seq", {"status": "queued", "dispatch_id": str(uuid.uuid4()), "selected_resume_mode": "generate_remaining"})
    app.state.worker.run_job("job_p0_r14_01_seq")
    assert spy_r14_seq.call_count == 0

    # =========================================================================
    # 2. P0-R14-03:
    #    (a) Reanalysis after recording A is replaced on disk by B MUST fail BEFORE sending to vision provider!
    #    (b) Render MUST execute against an immutable dispatch-local snapshot (mid-render disk swap isolated)!
    # =========================================================================
    dub_prj = client.post("/api/projects", json={"type": "screen_dub", "title": "R14 Snapshot"}).json()
    s_rel = f"projects/{dub_prj['id']}/source/ast_r14_src.mp4"
    s_abs = cfg.data_dir / s_rel
    s_abs.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(rec_a, s_abs)
    sha_a = file_sha256(s_abs)
    with app.state.db.transaction() as conn:
        app.state.repo.create_asset(
            asset_id="ast_r14_src", project_id=dub_prj["id"], kind="source_video", role="media",
            name="rec_a.mp4", mime_type="video/mp4", rel_path=s_rel,
            sha256=sha_a, size_bytes=s_abs.stat().st_size, width=320, height=180, duration_sec=4.0, conn=conn,
        )
        app.state.repo.insert_job(
            {
                "id": "job_p0_r14_03_reanalyze", "project_id": dub_prj["id"], "title": "ReanalyzeSwap", "operation": "screen_dub",
                "cinema_mode": None, "status": "queued", "active_node": "analyze",
                "steps": [], "spec": {"source_asset_id": "ast_r14_src", "dub_phase": "analyze"},
                "shots": [], "dub_plan": None, "selected_resume_mode": "reanalyze", "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )
    # Swap recording A with B on disk while assets.sha256 still records A -> vision provider MUST NOT be called!
    shutil.copy2(rec_b, s_abs)
    spy_gem = MagicMock(return_value=({"privacy_items": [], "cuts": [], "steps": [{"id": "s1", "title": "T", "narration": "N", "start_sec": 0.0, "end_sec": 4.0}]}, "gemini"))
    monkeypatch.setattr(app.state.gemini, "analyze_video_json", spy_gem)
    app.state.worker.run_job("job_p0_r14_03_reanalyze")
    assert spy_gem.call_count == 0
    j_re_after = client.get("/api/jobs/job_p0_r14_03_reanalyze").json()
    assert j_re_after["status"] == "failed" and j_re_after["error_code"] == "PRIVACY_SCAN_FAILED"
    assert j_re_after["dub_plan"] is None
    monkeypatch.undo()

    # Restore recording A on disk, then test mid-render TOCTOU swap (swap A->B during TTS synthesis!)
    shutil.copy2(rec_a, s_abs)
    valid_plan_a = {
        "source_asset_id": "ast_r14_src", "source_url": "/api/media/ast_r14_src", "source_sha256": sha_a,
        "source_duration_sec": 4.0, "source_width": 320, "source_height": 180, "source_fps": 24.0,
        "context": "Demo", "voice": "zh-CN-XiaoxiaoNeural", "locale": "zh-CN", "show_hud": False,
        "privacy_items": [{"id": "p1", "label": "Box", "action": "mosaic", "start_sec": 0.0, "end_sec": 4.0, "x": 0.0, "y": 0.0, "width": 0.5, "height": 0.5}],
        "cuts": [], "steps": [{"id": "s1", "title": "S1", "narration": "Hello", "start_sec": 0.0, "end_sec": 3.0}],
    }
    with app.state.db.transaction() as conn:
        app.state.repo.insert_job(
            {
                "id": "job_p0_r14_03_toctou", "project_id": dub_prj["id"], "title": "ToctouRender", "operation": "screen_dub",
                "cinema_mode": None, "status": "queued", "active_node": "audio",
                "steps": [], "spec": {"source_asset_id": "ast_r14_src", "dub_phase": "render"},
                "shots": [], "dub_plan": valid_plan_a, "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )
    captured_render_src: list[Path] = []
    from visionflow.jobs import worker as worker_mod
    real_render_dub = worker_mod.render_screen_dub
    def _spy_render_dub(src_p: Path, *args: Any, **kwargs: Any) -> dict[str, Any]:
        captured_render_src.append(Path(src_p))
        # Swap the mutable original asset path mid-render!
        shutil.copy2(rec_b, s_abs)
        return real_render_dub(src_p, *args, **kwargs)
    def _fake_tts_synth(text: str, voice: str, out_mp3: Path) -> Path:
        out_mp3.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "1.0", "-c:a", "libmp3lame", str(out_mp3)],
            capture_output=True, check=True, timeout=30,
        )
        return out_mp3
    monkeypatch.setattr(worker_mod, "render_screen_dub", _spy_render_dub)
    monkeypatch.setattr(app.state.tts_provider, "synthesize", _fake_tts_synth)
    app.state.worker.run_job("job_p0_r14_03_toctou")
    monkeypatch.undo()
    # Renderer MUST have received an immutable dispatch-local snapshot (NOT mutable s_abs),
    # AND because original source drifted before commit, publication rejects or snapshot hash stayed sha_a!
    assert len(captured_render_src) == 1
    assert captured_render_src[0].resolve() != s_abs.resolve()
    assert file_sha256(captured_render_src[0]) == sha_a
    j_toc_after = client.get("/api/jobs/job_p0_r14_03_toctou").json()
    assert j_toc_after["status"] == "failed" and j_toc_after["error_code"] == "PRIVACY_SCAN_FAILED"
    assert j_toc_after["media_url"] is None and j_toc_after["media_revision"] == 0

    # =========================================================================
    # 3. P0-R14-04 & P0-R14-05:
    #    - Unredacted remux of A AFTER source A is replaced by B on disk MUST STILL fail verification!
    #    - Direct GET /api/media/{id} (200 & Range 206), /api/projects/{id}/assets, /api/assets?scope=all,
    #      AND SSE snapshot MUST withhold quarantined thumbnails & remuxes while preserving source_video!
    # =========================================================================
    rmx_prj = client.post("/api/projects", json={"type": "screen_dub", "title": "R14 Source Swap Remux"}).json()
    r_src_rel = f"projects/{rmx_prj['id']}/source/ast_r14_rmx_src.mp4"
    r_out_rel = f"projects/{rmx_prj['id']}/outputs/ast_r14_rmx_out.mp4"
    r_thm_rel = f"projects/{rmx_prj['id']}/thumbs/ast_r14_rmx_thm.jpg"
    r_src_abs, r_out_abs, r_thm_abs = cfg.data_dir / r_src_rel, cfg.data_dir / r_out_rel, cfg.data_dir / r_thm_rel
    for p in (r_src_abs, r_out_abs, r_thm_abs):
        p.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(rec_a, r_src_abs)
    orig_src_a_sha = file_sha256(r_src_abs)
    shutil.copy2(rec_a_remux, r_out_abs)
    assert extract_video_thumbnail(r_out_abs, r_thm_abs)
    with app.state.db.transaction() as conn:
        app.state.repo.create_asset(
            asset_id="ast_r14_rmx_src", project_id=rmx_prj["id"], kind="source_video", role="media",
            name="src.mp4", mime_type="video/mp4", rel_path=r_src_rel,
            sha256=orig_src_a_sha, size_bytes=r_src_abs.stat().st_size, conn=conn,
        )
        app.state.repo.create_asset(
            asset_id="ast_r14_rmx_out", project_id=rmx_prj["id"], kind="final_video", role="media",
            name="out.mp4", mime_type="video/mp4", rel_path=r_out_rel,
            sha256=file_sha256(r_out_abs), size_bytes=r_out_abs.stat().st_size, conn=conn,
        )
        app.state.repo.create_asset(
            asset_id="ast_r14_rmx_thm", project_id=rmx_prj["id"], kind="thumbnail", role="media",
            name="thm.jpg", mime_type="image/jpeg", rel_path=r_thm_rel,
            sha256=file_sha256(r_thm_abs), size_bytes=r_thm_abs.stat().st_size,
            derived_from_asset_id="ast_r14_rmx_out", conn=conn,
        )
        app.state.repo.insert_job(
            {
                "id": "job_p0_r14_04_remux", "project_id": rmx_prj["id"], "title": "RemuxSwap", "operation": "screen_dub",
                "cinema_mode": None, "status": "done", "media_revision": 1,
                "output_asset_id": "ast_r14_rmx_out", "preview_asset_id": "ast_r14_rmx_thm",
                "steps": [], "spec": {"source_asset_id": "ast_r14_rmx_src"}, "shots": [], "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )
        conn.execute("UPDATE projects SET cover_asset_id = 'ast_r14_rmx_thm' WHERE id = ?", (rmx_prj["id"],))

    # P0-R14-04: Replace original source A on disk with recording B!
    shutil.copy2(rec_b, r_src_abs)
    j_rmx14 = client.get("/api/jobs/job_p0_r14_04_remux").json()
    assert j_rmx14["media_url"] is None and j_rmx14["preview_url"] is None
    assert client.get(f"/api/projects/{rmx_prj['id']}").json()["cover_url"] is None
    assert client.patch(f"/api/projects/{rmx_prj['id']}", json={"cover_asset_id": "ast_r14_rmx_thm"}).status_code == 422

    # P0-R14-05: Direct media download (200 & Range 206) MUST block quarantined remux & thumbnail, while allowing source_video!
    assert client.get("/api/media/ast_r14_rmx_out").status_code in (404, 409)
    assert client.get("/api/media/ast_r14_rmx_out", headers={"Range": "bytes=0-15"}).status_code in (404, 409)
    assert client.get("/api/media/ast_r14_rmx_thm").status_code in (404, 409)
    assert client.get("/api/media/ast_r14_rmx_thm", headers={"Range": "bytes=0-15"}).status_code in (404, 409)
    assert client.get("/api/media/ast_r14_rmx_src").status_code == 200
    assert client.get("/api/media/ast_r14_rmx_src", headers={"Range": "bytes=0-15"}).status_code == 206
    prj_asset_ids = {a["id"] for a in client.get(f"/api/projects/{rmx_prj['id']}/assets").json()["items"]}
    assert "ast_r14_rmx_out" not in prj_asset_ids and "ast_r14_rmx_thm" not in prj_asset_ids
    assert "ast_r14_rmx_src" in prj_asset_ids
    all_asset_ids = {a["id"] for a in client.get("/api/assets?scope=all").json()["items"]}
    assert "ast_r14_rmx_out" not in all_asset_ids and "ast_r14_rmx_thm" not in all_asset_ids
    # Also verify SSE snapshot omits quarantined derivatives while keeping source_video!
    with client.stream("GET", "/api/events") as sse_resp:
        assert sse_resp.status_code == 200
        snap_payload: dict[str, Any] | None = None
        for line in sse_resp.iter_lines():
            if line.startswith("data:"):
                snap_payload = json.loads(line[len("data:"):].strip())
                break
        assert snap_payload is not None
        sse_asset_ids = {a["id"] for a in snap_payload["assets"]}
        assert "ast_r14_rmx_out" not in sse_asset_ids and "ast_r14_rmx_thm" not in sse_asset_ids
        assert "ast_r14_rmx_src" in sse_asset_ids

    # =========================================================================
    # 4. P1-R14-03: Transient video_stream_hashes failure/timeout MUST withhold playback fail-closed
    #    WITHOUT permanently detaching valid done release rows during Database.initialize()!
    # =========================================================================
    ok_prj = client.post("/api/projects", json={"type": "screen_dub", "title": "R14 Transient Timeout"}).json()
    o_src_rel = f"projects/{ok_prj['id']}/source/ast_r14_ok_src.mp4"
    o_out_rel = f"projects/{ok_prj['id']}/outputs/ast_r14_ok_out.mp4"
    o_thm_rel = f"projects/{ok_prj['id']}/thumbs/ast_r14_ok_thm.jpg"
    o_src_abs, o_out_abs, o_thm_abs = cfg.data_dir / o_src_rel, cfg.data_dir / o_out_rel, cfg.data_dir / o_thm_rel
    for p in (o_src_abs, o_out_abs, o_thm_abs):
        p.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(rec_a, o_src_abs)
    shutil.copy2(rec_b, o_out_abs)
    assert extract_video_thumbnail(o_out_abs, o_thm_abs)
    with app.state.db.transaction() as conn:
        app.state.repo.create_asset(
            asset_id="ast_r14_ok_src", project_id=ok_prj["id"], kind="source_video", role="media",
            name="src.mp4", mime_type="video/mp4", rel_path=o_src_rel,
            sha256=file_sha256(o_src_abs), size_bytes=o_src_abs.stat().st_size, conn=conn,
        )
        app.state.repo.create_asset(
            asset_id="ast_r14_ok_out", project_id=ok_prj["id"], kind="final_video", role="media",
            name="out.mp4", mime_type="video/mp4", rel_path=o_out_rel,
            sha256=file_sha256(o_out_abs), size_bytes=o_out_abs.stat().st_size, conn=conn,
        )
        app.state.repo.create_asset(
            asset_id="ast_r14_ok_thm", project_id=ok_prj["id"], kind="thumbnail", role="media",
            name="thm.jpg", mime_type="image/jpeg", rel_path=o_thm_rel,
            sha256=file_sha256(o_thm_abs), size_bytes=o_thm_abs.stat().st_size,
            derived_from_asset_id="ast_r14_ok_out", conn=conn,
        )
        app.state.repo.insert_job(
            {
                "id": "job_p1_r14_03_valid", "project_id": ok_prj["id"], "title": "ValidDub", "operation": "screen_dub",
                "cinema_mode": None, "status": "done", "media_revision": 1,
                "output_asset_id": "ast_r14_ok_out", "preview_asset_id": "ast_r14_ok_thm",
                "steps": [], "spec": {"source_asset_id": "ast_r14_ok_src"}, "shots": [], "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )
        conn.execute("UPDATE projects SET cover_asset_id = 'ast_r14_ok_thm' WHERE id = ?", (ok_prj["id"],))

    # Simulate transient FFmpeg stream-hash timeout returning (None, None)
    from visionflow.db import database as db_mod
    monkeypatch.setattr(db_mod, "video_stream_hashes", lambda *a, **kw: (None, None))
    monkeypatch.setattr(db_mod, "video_stream_hashes_cached", lambda *a, **kw: (None, None))
    # Fail-closed while inconclusive: playback & media delivery withheld!
    assert client.get("/api/jobs/job_p1_r14_03_valid").json()["media_url"] is None
    assert client.get("/api/media/ast_r14_ok_out").status_code in (404, 409)
    # Startup Database.initialize() MUST preserve durable done columns & cover instead of detaching them!
    Database(cfg.db_path, data_dir=cfg.data_dir).initialize()
    with app.state.db.read() as conn:
        raw_j = conn.execute("SELECT status, output_asset_id, preview_asset_id, media_revision FROM jobs WHERE id = 'job_p1_r14_03_valid'").fetchone()
        raw_cov = conn.execute("SELECT cover_asset_id FROM projects WHERE id = ?", (ok_prj["id"],)).fetchone()["cover_asset_id"]
    assert raw_j["status"] == "done" and raw_j["output_asset_id"] == "ast_r14_ok_out"
    assert raw_j["preview_asset_id"] == "ast_r14_ok_thm" and raw_j["media_revision"] == 1
    assert raw_cov == "ast_r14_ok_thm"
    # Once transient failure clears, release immediately recovers cleanly!
    monkeypatch.undo()
    assert client.get("/api/jobs/job_p1_r14_03_valid").json()["media_url"] == "/api/media/ast_r14_ok_out"
    assert client.get("/api/media/ast_r14_ok_out").status_code == 200

    # =========================================================================
    # 5. P0-R14-01 (migration), P0-R14-02, P1-R14-02 & P1-R14-04 (migration):
    # =========================================================================
    leg_r14 = tmp_path / "leg_r14"
    leg_r14.mkdir()
    p14_mp4 = leg_r14 / "parent_r14.mp4"
    dub14_mp4 = leg_r14 / "dub_r14.mp4"
    shutil.copy2(rec_a, p14_mp4)
    shutil.copy2(rec_b, dub14_mp4)
    dub14_sha = file_sha256(dub14_mp4)

    (leg_r14 / "jobs_index.json").write_text(
        json.dumps([
            {"id": "leg_r14_parent", "operation": "new_film", "status": "done", "title": "P14", "duration": 4, "output_file": str(p14_mp4)},
            # P0-R14-01 (migration): target_duration=8, no explicit extension aliases, reel_plan=12s -> quarantine & preserve target_duration=8!
            {
                "id": "leg_r14_p0_01_rp_over_target",
                "operation": "extend_film",
                "parent_job_id": "leg_r14_parent",
                "status": "failed",
                "error_code": "PROVIDER_RATE_LIMITED",
                "target_duration": 8,
                "reel_plan": [{"reel": 1, "duration_sec": 12, "mode": "extend"}],
                "shots": [],
            },
            # P0-R14-02: Legacy dub_plan missing source_sha256 -> MUST quarantine to PRIVACY_SCAN_FAILED -> reanalyze (NEVER rerender_dub!)
            {
                "id": "leg_r14_p0_02_nosha",
                "operation": "screen_dub",
                "status": "failed",
                "source_file": str(dub14_mp4),
                "dub_plan": {
                    "source_fps": 24.0, "privacy_items": [], "cuts": [],
                    "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 4.0}],
                },
            },
            # P1-R14-02: Legacy dub_plan with authentic source_sha256 but missing source_fps -> MUST quarantine to reanalyze!
            {
                "id": "leg_r14_p1_02_nofps",
                "operation": "screen_dub",
                "status": "failed",
                "source_file": str(dub14_mp4),
                "dub_plan": {
                    "source_sha256": dub14_sha, "privacy_items": [], "cuts": [],
                    "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 4.0}],
                },
            },
            # Positive control: authentic source_sha256 AND matching source_fps -> preserves dub_plan -> rerender_dub!
            {
                "id": "leg_r14_dub_authentic",
                "operation": "screen_dub",
                "status": "failed",
                "source_file": str(dub14_mp4),
                "dub_plan": {
                    "source_sha256": dub14_sha, "source_fps": 24.0, "privacy_items": [], "cuts": [],
                    "steps": [{"id": "s1", "title": "S", "narration": "N", "start_sec": 0.0, "end_sec": 4.0}],
                },
            },
            # P1-R14-04: Malformed historical blueprint {"reels": [null]} + submitted shot with generation_fingerprint
            #            MUST NOT crash migrate_legacy_data(); quarantine it & continue importing healthy jobs!
            {
                "id": "leg_r14_p1_04_null_reel",
                "operation": "new_film",
                "status": "failed",
                "error_code": "PROVIDER_TIMEOUT",
                "duration": 4,
                "blueprint": {"title": "Broken", "synopsis": "S", "reels": [None]},
                "shots": [{"reel": 1, "duration_sec": 4, "submission_phase": "submitted", "muse_task_id": "t_null_1", "generation_fingerprint": "fp_abc"}],
            },
            # Independent healthy job after the malformed blueprint job MUST still be imported cleanly!
            {
                "id": "leg_r14_healthy_after",
                "operation": "new_film",
                "status": "failed",
                "error_code": "PROVIDER_RATE_LIMITED",
                "duration": 8,
                "script": "Healthy film after malformed record.",
                "shots": [],
            },
        ]),
        encoding="utf-8",
    )
    mig_r14_out = tmp_path / "mig_r14"
    rep_14 = migrate_legacy_data(leg_r14, mig_r14_out)
    assert rep_14["jobs"] == 7
    app_m14 = create_app(AppConfig(data_dir=mig_r14_out), start_worker=False)

    # Verify P0-R14-01 (migration)
    j_rp14 = app_m14.state.repo.get_job_raw("leg_r14_p0_01_rp_over_target")
    assert j_rp14 is not None
    assert j_rp14["spec"].get("reconciliation_required") is True
    assert j_rp14["target_duration"] == 8.0
    assert project_job_public(j_rp14)["resume_mode"] is None

    # Verify P0-R14-02 & P1-R14-02
    for jid_bad_dub in ("leg_r14_p0_02_nosha", "leg_r14_p1_02_nofps"):
        jd14 = app_m14.state.repo.get_job_raw(jid_bad_dub)
        assert jd14 is not None and jd14["dub_plan"] is None and jd14["error_code"] == "PRIVACY_SCAN_FAILED"
        assert project_job_public(jd14)["resume_mode"] == "reanalyze"
    jd_auth = app_m14.state.repo.get_job_raw("leg_r14_dub_authentic")
    assert jd_auth is not None and jd_auth["dub_plan"] is not None
    assert project_job_public(jd_auth)["resume_mode"] == "rerender_dub"

    # Verify P1-R14-04
    j_null_bp = app_m14.state.repo.get_job_raw("leg_r14_p1_04_null_reel")
    assert j_null_bp is not None and j_null_bp["spec"].get("reconciliation_required") is True
    assert project_job_public(j_null_bp)["resume_mode"] is None
    j_healthy = app_m14.state.repo.get_job_raw("leg_r14_healthy_after")
    assert j_healthy is not None and project_job_public(j_healthy)["resume_mode"] == "generate_remaining"


def test_codex_gate_r15_all_3_p0_and_4_p1_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Strict TDD regressions covering ALL 3 P0 + 4 P1 findings from Codex Round 15 xhigh Gate."""
    import uuid
    from unittest.mock import MagicMock

    from fastapi.testclient import TestClient

    from visionflow.api.app import create_app
    from visionflow.config import AppConfig
    from visionflow.db.database import Database
    from visionflow.jobs.state_machine import project_job_public
    from visionflow.media.thumbnails import extract_video_thumbnail, file_sha256
    from visionflow.migrate import migrate_legacy_data

    cfg = AppConfig(data_dir=tmp_path / "r15_app")
    app = create_app(cfg, start_worker=False)
    client = TestClient(app)

    rec_a = _make_solid_or_box_mp4(tmp_path / "r15_rec_a.mp4", width=320, height=180, duration=4.0, box_spec="drawbox=x=10:y=10:w=120:h=80:color=blue@1.0:t=fill")
    rec_b = _make_solid_or_box_mp4(tmp_path / "r15_rec_b.mp4", width=320, height=180, duration=4.0, box_spec="drawbox=x=90:y=40:w=120:h=80:color=red@1.0:t=fill")
    rec_c = _make_solid_or_box_mp4(tmp_path / "r15_rec_c.mp4", width=320, height=180, duration=4.0, box_spec="drawbox=x=40:y=70:w=120:h=80:color=green@1.0:t=fill")
    rec_a_remux = tmp_path / "r15_rec_a_remux.mp4"
    proc_rmx = subprocess.run(
        ["ffmpeg", "-y", "-i", str(rec_a), "-c:v", "copy", "-c:a", "copy", "-metadata", "comment=remux-r15", str(rec_a_remux)],
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert proc_rmx.returncode == 0, proc_rmx.stderr

    # =========================================================================
    # 1. P0-R15-01: Persisted extend_film with target_duration=8, base_duration=NULL,
    #    extension_duration=NULL, no aliases/reel_plan, unsubmitted shot duration=4, blueprint=12
    #    MUST yield resume_mode=None, HTTP 409, and 0 provider submissions!
    # =========================================================================
    cin_prj = client.post("/api/projects", json={"type": "cinema", "title": "R15 Sequel Null Base"}).json()
    iso_parent = cfg.projects_dir / cin_prj["id"] / "jobs" / "job_p0_r15_01_seq" / "parent_isolated.mp4"
    iso_parent.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(rec_a, iso_parent)
    with app.state.db.transaction() as conn:
        app.state.repo.insert_job(
            {
                "id": "job_p0_r15_01_seq",
                "project_id": cin_prj["id"],
                "title": "Unresolved Sequel",
                "operation": "extend_film",
                "cinema_mode": "native_extend",
                "status": "failed",
                "error_code": "PROVIDER_RATE_LIMITED",
                "base_duration": None,
                "extension_duration": None,
                "target_duration": 8.0,
                "steps": [],
                "shots": [
                    {
                        "reel": 1, "duration_sec": 4, "is_extend": True, "submission_phase": "unsubmitted",
                        "video_ok": False, "clip_file": "", "clip_digest": "",
                        "muse_task_id": "", "completed_task_id": "", "generation_fingerprint": "",
                    }
                ],
                "spec": {
                    "parent_isolated_file": str(iso_parent),
                    "settings": {"title": "Unresolved Sequel", "script": "Extend.", "aspect_ratio": "16:9", "cinema_mode": "native_extend"},
                    "blueprint": {
                        "title": "Unresolved Sequel",
                        "synopsis": "Extend.",
                        "reels": [
                            {"reel": 1, "duration_sec": 12, "subject": "S", "environment": "E", "action": "A", "camera": "C", "lighting": "L", "sound": "S", "dialogue": []},
                        ],
                    },
                },
                "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )
    j15_pub = client.get("/api/jobs/job_p0_r15_01_seq").json()
    assert j15_pub["resume_mode"] is None and j15_pub["can_resume"] is False
    spy_r15_seq = MagicMock()
    app.state.video_provider.submit_video = spy_r15_seq
    assert client.post(
        "/api/jobs/job_p0_r15_01_seq/resume",
        json={"request_id": str(uuid.uuid4()), "expected_state_revision": j15_pub["state_revision"], "expected_resume_mode": "generate_remaining"},
    ).status_code == 409
    app.state.repo.update_job_fields("job_p0_r15_01_seq", {"status": "queued", "dispatch_id": str(uuid.uuid4()), "selected_resume_mode": "generate_remaining"})
    app.state.worker.run_job("job_p0_r15_01_seq")
    assert spy_r15_seq.call_count == 0

    # =========================================================================
    # 2. P0-R15-02: Missing/unbound source identity on historical screen_dub release
    #    MUST NOT be satisfied by an unrelated intact recording B in the same project!
    # =========================================================================
    p02_prj = client.post("/api/projects", json={"type": "screen_dub", "title": "R15 Unbound Source"}).json()
    b_src_rel = f"projects/{p02_prj['id']}/source/ast_r15_src_b.mp4"
    a_out_rel = f"projects/{p02_prj['id']}/outputs/ast_r15_remux_a.mp4"
    a_thm_rel = f"projects/{p02_prj['id']}/thumbs/ast_r15_remux_a.jpg"
    b_src_abs, a_out_abs, a_thm_abs = cfg.data_dir / b_src_rel, cfg.data_dir / a_out_rel, cfg.data_dir / a_thm_rel
    for p in (b_src_abs, a_out_abs, a_thm_abs):
        p.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(rec_b, b_src_abs)
    shutil.copy2(rec_a_remux, a_out_abs)
    assert extract_video_thumbnail(a_out_abs, a_thm_abs)
    with app.state.db.transaction() as conn:
        app.state.repo.create_asset(
            asset_id="ast_r15_src_b", project_id=p02_prj["id"], kind="source_video", role="media",
            name="b.mp4", mime_type="video/mp4", rel_path=b_src_rel,
            sha256=file_sha256(b_src_abs), size_bytes=b_src_abs.stat().st_size, conn=conn,
        )
        app.state.repo.create_asset(
            asset_id="ast_r15_remux_a", project_id=p02_prj["id"], kind="final_video", role="media",
            name="a_remux.mp4", mime_type="video/mp4", rel_path=a_out_rel,
            sha256=file_sha256(a_out_abs), size_bytes=a_out_abs.stat().st_size, conn=conn,
        )
        app.state.repo.create_asset(
            asset_id="ast_r15_remux_a_thm", project_id=p02_prj["id"], kind="thumbnail", role="media",
            name="a_thm.jpg", mime_type="image/jpeg", rel_path=a_thm_rel,
            sha256=file_sha256(a_thm_abs), size_bytes=a_thm_abs.stat().st_size,
            derived_from_asset_id="ast_r15_remux_a", conn=conn,
        )
        # Historical job missing spec.source_asset_id while unrelated recording B is intact!
        app.state.repo.insert_job(
            {
                "id": "job_p0_r15_02_unbound", "project_id": p02_prj["id"], "title": "UnboundRemux", "operation": "screen_dub",
                "cinema_mode": None, "status": "done", "media_revision": 1,
                "output_asset_id": "ast_r15_remux_a", "preview_asset_id": "ast_r15_remux_a_thm",
                "steps": [], "spec": {}, "shots": [], "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )
        conn.execute("UPDATE projects SET cover_asset_id = 'ast_r15_remux_a_thm' WHERE id = ?", (p02_prj["id"],))
    j02_pub = client.get("/api/jobs/job_p0_r15_02_unbound").json()
    assert j02_pub["media_url"] is None and j02_pub["preview_url"] is None
    assert client.get(f"/api/projects/{p02_prj['id']}").json()["cover_url"] is None
    assert client.get("/api/media/ast_r15_remux_a").status_code == 404
    assert client.get("/api/media/ast_r15_remux_a_thm").status_code == 404

    # =========================================================================
    # 3. P0-R15-03 (delivery race) + P1-R15-01 (transient FFprobe timeout)
    #    + P1-R15-02 (unrelated missing recording) + P1-R15-04 (pinned playback across re-render/failure/v2)!
    # =========================================================================
    ok_prj = client.post("/api/projects", json={"type": "screen_dub", "title": "R15 Multi-Rev & Isolation"}).json()
    s1_rel = f"projects/{ok_prj['id']}/source/ast_r15_s1.mp4"
    s2_rel = f"projects/{ok_prj['id']}/source/ast_r15_s2_missing.mp4"
    v1_rel = f"projects/{ok_prj['id']}/outputs/ast_r15_v1.mp4"
    v2_rel = f"projects/{ok_prj['id']}/outputs/ast_r15_v2.mp4"
    t1_rel = f"projects/{ok_prj['id']}/thumbs/ast_r15_t1.jpg"
    t2_rel = f"projects/{ok_prj['id']}/thumbs/ast_r15_t2.jpg"
    s1_abs, s2_abs = cfg.data_dir / s1_rel, cfg.data_dir / s2_rel
    v1_abs, v2_abs = cfg.data_dir / v1_rel, cfg.data_dir / v2_rel
    t1_abs, t2_abs = cfg.data_dir / t1_rel, cfg.data_dir / t2_rel
    for p in (s1_abs, s2_abs, v1_abs, v2_abs, t1_abs, t2_abs):
        p.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(rec_a, s1_abs)
    shutil.copy2(rec_b, v1_abs)
    shutil.copy2(rec_c, v2_abs)
    v1_original_bytes = v1_abs.read_bytes()
    assert extract_video_thumbnail(v1_abs, t1_abs)
    assert extract_video_thumbnail(v2_abs, t2_abs)
    with app.state.db.transaction() as conn:
        app.state.repo.create_asset(
            asset_id="ast_r15_s1", project_id=ok_prj["id"], kind="source_video", role="media",
            name="s1.mp4", mime_type="video/mp4", rel_path=s1_rel,
            sha256=file_sha256(s1_abs), size_bytes=s1_abs.stat().st_size, conn=conn,
        )
        # Unrelated recording B in same project whose disk file is MISSING!
        app.state.repo.create_asset(
            asset_id="ast_r15_s2_missing", project_id=ok_prj["id"], kind="source_video", role="media",
            name="s2_gone.mp4", mime_type="video/mp4", rel_path=s2_rel,
            sha256="b" * 64, size_bytes=1234, conn=conn,
        )
        app.state.repo.create_asset(
            asset_id="ast_r15_v1", project_id=ok_prj["id"], kind="final_video", role="media",
            name="v1.mp4", mime_type="video/mp4", rel_path=v1_rel,
            sha256=file_sha256(v1_abs), size_bytes=v1_abs.stat().st_size,
            derived_from_asset_id="ast_r15_s1", conn=conn,
        )
        app.state.repo.create_asset(
            asset_id="ast_r15_t1", project_id=ok_prj["id"], kind="thumbnail", role="media",
            name="t1.jpg", mime_type="image/jpeg", rel_path=t1_rel,
            sha256=file_sha256(t1_abs), size_bytes=t1_abs.stat().st_size,
            derived_from_asset_id="ast_r15_v1", conn=conn,
        )
        app.state.repo.insert_job(
            {
                "id": "job_r15_valid", "project_id": ok_prj["id"], "title": "ValidA", "operation": "screen_dub",
                "cinema_mode": None, "status": "done", "media_revision": 1,
                "output_asset_id": "ast_r15_v1", "preview_asset_id": "ast_r15_t1",
                "steps": [], "spec": {"source_asset_id": "ast_r15_s1"}, "shots": [], "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )
        conn.execute("UPDATE projects SET cover_asset_id = 'ast_r15_t1' WHERE id = ?", (ok_prj["id"],))

    # P1-R15-02: Missing unrelated recording B MUST NOT invalidate release A (runtime OR Database.initialize)!
    assert client.get("/api/jobs/job_r15_valid").json()["media_url"] == "/api/media/ast_r15_v1"
    assert client.get("/api/media/ast_r15_v1").status_code == 200
    Database(cfg.db_path, data_dir=cfg.data_dir).initialize()
    assert client.get("/api/jobs/job_r15_valid").json()["status"] == "done"
    assert client.get("/api/jobs/job_r15_valid").json()["media_url"] == "/api/media/ast_r15_v1"

    # P1-R15-01: Transient FFprobe timeout MUST withhold delivery while preserving durable done release on initialize()!
    from visionflow.media import ffmpeg as ff_mod
    def _timeout_ffprobe(*args: Any, **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd=["ffprobe"], timeout=30)
    monkeypatch.setattr(ff_mod.subprocess, "run", _timeout_ffprobe)
    ff_mod._PROBE_CACHE.clear()
    assert client.get("/api/jobs/job_r15_valid").json()["media_url"] is None
    assert client.get("/api/media/ast_r15_v1").status_code == 404
    Database(cfg.db_path, data_dir=cfg.data_dir).initialize()
    with app.state.db.read() as conn:
        rj = conn.execute("SELECT status, output_asset_id, preview_asset_id, media_revision FROM jobs WHERE id = 'job_r15_valid'").fetchone()
        rc = conn.execute("SELECT cover_asset_id FROM projects WHERE id = ?", (ok_prj["id"],)).fetchone()["cover_asset_id"]
    assert rj["status"] == "done" and rj["output_asset_id"] == "ast_r15_v1" and rj["preview_asset_id"] == "ast_r15_t1" and rj["media_revision"] == 1
    assert rc == "ast_r15_t1"
    monkeypatch.undo()
    ff_mod._PROBE_CACHE.clear()
    assert client.get("/api/jobs/job_r15_valid").json()["media_url"] == "/api/media/ast_r15_v1"

    # P1-R15-04: Pinned playback of v1 MUST keep working (200 & Range 206) during queued/rendering, after failed re-render,
    #            AND after successor v2 is published!
    for st_mid in ("queued", "rendering", "failed"):
        app.state.repo.update_job_fields("job_r15_valid", {"status": st_mid})
        assert client.get("/api/media/ast_r15_v1").status_code == 200, f"v1 playback broke in status={st_mid}"
        assert client.get("/api/media/ast_r15_v1", headers={"Range": "bytes=0-31"}).status_code == 206
    with app.state.db.transaction() as conn:
        app.state.repo.create_asset(
            asset_id="ast_r15_v2", project_id=ok_prj["id"], kind="final_video", role="media",
            name="v2.mp4", mime_type="video/mp4", rel_path=v2_rel,
            sha256=file_sha256(v2_abs), size_bytes=v2_abs.stat().st_size,
            derived_from_asset_id="ast_r15_s1", conn=conn,
        )
        app.state.repo.create_asset(
            asset_id="ast_r15_t2", project_id=ok_prj["id"], kind="thumbnail", role="media",
            name="t2.jpg", mime_type="image/jpeg", rel_path=t2_rel,
            sha256=file_sha256(t2_abs), size_bytes=t2_abs.stat().st_size,
            derived_from_asset_id="ast_r15_v2", conn=conn,
        )
    app.state.repo.update_job_fields("job_r15_valid", {"status": "done", "media_revision": 2, "output_asset_id": "ast_r15_v2", "preview_asset_id": "ast_r15_t2"})
    assert client.get("/api/media/ast_r15_v2").status_code == 200
    assert client.get("/api/media/ast_r15_v1").status_code == 200
    assert client.get("/api/media/ast_r15_v1", headers={"Range": "bytes=0-31"}).status_code == 206

    # P0-R15-03: Replacing backing file AFTER stream_media() constructs StreamingResponse and BEFORE first iterator read
    #            MUST deliver ONLY the previously verified bytes (never tampered bytes)!
    from starlette.requests import Request as StarletteRequest
    from visionflow.api.routes_media import build_media_router
    media_endpoint = build_media_router(cfg, app.state.repo, app.state.auth).routes[0].endpoint
    fake_req = StarletteRequest({"type": "http", "method": "GET", "path": "/api/media/ast_r15_v1", "headers": []})
    resp_full = media_endpoint("ast_r15_v1", fake_req)
    fake_req_rng = StarletteRequest({"type": "http", "method": "GET", "path": "/api/media/ast_r15_v1", "headers": [(b"range", b"bytes=0-63")]})
    resp_rng = media_endpoint("ast_r15_v1", fake_req_rng)
    # Tamper with v1 backing file on disk BEFORE the response iterators read a single byte!
    import asyncio

    async def _drain_stream(resp: Any) -> bytes:
        chunks: list[bytes] = []
        async for chunk in resp.body_iterator:
            chunks.append(chunk if isinstance(chunk, bytes) else chunk.encode("utf-8"))
        return b"".join(chunks)

    v1_abs.write_bytes(b"TAMPERED_UNVERIFIED_BYTES_" * 40)
    delivered_full = asyncio.run(_drain_stream(resp_full))
    delivered_rng = asyncio.run(_drain_stream(resp_rng))
    assert delivered_full == v1_original_bytes
    assert delivered_rng == v1_original_bytes[:64]

    # =========================================================================
    # 4. P1-R15-03: Malformed nested dialogue (`dialogue: true`) on a fingerprint-bearing historical job
    #    MUST NOT crash migrate_legacy_data(); quarantine it & continue importing independent jobs!
    # =========================================================================
    leg_r15 = tmp_path / "leg_r15"
    leg_r15.mkdir()
    (leg_r15 / "jobs_index.json").write_text(
        json.dumps([
            {
                "id": "leg_r15_bool_dialogue",
                "operation": "new_film",
                "status": "failed",
                "error_code": "PROVIDER_TIMEOUT",
                "duration": 4,
                "blueprint": {"title": "BadDlg", "synopsis": "S", "reels": [{"reel": 1, "duration_sec": 4, "dialogue": True}]},
                "shots": [{"reel": 1, "duration_sec": 4, "submission_phase": "submitted", "muse_task_id": "t_bd_1", "generation_fingerprint": "fp_bd"}],
            },
            {
                "id": "leg_r15_healthy_after",
                "operation": "new_film",
                "status": "failed",
                "error_code": "PROVIDER_RATE_LIMITED",
                "duration": 8,
                "script": "Healthy job after malformed dialogue.",
                "shots": [],
            },
        ]),
        encoding="utf-8",
    )
    mig_r15_out = tmp_path / "mig_r15"
    rep_15 = migrate_legacy_data(leg_r15, mig_r15_out)
    assert rep_15["jobs"] == 2
    app_m15 = create_app(AppConfig(data_dir=mig_r15_out), start_worker=False)
    j_bd = app_m15.state.repo.get_job_raw("leg_r15_bool_dialogue")
    assert j_bd is not None and j_bd["spec"].get("reconciliation_required") is True and project_job_public(j_bd)["resume_mode"] is None
    j_ok15 = app_m15.state.repo.get_job_raw("leg_r15_healthy_after")
    assert j_ok15 is not None and project_job_public(j_ok15)["resume_mode"] == "generate_remaining"


def test_r16_p0_01_sequel_reconciles_persisted_base_against_parent_media(tmp_path: Path) -> None:
    """Strict TDD regression for P0-R16-01: persisted base_duration=4 vs actual 8s parent with target=12 must reject 8s generation."""
    import uuid
    from unittest.mock import MagicMock
    from fastapi.testclient import TestClient
    from visionflow.api.app import create_app
    from visionflow.config import AppConfig
    from visionflow.jobs.state_machine import project_job_public
    from visionflow.migrate import migrate_legacy_data

    cfg = AppConfig(data_dir=tmp_path / "r16_p0_01_app")
    app = create_app(cfg, start_worker=False)
    client = TestClient(app)

    parent_8s = _make_solid_or_box_mp4(tmp_path / "r16_parent_8s.mp4", width=320, height=180, duration=8.0)
    cin_prj = client.post("/api/projects", json={"type": "cinema", "title": "R16 Stale Base"}).json()
    iso_p = cfg.projects_dir / cin_prj["id"] / "jobs" / "job_r16_stale_base" / "parent_isolated.mp4"
    iso_p.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(parent_8s, iso_p)

    with app.state.db.transaction() as conn:
        app.state.repo.insert_job(
            {
                "id": "job_r16_stale_base",
                "project_id": cin_prj["id"],
                "title": "StaleBaseSequel",
                "operation": "extend_film",
                "cinema_mode": "native_extend",
                "status": "failed",
                "error_code": "PROVIDER_RATE_LIMITED",
                "base_duration": 4.0,
                "extension_duration": None,
                "target_duration": 12.0,
                "steps": [],
                "shots": [
                    {
                        "reel": 1, "duration_sec": 8, "is_extend": True, "submission_phase": "unsubmitted",
                        "video_ok": False, "clip_file": "", "clip_digest": "",
                        "muse_task_id": "", "completed_task_id": "", "generation_fingerprint": "",
                    }
                ],
                "spec": {
                    "parent_isolated_file": str(iso_p),
                    "settings": {"title": "StaleBaseSequel", "script": "Extend.", "aspect_ratio": "16:9", "cinema_mode": "native_extend"},
                    "blueprint": {
                        "title": "StaleBaseSequel",
                        "synopsis": "Extend.",
                        "reels": [
                            {"reel": 1, "duration_sec": 8, "subject": "S", "environment": "E", "action": "A", "camera": "C", "lighting": "L", "sound": "S", "dialogue": []},
                        ],
                    },
                },
                "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )

    j_pub = client.get("/api/jobs/job_r16_stale_base").json()
    assert j_pub["resume_mode"] is None and j_pub["can_resume"] is False
    spy_sub = MagicMock()
    app.state.video_provider.submit_video = spy_sub
    assert client.post(
        "/api/jobs/job_r16_stale_base/resume",
        json={"request_id": str(uuid.uuid4()), "expected_state_revision": j_pub["state_revision"], "expected_resume_mode": "generate_remaining"},
    ).status_code == 409
    app.state.repo.update_job_fields("job_r16_stale_base", {"status": "queued", "dispatch_id": str(uuid.uuid4()), "selected_resume_mode": "generate_remaining"})
    app.state.worker.run_job("job_r16_stale_base")
    assert spy_sub.call_count == 0

    # Migration path: legacy sequel with base_duration=4, target_duration=12, 8s parent -> MUST quarantine!
    leg_dir = tmp_path / "leg_r16_p0_01"
    leg_dir.mkdir()
    p8_leg = leg_dir / "p8.mp4"
    shutil.copy2(parent_8s, p8_leg)
    (leg_dir / "jobs_index.json").write_text(
        json.dumps([
            {"id": "leg_p8", "operation": "new_film", "status": "done", "title": "P8", "duration": 8, "output_file": str(p8_leg)},
            {
                "id": "leg_seq_stale_base",
                "operation": "extend_film",
                "parent_job_id": "leg_p8",
                "status": "failed",
                "error_code": "PROVIDER_RATE_LIMITED",
                "base_duration": 4,
                "target_duration": 12,
                "blueprint": {"title": "Seq", "synopsis": "S", "reels": [{"reel": 1, "duration_sec": 8, "subject": "S", "environment": "E", "action": "A", "camera": "C", "lighting": "L", "sound": "S", "dialogue": []}]},
                "shots": [{"reel": 1, "duration_sec": 8, "is_extend": True, "submission_phase": "unsubmitted"}],
            },
        ]),
        encoding="utf-8",
    )
    mig_out = tmp_path / "mig_r16_p0_01"
    migrate_legacy_data(leg_dir, mig_out)
    app_m = create_app(AppConfig(data_dir=mig_out), start_worker=False)
    j_mig = app_m.state.repo.get_job_raw("leg_seq_stale_base")
    assert j_mig is not None and j_mig["spec"].get("reconciliation_required") is True
    assert project_job_public(j_mig)["resume_mode"] is None


def test_r16_p0_02_conflicting_current_binding_rejected_and_provenance_required(tmp_path: Path) -> None:
    """Strict TDD regression for P0-R16-02: conflicting current binding must not fall through to superseded fallback."""
    import uuid
    from fastapi.testclient import TestClient
    from visionflow.api.app import create_app
    from visionflow.config import AppConfig
    from visionflow.media.thumbnails import file_sha256

    cfg = AppConfig(data_dir=tmp_path / "r16_p0_02_app")
    app = create_app(cfg, start_worker=False)
    client = TestClient(app)

    rec_a = _make_solid_or_box_mp4(tmp_path / "r16_02_a.mp4", width=320, height=180, duration=3.0, box_spec="drawbox=x=10:y=10:w=80:h=60:color=blue@1.0:t=fill")
    rec_b = _make_solid_or_box_mp4(tmp_path / "r16_02_b.mp4", width=320, height=180, duration=3.0, box_spec="drawbox=x=80:y=30:w=80:h=60:color=red@1.0:t=fill")
    out_c = _make_solid_or_box_mp4(tmp_path / "r16_02_c.mp4", width=320, height=180, duration=3.0, box_spec="drawbox=x=50:y=70:w=80:h=60:color=green@1.0:t=fill")
    out_d = _make_solid_or_box_mp4(tmp_path / "r16_02_d.mp4", width=320, height=180, duration=3.0, box_spec="drawbox=x=120:y=60:w=80:h=60:color=yellow@1.0:t=fill")

    prj = client.post("/api/projects", json={"type": "screen_dub", "title": "R16 Binding Conflict"}).json()
    rels = {
        "src_a": f"projects/{prj['id']}/source/src_a.mp4",
        "src_b": f"projects/{prj['id']}/source/src_b.mp4",
        "out_conflict": f"projects/{prj['id']}/outputs/out_conflict.mp4",
        "out_j2": f"projects/{prj['id']}/outputs/out_j2.mp4",
        "out_forged": f"projects/{prj['id']}/outputs/out_forged.mp4",
    }
    for k, src_f in (("src_a", rec_a), ("src_b", rec_b), ("out_conflict", out_c), ("out_j2", out_d), ("out_forged", out_c)):
        dst = cfg.data_dir / rels[k]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_f, dst)

    with app.state.db.transaction() as conn:
        for aid, kind, derived in (
            ("ast_r16_src_a", "source_video", None),
            ("ast_r16_src_b", "source_video", None),
            ("ast_r16_out_conflict", "final_video", "ast_r16_src_b"),  # Conflicts with J1's spec.source_asset_id=src_a!
            ("ast_r16_out_j2", "final_video", "ast_r16_src_b"),
            ("ast_r16_out_forged", "final_video", "ast_r16_src_b"),    # Never published by any job!
        ):
            key = aid.replace("ast_r16_", "")
            p = cfg.data_dir / rels[key]
            app.state.repo.create_asset(
                asset_id=aid, project_id=prj["id"], kind=kind, role="media",
                name=f"{key}.mp4", mime_type="video/mp4", rel_path=rels[key],
                sha256=file_sha256(p), size_bytes=p.stat().st_size,
                derived_from_asset_id=derived, conn=conn,
            )
        app.state.repo.insert_job(
            {
                "id": "job_r16_j1_conflict", "project_id": prj["id"], "title": "J1", "operation": "screen_dub",
                "cinema_mode": None, "status": "done", "media_revision": 1,
                "output_asset_id": "ast_r16_out_conflict", "preview_asset_id": None,
                "steps": [], "spec": {"source_asset_id": "ast_r16_src_a"}, "shots": [], "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )
        app.state.repo.insert_job(
            {
                "id": "job_r16_j2_b", "project_id": prj["id"], "title": "J2", "operation": "screen_dub",
                "cinema_mode": None, "status": "done", "media_revision": 1,
                "output_asset_id": "ast_r16_out_j2", "preview_asset_id": None,
                "steps": [], "spec": {"source_asset_id": "ast_r16_src_b"}, "shots": [], "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )

    # Conflicting current binding MUST return 404 (NEVER fall through to J2's src_b)!
    assert client.get("/api/media/ast_r16_out_conflict").status_code == 404
    assert client.get("/api/media/ast_r16_out_conflict", headers={"Range": "bytes=0-31"}).status_code == 404
    # Unlinked forged asset with no durable publication record MUST also return 404!
    assert client.get("/api/media/ast_r16_out_forged").status_code == 404
    # Legitimate J2 output MUST remain accessible!
    assert client.get("/api/media/ast_r16_out_j2").status_code == 200


def test_r16_p0_03_media_verification_and_delivery_use_same_immutable_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Strict TDD regression for P0-R16-03: digest, probe, stream-hash, and delivery must operate on the same immutable snapshot."""
    import uuid
    from fastapi.testclient import TestClient
    from visionflow.api.app import create_app
    from visionflow.config import AppConfig
    from visionflow.db import database as db_mod
    from visionflow.media.thumbnails import file_sha256

    cfg = AppConfig(data_dir=tmp_path / "r16_p0_03_app")
    app = create_app(cfg, start_worker=False)
    client = TestClient(app)

    src_mp4 = _make_solid_or_box_mp4(tmp_path / "r16_03_src.mp4", width=320, height=180, duration=3.0, box_spec="drawbox=x=10:y=10:w=80:h=60:color=blue@1.0:t=fill")
    clean_out = _make_solid_or_box_mp4(tmp_path / "r16_03_clean.mp4", width=320, height=180, duration=3.0, box_spec="drawbox=x=80:y=30:w=80:h=60:color=green@1.0:t=fill")
    remux_out = tmp_path / "r16_03_remux.mp4"
    subprocess.run(["ffmpeg", "-y", "-i", str(src_mp4), "-c:v", "copy", "-c:a", "copy", "-metadata", "comment=r16-rmx", str(remux_out)], check=True, capture_output=True, timeout=60)

    prj = client.post("/api/projects", json={"type": "screen_dub", "title": "R16 Snapshot"}).json()
    s_rel = f"projects/{prj['id']}/source/src.mp4"
    o_rel = f"projects/{prj['id']}/outputs/out.mp4"
    s_abs, o_abs = cfg.data_dir / s_rel, cfg.data_dir / o_rel
    s_abs.parent.mkdir(parents=True, exist_ok=True)
    o_abs.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_mp4, s_abs)
    shutil.copy2(clean_out, o_abs)
    clean_bytes = o_abs.read_bytes()

    with app.state.db.transaction() as conn:
        app.state.repo.create_asset(
            asset_id="ast_r16_03_src", project_id=prj["id"], kind="source_video", role="media",
            name="src.mp4", mime_type="video/mp4", rel_path=s_rel,
            sha256=file_sha256(s_abs), size_bytes=s_abs.stat().st_size, conn=conn,
        )
        app.state.repo.create_asset(
            asset_id="ast_r16_03_out", project_id=prj["id"], kind="final_video", role="media",
            name="out.mp4", mime_type="video/mp4", rel_path=o_rel,
            sha256=file_sha256(o_abs), size_bytes=o_abs.stat().st_size,
            derived_from_asset_id="ast_r16_03_src", conn=conn,
        )
        app.state.repo.insert_job(
            {
                "id": "job_r16_03", "project_id": prj["id"], "title": "Snap", "operation": "screen_dub",
                "cinema_mode": None, "status": "done", "media_revision": 1,
                "output_asset_id": "ast_r16_03_out", "preview_asset_id": None,
                "steps": [], "spec": {"source_asset_id": "ast_r16_03_src"}, "shots": [], "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )

    probed_paths: list[Path] = []
    hashed_paths: list[Path] = []
    real_probe = db_mod.probe_av_streams
    real_vhash = db_mod.video_stream_hashes

    def _spy_probe(p: Path) -> dict[str, Any]:
        probed_paths.append(Path(p).resolve())
        return real_probe(p)

    def _spy_vhash(p: Path, idx: int | None = None) -> tuple[str | None, str | None]:
        hashed_paths.append(Path(p).resolve())
        res = real_vhash(p, idx)
        # Mid-verification attack: overwrite mutable backing path with unsanitized remux right during stream hashing!
        shutil.copy2(remux_out, o_abs)
        return res

    monkeypatch.setattr(db_mod, "probe_av_streams", _spy_probe)
    monkeypatch.setattr(db_mod, "video_stream_hashes", _spy_vhash)
    resp = client.get("/api/media/ast_r16_03_out")
    monkeypatch.undo()

    # Probe and stream-hash MUST have inspected an immutable snapshot (NEVER mutable o_abs!),
    # and delivered bytes MUST equal the exact clean snapshot that passed verification!
    assert resp.status_code == 200
    assert resp.content == clean_bytes
    assert o_abs.resolve() not in probed_paths, "probe_av_streams read mutable storage path directly!"
    assert o_abs.resolve() not in hashed_paths, "video_stream_hashes read mutable storage path directly!"


def test_r16_p0_04_secondary_recording_probe_or_vhash_failure_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Strict TDD regression for P0-R16-04: transient probe/hash failure on intact secondary recording B must return inconclusive."""
    import uuid
    from fastapi.testclient import TestClient
    from visionflow.api.app import create_app
    from visionflow.config import AppConfig
    from visionflow.db import database as db_mod
    from visionflow.media.thumbnails import file_sha256

    cfg = AppConfig(data_dir=tmp_path / "r16_p0_04_app")
    app = create_app(cfg, start_worker=False)
    client = TestClient(app)

    rec_a = _make_solid_or_box_mp4(tmp_path / "r16_04_a.mp4", width=320, height=180, duration=3.0, box_spec="drawbox=x=10:y=10:w=80:h=60:color=blue@1.0:t=fill")
    rec_b = _make_solid_or_box_mp4(tmp_path / "r16_04_b.mp4", width=320, height=180, duration=3.0, box_spec="drawbox=x=80:y=30:w=80:h=60:color=red@1.0:t=fill")
    remux_b = tmp_path / "r16_04_remux_b.mp4"
    subprocess.run(["ffmpeg", "-y", "-i", str(rec_b), "-c:v", "copy", "-c:a", "copy", "-metadata", "comment=rmx-b", str(remux_b)], check=True, capture_output=True, timeout=60)

    prj = client.post("/api/projects", json={"type": "screen_dub", "title": "R16 Sec Rec"}).json()
    sa_rel = f"projects/{prj['id']}/source/sa.mp4"
    sb_rel = f"projects/{prj['id']}/source/sb.mp4"
    ob_rel = f"projects/{prj['id']}/outputs/ob.mp4"
    sa_abs, sb_abs, ob_abs = cfg.data_dir / sa_rel, cfg.data_dir / sb_rel, cfg.data_dir / ob_rel
    for p, src in ((sa_abs, rec_a), (sb_abs, rec_b), (ob_abs, remux_b)):
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, p)

    with app.state.db.transaction() as conn:
        for aid, kind, rel, p, der in (
            ("ast_r16_04_sa", "source_video", sa_rel, sa_abs, None),
            ("ast_r16_04_sb", "source_video", sb_rel, sb_abs, None),
            ("ast_r16_04_ob", "final_video", ob_rel, ob_abs, "ast_r16_04_sa"),
        ):
            app.state.repo.create_asset(
                asset_id=aid, project_id=prj["id"], kind=kind, role="media",
                name=p.name, mime_type="video/mp4", rel_path=rel,
                sha256=file_sha256(p), size_bytes=p.stat().st_size,
                derived_from_asset_id=der, conn=conn,
            )
        app.state.repo.insert_job(
            {
                "id": "job_r16_04", "project_id": prj["id"], "title": "CrossRemux", "operation": "screen_dub",
                "cinema_mode": None, "status": "done", "media_revision": 1,
                "output_asset_id": "ast_r16_04_ob", "preview_asset_id": None,
                "steps": [], "spec": {"source_asset_id": "ast_r16_04_sa"}, "shots": [], "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )

    sb_sha = file_sha256(sb_abs)
    real_probe = db_mod.probe_av_streams
    real_vhash = db_mod.video_stream_hashes

    # (a) Secondary intact recording B encounters transient probe_error -> MUST return "inconclusive" & HTTP 404!
    def _probe_fail_b(p: Path) -> dict[str, Any]:
        if file_sha256(p) == sb_sha:
            return {"duration": 0.0, "raw_duration": 0.0, "valid_video": False, "probe_error": True, "video_stream_count": 0, "video_stream_index": None, "width": 0, "height": 0, "fps": 0.0, "has_audio": False, "channels": 0, "sample_rate": 0}
        return real_probe(p)

    monkeypatch.setattr(db_mod, "probe_av_streams", _probe_fail_b)
    with app.state.db.read() as conn:
        st_p = db_mod.verify_screen_dub_output(
            conn, project_id=prj["id"], output_asset_id="ast_r16_04_ob", media_revision=1,
            spec_source_asset_id="ast_r16_04_sa", data_dir=cfg.data_dir, use_cache=False,
        )
    assert st_p == "inconclusive"
    assert client.get("/api/media/ast_r16_04_ob").status_code == 404
    monkeypatch.undo()

    # (b) Secondary intact recording B returns incomplete stream hashes (None, None) -> MUST return "inconclusive"!
    def _vhash_fail_b(p: Path, idx: int | None = None) -> tuple[str | None, str | None]:
        if file_sha256(p) == sb_sha:
            return None, None
        return real_vhash(p, idx)

    monkeypatch.setattr(db_mod, "video_stream_hashes", _vhash_fail_b)
    with app.state.db.read() as conn:
        st_v = db_mod.verify_screen_dub_output(
            conn, project_id=prj["id"], output_asset_id="ast_r16_04_ob", media_revision=1,
            spec_source_asset_id="ast_r16_04_sa", data_dir=cfg.data_dir, use_cache=False,
        )
    assert st_v == "inconclusive"
    assert client.get("/api/media/ast_r16_04_ob").status_code == 404
    monkeypatch.undo()


def test_r16_p1_01_abnormal_ffprobe_exit_and_malformed_json_preserve_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Strict TDD regression for P1-R16-01: abnormal nonzero FFprobe exit or malformed JSON sets probe_error=True and preserves release."""
    import uuid
    from fastapi.testclient import TestClient
    from visionflow.api.app import create_app
    from visionflow.config import AppConfig
    from visionflow.db.database import Database
    from visionflow.media import ffmpeg as ff_mod
    from visionflow.media.thumbnails import file_sha256

    valid_mp4 = _make_solid_or_box_mp4(tmp_path / "r16_p1_01_ok.mp4", width=320, height=180, duration=3.0)
    corrupt_mp4 = tmp_path / "r16_p1_01_corrupt.mp4"
    corrupt_mp4.write_bytes(b"NOT_A_VALID_MP4_HEADER_" * 10)

    # Positive control: genuinely corrupt media produces probe_error=False, valid_video=False!
    bad_res = ff_mod.probe_av_streams(corrupt_mp4)
    assert bad_res["valid_video"] is False and bad_res["probe_error"] is False

    # Abnormal nonzero exit codes & malformed JSON MUST set probe_error=True!
    for case_name, fake_cp in (
        ("sigkill_neg", subprocess.CompletedProcess(["ffprobe"], -9, "", "")),
        ("oom_137", subprocess.CompletedProcess(["ffprobe"], 137, "", "Killed")),
        ("mem_err", subprocess.CompletedProcess(["ffprobe"], 1, "", "Cannot allocate memory")),
        ("empty_err", subprocess.CompletedProcess(["ffprobe"], 1, "", "")),
        ("malformed_json", subprocess.CompletedProcess(["ffprobe"], 0, "{truncated", "")),
    ):
        monkeypatch.setattr(ff_mod.subprocess, "run", lambda *a, _cp=fake_cp, **kw: _cp)
        res = ff_mod.probe_av_streams(valid_mp4)
        assert res["probe_error"] is True, f"{case_name} was misclassified as confirmed invalid media!"
    monkeypatch.undo()

    # Verify Database.initialize() preserves durable done release during abnormal FFprobe exit (137)!
    cfg = AppConfig(data_dir=tmp_path / "r16_p1_01_app")
    app = create_app(cfg, start_worker=False)
    client = TestClient(app)
    out_mp4 = _make_solid_or_box_mp4(tmp_path / "r16_p1_01_out.mp4", width=320, height=180, duration=3.0, box_spec="drawbox=x=20:y=20:w=80:h=60:color=yellow@1.0:t=fill")
    prj = client.post("/api/projects", json={"type": "screen_dub", "title": "R16 P1-01"}).json()
    s_rel, o_rel = f"projects/{prj['id']}/source/s.mp4", f"projects/{prj['id']}/outputs/o.mp4"
    s_abs, o_abs = cfg.data_dir / s_rel, cfg.data_dir / o_rel
    s_abs.parent.mkdir(parents=True, exist_ok=True)
    o_abs.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(valid_mp4, s_abs)
    shutil.copy2(out_mp4, o_abs)
    with app.state.db.transaction() as conn:
        app.state.repo.create_asset(asset_id="ast_r16_p101_s", project_id=prj["id"], kind="source_video", role="media", name="s.mp4", mime_type="video/mp4", rel_path=s_rel, sha256=file_sha256(s_abs), size_bytes=s_abs.stat().st_size, conn=conn)
        app.state.repo.create_asset(asset_id="ast_r16_p101_o", project_id=prj["id"], kind="final_video", role="media", name="o.mp4", mime_type="video/mp4", rel_path=o_rel, sha256=file_sha256(o_abs), size_bytes=o_abs.stat().st_size, derived_from_asset_id="ast_r16_p101_s", conn=conn)
        app.state.repo.insert_job(
            {"id": "job_r16_p101", "project_id": prj["id"], "title": "P101", "operation": "screen_dub", "cinema_mode": None, "status": "done", "media_revision": 1, "output_asset_id": "ast_r16_p101_o", "steps": [], "spec": {"source_asset_id": "ast_r16_p101_s"}, "shots": [], "dispatch_id": str(uuid.uuid4())},
            conn,
        )
    monkeypatch.setattr(ff_mod.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(["ffprobe"], 137, "", "Killed"))
    ff_mod._PROBE_CACHE.clear()
    Database(cfg.db_path, data_dir=cfg.data_dir).initialize()
    with app.state.db.read() as conn:
        row = conn.execute("SELECT status, output_asset_id, media_revision FROM jobs WHERE id = 'job_r16_p101'").fetchone()
    assert row["status"] == "done" and row["output_asset_id"] == "ast_r16_p101_o" and row["media_revision"] == 1
    monkeypatch.undo()
    ff_mod._PROBE_CACHE.clear()


def test_r16_p1_02_transient_source_probe_failure_preserves_dub_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Strict TDD regression for P1-R16-02: transient source-probe error must NOT discard manually edited dub_plan."""
    import uuid
    from fastapi.testclient import TestClient
    from visionflow.api.app import create_app
    from visionflow.config import AppConfig
    from visionflow.media import ffmpeg as ff_mod
    from visionflow.media.thumbnails import file_sha256

    cfg = AppConfig(data_dir=tmp_path / "r16_p1_02_app")
    app = create_app(cfg, start_worker=False)
    client = TestClient(app)

    src_mp4 = _make_solid_or_box_mp4(tmp_path / "r16_p1_02_src.mp4", width=320, height=180, duration=4.0)
    prj = client.post("/api/projects", json={"type": "screen_dub", "title": "R16 P1-02"}).json()
    s_rel = f"projects/{prj['id']}/source/src.mp4"
    s_abs = cfg.data_dir / s_rel
    s_abs.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_mp4, s_abs)
    src_sha = file_sha256(s_abs)
    edited_plan = {
        "source_asset_id": "ast_r16_p102_s",
        "source_url": "/api/media/ast_r16_p102_s",
        "source_sha256": src_sha,
        "source_duration_sec": 4.0,
        "source_width": 320,
        "source_height": 180,
        "source_fps": 24.0,
        "context": "Manual Review",
        "voice": "zh-CN-XiaoxiaoNeural",
        "locale": "zh-CN",
        "show_hud": False,
        "privacy_items": [{"id": "pm1", "label": "Manual Mask", "action": "mosaic", "start_sec": 0.2, "end_sec": 2.5, "x": 0.1, "y": 0.1, "width": 0.4, "height": 0.3}],
        "cuts": [{"start_sec": 3.0, "end_sec": 3.5}],
        "steps": [{"id": "st1", "title": "Manual Step", "narration": "Keep my careful narration.", "start_sec": 0.0, "end_sec": 2.8}],
    }
    with app.state.db.transaction() as conn:
        app.state.repo.create_asset(asset_id="ast_r16_p102_s", project_id=prj["id"], kind="source_video", role="media", name="src.mp4", mime_type="video/mp4", rel_path=s_rel, sha256=src_sha, size_bytes=s_abs.stat().st_size, conn=conn)
        app.state.repo.insert_job(
            {
                "id": "job_r16_p102", "project_id": prj["id"], "title": "ReviewKeep", "operation": "screen_dub",
                "cinema_mode": None, "status": "awaiting_review", "active_node": "review", "progress": 50,
                "stage_code": "AWAITING_REVIEW", "steps": [], "spec": {"source_asset_id": "ast_r16_p102_s"},
                "shots": [], "dub_plan": edited_plan, "dispatch_id": str(uuid.uuid4()),
            },
            conn,
        )

    # Simulate transient FFprobe failure
    monkeypatch.setattr(ff_mod.subprocess, "run", lambda *a, **kw: (_ for _ in ()).throw(subprocess.TimeoutExpired(cmd=["ffprobe"], timeout=30)))
    ff_mod._PROBE_CACHE.clear()

    # 1. Startup convergence MUST NOT discard awaiting_review or dub_plan!
    app.state.worker.converge_orphaned_jobs(startup=True)
    raw_after_boot = app.state.repo.get_job_raw("job_r16_p102")
    assert raw_after_boot is not None and raw_after_boot["status"] == "awaiting_review"
    assert raw_after_boot["dub_plan"] == edited_plan

    # 2. PUT /dub-review MUST return 503 MEDIA_PROBE_FAILED without wiping dub_plan!
    r_put = client.put(
        "/api/jobs/job_r16_p102/dub-review",
        json={
            "expected_state_revision": raw_after_boot["state_revision"],
            "context": "Manual Review", "voice": "zh-CN-XiaoxiaoNeural", "locale": "zh-CN", "show_hud": False,
            "privacy_items": edited_plan["privacy_items"], "cuts": edited_plan["cuts"], "steps": edited_plan["steps"],
        },
    )
    assert r_put.status_code == 503 and r_put.json()["code"] == "MEDIA_PROBE_FAILED"
    raw_after_put = app.state.repo.get_job_raw("job_r16_p102")
    assert raw_after_put is not None and raw_after_put["status"] == "awaiting_review" and raw_after_put["dub_plan"] == edited_plan

    # 3. POST /dub-render MUST return 503 MEDIA_PROBE_FAILED without wiping dub_plan!
    r_ren = client.post(
        "/api/jobs/job_r16_p102/dub-render",
        json={"request_id": str(uuid.uuid4()), "expected_state_revision": raw_after_put["state_revision"]},
    )
    assert r_ren.status_code == 503 and r_ren.json()["code"] == "MEDIA_PROBE_FAILED"
    raw_after_ren = app.state.repo.get_job_raw("job_r16_p102")
    assert raw_after_ren is not None and raw_after_ren["status"] == "awaiting_review" and raw_after_ren["dub_plan"] == edited_plan

    # 4. Also verify a failed job with valid dub_plan is NOT downgraded to destructive 'reanalyze' while probe errors!
    app.state.repo.update_job_fields("job_r16_p102", {"status": "failed", "error_code": "TTS_FAILED", "failed_stage": "audio"})
    assert client.get("/api/jobs/job_r16_p102").json()["resume_mode"] is None
    app.state.repo.update_job_fields("job_r16_p102", {"status": "awaiting_review", "error_code": None, "failed_stage": None})
    raw_after_ren = app.state.repo.get_job_raw("job_r16_p102")
    assert raw_after_ren is not None

    # Once transient failure clears, PUT /dub-review succeeds!
    monkeypatch.undo()
    ff_mod._PROBE_CACHE.clear()
    r_ok = client.put(
        "/api/jobs/job_r16_p102/dub-review",
        json={
            "expected_state_revision": raw_after_ren["state_revision"],
            "context": "Manual Review", "voice": "zh-CN-XiaoxiaoNeural", "locale": "zh-CN", "show_hud": False,
            "privacy_items": edited_plan["privacy_items"], "cuts": edited_plan["cuts"], "steps": edited_plan["steps"],
        },
    )
    assert r_ok.status_code == 200


def test_r16_p1_03_unrelated_recording_io_error_does_not_invalidate_release_a(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Strict TDD regression for P1-R16-03: OSError hashing unrelated recording B must not invalidate authenticated release A."""
    import uuid
    from fastapi.testclient import TestClient
    from visionflow.api.app import create_app
    from visionflow.config import AppConfig
    from visionflow.db import database as db_mod
    from visionflow.media.thumbnails import file_sha256

    cfg = AppConfig(data_dir=tmp_path / "r16_p1_03_app")
    app = create_app(cfg, start_worker=False)
    client = TestClient(app)

    rec_a = _make_solid_or_box_mp4(tmp_path / "r16_p103_a.mp4", width=320, height=180, duration=3.0, box_spec="drawbox=x=10:y=10:w=80:h=60:color=blue@1.0:t=fill")
    rec_b = _make_solid_or_box_mp4(tmp_path / "r16_p103_b.mp4", width=320, height=180, duration=3.0, box_spec="drawbox=x=80:y=30:w=80:h=60:color=red@1.0:t=fill")
    out_a = _make_solid_or_box_mp4(tmp_path / "r16_p103_out.mp4", width=320, height=180, duration=3.0, box_spec="drawbox=x=50:y=60:w=80:h=60:color=green@1.0:t=fill")
    prj = client.post("/api/projects", json={"type": "screen_dub", "title": "R16 P1-03"}).json()
    sa_rel, sb_rel, oa_rel = f"projects/{prj['id']}/source/sa.mp4", f"projects/{prj['id']}/source/sb.mp4", f"projects/{prj['id']}/outputs/oa.mp4"
    sa_abs, sb_abs, oa_abs = cfg.data_dir / sa_rel, cfg.data_dir / sb_rel, cfg.data_dir / oa_rel
    for p, src in ((sa_abs, rec_a), (sb_abs, rec_b), (oa_abs, out_a)):
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, p)
    with app.state.db.transaction() as conn:
        app.state.repo.create_asset(asset_id="ast_r16_p103_sa", project_id=prj["id"], kind="source_video", role="media", name="sa.mp4", mime_type="video/mp4", rel_path=sa_rel, sha256=file_sha256(sa_abs), size_bytes=sa_abs.stat().st_size, conn=conn)
        app.state.repo.create_asset(asset_id="ast_r16_p103_sb", project_id=prj["id"], kind="source_video", role="media", name="sb.mp4", mime_type="video/mp4", rel_path=sb_rel, sha256=file_sha256(sb_abs), size_bytes=sb_abs.stat().st_size, conn=conn)
        app.state.repo.create_asset(asset_id="ast_r16_p103_oa", project_id=prj["id"], kind="final_video", role="media", name="oa.mp4", mime_type="video/mp4", rel_path=oa_rel, sha256=file_sha256(oa_abs), size_bytes=oa_abs.stat().st_size, derived_from_asset_id="ast_r16_p103_sa", conn=conn)
        app.state.repo.insert_job(
            {"id": "job_r16_p103", "project_id": prj["id"], "title": "P103", "operation": "screen_dub", "cinema_mode": None, "status": "done", "media_revision": 1, "output_asset_id": "ast_r16_p103_oa", "steps": [], "spec": {"source_asset_id": "ast_r16_p103_sa"}, "shots": [], "dispatch_id": str(uuid.uuid4())},
            conn,
        )

    real_sha = db_mod.file_sha256
    sb_res = sb_abs.resolve()

    def _err_on_b(p: Path) -> str:
        if Path(p).resolve() == sb_res:
            raise PermissionError("Simulated I/O error on unrelated recording B")
        return real_sha(p)

    monkeypatch.setattr(db_mod, "file_sha256", _err_on_b)
    monkeypatch.setattr(db_mod, "file_sha256_cached", _err_on_b)
    with app.state.db.read() as conn:
        st_a = db_mod.verify_screen_dub_output(
            conn, project_id=prj["id"], output_asset_id="ast_r16_p103_oa", media_revision=1,
            spec_source_asset_id="ast_r16_p103_sa", data_dir=cfg.data_dir, use_cache=False,
        )
    assert st_a != "mismatch", "Unrelated recording B OSError invalidated release A!"
    db_mod.Database(cfg.db_path, data_dir=cfg.data_dir).initialize()
    with app.state.db.read() as conn:
        rj = conn.execute("SELECT status, output_asset_id FROM jobs WHERE id = 'job_r16_p103'").fetchone()
    assert rj["status"] == "done" and rj["output_asset_id"] == "ast_r16_p103_oa"
    monkeypatch.undo()


def test_r16_p1_04_null_dialogue_timestamps_quarantined_without_crashing_migration(tmp_path: Path) -> None:
    """Strict TDD regression for P1-R16-04: explicit start_sec: null / end_sec: null must not crash compile_reel_prompt or migration."""
    from visionflow.api.app import create_app
    from visionflow.config import AppConfig
    from visionflow.jobs.state_machine import project_job_public
    from visionflow.migrate import migrate_legacy_data

    leg_dir = tmp_path / "leg_r16_p1_04"
    leg_dir.mkdir()
    (leg_dir / "jobs_index.json").write_text(
        json.dumps([
            {
                "id": "leg_r16_null_ts",
                "operation": "new_film",
                "status": "failed",
                "error_code": "PROVIDER_TIMEOUT",
                "duration": 4,
                "blueprint": {
                    "title": "NullTS",
                    "synopsis": "S",
                    "reels": [
                        {
                            "reel": 1, "duration_sec": 4,
                            "dialogue": [{"speaker": "Hero", "text": "Hello", "start_sec": None, "end_sec": None}],
                        }
                    ],
                },
                "shots": [{"reel": 1, "duration_sec": 4, "submission_phase": "submitted", "muse_task_id": "t_nts", "generation_fingerprint": "fp_nts"}],
            },
            {
                "id": "leg_r16_ok_after_null_ts",
                "operation": "new_film",
                "status": "failed",
                "error_code": "PROVIDER_RATE_LIMITED",
                "duration": 8,
                "script": "Independent healthy job.",
                "shots": [],
            },
        ]),
        encoding="utf-8",
    )
    mig_out = tmp_path / "mig_r16_p1_04"
    rep = migrate_legacy_data(leg_dir, mig_out)
    assert rep["jobs"] == 2
    app_m = create_app(AppConfig(data_dir=mig_out), start_worker=False)
    j_nts = app_m.state.repo.get_job_raw("leg_r16_null_ts")
    assert j_nts is not None and j_nts["spec"].get("reconciliation_required") is True
    assert project_job_public(j_nts)["resume_mode"] is None
    j_ok = app_m.state.repo.get_job_raw("leg_r16_ok_after_null_ts")
    assert j_ok is not None and project_job_public(j_ok)["resume_mode"] == "generate_remaining"


def test_r16_p1_05_legacy_v1_null_binding_preserved_across_inconclusive_startup_and_v2_publish(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Strict TDD regression for P1-R16-05: legacy v1 with NULL derived_from_asset_id after inconclusive startup stays playable once v2 publishes."""
    import uuid
    from fastapi.testclient import TestClient
    from visionflow.api.app import create_app
    from visionflow.config import AppConfig
    from visionflow.db.database import Database
    from visionflow.media import ffmpeg as ff_mod
    from visionflow.media.thumbnails import file_sha256

    cfg = AppConfig(data_dir=tmp_path / "r16_p1_05_app")
    app = create_app(cfg, start_worker=False)
    client = TestClient(app)

    src_mp4 = _make_solid_or_box_mp4(tmp_path / "r16_p105_s.mp4", width=320, height=180, duration=3.0, box_spec="drawbox=x=10:y=10:w=80:h=60:color=blue@1.0:t=fill")
    v1_mp4 = _make_solid_or_box_mp4(tmp_path / "r16_p105_v1.mp4", width=320, height=180, duration=3.0, box_spec="drawbox=x=80:y=30:w=80:h=60:color=red@1.0:t=fill")
    v2_mp4 = _make_solid_or_box_mp4(tmp_path / "r16_p105_v2.mp4", width=320, height=180, duration=3.0, box_spec="drawbox=x=50:y=70:w=80:h=60:color=green@1.0:t=fill")

    prj = client.post("/api/projects", json={"type": "screen_dub", "title": "R16 P1-05 Legacy V1"}).json()
    s_rel, v1_rel = f"projects/{prj['id']}/source/s.mp4", f"projects/{prj['id']}/outputs/v1.mp4"
    s_abs, v1_abs = cfg.data_dir / s_rel, cfg.data_dir / v1_rel
    s_abs.parent.mkdir(parents=True, exist_ok=True)
    v1_abs.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_mp4, s_abs)
    shutil.copy2(v1_mp4, v1_abs)
    s_sha = file_sha256(s_abs)

    disp_id = str(uuid.uuid4())
    plan = {
        "source_asset_id": "ast_r16_p105_s", "source_url": "/api/media/ast_r16_p105_s", "source_sha256": s_sha,
        "source_duration_sec": 3.0, "source_width": 320, "source_height": 180, "source_fps": 24.0,
        "context": "Demo", "voice": "zh-CN-XiaoxiaoNeural", "locale": "zh-CN", "show_hud": False,
        "privacy_items": [], "cuts": [], "steps": [{"id": "s1", "title": "S1", "narration": "Hi", "start_sec": 0.0, "end_sec": 2.5}],
    }
    with app.state.db.transaction() as conn:
        app.state.repo.create_asset(asset_id="ast_r16_p105_s", project_id=prj["id"], kind="source_video", role="media", name="s.mp4", mime_type="video/mp4", rel_path=s_rel, sha256=s_sha, size_bytes=s_abs.stat().st_size, conn=conn)
        # Legacy v1 with derived_from_asset_id=NULL!
        app.state.repo.create_asset(asset_id="ast_r16_p105_v1", project_id=prj["id"], kind="final_video", role="media", name="v1.mp4", mime_type="video/mp4", rel_path=v1_rel, sha256=file_sha256(v1_abs), size_bytes=v1_abs.stat().st_size, derived_from_asset_id=None, conn=conn)
        app.state.repo.insert_job(
            {
                "id": "job_r16_p105", "project_id": prj["id"], "title": "LegacyV1", "operation": "screen_dub",
                "cinema_mode": None, "status": "done", "media_revision": 1, "output_asset_id": "ast_r16_p105_v1",
                "steps": [], "spec": {"source_asset_id": "ast_r16_p105_s"}, "shots": [], "dub_plan": plan, "dispatch_id": disp_id,
            },
            conn,
        )
        # Ensure legacy state has NO publication record yet (pre-upgrade DB!)
        conn.execute("DELETE FROM screen_dub_publications WHERE asset_id = 'ast_r16_p105_v1'") if conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='screen_dub_publications'").fetchone() else None

    # 1. Startup runs while FFprobe fails transiently -> v1 gets NO backfill during inconclusive startup!
    monkeypatch.setattr(ff_mod.subprocess, "run", lambda *a, **kw: (_ for _ in ()).throw(subprocess.TimeoutExpired(cmd=["ffprobe"], timeout=30)))
    ff_mod._PROBE_CACHE.clear()
    Database(cfg.db_path, data_dir=cfg.data_dir).initialize()
    monkeypatch.undo()
    ff_mod._PROBE_CACHE.clear()

    # 2. Recovery: publish v2 through real JobWorker._publish_output_video()!
    with app.state.db.transaction() as conn:
        conn.execute("UPDATE jobs SET worker_owner = ?, dispatch_id = ? WHERE id = 'job_r16_p105'", (app.state.worker.owner_id, disp_id))
    fresh_j = app.state.repo.get_job_raw("job_r16_p105")
    assert fresh_j is not None
    done_v2 = app.state.worker._publish_output_video(
        fresh_j,
        disp_id,
        {"output_path": str(v2_mp4), "width": 320, "height": 180, "duration_sec": 3.0},
        steps=[],
        expected_source_sha256=s_sha,
        expected_source_asset_id="ast_r16_p105_s",
    )
    v2_aid = done_v2["output_asset_id"]
    assert v2_aid and v2_aid != "ast_r16_p105_v1"

    # Both v2 AND previously published pinned v1 MUST remain playable (200 & Range 206)!
    assert client.get(f"/api/media/{v2_aid}").status_code == 200
    assert client.get("/api/media/ast_r16_p105_v1").status_code == 200
    assert client.get("/api/media/ast_r16_p105_v1", headers={"Range": "bytes=0-31"}).status_code == 206















