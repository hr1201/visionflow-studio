from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest


def _make_test_mp4(path: Path, duration: float = 4.0, width: int = 640, height: int = 360, with_audio: bool = True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", f"color=c=0x162032:s={width}x{height}:r=24:d={duration:.2f}",
    ]
    if with_audio:
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency=440:duration={duration:.2f}"])
    cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast"])
    if with_audio:
        cmd.extend(["-c:a", "aac", "-shortest"])
    cmd.append(str(path))
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == 0, f"ffmpeg failed: {proc.stderr}"
    return path


def test_reel_planning_batch_splitting_and_dialogue_sanitization() -> None:
    from visionflow.cinema.planner import generate_cinema_blueprint
    from visionflow.cinema.prompt_compiler import compile_reel_prompt, compute_reel_fingerprint
    from visionflow.cinema.spec import parse_batch_scripts, plan_reel_durations

    # (a) 4..90s reel plans
    p10 = plan_reel_durations(10)
    assert [(r["duration_sec"], r["mode"]) for r in p10] == [(10, "generate")]

    p30 = plan_reel_durations(30)
    assert [(r["duration_sec"], r["mode"]) for r in p30] == [(30, "generate")]

    p45 = plan_reel_durations(45)
    assert [(r["duration_sec"], r["mode"]) for r in p45] == [(25, "generate"), (20, "extend")]

    p75 = plan_reel_durations(75)
    assert len(p75) == 3
    assert sum(r["duration_sec"] for r in p75) == 75
    assert [r["mode"] for r in p75] == ["generate", "extend", "extend"]
    assert all(4 <= r["duration_sec"] <= 30 for r in p75)

    p90 = plan_reel_durations(90)
    assert [(r["duration_sec"], r["mode"]) for r in p90] == [(30, "generate"), (30, "extend"), (30, "extend")]

    # Classic storyboard_i2v uses generate for every reel
    p45_legacy = plan_reel_durations(45, cinema_mode="storyboard_i2v")
    assert all(r["mode"] == "generate" for r in p45_legacy)

    # Batch splitting strictly on --- lines
    assert parse_batch_scripts("Film 1\n---\nFilm 2", batch=False) == ["Film 1\n---\nFilm 2"]
    assert parse_batch_scripts("Film 1\n\nStill film 1\n---\n\n  ---  \nFilm 2\n---\n", batch=True) == [
        "Film 1\n\nStill film 1",
        "Film 2",
    ]
    assert parse_batch_scripts("---\n  \n---", batch=True) == []

    # (b) Six-layer template fallback + dialogue separation & deletion of BOTH cues
    fake_gemini = MagicMock()
    fake_gemini.call_json.side_effect = RuntimeError("no gemini")
    fake_video = MagicMock()
    fake_video.chat_json.side_effect = RuntimeError("no llm")

    settings = {
        "title": "Rain Station",
        "script": '雨夜站台，女主抬头轻声说：“我一直在等你。” 男主停步轻声问"你还记得我吗？" 列车缓缓进站。',
        "duration_sec": 12,
        "aspect_ratio": "16:9",
        "director_preset": "auto",
        "style_bible": "35mm noir rain",
        "protagonist": "Woman in trench coat",
        "character_asset_id": None,
        "scene_asset_id": None,
        "cinema_mode": "native_extend",
        "locale": "zh-CN",
    }
    bp, writer_used, is_fallback, writer_note = generate_cinema_blueprint(settings, fake_gemini, fake_video)
    assert writer_used == "template"
    assert is_fallback is True
    assert writer_note
    assert len(bp["reels"]) == 1
    reel = bp["reels"][0]
    for layer in ("subject", "environment", "action", "camera", "lighting", "sound"):
        assert layer in reel and isinstance(reel[layer], str)
    extracted_texts = [d["text"] for d in reel["dialogue"]]
    assert "我一直在等你。" in extracted_texts
    assert "你还记得我吗？" in extracted_texts

    # Deleting dialogue from approved blueprint MUST leave zero leaked spoken lines!
    reel_no_dialogue = {**reel, "dialogue": []}
    compiled_silent = compile_reel_prompt(reel_no_dialogue, settings, is_extend=False, from_approved_bp=True)
    assert "我一直在等你" not in compiled_silent
    assert "你还记得我吗" not in compiled_silent
    assert "Strictly no spoken dialogue" in compiled_silent

    # Two-decimal 4.01 vs 4.04 timing changes compiled prompt & fingerprint!
    reel_t1 = {**reel, "dialogue": [{"start_sec": 4.01, "end_sec": 6.50, "speaker": "A", "text": "我一直在等你。"}]}
    reel_t2 = {**reel, "dialogue": [{"start_sec": 4.04, "end_sec": 6.50, "speaker": "A", "text": "我一直在等你。"}]}
    p1 = compile_reel_prompt(reel_t1, settings, is_extend=False, from_approved_bp=True)
    p2 = compile_reel_prompt(reel_t2, settings, is_extend=False, from_approved_bp=True)
    assert "[004.01s-006.50s]" in p1
    assert "[004.04s-006.50s]" in p2
    assert compute_reel_fingerprint(p1, 12, "16:9", False) != compute_reel_fingerprint(p2, 12, "16:9", False)

    # (c) Non-frame-0 @Image1 identity lock combined with @Video1 extend framing
    p_ext_ref = compile_reel_prompt(reel_t1, settings, is_extend=True, ref_image_role="character", from_approved_bp=True)
    assert "@Video1" in p_ext_ref
    assert "@Image1" in p_ext_ref
    assert "do not reproduce the reference photo as frame zero" in p_ext_ref.lower()


def test_ffmpeg_timeline_geometry_corrupt_rejection_and_ass_subtitles(tmp_path: Path) -> None:
    from visionflow.media.ffmpeg import probe_av_streams, render_native_cinema_film, resolve_native_reel_timeline
    from visionflow.media.subtitles import build_dialogue_ass, collect_dialogue_events, sec_to_ass

    # ASS centisecond carry rounding & escaping
    assert sec_to_ass(59.996) == "0:01:00.00"
    assert sec_to_ass(0.0) == "0:00:00.00"

    # Corrupt MP4 rejected strictly
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not a real mp4 file at all")
    bad_info = probe_av_streams(corrupt)
    assert bad_info["valid_video"] is False

    # Cumulative extend prefix trimming: Reel 1 = 4s, Reel 2 cumulative = 8s (ref 4s + new 4s) -> final = 8s (NOT 12s!)
    r1 = _make_test_mp4(tmp_path / "r1.mp4", duration=4.0, width=640, height=360)
    r2 = _make_test_mp4(tmp_path / "r2.mp4", duration=8.0, width=640, height=360)
    shots = [
        {
            "reel": 1,
            "duration_sec": 4,
            "is_extend": False,
            "clip_file": str(r1),
            "dialogue": [{"start_sec": 1.0, "end_sec": 9.9, "speaker": "A", "text": r"Hello {world}\test"}],
        },
        {
            "reel": 2,
            "duration_sec": 4,
            "is_extend": True,
            "extend_ref_duration": 4.0,
            "clip_file": str(r2),
            "dialogue": [{"start_sec": 0.5, "end_sec": 2.5, "speaker": "B", "text": "Second reel line"}],
        },
    ]
    timeline = resolve_native_reel_timeline(shots)
    assert timeline[0]["is_cumulative"] is False
    assert timeline[1]["is_cumulative"] is True
    assert abs(timeline[1]["trim_start"] - 4.0) < 0.25
    assert abs(timeline[1]["seg_dur"] - 4.0) < 0.35

    # Clamped dialogue events & ASS escaping
    events = collect_dialogue_events(timeline)
    assert len(events) == 2
    assert events[0][1] <= timeline[0]["seg_dur"] + 0.01  # Clamped to reel 1 end!
    ass_path = tmp_path / "subs.ass"
    build_dialogue_ass(events, "21:9", ass_path)
    ass_txt = ass_path.read_text(encoding="utf-8")
    assert "PlayResX: 2016" in ass_txt and "PlayResY: 864" in ass_txt
    assert "{world}" not in ass_txt  # Escaped!

    # 21:9 geometry enforces exact 2016x864 and deduplicated ~8s duration
    out_219 = tmp_path / "film_219.mp4"
    res_219 = render_native_cinema_film(tmp_path / "w219", "21:9", timeline, out_219, dialogue_events=events)
    info_219 = probe_av_streams(out_219)
    assert info_219["valid_video"] is True
    assert (info_219["width"], info_219["height"]) == (2016, 864)
    assert 7.0 <= info_219["duration"] <= 9.2
    assert res_219["duration_sec"] == pytest.approx(info_219["duration"], abs=0.2)

    # 3:4 portrait geometry preserves 3:4 aspect (1080x1440 or matching portrait)
    r_port = _make_test_mp4(tmp_path / "r_port.mp4", duration=4.0, width=540, height=720)
    tl_34 = resolve_native_reel_timeline([{"reel": 1, "duration_sec": 4, "is_extend": False, "clip_file": str(r_port), "dialogue": []}])
    out_34 = tmp_path / "film_34.mp4"
    render_native_cinema_film(tmp_path / "w34", "3:4", tl_34, out_34)
    info_34 = probe_av_streams(out_34)
    assert info_34["valid_video"] is True
    assert info_34["height"] > info_34["width"]
    assert abs((info_34["width"] / info_34["height"]) - 0.75) < 0.02


def test_zero_duplicate_billing_checkpoints_resume_boundaries_and_legacy_and_sequel(tmp_path: Path) -> None:
    from visionflow.cinema.legacy_runner import execute_legacy_cinema_job
    from visionflow.cinema.native_runner import CinemaExecutionError, evaluate_resume_mode, execute_native_cinema_job
    from visionflow.cinema.sequel import isolate_parent_media
    from visionflow.media.ffmpeg import probe_av_streams
    from visionflow.media.thumbnails import file_sha256
    from visionflow.providers.video_api import VideoSubmissionAmbiguousError, VideoTaskExpiredError

    clip1_src = _make_test_mp4(tmp_path / "src_clip1.mp4", duration=4.0, width=640, height=360)
    clip2_src = _make_test_mp4(tmp_path / "src_clip2.mp4", duration=4.0, width=640, height=360)

    settings = {
        "title": "Billing Guard Film",
        "script": "Two reel noir test.",
        "duration_sec": 45,
        "aspect_ratio": "16:9",
        "director_preset": "auto",
        "style_bible": "noir",
        "protagonist": "detective",
        "character_asset_id": None,
        "scene_asset_id": None,
        "cinema_mode": "native_extend",
        "locale": "zh-CN",
    }
    blueprint = {
        "title": "Billing Guard Film",
        "synopsis": "Two reels",
        "reels": [
            {"reel": 1, "duration_sec": 25, "subject": "detective", "environment": "alley", "action": "walks", "camera": "track", "lighting": "neon", "sound": "rain", "dialogue": []},
            {"reel": 2, "duration_sec": 20, "subject": "detective", "environment": "bridge", "action": "stops", "camera": "push", "lighting": "fog", "sound": "wind", "dialogue": []},
        ],
    }

    # 1. Network ambiguity on submit -> needs_reconciliation, single POST, zero auto-retry, resume_mode=None
    submit_count = 0
    provider = MagicMock()
    def _ambig_submit(**kwargs):
        nonlocal submit_count
        submit_count += 1
        raise VideoSubmissionAmbiguousError("503 ambiguous")
    provider.submit_video.side_effect = _ambig_submit

    internal_state: dict[str, Any] = {"shots": []}
    with pytest.raises(CinemaExecutionError) as ei:
        execute_native_cinema_job(
            work_dir=tmp_path / "job1",
            settings=settings,
            blueprint=blueprint,
            internal_state=internal_state,
            video_provider=provider,
            on_checkpoint=lambda st: None,
        )
    assert ei.value.error_code == "NEEDS_RECONCILIATION"
    assert submit_count == 1
    assert internal_state["shots"][0]["submission_phase"] == "needs_reconciliation"
    assert evaluate_resume_mode("failed", "cinema", internal_state) is None

    # Protected phase evaluated BEFORE fingerprint mismatch! Changing prompt still refuses resubmit!
    blueprint_changed = {**blueprint, "reels": [{**blueprint["reels"][0], "action": "runs fast"}, blueprint["reels"][1]]}
    with pytest.raises(CinemaExecutionError) as ei2:
        execute_native_cinema_job(
            work_dir=tmp_path / "job1",
            settings=settings,
            blueprint=blueprint_changed,
            internal_state=internal_state,
            video_provider=provider,
            selected_resume_mode="generate_remaining",
            on_checkpoint=lambda st: None,
        )
    assert ei2.value.error_code == "NEEDS_RECONCILIATION"
    assert submit_count == 1  # Still ZERO extra POST!

    # 2. Polling 404 -> task_expired preserving muse_task_id
    state_poll: dict[str, Any] = {
        "shots": [
            {"reel": 1, "duration_sec": 25, "is_extend": False, "submission_phase": "submitted", "muse_task_id": "task_exp_1"},
            {"reel": 2, "duration_sec": 20, "is_extend": True, "submission_phase": "unsubmitted", "muse_task_id": ""},
        ]
    }
    assert evaluate_resume_mode("failed", "cinema", state_poll) == "poll_existing"
    provider_exp = MagicMock()
    provider_exp.poll_video.side_effect = VideoTaskExpiredError("404 gone")
    with pytest.raises(CinemaExecutionError) as ei_exp:
        execute_native_cinema_job(
            work_dir=tmp_path / "job_exp",
            settings=settings,
            blueprint=blueprint,
            internal_state=state_poll,
            video_provider=provider_exp,
            selected_resume_mode="poll_existing",
            on_checkpoint=lambda st: None,
        )
    assert ei_exp.value.error_code == "TASK_EXPIRED"
    assert state_poll["shots"][0]["submission_phase"] == "task_expired"
    assert state_poll["shots"][0]["muse_task_id"] == "task_exp_1"
    provider_exp.submit_video.assert_not_called()

    # 3. poll_existing succeeds on reel 1 (atomic full-state commit clearing muse_task_id & video_fallback=False),
    #    then hits unsubmitted reel 2 -> MUST fail with RESUME_MODE_BOUNDARY and ZERO submit_video calls!
    state_boundary: dict[str, Any] = {
        "shots": [
            {"reel": 1, "duration_sec": 25, "is_extend": False, "submission_phase": "submitted", "muse_task_id": "task_ok_1", "video_fallback": True},
            {"reel": 2, "duration_sec": 20, "is_extend": True, "submission_phase": "unsubmitted", "muse_task_id": ""},
        ]
    }
    provider_b = MagicMock()
    provider_b.poll_video.return_value = {"id": "task_ok_1", "status": "completed", "progress": 100, "video_url": None, "error": ""}
    def _dl_r1(tid, dest, **kw):
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(clip1_src, dest)
        return dest
    provider_b.download_video.side_effect = _dl_r1

    with pytest.raises(CinemaExecutionError) as ei_bnd:
        execute_native_cinema_job(
            work_dir=tmp_path / "job_bnd",
            settings=settings,
            blueprint=blueprint,
            internal_state=state_boundary,
            video_provider=provider_b,
            selected_resume_mode="poll_existing",
            on_checkpoint=lambda st: None,
        )
    assert ei_bnd.value.error_code == "RESUME_MODE_BOUNDARY"
    provider_b.submit_video.assert_not_called()
    # Reel 1 atomically committed:
    s0 = state_boundary["shots"][0]
    assert s0["submission_phase"] == "committed"
    assert s0["muse_task_id"] == ""
    assert s0["completed_task_id"] == "task_ok_1"
    assert s0["video_ok"] is True
    assert s0["video_fallback"] is False
    assert s0["clip_digest"] == file_sha256(Path(s0["clip_file"]))
    # Now resume_mode automatically becomes generate_remaining (for reel 2 only)!
    assert evaluate_resume_mode("failed", "cinema", state_boundary) == "generate_remaining"

    # 4. render_only fail-closed when clip_digest tampered
    c2_dest = tmp_path / "job_bnd" / "clip_02.mp4"
    shutil.copy2(clip2_src, c2_dest)
    state_render = {
        "shots": [
            dict(s0),
            {
                "reel": 2, "duration_sec": 20, "is_extend": True,
                "submission_phase": "committed", "muse_task_id": "", "completed_task_id": "task_ok_2",
                "video_ok": True, "video_fallback": False,
                "clip_file": str(c2_dest), "clip_digest": "0" * 64,  # tampered digest!
            },
        ]
    }
    provider_ro = MagicMock()
    with pytest.raises(CinemaExecutionError) as ei_ro:
        execute_native_cinema_job(
            work_dir=tmp_path / "job_bnd",
            settings=settings,
            blueprint=blueprint,
            internal_state=state_render,
            video_provider=provider_ro,
            selected_resume_mode="render_only",
            on_checkpoint=lambda st: None,
        )
    assert ei_ro.value.error_code == "CHECKPOINT_INVALID"
    provider_ro.submit_video.assert_not_called()

    # 5. Legacy storyboard_i2v: checkpoint protection & repeated render_only recovery = 0 video POSTs
    leg_clip1 = tmp_path / "leg_job" / "clip_01.mp4"
    leg_clip1.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(clip1_src, leg_clip1)
    leg_state: dict[str, Any] = {
        "shots": [
            {
                "reel": 1, "duration_sec": 8, "is_extend": False,
                "submission_phase": "committed", "muse_task_id": "", "completed_task_id": "leg_t1",
                "video_ok": True, "video_fallback": False,
                "clip_file": str(leg_clip1), "clip_digest": file_sha256(leg_clip1),
            }
        ]
    }
    leg_bp = {"title": "Legacy Film", "synopsis": "", "reels": [{**blueprint["reels"][0], "duration_sec": 8}]}
    leg_settings = {**settings, "duration_sec": 8, "cinema_mode": "storyboard_i2v"}
    provider_leg = MagicMock()
    leg_res = execute_legacy_cinema_job(
        work_dir=tmp_path / "leg_job",
        settings=leg_settings,
        blueprint=leg_bp,
        internal_state=leg_state,
        video_provider=provider_leg,
        selected_resume_mode="render_only",
        on_checkpoint=lambda st: None,
    )
    provider_leg.submit_video.assert_not_called()
    provider_leg.generate_image.assert_not_called()
    assert Path(leg_res["output_path"]).is_file()
    assert probe_av_streams(Path(leg_res["output_path"]))["valid_video"] is True

    # 6. Immutable sequel parent isolation: deleting parent file after isolation still renders full parent + extension!
    parent_orig = _make_test_mp4(tmp_path / "parent_orig.mp4", duration=4.0, width=640, height=360)
    isolated = isolate_parent_media(parent_orig, tmp_path / "sequel_job" / "parent_isolated.mp4")
    parent_orig.unlink()  # Delete parent!
    assert isolated.is_file()
    seq_state: dict[str, Any] = {
        "parent_isolated_file": str(isolated),
        "shots": [
            {
                "reel": 1, "duration_sec": 4, "is_extend": True, "extend_ref_duration": 4.0,
                "submission_phase": "committed", "muse_task_id": "", "completed_task_id": "seq_t1",
                "video_ok": True, "video_fallback": False,
                "clip_file": str(clip2_src), "clip_digest": file_sha256(clip2_src),
            }
        ],
    }
    seq_bp = {"title": "Sequel Film", "synopsis": "", "reels": [{**blueprint["reels"][0], "duration_sec": 4}]}
    seq_res = execute_native_cinema_job(
        work_dir=tmp_path / "sequel_job",
        settings={**settings, "duration_sec": 4},
        blueprint=seq_bp,
        internal_state=seq_state,
        video_provider=MagicMock(),
        is_sequel=True,
        selected_resume_mode="render_only",
        on_checkpoint=lambda st: None,
    )
    seq_info = probe_av_streams(Path(seq_res["output_path"]))
    assert seq_info["valid_video"] is True
    assert 7.2 <= seq_info["duration"] <= 8.8  # Full 4s parent + 4s extension!


def test_worker_uses_production_poll_interval_and_download_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """TDD regression:
    1) Production AppConfig defaults video polling to >= 2.0s (not 0.05s unit-test speed) and JobWorker passes it
       to execute_native_cinema_job / execute_legacy_cinema_job so 360 polls never burn out in 18s.
    2) download_video() falls back to same-origin {base}/v1/videos/{task_id}/content when an external cross-origin
       video_url (e.g. Cloudflare-fronted public URL) returns HTTP 403, preserving strict origin-bound Authorization.
    """
    from unittest.mock import patch
    from visionflow.api.app import create_app
    from unittest.mock import MagicMock, patch

    from visionflow.config import AppConfig, SecretsStore, load_config
    from visionflow.providers.video_api import OpenAICompatVideoProvider

    monkeypatch.delenv("VF_VIDEO_POLL_INTERVAL_SEC", raising=False)
    cfg_default = load_config()
    assert getattr(cfg_default, "env_video_poll_interval_sec", 0.0) >= 2.0

    monkeypatch.setenv("VF_VIDEO_POLL_INTERVAL_SEC", "4.5")
    cfg_custom = load_config()
    assert cfg_custom.env_video_poll_interval_sec == 4.5
    monkeypatch.delenv("VF_VIDEO_POLL_INTERVAL_SEC", raising=False)

    # Verify JobWorker passes config.env_video_poll_interval_sec to execute_native_cinema_job!
    app = create_app(AppConfig(data_dir=tmp_path / "wf_poll", env_video_poll_interval_sec=4.5), start_worker=False)
    prj = app.state.repo.create_project(project_type="cinema", title="PollTest")
    bp = {
        "title": "PollTest",
        "synopsis": "",
        "reels": [{"reel": 1, "duration_sec": 10, "subject": "s", "environment": "e", "action": "a", "camera": "c", "lighting": "l", "sound": "s", "dialogue": []}],
    }
    with app.state.db.transaction() as conn:
        app.state.repo.insert_job(
            {
                "id": "job_poll_cfg",
                "project_id": prj["id"],
                "title": "PollTest",
                "operation": "new_film",
                "cinema_mode": "native_extend",
                "status": "queued",
                "active_node": "video",
                "progress": 5,
                "stage_code": "USING_APPROVED_BLUEPRINT",
                "stage_params": {},
                "stage_text": "queued",
                "steps": [],
                "spec": {
                    "settings": {"title": "PollTest", "script": "hi", "duration_sec": 10, "aspect_ratio": "16:9", "cinema_mode": "native_extend"},
                    "approved_blueprint": bp,
                    "reel_plan": [{"reel": 1, "duration_sec": 10, "mode": "generate"}],
                },
                "shots": [],
                "dispatch_id": "11111111-1111-4111-8111-111111111111",
                "target_duration": 10.0,
            },
            conn,
        )
    seen_intervals: list[float] = []
    sample_mp4 = _make_test_mp4(tmp_path / "poll_out.mp4", duration=4.0, width=320, height=180)

    def _spy_native(**kwargs: Any) -> dict[str, Any]:
        seen_intervals.append(float(kwargs.get("poll_interval_sec", -1.0)))
        return {"output_path": str(sample_mp4), "duration_sec": 4.0, "width": 320, "height": 180}

    with patch("visionflow.jobs.worker.execute_native_cinema_job", side_effect=_spy_native):
        app.state.worker.run_job("job_poll_cfg")
    assert seen_intervals == [4.5]

    # Verify cross-origin 403 fallback to same-origin /v1/videos/{task_id}/content with strict auth origin binding!
    cfg_dl = AppConfig(
        data_dir=tmp_path / "dl_fb",
        env_video_api_base="http://127.0.0.1:18610",
        env_video_api_key="local-muse-secret",
    )
    vp = OpenAICompatVideoProvider(SecretsStore(cfg_dl))
    seen_reqs: list[tuple[str, str | None]] = []

    class _Resp:
        def __init__(self, status_code: int, body: bytes = b"") -> None:
            self.status_code = status_code
            self.headers: dict[str, str] = {}
            self._body = body
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def iter_content(self, chunk_size: int = 131072):
            if self._body:
                yield self._body
        def close(self):
            pass

    def _fake_get(url: str, headers: dict[str, str] | None = None, **kwargs: Any) -> _Resp:
        seen_reqs.append((url, (headers or {}).get("Authorization")))
        if url.startswith("https://external.example/"):
            return _Resp(403, b"blocked by edge")
        return _Resp(200, b"\x00\x00\x00\x18ftypmp42" + b"0" * 64)

    dest_fb = tmp_path / "fallback.mp4"
    with patch("requests.get", side_effect=_fake_get):
        vp.download_video("task_fb_1", dest_fb, video_url="https://external.example/v1/media/clip.mp4")
    assert dest_fb.is_file() and dest_fb.stat().st_size > 16
    assert seen_reqs == [
        ("https://external.example/v1/media/clip.mp4", None),
        ("http://127.0.0.1:18610/v1/videos/task_fb_1/content", "Bearer local-muse-secret"),
    ]


def test_submit_video_json_data_url_fallback_and_extend_tail_compaction(tmp_path: Path) -> None:
    """Muse2API JSON VideoRequest compatibility (422 multipart -> JSON data-URL + video_mode=extend)
    and compact tail reference extraction for oversized extend sources."""
    from unittest.mock import MagicMock, patch

    from visionflow.config import AppConfig, SecretsStore
    from visionflow.media.ffmpeg import prepare_extend_reference_clip, probe_av_streams
    from visionflow.providers.video_api import OpenAICompatVideoProvider

    cfg = AppConfig(
        data_dir=tmp_path / "json_fb",
        env_video_api_base="http://127.0.0.1:18610",
        env_video_api_key="muse-test-key",
    )
    vp = OpenAICompatVideoProvider(SecretsStore(cfg))
    img_p = tmp_path / "ref.jpg"
    img_p.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 64)
    vid_p = _make_test_mp4(tmp_path / "prev_clip.mp4", duration=12.0, width=640, height=360)

    posts: list[dict[str, Any]] = []

    def _fake_post(url: str, **kwargs: Any) -> MagicMock:
        posts.append(
            {
                "url": url,
                "allow_redirects": kwargs.get("allow_redirects"),
                "has_files": bool(kwargs.get("files")),
                "json": kwargs.get("json"),
            }
        )
        if kwargs.get("files"):
            return MagicMock(status_code=422, json=lambda: {"detail": "JSON body required"})
        return MagicMock(status_code=200, json=lambda: {"id": f"task_json_{len(posts)}", "status": "queued"})

    with patch("requests.post", side_effect=_fake_post):
        r1 = vp.submit_video(
            prompt="Continue lighthouse scene",
            seconds=25,
            size="2016x864",
            reference_images=[img_p],
            reference_videos=[vid_p],
        )
        r2 = vp.submit_video(
            prompt="Continue fireworks scene",
            seconds=20,
            size="2016x864",
            reference_videos=[vid_p],
        )

    assert r1["id"] == "task_json_2"
    assert r2["id"] == "task_json_3"
    # First call: multipart rejected 422 -> single JSON retry; second call: cached origin goes straight to JSON!
    assert len(posts) == 3
    assert posts[0]["has_files"] is True and posts[0]["allow_redirects"] is False
    assert posts[1]["has_files"] is False and posts[1]["allow_redirects"] is False
    assert posts[2]["has_files"] is False and posts[2]["allow_redirects"] is False
    j1 = posts[1]["json"]
    assert j1["video_mode"] == "extend"
    assert isinstance(j1["images"], list) and j1["images"][0].startswith("data:image/jpeg;base64,")
    assert isinstance(j1["videos"], list) and j1["videos"][0].startswith("data:video/mp4;base64,")
    j2 = posts[2]["json"]
    assert j2["video_mode"] == "extend"
    assert "images" not in j2
    assert isinstance(j2["videos"], list) and j2["videos"][0].startswith("data:video/mp4;base64,")

    # Small clip under max_bytes & <= 30s passes through unchanged
    passthrough_path, passthrough_dur = prepare_extend_reference_clip(
        vid_p, tmp_path / "unused_tail.mp4", max_bytes=10 * 1024 * 1024, tail_sec=5.0
    )
    assert passthrough_path == vid_p
    assert abs(passthrough_dur - 12.0) < 0.5

    # Oversized clip is compacted to a valid crisp tail clip
    tail_dest = tmp_path / "tail_ref.mp4"
    tail_path, tail_dur = prepare_extend_reference_clip(
        vid_p, tail_dest, max_bytes=1024, tail_sec=5.0
    )
    assert tail_path == tail_dest and tail_dest.is_file()
    info = probe_av_streams(tail_dest)
    assert info["valid_video"] is True
    assert 4.0 <= tail_dur <= 6.0


