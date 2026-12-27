from __future__ import annotations

import os
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from visionflow.cinema.legacy_runner import execute_legacy_cinema_job
from visionflow.cinema.native_runner import (
    POST_GEN_EMPTY_SHOT_BLOCKED_CODES,
    POST_GEN_STAGE_CODES,
    POST_GEN_STAGES,
    PROTECTED_JOB_ERROR_CODES,
    CinemaExecutionError,
    classify_cinema_billing_evidence,
    evaluate_authorized_generation_budget,
    execute_native_cinema_job,
)
from visionflow.cinema.planner import generate_cinema_blueprint
from visionflow.config import AppConfig
from visionflow.db.database import (
    _extract_spec_source_asset_id,
    new_id,
    record_screen_dub_publication,
    utc_now_iso,
    verify_screen_dub_output,
)
from visionflow.db.repositories import RUNNING_JOB_STATUSES, Repository
from visionflow.dubbing.privacy_renderer import render_screen_dub
from visionflow.dubbing.vision_analyzer import (
    ScreenAnalysisError,
    analyze_screen_recording,
    dub_plan_matches_source_probe,
    is_stored_dub_plan_valid,
    validate_dub_plan,
)
from visionflow.errors import ApiError
from visionflow.jobs.events import EventBus
from visionflow.jobs.state_machine import make_step, normalize_steps, project_job_public
from visionflow.media.ffmpeg import FFmpegError, probe_av_streams
from visionflow.media.thumbnails import extract_video_thumbnail, file_sha256, safe_resolve_under
from visionflow.providers.gemini import GeminiClient
from visionflow.providers.tts import EdgeTTSProvider, TTSProviderError
from visionflow.providers.video_api import OpenAICompatVideoProvider

# P1-05: Controlled static user-facing failure texts (never leak raw paths, URLs, credentials, or upstream bodies!)
SAFE_ERROR_MESSAGES: dict[str, str] = {
    "SCRIPT_FAILED": "Storyboard script generation failed.",
    "IMAGE_GENERATION_FAILED": "Keyframe image generation failed.",
    "VIDEO_SUBMISSION_FAILED": "Video generation request was rejected by the provider.",
    "NEEDS_RECONCILIATION": "Submission outcome is uncertain; manual verification is required before retrying.",
    "TASK_EXPIRED": "The upstream video task expired before media could be retrieved.",
    "REMOTE_FAILED": "The upstream video provider reported a task failure.",
    "VIDEO_DOWNLOAD_FAILED": "Failed to download generated video media.",
    "CHECKPOINT_INVALID": "Local checkpoint failed integrity or input-fingerprint verification.",
    "CHECKPOINT_MISSING": "Required checkpoint data is missing for this recovery mode.",
    "RESUME_MODE_BOUNDARY": "Cloud recovery completed available tasks; explicit authorization is required to generate remaining reels.",
    "PARENT_MEDIA_INVALID": "Isolated parent media is missing or invalid.",
    "MEDIA_PROBE_FAILED": "Media file failed stream validation.",
    "SCREEN_ANALYSIS_FAILED": "Screen recording analysis failed.",
    "PRIVACY_SCAN_FAILED": "Privacy scan failed across all configured vision providers; configure a vision provider and reanalyze.",
    "TTS_FAILED": "Narration audio synthesis failed.",
    "RENDER_FAILED": "Video rendering failed.",
    "PUBLISH_FAILED": "Failed to publish output media.",
    "WORKER_INTERRUPTED": "Worker interrupted before completion; inspect state before resuming.",
    "PROVIDER_UNCONFIGURED": "Required AI provider is not configured.",
    "PROVIDER_UNAVAILABLE": "Upstream AI provider is currently unavailable.",
    "PROVIDER_RATE_LIMITED": "Upstream AI provider rate limit reached.",
    "PROVIDER_TIMEOUT": "Upstream AI provider request timed out.",
    "INTERNAL_ERROR": "An unexpected internal execution error occurred.",
}


def _safe_error_text(error_code: str) -> str:
    return SAFE_ERROR_MESSAGES.get(error_code, "Job execution failed.")


class WorkerFencedError(RuntimeError):
    """P0-R2-03: Raised immediately when a worker loses (worker_owner, dispatch_id) lease ownership."""


class JobWorker:
    """Bounded in-process job executor enforcing single-use dispatch ownership and lease-aware orphan recovery."""

    def __init__(
        self,
        config: AppConfig,
        repo: Repository,
        event_bus: EventBus,
        gemini: GeminiClient,
        video_provider: OpenAICompatVideoProvider,
        tts_provider: EdgeTTSProvider,
        *,
        enabled: bool = True,
        lease_ttl_sec: float = 60.0,
    ) -> None:
        self.config = config
        self.repo = repo
        self.event_bus = event_bus
        self.gemini = gemini
        self.video_provider = video_provider
        self.tts_provider = tts_provider
        self.enabled = enabled
        self.owner_id = f"wrk_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        self.lease_ttl_sec = max(5.0, float(lease_ttl_sec))
        self._stop_hb = threading.Event()
        self._shutting_down = threading.Event()
        self._pending_lock = threading.Lock()
        self._pending_jobs: set[str] = set()
        self._pool = ThreadPoolExecutor(max_workers=config.worker_concurrency, thread_name_prefix="vf-worker")
        self._heartbeat_once()
        if enabled:
            self._hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True, name="vf-lease-hb")
            self._hb_thread.start()
        else:
            self._hb_thread = None

    def _heartbeat_once(self) -> None:
        try:
            with self.repo.db.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO worker_leases(owner_id, pid, heartbeat_at) VALUES (?, ?, ?)
                    ON CONFLICT(owner_id) DO UPDATE SET heartbeat_at = excluded.heartbeat_at
                    """,
                    (self.owner_id, os.getpid(), time.time()),
                )
        except Exception:
            pass

    def _heartbeat_loop(self) -> None:
        interval = max(2.0, self.lease_ttl_sec / 3.0)
        while not self._stop_hb.wait(interval):
            self._heartbeat_once()
            # P1-14 & P1-R3-01: Keep own lease alive during shutdown while skipping orphan sweeps!
            if not self._shutting_down.is_set():
                try:
                    self.converge_orphaned_jobs(startup=False)
                except Exception:
                    pass

    def _classify_and_latch_spec(
        self,
        job: dict[str, Any],
        *,
        status: Any,
        failed_stage: Any,
        active_node: Any,
        error_code: Any,
        failed_reel: Any = None,
        shots: Any = None,
        stage_code: Any = ...,
        stage_params: Any = ...,
    ) -> tuple[dict[str, Any], bool]:
        """P0-R8-01, P0-R8-02, P0-R10-01, P0-R10-02 & P1-R8-03: Classify & durably latch Cinema billing/reconciliation evidence into spec."""
        upd_spec = dict(job.get("spec") or {}) if isinstance(job.get("spec"), dict) else {}
        if job.get("operation") == "screen_dub":
            return upd_spec, False
        bp = upd_spec.get("approved_blueprint") or upd_spec.get("blueprint")
        settings_d = upd_spec.get("settings") if isinstance(upd_spec.get("settings"), dict) else {}
        cmode = str(job.get("cinema_mode") or settings_d.get("cinema_mode") or "native_extend")
        auth_dur, auth_rp, budget_contradicted = evaluate_authorized_generation_budget(
            operation=job.get("operation"),
            spec=upd_spec,
            base_duration=job.get("base_duration"),
            target_duration=job.get("target_duration"),
            extension_duration=job.get("extension_duration"),
            storyboard_reel_plan=job.get("_storyboard_reel_plan"),
            shots=job.get("shots") if shots is None else shots,
        )
        eff_sc = job.get("stage_code") if stage_code is ... else stage_code
        eff_sp = job.get("stage_params") if stage_params is ... else stage_params
        post_ev, recon_req = classify_cinema_billing_evidence(
            status=status,
            failed_stage=failed_stage,
            active_node=active_node,
            stage_code=eff_sc,
            stage_params=eff_sp,
            error_code=error_code,
            failed_reel=failed_reel,
            shots=job.get("shots") if shots is None else shots,
            shots_corrupt=bool(job.get("_shots_corrupt")),
            spec_corrupt=bool(job.get("_spec_corrupt")),
            output_asset_id=job.get("output_asset_id"),
            media_revision=job.get("media_revision"),
            spec=upd_spec,
            blueprint=bp if isinstance(bp, dict) else None,
            cinema_mode=cmode,
            authorized_duration=auth_dur,
            reel_plan=auth_rp,
            budget_contradicted=budget_contradicted,
        )
        changed = False
        if post_ev and not upd_spec.get("post_generation_billing_evidence"):
            upd_spec["post_generation_billing_evidence"] = True
            changed = True
        if recon_req and not upd_spec.get("reconciliation_required"):
            upd_spec["reconciliation_required"] = True
            changed = True
        return upd_spec, changed

    def _converge_cancelled_pending_jobs(self, job_ids: list[str]) -> int:
        """P1-R4-01 & P0-R8-01: Converge unclaimed queued jobs whose pending futures were cancelled on shutdown."""
        converged = 0
        for jid in job_ids:
            updated_row: dict[str, Any] | None = None
            with self.repo.db.transaction() as conn:
                job = self.repo.get_job_raw(jid, conn)
                if job is None:
                    continue
                if job["status"] != "queued" or job.get("worker_owner") is not None or job.get("dispatch_claimed_at") is not None:
                    continue
                preserved_stage = job.get("active_node") or job.get("failed_stage") or "video"
                steps = self._mark_step_failed(job.get("steps") or [], job["operation"], preserved_stage)
                upd_spec, spec_changed = self._classify_and_latch_spec(
                    job,
                    status=job["status"],
                    failed_stage=job.get("failed_stage"),
                    active_node=job.get("active_node"),
                    error_code=job.get("error_code"),
                    failed_reel=job.get("failed_reel"),
                )
                patch: dict[str, Any] = {
                    "status": "failed",
                    "active_node": None,
                    "stage_code": "FAILED",
                    "stage_params": {"error_code": "WORKER_INTERRUPTED", "reel": None},
                    "stage_text": _safe_error_text("WORKER_INTERRUPTED"),
                    "steps": steps,
                    "dispatch_id": str(uuid.uuid4()),
                    "dispatch_claimed_at": None,
                    "worker_owner": None,
                    "error_code": "WORKER_INTERRUPTED",
                    "error_message": _safe_error_text("WORKER_INTERRUPTED"),
                    "failed_stage": preserved_stage,
                    "failed_reel": None,
                }
                if spec_changed:
                    patch["spec"] = upd_spec
                updated_row = self.repo.update_job_fields(jid, patch, conn=conn)
                converged += 1
            if updated_row is not None:
                try:
                    self._emit_job_and_project(updated_row)
                except Exception:
                    pass
        return converged

    def shutdown(self) -> None:
        self._shutting_down.set()
        # P0-R2-03 & P1-R3-01: Keep heartbeats active until ALL running futures drain before releasing lease!
        self._pool.shutdown(wait=True, cancel_futures=True)
        # P1-R4-01: Converge any unstarted queued jobs whose pending futures were cancelled so they are never stranded!
        with self._pending_lock:
            remaining = list(self._pending_jobs)
            self._pending_jobs.clear()
        if remaining:
            try:
                self._converge_cancelled_pending_jobs(remaining)
            except Exception:
                pass
        self._stop_hb.set()
        if self._hb_thread is not None and self._hb_thread.is_alive():
            self._hb_thread.join(timeout=2.0)
        try:
            with self.repo.db.transaction() as conn:
                conn.execute("DELETE FROM worker_leases WHERE owner_id = ?", (self.owner_id,))
        except Exception:
            pass

    def converge_orphaned_jobs(self, *, startup: bool = False) -> int:
        """P0-R2-03 & P1-14: Converge abandoned jobs whose lease expired, invalidating their dispatch_id!"""
        converged = 0
        now = time.time()
        cutoff = now - self.lease_ttl_sec
        placeholders = ",".join("?" for _ in RUNNING_JOB_STATUSES)
        with self.repo.db.transaction() as conn:
            live_owners = {
                str(r["owner_id"])
                for r in conn.execute("SELECT owner_id FROM worker_leases WHERE heartbeat_at >= ?", (cutoff,)).fetchall()
            }
            if startup:
                live_owners.discard(self.owner_id)
            rows = conn.execute(
                f"SELECT id, status, worker_owner, dispatch_claimed_at FROM jobs WHERE status IN ({placeholders})",
                tuple(RUNNING_JOB_STATUSES),
            ).fetchall()
            for r in rows:
                owner = str(r["worker_owner"] or "").strip()
                if owner and owner in live_owners:
                    continue
                if not startup and r["status"] == "queued" and not owner and r["dispatch_claimed_at"] is None:
                    continue
                job = self.repo.get_job_raw(r["id"], conn)
                if job is None:
                    continue
                shots = list(job.get("shots") or [])
                for shot in shots:
                    if isinstance(shot, dict) and shot.get("submission_phase") == "submitting":
                        shot["submission_phase"] = "needs_reconciliation"
                # P0-R8-01, P0-R8-02 & P0-R9-01: Classify UNTOUCHED ORIGINAL fields BEFORE computing any replacement stage!
                orig_status = str(job.get("status") or "").strip().lower()
                orig_failed_stage = job.get("failed_stage")
                orig_active_node = job.get("active_node")
                upd_spec, spec_changed = self._classify_and_latch_spec(
                    job,
                    status=orig_status,
                    failed_stage=orig_failed_stage,
                    active_node=orig_active_node,
                    error_code=job.get("error_code"),
                    failed_reel=job.get("failed_reel"),
                    shots=shots,
                )
                orig_fs_low = str(orig_failed_stage or "").strip().lower()
                orig_sc_up = str(job.get("stage_code") or "").strip().upper()
                preserved_stage = (
                    orig_fs_low
                    if orig_fs_low in POST_GEN_STAGES
                    else (
                        "render"
                        if orig_status == "rendering"
                        or str(orig_active_node or "").strip().lower() in POST_GEN_STAGES
                        or orig_sc_up in POST_GEN_STAGE_CODES
                        else (orig_active_node or orig_failed_stage or "video")
                    )
                )
                steps = self._mark_step_failed(job.get("steps") or [], job["operation"], preserved_stage)
                # P0-R2-03: Rotate dispatch_id AND clear worker_owner to hard-fence any stale worker!
                patch_orphan: dict[str, Any] = {
                    "status": "failed",
                    "active_node": None,
                    "stage_code": "FAILED",
                    "stage_params": {"error_code": "WORKER_INTERRUPTED", "reel": None},
                    "stage_text": _safe_error_text("WORKER_INTERRUPTED"),
                    "steps": steps,
                    "dispatch_id": str(uuid.uuid4()),
                    "dispatch_claimed_at": None,
                    "worker_owner": None,
                    "error_code": "WORKER_INTERRUPTED",
                    "error_message": _safe_error_text("WORKER_INTERRUPTED"),
                    "failed_stage": preserved_stage,
                    "failed_reel": None,
                }
                if not job.get("_shots_corrupt"):
                    patch_orphan["shots"] = shots
                if spec_changed:
                    patch_orphan["spec"] = upd_spec
                self.repo.update_job_fields(job["id"], patch_orphan, conn=conn)
                converged += 1

            # P0-R8-01, P0-R8-02, P0-R9-05 & P1-R9-02: On startup, durably latch malformed/render-failed Cinema records
            # AND quarantine any malformed or source-mismatched awaiting_review screen_dub plans!
            if startup:
                hist_rows = conn.execute(
                    "SELECT id FROM jobs WHERE operation != 'screen_dub' AND status = 'failed'"
                ).fetchall()
                for hr in hist_rows:
                    hjob = self.repo.get_job_raw(hr["id"], conn)
                    if hjob is None:
                        continue
                    upd_hspec, hchanged = self._classify_and_latch_spec(
                        hjob,
                        status=hjob.get("status"),
                        failed_stage=hjob.get("failed_stage"),
                        active_node=hjob.get("active_node"),
                        error_code=hjob.get("error_code"),
                        failed_reel=hjob.get("failed_reel"),
                    )
                    if hchanged:
                        self.repo.update_job_fields(
                            hjob["id"],
                            {"spec": upd_hspec},
                            bump_state_revision=False,
                            conn=conn,
                        )
                dub_review_rows = conn.execute(
                    "SELECT id FROM jobs WHERE operation = 'screen_dub' AND status = 'awaiting_review'"
                ).fetchall()
                for dr in dub_review_rows:
                    djob = self.repo.get_job_raw(dr["id"], conn)
                    if djob is None:
                        continue
                    dp = djob.get("dub_plan")
                    meta_ok = True
                    probe_transient = False
                    if isinstance(dp, dict) and (djob.get("_dub_plan_source_matched") is not False or djob.get("_dub_plan_probe_error")):
                        sp_d = djob.get("spec") if isinstance(djob.get("spec"), dict) else {}
                        sa_id = str(sp_d.get("source_asset_id") or "").strip()
                        srow_d = self.repo.get_asset_row(sa_id, conn) if sa_id else None
                        if srow_d is None or srow_d["project_id"] != djob["project_id"] or srow_d["kind"] != "source_video":
                            meta_ok = False
                        else:
                            try:
                                sd_path = safe_resolve_under(self.config.data_dir, str(srow_d["rel_path"]))
                                if not sd_path.is_file():
                                    meta_ok = False
                                else:
                                    sd_probe = probe_av_streams(sd_path)
                                    if sd_probe.get("probe_error"):
                                        # P1-R16-02: Transient source-probe failure MUST NOT discard a valid awaiting_review dub_plan!
                                        probe_transient = True
                                    else:
                                        meta_ok = dub_plan_matches_source_probe(
                                            dp,
                                            sd_probe,
                                            source_path=sd_path,
                                            expected_asset_sha256=srow_d["sha256"],
                                            use_cache=False,
                                        )
                            except Exception:
                                meta_ok = False
                    if probe_transient:
                        continue
                    if not is_stored_dub_plan_valid(dp) or (djob.get("_dub_plan_source_matched") is False and not djob.get("_dub_plan_probe_error")) or not meta_ok:
                        self.repo.update_job_fields(
                            djob["id"],
                            {
                                "status": "failed",
                                "active_node": None,
                                "stage_code": "FAILED",
                                "stage_params": {"error_code": "PRIVACY_SCAN_FAILED", "reel": None},
                                "stage_text": _safe_error_text("PRIVACY_SCAN_FAILED"),
                                "dub_plan": None,
                                "error_code": "PRIVACY_SCAN_FAILED",
                                "error_message": _safe_error_text("PRIVACY_SCAN_FAILED"),
                                "failed_stage": "review",
                            },
                            bump_state_revision=False,
                            conn=conn,
                        )
        return converged

    def enqueue(self, job_id: str) -> None:
        if not self.enabled:
            return
        if self._shutting_down.is_set():
            self._converge_cancelled_pending_jobs([job_id])
            return
        with self._pending_lock:
            self._pending_jobs.add(job_id)
        try:
            self._pool.submit(self.run_job, job_id)
        except RuntimeError:
            with self._pending_lock:
                self._pending_jobs.discard(job_id)
            self._converge_cancelled_pending_jobs([job_id])

    def _emit_job_and_project(self, job_row: dict[str, Any]) -> None:
        self.event_bus.publish("job.updated", {"job": project_job_public(job_row)})
        proj = self.repo.get_project(job_row["project_id"])
        if proj is not None:
            self.event_bus.publish("project.updated", {"project": proj})

    def _mark_step_failed(self, raw_steps: list[dict[str, Any]], operation: str, failed_node: str | None) -> list[dict[str, Any]]:
        steps = normalize_steps(raw_steps, operation)
        if not failed_node:
            return steps
        for st in steps:
            if st["node"] == failed_node:
                st["status"] = "failed"
                st["detail_code"] = "FAILED"
                st["detail"] = "Failed"
                break
        return steps

    def _update_step(
        self,
        raw_steps: list[dict[str, Any]],
        operation: str,
        node: str,
        *,
        status: str,
        progress: int,
        detail_code: str,
        detail_params: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        steps = normalize_steps(raw_steps, operation)
        for st in steps:
            if st["node"] == node:
                st["status"] = status
                st["progress"] = max(0, min(100, int(progress)))
                st["detail_code"] = detail_code
                st["detail_params"] = dict(detail_params or {})
                st["detail"] = detail_code
                break
        return steps

    def _update_owned(self, job_id: str, dispatch_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        """P0-R2-03: Hard fence checking BOTH dispatch_id AND worker_owner; raises WorkerFencedError on ownership loss!"""
        with self.repo.db.transaction() as conn:
            cur = self.repo.get_job_raw(job_id, conn)
            if cur is None or str(cur.get("dispatch_id")) != dispatch_id or str(cur.get("worker_owner") or "") != self.owner_id:
                raise WorkerFencedError(f"Worker {self.owner_id} lost ownership of job {job_id}.")
            updated = self.repo.update_job_fields(job_id, patch, conn=conn)
            if updated is None:
                raise WorkerFencedError(f"Job {job_id} vanished during update.")
            return updated

    def _claim_dispatch(self, job_id: str) -> dict[str, Any] | None:
        with self.repo.db.transaction() as conn:
            job = self.repo.get_job_raw(job_id, conn)
            if job is None or job["status"] != "queued":
                return None
            did = str(job["dispatch_id"])
            claimed = list(job.get("claimed_dispatches") or [])
            if did in claimed:
                return None
            claimed.append(did)
            updated = self.repo.update_job_fields(
                job_id,
                {
                    "claimed_dispatches": claimed,
                    "dispatch_claimed_at": time.time(),
                    "worker_owner": self.owner_id,
                },
                bump_state_revision=False,
                conn=conn,
            )
            return updated

    def _publish_output_video(
        self,
        job_row: dict[str, Any],
        dispatch_id: str,
        rendered: dict[str, Any],
        *,
        steps: list[dict[str, Any]],
        expected_source_sha256: str | None = None,
        expected_source_asset_id: str | None = None,
    ) -> dict[str, Any] | None:
        pid = job_row["project_id"]
        job_id = job_row["id"]
        new_rev = int(job_row.get("media_revision") or 0) + 1
        out_asset_id = new_id("ast")
        rel_path = f"projects/{pid}/outputs/{job_id}_v{new_rev}_{out_asset_id}.mp4"
        dest_abs = self.config.data_dir / rel_path
        dest_abs.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(rendered["output_path"]), dest_abs)
        sha = file_sha256(dest_abs)

        thumb_asset: dict[str, Any] | None = None
        thumb_id = new_id("ast")
        thumb_rel = f"projects/{pid}/thumbs/{thumb_id}.jpg"
        thumb_abs = self.config.data_dir / thumb_rel
        if extract_video_thumbnail(dest_abs, thumb_abs):
            thumb_sha = file_sha256(thumb_abs)
            thumb_size = thumb_abs.stat().st_size
        else:
            thumb_sha = ""
            thumb_size = 0

        try:
            with self.repo.db.transaction() as conn:
                fresh = self.repo.get_job_raw(job_id, conn)
                if fresh is None or str(fresh.get("dispatch_id")) != dispatch_id or str(fresh.get("worker_owner") or "") != self.owner_id:
                    raise WorkerFencedError(f"Worker {self.owner_id} lost ownership before publication.")
                # P0-R14-03: Before committing a screen_dub publication, verify plan, asset record, AND live source bytes still match the snapshotted digest!
                if fresh["operation"] == "screen_dub" and expected_source_sha256 is not None:
                    exp_sha = expected_source_sha256.strip().lower()
                    fresh_plan = fresh.get("dub_plan")
                    src_aid_chk = (expected_source_asset_id or "").strip()
                    src_a = self.repo.get_asset_row(src_aid_chk, conn) if src_aid_chk else None
                    source_intact = False
                    if (
                        isinstance(fresh_plan, dict)
                        and str(fresh_plan.get("source_asset_id") or "").strip() == src_aid_chk
                        and str(fresh_plan.get("source_sha256") or "").strip().lower() == exp_sha
                        and src_a is not None
                        and src_a["project_id"] == pid
                        and src_a["kind"] == "source_video"
                        and str(src_a.get("sha256") or "").strip().lower() == exp_sha
                    ):
                        try:
                            live_src = safe_resolve_under(self.config.data_dir, str(src_a["rel_path"]))
                            source_intact = live_src.is_file() and file_sha256(live_src).lower() == exp_sha
                        except Exception:
                            source_intact = False
                    if not source_intact:
                        raise CinemaExecutionError(
                            "PRIVACY_SCAN_FAILED",
                            "Source screen recording or reviewed plan changed before publication; reanalyze is required.",
                            failed_stage="render",
                        )
                out_derived_from = None
                if fresh["operation"] == "screen_dub":
                    fresh_spec_d = fresh.get("spec") if isinstance(fresh.get("spec"), dict) else {}
                    out_derived_from = (expected_source_asset_id or str(fresh_spec_d.get("source_asset_id") or "")).strip() or None
                    # P1-R16-05: Before superseding outgoing legacy v1 (e.g. NULL derived_from_asset_id after inconclusive startup),
                    # verify and durably record outgoing v1's provenance so pinned v1 URLs remain playable after v2 publishes!
                    prev_out_id = fresh.get("output_asset_id")
                    prev_rev = int(fresh.get("media_revision") or 0)
                    prev_src_id = _extract_spec_source_asset_id(fresh_spec_d) or out_derived_from
                    if prev_out_id and prev_rev >= 1 and prev_src_id:
                        if verify_screen_dub_output(
                            conn,
                            project_id=pid,
                            output_asset_id=prev_out_id,
                            media_revision=prev_rev,
                            spec_source_asset_id=prev_src_id,
                            data_dir=self.config.data_dir,
                            use_cache=False,
                        ) == "verified":
                            record_screen_dub_publication(
                                conn,
                                asset_id=prev_out_id,
                                job_id=job_id,
                                project_id=pid,
                                source_asset_id=prev_src_id,
                                media_revision=prev_rev,
                                thumbnail_asset_id=fresh.get("preview_asset_id"),
                            )
                out_asset = self.repo.create_asset(
                    asset_id=out_asset_id,
                    project_id=pid,
                    kind="final_video",
                    role="media",
                    name=f"{job_row['title']}_v{new_rev}.mp4"[:120],
                    mime_type="video/mp4",
                    rel_path=rel_path,
                    sha256=sha,
                    size_bytes=dest_abs.stat().st_size,
                    width=rendered["width"],
                    height=rendered["height"],
                    duration_sec=rendered["duration_sec"],
                    derived_from_asset_id=out_derived_from,
                    conn=conn,
                )
                preview_aid = None if job_row["operation"] == "screen_dub" else job_row.get("preview_asset_id")
                if thumb_sha and thumb_size > 0:
                    thumb_asset = self.repo.create_asset(
                        asset_id=thumb_id,
                        project_id=pid,
                        kind="thumbnail",
                        role="media",
                        name=f"{job_row['title']}_v{new_rev}.jpg"[:120],
                        mime_type="image/jpeg",
                        rel_path=thumb_rel,
                        sha256=thumb_sha,
                        size_bytes=thumb_size,
                        derived_from_asset_id=out_asset["id"],
                        conn=conn,
                    )
                    preview_aid = thumb_asset["id"]
                    # P1-07 & P1-R3-07: For screen_dub, always publish the provenance-verified sanitized output thumbnail.
                    if job_row["operation"] == "screen_dub":
                        conn.execute(
                            "UPDATE projects SET cover_asset_id = ?, updated_at = ? WHERE id = ?",
                            (preview_aid, utc_now_iso(), pid),
                        )
                    else:
                        conn.execute(
                            "UPDATE projects SET cover_asset_id = COALESCE(cover_asset_id, ?), updated_at = ? WHERE id = ?",
                            (preview_aid, utc_now_iso(), pid),
                        )
                elif job_row["operation"] == "screen_dub":
                    # P1-R3-07: Never retain a prior/unverified preview or cover when sanitized thumbnail extraction fails!
                    conn.execute(
                        "UPDATE projects SET cover_asset_id = NULL, updated_at = ? WHERE id = ?",
                        (utc_now_iso(), pid),
                    )

                if fresh["operation"] == "screen_dub" and out_derived_from:
                    record_screen_dub_publication(
                        conn,
                        asset_id=out_asset["id"],
                        job_id=job_id,
                        project_id=pid,
                        source_asset_id=out_derived_from,
                        media_revision=new_rev,
                        thumbnail_asset_id=preview_aid,
                    )

                done_job = self.repo.update_job_fields(
                    job_id,
                    {
                        "status": "done",
                        "active_node": None,
                        "progress": 100,
                        "stage_code": "DONE",
                        "stage_params": {},
                        "stage_text": "Production published successfully.",
                        "steps": steps,
                        "media_revision": new_rev,
                        "output_asset_id": out_asset["id"],
                        "preview_asset_id": preview_aid,
                        "actual_duration": rendered["duration_sec"],
                        "dispatch_claimed_at": None,
                        "worker_owner": None,
                        "selected_resume_mode": None,
                        "error_code": None,
                        "error_message": None,
                        "failed_stage": None,
                        "failed_reel": None,
                    },
                    conn=conn,
                )
                assert done_job is not None
        except Exception:
            dest_abs.unlink(missing_ok=True)
            thumb_abs.unlink(missing_ok=True)
            raise

        self.event_bus.publish("asset.updated", {"action": "upsert", "asset": out_asset})
        if thumb_asset is not None:
            self.event_bus.publish("asset.updated", {"action": "upsert", "asset": thumb_asset})
        self._emit_job_and_project(done_job)
        return done_job

    def _fail_job(
        self,
        job_id: str,
        dispatch_id: str,
        error_code: str,
        *,
        failed_stage: str | None = None,
        failed_reel: int | None = None,
    ) -> None:
        # P1-05 & P2-07: strictly sanitized public message + mark failed step status!
        safe_msg = _safe_error_text(error_code)
        with self.repo.db.transaction() as conn:
            cur = self.repo.get_job_raw(job_id, conn)
            if cur is None or str(cur.get("dispatch_id")) != dispatch_id or str(cur.get("worker_owner") or "") != self.owner_id:
                return
            steps = self._mark_step_failed(cur.get("steps") or [], cur["operation"], failed_stage or cur.get("active_node"))
            patch_fail: dict[str, Any] = {
                "status": "failed",
                "active_node": None,
                "stage_code": "FAILED",
                "stage_params": {"error_code": error_code, "reel": failed_reel},
                "stage_text": safe_msg,
                "steps": steps,
                "dispatch_claimed_at": None,
                "worker_owner": None,
                "selected_resume_mode": None,
                "error_code": error_code,
                "error_message": safe_msg,
                "failed_stage": failed_stage,
                "failed_reel": failed_reel,
            }
            if cur.get("operation") == "screen_dub" and error_code == "PRIVACY_SCAN_FAILED":
                patch_fail["dub_plan"] = None
            # P0-R6-03, P0-R10-01 & P1-R8-03: Durably latch post-generation/protected evidence while preserving clean pre-acceptance rejections & reel-tracked recovery!
            cur_sc = str(cur.get("stage_code") or "").strip().upper()
            cur_sp = cur.get("stage_params") if isinstance(cur.get("stage_params"), dict) else {}
            clean_submit_rejection = (
                cur_sc in ("SUBMITTING_VIDEO", "EXTENDING_VIDEO")
                and error_code in ("PROVIDER_RATE_LIMITED", "VIDEO_SUBMISSION_FAILED", "PROVIDER_UNCONFIGURED", "PROVIDER_UNAVAILABLE")
                and failed_reel is not None
                and cur_sp.get("reel") == failed_reel
            )
            upd_spec, spec_changed = self._classify_and_latch_spec(
                cur,
                status="failed",
                failed_stage=failed_stage or cur.get("active_node"),
                active_node=cur.get("active_node"),
                error_code=error_code,
                failed_reel=failed_reel,
                stage_code="FAILED" if clean_submit_rejection else cur.get("stage_code"),
                stage_params={} if clean_submit_rejection else cur.get("stage_params"),
            )
            if spec_changed:
                patch_fail["spec"] = upd_spec
            updated = self.repo.update_job_fields(
                job_id,
                patch_fail,
                conn=conn,
            )
        if updated is not None:
            self._emit_job_and_project(updated)

    def run_job(self, job_id: str) -> None:
        with self._pending_lock:
            self._pending_jobs.discard(job_id)
        job = self._claim_dispatch(job_id)
        if job is None:
            return
        dispatch_id = str(job["dispatch_id"])
        try:
            if job["operation"] == "screen_dub":
                self._run_screen_dub(job, dispatch_id)
            else:
                self._run_cinema(job, dispatch_id)
        except WorkerFencedError:
            return
        except ScreenAnalysisError as exc:
            self._fail_job(job_id, dispatch_id, exc.error_code, failed_stage="analyze")
        except CinemaExecutionError as exc:
            self._fail_job(
                job_id,
                dispatch_id,
                exc.error_code,
                failed_stage=exc.failed_stage,
                failed_reel=exc.failed_reel,
            )
        except TTSProviderError:
            self._fail_job(job_id, dispatch_id, "TTS_FAILED", failed_stage="audio")
        except FFmpegError:
            self._fail_job(job_id, dispatch_id, "RENDER_FAILED", failed_stage="render")
        except Exception:
            self._fail_job(job_id, dispatch_id, "INTERNAL_ERROR", failed_stage=job.get("active_node"))

    def _run_cinema(self, job: dict[str, Any], dispatch_id: str) -> None:
        job_id = job["id"]
        # P0-R8-02: Fail closed immediately if persisted SQLite checkpoint or spec JSON is corrupt!
        if job.get("_shots_corrupt") or job.get("_spec_corrupt"):
            raise CinemaExecutionError(
                "NEEDS_RECONCILIATION",
                "Job checkpoint storage is malformed; manual reconciliation is required.",
                failed_stage="video",
            )
        spec = dict(job.get("spec") or {})
        settings = dict(spec.get("settings") or {})
        cinema_mode = str(job.get("cinema_mode") or settings.get("cinema_mode") or "native_extend")
        is_sequel = job["operation"] == "extend_film"
        selected_resume_mode = job.get("selected_resume_mode")
        # P1-R3-01: Isolate mutable working files per dispatch so fenced workers can never overwrite another dispatch's clips!
        work_dir = self.config.projects_dir / job["project_id"] / "jobs" / job_id / f"dispatch_{dispatch_id}"
        work_dir.mkdir(parents=True, exist_ok=True)
        cur_steps = normalize_steps(job.get("steps") or [], job["operation"])

        # P1-R8-04, P1-R8-05, P1-R9-05 & P1-R9-06: Validate ALL declared references AND pin immutable dispatch-local copies!
        if spec.get("missing_declared_ref"):
            raise CinemaExecutionError(
                "CHECKPOINT_INVALID",
                "Job declared a legacy reference asset that could not be restored.",
                failed_stage="video",
            )
        ref_images: list[tuple[str, Path]] = []
        for idx_ref, (key, role) in enumerate((("character_asset_id", "character"), ("scene_asset_id", "scene")), 1):
            raw_aid = settings.get(key)
            if raw_aid is None or (isinstance(raw_aid, str) and not raw_aid.strip()):
                continue
            if cinema_mode == "storyboard_i2v":
                raise CinemaExecutionError(
                    "CHECKPOINT_INVALID",
                    "Classic storyboard_i2v mode does not support character or scene reference images.",
                    failed_stage="video",
                )
            if not isinstance(raw_aid, str):
                raise CinemaExecutionError(
                    "CHECKPOINT_INVALID",
                    f"Declared {role} reference asset identifier is invalid.",
                    failed_stage="video",
                )
            arow = self.repo.get_asset_row(raw_aid.strip())
            if arow is None or arow["role"] != role or (arow["project_id"] not in (None, job["project_id"])):
                raise CinemaExecutionError(
                    "CHECKPOINT_INVALID",
                    f"Declared {role} reference asset is missing or invalid.",
                    failed_stage="video",
                )
            try:
                cand = safe_resolve_under(self.config.data_dir, arow["rel_path"])
            except Exception as exc:
                raise CinemaExecutionError(
                    "CHECKPOINT_INVALID",
                    f"Declared {role} reference asset path is invalid.",
                    failed_stage="video",
                ) from exc
            if not cand.is_file():
                raise CinemaExecutionError(
                    "CHECKPOINT_INVALID",
                    f"Declared {role} reference image file is missing on disk.",
                    failed_stage="video",
                )
            # P1-R9-06: Pin an immutable copy inside this dispatch's work_dir so concurrent promotion can never unlink it!
            ext = cand.suffix.lower() if cand.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") else ".jpg"
            pinned_ref = work_dir / f"pinned_ref_{idx_ref}_{role}{ext}"
            try:
                shutil.copy2(cand, pinned_ref)
            except OSError as exc:
                raise CinemaExecutionError(
                    "CHECKPOINT_INVALID",
                    f"Declared {role} reference image could not be pinned for execution.",
                    failed_stage="video",
                ) from exc
            ref_images.append((role, pinned_ref))

        blueprint = spec.get("approved_blueprint") or spec.get("blueprint")
        from_approved = bool(spec.get("approved_blueprint"))

        if blueprint is None and selected_resume_mode not in ("render_only", "poll_existing", "redownload_existing"):
            cur_steps = self._update_step(cur_steps, job["operation"], "script", status="running", progress=50, detail_code="RUNNING")
            updated = self._update_owned(
                job_id,
                dispatch_id,
                {
                    "status": "scripting",
                    "active_node": "script",
                    "progress": 10,
                    "stage_code": "WRITING_SCRIPT",
                    "stage_params": {},
                    "stage_text": "Generating 6-layer cinema director blueprint...",
                    "steps": cur_steps,
                },
            )
            if updated:
                self._emit_job_and_project(updated)
            blueprint, writer_used, _is_fb, _note = generate_cinema_blueprint(
                settings,
                self.gemini,
                self.video_provider,
                is_sequel=is_sequel,
                parent_summary=str(spec.get("parent_summary") or ""),
            )
            spec["blueprint"] = blueprint
            spec["writer_used"] = writer_used
            w_code = "WRITER_GEMINI" if writer_used == "gemini" else ("WRITER_OPENAI" if writer_used == "openai" else "WRITER_TEMPLATE")
            cur_steps = self._update_step(cur_steps, job["operation"], "plan", status="done", progress=100, detail_code="DONE")
            cur_steps = self._update_step(cur_steps, job["operation"], "script", status="done", progress=100, detail_code=w_code)
            updated = self._update_owned(job_id, dispatch_id, {"spec": spec, "steps": cur_steps})
            if updated:
                self._emit_job_and_project(updated)

        if blueprint is None:
            raise CinemaExecutionError("CHECKPOINT_MISSING", "Job is missing storyboard blueprint.", failed_stage="script")

        auth_dur, auth_rp, budget_contradicted = evaluate_authorized_generation_budget(
            operation=job.get("operation"),
            spec=spec,
            base_duration=job.get("base_duration"),
            target_duration=job.get("target_duration"),
            extension_duration=job.get("extension_duration"),
            storyboard_reel_plan=job.get("_storyboard_reel_plan"),
            shots=job.get("shots"),
        )
        has_post_gen_ev, reconciliation_req = classify_cinema_billing_evidence(
            status=job.get("status"),
            failed_stage=job.get("failed_stage"),
            active_node=job.get("active_node"),
            stage_code=job.get("stage_code"),
            stage_params=job.get("stage_params"),
            error_code=job.get("error_code"),
            failed_reel=job.get("failed_reel"),
            shots=job.get("shots"),
            shots_corrupt=bool(job.get("_shots_corrupt")),
            spec_corrupt=bool(job.get("_spec_corrupt")),
            output_asset_id=job.get("output_asset_id"),
            media_revision=job.get("media_revision"),
            spec=spec,
            blueprint=blueprint if isinstance(blueprint, dict) else None,
            cinema_mode=cinema_mode,
            authorized_duration=auth_dur,
            reel_plan=auth_rp,
            budget_contradicted=budget_contradicted,
        )

        internal_state: dict[str, Any] = {
            "shots": list(job.get("shots") or []),
            "parent_isolated_file": spec.get("parent_isolated_file") or "",
        }

        def _on_checkpoint(st: dict[str, Any]) -> None:
            upd = self._update_owned(job_id, dispatch_id, {"shots": st["shots"]})
            if upd:
                self._emit_job_and_project(upd)

        def _on_progress(stage_code: str, stage_params: dict[str, Any], pct: int) -> None:
            nonlocal cur_steps
            st_name = "rendering" if stage_code == "RENDERING" else ("imaging" if stage_code == "GENERATING_IMAGES" else "videoing")
            node = "render" if st_name == "rendering" else ("images" if st_name == "imaging" else "video")
            cur_steps = self._update_step(cur_steps, job["operation"], node, status="running", progress=pct, detail_code="RUNNING")
            upd = self._update_owned(
                job_id,
                dispatch_id,
                {
                    "status": st_name,
                    "active_node": node,
                    "progress": pct,
                    "stage_code": stage_code,
                    "stage_params": stage_params,
                    "stage_text": stage_code,
                    "steps": cur_steps,
                },
            )
            if upd:
                self._emit_job_and_project(upd)

        if cinema_mode == "storyboard_i2v":
            rendered = execute_legacy_cinema_job(
                work_dir=work_dir,
                settings=settings,
                blueprint=blueprint,
                internal_state=internal_state,
                video_provider=self.video_provider,
                on_checkpoint=_on_checkpoint,
                on_progress=_on_progress,
                from_approved_bp=from_approved,
                selected_resume_mode=selected_resume_mode,
                has_post_gen_billing_evidence=has_post_gen_ev,
                reconciliation_required=reconciliation_req,
                authorized_duration=auth_dur,
                reel_plan=auth_rp,
                poll_interval_sec=self.config.env_video_poll_interval_sec,
            )
        else:
            rendered = execute_native_cinema_job(
                work_dir=work_dir,
                settings=settings,
                blueprint=blueprint,
                internal_state=internal_state,
                video_provider=self.video_provider,
                on_checkpoint=_on_checkpoint,
                on_progress=_on_progress,
                ref_images=ref_images,
                is_sequel=is_sequel,
                from_approved_bp=from_approved,
                selected_resume_mode=selected_resume_mode,
                has_post_gen_billing_evidence=has_post_gen_ev,
                reconciliation_required=reconciliation_req,
                authorized_duration=auth_dur,
                reel_plan=auth_rp,
                poll_interval_sec=self.config.env_video_poll_interval_sec,
            )

        done_steps = [
            make_step("plan", status="done", progress=100, detail_code="DONE"),
            make_step("script", status="done", progress=100, detail_code="APPROVED_BLUEPRINT" if from_approved else "DONE"),
            make_step("images", status="skipped" if cinema_mode == "native_extend" else "done", progress=100, detail_code="SKIPPED" if cinema_mode == "native_extend" else "DONE"),
            make_step("video", status="done", progress=100, detail_code="DONE"),
            make_step("audio", status="done", progress=100, detail_code="NATIVE_AUDIO"),
            make_step("render", status="done", progress=100, detail_code="PUBLISHED"),
        ]
        fresh = self.repo.get_job_raw(job_id) or job
        self._publish_output_video(fresh, dispatch_id, rendered, steps=done_steps)

    def _run_screen_dub(self, job: dict[str, Any], dispatch_id: str) -> None:
        job_id = job["id"]
        spec = dict(job.get("spec") or {})
        phase = str(spec.get("dub_phase") or "analyze")
        sel_resume = job.get("selected_resume_mode")
        if sel_resume == "reanalyze":
            phase = "analyze"
        elif sel_resume == "rerender_dub":
            phase = "render"

        src_aid = str(spec.get("source_asset_id") or "").strip()
        src_row = self.repo.get_asset_row(src_aid) if src_aid else None
        if src_row is None or src_row["project_id"] != job["project_id"] or src_row["kind"] != "source_video":
            raise CinemaExecutionError("MEDIA_PROBE_FAILED", "Source screen recording asset not found or invalid.", failed_stage="analyze")
        src_path = safe_resolve_under(self.config.data_dir, src_row["rel_path"])
        if not src_path.is_file():
            raise CinemaExecutionError("MEDIA_PROBE_FAILED", "Source screen recording file is missing on disk.", failed_stage="analyze")
        # P1-R3-01 & P0-R14-03: Isolate mutable dubbing working files per dispatch AND snapshot the source recording ONCE!
        work_dir = self.config.projects_dir / job["project_id"] / "jobs" / job_id / f"dispatch_{dispatch_id}"
        work_dir.mkdir(parents=True, exist_ok=True)
        snapshot_path = work_dir / "source_snapshot.mp4"
        try:
            shutil.copy2(src_path, snapshot_path)
        except OSError as exc:
            raise CinemaExecutionError("MEDIA_PROBE_FAILED", "Failed to snapshot source screen recording.", failed_stage=phase) from exc

        expected_asset_sha = str(src_row.get("sha256") or "").strip().lower()
        snap_sha = file_sha256(snapshot_path).lower()
        if (
            len(expected_asset_sha) != 64
            or not all(ch in "0123456789abcdef" for ch in expected_asset_sha)
            or snap_sha != expected_asset_sha
        ):
            raise CinemaExecutionError(
                "PRIVACY_SCAN_FAILED",
                "Source screen recording digest does not match its authorized asset record; re-upload or restore original recording.",
                failed_stage="analyze" if phase == "analyze" else "render",
            )

        cur_steps = normalize_steps(job.get("steps") or [], "screen_dub")

        if phase == "analyze":
            cur_steps = self._update_step(cur_steps, "screen_dub", "analyze", status="running", progress=50, detail_code="SCREEN_ANALYZING", detail_params={"progress": 25})
            upd = self._update_owned(
                job_id,
                dispatch_id,
                {
                    "status": "scripting",
                    "active_node": "analyze",
                    "progress": 25,
                    "stage_code": "ANALYZING_SCREEN",
                    "stage_params": {"progress": 25},
                    "stage_text": "Analyzing screen recording and scanning for PII...",
                    "steps": cur_steps,
                },
            )
            if upd:
                self._emit_job_and_project(upd)

            plan = analyze_screen_recording(
                snapshot_path,
                src_aid,
                context=str(spec.get("context") or ""),
                voice=str(spec.get("voice") or "zh-CN-XiaoxiaoNeural"),
                locale=str(spec.get("locale") or "zh-CN"),
                show_hud=bool(spec.get("show_hud", True)),
                gemini=self.gemini,
                video_provider=self.video_provider,
                work_dir=work_dir,
            )
            review_steps = [
                make_step("upload", status="done", progress=100, detail_code="SOURCE_UPLOADED"),
                make_step("analyze", status="done", progress=100, detail_code="DONE"),
                make_step(
                    "review",
                    status="running",
                    progress=50,
                    detail_code="REVIEW_REQUIRED",
                    detail_params={"privacy_count": len(plan["privacy_items"]), "step_count": len(plan["steps"])},
                ),
                make_step("audio", status="pending", progress=0, detail_code="PENDING"),
                make_step("render", status="pending", progress=0, detail_code="PENDING"),
            ]
            # P0-R14-03: Verify analyzed plan digest AND live source integrity inside commit transaction before exposing awaiting_review!
            with self.repo.db.transaction() as conn:
                cur_chk = self.repo.get_job_raw(job_id, conn)
                if cur_chk is None or str(cur_chk.get("dispatch_id")) != dispatch_id or str(cur_chk.get("worker_owner") or "") != self.owner_id:
                    raise WorkerFencedError(f"Worker {self.owner_id} lost ownership of job {job_id}.")
                fresh_src = self.repo.get_asset_row(src_aid, conn)
                live_ok = False
                if (
                    str(plan.get("source_sha256") or "").strip().lower() == snap_sha
                    and fresh_src is not None
                    and fresh_src["project_id"] == job["project_id"]
                    and fresh_src["kind"] == "source_video"
                    and str(fresh_src.get("sha256") or "").strip().lower() == snap_sha
                ):
                    try:
                        live_src_p = safe_resolve_under(self.config.data_dir, str(fresh_src["rel_path"]))
                        live_ok = live_src_p.is_file() and file_sha256(live_src_p).lower() == snap_sha
                    except Exception:
                        live_ok = False
                if not live_ok:
                    raise CinemaExecutionError(
                        "PRIVACY_SCAN_FAILED",
                        "Source screen recording changed during analysis; reanalyze is required.",
                        failed_stage="analyze",
                    )
                done_analyze = self.repo.update_job_fields(
                    job_id,
                    {
                        "status": "awaiting_review",
                        "active_node": "review",
                        "progress": 50,
                        "stage_code": "AWAITING_REVIEW",
                        "stage_params": {"privacy_count": len(plan["privacy_items"]), "step_count": len(plan["steps"])},
                        "stage_text": "Analysis complete; awaiting privacy & narration review.",
                        "steps": review_steps,
                        "dub_plan": plan,
                        "dispatch_claimed_at": None,
                        "worker_owner": None,
                        "selected_resume_mode": None,
                    },
                    conn=conn,
                )
            if done_analyze:
                self._emit_job_and_project(done_analyze)
            return

        dub_plan = job.get("dub_plan")
        if not isinstance(dub_plan, dict):
            raise CinemaExecutionError("PRIVACY_SCAN_FAILED", "Job has no valid saved dub_plan.", failed_stage="render")
        # P0-R9-05 & P0-R14-03: Enforce exact source recording identity match between reviewed dub_plan and immutable dispatch snapshot!
        if str(dub_plan.get("source_asset_id") or "").strip() != src_aid:
            raise CinemaExecutionError(
                "PRIVACY_SCAN_FAILED",
                "Stored dub_plan source_asset_id does not match the job source recording; reanalyze required.",
                failed_stage="render",
            )
        src_probe = probe_av_streams(snapshot_path)
        if src_probe.get("probe_error") or not src_probe["valid_video"] or int(src_probe.get("video_stream_count", 0)) != 1:
            raise CinemaExecutionError("MEDIA_PROBE_FAILED", "Source recording failed single-stream validation.", failed_stage="render")
        if not dub_plan_matches_source_probe(
            dub_plan,
            src_probe,
            source_path=snapshot_path,
            expected_asset_sha256=expected_asset_sha,
            use_cache=False,
        ):
            raise CinemaExecutionError(
                "PRIVACY_SCAN_FAILED",
                "Reviewed source metadata does not match the snapshotted source recording; reanalyze required.",
                failed_stage="render",
            )
        try:
            validate_dub_plan(dub_plan, float(src_probe.get("raw_duration") or src_probe["duration"]))
        except ApiError as exc:
            raise CinemaExecutionError("PRIVACY_SCAN_FAILED", exc.error, failed_stage="render") from exc

        def _on_dub_progress(stage_code: str, params: dict[str, Any], pct: int) -> None:
            nonlocal cur_steps
            # P2-07: keep render phase progress monotonically >= 55% and update step nodes
            mapped_pct = max(58, min(95, 55 + int(pct * 0.42)))
            node = "audio" if stage_code == "GENERATING_NARRATION" else "render"
            cur_steps = self._update_step(cur_steps, "screen_dub", node, status="running", progress=pct, detail_code="RUNNING")
            upd = self._update_owned(
                job_id,
                dispatch_id,
                {
                    "status": "rendering",
                    "active_node": node,
                    "progress": mapped_pct,
                    "stage_code": stage_code,
                    "stage_params": params,
                    "stage_text": stage_code,
                    "steps": cur_steps,
                },
            )
            if upd:
                self._emit_job_and_project(upd)

        out_path = work_dir / f"dub_v{int(job.get('media_revision') or 0) + 1}.mp4"
        rendered = render_screen_dub(
            snapshot_path,
            dub_plan,
            work_dir / "dub_render_tmp",
            out_path,
            tts_provider=self.tts_provider,
            on_progress=_on_dub_progress,
        )
        done_steps = [
            make_step("upload", status="done", progress=100, detail_code="SOURCE_UPLOADED"),
            make_step("analyze", status="done", progress=100, detail_code="DONE"),
            make_step("review", status="done", progress=100, detail_code="DONE"),
            make_step("audio", status="done", progress=100, detail_code="DONE"),
            make_step("render", status="done", progress=100, detail_code="PUBLISHED"),
        ]
        fresh = self.repo.get_job_raw(job_id) or job
        self._publish_output_video(
            fresh,
            dispatch_id,
            rendered,
            steps=done_steps,
            expected_source_sha256=snap_sha,
            expected_source_asset_id=src_aid,
        )
