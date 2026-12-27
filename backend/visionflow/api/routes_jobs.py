from __future__ import annotations

from typing import Any, Callable

from fastapi import APIRouter, Depends, Query

from visionflow.api.auth import AuthManager, create_auth_dependency
from visionflow.api.schemas import JobOperation, JobStatus
from visionflow.db.repositories import RUNNING_JOB_STATUSES, Repository
from visionflow.errors import ApiError
from visionflow.jobs.state_machine import project_job_public


def build_jobs_router(
    repo: Repository,
    auth: AuthManager,
    *,
    publish_event: Callable[[str, dict[str, Any]], None] | None = None,
) -> APIRouter:
    auth_dep = Depends(create_auth_dependency(auth))
    router = APIRouter(prefix="/api/jobs", tags=["jobs"], dependencies=[auth_dep])

    def _emit(event: str, payload: dict[str, Any]) -> None:
        if publish_event is not None:
            publish_event(event, payload)

    @router.get("")
    def list_jobs(
        project_id: str | None = Query(default=None),
        status: JobStatus | None = Query(default=None),
        operation: JobOperation | None = Query(default=None),
        parent_job_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        rows = repo.list_jobs_raw(
            project_id=project_id,
            status=status,
            operation=operation,
            parent_job_id=parent_job_id,
        )
        return {"items": [project_job_public(r) for r in rows]}

    @router.get("/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        row = repo.get_job_raw(job_id)
        if row is None:
            raise ApiError(404, "JOB_NOT_FOUND", "Job not found.")
        return project_job_public(row)

    @router.delete("/{job_id}")
    def delete_job(job_id: str) -> dict[str, Any]:
        proj_dto: dict[str, Any] | None = None
        project_id = ""
        with repo.db.transaction() as conn:
            row = repo.get_job_raw(job_id, conn)
            if row is None:
                raise ApiError(404, "JOB_NOT_FOUND", "Job not found.")
            if row["status"] in RUNNING_JOB_STATUSES or row.get("dispatch_claimed_at") is not None:
                raise ApiError(
                    409,
                    "JOB_BUSY",
                    "Cannot delete an active or running job.",
                    {"job_ids": [job_id]},
                )
            project_id = str(row["project_id"])
            # Delete job record ONLY — never delete idempotency_keys or child isolated sequel media!
            conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
            proj_row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
            if proj_row:
                proj_dto = repo._project_from_row(conn, proj_row)

        _emit("job.deleted", {"job_id": job_id, "project_id": project_id})
        if proj_dto is not None:
            _emit("project.updated", {"project": proj_dto})
        return {"ok": True}

    return router
