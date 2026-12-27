from __future__ import annotations

import asyncio
from typing import Any, Callable

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from visionflow.api.auth import AuthManager
from visionflow.jobs.events import EventBus


def build_events_router(
    auth: AuthManager,
    event_bus: EventBus,
    snapshot_fn: Callable[[], dict[str, Any]],
    *,
    heartbeat_sec: float = 15.0,
) -> APIRouter:
    router = APIRouter(tags=["events"])

    @router.get("/api/events")
    async def stream_events(request: Request) -> StreamingResponse:
        # Validate auth before opening the SSE stream; returns cookie session_id if cookie-authed
        session_id = auth.require_request_auth(request)
        validator = auth.is_session_valid if session_id else None
        sub = event_bus.subscribe(
            session_id=session_id,
            snapshot_fn=snapshot_fn,
            session_validator=validator,
        )
        if sub.is_closed:
            from visionflow.errors import ApiError

            raise ApiError(401, "INVALID_TOKEN", "Session was revoked.")

        async def _event_generator():
            try:
                yield "retry: 3000\n\n"
                while not sub.is_closed:
                    if await request.is_disconnected():
                        break
                    # P1-03 / P1-15: Revalidate active cookie session TTL & token rotation continuously!
                    if session_id and not auth.is_session_valid(session_id):
                        break
                    item = await asyncio.to_thread(sub.next_event, timeout=heartbeat_sec)
                    if item is None:
                        break
                    if session_id and not auth.is_session_valid(session_id):
                        break
                    event_id, event_name, payload = item
                    yield sub.format_frame(event_id, event_name, payload)
            finally:
                sub.close()

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream; charset=utf-8",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    return router
