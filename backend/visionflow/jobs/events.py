from __future__ import annotations

import json
import queue
import threading
from typing import Any, Callable

from visionflow.db.database import utc_now_iso
from visionflow.jobs.state_machine import strip_private_fields

_CLOSE_SENTINEL = object()


class SSESubscription:
    """Single SSE subscriber queue with monotonic per-connection event IDs, staging support, and lock-safe close."""

    def __init__(
        self,
        bus: "EventBus",
        session_id: str | None,
        *,
        max_queue: int = 256,
    ) -> None:
        self._bus = bus
        self.session_id = session_id
        self._max_queue = max(8, int(max_queue))
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=self._max_queue)
        self._closed = threading.Event()
        self._revoked = False
        self._staging = True
        self._staging_buffer: list[tuple[str, dict[str, Any]]] = []
        self._overflowed = False
        self._next_id = 0

    @property
    def is_closed(self) -> bool:
        return self._closed.is_set()

    def _enqueue_from_bus(self, event_name: str, safe_payload: dict[str, Any]) -> bool:
        """Called during publish/handoff. NEVER acquires EventBus._lock (prevents P1-16 deadlock!).

        Returns False if the subscription overflowed or is closed and should be detached by caller outside lock.
        """
        if self._closed.is_set() or self._revoked or self._overflowed:
            return False
        if self._staging:
            if len(self._staging_buffer) >= self._max_queue - 1:
                self._overflowed = True
                return False
            self._staging_buffer.append((event_name, safe_payload))
            return True
        try:
            self._queue.put_nowait((event_name, safe_payload))
            return True
        except queue.Full:
            self._overflowed = True
            return False

    def _signal_close_local(self) -> None:
        """Close queue locally without calling back into EventBus (safe to invoke anywhere)."""
        if self._closed.is_set():
            return
        self._closed.set()
        try:
            self._queue.put_nowait(_CLOSE_SENTINEL)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(_CLOSE_SENTINEL)
            except queue.Full:
                pass

    def close(self) -> None:
        self._signal_close_local()
        self._bus.unsubscribe(self)

    def next_event(self, *, timeout: float = 15.0) -> tuple[int, str, dict[str, Any]] | None:
        """Return (event_id, event_name, payload), ping on timeout, or None when closed/overflowed/revoked."""
        if (self._closed.is_set() or self._revoked or self._overflowed) and self._queue.empty():
            return None
        try:
            item = self._queue.get(timeout=timeout)
        except queue.Empty:
            if self._closed.is_set() or self._revoked or self._overflowed:
                return None
            self._next_id += 1
            return self._next_id, "ping", {"server_time": utc_now_iso()}

        if item is _CLOSE_SENTINEL:
            return None
        event_name, payload = item
        self._next_id += 1
        return self._next_id, event_name, payload

    def format_frame(self, event_id: int, event_name: str, payload: dict[str, Any]) -> str:
        compact = json.dumps(strip_private_fields(payload), ensure_ascii=False, separators=(",", ":"))
        return f"id: {event_id}\nevent: {event_name}\ndata: {compact}\n\n"


class EventBus:
    """Gapless, deadlock-free, revocation-safe SSE event bus (fixes P1-15 & P1-16)."""

    def __init__(self, *, max_queue: int = 256) -> None:
        self._lock = threading.Lock()
        self._subscribers: set[SSESubscription] = set()
        self._max_queue = max(8, int(max_queue))

    def subscribe(
        self,
        *,
        session_id: str | None,
        snapshot_fn: Callable[[], dict[str, Any]],
        session_validator: Callable[[str], bool] | None = None,
    ) -> SSESubscription:
        """Register revocable subscription BEFORE acquiring snapshot; never re-enter lock on overflow."""
        sub = SSESubscription(self, session_id=session_id, max_queue=self._max_queue)
        with self._lock:
            self._subscribers.add(sub)

        try:
            snapshot_payload = strip_private_fields(snapshot_fn())
        except Exception:
            with self._lock:
                self._subscribers.discard(sub)
            sub._signal_close_local()
            raise

        # P1-15: Revalidate session after snapshot construction before emitting anything!
        session_still_valid = True
        if session_id and session_validator is not None:
            session_still_valid = bool(session_validator(session_id))

        should_close = False
        with self._lock:
            if sub._revoked or sub._closed.is_set() or sub._overflowed or not session_still_valid:
                self._subscribers.discard(sub)
                should_close = True
            else:
                buffered = sub._staging_buffer
                sub._staging_buffer = []
                sub._staging = False
                # Deliver snapshot first, then buffered events; if queue fills, detach WITHOUT re-entering lock!
                ok = sub._enqueue_from_bus("snapshot", snapshot_payload)
                if ok:
                    for ev_name, ev_payload in buffered:
                        if not sub._enqueue_from_bus(ev_name, ev_payload):
                            ok = False
                            break
                if not ok:
                    self._subscribers.discard(sub)
                    should_close = True

        if should_close:
            sub._signal_close_local()
        return sub

    def unsubscribe(self, sub: SSESubscription) -> None:
        with self._lock:
            self._subscribers.discard(sub)

    def publish(self, event_name: str, payload: dict[str, Any]) -> None:
        safe = strip_private_fields(payload)
        overflowed: list[SSESubscription] = []
        with self._lock:
            for sub in list(self._subscribers):
                if not sub._enqueue_from_bus(event_name, safe):
                    self._subscribers.discard(sub)
                    overflowed.append(sub)
        for sub in overflowed:
            sub._signal_close_local()

    def revoke_session(self, session_id: str) -> int:
        """P1-15: Immediately revoke & close EVERY subscription for session_id, including staging snapshots!"""
        if not session_id:
            return 0
        targets: list[SSESubscription] = []
        with self._lock:
            for sub in list(self._subscribers):
                if sub.session_id == session_id:
                    sub._revoked = True
                    self._subscribers.discard(sub)
                    targets.append(sub)
        for sub in targets:
            sub._signal_close_local()
        return len(targets)

    def close_all(self) -> None:
        with self._lock:
            targets = list(self._subscribers)
            self._subscribers.clear()
        for sub in targets:
            sub._signal_close_local()
