"""Acknowledgement-aware EventBus telemetry without payload retention."""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Collection
from datetime import UTC, datetime
from typing import Any

from src.observability.latency import LatencyObserver, latency_metrics


class LatencyEventObserver:
    """Translate durable consumer hooks into bounded stage measurements.

    The bus invokes observers synchronously. Every operation here is local and
    nonblocking; observer failures are isolated by EventBus and cannot alter ACKs.
    """

    def __init__(
        self,
        observer: LatencyObserver = latency_metrics,
        *,
        max_in_flight: int = 256,
        clock=time.perf_counter,
        include_event_types: Collection[Any] | None = None,
        exclude_event_types: Collection[Any] = (),
    ) -> None:
        if max_in_flight < 1:
            raise ValueError("max_in_flight must be positive")
        self.observer = observer
        self.max_in_flight = max_in_flight
        self.clock = clock
        self._include_event_types = (
            None
            if include_event_types is None
            else frozenset(self._event_type_name(item) for item in include_event_types)
        )
        self._exclude_event_types = frozenset(
            self._event_type_name(item) for item in exclude_event_types
        )
        self._states: OrderedDict[tuple[str, str, str], dict[str, Any]] = OrderedDict()

    @staticmethod
    def _event_type_name(value: Any) -> str:
        return str(getattr(value, "value", value))

    @staticmethod
    def _key(details: dict[str, Any]) -> tuple[str, str, str]:
        return (
            str(details.get("stream_key") or ""),
            str(details.get("group_name") or ""),
            str(details.get("msg_id") or ""),
        )

    def _observes(self, event: Any) -> bool:
        # Malformed events retain the existing error telemetry. Filtering applies
        # to valid routed events whose handler is known to be a no-op.
        if event is None:
            return True
        event_type = self._event_type_name(getattr(event, "event_type", None))
        if self._include_event_types is not None and event_type not in self._include_event_types:
            return False
        return event_type not in self._exclude_event_types

    def _state(self, details: dict[str, Any]) -> dict[str, Any]:
        key = self._key(details)
        state = self._states.get(key)
        if state is None:
            event = details.get("event")
            state = {
                "event": event,
                "msg_id": details.get("msg_id"),
                "stream": details.get("stream_key"),
                "dequeued_at": datetime.now(UTC),
                "dequeued_monotonic": self.clock(),
                "started": None,
                "ended": None,
                "redelivered": bool(details.get("redelivery")),
            }
            self._states[key] = state
            if len(self._states) > self.max_in_flight:
                self._states.popitem(last=False)
        else:
            self._states.move_to_end(key)
            if details.get("event") is not None:
                state["event"] = details["event"]
        return state

    def _record(
        self,
        state: dict[str, Any],
        *,
        acked_at: float | None,
        outcome: str,
        error: BaseException | None = None,
    ) -> None:
        event = state.get("event")
        now = self.clock()
        started = state.get("started")
        ended = state.get("ended") or now
        self.observer.record_stage(
            trace_id=getattr(event, "trace_id", None) or state.get("msg_id") or "unknown",
            stage=getattr(event, "stage", None) or "invalid",
            event_type=getattr(event, "event_type", None),
            symbol=getattr(event, "symbol", None),
            stream_id=state.get("stream"),
            message_id=state.get("msg_id"),
            published_at=getattr(event, "timestamp", None),
            dequeued_at=state.get("dequeued_at"),
            started_at=started,
            ended_at=ended,
            acked_at=acked_at,
            outcome=outcome,
            redelivery_count=1 if state.get("redelivered") else 0,
            error=error,
        )

    def __call__(self, hook: str, details: dict[str, Any]) -> None:
        if details.get("duplicate") or not self._observes(details.get("event")):
            return
        key = self._key(details)
        if hook == "dequeue":
            # Replace only a completed prior observation. A duplicate in-flight
            # dequeue was filtered above and cannot reset its monotonic start.
            self._states.pop(key, None)
            self._state(details)
            return
        if hook == "redelivery":
            state = self._state(details)
            state["redelivered"] = True
            return
        if hook == "start":
            state = self._state(details)
            state["started"] = self.clock()
            return
        if hook == "end":
            state = self._state(details)
            state["ended"] = self.clock()
            if not details.get("success", False):
                self._states.pop(key, None)
                # EventBus supplies text to observers. Use a message-free generic
                # error so telemetry never retains provider payloads or queries.
                self._record(state, acked_at=None, outcome="error", error=RuntimeError())
            return
        if hook == "ack":
            state = self._states.pop(key, None)
            if state is not None:
                self._record(state, acked_at=self.clock(), outcome="success")
