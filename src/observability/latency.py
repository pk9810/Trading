"""Low-overhead, in-process latency instrumentation.

Local elapsed times always come from ``perf_counter``. Wall-clock timestamps are
only used to calculate queue/backlog age from an external event timestamp. Naive
values are normalized as UTC for compatibility with the production TradeEvent
producer. No payloads, exception messages, queries, or prompts are retained.

The hot path is O(1): bounded deques retain recent samples and an OrderedDict
bounds the number of label series. Percentiles are calculated only by snapshot().
"""

from __future__ import annotations

import asyncio
import math
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Mapping
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from types import MappingProxyType
from typing import Any, TypeAlias

Timestamp: TypeAlias = datetime | str | int | float
Clock: TypeAlias = Callable[[], float]
WallClock: TypeAlias = Callable[[], datetime]

DEPENDENCIES = frozenset({"market_data", "llm", "database", "broker", "lock", "stream"})
_COUNTER_NAMES = (
    "timeout",
    "cap",
    "fallback",
    "redelivery",
    "invalid_timestamp",
    "invalid_duration",
    "error",
    "stage_record",
    "dependency_record",
    "evicted_record",
    "evicted_sample",
    "evicted_series",
)
_COUNTER_ALIASES = {
    "timeouts": "timeout",
    "caps": "cap",
    "fallbacks": "fallback",
    "redeliveries": "redelivery",
    "invalid_timestamps": "invalid_timestamp",
    "errors": "error",
}


class Dependency(str, Enum):
    MARKET_DATA = "market_data"
    LLM = "llm"
    DATABASE = "database"
    BROKER = "broker"
    LOCK = "lock"
    STREAM = "stream"


def classify_error(error: BaseException | type[BaseException]) -> str:
    """Return a bounded classification, never the exception's message."""

    if isinstance(error, type) and issubclass(error, BaseException):
        error_class = error
    else:
        error_class = type(error)
    if issubclass(error_class, (TimeoutError, asyncio.TimeoutError)):
        return "timeout"
    if issubclass(error_class, asyncio.CancelledError):
        return "cancelled"
    return error_class.__name__[:128]


def _text(value: Any, *, limit: int = 128) -> str:
    enum_value = getattr(value, "value", value)
    return str(enum_value)[:limit]


def _isoformat(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.isoformat().replace("+00:00", "Z")


@dataclass(frozen=True, slots=True)
class StageRecord:
    """A structured, payload-free record of one stage execution.

    published_at/dequeued_at are UTC datetimes. started_at/ended_at/acked_at are
    perf_counter readings and must not be compared with wall-clock timestamps or
    readings from another process.
    """

    trace_id: str
    stage: str
    event_type: str | None = None
    symbol: str | None = None
    stream_id: str | None = None
    message_id: str | None = None
    published_at: datetime | None = None
    dequeued_at: datetime | None = None
    started_at: float | None = None
    ended_at: float | None = None
    acked_at: float | None = None
    queue_wait_seconds: float | None = None
    service_seconds: float | None = None
    ack_seconds: float | None = None
    outcome: str = "success"
    redelivery_count: int = 0
    error_type: str | None = None
    dependency_seconds: Mapping[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable copy without sharing mutable state."""

        return {
            "trace_id": self.trace_id,
            "stage": self.stage,
            "event_type": self.event_type,
            "symbol": self.symbol,
            "stream_id": self.stream_id,
            "message_id": self.message_id,
            "published_at": _isoformat(self.published_at),
            "dequeued_at": _isoformat(self.dequeued_at),
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "acked_at": self.acked_at,
            "queue_wait_seconds": self.queue_wait_seconds,
            "service_seconds": self.service_seconds,
            "ack_seconds": self.ack_seconds,
            "outcome": self.outcome,
            "redelivery_count": self.redelivery_count,
            "error_type": self.error_type,
            "dependency_seconds": dict(self.dependency_seconds),
        }


class _Distribution:
    __slots__ = ("capacity", "count", "total", "minimum", "maximum", "samples", "evicted")

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.count = 0
        self.total = 0.0
        self.minimum: float | None = None
        self.maximum: float | None = None
        self.samples: deque[float] = deque(maxlen=capacity)
        self.evicted = 0

    def add(self, value: float) -> bool:
        evicted = self.capacity == 0 or len(self.samples) == self.capacity
        if evicted:
            self.evicted += 1
        self.samples.append(value)
        self.count += 1
        self.total += value
        self.minimum = value if self.minimum is None else min(self.minimum, value)
        self.maximum = value if self.maximum is None else max(self.maximum, value)
        return evicted

    @staticmethod
    def _percentile(ordered: list[float], percentile: float) -> float:
        # Nearest-rank percentiles are stable for small latency windows and do
        # not invent an interpolated timing that was never observed.
        rank = max(1, math.ceil(percentile * len(ordered)))
        return ordered[rank - 1]

    def snapshot(self) -> dict[str, float | int | None]:
        ordered = sorted(self.samples)
        return {
            "count": self.count,
            "window_count": len(ordered),
            "sample_capacity": self.capacity,
            "evicted": self.evicted,
            "min": self.minimum,
            "max": self.maximum,
            "mean": self.total / self.count if self.count else None,
            "p50": self._percentile(ordered, 0.50) if ordered else None,
            "p95": self._percentile(ordered, 0.95) if ordered else None,
            "p99": self._percentile(ordered, 0.99) if ordered else None,
        }


_ACTIVE_STAGE: ContextVar[StageTimer | None] = ContextVar("active_latency_stage", default=None)


class LatencyObserver:
    """Thread-safe bounded latency aggregation for async workers and watchdogs."""

    def __init__(
        self,
        *,
        sample_capacity: int = 1024,
        record_capacity: int = 256,
        max_series: int = 64,
        clock: Clock | None = None,
        wall_clock: WallClock | None = None,
    ) -> None:
        if sample_capacity < 0 or record_capacity < 0:
            raise ValueError("sample and record capacities must be non-negative")
        if max_series < 1:
            raise ValueError("max_series must be at least one")
        self.sample_capacity = sample_capacity
        self.record_capacity = record_capacity
        self.max_series = max_series
        self._clock = clock or time.perf_counter
        self._wall_clock = wall_clock or (lambda: datetime.now(timezone.utc))
        self._lock = threading.RLock()
        self._distributions: OrderedDict[tuple[str, str, str], _Distribution] = OrderedDict()
        self._records: deque[StageRecord] = deque(maxlen=record_capacity)
        self._counters = {name: 0 for name in _COUNTER_NAMES}
        self._backlog: OrderedDict[str, dict[str, int | float | None]] = OrderedDict()
        self._scheduler_ticks: OrderedDict[str, tuple[float, float | None]] = OrderedDict()

    @staticmethod
    def _dependency_name(dependency: str | Dependency) -> str:
        name = _text(dependency, limit=32)
        if name not in DEPENDENCIES:
            allowed = ", ".join(sorted(DEPENDENCIES))
            raise ValueError(f"unknown dependency {name!r}; expected one of: {allowed}")
        return name

    def _bump(self, name: str, amount: int = 1) -> None:
        with self._lock:
            self._counters[name] += amount

    def _timestamp(self, value: Timestamp | None) -> datetime | None:
        if value is None:
            return None
        try:
            if isinstance(value, datetime):
                parsed = value
            elif isinstance(value, str):
                parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                if not math.isfinite(value):
                    raise ValueError("non-finite timestamp")
                parsed = datetime.fromtimestamp(value, timezone.utc)
            else:
                raise ValueError("unsupported timestamp")
            if parsed.tzinfo is None:
                # TradeEvent.timestamp is produced with datetime.utcnow(). Treat
                # that persisted naive-UTC contract as UTC at this telemetry edge.
                parsed = parsed.replace(tzinfo=timezone.utc)
            elif parsed.utcoffset() is None:
                raise ValueError("timestamp has no valid timezone")
            return parsed.astimezone(timezone.utc)
        except (ValueError, TypeError, OverflowError, OSError):
            self._bump("invalid_timestamp")
            return None

    def _duration(
        self,
        value: float | int | None,
        *,
        timestamp_related: bool = False,
    ) -> float | None:
        if value is None:
            return None
        counter = "invalid_timestamp" if timestamp_related else "invalid_duration"
        try:
            duration = float(value)
        except (TypeError, ValueError, OverflowError):
            self._bump(counter)
            return None
        if not math.isfinite(duration):
            self._bump(counter)
            return None
        if duration < 0:
            self._bump(counter)
            return 0.0
        return duration

    def _prepare_timestamps(
        self,
        published_at: Timestamp | None,
        dequeued_at: Timestamp | None,
        queue_wait_seconds: float | None,
    ) -> tuple[datetime | None, datetime | None, float | None]:
        published = self._timestamp(published_at)
        dequeued = self._timestamp(dequeued_at)
        if queue_wait_seconds is not None:
            queue_wait = self._duration(queue_wait_seconds, timestamp_related=True)
        else:
            queue_wait = None
            if published is not None:
                if dequeued is None and dequeued_at is None:
                    dequeued = self._timestamp(self._wall_clock())
                if dequeued is not None:
                    queue_wait = self._duration(
                        (dequeued - published).total_seconds(),
                        timestamp_related=True,
                    )
        return published, dequeued, queue_wait

    def _observe_locked(self, category: str, name: str, metric: str, value: float) -> None:
        key = (category, name, metric)
        distribution = self._distributions.get(key)
        if distribution is None:
            distribution = _Distribution(self.sample_capacity)
            self._distributions[key] = distribution
            if len(self._distributions) > self.max_series:
                self._distributions.popitem(last=False)
                self._counters["evicted_series"] += 1
        else:
            self._distributions.move_to_end(key)
        if distribution.add(value):
            self._counters["evicted_sample"] += 1

    @staticmethod
    def _error_details(
        error: BaseException | type[BaseException] | None,
        outcome: str | None,
    ) -> tuple[str, str | None]:
        error_type = classify_error(error) if error is not None else None
        if outcome is None:
            if error_type == "timeout":
                outcome = "timeout"
            elif error_type is not None:
                outcome = "error"
            else:
                outcome = "success"
        return _text(outcome, limit=32), error_type

    def _record_stage(
        self,
        *,
        trace_id: Any,
        stage: Any,
        event_type: Any = None,
        symbol: Any = None,
        stream_id: Any = None,
        message_id: Any = None,
        published_at: datetime | None,
        dequeued_at: datetime | None,
        started_at: float | None,
        ended_at: float | None,
        acked_at: float | None,
        queue_wait_seconds: float | None,
        service_seconds: float | None,
        outcome: str | None,
        redelivery_count: int,
        error: BaseException | type[BaseException] | None,
        dependency_seconds: Mapping[str, float] | None,
    ) -> StageRecord:
        if service_seconds is None and started_at is not None and ended_at is not None:
            service_seconds = ended_at - started_at
        service = self._duration(service_seconds)
        ack_seconds = None
        if started_at is not None and acked_at is not None:
            ack_seconds = self._duration(acked_at - started_at)
        try:
            redeliveries = max(0, int(redelivery_count))
        except (TypeError, ValueError, OverflowError):
            self._bump("invalid_duration")
            redeliveries = 0
        if redeliveries != redelivery_count:
            self._bump("invalid_duration")
        outcome_name, error_type = self._error_details(error, outcome)

        dependencies: dict[str, float] = {}
        if dependency_seconds:
            for raw_name, raw_seconds in dependency_seconds.items():
                name = self._dependency_name(raw_name)
                seconds = self._duration(raw_seconds)
                if seconds is not None:
                    dependencies[name] = dependencies.get(name, 0.0) + seconds

        record = StageRecord(
            trace_id=_text(trace_id),
            stage=_text(stage, limit=64),
            event_type=_text(event_type, limit=64) if event_type is not None else None,
            symbol=_text(symbol, limit=32) if symbol is not None else None,
            stream_id=_text(stream_id) if stream_id is not None else None,
            message_id=_text(message_id) if message_id is not None else None,
            published_at=published_at,
            dequeued_at=dequeued_at,
            started_at=started_at,
            ended_at=ended_at,
            acked_at=acked_at,
            queue_wait_seconds=queue_wait_seconds,
            service_seconds=service,
            ack_seconds=ack_seconds,
            outcome=outcome_name,
            redelivery_count=redeliveries,
            error_type=error_type,
            dependency_seconds=MappingProxyType(dependencies),
        )

        with self._lock:
            stage_name = record.stage
            if queue_wait_seconds is not None:
                self._observe_locked("stages", stage_name, "queue_wait_seconds", queue_wait_seconds)
            if service is not None:
                self._observe_locked("stages", stage_name, "service_seconds", service)
            if ack_seconds is not None:
                self._observe_locked("stages", stage_name, "ack_seconds", ack_seconds)

            self._counters["stage_record"] += 1
            events = set()
            if outcome_name in {"timeout", "cap", "fallback"}:
                events.add(outcome_name)
            if error_type == "timeout":
                events.add("timeout")
            for event in events:
                self._counters[event] += 1
            if error_type is not None:
                self._counters["error"] += 1
            if redeliveries:
                self._counters["redelivery"] += redeliveries

            if self.record_capacity == 0 or len(self._records) == self.record_capacity:
                self._counters["evicted_record"] += 1
            self._records.append(record)
        return record

    def record_stage(
        self,
        *,
        trace_id: Any,
        stage: Any,
        event_type: Any = None,
        symbol: Any = None,
        stream_id: Any = None,
        message_id: Any = None,
        published_at: Timestamp | None = None,
        dequeued_at: Timestamp | None = None,
        started_at: float | None = None,
        ended_at: float | None = None,
        acked_at: float | None = None,
        queue_wait_seconds: float | None = None,
        service_seconds: float | None = None,
        outcome: str | None = None,
        redelivery_count: int = 0,
        error: BaseException | type[BaseException] | None = None,
        dependency_seconds: Mapping[str, float] | None = None,
    ) -> StageRecord:
        """Record an already-measured stage without retaining its payload."""

        published, dequeued, queue_wait = self._prepare_timestamps(
            published_at,
            dequeued_at,
            queue_wait_seconds,
        )
        return self._record_stage(
            trace_id=trace_id,
            stage=stage,
            event_type=event_type,
            symbol=symbol,
            stream_id=stream_id,
            message_id=message_id,
            published_at=published,
            dequeued_at=dequeued,
            started_at=started_at,
            ended_at=ended_at,
            acked_at=acked_at,
            queue_wait_seconds=queue_wait,
            service_seconds=service_seconds,
            outcome=outcome,
            redelivery_count=redelivery_count,
            error=error,
            dependency_seconds=dependency_seconds,
        )

    def start_stage(
        self,
        trace_id: Any,
        stage: Any,
        *,
        event_type: Any = None,
        symbol: Any = None,
        stream_id: Any = None,
        message_id: Any = None,
        published_at: Timestamp | None = None,
        dequeued_at: Timestamp | None = None,
        queue_wait_seconds: float | None = None,
        redelivery_count: int = 0,
    ) -> StageTimer:
        """Start a stage timer; use with/async with or call finish() manually."""

        started = self._clock()
        published, dequeued, queue_wait = self._prepare_timestamps(
            published_at,
            dequeued_at,
            queue_wait_seconds,
        )
        return StageTimer(
            self,
            trace_id=trace_id,
            stage=stage,
            event_type=event_type,
            symbol=symbol,
            stream_id=stream_id,
            message_id=message_id,
            published_at=published,
            dequeued_at=dequeued,
            queue_wait_seconds=queue_wait,
            redelivery_count=redelivery_count,
            started_at=started,
        )

    stage = start_stage

    def time_dependency(self, dependency: str | Dependency) -> DependencyTimer:
        """Start a dependency timer supporting both with and async with."""

        return DependencyTimer(self, self._dependency_name(dependency), self._clock())

    dependency = time_dependency
    start_dependency = time_dependency

    def record_dependency(
        self,
        dependency: str | Dependency,
        seconds: float,
        *,
        outcome: str | None = None,
        error: BaseException | type[BaseException] | None = None,
    ) -> float | None:
        """Record a dependency duration measured independently by the caller."""

        name = self._dependency_name(dependency)
        duration = self._duration(seconds)
        outcome_name, error_type = self._error_details(error, outcome)
        with self._lock:
            self._counters["dependency_record"] += 1
            if duration is not None:
                self._observe_locked("dependencies", name, "service_seconds", duration)
            events = set()
            if outcome_name in {"timeout", "cap", "fallback"}:
                events.add(outcome_name)
            if error_type == "timeout":
                events.add("timeout")
            for event in events:
                self._counters[event] += 1
            if error_type is not None:
                self._counters["error"] += 1
        return duration

    def increment_counter(self, name: str, amount: int = 1) -> None:
        """Increment a fixed-cardinality counter (timeout/cap/fallback/etc.)."""

        canonical = _COUNTER_ALIASES.get(name, name)
        if canonical not in self._counters:
            raise ValueError(f"unknown counter {name!r}")
        if not isinstance(amount, int) or isinstance(amount, bool) or amount < 0:
            raise ValueError("counter amount must be a non-negative integer")
        self._bump(canonical, amount)

    def set_backlog(
        self,
        stream: Any,
        depth: int,
        oldest_age_seconds: float | None = None,
        *,
        oldest_published_at: Timestamp | None = None,
    ) -> None:
        """Set bounded per-stream depth and oldest-item age gauges."""

        if not isinstance(depth, int) or isinstance(depth, bool) or depth < 0:
            raise ValueError("backlog depth must be a non-negative integer")
        if oldest_published_at is not None:
            published, _, oldest_age_seconds = self._prepare_timestamps(
                oldest_published_at,
                None,
                None,
            )
            if published is None:
                oldest_age_seconds = None
        age = self._duration(oldest_age_seconds, timestamp_related=True)
        if depth == 0:
            age = None
        name = _text(stream)
        with self._lock:
            self._backlog[name] = {"depth": depth, "oldest_age_seconds": age}
            self._backlog.move_to_end(name)
            if len(self._backlog) > self.max_series:
                self._backlog.popitem(last=False)
                self._counters["evicted_series"] += 1

    def clear_backlog(self, stream: Any) -> None:
        with self._lock:
            self._backlog.pop(_text(stream), None)

    def record_scheduler_cadence(self, scheduler: Any, cadence_seconds: float) -> None:
        """Record measured time between actual runs, not the configured interval."""

        cadence = self._duration(cadence_seconds)
        if cadence is not None:
            with self._lock:
                self._observe_locked(
                    "schedulers",
                    _text(scheduler, limit=64),
                    "cadence_seconds",
                    cadence,
                )

    observe_scheduler_cadence = record_scheduler_cadence

    def record_event_loop_lag(self, lag_seconds: float, *, scheduler: Any = "event_loop") -> None:
        lag = self._duration(lag_seconds)
        if lag is not None:
            with self._lock:
                self._observe_locked(
                    "schedulers",
                    _text(scheduler, limit=64),
                    "event_loop_lag_seconds",
                    lag,
                )

    observe_event_loop_lag = record_event_loop_lag

    def scheduler_tick(
        self,
        scheduler: Any,
        *,
        expected_interval_seconds: float | None = None,
        scheduled_at: float | None = None,
    ) -> dict[str, float | None]:
        """Measure actual cadence and lateness at an actual scheduler invocation.

        scheduled_at is a perf_counter deadline. If omitted, the previous tick
        plus expected_interval_seconds is used as the expected deadline.
        """

        now = self._clock()
        name = _text(scheduler, limit=64)
        interval = self._duration(expected_interval_seconds)
        with self._lock:
            previous = self._scheduler_ticks.get(name)
            self._scheduler_ticks[name] = (now, interval)
            self._scheduler_ticks.move_to_end(name)
            if len(self._scheduler_ticks) > self.max_series:
                self._scheduler_ticks.popitem(last=False)
                self._counters["evicted_series"] += 1
        cadence = now - previous[0] if previous is not None else None
        expected_at = scheduled_at
        if expected_at is None and previous is not None and previous[1] is not None:
            expected_at = previous[0] + previous[1]
        lag = max(0.0, now - expected_at) if expected_at is not None else None
        if cadence is not None:
            self.record_scheduler_cadence(name, cadence)
        if lag is not None:
            self.record_event_loop_lag(lag, scheduler=name)
        return {
            "cadence_seconds": self._duration(cadence) if cadence is not None else None,
            "event_loop_lag_seconds": lag,
        }

    def event_loop_tick(
        self,
        expected_at: float,
        *,
        scheduler: Any = "event_loop",
    ) -> float:
        """Record and return max(0, perf_counter() - expected_at)."""

        lag = max(0.0, self._clock() - expected_at)
        self.record_event_loop_lag(lag, scheduler=scheduler)
        return lag

    def snapshot(self, *, include_records: bool = True) -> dict[str, Any]:
        """Return a JSON-serializable point-in-time copy for health/metrics."""

        with self._lock:
            result: dict[str, Any] = {
                "stages": {},
                "dependencies": {},
                "schedulers": {},
                "backlog": {name: dict(gauges) for name, gauges in self._backlog.items()},
                "counters": dict(self._counters),
                "record_window": {
                    "size": len(self._records),
                    "capacity": self.record_capacity,
                    "evicted": self._counters["evicted_record"],
                },
                "series_window": {
                    "size": len(self._distributions),
                    "capacity": self.max_series,
                    "evicted": self._counters["evicted_series"],
                },
                "records": [],
            }
            for (category, name, metric), distribution in self._distributions.items():
                result[category].setdefault(name, {})[metric] = distribution.snapshot()
            if include_records:
                result["records"] = [record.to_dict() for record in self._records]
            return result

    def reset(self) -> None:
        """Atomically clear samples, records, gauges, counters, and tick state."""

        with self._lock:
            self._distributions.clear()
            self._records.clear()
            self._backlog.clear()
            self._scheduler_ticks.clear()
            for name in self._counters:
                self._counters[name] = 0


class StageTimer:
    """A stage lifecycle returned by LatencyObserver.start_stage()."""

    __slots__ = (
        "_observer",
        "_trace_id",
        "_stage",
        "_event_type",
        "_symbol",
        "_stream_id",
        "_message_id",
        "_published_at",
        "_dequeued_at",
        "_queue_wait_seconds",
        "_redelivery_count",
        "_started_at",
        "_acked_at",
        "_dependency_seconds",
        "_record",
        "_state_lock",
        "_context_token",
    )

    def __init__(
        self,
        observer: LatencyObserver,
        *,
        trace_id: Any,
        stage: Any,
        event_type: Any,
        symbol: Any,
        stream_id: Any,
        message_id: Any,
        published_at: datetime | None,
        dequeued_at: datetime | None,
        queue_wait_seconds: float | None,
        redelivery_count: int,
        started_at: float,
    ) -> None:
        self._observer = observer
        self._trace_id = trace_id
        self._stage = stage
        self._event_type = event_type
        self._symbol = symbol
        self._stream_id = stream_id
        self._message_id = message_id
        self._published_at = published_at
        self._dequeued_at = dequeued_at
        self._queue_wait_seconds = queue_wait_seconds
        self._redelivery_count = redelivery_count
        self._started_at = started_at
        self._acked_at: float | None = None
        self._dependency_seconds: dict[str, float] = {}
        self._record: StageRecord | None = None
        self._state_lock = threading.RLock()
        self._context_token: Token[StageTimer | None] | None = None

    @property
    def record(self) -> StageRecord | None:
        return self._record

    def __enter__(self) -> StageTimer:
        with self._state_lock:
            if self._context_token is not None:
                raise RuntimeError("a stage timer cannot be entered more than once")
            if self._record is not None:
                raise RuntimeError("a finished stage timer cannot be re-entered")
            self._context_token = _ACTIVE_STAGE.set(self)
        return self

    async def __aenter__(self) -> StageTimer:
        return self.__enter__()

    def __exit__(self, exc_type: Any, exc: BaseException | None, traceback: Any) -> bool:
        try:
            self.finish(error=exc)
        finally:
            with self._state_lock:
                token, self._context_token = self._context_token, None
            if token is not None:
                _ACTIVE_STAGE.reset(token)
        return False

    async def __aexit__(self, exc_type: Any, exc: BaseException | None, traceback: Any) -> bool:
        return self.__exit__(exc_type, exc, traceback)

    def ack(self) -> None:
        """Mark the actual downstream acknowledgement using monotonic time."""

        with self._state_lock:
            if self._record is None and self._acked_at is None:
                self._acked_at = self._observer._clock()

    mark_acked = ack

    def _add_dependency(self, dependency: str, seconds: float) -> None:
        with self._state_lock:
            if self._record is None:
                self._dependency_seconds[dependency] = (
                    self._dependency_seconds.get(dependency, 0.0) + seconds
                )

    def finish(
        self,
        *,
        outcome: str | None = None,
        error: BaseException | type[BaseException] | None = None,
        acked: bool = False,
    ) -> StageRecord:
        """Finish once; repeated calls return the original immutable record."""

        with self._state_lock:
            if self._record is not None:
                return self._record
            ended = self._observer._clock()
            if acked and self._acked_at is None:
                self._acked_at = ended
            self._record = self._observer._record_stage(
                trace_id=self._trace_id,
                stage=self._stage,
                event_type=self._event_type,
                symbol=self._symbol,
                stream_id=self._stream_id,
                message_id=self._message_id,
                published_at=self._published_at,
                dequeued_at=self._dequeued_at,
                started_at=self._started_at,
                ended_at=ended,
                acked_at=self._acked_at,
                queue_wait_seconds=self._queue_wait_seconds,
                service_seconds=None,
                outcome=outcome,
                redelivery_count=self._redelivery_count,
                error=error,
                dependency_seconds=self._dependency_seconds,
            )
            return self._record


class DependencyTimer:
    """Sync/async dependency timer that records on both success and exception."""

    __slots__ = ("_observer", "_dependency", "_started_at", "_seconds", "_stage", "_finished")

    def __init__(self, observer: LatencyObserver, dependency: str, started_at: float) -> None:
        self._observer = observer
        self._dependency = dependency
        self._started_at = started_at
        self._seconds: float | None = None
        self._stage = _ACTIVE_STAGE.get()
        self._finished = False

    @property
    def seconds(self) -> float | None:
        return self._seconds

    def __enter__(self) -> DependencyTimer:
        if self._finished:
            raise RuntimeError("a finished dependency timer cannot be re-entered")
        self._stage = _ACTIVE_STAGE.get() or self._stage
        return self

    async def __aenter__(self) -> DependencyTimer:
        return self.__enter__()

    def __exit__(self, exc_type: Any, exc: BaseException | None, traceback: Any) -> bool:
        self.finish(error=exc)
        return False

    async def __aexit__(self, exc_type: Any, exc: BaseException | None, traceback: Any) -> bool:
        return self.__exit__(exc_type, exc, traceback)

    def finish(
        self,
        *,
        outcome: str | None = None,
        error: BaseException | type[BaseException] | None = None,
    ) -> float:
        if self._finished:
            return self._seconds if self._seconds is not None else 0.0
        self._finished = True
        seconds = max(0.0, self._observer._clock() - self._started_at)
        self._seconds = seconds
        self._observer.record_dependency(self._dependency, seconds, outcome=outcome, error=error)
        stage, self._stage = self._stage, None
        if stage is not None:
            stage._add_dependency(self._dependency, seconds)
        return seconds


# Applications can use this singleton or create an isolated LatencyObserver in tests.
latency_metrics = LatencyObserver()
default_observer = latency_metrics


def get_observer() -> LatencyObserver:
    return latency_metrics


def snapshot(*, include_records: bool = True) -> dict[str, Any]:
    return latency_metrics.snapshot(include_records=include_records)


def reset() -> None:
    latency_metrics.reset()


def start_stage(*args: Any, **kwargs: Any) -> StageTimer:
    return latency_metrics.start_stage(*args, **kwargs)


def stage(*args: Any, **kwargs: Any) -> StageTimer:
    return latency_metrics.start_stage(*args, **kwargs)


def time_dependency(dependency: str | Dependency) -> DependencyTimer:
    return latency_metrics.time_dependency(dependency)


def dependency(dependency: str | Dependency) -> DependencyTimer:
    return latency_metrics.time_dependency(dependency)


__all__ = [
    "DEPENDENCIES",
    "Dependency",
    "DependencyTimer",
    "LatencyObserver",
    "StageRecord",
    "StageTimer",
    "classify_error",
    "default_observer",
    "dependency",
    "get_observer",
    "latency_metrics",
    "reset",
    "snapshot",
    "stage",
    "start_stage",
    "time_dependency",
]
