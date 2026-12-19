import asyncio
import json
from datetime import datetime, timedelta, timezone

import pytest

from src.observability.latency import LatencyObserver


class FakeClock:
    def __init__(self, value=100.0):
        self.value = value

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


WALL_NOW = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)


def observer(clock=None, **kwargs):
    return LatencyObserver(
        clock=clock or FakeClock(),
        wall_clock=lambda: WALL_NOW,
        **kwargs,
    )


def test_async_nested_dependency_timers_attach_to_stage():
    async def run():
        clock = FakeClock()
        metrics = observer(clock)

        async with metrics.start_stage("trace-1", "risk", symbol="AAPL") as stage:
            clock.advance(1.0)
            async with metrics.time_dependency("database"):
                clock.advance(2.0)
                async with metrics.time_dependency("lock"):
                    clock.advance(0.5)
            clock.advance(1.0)

        record = stage.record
        assert record is not None
        assert record.service_seconds == pytest.approx(4.5)
        assert dict(record.dependency_seconds) == {"database": 2.5, "lock": 0.5}

        snapshot = metrics.snapshot()
        dependencies = snapshot["dependencies"]
        assert dependencies["database"]["service_seconds"]["p50"] == pytest.approx(2.5)
        assert dependencies["lock"]["service_seconds"]["p50"] == pytest.approx(0.5)
        assert snapshot["stages"]["risk"]["service_seconds"]["p95"] == pytest.approx(4.5)

    asyncio.run(run())


def test_sync_timers_record_exception_without_retaining_message():
    clock = FakeClock()
    metrics = observer(clock)
    secret = "prompt=do-not-retain token=secret-value"

    with pytest.raises(ValueError, match="do-not-retain"):
        with metrics.stage(
            "trace-error",
            "analyze",
            event_type="analysts_ready",
            stream_id="trade_events",
            message_id="7-0",
        ) as stage:
            clock.advance(0.25)
            raise ValueError(secret)

    record = stage.record
    assert record is not None
    assert record.outcome == "error"
    assert record.error_type == "ValueError"
    assert record.service_seconds == pytest.approx(0.25)
    assert record.stream_id == "trade_events"
    assert record.message_id == "7-0"
    assert secret not in json.dumps(metrics.snapshot())
    assert metrics.snapshot()["counters"]["error"] == 1


def test_dependency_timer_records_when_body_raises():
    async def run():
        clock = FakeClock()
        metrics = observer(clock)

        with pytest.raises(TimeoutError):
            async with metrics.dependency("llm"):
                clock.advance(3.0)
                raise TimeoutError("sensitive provider response")

        snapshot = metrics.snapshot()
        assert snapshot["dependencies"]["llm"]["service_seconds"]["count"] == 1
        assert snapshot["dependencies"]["llm"]["service_seconds"]["p99"] == 3.0
        assert snapshot["counters"]["timeout"] == 1
        assert "sensitive provider response" not in json.dumps(snapshot)

    asyncio.run(run())


def test_bounded_sample_record_and_series_eviction():
    clock = FakeClock()
    metrics = observer(clock, sample_capacity=2, record_capacity=2, max_series=2)

    for index, value in enumerate((1.0, 2.0, 3.0)):
        metrics.record_stage(trace_id=f"trace-{index}", stage="risk", service_seconds=value)

    snapshot = metrics.snapshot()
    stats = snapshot["stages"]["risk"]["service_seconds"]
    assert stats["count"] == 3
    assert stats["window_count"] == 2
    assert stats["evicted"] == 1
    assert stats["p50"] == 2.0
    assert stats["p95"] == 3.0
    assert snapshot["record_window"] == {"size": 2, "capacity": 2, "evicted": 1}
    assert [record["trace_id"] for record in snapshot["records"]] == ["trace-1", "trace-2"]
    assert snapshot["counters"]["evicted_sample"] == 1

    # Different label series are bounded too, not only their samples.
    metrics.record_stage(trace_id="other", stage="execute", service_seconds=1.0)
    metrics.record_stage(trace_id="other-2", stage="monitor", service_seconds=1.0)
    snapshot = metrics.snapshot()
    assert snapshot["series_window"]["size"] == 2
    assert snapshot["series_window"]["evicted"] == 1
    assert len(snapshot["stages"]) == 2


def test_nearest_rank_percentiles_over_one_through_one_hundred():
    metrics = observer()
    for value in range(1, 101):
        metrics.record_stage(trace_id="percentile", stage="research", service_seconds=value)

    stats = metrics.snapshot(include_records=False)["stages"]["research"]["service_seconds"]
    assert stats["count"] == 100
    assert stats["p50"] == 50.0
    assert stats["p95"] == 95.0
    assert stats["p99"] == 99.0
    assert stats["min"] == 1.0
    assert stats["max"] == 100.0
    assert stats["mean"] == 50.5


def test_timestamp_validation_naive_utc_future_clamp_and_timezone_conversion():
    metrics = observer()

    valid = metrics.record_stage(
        trace_id="valid",
        stage="scan",
        published_at=WALL_NOW - timedelta(seconds=2),
    )
    naive = metrics.record_stage(
        trace_id="naive",
        stage="scan",
        published_at=datetime(2026, 1, 1, 11, 59, 58),
    )
    future = metrics.record_stage(
        trace_id="future",
        stage="scan",
        published_at=WALL_NOW + timedelta(seconds=10),
    )
    malformed = metrics.record_stage(
        trace_id="malformed",
        stage="scan",
        published_at="not-a-timestamp",
    )

    assert valid.queue_wait_seconds == 2.0
    assert valid.published_at == WALL_NOW - timedelta(seconds=2)
    assert naive.queue_wait_seconds == 2.0
    assert naive.published_at == valid.published_at
    assert future.queue_wait_seconds == 0.0
    assert malformed.queue_wait_seconds is None
    assert malformed.published_at is None
    # Future clamping and malformed input remain invalid; naive production UTC
    # is normalized and must not increment the counter.
    assert metrics.snapshot()["counters"]["invalid_timestamp"] == 2


def test_local_durations_do_not_read_wall_clock():
    clock = FakeClock()

    def forbidden_wall_clock():
        raise AssertionError("local duration used wall-clock time")

    metrics = LatencyObserver(clock=clock, wall_clock=forbidden_wall_clock)
    timer = metrics.start_stage("monotonic", "execute")
    clock.advance(1.0)
    timer.ack()
    clock.advance(0.5)
    record = timer.finish()

    assert record.started_at == 100.0
    assert record.acked_at == 101.0
    assert record.ended_at == 101.5
    assert record.ack_seconds == 1.0
    assert record.service_seconds == 1.5
    assert record.queue_wait_seconds is None


def test_scheduler_cadence_event_loop_lag_and_backlog_gauges():
    clock = FakeClock()
    metrics = observer(clock)

    first = metrics.scheduler_tick("monitor", expected_interval_seconds=5.0)
    assert first == {"cadence_seconds": None, "event_loop_lag_seconds": None}
    clock.advance(5.25)
    second = metrics.scheduler_tick("monitor", expected_interval_seconds=5.0)
    assert second["cadence_seconds"] == pytest.approx(5.25)
    assert second["event_loop_lag_seconds"] == pytest.approx(0.25)
    assert metrics.event_loop_tick(clock() - 0.75) == pytest.approx(0.75)

    metrics.set_backlog(
        "trade_events",
        4,
        oldest_published_at=WALL_NOW - timedelta(seconds=12),
    )
    metrics.set_backlog("empty_stream", 0, oldest_age_seconds=100)
    snapshot = metrics.snapshot()
    scheduler = snapshot["schedulers"]["monitor"]
    assert scheduler["cadence_seconds"]["p50"] == pytest.approx(5.25)
    assert scheduler["event_loop_lag_seconds"]["p50"] == pytest.approx(0.25)
    assert snapshot["schedulers"]["event_loop"]["event_loop_lag_seconds"]["p50"] == 0.75
    assert snapshot["backlog"]["trade_events"] == {
        "depth": 4,
        "oldest_age_seconds": 12.0,
    }
    assert snapshot["backlog"]["empty_stream"] == {
        "depth": 0,
        "oldest_age_seconds": None,
    }


def test_counters_redeliveries_and_reset():
    metrics = observer()
    metrics.increment_counter("cap", 2)
    metrics.increment_counter("fallbacks")
    metrics.record_stage(
        trace_id="retry",
        stage="risk",
        service_seconds=0.1,
        redelivery_count=3,
    )
    metrics.record_stage(
        trace_id="timeout",
        stage="llm",
        service_seconds=1,
        error=TimeoutError("secret timeout detail"),
    )

    counters = metrics.snapshot()["counters"]
    assert counters["cap"] == 2
    assert counters["fallback"] == 1
    assert counters["redelivery"] == 3
    assert counters["timeout"] == 1

    metrics.reset()
    snapshot = metrics.snapshot()
    assert set(snapshot["counters"].values()) == {0}
    assert snapshot["stages"] == {}
    assert snapshot["dependencies"] == {}
    assert snapshot["records"] == []
    assert snapshot["record_window"]["size"] == 0


def test_no_arbitrary_payload_or_error_message_retention():
    metrics = observer()
    secret = "sk-test-secret and full user prompt"

    with pytest.raises(TypeError):
        metrics.start_stage("no-payload", "analyze", payload={"prompt": secret})
    with pytest.raises(TypeError):
        metrics.record_stage(trace_id="no-prompt", stage="analyze", prompt=secret)

    timer = metrics.start_stage("safe", "analyze")
    timer.finish(error=RuntimeError(secret))
    exported = json.dumps(metrics.snapshot())
    assert secret not in exported
    assert "sk-test-secret" not in exported
    record = metrics.snapshot()["records"][0]
    assert "payload" not in record
    assert "prompt" not in record
    assert record["error_type"] == "RuntimeError"


def test_zero_capacities_remain_bounded_and_disable_percentile_samples():
    metrics = observer(sample_capacity=0, record_capacity=0)
    metrics.record_stage(trace_id="aggregate-only", stage="learn", service_seconds=1.0)

    snapshot = metrics.snapshot()
    stats = snapshot["stages"]["learn"]["service_seconds"]
    assert stats["count"] == 1
    assert stats["window_count"] == 0
    assert stats["p50"] is None
    assert snapshot["records"] == []
    assert snapshot["record_window"]["evicted"] == 1
