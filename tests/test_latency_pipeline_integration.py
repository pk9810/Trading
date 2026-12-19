import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import src.llm.kimi as kimi
from src.api import app as api
from src.bus.events import (
    LATENCY_SNAPSHOT_KEY,
    LATENCY_SNAPSHOT_TTL_SECONDS,
    EventBus,
    EventBusClosed,
)
from src.config import settings
from src.main import PIPELINE_HANDLED_EVENT_TYPES, Orchestrator
from src.markets.alpaca.stream import StreamWakeup
from src.models.schemas import EventType, MarketType, PipelineStage, TradeEvent
from src.observability.bus import LatencyEventObserver
from src.observability.latency import LatencyObserver


def _event(event_type=EventType.SETUP_SCORED) -> TradeEvent:
    return TradeEvent(
        trace_id="latency-trace",
        event_type=event_type,
        stage=PipelineStage.ANALYSTS,
        symbol="AAPL",
        market=MarketType.US_EQUITY,
    )


def _details(event, **overrides):
    details = {
        "consumer_name": "worker-1",
        "stream_key": "trade_events",
        "group_name": "ai_trader_workers",
        "msg_id": "1-1",
        "event": event,
        "redelivery": False,
        "duplicate": False,
    }
    details.update(overrides)
    return details


class _SnapshotRedis:
    def __init__(self):
        self.values = {}
        self.expiries = {}
        self.get_calls = 0
        self.set_calls = 0
        self.fail_sets = 0

    async def set(self, key, value, *, ex):
        self.set_calls += 1
        if self.fail_sets:
            self.fail_sets -= 1
            raise ConnectionError("snapshot Redis unavailable")
        self.values[key] = value
        self.expiries[key] = ex
        return True

    async def get(self, key):
        self.get_calls += 1
        return self.values.get(key)

    async def aclose(self):
        return None


def test_bus_observer_finishes_success_only_after_ack():
    metrics = LatencyObserver()
    observer = LatencyEventObserver(metrics)
    event = _event()
    details = _details(event)

    observer("dequeue", details)
    observer("start", details)
    observer("end", {**details, "success": True})
    assert metrics.snapshot()["records"] == []

    observer("ack", {**details, "result": True})
    records = metrics.snapshot()["records"]
    assert len(records) == 1
    assert records[0]["trace_id"] == event.trace_id
    assert records[0]["outcome"] == "success"
    assert records[0]["acked_at"] is not None
    assert records[0]["service_seconds"] is not None
    assert observer._states == {}


def test_bus_observer_records_queue_wait_for_production_naive_utc_event():
    metrics = LatencyObserver()
    observer = LatencyEventObserver(metrics)
    event = _event()
    assert event.timestamp.tzinfo is None  # TradeEvent's production datetime.utcnow shape
    details = _details(event)

    observer("dequeue", details)
    observer("start", details)
    observer("end", {**details, "success": True})
    observer("ack", {**details, "result": True})

    snapshot = metrics.snapshot()
    queue_wait = snapshot["records"][0]["queue_wait_seconds"]
    assert queue_wait is not None
    assert queue_wait >= 0.0
    assert snapshot["stages"]["analysts"]["queue_wait_seconds"]["count"] == 1
    assert snapshot["counters"]["invalid_timestamp"] == 0


def test_bus_observer_failure_is_payload_free_and_redelivery_is_counted_once():
    metrics = LatencyObserver()
    observer = LatencyEventObserver(metrics)
    details = _details(_event(), redelivery=True)
    observer("dequeue", details)
    observer("redelivery", details)
    observer("start", details)
    observer("end", {**details, "success": False, "error": "secret provider payload"})

    snapshot = metrics.snapshot()
    assert snapshot["counters"]["redelivery"] == 1
    assert snapshot["counters"]["error"] == 1
    assert len(snapshot["records"]) == 1
    assert snapshot["records"][0]["outcome"] == "error"
    assert "secret provider payload" not in repr(snapshot)


def test_bus_observer_bounds_unfinished_message_state():
    observer = LatencyEventObserver(LatencyObserver(), max_in_flight=2)
    for index in range(4):
        event = _event()
        observer("dequeue", _details(event, msg_id=f"{index}-1"))
    assert len(observer._states) == 2


@pytest.mark.asyncio
async def test_learning_has_an_isolated_durable_route():
    close = _event(EventType.TRADE_CLOSED)
    learn = SimpleNamespace(handle=AsyncMock())
    worker = SimpleNamespace(learn=learn)

    await Orchestrator._route_event(worker, close)
    learn.handle.assert_not_awaited()
    await Orchestrator._route_learning_event(worker, close)
    learn.handle.assert_awaited_once_with(close)

    learn.handle.reset_mock()
    await Orchestrator._route_learning_event(worker, _event(EventType.SETUP_SCORED))
    learn.handle.assert_not_awaited()


def test_noop_learning_ack_is_filtered_but_real_close_and_pipeline_work_are_measured():
    metrics = LatencyObserver()
    learning = LatencyEventObserver(
        metrics,
        include_event_types={EventType.TRADE_CLOSED},
    )
    pipeline = LatencyEventObserver(
        metrics,
        include_event_types=PIPELINE_HANDLED_EVENT_TYPES,
    )

    setup = _event(EventType.SETUP_SCORED)
    setup_details = _details(setup, group_name="ai_trader_learning")
    for hook in ("dequeue", "start", "end", "ack"):
        learning(hook, {**setup_details, "success": True})
    assert metrics.snapshot()["stages"] == {}
    assert learning._states == {}

    close = _event(EventType.TRADE_CLOSED).model_copy(
        update={"stage": PipelineStage.MONITOR}
    )
    close_details = _details(close, group_name="ai_trader_learning", msg_id="2-1")
    for hook in ("dequeue", "start", "end", "ack"):
        learning(hook, {**close_details, "success": True})
    snapshot = metrics.snapshot()
    assert "analysts" not in snapshot["stages"]
    assert snapshot["stages"]["monitor"]["service_seconds"]["count"] == 1

    # The pipeline group's close ACK is a no-op and cannot create a second fake
    # execution/monitor measurement. A real routed SETUP_SCORED is still measured.
    for hook in ("dequeue", "start", "end", "ack"):
        pipeline(hook, {**close_details, "group_name": "ai_trader_workers", "success": True})
    assert metrics.snapshot()["stages"]["monitor"]["service_seconds"]["count"] == 1
    for hook in ("dequeue", "start", "end", "ack"):
        pipeline(hook, {**setup_details, "group_name": "ai_trader_workers", "success": True})
    assert metrics.snapshot()["stages"]["analysts"]["service_seconds"]["count"] == 1


def test_bus_observer_inflight_identity_includes_stream_and_group():
    observer = LatencyEventObserver(LatencyObserver())
    first = _details(_event(), stream_key="trade_events", group_name="workers", msg_id="1-1")
    second = _details(
        _event(),
        stream_key="other_trade_events",
        group_name="workers",
        msg_id="1-1",
    )
    observer("dequeue", first)
    observer("dequeue", second)
    assert set(observer._states) == {
        ("trade_events", "workers", "1-1"),
        ("other_trade_events", "workers", "1-1"),
    }


@pytest.mark.asyncio
async def test_worker_latency_snapshot_crosses_process_boundary_with_safe_fallback(monkeypatch):
    redis = _SnapshotRedis()
    redis.fail_sets = 1
    worker_metrics = LatencyObserver()
    api_metrics = LatencyObserver()
    worker_metrics.record_stage(
        trace_id="worker-trace-must-not-be-shared",
        stage="risk",
        service_seconds=2.5,
    )
    api_metrics.record_stage(trace_id="api-local", stage="execute", service_seconds=9.0)
    monkeypatch.setattr("src.main.latency_metrics", worker_metrics)
    monkeypatch.setattr(api, "latency_metrics", api_metrics)
    monkeypatch.setattr("src.main.LATENCY_REPORT_INTERVAL_SECONDS", 0.005)

    worker_bus = EventBus()
    api_bus = EventBus()
    worker_bus._redis = redis
    api_bus._redis = redis
    worker = SimpleNamespace(bus=worker_bus, _running=True)
    reporter = asyncio.create_task(Orchestrator._latency_report_loop(worker))
    monkeypatch.setattr(api, "bus", api_bus)
    try:
        # The first SET fails, proving the supervised reporter remains nonfatal
        # and publishes again on its bounded interval.
        async with asyncio.timeout(1):
            while LATENCY_SNAPSHOT_KEY not in redis.values:
                await asyncio.sleep(0.005)
        assert redis.set_calls >= 2
        assert redis.expiries[LATENCY_SNAPSHOT_KEY] == LATENCY_SNAPSHOT_TTL_SECONDS

        result = await api.latency()
        assert result["stages"]["risk"]["service_seconds"]["count"] == 1
        assert "execute" not in result["stages"]
        assert result["records"] == []
        assert "worker-trace-must-not-be-shared" not in redis.values[LATENCY_SNAPSHOT_KEY]

        redis.values.clear()
        fallback = await api.latency()
        assert fallback["stages"]["execute"]["service_seconds"]["count"] == 1
    finally:
        worker._running = False
        reporter.cancel()
        await asyncio.gather(reporter, return_exceptions=True)
        await worker_bus.close()
        await api_bus.close()

    reads_after_close = redis.get_calls
    writes_after_close = redis.set_calls
    with pytest.raises(EventBusClosed):
        await api_bus.read_latency_snapshot()
    with pytest.raises(EventBusClosed):
        await worker_bus.publish_latency_snapshot({})
    assert redis.get_calls == reads_after_close
    assert redis.set_calls == writes_after_close
    closed_fallback = await api.latency()
    assert closed_fallback["stages"]["execute"]["service_seconds"]["count"] == 1
    assert redis.get_calls == reads_after_close


@pytest.mark.asyncio
async def test_stream_hint_only_sets_coalescing_wakeup():
    worker = SimpleNamespace(
        _running=True,
        _protection_wakeup=asyncio.Event(),
        monitor=SimpleNamespace(run_check=AsyncMock()),
        execute=SimpleNamespace(recover=AsyncMock()),
    )
    hint = StreamWakeup(
        source="alpaca",
        feed="iex",
        symbol="AAPL",
        kind="quote",
        source_timestamp=datetime.now(UTC),
        observed_at=datetime.now(UTC),
        price=101.0,
        bid=100.99,
        ask=101.01,
    )
    await Orchestrator._stream_wakeup(worker, hint)
    await Orchestrator._stream_wakeup(worker, hint)
    assert worker._protection_wakeup.is_set()
    worker.monitor.run_check.assert_not_awaited()
    worker.execute.recover.assert_not_awaited()


@pytest.mark.asyncio
async def test_llm_provider_admission_is_bounded_and_single_attempt(monkeypatch):
    monkeypatch.setattr(settings, "llm_max_concurrent_calls", 2)
    active = 0
    maximum = 0
    calls = 0

    async def once(*_args, **_kwargs):
        nonlocal active, maximum, calls
        calls += 1
        active += 1
        maximum = max(maximum, active)
        await asyncio.sleep(0.01)
        active -= 1
        return None

    monkeypatch.setattr(kimi, "_complete_once", once)
    await asyncio.gather(*(kimi.complete("prompt", purpose="test") for _ in range(7)))
    assert calls == 7
    assert maximum == 2
