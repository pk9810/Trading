from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.bus.events import STREAM_KEY, EventBus
from src.main import Orchestrator
from src.models.schemas import EventType, MarketType, PipelineStage, TradeEvent


class _EndStream(Exception):
    pass


def _event() -> TradeEvent:
    return TradeEvent(
        trace_id="delivery-1",
        event_type=EventType.BACKTEST_PASSED,
        stage=PipelineStage.RISK,
        symbol="AAPL",
        market=MarketType.US_EQUITY,
    )


def _redis(entries):
    return SimpleNamespace(
        xreadgroup=AsyncMock(side_effect=[[], entries, _EndStream()]),
        xack=AsyncMock(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("outage", [False, True])
async def test_only_successful_downstream_handling_is_acknowledged(outage):
    event = _event()
    messages = [(STREAM_KEY, [("1-0", {"data": event.model_dump_json()})])]
    redis = _redis(messages)
    bus = EventBus()
    bus._redis = redis
    risk = SimpleNamespace(
        handle=AsyncMock(side_effect=TimeoutError("publish failed") if outage else None)
    )
    worker = SimpleNamespace(risk=risk)

    with pytest.raises(_EndStream):
        await bus.consume("worker-1", lambda item: Orchestrator._route_event(worker, item))

    risk.handle.assert_awaited_once()
    assert redis.xack.await_count == int(not outage)


@pytest.mark.asyncio
async def test_malformed_event_remains_unacknowledged():
    redis = _redis([(STREAM_KEY, [("bad-1", {"data": "not-json"})])])
    bus = EventBus()
    bus._redis = redis
    handler = AsyncMock()

    with pytest.raises(_EndStream):
        await bus.consume("worker-1", handler)

    handler.assert_not_awaited()
    redis.xack.assert_not_awaited()


@pytest.mark.asyncio
async def test_failed_pending_event_does_not_starve_new_events():
    failed = _event()
    failed.trace_id = "pending-poison"
    incoming = _event()
    incoming.trace_id = "new-valid"
    pending_messages = [
        (STREAM_KEY, [("1-0", {"data": failed.model_dump_json()})])
    ]
    new_messages = [(STREAM_KEY, [("2-0", {"data": incoming.model_dump_json()})])]
    redis = SimpleNamespace(
        xreadgroup=AsyncMock(
            side_effect=[pending_messages, [], new_messages, _EndStream()]
        ),
        xack=AsyncMock(),
    )
    bus = EventBus()
    bus._redis = redis
    handled = []

    async def handler(event):
        handled.append(event.trace_id)
        if event.trace_id == failed.trace_id:
            raise TimeoutError("downstream still unavailable")

    with pytest.raises(_EndStream):
        await bus.consume("worker-1", handler, block_ms=1)

    assert handled == [failed.trace_id, incoming.trace_id]
    assert redis.xreadgroup.await_args_list[0].args[2] == {STREAM_KEY: "0"}
    assert redis.xreadgroup.await_args_list[1].args[2] == {STREAM_KEY: "1-0"}
    assert redis.xreadgroup.await_args_list[2].args[2] == {STREAM_KEY: ">"}
    redis.xack.assert_awaited_once_with(STREAM_KEY, "ai_trader_workers", "2-0")


@pytest.mark.asyncio
async def test_full_poison_pending_batch_does_not_hide_later_pending_events():
    valid = _event()
    poison = [
        (
            STREAM_KEY,
            [
                ("1-0", {"data": "not-json"}),
                ("2-0", {"data": "also-not-json"}),
            ],
        )
    ]
    later_pending = [(STREAM_KEY, [("3-0", {"data": valid.model_dump_json()})])]
    redis = SimpleNamespace(
        xreadgroup=AsyncMock(side_effect=[poison, later_pending, [], _EndStream()]),
        xack=AsyncMock(),
    )
    bus = EventBus()
    bus._redis = redis
    handler = AsyncMock()

    with pytest.raises(_EndStream):
        await bus.consume("worker-1", handler, count=2, block_ms=1)

    handler.assert_awaited_once()
    assert handler.await_args.args[0].trace_id == valid.trace_id
    requested_ids = [call.args[2][STREAM_KEY] for call in redis.xreadgroup.await_args_list]
    assert requested_ids == ["0", "2-0", "3-0", ">"]
    redis.xack.assert_awaited_once_with(STREAM_KEY, "ai_trader_workers", "3-0")
