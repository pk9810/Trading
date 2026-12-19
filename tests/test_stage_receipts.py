import uuid
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import src.agents.stage_receipts as receipts
from src.agents.stage_receipts import (
    commit_stage_receipt,
    load_stage_receipt,
    new_stage_receipt,
    replay_stage_receipt,
)
from src.models.db import AgentMemo, Base, StageReceipt
from src.models.schemas import EventType, MarketType, PipelineStage, TradeEvent


@pytest.fixture
async def session_factory(tmp_path, monkeypatch):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'receipts.db'}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(receipts, "async_session", factory)
    yield factory
    await engine.dispose()


def event() -> TradeEvent:
    return TradeEvent(
        trace_id=str(uuid.uuid4()),
        event_type=EventType.SETUP_SCORED,
        stage=PipelineStage.ANALYZE,
        symbol="AAPL",
        market=MarketType.US_EQUITY,
    )


def memo_for(item: TradeEvent) -> AgentMemo:
    return AgentMemo(
        trace_id=item.trace_id,
        stage=PipelineStage.ANALYSTS.value,
        symbol=item.symbol,
        market=item.market.value,
        memo="one durable decision",
        payload={"decision": "GO"},
    )


@pytest.mark.asyncio
async def test_receipt_and_memo_commit_once_and_replay_exact_handoff(
    session_factory, monkeypatch
):
    item = event()
    receipt = new_stage_receipt(
        item,
        stage=PipelineStage.ANALYSTS,
        event_type=EventType.ANALYSTS_READY,
        payload={"setup": {"symbol": "AAPL"}, "version": 1},
        memo="panel complete",
    )
    first, created = await commit_stage_receipt(receipt, records=[memo_for(item)])
    assert created is True

    competing = new_stage_receipt(
        item,
        stage=PipelineStage.ANALYSTS,
        event_type=EventType.ANALYSTS_READY,
        payload={"setup": {"symbol": "AAPL"}, "version": 2},
        memo="duplicate must not win",
    )
    second, created = await commit_stage_receipt(competing, records=[memo_for(item)])
    assert created is False
    assert second.payload["version"] == 1

    async with session_factory() as session:
        assert await session.scalar(select(func.count(AgentMemo.id))) == 1
        assert await session.scalar(select(func.count(StageReceipt.trace_id))) == 1

    publish = AsyncMock()
    monkeypatch.setattr(receipts, "publish_stage_event", publish)
    loaded = await load_stage_receipt(item.trace_id, PipelineStage.ANALYSTS)
    assert await replay_stage_receipt(AsyncMock(), loaded) is True
    assert publish.await_count == 1
    assert publish.await_args.kwargs["payload"]["version"] == 1
    assert publish.await_args.kwargs["event_type"] is EventType.ANALYSTS_READY


@pytest.mark.asyncio
async def test_terminal_receipt_replays_without_publication(session_factory, monkeypatch):
    item = event()
    terminal = new_stage_receipt(
        item,
        stage=PipelineStage.BACKTEST,
        event_type=None,
        payload={"status": "below_threshold"},
    )
    await commit_stage_receipt(terminal)
    publish = AsyncMock()
    monkeypatch.setattr(receipts, "publish_stage_event", publish)
    loaded = await load_stage_receipt(item.trace_id, PipelineStage.BACKTEST)
    assert await replay_stage_receipt(AsyncMock(), loaded) is True
    publish.assert_not_awaited()


@pytest.mark.asyncio
async def test_missing_receipt_is_not_replayed(session_factory):
    assert await replay_stage_receipt(AsyncMock(), None) is False
