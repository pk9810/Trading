import copy
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import src.agents.risk as risk_module
from src.agents.risk import RiskAgent
from src.models.db import AgentMemo, Base, RiskReservation, StageReceipt
from src.models.schemas import (
    EventType,
    MarketType,
    PipelineStage,
    RiskAssessment,
    TradeEvent,
)


@pytest.fixture
async def database(tmp_path, monkeypatch):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'risk-receipts.db'}")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(risk_module, "async_session", factory)
    monkeypatch.setattr(
        risk_module,
        "entry_halt_state",
        AsyncMock(return_value={"halted": False, "reasons": []}),
    )
    monkeypatch.setattr(risk_module, "unresolved_incidents", AsyncMock(return_value=[]))
    try:
        yield factory
    finally:
        await engine.dispose()


def event(trace_id: str | None = None) -> TradeEvent:
    return TradeEvent(
        trace_id=trace_id or str(uuid.uuid4()),
        event_type=EventType.BACKTEST_PASSED,
        stage=PipelineStage.RISK,
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        payload={
            "setup": {
                "direction": "LONG",
                "sector": "Technology",
                "levels": {"entry": 100, "stop": 95, "target": 110},
            },
            "total_score": 70,
        },
    )


def assessment(risk_pct: float = 0.01) -> RiskAssessment:
    return RiskAssessment(
        approved=True,
        position_size=10,
        risk_amount=50,
        risk_pct=risk_pct,
        exposure_pct=0.1,
        memo="Risk Engine: APPROVED_FOR_SIMULATION.",
    )


def agent() -> tuple[RiskAgent, SimpleNamespace]:
    adapter = SimpleNamespace(
        get_equity=AsyncMock(return_value=100_000.0),
        get_positions=AsyncMock(return_value=[]),
    )
    registry = SimpleNamespace(get=lambda _market: adapter)
    return RiskAgent(registry, None), adapter


async def counts(database) -> tuple[int, int, int]:
    async with database() as session:
        reservations = await session.scalar(select(func.count(RiskReservation.id)))
        receipts = await session.scalar(select(func.count(StageReceipt.trace_id)))
        memos = await session.scalar(select(func.count(AgentMemo.id)))
    return reservations, receipts, memos


@pytest.mark.asyncio
async def test_risk_reservation_memo_and_handoff_commit_and_replay_together(
    database, monkeypatch
):
    worker, adapter = agent()
    worker._assess = AsyncMock(return_value=assessment())
    publish = AsyncMock()
    monkeypatch.setattr(risk_module, "publish_stage_event", publish)
    item = event()

    await worker.handle(item)
    assert await counts(database) == (1, 1, 1)
    assert publish.await_count == 1
    first_handoff = copy.deepcopy(publish.await_args.kwargs)
    assert first_handoff["event_type"] is EventType.RISK_APPROVED

    worker._assess = AsyncMock(side_effect=AssertionError("redelivery repeated risk work"))
    await worker.handle(item)
    assert publish.await_count == 2
    assert publish.await_args.kwargs == first_handoff
    assert adapter.get_equity.await_count == 1
    assert await counts(database) == (1, 1, 1)


@pytest.mark.asyncio
async def test_risk_receipt_failure_rolls_back_reservation_and_memo(database, monkeypatch):
    worker, _adapter = agent()
    worker._assess = AsyncMock(return_value=assessment())
    publish = AsyncMock()
    monkeypatch.setattr(risk_module, "publish_stage_event", publish)
    monkeypatch.setattr(
        risk_module,
        "add_stage_receipt",
        AsyncMock(side_effect=RuntimeError("injected pre-commit crash")),
    )

    with pytest.raises(RuntimeError, match="injected pre-commit crash"):
        await worker.handle(event())

    assert await counts(database) == (0, 0, 0)
    publish.assert_not_awaited()


@pytest.mark.asyncio
async def test_concurrent_risk_handlers_cannot_exceed_daily_budget(
    database, monkeypatch
):
    monkeypatch.setattr(risk_module.settings, "daily_risk_limit", 0.03)
    worker, _adapter = agent()
    worker._assess = AsyncMock(side_effect=lambda **_kwargs: assessment(0.02))
    publish = AsyncMock()
    monkeypatch.setattr(risk_module, "publish_stage_event", publish)

    await __import__("asyncio").gather(worker.handle(event()), worker.handle(event()))

    assert await counts(database) == (1, 2, 2)
    event_types = [call.kwargs["event_type"] for call in publish.await_args_list]
    assert sorted(event_types, key=lambda item: item.value) == [
        EventType.RISK_APPROVED,
        EventType.RISK_REJECTED,
    ]
    async with database() as session:
        reservation = await session.scalar(select(RiskReservation))
        assert reservation.risk_pct == pytest.approx(0.02)
        assert reservation.status == "reserved"
