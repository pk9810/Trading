import asyncio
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
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'risk-state-race.db'}")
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


def risk_event(trace_id: str) -> TradeEvent:
    return TradeEvent(
        trace_id=trace_id,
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


def approved_assessment() -> RiskAssessment:
    return RiskAssessment(
        approved=True,
        position_size=10,
        risk_amount=50,
        risk_pct=0.005,
        exposure_pct=0.01,
        memo="Risk Engine: APPROVED_FOR_SIMULATION.",
    )


@pytest.mark.asyncio
async def test_broker_failure_racing_staged_approval_uses_same_lock_and_winning_receipt(
    database, monkeypatch
):
    """The failure cannot commit a rejection after approval has staged risk.

    The normal worker pauses with its reservation pending, immediately before its
    receipt insert. The failing worker must then reach the same daily-risk lock;
    only after that deterministic rendezvous is the normal commit released.
    """
    item = risk_event(str(uuid.uuid4()))
    normal_adapter = SimpleNamespace(
        get_equity=AsyncMock(return_value=100_000.0),
        get_positions=AsyncMock(return_value=[]),
    )
    failing_adapter = SimpleNamespace(
        get_equity=AsyncMock(side_effect=RuntimeError("broker state unavailable")),
        get_positions=AsyncMock(return_value=[]),
    )
    normal = RiskAgent(SimpleNamespace(get=lambda _market: normal_adapter), None)
    failing = RiskAgent(SimpleNamespace(get=lambda _market: failing_adapter), None)
    normal._assess = AsyncMock(return_value=approved_assessment())

    approval_staged = asyncio.Event()
    release_approval = asyncio.Event()
    failure_lock_attempted = asyncio.Event()
    original_add = risk_module.add_stage_receipt

    async def gated_add(session, receipt, *, records=()):
        if receipt.event_type == EventType.RISK_APPROVED.value:
            approval_staged.set()
            await release_approval.wait()
        return await original_add(session, receipt, records=records)

    monkeypatch.setattr(risk_module, "add_stage_receipt", gated_add)
    original_lock = RiskAgent._lock_daily_risk

    async def observed_failure_lock(session):
        failure_lock_attempted.set()
        await original_lock(session)

    failing._lock_daily_risk = observed_failure_lock
    publications = []

    async def publish(_bus, **kwargs):
        publications.append(kwargs)

    monkeypatch.setattr(risk_module, "publish_stage_event", publish)

    normal_task = asyncio.create_task(normal.handle(item))
    await asyncio.wait_for(approval_staged.wait(), timeout=2)
    failure_task = asyncio.create_task(failing.handle(item))
    try:
        await asyncio.wait_for(failure_lock_attempted.wait(), timeout=2)
    finally:
        release_approval.set()
    await asyncio.gather(normal_task, failure_task)

    assert failing_adapter.get_equity.await_count == 1
    assert len(publications) == 2
    assert [call["event_type"] for call in publications] == [
        EventType.RISK_APPROVED,
        EventType.RISK_APPROVED,
    ]
    assert publications[1]["payload"] == publications[0]["payload"]
    async with database() as session:
        reservation = await session.scalar(select(RiskReservation))
        receipt = await session.scalar(select(StageReceipt))
        assert reservation is not None
        assert reservation.status == "reserved"
        assert receipt.event_type == EventType.RISK_APPROVED.value
        assert await session.scalar(select(func.count(AgentMemo.id))) == 1
        assert await session.scalar(select(func.count(RiskReservation.id))) == 1
        assert await session.scalar(select(func.count(StageReceipt.trace_id))) == 1
        memo = await session.scalar(select(AgentMemo))
        assert memo.memo == receipt.memo


@pytest.mark.asyncio
async def test_rejection_committed_first_prevents_staged_approval_reservation(
    database, monkeypatch
):
    """Approval rechecks after a rejection wins instead of reserving risk."""
    item = risk_event(str(uuid.uuid4()))
    normal_adapter = SimpleNamespace(
        get_equity=AsyncMock(return_value=100_000.0),
        get_positions=AsyncMock(return_value=[]),
    )
    failing_adapter = SimpleNamespace(
        get_equity=AsyncMock(side_effect=RuntimeError("broker state unavailable")),
        get_positions=AsyncMock(return_value=[]),
    )
    normal = RiskAgent(SimpleNamespace(get=lambda _market: normal_adapter), None)
    failing = RiskAgent(SimpleNamespace(get=lambda _market: failing_adapter), None)
    normal._assess = AsyncMock(return_value=approved_assessment())

    approval_lock_attempted = asyncio.Event()
    release_approval = asyncio.Event()
    original_lock = RiskAgent._lock_daily_risk

    async def gated_approval_lock(session):
        approval_lock_attempted.set()
        await release_approval.wait()
        await original_lock(session)

    normal._lock_daily_risk = gated_approval_lock
    publications = []

    async def publish(_bus, **kwargs):
        publications.append(kwargs)

    monkeypatch.setattr(risk_module, "publish_stage_event", publish)

    normal_task = asyncio.create_task(normal.handle(item))
    await asyncio.wait_for(approval_lock_attempted.wait(), timeout=2)
    failure_task = asyncio.create_task(failing.handle(item))
    try:
        await asyncio.wait_for(failure_task, timeout=2)
    finally:
        release_approval.set()
        await asyncio.wait_for(normal_task, timeout=2)

    normal._assess.assert_awaited_once()
    assert [call["event_type"] for call in publications] == [
        EventType.RISK_REJECTED,
        EventType.RISK_REJECTED,
    ]
    assert publications[1]["payload"] == publications[0]["payload"]
    assert publications[1]["memo"] == publications[0]["memo"]
    assert publications[0]["payload"] == {
        "violations": ["Authoritative broker/risk state unavailable"]
    }
    async with database() as session:
        assert await session.scalar(select(RiskReservation)) is None
        receipt = await session.scalar(select(StageReceipt))
        assert receipt.event_type == EventType.RISK_REJECTED.value
        assert await session.scalar(select(func.count(AgentMemo.id))) == 1
        assert await session.scalar(select(func.count(RiskReservation.id))) == 0
        assert await session.scalar(select(func.count(StageReceipt.trace_id))) == 1
        memo = await session.scalar(select(AgentMemo))
        assert memo.memo == receipt.memo
