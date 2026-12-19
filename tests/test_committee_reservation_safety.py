from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from src.agents.risk import RiskAgent, release_daily_risk
from src.committee.deliberate import InvestmentCommittee
from src.models.db import Base, ExecutionIntent, RiskReservation
from src.models.schemas import (
    CommitteeDecision,
    EventType,
    MarketType,
    PipelineStage,
    TradeEvent,
)


@pytest_asyncio.fixture
async def database(tmp_path, monkeypatch):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'committee-risk.db'}")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        monkeypatch.setattr("src.agents.risk.async_session", factory)
        monkeypatch.setattr("src.committee.deliberate.async_session", factory)
        yield factory
    finally:
        await engine.dispose()


def _event(trace_id: str) -> TradeEvent:
    return TradeEvent(
        trace_id=trace_id,
        event_type=EventType.RISK_APPROVED,
        stage=PipelineStage.COMMITTEE,
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        payload={
            "setup": {
                "direction": "LONG",
                "sector": "Technology",
                "levels": {"entry": 100, "stop": 95, "target": 110},
            },
            "risk": {
                "approved": True,
                "position_size": 10,
                "risk_pct": 0.01,
                "risk_amount": 50,
            },
        },
    )


def _reservation(trace_id: str) -> RiskReservation:
    return RiskReservation(
        trace_id=trace_id,
        symbol="AAPL",
        trade_date=RiskAgent._trade_date(),
        risk_pct=0.01,
        risk_amount=50,
        position_size=10,
        status="reserved",
    )


def _intent(trace_id: str, status: str) -> ExecutionIntent:
    return ExecutionIntent(
        trace_id=trace_id,
        client_order_id=f"client-{trace_id}",
        symbol="AAPL",
        market="us_equity",
        direction="LONG",
        quantity=10,
        request={},
        status=status,
    )


def _decision(decision: str) -> CommitteeDecision:
    return CommitteeDecision(
        decision=decision,
        thesis="A duplicate delivery must not change durable execution ownership.",
        entry_confirmed=decision == "GO",
        capital_allocation_pct=1.0 if decision == "GO" else 0.0,
    )


async def _reserved_risk(session) -> float:
    return float(
        await session.scalar(
            select(func.coalesce(func.sum(RiskReservation.risk_pct), 0.0)).where(
                RiskReservation.status == "reserved"
            )
        )
        or 0.0
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["approved", "submitting", "uncertain", "fill_received"])
@pytest.mark.parametrize("decision", ["GO", "NO_GO"])
async def test_duplicate_delivery_cannot_deliberate_or_release_active_execution(
    database, monkeypatch, status, decision
):
    trace_id = f"duplicate-{status}-{decision}"
    async with database() as session:
        session.add_all([_reservation(trace_id), _intent(trace_id, status)])
        await session.commit()

    committee = InvestmentCommittee(bus=None)
    committee._deliberate = AsyncMock(return_value=_decision(decision))
    committee._gather_memos = AsyncMock(return_value=[])
    publish = AsyncMock()
    release = AsyncMock()
    monkeypatch.setattr("src.committee.deliberate.publish_stage_event", publish)
    monkeypatch.setattr("src.committee.deliberate.release_daily_risk", release)

    await committee.handle(_event(trace_id))

    committee._deliberate.assert_not_awaited()
    committee._gather_memos.assert_not_awaited()
    publish.assert_not_awaited()
    release.assert_not_awaited()
    async with database() as session:
        reservation = await session.scalar(
            select(RiskReservation).where(RiskReservation.trace_id == trace_id)
        )
        assert reservation.status == "reserved"
        assert await _reserved_risk(session) == pytest.approx(0.01)

    # Also exercise the atomic second layer directly, as if redelivery raced
    # with intent creation after the committee's initial duplicate check.
    assert not await release_daily_risk(
        trace_id,
        database,
        allow_unsubmitted_intent=False,
    )
    async with database() as session:
        reservation = await session.scalar(
            select(RiskReservation).where(RiskReservation.trace_id == trace_id)
        )
        assert reservation.status == "reserved"
        assert await _reserved_risk(session) == pytest.approx(0.01)


@pytest.mark.asyncio
async def test_normal_and_duplicate_no_go_release_unused_reservation_idempotently(
    database, monkeypatch
):
    trace_id = "unused-no-go"
    async with database() as session:
        session.add(_reservation(trace_id))
        await session.commit()

    committee = InvestmentCommittee(bus=None)
    committee._deliberate = AsyncMock(return_value=_decision("NO_GO"))
    committee._gather_memos = AsyncMock(return_value=[])
    publish = AsyncMock()
    monkeypatch.setattr("src.committee.deliberate.publish_stage_event", publish)

    await committee.handle(_event(trace_id))
    await committee.handle(_event(trace_id))

    assert publish.await_count == 2
    assert all(
        call.kwargs["event_type"] == EventType.COMMITTEE_NO_GO for call in publish.await_args_list
    )
    async with database() as session:
        reservations = list((await session.execute(select(RiskReservation))).scalars().all())
        assert len(reservations) == 1
        assert reservations[0].status == "released"
        assert reservations[0].risk_pct == pytest.approx(0.01)
        assert await _reserved_risk(session) == 0.0


@pytest.mark.asyncio
async def test_only_shadow_mode_may_release_an_approved_unsubmitted_intent(database, monkeypatch):
    trace_id = "approved-shadow-boundary"
    async with database() as session:
        session.add_all([_reservation(trace_id), _intent(trace_id, "approved")])
        await session.commit()

    monkeypatch.setattr("src.agents.risk.settings.order_submission_enabled", True)
    assert not await release_daily_risk(trace_id, database)
    monkeypatch.setattr("src.agents.risk.settings.order_submission_enabled", False)
    assert await release_daily_risk(trace_id, database)

    async with database() as session:
        reservation = await session.scalar(
            select(RiskReservation).where(RiskReservation.trace_id == trace_id)
        )
        assert reservation.status == "released"


@pytest.mark.asyncio
async def test_clean_rejection_is_releasable_but_unknown_intent_state_fails_closed(database):
    async with database() as session:
        session.add_all(
            [
                _reservation("clean-rejection"),
                _intent("clean-rejection", "rejected"),
                _reservation("unknown-state"),
                _intent("unknown-state", "accepted-but-unclassified"),
            ]
        )
        await session.commit()

    assert await release_daily_risk("clean-rejection", database, allow_unsubmitted_intent=False)
    assert not await release_daily_risk("unknown-state", database, allow_unsubmitted_intent=False)

    async with database() as session:
        rows = {
            row.trace_id: row.status
            for row in (await session.execute(select(RiskReservation))).scalars().all()
        }
        assert rows == {"clean-rejection": "released", "unknown-state": "reserved"}
