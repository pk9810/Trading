import pytest

from src.agents.risk import RiskAgent, release_daily_risk, resize_daily_risk
from src.bus.events import EventBus
from src.markets.registry import MarketRegistry
from src.models.db import RiskReservation
from src.models.schemas import (
    EventType,
    MarketType,
    PipelineStage,
    RiskAssessment,
    TradeEvent,
)


class _Begin:
    def __init__(self, session):
        self.session = session

    async def __aenter__(self):
        return self.session

    async def __aexit__(self, exc_type, _exc, _tb):
        if exc_type is None:
            await self.session.commit()


class _RiskDatabase:
    def __init__(self, fail=False):
        self.reservations = []
        self.fail = fail

    def session(self):
        return _RiskSession(self)


class _UpdateResult:
    def __init__(self, rowcount):
        self.rowcount = rowcount


class _RiskSession:
    bind = None

    def __init__(self, database):
        self.database = database
        self.pending = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        self.pending.clear()

    def begin(self):
        return _Begin(self)

    def add(self, reservation):
        self.pending.append(reservation)

    async def commit(self):
        for reservation in self.pending:
            # SQLAlchemy applies the column default on a real database insert.
            if reservation.status is None:
                reservation.status = "reserved"
        self.database.reservations.extend(self.pending)
        self.pending.clear()

    async def scalar(self, query):
        if self.database.fail:
            raise RuntimeError("database unavailable")
        descriptions = getattr(query, "column_descriptions", [])
        expression = descriptions[0].get("expr") if descriptions else None
        if expression is RiskReservation:
            trace_id = next(
                (
                    criterion.right.value
                    for criterion in getattr(query, "_where_criteria", ())
                    if getattr(criterion.left, "key", None) == "trace_id"
                ),
                None,
            )
            return next(
                (row for row in self.database.reservations if row.trace_id == trace_id), None
            )
        return sum(
            row.risk_pct
            for row in self.database.reservations
            if row.status == "reserved"
        )

    async def execute(self, query):
        if self.database.fail:
            raise RuntimeError("database unavailable")
        matched = list(self.database.reservations)
        for criterion in getattr(query, "_where_criteria", ()):
            left = getattr(criterion, "left", None)
            right_expression = getattr(criterion, "right", None)
            if left is None or not hasattr(right_expression, "value"):
                # The real-database regression cases exercise NOT EXISTS. This
                # lightweight reservation-only fake has no intents to exclude.
                continue
            right = right_expression.value
            if getattr(left, "key", None):
                matched = [row for row in matched if getattr(row, left.key) == right]
            elif getattr(getattr(left, "left", None), "key", None):
                matched = [
                    row
                    for row in matched
                    if criterion.operator(
                        getattr(row, left.left.key) + left.right.value,
                        right,
                    )
                ]
        values = {key.key: value.value for key, value in query._values.items()}
        for row in matched:
            for key, value in values.items():
                setattr(row, key, value)
        return _UpdateResult(len(matched))


def _agent(database, monkeypatch):
    agent = RiskAgent(MarketRegistry(), EventBus())
    monkeypatch.setattr("src.agents.risk.async_session", database.session)
    return agent


def _event(trace_id):
    return TradeEvent(
        trace_id=trace_id,
        event_type=EventType.BACKTEST_PASSED,
        stage=PipelineStage.RISK,
        symbol="AAPL",
        market=MarketType.US_EQUITY,
    )


def _assessment(risk_pct=0.02):
    return RiskAssessment(
        approved=True,
        position_size=20,
        risk_amount=1000,
        risk_pct=risk_pct,
        exposure_pct=0.02,
    )


@pytest.mark.asyncio
async def test_daily_risk_reservation_survives_restart_and_is_idempotent(monkeypatch):
    database = _RiskDatabase()
    monkeypatch.setattr("src.agents.risk.settings.daily_risk_limit", 0.03)
    first_worker = _agent(database, monkeypatch)
    event = _event("risk-1")

    assert await first_worker._reserve_daily_risk(event, _assessment())
    assert len(database.reservations) == 1

    restarted_worker = _agent(database, monkeypatch)
    assert await restarted_worker._load_daily_risk_used() == pytest.approx(0.02)
    assert not await restarted_worker._reserve_daily_risk(
        _event("risk-2"), _assessment()
    )
    assert len(database.reservations) == 1

    # Replaying the original event neither consumes risk twice nor gets rejected.
    assert await restarted_worker._reserve_daily_risk(event, _assessment())
    assert len(database.reservations) == 1


@pytest.mark.asyncio
async def test_duplicate_approval_reuses_original_reserved_size(monkeypatch):
    database = _RiskDatabase()
    agent = _agent(database, monkeypatch)
    event = _event("risk-duplicate")
    original = _assessment()
    assert await agent._reserve_daily_risk(event, original)

    enlarged = RiskAssessment(
        approved=True,
        position_size=40,
        risk_amount=2000,
        risk_pct=0.04,
        exposure_pct=0.04,
    )
    assert await agent._reserve_daily_risk(event, enlarged)
    assert enlarged.position_size == pytest.approx(original.position_size)
    assert enlarged.risk_amount == pytest.approx(original.risk_amount)
    assert enlarged.risk_pct == pytest.approx(original.risk_pct)
    assert len(database.reservations) == 1


@pytest.mark.asyncio
async def test_legacy_duplicate_without_exact_size_fails_closed(monkeypatch):
    database = _RiskDatabase()
    agent = _agent(database, monkeypatch)
    event = _event("risk-legacy")
    assert await agent._reserve_daily_risk(event, _assessment())
    database.reservations[0].position_size = None

    assert not await agent._reserve_daily_risk(event, _assessment())
    assert len(database.reservations) == 1


@pytest.mark.asyncio
async def test_daily_risk_reservation_fails_closed_when_persistence_is_unavailable(monkeypatch):
    agent = _agent(_RiskDatabase(fail=True), monkeypatch)

    assert not await agent._reserve_daily_risk(_event("risk-1"), _assessment())
    assert agent.daily_risk_used == 0.0


@pytest.mark.asyncio
async def test_unused_reservation_release_is_persistent_and_idempotent(monkeypatch):
    database = _RiskDatabase()
    agent = _agent(database, monkeypatch)
    event = _event("risk-no-go")
    assert await agent._reserve_daily_risk(event, _assessment())
    assert await agent._load_daily_risk_used() == pytest.approx(0.02)

    assert await release_daily_risk(event.trace_id, database.session)
    assert database.reservations[0].status == "released"
    assert await agent._load_daily_risk_used() == 0.0

    # A duplicate NO_GO delivery is harmless and cannot consume risk again.
    assert await release_daily_risk(event.trace_id, database.session)
    assert len(database.reservations) == 1


@pytest.mark.asyncio
async def test_reservation_can_only_be_reduced_to_quantized_allocation(monkeypatch):
    database = _RiskDatabase()
    agent = _agent(database, monkeypatch)
    event = _event("risk-reduced")
    assert await agent._reserve_daily_risk(event, _assessment())

    assert await resize_daily_risk(event.trace_id, 0.005, 250, database.session)
    assert database.reservations[0].risk_pct == pytest.approx(0.005)
    assert database.reservations[0].risk_amount == pytest.approx(250)
    assert await agent._load_daily_risk_used() == pytest.approx(0.005)

    assert not await resize_daily_risk(event.trace_id, 0.01, 500, database.session)
    assert database.reservations[0].risk_pct == pytest.approx(0.005)
    assert database.reservations[0].risk_amount == pytest.approx(250)


@pytest.mark.asyncio
async def test_prior_day_reservation_cannot_authorize_replayed_event(monkeypatch):
    database = _RiskDatabase()
    agent = _agent(database, monkeypatch)
    event = _event("risk-stale")
    assert await agent._reserve_daily_risk(event, _assessment())
    database.reservations[0].trade_date = "2000-01-01"

    assert not await agent._reserve_daily_risk(event, _assessment())
    assert len(database.reservations) == 1
