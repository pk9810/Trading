import asyncio
import json
import os
import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
import pytest_asyncio
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.agents.execute import ExecuteAgent
from src.agents.monitor import MonitorAgent
from src.agents.safety import refresh_entry_halt_state, trade_date
from src.bus.events import EventBus
from src.markets.alpaca.adapter import AlpacaAdapter
from src.markets.alpaca.sessions import MarketSession
from src.markets.errors import BrokerDataUnavailable
from src.markets.registry import MarketRegistry
from src.models.db import (
    AgentMemo,
    Base,
    BrokerEntryFence,
    DailyRiskState,
    ExecutionIntent,
    RecoveryIncident,
    RiskReservation,
    TradeRecord,
)
from src.models.schemas import (
    EventType,
    MarketType,
    OrderRequest,
    OrderResult,
    PipelineStage,
    Position,
    Quote,
    TradeDirection,
    TradeEvent,
)


@pytest_asyncio.fixture
async def database(tmp_path, monkeypatch):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'execution-safety.db'}")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        for module in ("execute", "monitor", "risk"):
            monkeypatch.setattr(f"src.agents.{module}.async_session", factory)
        yield SimpleNamespace(session=factory)
    finally:
        await engine.dispose()


@pytest_asyncio.fixture
async def postgres_database(monkeypatch):
    """Create a disposable PostgreSQL database only when explicitly enabled."""
    admin_url = os.environ.get("EXECUTION_TEST_POSTGRES_URL")
    if not admin_url:
        pytest.skip("set EXECUTION_TEST_POSTGRES_URL to run real PostgreSQL recovery tests")
    database_name = f"execution_recovery_test_{uuid.uuid4().hex}"
    admin_engine = create_async_engine(admin_url)
    engine = None
    created = False
    try:
        async with admin_engine.connect() as connection:
            await connection.execution_options(isolation_level="AUTOCOMMIT")
            await connection.execute(text(f'CREATE DATABASE "{database_name}"'))
            created = True
        engine = create_async_engine(admin_engine.url.set(database=database_name))
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        for module in ("execute", "monitor", "risk"):
            monkeypatch.setattr(f"src.agents.{module}.async_session", factory)
        yield SimpleNamespace(session=factory, engine=engine)
    finally:
        if engine is not None:
            await engine.dispose()
        if created:
            async with admin_engine.connect() as connection:
                await connection.execution_options(isolation_level="AUTOCOMMIT")
                await connection.execute(
                    text(
                        "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                        "WHERE datname = :database AND pid <> pg_backend_pid()"
                    ),
                    {"database": database_name},
                )
                await connection.execute(text(f'DROP DATABASE "{database_name}"'))
        await admin_engine.dispose()


async def _postgres_advisory_lock_states(database):
    async with database.engine.connect() as connection:
        rows = await connection.execute(
            text(
                "SELECT activity.state FROM pg_locks AS lock "
                "JOIN pg_stat_activity AS activity ON activity.pid = lock.pid "
                "WHERE lock.locktype = 'advisory' "
                "AND lock.database = ("
                "SELECT oid FROM pg_database WHERE datname = current_database()"
                ")"
            )
        )
        return list(rows.scalars().all())


class _AmbiguousClaimConnection:
    """Inject cancellation around a real PostgreSQL lock statement."""

    def __init__(self, connection, statement, after_server):
        self.connection = connection
        self.statement = statement
        self.after_server = after_server
        self.invalidated = False
        self.server_completed = False

    async def __aenter__(self):
        await self.connection.__aenter__()
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        return await self.connection.__aexit__(exc_type, exc, traceback)

    async def scalar(self, query, parameters=None):
        if self.statement in str(query):
            if not self.after_server:
                raise asyncio.CancelledError
            await self.connection.scalar(query, parameters)
            self.server_completed = True
            raise asyncio.CancelledError
        return await self.connection.scalar(query, parameters)

    async def commit(self):
        await self.connection.commit()

    async def invalidate(self):
        self.invalidated = True
        await self.connection.invalidate()


def _position(symbol="AAPL", quantity=10, direction=TradeDirection.LONG, sector="Technology"):
    return Position(
        symbol=symbol,
        market=MarketType.US_EQUITY,
        direction=direction,
        quantity=quantity,
        entry_price=100,
        current_price=100,
        sector=sector,
    )


class _Broker:
    _entry_result = AlpacaAdapter._entry_result

    def __init__(self, entry_result=None, recovered_order=None, protection=True):
        self.entry_result = entry_result
        self.recovered_order = recovered_order
        self.protection = protection
        self.positions = []
        self.equity = 100_000.0
        self.submissions = []
        self.closed = []
        self.recovery_ids = []
        self.stop_checks = []
        self.fills = []
        self.quote = None
        self.accounting_failure = None

    async def get_equity(self):
        return self.equity

    async def get_positions(self):
        return self.positions

    async def get_quote(self, symbol):
        return self.quote or Quote(
            symbol=symbol,
            price=100.15,
            bid=100.1,
            ask=100.2,
            timestamp=datetime.now(UTC),
        )

    async def place_order(self, order):
        self.submissions.append(order)
        if isinstance(self.entry_result, Exception):
            raise self.entry_result
        return self.entry_result

    async def close_position(self, symbol):
        self.closed.append(symbol)
        position = next((row for row in self.positions if row.symbol == symbol), None)
        if position is None:
            return OrderResult(order_id=f"cleanup-{len(self.closed)}", symbol=symbol, status="filled")
        quantity = float(position.quantity)
        order_id = f"cleanup-{len(self.closed)}"
        filled_at = datetime.now(UTC)
        self.fills.append(
            {
                "id": f"{order_id}-fill",
                "order_id": order_id,
                "symbol": symbol,
                "side": "sell" if position.direction == TradeDirection.LONG else "buy",
                "qty": quantity,
                "price": position.current_price,
                "time": filled_at,
            }
        )
        self.positions = [row for row in self.positions if row.symbol != symbol]
        return OrderResult(
            order_id=order_id,
            symbol=symbol,
            status="filled",
            filled_price=position.current_price,
            filled_qty=quantity,
            filled_at=filled_at,
        )

    async def reconcile_protective_stop(self, symbol, direction, quantity, stop):
        self.stop_checks.append((symbol, direction, quantity, stop))
        return self.protection

    async def restore_protective_stop(self, symbol, direction, quantity, stop):
        self.stop_checks.append((symbol, direction, quantity, stop))
        return False

    async def get_order_by_client_order_id(self, client_order_id):
        self.recovery_ids.append(client_order_id)
        return self.recovered_order

    async def _cancel_and_fetch(self, _order_id, data):
        return data

    async def get_fills(self, _after):
        if self.accounting_failure == "fills":
            raise TimeoutError("fills")
        return self.fills

    async def get_fee_activities(self, _after):
        if self.accounting_failure == "fees":
            raise TimeoutError("fees")
        return []


def _event(trace_id="trace-1", symbol="AAPL", sector="Technology"):
    return TradeEvent(
        trace_id=trace_id,
        event_type=EventType.COMMITTEE_GO,
        stage=PipelineStage.EXECUTE,
        symbol=symbol,
        market=MarketType.US_EQUITY,
        payload={
            "setup": {
                "direction": "LONG",
                "sector": sector,
                "levels": {"entry": 100, "stop": 95, "target": 110},
            },
            "risk": {
                "approved": True,
                "position_size": 10,
                "risk_pct": 0.0005,
                "risk_amount": 50,
            },
            "decision": {"decision": "GO", "entry_confirmed": True},
            "capital_allocation_pct": 1.0,
        },
    )


def _order(event):
    return OrderRequest(
        symbol=event.symbol,
        market=event.market,
        direction=TradeDirection.LONG,
        quantity=10,
        stop_price=95,
        reference_price=100,
        client_order_id=ExecuteAgent._client_order_id(event.trace_id),
    )


def _intent(event, status="submitting"):
    order = _order(event)
    return ExecutionIntent(
        trace_id=event.trace_id,
        client_order_id=order.client_order_id,
        symbol=event.symbol,
        market=event.market.value,
        direction="LONG",
        quantity=10,
        request={
            "event": event.model_dump(mode="json"),
            "order": order.model_dump(mode="json"),
            "session": "regular",
        },
        status=status,
    )


def _reservation(trace_id="trace-1", symbol="AAPL", status="reserved", day=None):
    return RiskReservation(
        trace_id=trace_id,
        symbol=symbol,
        risk_pct=0.0005,
        risk_amount=50,
        trade_date=day or trade_date(),
        status=status,
    )


def _filled(trace_id="trace-1", symbol="AAPL", price=100.25, quantity=10):
    return OrderResult(
        order_id=f"broker-entry-{trace_id}",
        symbol=symbol,
        status="filled",
        filled_price=price,
        filled_qty=quantity,
        filled_at=datetime.now(UTC),
        client_order_id=ExecuteAgent._client_order_id(trace_id),
    )


async def _establish_entry_fence(adapter, intent, result, session_factory):
    """Replay the original coordinated submission before testing its recovery."""
    order = OrderRequest.model_validate(intent.request["order"])

    async def fill(_order):
        return result

    adapter._place_order_locked = fill
    placed = await adapter.place_order(order, session_factory=session_factory)
    assert placed.order_id == result.order_id


def _trade(trace_id="new", symbol="AAPL", protection="broker_stop"):
    return TradeRecord(
        trace_id=trace_id,
        symbol=symbol,
        market="us_equity",
        direction="LONG",
        entry_price=100,
        stop_loss=95,
        target_price=110,
        quantity=10,
        initial_quantity=10,
        status="open",
        opened_at=datetime.now(UTC).replace(tzinfo=None) - timedelta(minutes=20),
        broker_order_id=f"broker-entry-{trace_id}",
        client_order_id=ExecuteAgent._client_order_id(trace_id),
        sector="Technology",
        protection=protection,
        realized_pnl=0,
        fees=0,
    )


def _agent(broker, monkeypatch):
    agent = ExecuteAgent(MarketRegistry(), EventBus())
    monkeypatch.setattr(agent.registry, "get", lambda _market: broker)
    monkeypatch.setattr(agent.registry, "enabled_markets", lambda: [MarketType.US_EQUITY])

    async def publish(*_args, **_kwargs):
        return None

    monkeypatch.setattr("src.agents.execute.publish_stage_event", publish)
    return agent


async def _seed(database, *rows):
    async with database.session() as session:
        session.add_all(rows)
        await session.commit()


@pytest.mark.asyncio
async def test_active_reservation_and_final_gates_allow_one_bounded_entry(database, monkeypatch):
    await _seed(database, _reservation())
    broker = _Broker(entry_result=_filled())
    agent = _agent(broker, monkeypatch)
    monkeypatch.setattr("src.agents.execute.settings.order_submission_enabled", True)

    await agent.handle(_event())

    assert len(broker.submissions) == 1
    assert broker.submissions[0].entry_limit_price == pytest.approx(100.50)
    async with database.session() as session:
        trade = await session.scalar(select(TradeRecord))
        assert trade.status == "open"
        assert trade.entry_session == "regular"
        assert trade.initial_risk_amount <= 50 + 0.005


@pytest.mark.parametrize(
    ("direction", "fill", "expected"),
    [("LONG", 100.50, 0.5), ("SHORT", 99.50, 0.5), ("SHORT", 100.50, -0.5)],
)
def test_adverse_slippage_is_measured_in_entry_direction(direction, fill, expected):
    assert ExecuteAgent._adverse_slippage_pct(direction, 100, fill) == pytest.approx(expected)


@pytest.mark.asyncio
async def test_short_entry_uses_limit_floor_and_buy_to_cover_protection(database, monkeypatch):
    await _seed(database, _reservation())
    broker = _Broker(entry_result=_filled(price=100.10))
    agent = _agent(broker, monkeypatch)
    monkeypatch.setattr("src.agents.execute.settings.order_submission_enabled", True)
    event = _event()
    event.payload["setup"]["direction"] = "SHORT"
    event.payload["setup"]["levels"] = {"entry": 100, "stop": 105, "target": 90}

    await agent.handle(event)

    assert len(broker.submissions) == 1
    order = broker.submissions[0]
    assert order.direction == TradeDirection.SHORT
    assert order.entry_limit_price == pytest.approx(99.50)
    assert order.stop_price == 105
    assert broker.stop_checks == [("AAPL", TradeDirection.SHORT, 10, 105.10)]
    async with database.session() as session:
        trade = await session.scalar(select(TradeRecord))
        assert trade.status == "open"
        assert trade.direction == "SHORT"
        assert trade.target_price < trade.entry_price < trade.stop_loss
        assert trade.protection == "broker_stop"


@pytest.mark.asyncio
async def test_reduced_allocation_matches_resized_reservation_and_submits(
    database, monkeypatch
):
    await _seed(database, _reservation())
    broker = _Broker(entry_result=_filled(quantity=4))
    agent = _agent(broker, monkeypatch)
    monkeypatch.setattr("src.agents.execute.settings.order_submission_enabled", True)
    event = _event()
    event.payload["capital_allocation_pct"] = 0.4

    await agent.handle(event)

    assert [order.quantity for order in broker.submissions] == [4]
    async with database.session() as session:
        reservation = await session.scalar(
            select(RiskReservation).where(RiskReservation.trace_id == event.trace_id)
        )
        assert reservation.risk_pct == pytest.approx(0.0002)
        assert reservation.risk_amount == pytest.approx(20)
        trade = await session.scalar(select(TradeRecord))
        assert trade.status == "open"
        assert trade.quantity == 4
        assert trade.initial_risk_amount <= 20 + 0.005


@pytest.mark.asyncio
async def test_final_gate_rejects_incorrect_reduced_reservation(database, monkeypatch):
    event = _event("candidate")
    event.payload["capital_allocation_pct"] = 0.4
    candidate = _intent(event, "approved")
    candidate.quantity = 4
    candidate.request["event"] = event.model_dump(mode="json")
    candidate.request["order"]["quantity"] = 4
    reservation = _reservation("candidate")
    reservation.risk_pct = 0.0002
    reservation.risk_amount = 19
    await _seed(database, candidate, reservation)
    agent = _agent(_Broker(), monkeypatch)

    allowed, reason, _detail = await agent._final_submission_check(candidate, _Broker())

    assert not allowed
    assert reason == "risk_reservation_mismatch"


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["released", "expired", "missing"])
async def test_submission_requires_active_current_reservation(database, monkeypatch, state):
    if state != "missing":
        await _seed(
            database,
            _reservation(
                status="released" if state == "released" else "reserved",
                day="2000-01-01" if state == "expired" else None,
            ),
        )
    broker = _Broker(entry_result=_filled())
    agent = _agent(broker, monkeypatch)
    monkeypatch.setattr("src.agents.execute.settings.order_submission_enabled", True)
    event = _event()
    event.payload["capital_allocation_pct"] = 1.0

    await agent.handle(event)

    assert broker.submissions == []
    async with database.session() as session:
        intent = await session.scalar(select(ExecutionIntent))
        assert intent.status == "rejected"


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["pending", "full", "held"])
async def test_final_entry_limits_block_pending_full_and_held_states(
    database, monkeypatch, scenario
):
    await _seed(database, _reservation())
    broker = _Broker(entry_result=_filled())
    if scenario == "pending":
        await _seed(database, _intent(_event("previous"), "uncertain"))
    if scenario in {"full", "held"}:
        broker.positions = [_position("MSFT" if scenario == "full" else "AAPL")]
    monkeypatch.setattr("src.agents.execute.settings.max_open_positions", 1)
    monkeypatch.setattr("src.agents.execute.settings.order_submission_enabled", True)
    agent = _agent(broker, monkeypatch)

    await agent.handle(_event())

    assert broker.submissions == []


@pytest.mark.asyncio
async def test_concurrent_approvals_never_exceed_position_slots(database, monkeypatch):
    await _seed(database, _reservation("one", "AAPL"), _reservation("two", "MSFT"))
    broker = _Broker()
    broker.entry_result = None
    agent = _agent(broker, monkeypatch)
    monkeypatch.setattr("src.agents.execute.settings.max_open_positions", 1)
    monkeypatch.setattr("src.agents.execute.settings.order_submission_enabled", True)

    async def submit(order):
        broker.submissions.append(order)
        trace_id = "one" if order.symbol == "AAPL" else "two"
        return _filled(trace_id, order.symbol)

    broker.place_order = submit
    await asyncio.gather(agent.handle(_event("one", "AAPL")), agent.handle(_event("two", "MSFT")))

    assert len(broker.submissions) <= 1
    async with database.session() as session:
        trades = list((await session.execute(select(TradeRecord))).scalars().all())
        assert len([row for row in trades if row.status == "open"]) <= 1


@pytest.mark.asyncio
async def test_final_gate_counts_durable_fill_when_broker_position_lags(database, monkeypatch):
    await _seed(database, _reservation("one", "AAPL"), _reservation("two", "MSFT"))
    broker = _Broker()
    agent = _agent(broker, monkeypatch)
    monkeypatch.setattr("src.agents.execute.settings.max_open_positions", 1)
    monkeypatch.setattr("src.agents.execute.settings.order_submission_enabled", True)

    async def submit(order):
        broker.submissions.append(order)
        trace_id = "one" if order.symbol == "AAPL" else "two"
        # Deliberately leave broker.positions empty: the durable fill must still
        # consume the slot while the broker's next snapshot is temporarily stale.
        return _filled(trace_id, order.symbol)

    broker.place_order = submit
    await agent.handle(_event("one", "AAPL"))
    await agent.handle(_event("two", "MSFT"))

    assert [order.symbol for order in broker.submissions] == ["AAPL"]
    async with database.session() as session:
        second = await session.scalar(
            select(ExecutionIntent).where(ExecutionIntent.trace_id == "two")
        )
        assert second.status == "rejected"
        assert second.result["final_gate"]["reason"] == "position_slots"


@pytest.mark.asyncio
async def test_final_gate_uses_durable_quantity_when_broker_quantity_is_stale(
    database, monkeypatch
):
    candidate_event = _event("candidate", "MSFT", "Energy")
    candidate_event.payload["risk"].update(position_size=20, risk_amount=100)
    candidate = _intent(candidate_event, "approved")
    candidate.quantity = 20
    candidate.request["event"] = candidate_event.model_dump(mode="json")
    candidate.request["order"]["quantity"] = 20
    reservation = _reservation("candidate", "MSFT")
    reservation.risk_amount = 100
    apple = _trade("apple", "AAPL")
    apple.quantity = apple.initial_quantity = 20
    google = _trade("google", "GOOG")
    google.quantity = google.initial_quantity = 20
    google.sector = "Financials"
    await _seed(database, candidate, reservation, apple, google)
    broker = _Broker()
    broker.positions = [
        _position("AAPL", 1, sector="Technology"),
        _position("GOOG", 20, sector="Financials"),
    ]
    agent = _agent(broker, monkeypatch)

    allowed, reason, _detail = await agent._final_submission_check(candidate, broker)

    assert not allowed
    assert reason == "portfolio_exposure"


@pytest.mark.asyncio
async def test_final_gate_values_stale_durable_quantity_at_current_price(database, monkeypatch):
    candidate_event = _event("candidate", "MSFT", "Financials")
    candidate_event.payload["risk"].update(position_size=4, risk_amount=25)
    candidate = _intent(candidate_event, "approved")
    candidate.quantity = 4
    candidate.request["event"] = candidate_event.model_dump(mode="json")
    candidate.request["order"]["quantity"] = 4
    reservation = _reservation("candidate", "MSFT")
    reservation.risk_amount = 25
    apple = _trade("apple", "AAPL")
    apple.quantity = apple.initial_quantity = 20
    apple.entry_price = 80
    await _seed(database, candidate, reservation, apple)
    broker = _Broker()
    stale_apple = _position("AAPL", 1, sector="Technology")
    stale_apple.current_price = 150
    broker.positions = [
        stale_apple,
        _position("GOOG", 20, sector="Energy"),
        _position("NVDA", 10, sector="Utilities"),
    ]
    agent = _agent(broker, monkeypatch)

    allowed, reason, _detail = await agent._final_submission_check(candidate, broker)

    # 20 * $150 + $2,000 + $1,000 + 4 * $100 = $6,400.
    # Entry-notional accounting incorrectly produced exactly the $5,000 cap.
    assert not allowed
    assert reason == "portfolio_exposure"


@pytest.mark.asyncio
async def test_final_gate_rejects_multiple_durable_owners_with_broker_position(
    database, monkeypatch
):
    candidate_event = _event("candidate", "MSFT", "Financials")
    candidate_event.payload["risk"].update(position_size=5, risk_amount=25)
    candidate = _intent(candidate_event, "approved")
    candidate.quantity = 5
    candidate.request["event"] = candidate_event.model_dump(mode="json")
    candidate.request["order"]["quantity"] = 5
    reservation = _reservation("candidate", "MSFT")
    reservation.risk_amount = 25
    first = _trade("apple-one", "AAPL")
    second = _trade("apple-two", "AAPL")
    first.quantity = first.initial_quantity = 20
    second.quantity = second.initial_quantity = 20
    await _seed(database, candidate, reservation, first, second)
    broker = _Broker()
    broker.positions = [
        _position("AAPL", 1, sector="Technology"),
        _position("GOOG", 20, sector="Energy"),
    ]
    agent = _agent(broker, monkeypatch)

    allowed, reason, _detail = await agent._final_submission_check(candidate, broker)

    assert not allowed
    assert reason == "durable_position_conflict"


@pytest.mark.asyncio
async def test_final_gate_counts_unfilled_remainder_of_partially_filled_intent(
    database, monkeypatch
):
    pending = _intent(_event("pending", "AAPL"), "submitting")
    candidate_event = _event("candidate", "MSFT", "Financials")
    candidate_event.payload["risk"].update(position_size=5, risk_amount=25)
    candidate = _intent(candidate_event, "approved")
    candidate.quantity = 5
    candidate.request["event"] = candidate_event.model_dump(mode="json")
    candidate.request["order"]["quantity"] = 5
    reservation = _reservation("candidate", "MSFT")
    reservation.risk_amount = 25
    await _seed(database, pending, candidate, reservation)
    broker = _Broker()
    partial_apple = _position("AAPL", 5, sector="Technology")
    partial_apple.current_price = 100.40
    broker.positions = [
        partial_apple,
        _position("GOOG", 20, sector="Energy"),
        _position("NVDA", 15, sector="Utilities"),
    ]
    agent = _agent(broker, monkeypatch)

    allowed, reason, _detail = await agent._final_submission_check(candidate, broker)

    # The residual is 5 * $100, not $1,000 - (5 * $100.40).
    # Correct exposure is $5,002; notional subtraction incorrectly allowed $5,000.
    assert not allowed
    assert reason == "portfolio_exposure"


@pytest.mark.asyncio
async def test_shadow_intent_releases_live_reservation(database, monkeypatch):
    await _seed(database, _reservation())
    broker = _Broker()
    agent = _agent(broker, monkeypatch)
    monkeypatch.setattr("src.agents.execute.settings.order_submission_enabled", False)

    await agent.handle(_event())

    assert broker.submissions == []
    async with database.session() as session:
        intent = await session.scalar(select(ExecutionIntent))
        reservation = await session.scalar(select(RiskReservation))
        incidents = list((await session.execute(select(RecoveryIncident))).scalars().all())
        assert intent.status == "shadow"
        assert reservation.status == "released"
        assert incidents == []


@pytest.mark.asyncio
async def test_old_intent_cannot_close_or_replace_a_new_position(database, monkeypatch):
    old = _intent(_event("old"), "uncertain")
    await _seed(database, old, _trade("new"))
    broker = _Broker(
        recovered_order={
            "id": "broker-entry-old",
            "status": "filled",
            "filled_qty": "10",
            "filled_avg_price": "100",
            "filled_at": datetime.now(UTC).isoformat(),
        }
    )
    broker.positions = [_position()]
    agent = _agent(broker, monkeypatch)

    await agent.recover()
    await agent.recover()

    assert broker.closed == []
    async with database.session() as session:
        assert (await session.scalar(select(ExecutionIntent))).status == "uncertain"
        incident = await session.scalar(
            select(RecoveryIncident).where(RecoveryIncident.incident_key == "execution:old")
        )
        assert incident.status == "open"
        trades = list((await session.execute(select(TradeRecord))).scalars().all())
        assert [row.trace_id for row in trades] == ["new"]


@pytest.mark.asyncio
async def test_orphan_position_is_quarantined_without_liquidation(database, monkeypatch):
    broker = _Broker()
    broker.positions = [_position("EXTERNAL", 7)]
    agent = _agent(broker, monkeypatch)

    await agent.recover()

    assert broker.closed == []
    async with database.session() as session:
        incident = await session.scalar(
            select(RecoveryIncident).where(
                RecoveryIncident.incident_key == "orphan_position:us_equity:EXTERNAL"
            )
        )
        assert incident.status == "open"
        assert "no liquidation" in incident.detail


@pytest.mark.asyncio
async def test_delayed_fill_is_recovered_without_restart_or_resubmission(database, monkeypatch):
    await _seed(database, _reservation())
    late = OrderResult(order_id="late", symbol="AAPL", status="failed")
    broker = _Broker(entry_result=late)
    agent = _agent(broker, monkeypatch)
    monkeypatch.setattr("src.agents.execute.settings.order_submission_enabled", True)

    await agent.handle(_event())
    assert broker.closed == []
    broker.recovered_order = {
        "id": "late",
        "status": "filled",
        "filled_qty": "10",
        "filled_avg_price": "100.25",
        "filled_at": datetime.now(UTC).isoformat(),
    }

    assert await agent.recover() == 1
    assert len(broker.submissions) == 1
    async with database.session() as session:
        trade = await session.scalar(select(TradeRecord))
        assert trade.status == "open"
        assert trade.broker_order_id == "late"


@pytest.mark.asyncio
async def test_trade_opened_publication_retries_without_execution_quarantine(
    database, monkeypatch
):
    intent = _intent(_event(), "uncertain")
    await _seed(database, intent)
    broker = _Broker(
        recovered_order={
            "id": "broker-entry-trace-1",
            "status": "filled",
            "filled_qty": "10",
            "filled_avg_price": "100.25",
            "filled_at": datetime.now(UTC).isoformat(),
        }
    )
    broker.positions = [_position()]
    agent = _agent(broker, monkeypatch)
    publications = []

    async def transient_publish(*_args, **kwargs):
        publications.append(kwargs["trace_id"])
        if len(publications) == 1:
            raise TimeoutError("redis unavailable")

    monkeypatch.setattr("src.agents.execute.publish_stage_event", transient_publish)

    assert await agent.recover() == 1
    async with database.session() as session:
        stored = await session.scalar(select(ExecutionIntent))
        assert stored.status == "fill_received"
        assert stored.error == "TRADE_OPENED publication pending"
        assert (await session.scalar(select(TradeRecord))).status == "open"

    # Simulate uncertainty persisted by an older process after the same publish
    # failure. Verifying the existing owned trade must clear it independently.
    await _seed(
        database,
        RecoveryIncident(
            incident_key="execution:trace-1",
            symbol="AAPL",
            market="us_equity",
            kind="execution",
            status="open",
            detail="legacy publication uncertainty",
        ),
    )
    assert await agent.recover() == 1
    assert publications == ["trace-1", "trace-1"]
    async with database.session() as session:
        stored = await session.scalar(select(ExecutionIntent))
        incident = await session.scalar(
            select(RecoveryIncident).where(
                RecoveryIncident.incident_key == "execution:trace-1"
            )
        )
        assert stored.status == "open"
        assert incident.status == "resolved"


@pytest.mark.asyncio
@pytest.mark.parametrize("price", [100, 102, 111])
async def test_post_fill_price_and_risk_limits(database, monkeypatch, price):
    await _seed(database, _reservation())
    broker = _Broker(entry_result=_filled(price=price))
    agent = _agent(broker, monkeypatch)
    monkeypatch.setattr("src.agents.execute.settings.order_submission_enabled", True)

    await agent.handle(_event())

    async with database.session() as session:
        trade = await session.scalar(select(TradeRecord))
        reservation = await session.scalar(select(RiskReservation))
        if trade.status == "open":
            actual = trade.quantity * abs(trade.entry_price - trade.stop_loss)
            assert actual <= reservation.risk_amount + 0.005
        if price > 100.50:
            assert trade.status == "reconcile"
            assert trade.initial_risk_amount <= reservation.risk_amount + 0.005
            incident = await session.scalar(
                select(RecoveryIncident).where(
                    RecoveryIncident.incident_key == "entry_risk:trace-1"
                )
            )
            assert incident.status == "open"


@pytest.mark.asyncio
@pytest.mark.parametrize("owned_quantity", [10, 20])
async def test_failed_protection_only_closes_exact_owned_fill(
    database, monkeypatch, owned_quantity
):
    intent = _intent(_event(), "fill_received")
    await _seed(database, intent)
    result = _filled()
    broker = _Broker(protection=False)
    broker.positions = [_position(quantity=owned_quantity)]
    if owned_quantity == 10:
        broker.fills = [
            {
                "id": "fill-1",
                "order_id": result.order_id,
                "symbol": "AAPL",
                "side": "buy",
                "qty": 10,
                "price": 100.25,
                "time": datetime.now(UTC),
            }
        ]
    agent = _agent(broker, monkeypatch)
    monkeypatch.setattr("src.agents.execute.asyncio.sleep", _no_sleep)

    assert not await agent._record_fill(intent, result)
    assert broker.closed == (["AAPL"] if owned_quantity == 10 else [])


async def _no_sleep(_seconds):
    return None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reconciliation",
    [
        "execution_price_limit_exceeded",
        "entry_cleanup_failed",
        "protection_or_levels_failed",
    ],
)
async def test_rejected_entry_cleanup_recovers_without_duplicate_close(
    database, monkeypatch, reconciliation
):
    event = _event()
    protection_failure = reconciliation == "protection_or_levels_failed"
    result = _filled(price=100.25 if protection_failure else 102)
    intent = _intent(event, "protection_failed")
    trade = _trade(
        "trace-1", protection="unresolved" if protection_failure else "broker_stop"
    )
    trade.status = "reconcile"
    trade.entry_price = result.filled_price
    trade.stop_loss = 95.05 if protection_failure else 96.90
    trade.target_price = 110.75 if protection_failure else 112.65
    trade.reconciliation_status = reconciliation
    trade.close_reason = "execution_risk_failed"
    # Simulate a crash after the trade/intent commit but before the separate
    # incident write, or an unsuccessful first owned-cleanup request.
    await _seed(database, intent, trade, _reservation())
    broker = _Broker(
        recovered_order={
            "id": result.order_id,
            "status": "filled",
            "filled_qty": str(result.filled_qty),
            "filled_avg_price": str(result.filled_price),
            "filled_at": result.filled_at.isoformat(),
        }
    )
    broker.positions = [_position()]
    broker.fills = [
        {
            "id": "entry-fill",
            "order_id": result.order_id,
            "symbol": "AAPL",
            "side": "buy",
            "qty": result.filled_qty,
            "price": result.filled_price,
            "time": result.filled_at,
        }
    ]
    agent = _agent(broker, monkeypatch)

    await agent.recover()

    # Even a protection-only rejection remains rejected when the stop later
    # becomes available; recovery must not convert it into an accepted trade.
    assert broker.closed == ["AAPL"]
    assert broker.recovery_ids == [intent.client_order_id]

    # A terminal cleanup result is durable evidence not to submit another close.
    await agent.recover()

    assert broker.closed == ["AAPL"]
    assert broker.recovery_ids == [intent.client_order_id]
    incident_key = f"{'protection' if protection_failure else 'entry_risk'}:trace-1"
    async with database.session() as session:
        persisted_trade = await session.scalar(select(TradeRecord))
        persisted_intent = await session.scalar(select(ExecutionIntent))
        persisted_incident = await session.scalar(
            select(RecoveryIncident).where(RecoveryIncident.incident_key == incident_key)
        )
        assert persisted_trade.reconciliation_status == "entry_cleanup_filled"
        assert persisted_intent.status == "cleanup_complete"
        assert persisted_incident.status == "open"

        # Simulate a crash after broker-fill reconciliation commits the closed
        # trade but before its separate incident-resolution write.
        persisted_trade.status = "closed"
        await session.commit()
    broker.positions = []
    await agent.recover()

    async with database.session() as session:
        persisted_intent = await session.scalar(select(ExecutionIntent))
        persisted_incident = await session.scalar(
            select(RecoveryIncident).where(RecoveryIncident.incident_key == incident_key)
        )
        assert persisted_intent.status == "cleanup_complete"
        assert persisted_incident.status == "resolved"
    assert broker.closed == ["AAPL"]
    assert broker.recovery_ids == [intent.client_order_id]


@pytest.mark.asyncio
async def test_open_trade_publication_recovery_never_requests_entry_cleanup(
    database, monkeypatch
):
    event = _event()
    result = _filled()
    intent = _intent(event, "fill_received")
    trade = _trade("trace-1")
    await _seed(database, intent, trade, _reservation())
    broker = _Broker(
        recovered_order={
            "id": result.order_id,
            "status": "filled",
            "filled_qty": str(result.filled_qty),
            "filled_avg_price": str(result.filled_price),
            "filled_at": result.filled_at.isoformat(),
        },
        protection=False,
    )
    broker.positions = [_position()]
    broker.fills = [
        {
            "id": "entry-fill",
            "order_id": result.order_id,
            "symbol": "AAPL",
            "side": "buy",
            "qty": result.filled_qty,
            "price": result.filled_price,
            "time": result.filled_at,
        }
    ]
    agent = _agent(broker, monkeypatch)
    monkeypatch.setattr("src.agents.execute.asyncio.sleep", _no_sleep)

    await agent.recover()

    assert broker.closed == []
    async with database.session() as session:
        persisted_trade = await session.scalar(select(TradeRecord))
        persisted_intent = await session.scalar(select(ExecutionIntent))
        incidents = list((await session.execute(select(RecoveryIncident))).scalars().all())
        assert persisted_trade.status == "open"
        assert persisted_intent.status == "open"
        assert incidents == []


@pytest.mark.asyncio
async def test_execution_session_rejects_new_entries_after_intraday_cutoff(monkeypatch):
    adapter = AlpacaAdapter()

    async def regular_session():
        return MarketSession.REGULAR

    monkeypatch.setattr(adapter, "trading_session", regular_session)
    monkeypatch.setattr(adapter, "intraday_entry_cutoff_passed", lambda: True)

    with pytest.raises(RuntimeError, match="intraday entry cutoff"):
        await ExecuteAgent._execution_session(adapter)
    await adapter.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("direction", [TradeDirection.LONG, TradeDirection.SHORT])
@pytest.mark.parametrize("pending", [False, True], ids=["scheduled", "pending-retry"])
async def test_scheduled_intraday_liquidation_uses_guarded_owned_close(
    database, monkeypatch, direction, pending
):
    trade = _trade(f"eod-{direction.value.lower()}")
    trade.direction = direction.value
    trade.entry_session = MarketSession.REGULAR.value
    if pending:
        trade.status = "reconcile"
        trade.close_reason = "eod_flat"
        trade.reconciliation_status = "eod_flat_pending"
        trade.protection_failed_at = datetime.now(UTC).replace(tzinfo=None) - timedelta(hours=1)
    if direction is TradeDirection.SHORT:
        trade.stop_loss = 105
        trade.target_price = 90
    await _seed(database, trade)

    adapter = AlpacaAdapter()
    close_calls = []

    async def regular_session(*_args, **_kwargs):
        return MarketSession.REGULAR

    async def positions():
        return [_position(direction=direction)]

    async def quote(symbol):
        return Quote(
            symbol=symbol,
            price=100.05,
            bid=100,
            ask=100.1,
            timestamp=datetime.now(UTC),
        )

    async def close(symbol, **kwargs):
        close_calls.append((symbol, kwargs))
        return OrderResult(
            order_id="eod-close",
            symbol=symbol,
            status="filled",
            filled_price=100,
            filled_qty=10,
            filled_at=datetime.now(UTC),
        )

    async def no_reconciliation():
        return 0

    async def publish(*_args, **_kwargs):
        return None

    monkeypatch.setattr(adapter, "trading_session", regular_session)
    monkeypatch.setattr(adapter, "intraday_liquidation_due", lambda _now=None: not pending)
    monkeypatch.setattr(adapter, "get_positions", positions)
    monkeypatch.setattr(adapter, "get_quote", quote)
    monkeypatch.setattr(adapter, "close_position", close)
    monkeypatch.setattr("src.agents.monitor.publish_stage_event", publish)
    registry = MarketRegistry()
    monkeypatch.setattr(registry, "get", lambda _market: adapter)
    agent = MonitorAgent(registry, EventBus())
    monkeypatch.setattr(agent, "reconcile_open_trades", no_reconciliation)

    try:
        await agent.run_check()
    finally:
        await adapter.close()

    async with database.session() as session:
        persisted = await session.scalar(select(TradeRecord))

    assert len(close_calls) == 1
    symbol, request = close_calls[0]
    assert symbol == "AAPL"
    assert request["expected_direction"] is direction
    assert request["expected_quantity"] == 10
    assert request["expected_entry_order_id"] == trade.broker_order_id
    assert request["client_order_id"] == persisted.exit_client_order_id
    assert request["client_order_id"].startswith("aitm-")
    assert request["allow_legacy_empty"] is True
    assert persisted.close_reason == "eod_flat"
    assert persisted.reconciliation_status == "exit_requested:eod_flat"


@pytest.mark.asyncio
async def test_scheduled_intraday_liquidation_waits_for_cutoff(database, monkeypatch):
    trade = _trade("before-eod")
    trade.entry_session = MarketSession.REGULAR.value
    await _seed(database, trade)
    adapter = AlpacaAdapter()
    close_calls = []

    async def regular_session(*_args, **_kwargs):
        return MarketSession.REGULAR

    async def positions():
        return [_position()]

    async def quote(symbol):
        return Quote(
            symbol=symbol,
            price=100.05,
            bid=100,
            ask=100.1,
            timestamp=datetime.now(UTC),
        )

    async def close(*_args, **_kwargs):
        close_calls.append(True)
        raise AssertionError("liquidation must not begin before its cutoff")

    async def no_reconciliation():
        return 0

    async def publish(*_args, **_kwargs):
        return None

    monkeypatch.setattr(adapter, "trading_session", regular_session)
    monkeypatch.setattr(adapter, "intraday_liquidation_due", lambda _now=None: False)
    monkeypatch.setattr(adapter, "get_positions", positions)
    monkeypatch.setattr(adapter, "get_quote", quote)
    monkeypatch.setattr(adapter, "close_position", close)
    monkeypatch.setattr("src.agents.monitor.publish_stage_event", publish)
    registry = MarketRegistry()
    monkeypatch.setattr(registry, "get", lambda _market: adapter)
    agent = MonitorAgent(registry, EventBus())
    monkeypatch.setattr(agent, "reconcile_open_trades", no_reconciliation)

    try:
        await agent.run_check()
    finally:
        await adapter.close()

    assert close_calls == []
    assert trade.close_reason is None


@pytest.mark.asyncio
async def test_eod_quote_outage_with_native_stop_remains_an_open_incident(
    database, monkeypatch
):
    trade = _trade("eod-stale-quote")
    trade.entry_session = MarketSession.REGULAR.value
    await _seed(database, trade)
    adapter = AlpacaAdapter()

    async def regular_session(*_args, **_kwargs):
        return MarketSession.REGULAR

    async def positions():
        return [_position()]

    async def stale_quote(symbol):
        return Quote(
            symbol=symbol,
            price=100,
            bid=100,
            ask=100.1,
            timestamp=datetime.now(UTC) - timedelta(minutes=30),
        )

    async def forbidden_close(*_args, **_kwargs):
        raise AssertionError("a stale quote must never authorize an EOD close")

    async def no_reconciliation():
        return 0

    monkeypatch.setattr(adapter, "trading_session", regular_session)
    monkeypatch.setattr(adapter, "intraday_liquidation_due", lambda _now=None: True)
    monkeypatch.setattr(adapter, "get_positions", positions)
    monkeypatch.setattr(adapter, "get_quote", stale_quote)
    monkeypatch.setattr(adapter, "close_position", forbidden_close)
    monkeypatch.setattr("src.agents.monitor.settings.protection_incident_grace_seconds", 0)
    registry = MarketRegistry()
    monkeypatch.setattr(registry, "get", lambda _market: adapter)
    agent = MonitorAgent(registry, EventBus())
    monkeypatch.setattr(agent, "reconcile_open_trades", no_reconciliation)

    try:
        await agent.run_check()
    finally:
        await adapter.close()

    async with database.session() as session:
        persisted = await session.scalar(select(TradeRecord))
        incident = await session.scalar(
            select(RecoveryIncident).where(
                RecoveryIncident.incident_key == "protection:eod-stale-quote"
            )
        )
        assert persisted.protection_failed_at is not None
        assert persisted.close_reason == "eod_flat"
        assert persisted.reconciliation_status == "protection_quote_unavailable"
        assert incident.status == "open"


@pytest.mark.asyncio
async def test_native_stop_restore_does_not_clear_pending_eod_incident(database, monkeypatch):
    failed_at = datetime.now(UTC).replace(tzinfo=None) - timedelta(hours=1)
    trade = _trade("pending-eod-reconcile")
    trade.close_reason = "eod_flat"
    trade.reconciliation_status = "protection_exit_failed"
    trade.protection_failed_at = failed_at
    incident = RecoveryIncident(
        incident_key="protection:pending-eod-reconcile",
        symbol="AAPL",
        market="us_equity",
        kind="protection",
        status="open",
        detail="EOD close remains unresolved",
    )
    await _seed(database, trade, incident)
    adapter = AlpacaAdapter()
    restored = []

    async def regular_session(*_args, **_kwargs):
        return MarketSession.REGULAR

    async def positions():
        return [_position()]

    async def fills(_after):
        return [
            {
                "id": "entry-fill",
                "order_id": trade.broker_order_id,
                "symbol": "AAPL",
                "side": "buy",
                "qty": 10,
                "price": 100,
                "time": trade.opened_at.replace(tzinfo=UTC),
            }
        ]

    async def fees(_after):
        return []

    async def owned_state(*_args, **_kwargs):
        return "active"

    async def restore(*_args, **_kwargs):
        restored.append(True)
        return True

    monkeypatch.setattr(adapter, "trading_session", regular_session)
    monkeypatch.setattr(adapter, "get_positions", positions)
    monkeypatch.setattr(adapter, "get_fills", fills)
    monkeypatch.setattr(adapter, "get_fee_activities", fees)
    monkeypatch.setattr(adapter, "owned_entry_state", owned_state)
    monkeypatch.setattr(adapter, "restore_protective_stop", restore)
    registry = MarketRegistry()
    monkeypatch.setattr(registry, "get", lambda _market: adapter)
    agent = MonitorAgent(registry, EventBus())

    try:
        assert await agent.reconcile_open_trades() == 0
    finally:
        await adapter.close()

    async with database.session() as session:
        persisted = await session.scalar(select(TradeRecord))
        persisted_incident = await session.scalar(
            select(RecoveryIncident).where(
                RecoveryIncident.incident_key == "protection:pending-eod-reconcile"
            )
        )
        assert persisted.status == "open"
        assert persisted.close_reason == "eod_flat"
        assert persisted.reconciliation_status == "eod_flat_pending"
        assert persisted.protection_failed_at == failed_at
        assert persisted_incident.status == "open"
        assert restored == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["none", "fees", "fills", "wide", "stale"])
async def test_software_stop_survives_accounting_outages_but_not_bad_quotes(
    database, monkeypatch, failure
):
    trade = _trade(protection="software")
    await _seed(database, trade)
    broker = _Broker()
    broker.positions = [_position()]
    broker.accounting_failure = failure if failure in {"fees", "fills"} else None
    broker.quote = Quote(
        symbol="AAPL",
        price=90,
        bid=90,
        ask=92 if failure == "wide" else 90.05,
        timestamp=datetime.now(UTC)
        - (timedelta(minutes=30) if failure == "stale" else timedelta()),
    )
    monkeypatch.setattr("src.agents.monitor.settings.monitor_max_spread_pct", 1.0)
    registry = MarketRegistry()
    monkeypatch.setattr(registry, "get", lambda _market: broker)
    agent = MonitorAgent(registry, EventBus())

    await agent.run_check()

    assert len(broker.closed) == int(failure in {"none", "fees", "fills"})


@pytest.mark.asyncio
async def test_software_incident_clears_only_after_successful_protection_check(
    database, monkeypatch
):
    failed_at = datetime.now(UTC).replace(tzinfo=None) - timedelta(minutes=10)
    trade = _trade("trace-1", protection="software")
    trade.protection_failed_at = failed_at
    trade.reconciliation_status = "protection_quote_unavailable"
    incident = RecoveryIncident(
        incident_key="protection:trace-1",
        symbol="AAPL",
        market="us_equity",
        kind="protection",
        status="open",
        detail="quote unavailable",
    )
    await _seed(database, trade, incident)
    broker = _Broker()
    broker.positions = [_position()]
    broker.fills = [
        {
            "id": "entry-fill",
            "order_id": trade.broker_order_id,
            "symbol": "AAPL",
            "side": "buy",
            "qty": 10,
            "price": 100,
            "time": trade.opened_at.replace(tzinfo=UTC),
        }
    ]

    async def publish(*_args, **_kwargs):
        return None

    monkeypatch.setattr("src.agents.monitor.publish_stage_event", publish)
    registry = MarketRegistry()
    monkeypatch.setattr(registry, "get", lambda _market: broker)
    agent = MonitorAgent(registry, EventBus())

    await agent.reconcile_open_trades()
    async with database.session() as session:
        persisted_trade = await session.scalar(select(TradeRecord))
        persisted = await session.scalar(
            select(RecoveryIncident).where(
                RecoveryIncident.incident_key == "protection:trace-1"
            )
        )
        assert persisted_trade.protection_failed_at == failed_at
        assert persisted.status == "open"

    await agent.run_check()
    async with database.session() as session:
        persisted_trade = await session.scalar(select(TradeRecord))
        persisted = await session.scalar(
            select(RecoveryIncident).where(
                RecoveryIncident.incident_key == "protection:trace-1"
            )
        )
        assert persisted_trade.protection_failed_at is None
        assert persisted.status == "resolved"


@pytest.mark.asyncio
@pytest.mark.parametrize("outage", ["session", "quote_exception", "invalid_quote"])
async def test_software_protection_outages_escalate_without_bad_quote_exits(
    database, monkeypatch, outage
):
    trade = _trade("trace-1", protection="software")
    trade.entry_session = MarketSession.AFTER_HOURS.value
    await _seed(database, trade)
    adapter = AlpacaAdapter()

    async def session(*_args, **_kwargs):
        if outage == "session":
            raise TimeoutError("calendar unavailable")
        return MarketSession.AFTER_HOURS

    async def positions():
        return [_position()]

    async def quote(_symbol):
        if outage == "quote_exception":
            raise TimeoutError("quote unavailable")
        return Quote(
            symbol="AAPL",
            price=90,
            bid=90,
            ask=90.05,
            timestamp=datetime.now(UTC) - timedelta(minutes=30),
        )

    async def no_reconciliation():
        return 0

    monkeypatch.setattr(adapter, "trading_session", session)
    monkeypatch.setattr(adapter, "get_positions", positions)
    monkeypatch.setattr(adapter, "get_quote", quote)
    monkeypatch.setattr("src.agents.monitor.settings.protection_incident_grace_seconds", 0)
    registry = MarketRegistry()
    monkeypatch.setattr(registry, "get", lambda _market: adapter)
    agent = MonitorAgent(registry, EventBus())
    monkeypatch.setattr(agent, "reconcile_open_trades", no_reconciliation)

    await agent.run_check()
    await adapter.close()

    async with database.session() as session:
        persisted = await session.scalar(select(TradeRecord))
        incident = await session.scalar(
            select(RecoveryIncident).where(
                RecoveryIncident.incident_key == "protection:trace-1"
            )
        )
        assert persisted.protection_failed_at is not None
        assert persisted.reconciliation_status == (
            "protection_session_unavailable"
            if outage == "session"
            else "protection_quote_unavailable"
        )
        assert incident.status == "open"


@pytest.mark.asyncio
async def test_confirmed_closed_market_is_not_a_protection_outage(database, monkeypatch):
    trade = _trade("trace-1", protection="software")
    await _seed(database, trade)
    adapter = AlpacaAdapter()

    async def closed(*_args, **_kwargs):
        return MarketSession.CLOSED

    async def no_reconciliation():
        return 0

    monkeypatch.setattr(adapter, "trading_session", closed)
    monkeypatch.setattr("src.agents.monitor.settings.protection_incident_grace_seconds", 0)
    registry = MarketRegistry()
    monkeypatch.setattr(registry, "get", lambda _market: adapter)
    agent = MonitorAgent(registry, EventBus())
    monkeypatch.setattr(agent, "reconcile_open_trades", no_reconciliation)

    await agent.run_check()
    await adapter.close()

    async with database.session() as session:
        persisted = await session.scalar(select(TradeRecord))
        incidents = list((await session.execute(select(RecoveryIncident))).scalars().all())
        assert persisted.protection_failed_at is None
        assert incidents == []


@pytest.mark.asyncio
async def test_position_update_publication_failure_does_not_block_another_stop(
    database, monkeypatch
):
    await _seed(
        database,
        _trade("first", "AAPL", protection="software"),
        _trade("second", "MSFT", protection="software"),
    )
    broker = _Broker()
    broker.positions = [_position("AAPL"), _position("MSFT")]

    async def quote(symbol):
        price = 90 if symbol == "MSFT" else 100
        return Quote(
            symbol=symbol,
            price=price,
            bid=price,
            ask=price + 0.05,
            timestamp=datetime.now(UTC),
        )

    broker.get_quote = quote
    published = []

    async def failed_publish(*_args, **kwargs):
        published.append(kwargs["symbol"])
        raise TimeoutError("redis unavailable")

    async def no_reconciliation():
        return 0

    registry = MarketRegistry()
    monkeypatch.setattr(registry, "get", lambda _market: broker)
    monkeypatch.setattr("src.agents.monitor.publish_stage_event", failed_publish)
    agent = MonitorAgent(registry, EventBus())
    monkeypatch.setattr(agent, "reconcile_open_trades", no_reconciliation)

    await agent.run_check()

    assert published == ["AAPL"]
    assert broker.closed == ["MSFT"]


@pytest.mark.asyncio
async def test_realized_loss_and_equity_drawdown_breakers_are_persistent(database):
    now = datetime.now(UTC).replace(tzinfo=None)
    await _seed(
        database,
        DailyRiskState(
            trade_date=trade_date(), start_equity=100_000, last_equity=100_000, updated_at=now
        ),
    )
    state = await refresh_entry_halt_state(96_999, session_factory=database.session)
    assert state["halted"]
    assert "equity_drawdown_limit" in state["reasons"]

    closed = _trade("closed-loss")
    closed.status = "closed"
    closed.closed_at = now
    closed.realized_pnl = -3_000
    await _seed(database, closed)
    state = await refresh_entry_halt_state(100_000, session_factory=database.session)
    assert "realized_daily_loss_limit" in state["reasons"]


@pytest.mark.asyncio
async def test_entry_circuit_breaker_does_not_disable_protective_exit(database, monkeypatch):
    now = datetime.now(UTC).replace(tzinfo=None)
    await _seed(
        database,
        DailyRiskState(
            trade_date=trade_date(), start_equity=100_000, last_equity=96_000, updated_at=now
        ),
        _trade(protection="software"),
    )
    broker = _Broker()
    broker.equity = 96_000
    broker.positions = [_position()]
    broker.accounting_failure = "fees"
    broker.quote = Quote(
        symbol="AAPL", price=90, bid=90, ask=90.05, timestamp=datetime.now(UTC)
    )
    registry = MarketRegistry()
    monkeypatch.setattr(registry, "get", lambda _market: broker)
    agent = MonitorAgent(registry, EventBus())

    await agent.run_check()

    assert broker.closed == ["AAPL"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mismatch", ["quantity", "market", "missing_order_id"])
async def test_orphan_detection_rejects_superficial_symbol_ownership(
    database, monkeypatch, mismatch
):
    trade = _trade("owned")
    if mismatch == "quantity":
        trade.quantity = 20
    elif mismatch == "market":
        trade.market = "another_market"
    else:
        trade.broker_order_id = None
    await _seed(database, trade)
    broker = _Broker()
    broker.positions = [_position()]
    agent = _agent(broker, monkeypatch)

    await agent.recover()

    assert broker.closed == []
    async with database.session() as session:
        incidents = list((await session.execute(select(RecoveryIncident))).scalars().all())
        assert len(incidents) == 1
        assert incidents[0].status == "open"
        assert incidents[0].kind in {"orphan_position", "ownership_conflict"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "evidence",
    ["exact", "split_exact", "quantity", "price", "side", "duplicate", "missing", "overfill"],
)
async def test_owned_cleanup_requires_complete_exact_fill_evidence(
    database, monkeypatch, evidence
):
    intent = _intent(_event(), "fill_received")
    await _seed(database, intent, _trade("trace-1"))
    result = _filled(quantity=20 if evidence == "overfill" else 10)
    broker = _Broker()
    broker.positions = [_position(quantity=result.filled_qty)]
    broker.fills = [
        {
            "id": "fill-1",
            "order_id": result.order_id,
            "symbol": "AAPL",
            "side": "buy",
            "qty": result.filled_qty,
            "price": result.filled_price,
            "time": datetime.now(UTC),
        }
    ]
    if evidence == "split_exact":
        broker.fills = [
            dict(broker.fills[0], id=f"fill-{index}", qty=5, price=price)
            for index, price in enumerate((100.0, 100.5), start=1)
        ]
    elif evidence == "quantity":
        broker.fills[0]["qty"] = 9
    elif evidence == "price":
        broker.fills[0]["price"] = 100.5
    elif evidence == "side":
        broker.fills[0]["side"] = "sell"
    elif evidence == "duplicate":
        broker.fills = [dict(broker.fills[0], qty=5) for _ in range(2)]
    elif evidence == "missing":
        broker.fills = []
    agent = _agent(broker, monkeypatch)

    cleaned = await agent._request_owned_close(intent, broker, result, "test")

    assert cleaned is (evidence in {"exact", "split_exact"})
    assert broker.closed == (["AAPL"] if evidence in {"exact", "split_exact"} else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["replacement", "external_add", "add_after_partial_exit"])
async def test_owned_cleanup_rejects_replaced_or_added_position(
    database, monkeypatch, scenario
):
    intent = _intent(_event(), "protection_failed")
    trade = _trade("trace-1")
    trade.status = "reconcile"
    trade.close_reason = "execution_risk_failed"
    await _seed(database, intent, trade)
    result = _filled()
    entry = {
        "id": "entry-fill",
        "order_id": result.order_id,
        "symbol": "AAPL",
        "side": "buy",
        "qty": 10,
        "price": result.filled_price,
        "time": result.filled_at,
    }
    old_exit = dict(
        entry,
        id="old-cleanup-fill",
        order_id="old-cleanup-order",
        side="sell",
        time=result.filled_at + timedelta(seconds=1),
    )
    external_entry = dict(
        entry,
        id="external-entry-fill",
        order_id="external-entry-order",
        qty=10 if scenario == "replacement" else 5,
        time=result.filled_at + timedelta(seconds=2),
    )
    broker = _Broker()
    if scenario == "replacement":
        broker.fills = [entry, old_exit, external_entry]
    elif scenario == "external_add":
        broker.fills = [entry, external_entry]
        broker.positions = [_position(quantity=15)]
    else:
        broker.fills = [
            entry,
            dict(old_exit, qty=4),
            dict(external_entry, qty=4),
        ]
    if scenario != "external_add":
        broker.positions = [_position()]
    agent = _agent(broker, monkeypatch)

    assert not await agent._request_owned_close(intent, broker, result, "test")
    assert broker.closed == []
    async with database.session() as session:
        assert (await session.scalar(select(ExecutionIntent))).status == "protection_failed"


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", [False, True])
async def test_same_order_flat_resume_residual_is_distinct_from_replacement(
    monkeypatch, replacement
):
    intent = _intent(_event(), "protection_failed")
    result = _filled(quantity=4 if replacement else 10)
    stamp = result.filled_at
    first_entry = {
        "id": "entry-4",
        "order_id": result.order_id,
        "symbol": "AAPL",
        "side": "buy",
        "qty": 4,
        "price": result.filled_price,
        "time": stamp,
    }
    broker = _Broker()
    broker.positions = [_position(quantity=6)]
    broker.fills = [
        first_entry,
        dict(
            first_entry,
            id="external-exit-4",
            order_id="external-exit",
            side="sell",
            time=stamp + timedelta(seconds=1),
        ),
        dict(
            first_entry,
            id="replacement-6" if replacement else "entry-6",
            order_id="order-new" if replacement else result.order_id,
            qty=6,
            time=stamp + timedelta(seconds=2),
        ),
    ]
    agent = _agent(broker, monkeypatch)

    if replacement:
        with pytest.raises(ValueError, match="External same-direction fill"):
            await agent._owned_cycle_residual(intent, broker, result)
    else:
        assert await agent._owned_cycle_residual(intent, broker, result) == pytest.approx(6)


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_id", ["0-exit-before-entry", "z-exit-after-entry"])
async def test_same_timestamp_entry_and_partial_exit_use_unordered_net_residual(
    monkeypatch, exit_id
):
    intent = _intent(_event(), "protection_failed")
    result = _filled()
    stamp = result.filled_at
    entry = {
        "id": "entry-fill",
        "order_id": result.order_id,
        "symbol": "AAPL",
        "side": "buy",
        "qty": 10,
        "price": result.filled_price,
        "time": stamp,
    }
    broker = _Broker()
    broker.positions = [_position(quantity=5)]
    broker.fills = [
        entry,
        dict(
            entry,
            id=exit_id,
            order_id="partial-cleanup",
            side="sell",
            qty=5,
            time=stamp,
        ),
    ]
    agent = _agent(broker, monkeypatch)

    residual = await agent._owned_cycle_residual(intent, broker, result)

    assert residual == pytest.approx(5)


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["overclose", "missing_position", "external_add"])
async def test_same_timestamp_batch_preserves_fail_closed_ownership_checks(
    database, monkeypatch, scenario
):
    intent = _intent(_event(), "protection_failed")
    trade = _trade("trace-1")
    trade.status = "reconcile"
    trade.close_reason = "execution_risk_failed"
    trade.reconciliation_status = "entry_cleanup_failed"
    await _seed(database, intent, trade)
    result = _filled()
    stamp = result.filled_at
    entry = {
        "id": "entry-fill",
        "order_id": result.order_id,
        "symbol": "AAPL",
        "side": "buy",
        "qty": 10,
        "price": result.filled_price,
        "time": stamp,
    }
    exit_fill = dict(
        entry,
        id="cleanup-fill",
        order_id="cleanup-order",
        side="sell",
        qty=15 if scenario == "overclose" else 5,
        time=stamp,
    )
    broker = _Broker()
    broker.fills = [entry, exit_fill]
    if scenario == "external_add":
        broker.fills.append(
            dict(
                entry,
                id="external-add",
                order_id="external-order",
                qty=5,
                time=stamp,
            )
        )
        # The net ledger quantity looks valid; the external addition itself must
        # still make ownership ambiguous and prevent liquidation.
        broker.positions = [_position(quantity=10)]
    elif scenario != "overclose":
        broker.positions = []
    agent = _agent(broker, monkeypatch)

    assert not await agent._request_owned_close(intent, broker, result, "test")
    assert broker.closed == []
    async with database.session() as session:
        assert (await session.scalar(select(ExecutionIntent))).status == "protection_failed"


@pytest.mark.asyncio
async def test_flat_entry_cycle_recovers_cleanup_after_lost_response(database, monkeypatch):
    intent = _intent(_event(), "protection_failed")
    result = _filled()
    client_order_id = ExecuteAgent._cleanup_client_order_id(intent.trace_id, 1)
    intent.result = {
        "entry": result.model_dump(mode="json"),
        "cleanup": {
            "status": "submitting",
            "order_id": client_order_id,
            "client_order_id": client_order_id,
            "attempt": 1,
            "requested_qty": 10,
        },
        "reason": "test",
    }
    trade = _trade("trace-1")
    trade.status = "reconcile"
    trade.close_reason = "execution_risk_failed"
    trade.reconciliation_status = "entry_cleanup_submitting"
    await _seed(database, intent, trade)
    entry = {
        "id": "entry-fill",
        "order_id": result.order_id,
        "symbol": "AAPL",
        "side": "buy",
        "qty": 10,
        "price": result.filled_price,
        "time": result.filled_at,
    }
    broker = _Broker()
    broker.positions = []
    broker.fills = [
        entry,
        dict(
            entry,
            id="cleanup-fill",
            order_id="cleanup-broker-order",
            side="sell",
            time=result.filled_at + timedelta(seconds=1),
        ),
    ]
    agent = _agent(broker, monkeypatch)

    assert await agent._request_owned_close(intent, broker, result, "test")
    assert broker.closed == []
    async with database.session() as db:
        assert (await db.scalar(select(ExecutionIntent))).status == "cleanup_complete"


class _HttpResponse:
    def __init__(self, status_code, payload=None):
        self.status_code = status_code
        self.payload = payload
        self.content = json.dumps(payload).encode() if payload is not None else b""
        self.text = self.content.decode()

    def json(self):
        return self.payload


@pytest.mark.asyncio
async def test_partial_regular_cleanup_stays_recoverable_until_flat(database, monkeypatch):
    intent = _intent(_event(), "protection_failed")
    trade = _trade("trace-1")
    trade.status = "reconcile"
    trade.close_reason = "execution_risk_failed"
    trade.reconciliation_status = "entry_cleanup_failed"
    await _seed(database, intent, trade)
    result = _filled()
    entry_data = {
        "id": result.order_id,
        "symbol": "AAPL",
        "side": "buy",
        "status": "filled",
        "filled_qty": "10",
        "filled_avg_price": str(result.filled_price),
        "submitted_at": (result.filled_at - timedelta(seconds=1)).isoformat(),
        "filled_at": result.filled_at.isoformat(),
    }
    close_orders = []
    broker_quantity = 10.0
    close_requests = []
    fills = [
        {
            "id": "entry-fill",
            "order_id": result.order_id,
            "symbol": "AAPL",
            "side": "buy",
            "qty": 10,
            "price": result.filled_price,
            "time": result.filled_at,
        }
    ]
    adapter = AlpacaAdapter()
    await _establish_entry_fence(adapter, intent, result, database.session)

    async def session():
        return MarketSession.REGULAR

    async def positions():
        return [_position(quantity=broker_quantity)] if broker_quantity else []

    async def activities(_after):
        return list(fills)

    async def no_orders(_symbol):
        return []

    async def get(url, **_kwargs):
        if url.endswith("/v2/positions/AAPL"):
            return _HttpResponse(
                200,
                {
                    "qty": str(broker_quantity),
                    "avg_entry_price": str(result.filled_price),
                },
            )
        if url.endswith("/v2/orders"):
            return _HttpResponse(200, [*close_orders, entry_data])
        raise AssertionError(f"unexpected broker read: {url}")

    async def delete(_url, **_kwargs):
        nonlocal broker_quantity
        close_requests.append(broker_quantity)
        closed_quantity = 4 if len(close_requests) == 1 else broker_quantity
        broker_quantity -= closed_quantity
        order_id = f"regular-close-{len(close_requests)}"
        filled_at = datetime.now(UTC)
        fills.append(
            {
                "id": f"{order_id}-fill",
                "order_id": order_id,
                "symbol": "AAPL",
                "side": "sell",
                "qty": closed_quantity,
                "price": 100,
                "time": filled_at,
            }
        )
        data = {
            "id": order_id,
            "symbol": "AAPL",
            "side": "sell",
            # Alpaca can report filled for the close order even when the
            # original position still has a residual quantity.
            "status": "filled",
            "filled_qty": str(closed_quantity),
            "filled_avg_price": "100",
            "submitted_at": filled_at.isoformat(),
            "filled_at": filled_at.isoformat(),
        }
        close_orders.append(data)
        return _HttpResponse(200, data)

    async def wait(_order_id, data):
        return data

    monkeypatch.setattr(adapter, "trading_session", session)
    monkeypatch.setattr(adapter, "get_positions", positions)
    monkeypatch.setattr(adapter, "get_fills", activities)
    monkeypatch.setattr(adapter, "_open_symbol_orders", no_orders)
    monkeypatch.setattr(adapter._client, "get", get)
    monkeypatch.setattr(adapter._client, "delete", delete)
    monkeypatch.setattr(adapter, "_wait_for_fill", wait)
    agent = _agent(adapter, monkeypatch)

    try:
        assert not await agent._request_owned_close(intent, adapter, result, "test")
        async with database.session() as db:
            stored_intent = await db.scalar(select(ExecutionIntent))
            stored_trade = await db.scalar(select(TradeRecord))
            assert stored_intent.status == "protection_failed"
            assert stored_intent.result["cleanup"]["filled_qty"] == 4
            assert stored_intent.result["cleanup"]["verified_residual_qty"] == 6
            assert stored_trade.reconciliation_status == "entry_cleanup_partial"

        assert await agent._request_owned_close(intent, adapter, result, "test")
        assert close_requests == [10, 6]
        async with database.session() as db:
            assert (await db.scalar(select(ExecutionIntent))).status == "cleanup_complete"
            assert (await db.scalar(select(TradeRecord))).reconciliation_status == (
                "entry_cleanup_filled"
            )
    finally:
        await adapter.close()


@pytest.mark.asyncio
async def test_recovery_preserves_rejected_cleanup_and_advances_to_attempt_two(
    database, monkeypatch
):
    intent = _intent(_event(), "protection_failed")
    intent.request["session"] = MarketSession.AFTER_HOURS.value
    intent.error = "protection_or_levels_failed"
    result = _filled()
    rejected_client_id = ExecuteAgent._cleanup_client_order_id(intent.trace_id, 1)
    next_client_id = ExecuteAgent._cleanup_client_order_id(intent.trace_id, 2)
    intent.result = {
        "entry": result.model_dump(mode="json"),
        "cleanup": {
            "status": "rejected",
            "order_id": "rejected-cleanup-0001",
            "client_order_id": rejected_client_id,
            "attempt": 1,
            "requested_qty": 10,
        },
        "reason": "protection_or_levels_failed",
    }
    trade = _trade("trace-1", protection="unresolved")
    trade.status = "reconcile"
    trade.entry_session = MarketSession.AFTER_HOURS.value
    trade.close_reason = "execution_risk_failed"
    trade.reconciliation_status = "entry_cleanup_rejected"
    await _seed(database, intent, trade)
    entry_data = {
        "id": result.order_id,
        "symbol": "AAPL",
        "side": "buy",
        "status": "filled",
        "filled_qty": "10",
        "filled_avg_price": str(result.filled_price),
        "submitted_at": (result.filled_at - timedelta(seconds=1)).isoformat(),
        "filled_at": result.filled_at.isoformat(),
    }
    close_orders = {
        rejected_client_id: {
            "id": "rejected-cleanup-0001",
            "client_order_id": rejected_client_id,
            "symbol": "AAPL",
            "side": "sell",
            "status": "rejected",
            "filled_qty": "0",
            "submitted_at": result.filled_at.isoformat(),
        }
    }
    broker_quantity = 10.0
    fills = [
        {
            "id": "entry-fill",
            "order_id": result.order_id,
            "symbol": "AAPL",
            "side": "buy",
            "qty": 10,
            "price": result.filled_price,
            "time": result.filled_at,
        }
    ]
    payloads = []
    entry_read_results = [
        TimeoutError("entry read failed before cleanup retry"),
        entry_data,
        TimeoutError("entry read failed before flat reconciliation"),
        entry_data,
    ]
    entry_reads = 0
    adapter = AlpacaAdapter()
    await _establish_entry_fence(adapter, intent, result, database.session)

    async def recovered(client_order_id):
        nonlocal entry_reads
        if client_order_id == intent.client_order_id:
            outcome = entry_read_results[min(entry_reads, len(entry_read_results) - 1)]
            entry_reads += 1
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        return close_orders.get(client_order_id)

    async def positions():
        return [_position(quantity=broker_quantity)] if broker_quantity else []

    async def activities(_after):
        return list(fills)

    async def session():
        return MarketSession.AFTER_HOURS

    async def cancel(_symbol):
        return True

    async def quote(_symbol, _session):
        return 99.0, 101.0

    async def get(url, **_kwargs):
        if url.endswith("/v2/positions/AAPL"):
            return _HttpResponse(
                200,
                {
                    "qty": str(broker_quantity),
                    "avg_entry_price": str(result.filled_price),
                },
            )
        if url.endswith("/v2/orders"):
            return _HttpResponse(200, [entry_data, *close_orders.values()])
        raise AssertionError(f"unexpected broker read: {url}")

    async def post(_url, json):
        payloads.append(dict(json))
        client_order_id = json["client_order_id"]
        assert client_order_id == next_client_id
        data = {
            "id": "accepted-cleanup-0002",
            "client_order_id": client_order_id,
            "symbol": "AAPL",
            "side": "sell",
            "status": "filled",
            "filled_qty": json["qty"],
            "filled_avg_price": json["limit_price"],
            "submitted_at": datetime.now(UTC).isoformat(),
            "filled_at": datetime.now(UTC).isoformat(),
        }
        close_orders[client_order_id] = data
        # A terminal broker response alone is not authoritative flatness. Keep
        # the position and activity ledger unchanged until the next test phase.
        return _HttpResponse(201, data)

    async def wait(_order_id, data):
        return data

    monkeypatch.setattr(adapter, "get_order_by_client_order_id", recovered)
    monkeypatch.setattr(adapter, "get_positions", positions)
    monkeypatch.setattr(adapter, "get_fills", activities)
    monkeypatch.setattr(adapter, "trading_session", session)
    monkeypatch.setattr(adapter, "_cancel_symbol_orders", cancel)
    monkeypatch.setattr(adapter, "_latest_bid_ask", quote)
    monkeypatch.setattr(adapter._client, "get", get)
    monkeypatch.setattr(adapter._client, "post", post)
    monkeypatch.setattr(adapter, "_wait_for_fill", wait)
    agent = _agent(adapter, monkeypatch)

    try:
        # A transient failure changes the intent to uncertain but must leave the
        # rejected cleanup evidence intact for the first successful entry read.
        await agent.recover()
        assert payloads == []
        async with database.session() as db:
            stored = await db.scalar(select(ExecutionIntent))
            assert stored.status == "uncertain"
            assert stored.result["reason"] == "protection_or_levels_failed"
            assert stored.result["cleanup"]["attempt"] == 1
            assert stored.result["cleanup"]["client_order_id"] == rejected_client_id

        # The next successful pass must immediately advance to attempt 0002 even
        # though its transient recovery status is fill_received.
        await agent.recover()

        assert len(payloads) == 1
        assert payloads[0]["client_order_id"] == next_client_id
        assert broker_quantity == 10
        async with database.session() as db:
            stored = await db.scalar(select(ExecutionIntent))
            assert stored.status == "protection_failed"
            assert stored.result["entry"]["order_id"] == result.order_id
            assert stored.result["reason"] == "protection_or_levels_failed"
            assert stored.result["cleanup"]["attempt"] == 2
            assert stored.result["cleanup"]["client_order_id"] == next_client_id
            assert stored.result["cleanup"]["verified_residual_qty"] == 10

        # Alternate failure/success once more. The failed pass can change status,
        # but cannot erase attempt 0002 or its authoritative residual evidence.
        await agent.recover()
        assert len(payloads) == 1
        async with database.session() as db:
            stored = await db.scalar(select(ExecutionIntent))
            assert stored.status == "uncertain"
            assert stored.result["reason"] == "protection_or_levels_failed"
            assert stored.result["cleanup"]["attempt"] == 2
            assert stored.result["cleanup"]["client_order_id"] == next_client_id
            assert stored.result["cleanup"]["verified_residual_qty"] == 10

        # The close fill and flat position become visible after the first
        # successful pass. Recovery finishes from evidence without resending.
        broker_quantity = 0
        fills.append(
            {
                "id": "accepted-cleanup-0002-fill",
                "order_id": "accepted-cleanup-0002",
                "symbol": "AAPL",
                "side": "sell",
                "qty": 10,
                "price": 99,
                "time": datetime.now(UTC),
            }
        )
        await agent.recover()

        assert entry_reads == 4
        assert len(payloads) == 1
        async with database.session() as db:
            stored = await db.scalar(select(ExecutionIntent))
            assert stored.status == "cleanup_complete"
            assert stored.result["cleanup"]["attempt"] == 2
            assert stored.result["cleanup"]["verified_flat"] is True
            assert stored.result["cleanup"]["verified_residual_qty"] == 0
    finally:
        await adapter.close()


@pytest.mark.asyncio
async def test_concurrent_recovery_submits_one_deterministic_extended_close(
    database, monkeypatch
):
    intent = _intent(_event(), "protection_failed")
    intent.request["session"] = MarketSession.AFTER_HOURS.value
    trade = _trade("trace-1", protection="unresolved")
    trade.status = "reconcile"
    trade.entry_session = MarketSession.AFTER_HOURS.value
    trade.close_reason = "execution_risk_failed"
    trade.reconciliation_status = "protection_or_levels_failed"
    incident = RecoveryIncident(
        incident_key="protection:trace-1",
        symbol="AAPL",
        market="us_equity",
        kind="protection",
        status="open",
        detail="existing rejection",
    )
    await _seed(database, intent, trade, incident)
    result = _filled()
    entry_data = {
        "id": result.order_id,
        "symbol": "AAPL",
        "side": "buy",
        "status": "filled",
        "filled_qty": "10",
        "filled_avg_price": str(result.filled_price),
        "submitted_at": (result.filled_at - timedelta(seconds=1)).isoformat(),
        "filled_at": result.filled_at.isoformat(),
    }
    broker_quantity = 10.0
    fills = [
        {
            "id": "entry-fill",
            "order_id": result.order_id,
            "symbol": "AAPL",
            "side": "buy",
            "qty": 10,
            "price": result.filled_price,
            "time": result.filled_at,
        }
    ]
    close_orders = {}
    payloads = []
    close_started = asyncio.Event()
    finish_close = asyncio.Event()
    adapters = [AlpacaAdapter(), AlpacaAdapter()]
    await _establish_entry_fence(adapters[0], intent, result, database.session)

    async def recovered(client_order_id):
        if client_order_id == intent.client_order_id:
            return entry_data
        return close_orders.get(client_order_id)

    async def positions():
        return [_position(quantity=broker_quantity)] if broker_quantity else []

    async def activities(_after):
        return list(fills)

    async def session(*_args, **_kwargs):
        return MarketSession.AFTER_HOURS

    async def cancel(_symbol):
        return True

    async def quote(_symbol, _session):
        return 99.0, 101.0

    async def get(url, **_kwargs):
        if url.endswith("/v2/positions/AAPL"):
            return _HttpResponse(
                200,
                {
                    "qty": str(broker_quantity),
                    "avg_entry_price": str(result.filled_price),
                },
            )
        if url.endswith("/v2/orders"):
            return _HttpResponse(200, [entry_data, *close_orders.values()])
        raise AssertionError(f"unexpected broker read: {url}")

    async def post(_url, json):
        nonlocal broker_quantity
        payloads.append(dict(json))
        close_started.set()
        await finish_close.wait()
        client_order_id = json["client_order_id"]
        order_id = f"extended-close-{len(payloads)}"
        quantity = float(json["qty"])
        broker_quantity -= quantity
        data = {
            "id": order_id,
            "client_order_id": client_order_id,
            "symbol": "AAPL",
            "side": "sell",
            "status": "filled",
            "filled_qty": str(quantity),
            "filled_avg_price": json["limit_price"],
            "submitted_at": datetime.now(UTC).isoformat(),
            "filled_at": datetime.now(UTC).isoformat(),
        }
        close_orders[client_order_id] = data
        fills.append(
            {
                "id": f"{order_id}-fill",
                "order_id": order_id,
                "symbol": "AAPL",
                "side": "sell",
                "qty": quantity,
                "price": float(json["limit_price"]),
                "time": datetime.now(UTC),
            }
        )
        return _HttpResponse(201, data)

    async def wait(_order_id, data):
        return data

    for adapter in adapters:
        monkeypatch.setattr(adapter, "get_order_by_client_order_id", recovered)
        monkeypatch.setattr(adapter, "get_positions", positions)
        monkeypatch.setattr(adapter, "get_fills", activities)
        monkeypatch.setattr(adapter, "trading_session", session)
        monkeypatch.setattr(adapter, "_cancel_symbol_orders", cancel)
        monkeypatch.setattr(adapter, "_latest_bid_ask", quote)
        monkeypatch.setattr(adapter._client, "get", get)
        monkeypatch.setattr(adapter._client, "post", post)
        monkeypatch.setattr(adapter, "_wait_for_fill", wait)
    agents = [_agent(adapter, monkeypatch) for adapter in adapters]

    try:
        recoveries = [asyncio.create_task(agent.recover()) for agent in agents]
        await asyncio.wait_for(close_started.wait(), timeout=2)
        # Keep the first close in flight while the independent recovery worker
        # gets a chance to select the same durable intent.
        await asyncio.sleep(0.05)
        finish_close.set()
        await asyncio.gather(*recoveries)
        assert broker_quantity == 0
        assert len(payloads) == 1
        assert payloads[0]["client_order_id"] == ExecuteAgent._cleanup_client_order_id(
            intent.trace_id, 1
        )
        async with database.session() as db:
            assert (await db.scalar(select(ExecutionIntent))).status == "cleanup_complete"
            assert (await db.scalar(select(TradeRecord))).reconciliation_status == (
                "entry_cleanup_filled"
            )

        await agents[0].recover()
        assert len(payloads) == 1
        assert broker_quantity == 0
    finally:
        for adapter in adapters:
            await adapter.close()


@pytest.mark.asyncio
async def test_stale_execute_and_monitor_recovery_cannot_replace_new_entry_fence(
    database, monkeypatch
):
    intent = _intent(_event(), "protection_failed")
    trade = _trade("trace-1", protection="unresolved")
    trade.status = "reconcile"
    trade.close_reason = "execution_risk_failed"
    trade.reconciliation_status = "protection_or_levels_failed"
    await _seed(database, intent, trade)
    old_result = _filled()
    old_adapter = AlpacaAdapter()
    replacement_adapter = AlpacaAdapter()
    await _establish_entry_fence(old_adapter, intent, old_result, database.session)

    replacement_order = OrderRequest(
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        direction=TradeDirection.LONG,
        quantity=10,
        client_order_id="ait-replacement-order",
    )
    new_result = OrderResult(
        order_id="order-new",
        symbol="AAPL",
        status="filled",
        filled_price=old_result.filled_price,
        filled_qty=10,
        filled_at=old_result.filled_at + timedelta(seconds=2),
        client_order_id=replacement_order.client_order_id,
    )

    async def replacement_fill(_order):
        return new_result

    replacement_adapter._place_order_locked = replacement_fill
    await replacement_adapter.place_order(
        replacement_order, session_factory=database.session
    )
    entry_data = {
        "id": old_result.order_id,
        "symbol": "AAPL",
        "side": "buy",
        "status": "filled",
        "filled_qty": "10",
        "filled_avg_price": str(old_result.filled_price),
        "submitted_at": (old_result.filled_at - timedelta(seconds=1)).isoformat(),
        "filled_at": old_result.filled_at.isoformat(),
    }

    async def recovered(_client_order_id):
        # The newer replacement order is deliberately absent from recovery.
        return entry_data

    async def positions():
        return [
            _position(quantity=10)
        ]

    async def fills(_after):
        return [
            {
                "id": "old-entry-fill",
                "order_id": old_result.order_id,
                "symbol": "AAPL",
                "side": "buy",
                "qty": 10,
                "price": old_result.filled_price,
                "time": old_result.filled_at,
            }
        ]

    async def no_fees(_after):
        return []

    side_effects = []

    async def forbidden(*_args, **_kwargs):
        side_effects.append(True)
        raise AssertionError("stale recovery must not cancel protection or close")

    monkeypatch.setattr(old_adapter, "get_order_by_client_order_id", recovered)
    monkeypatch.setattr(old_adapter, "get_positions", positions)
    monkeypatch.setattr(old_adapter, "get_fills", fills)
    monkeypatch.setattr(old_adapter, "get_fee_activities", no_fees)
    monkeypatch.setattr(old_adapter, "_close_position_guarded", forbidden)
    monkeypatch.setattr(old_adapter, "restore_protective_stop", forbidden)
    execute = _agent(old_adapter, monkeypatch)

    try:
        assert await execute.recover() == 0
        async with database.session() as db:
            fence = await db.scalar(select(BrokerEntryFence))
            stored_intent = await db.scalar(select(ExecutionIntent))
            assert fence.order_id == "order-new"
            assert fence.state == "active"
            assert stored_intent.status == "uncertain"
            assert stored_intent.error == (
                "Recovered order does not match the current entry generation"
            )

        monitor = MonitorAgent(MarketRegistry(), EventBus())
        monkeypatch.setattr(monitor.registry, "get", lambda _market: old_adapter)
        assert await monitor.reconcile_open_trades() == 0
        async with database.session() as db:
            fence = await db.scalar(select(BrokerEntryFence))
            stored_trade = await db.scalar(select(TradeRecord))
            assert stored_trade.status == "reconcile"
            assert stored_trade.reconciliation_status == "entry_fence_mismatch"
            assert fence.order_id == "order-new"
            assert fence.state == "active"
        assert side_effects == []
    finally:
        await old_adapter.close()
        await replacement_adapter.close()


@pytest.mark.asyncio
async def test_restarted_monitor_reconciles_and_closes_latest_owned_residual(
    database, monkeypatch
):
    intent = _intent(_event(), "fill_received")
    result = _filled()
    trade = _trade("trace-1", protection="software")
    trade.opened_at = result.filled_at
    trade.entry_price = result.filled_price
    await _seed(database, intent, trade)
    original_adapter = AlpacaAdapter()
    restarted_adapter = AlpacaAdapter()
    await _establish_entry_fence(original_adapter, intent, result, database.session)
    broker_quantity = 10.0
    entry_data = {
        "id": result.order_id,
        "symbol": "AAPL",
        "side": "buy",
        "status": "filled",
        "filled_qty": "10",
        "filled_avg_price": str(result.filled_price),
        "submitted_at": (result.filled_at - timedelta(seconds=1)).isoformat(),
        "filled_at": result.filled_at.isoformat(),
    }
    fills = [
        {
            "id": "entry-fill",
            "order_id": result.order_id,
            "symbol": "AAPL",
            "side": "buy",
            "qty": 10,
            "price": result.filled_price,
            "time": result.filled_at,
        }
    ]
    close_orders = []
    delete_calls = []

    async def session(*_args, **_kwargs):
        return MarketSession.REGULAR

    async def positions():
        return [_position(quantity=broker_quantity)] if broker_quantity else []

    async def activities(_after):
        return list(fills)

    async def no_fees(_after):
        return []

    async def quote(_symbol):
        return Quote(
            symbol="AAPL",
            price=90,
            bid=90,
            ask=90.1,
            timestamp=datetime.now(UTC),
        )

    async def get(url, **_kwargs):
        if url.endswith("/v2/positions/AAPL"):
            if not broker_quantity:
                return _HttpResponse(404, {})
            return _HttpResponse(
                200,
                {"qty": str(broker_quantity), "avg_entry_price": str(result.filled_price)},
            )
        if url.endswith("/v2/orders"):
            return _HttpResponse(200, [entry_data, *close_orders])
        raise AssertionError(f"unexpected broker read: {url}")

    async def no_open_orders(_symbol):
        return []

    async def cancel(_symbol, **_kwargs):
        return True

    async def delete(_url, **_kwargs):
        nonlocal broker_quantity
        delete_calls.append("AAPL")
        broker_quantity = 0
        filled_at = datetime.now(UTC)
        data = {
            "id": "monitor-close",
            "symbol": "AAPL",
            "side": "sell",
            "status": "filled",
            "filled_qty": "10",
            "filled_avg_price": "90",
            "submitted_at": filled_at.isoformat(),
            "filled_at": filled_at.isoformat(),
        }
        close_orders.append(data)
        fills.append(
            {
                "id": "monitor-close-fill",
                "order_id": "monitor-close",
                "symbol": "AAPL",
                "side": "sell",
                "qty": 10,
                "price": 90,
                "time": filled_at,
            }
        )
        return _HttpResponse(200, data)

    async def reject_protection(_url, **_kwargs):
        # A definitive rejection resolves the durable protection attempt and
        # leaves the exact entry active for the software stop close below.
        # Never depend on a real broker response in this recovery test.
        return _HttpResponse(422, {"message": "protection rejected for test"})

    async def wait(_order_id, data):
        return data

    async def publish(*_args, **_kwargs):
        return None

    async def no_escalation():
        return None

    monkeypatch.setattr(restarted_adapter, "trading_session", session)
    monkeypatch.setattr(restarted_adapter, "get_positions", positions)
    monkeypatch.setattr(restarted_adapter, "get_fills", activities)
    monkeypatch.setattr(restarted_adapter, "get_fee_activities", no_fees)
    monkeypatch.setattr(restarted_adapter, "get_quote", quote)
    monkeypatch.setattr(restarted_adapter, "_open_symbol_orders", no_open_orders)
    monkeypatch.setattr(restarted_adapter, "_cancel_symbol_orders", cancel)
    monkeypatch.setattr(restarted_adapter._client, "get", get)
    monkeypatch.setattr(restarted_adapter._client, "post", reject_protection)
    monkeypatch.setattr(restarted_adapter._client, "delete", delete)
    monkeypatch.setattr(restarted_adapter, "_wait_for_fill", wait)
    monkeypatch.setattr("src.agents.monitor.publish_stage_event", publish)
    monitor = MonitorAgent(MarketRegistry(), EventBus())
    monkeypatch.setattr(monitor.registry, "get", lambda _market: restarted_adapter)
    monkeypatch.setattr(monitor, "_escalate_protection_failures", no_escalation)

    try:
        assert await monitor.run_check() == 1
        assert delete_calls == ["AAPL"]
        async with database.session() as db:
            fence = await db.scalar(select(BrokerEntryFence))
            stored_trade = await db.scalar(select(TradeRecord))
            assert stored_trade.status == "closed"
            assert fence.state == "empty"
            assert fence.order_id is None
    finally:
        await original_adapter.close()
        await restarted_adapter.close()


async def _exercise_inflight_replacement(database, monkeypatch):
    intent = _intent(_event(), "fill_received")
    old_result = _filled()
    old_adapter = AlpacaAdapter()
    replacement_adapter = AlpacaAdapter()
    await _establish_entry_fence(old_adapter, intent, old_result, database.session)
    started = asyncio.Event()
    finish = asyncio.Event()
    replacement_order = OrderRequest(
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        direction=TradeDirection.LONG,
        quantity=10,
        client_order_id="ait-inflight-replacement",
    )
    new_result = OrderResult(
        order_id="order-new",
        symbol="AAPL",
        status="filled",
        filled_price=100.25,
        filled_qty=10,
        filled_at=datetime.now(UTC),
        client_order_id=replacement_order.client_order_id,
    )

    async def replacement_fill(_order):
        started.set()
        await finish.wait()
        return new_result

    async def forbidden_session(*_args, **_kwargs):
        raise AssertionError("the stale close must stop before any broker operation")

    replacement_adapter._place_order_locked = replacement_fill
    old_adapter.trading_session = forbidden_session

    try:
        entry_task = asyncio.create_task(
            replacement_adapter.place_order(
                replacement_order, session_factory=database.session
            )
        )
        await asyncio.wait_for(started.wait(), timeout=2)
        close_task = asyncio.create_task(
            old_adapter.close_position(
                "AAPL",
                expected_direction=TradeDirection.LONG,
                expected_quantity=10,
                expected_entry_order_id=old_result.order_id,
                expected_entry_opened_at=old_result.filled_at,
                session_factory=database.session,
            )
        )
        await asyncio.sleep(0.05)
        assert not close_task.done()
        finish.set()
        assert (await entry_task).order_id == "order-new"
        assert (await close_task).status == "failed"
        async with database.session() as db:
            fence = await db.scalar(select(BrokerEntryFence))
            assert fence.state == "active"
            assert fence.order_id == "order-new"
    finally:
        finish.set()
        await old_adapter.close()
        await replacement_adapter.close()


@pytest.mark.asyncio
async def test_inflight_replacement_serializes_and_invalidates_old_close(
    database, monkeypatch
):
    await _exercise_inflight_replacement(database, monkeypatch)


@pytest.mark.asyncio
async def test_postgres_inflight_replacement_serializes_and_invalidates_old_close(
    postgres_database, monkeypatch
):
    await _exercise_inflight_replacement(postgres_database, monkeypatch)
    assert await _postgres_advisory_lock_states(postgres_database) == []


@pytest.mark.asyncio
async def test_postgres_recovery_claim_is_exclusive_pinned_and_released(
    postgres_database, monkeypatch
):
    agent = _agent(_Broker(), monkeypatch)

    async with agent._recovery_claim("postgres-claim") as claimed:
        assert claimed
        # The lock-owning connection remains checked out but has no transaction
        # open while recovery performs broker I/O.
        assert await _postgres_advisory_lock_states(postgres_database) == ["idle"]
        async with agent._recovery_claim("postgres-claim") as overlapping:
            assert not overlapping
        assert await _postgres_advisory_lock_states(postgres_database) == ["idle"]
    assert await _postgres_advisory_lock_states(postgres_database) == []

    # A later claim on the same engine must succeed after release. Repetition
    # also proves that unlocks do not leave session locks pooled or reentrant.
    async with agent._recovery_claim("postgres-claim") as later:
        assert later
    for _ in range(5):
        async with agent._recovery_claim("postgres-claim") as repeated:
            assert repeated
            assert await _postgres_advisory_lock_states(postgres_database) == ["idle"]
        assert await _postgres_advisory_lock_states(postgres_database) == []

    # Cancel immediately before and after real server lock/unlock calls. The
    # after-server acquisition case leaves an actual session lock that only
    # invalidating the physical connection can reliably release.
    for statement, after_server in (
        ("pg_try_advisory_lock", False),
        ("pg_try_advisory_lock", True),
        ("pg_advisory_unlock", False),
        ("pg_advisory_unlock", True),
    ):
        engine_type = type(postgres_database.engine)
        original_class_connect = engine_type.connect
        original_connect = postgres_database.engine.connect
        connections = []

        def ambiguous_connect(
            _engine,
            connect=original_connect,
            statement=statement,
            after_server=after_server,
            connections=connections,
        ):
            connection = _AmbiguousClaimConnection(connect(), statement, after_server)
            connections.append(connection)
            return connection

        trace_id = f"postgres-cancel-{statement}-{after_server}"
        monkeypatch.setattr(engine_type, "connect", ambiguous_connect)
        try:
            with pytest.raises(asyncio.CancelledError):
                async with agent._recovery_claim(trace_id) as claimed:
                    assert claimed
        finally:
            monkeypatch.setattr(engine_type, "connect", original_class_connect)

        assert len(connections) == 1
        assert connections[0].invalidated
        assert connections[0].server_completed is after_server
        assert await _postgres_advisory_lock_states(postgres_database) == []
        # Reuse the same engine to prove no pooled lock can be reacquired
        # reentrantly or block a later legitimate recovery.
        async with agent._recovery_claim(trace_id) as reclaimed:
            assert reclaimed
        assert await _postgres_advisory_lock_states(postgres_database) == []


@pytest.mark.asyncio
async def test_postgres_concurrent_recovery_submits_only_one_cleanup(
    postgres_database, monkeypatch
):
    intent = _intent(_event(), "protection_failed")
    intent.request["session"] = MarketSession.AFTER_HOURS.value
    trade = _trade("trace-1", protection="unresolved")
    trade.status = "reconcile"
    trade.entry_session = MarketSession.AFTER_HOURS.value
    trade.close_reason = "execution_risk_failed"
    trade.reconciliation_status = "protection_or_levels_failed"
    await _seed(postgres_database, intent, trade)
    result = _filled()
    entry_data = {
        "id": result.order_id,
        "symbol": "AAPL",
        "side": "buy",
        "status": "filled",
        "filled_qty": "10",
        "filled_avg_price": str(result.filled_price),
        "submitted_at": (result.filled_at - timedelta(seconds=1)).isoformat(),
        "filled_at": result.filled_at.isoformat(),
    }
    broker_quantity = 10.0
    fills = [
        {
            "id": "entry-fill",
            "order_id": result.order_id,
            "symbol": "AAPL",
            "side": "buy",
            "qty": 10,
            "price": result.filled_price,
            "time": result.filled_at,
        }
    ]
    close_calls = []
    close_started = asyncio.Event()
    finish_close = asyncio.Event()

    async def positions():
        return [_position(quantity=broker_quantity)] if broker_quantity > 0 else []

    async def activities(_after):
        return list(fills)

    async def close(symbol):
        nonlocal broker_quantity
        close_calls.append(symbol)
        close_started.set()
        await finish_close.wait()
        quantity = 10.0
        broker_quantity -= quantity
        order_id = f"postgres-cleanup-{len(close_calls)}"
        filled_at = datetime.now(UTC)
        fills.append(
            {
                "id": f"{order_id}-fill",
                "order_id": order_id,
                "symbol": symbol,
                "side": "sell",
                "qty": quantity,
                "price": 100,
                "time": filled_at,
            }
        )
        return OrderResult(
            order_id=order_id,
            symbol=symbol,
            status="filled",
            filled_price=100,
            filled_qty=quantity,
            filled_at=filled_at,
        )

    brokers = [_Broker(recovered_order=entry_data) for _ in range(2)]
    for broker in brokers:
        broker.get_positions = positions
        broker.get_fills = activities
        broker.close_position = close
    agents = [_agent(broker, monkeypatch) for broker in brokers]

    recoveries = [asyncio.create_task(agent.recover()) for agent in agents]
    await asyncio.wait_for(close_started.wait(), timeout=2)
    # Let the second worker select the same intent while the first close is in
    # flight, then release either one or (on a regression) both close calls.
    await asyncio.sleep(0.05)
    finish_close.set()
    await asyncio.gather(*recoveries)

    assert close_calls == ["AAPL"]
    assert broker_quantity == 0
    async with postgres_database.session() as db:
        assert (await db.scalar(select(ExecutionIntent))).status == "cleanup_complete"
    assert await _postgres_advisory_lock_states(postgres_database) == []

    await agents[0].recover()
    assert close_calls == ["AAPL"]


@pytest.mark.asyncio
async def test_concurrent_record_fill_atomically_inserts_one_trade(database, monkeypatch):
    intent = _intent(_event(), "fill_received")
    await _seed(database, intent)
    barrier = asyncio.Barrier(2)
    broker = _Broker()

    async def protected(symbol, direction, quantity, stop):
        broker.stop_checks.append((symbol, direction, quantity, stop))
        await barrier.wait()
        return True

    monkeypatch.setattr(broker, "reconcile_protective_stop", protected)
    agent = _agent(broker, monkeypatch)
    result = _filled()

    outcomes = await asyncio.gather(
        agent._record_fill(intent, result),
        agent._record_fill(intent, result),
    )

    assert outcomes == [True, True]
    assert broker.closed == []
    async with database.session() as db:
        trades = list((await db.execute(select(TradeRecord))).scalars().all())
        memos = list((await db.execute(select(AgentMemo))).scalars().all())
        assert len(trades) == 1
        assert trades[0].status == "open"
        assert len(memos) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("malformation", ["missing_status", "missing_broker_id"])
async def test_malformed_replacement_stays_pending_without_reviving_old_fence(
    database, malformation
):
    intent = _intent(_event(), "fill_received")
    old_result = _filled()
    old_adapter = AlpacaAdapter()
    malformed_adapter = AlpacaAdapter()
    replacement_adapter = AlpacaAdapter()
    await _establish_entry_fence(old_adapter, intent, old_result, database.session)
    malformed_order = OrderRequest(
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        direction=TradeDirection.LONG,
        quantity=10,
        client_order_id="ait-malformed-replacement",
    )

    async def malformed_response(order):
        if malformation == "missing_status":
            data = {
                "id": "order-malformed",
                "filled_qty": "0",
                "filled_avg_price": None,
            }
        else:
            data = {
                "status": "filled",
                "filled_qty": "10",
                "filled_avg_price": "100.25",
                "filled_at": datetime.now(UTC).isoformat(),
            }
        return malformed_adapter._entry_result(order, data)

    malformed_adapter._place_order_locked = malformed_response
    replacement_order = OrderRequest(
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        direction=TradeDirection.LONG,
        quantity=10,
        client_order_id="ait-after-malformed-replacement",
    )
    new_result = OrderResult(
        order_id="order-new",
        symbol="AAPL",
        status="filled",
        filled_price=100.25,
        filled_qty=10,
        filled_at=old_result.filled_at + timedelta(minutes=1),
        client_order_id=replacement_order.client_order_id,
    )

    async def replacement_fill(_order):
        return new_result

    replacement_adapter._place_order_locked = replacement_fill

    try:
        malformed_result = await malformed_adapter.place_order(
            malformed_order, session_factory=database.session
        )
        assert malformed_result.status == "failed"
        if malformation == "missing_broker_id":
            assert malformed_result.order_id == "uncertain-AAPL"
            assert malformed_result.filled_qty == 10
        async with database.session() as db:
            fence = await db.scalar(select(BrokerEntryFence))
            assert fence.state == "entry_pending"
            assert fence.client_order_id == malformed_order.client_order_id
            assert fence.previous_order_id == old_result.order_id
            assert fence.order_id is None

        # A different valid system order cannot leapfrog the unresolved durable
        # generation and leave the old adapter with a revived opposing fence.
        blocked = await replacement_adapter.place_order(
            replacement_order, session_factory=database.session
        )
        assert blocked.status == "rejected"
        async with database.session() as db:
            fence = await db.scalar(select(BrokerEntryFence))
            assert fence.state == "entry_pending"
            assert fence.client_order_id == malformed_order.client_order_id

        # Only an exact later broker read may resolve the malformed response.
        recovered = OrderResult(
            order_id="order-malformed",
            symbol="AAPL",
            status="canceled",
            client_order_id=malformed_order.client_order_id,
        )
        assert await malformed_adapter.recover_owned_entry(
            malformed_order, recovered, session_factory=database.session
        )
        async with database.session() as db:
            fence = await db.scalar(select(BrokerEntryFence))
            assert fence.state == "active"
            assert fence.order_id == old_result.order_id

        replaced = await replacement_adapter.place_order(
            replacement_order, session_factory=database.session
        )
        assert replaced.status == "filled"

        async def forbidden_session(*_args, **_kwargs):
            raise AssertionError("the old generation must fail before broker I/O")

        old_adapter.trading_session = forbidden_session
        stale_close = await old_adapter.close_position(
            "AAPL",
            expected_direction=TradeDirection.LONG,
            expected_quantity=10,
            expected_entry_order_id=old_result.order_id,
            expected_entry_opened_at=old_result.filled_at,
            allow_legacy_empty=True,
            session_factory=database.session,
        )
        assert stale_close.status == "failed"
        async with database.session() as db:
            fence = await db.scalar(select(BrokerEntryFence))
            assert fence.state == "active"
            assert fence.order_id == "order-new"
    finally:
        await old_adapter.close()
        await malformed_adapter.close()
        await replacement_adapter.close()


async def _exercise_default_durable_coordination(database, monkeypatch):
    monkeypatch.setattr(
        "src.markets.alpaca.adapter.default_session_factory", database.session
    )
    intent = _intent(_event(), "fill_received")
    old_result = _filled()
    old_adapter = AlpacaAdapter()
    replacement_adapter = AlpacaAdapter()
    # Neither adapter receives an explicit factory. Their production defaults
    # must still resolve to the same durable account/symbol fence.
    await _establish_entry_fence(old_adapter, intent, old_result, None)
    replacement_order = OrderRequest(
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        direction=TradeDirection.LONG,
        quantity=10,
        client_order_id="ait-default-shared-replacement",
    )
    new_result = OrderResult(
        order_id="order-new-default",
        symbol="AAPL",
        status="filled",
        filled_price=100.25,
        filled_qty=10,
        filled_at=old_result.filled_at + timedelta(seconds=2),
        client_order_id=replacement_order.client_order_id,
    )

    async def replacement_fill(_order):
        return new_result

    replacement_adapter._place_order_locked = replacement_fill

    async def forbidden_session(*_args, **_kwargs):
        raise AssertionError("a stale default adapter must not reach the broker")

    try:
        placed = await replacement_adapter.place_order(replacement_order)
        assert placed.status == "filled"
        assert await old_adapter.owned_entry_state(
            "AAPL", old_result.order_id
        ) is None
        assert await replacement_adapter.owned_entry_state(
            "AAPL", new_result.order_id
        ) == "active"

        old_adapter.trading_session = forbidden_session
        stale_close = await old_adapter.close_position(
            "AAPL",
            expected_direction=TradeDirection.LONG,
            expected_quantity=10,
            expected_entry_order_id=old_result.order_id,
            expected_entry_opened_at=old_result.filled_at,
            allow_legacy_empty=True,
        )
        assert stale_close.status == "failed"
        async with database.session() as db:
            fences = list((await db.execute(select(BrokerEntryFence))).scalars().all())
            assert len(fences) == 1
            assert fences[0].state == "active"
            assert fences[0].order_id == new_result.order_id
    finally:
        await old_adapter.close()
        await replacement_adapter.close()


@pytest.mark.asyncio
async def test_default_adapters_share_one_durable_fence(database, monkeypatch):
    await _exercise_default_durable_coordination(database, monkeypatch)


@pytest.mark.asyncio
async def test_postgres_default_adapters_share_one_durable_fence(
    postgres_database, monkeypatch
):
    await _exercise_default_durable_coordination(postgres_database, monkeypatch)
    assert await _postgres_advisory_lock_states(postgres_database) == []


async def _exercise_protection_replacement_serialization(database):
    intent = _intent(_event(), "fill_received")
    old_result = _filled()
    owner = AlpacaAdapter()
    replacement = AlpacaAdapter()
    await _establish_entry_fence(owner, intent, old_result, database.session)
    started = asyncio.Event()
    finish = asyncio.Event()
    replacement_started = asyncio.Event()
    mutations = []

    async def mutate_stop(*_args, **_kwargs):
        mutations.append("started")
        started.set()
        await finish.wait()
        mutations.append("finished")
        return True

    owner._reconcile_protective_stop = mutate_stop
    replacement_order = OrderRequest(
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        direction=TradeDirection.LONG,
        quantity=10,
        client_order_id="ait-protection-race-replacement",
    )
    new_result = OrderResult(
        order_id="order-after-protection",
        symbol="AAPL",
        status="filled",
        filled_price=100.25,
        filled_qty=10,
        filled_at=old_result.filled_at + timedelta(seconds=2),
        client_order_id=replacement_order.client_order_id,
    )

    async def replacement_fill(_order):
        replacement_started.set()
        return new_result

    replacement._place_order_locked = replacement_fill
    restore_task = asyncio.create_task(
        owner.restore_protective_stop(
            "AAPL",
            TradeDirection.LONG,
            10,
            95,
            expected_entry_order_id=old_result.order_id,
            session_factory=database.session,
        )
    )
    entry_task = None
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        entry_task = asyncio.create_task(
            replacement.place_order(
                replacement_order, session_factory=database.session
            )
        )
        await asyncio.sleep(0.05)
        assert not entry_task.done()
        assert not replacement_started.is_set()
        finish.set()
        assert await restore_task is True
        assert (await entry_task).status == "filled"
        assert mutations == ["started", "finished"]

        # Once the replacement commits, the old generation cannot mutate stops.
        assert await owner.restore_protective_stop(
            "AAPL",
            TradeDirection.LONG,
            10,
            95,
            expected_entry_order_id=old_result.order_id,
            session_factory=database.session,
        ) is False
        assert mutations == ["started", "finished"]
        async with database.session() as db:
            fence = await db.scalar(select(BrokerEntryFence))
            assert fence.state == "active"
            assert fence.order_id == new_result.order_id
    finally:
        finish.set()
        if entry_task is not None:
            await entry_task
        await owner.close()
        await replacement.close()


@pytest.mark.asyncio
async def test_protection_mutation_serializes_with_replacement(database):
    await _exercise_protection_replacement_serialization(database)


@pytest.mark.asyncio
async def test_postgres_protection_mutation_serializes_with_replacement(
    postgres_database,
):
    await _exercise_protection_replacement_serialization(postgres_database)
    assert await _postgres_advisory_lock_states(postgres_database) == []


async def _exercise_pending_close_reconciliation(database, monkeypatch, already_closed):
    monkeypatch.setattr("src.agents.monitor.async_session", database.session)
    intent = _intent(_event(), "fill_received")
    result = _filled()
    trade = _trade("trace-1", protection="software")
    trade.opened_at = result.filled_at.astimezone(UTC).replace(tzinfo=None)
    if already_closed:
        trade.status = "closed"
        trade.reconciliation_status = "close_publish_pending"
        trade.quantity = 0
        trade.exit_price = 101
        trade.closed_at = trade.opened_at + timedelta(minutes=1)
    await _seed(database, intent, trade)
    adapter = AlpacaAdapter()
    replacement = AlpacaAdapter()
    await _establish_entry_fence(adapter, intent, result, database.session)
    # Simulate a crash after the broker close but before its fence outcome commit.
    async with adapter._entry_coordinator.operation(
        "us_equity", "AAPL", session_factory=database.session
    ) as operation:
        assert await operation.begin_close(result.order_id)

    closed_at = result.filled_at + timedelta(minutes=1)
    fills = [
        {
            "id": "entry-fill",
            "order_id": result.order_id,
            "symbol": "AAPL",
            "side": "buy",
            "qty": 10,
            "price": result.filled_price,
            "time": result.filled_at,
        },
        {
            "id": "close-fill",
            "order_id": "close-order",
            "symbol": "AAPL",
            "side": "sell",
            "qty": 10,
            "price": 101,
            "time": closed_at,
        },
    ]

    async def positions():
        return []

    async def activities(_after):
        return list(fills)

    async def no_fees(_after):
        return []

    async def get(url, **_kwargs):
        if url.endswith("/v2/positions/AAPL"):
            return _HttpResponse(404, {})
        raise AssertionError(f"unexpected broker read: {url}")

    async def publish(_event):
        return None

    adapter.get_positions = positions
    adapter.get_fills = activities
    adapter.get_fee_activities = no_fees
    adapter._client.get = get
    monitor = MonitorAgent(MarketRegistry(), EventBus())
    monkeypatch.setattr(monitor.registry, "get", lambda _market: adapter)
    monkeypatch.setattr(monitor, "_publish_close", publish)
    replacement_order = OrderRequest(
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        direction=TradeDirection.LONG,
        quantity=10,
        client_order_id="ait-after-pending-close-reconciliation",
    )
    new_result = OrderResult(
        order_id="order-after-reconciled-close",
        symbol="AAPL",
        status="filled",
        filled_price=101,
        filled_qty=10,
        filled_at=closed_at + timedelta(minutes=1),
        client_order_id=replacement_order.client_order_id,
    )

    async def replacement_fill(_order):
        return new_result

    replacement._place_order_locked = replacement_fill

    try:
        assert await monitor.reconcile_open_trades() == 1
        async with database.session() as db:
            persisted = await db.scalar(select(TradeRecord))
            fence = await db.scalar(select(BrokerEntryFence))
            assert persisted.status == "closed"
            assert persisted.reconciliation_status == "close_published"
            assert fence.state == "empty"
            assert fence.order_id is None

        # Clearing the pending close is not merely cosmetic: the next valid
        # coordinated generation must be able to enter immediately.
        placed = await replacement.place_order(
            replacement_order, session_factory=database.session
        )
        assert placed.status == "filled"
        async with database.session() as db:
            fence = await db.scalar(select(BrokerEntryFence))
            assert fence.state == "active"
            assert fence.order_id == new_result.order_id
    finally:
        await adapter.close()
        await replacement.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("already_closed", [False, True])
async def test_reconciliation_resolves_pending_close_before_durable_completion(
    database, monkeypatch, already_closed
):
    await _exercise_pending_close_reconciliation(
        database, monkeypatch, already_closed
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("already_closed", [False, True])
async def test_postgres_reconciliation_resolves_pending_close(
    postgres_database, monkeypatch, already_closed
):
    await _exercise_pending_close_reconciliation(
        postgres_database, monkeypatch, already_closed
    )
    assert await _postgres_advisory_lock_states(postgres_database) == []


async def _exercise_legacy_empty_fence_exit(database, monkeypatch):
    monkeypatch.setattr("src.agents.monitor.async_session", database.session)
    intent = _intent(_event(), "fill_received")
    result = _filled()
    trade = _trade("trace-1", protection="software")
    trade.status = "reconcile"
    trade.reconciliation_status = "entry_fence_mismatch"
    trade.opened_at = result.filled_at.astimezone(UTC).replace(tzinfo=None)
    # Deliberately no BrokerEntryFence: this is a pre-fence durable trade.
    await _seed(database, intent, trade)
    adapter = AlpacaAdapter()
    broker_quantity = 10.0
    entry_data = {
        "id": result.order_id,
        "symbol": "AAPL",
        "side": "buy",
        "status": "filled",
        "filled_qty": "10",
        "filled_avg_price": str(result.filled_price),
        "submitted_at": (result.filled_at - timedelta(seconds=1)).isoformat(),
        "filled_at": result.filled_at.isoformat(),
    }
    fills = [
        {
            "id": "legacy-entry-fill",
            "order_id": result.order_id,
            "symbol": "AAPL",
            "side": "buy",
            "qty": 10,
            "price": result.filled_price,
            "time": result.filled_at,
        }
    ]
    close_orders = []
    delete_calls = []
    states_at_close = []

    async def session(*_args, **_kwargs):
        return MarketSession.REGULAR

    async def positions():
        return [_position(quantity=broker_quantity)] if broker_quantity else []

    async def activities(_after):
        return list(fills)

    async def no_fees(_after):
        return []

    async def quote(_symbol):
        return Quote(
            symbol="AAPL",
            price=90,
            bid=90,
            ask=90.1,
            timestamp=datetime.now(UTC),
        )

    async def get(url, **_kwargs):
        if url.endswith("/v2/positions/AAPL"):
            if not broker_quantity:
                return _HttpResponse(404, {})
            return _HttpResponse(
                200,
                {
                    "qty": str(broker_quantity),
                    "avg_entry_price": str(result.filled_price),
                },
            )
        if url.endswith("/v2/orders"):
            return _HttpResponse(200, [entry_data, *close_orders])
        raise AssertionError(f"unexpected broker read: {url}")

    async def no_open_orders(_symbol):
        return []

    async def cancel(_symbol, **_kwargs):
        return True

    async def delete(_url, **_kwargs):
        nonlocal broker_quantity
        delete_calls.append("AAPL")
        async with database.session() as db:
            fence = await db.scalar(select(BrokerEntryFence))
            states_at_close.append(fence.state)
            # Legacy recovery must never manufacture ACTIVE ownership.
            assert fence.state == "legacy_close_pending"
        broker_quantity = 0
        filled_at = datetime.now(UTC)
        data = {
            "id": "legacy-monitor-close",
            "symbol": "AAPL",
            "side": "sell",
            "status": "filled",
            "filled_qty": "10",
            "filled_avg_price": "90",
            "submitted_at": filled_at.isoformat(),
            "filled_at": filled_at.isoformat(),
        }
        close_orders.append(data)
        fills.append(
            {
                "id": "legacy-monitor-close-fill",
                "order_id": "legacy-monitor-close",
                "symbol": "AAPL",
                "side": "sell",
                "qty": 10,
                "price": 90,
                "time": filled_at,
            }
        )
        return _HttpResponse(200, data)

    async def wait(_order_id, data):
        return data

    async def publish(_event):
        return None

    adapter.trading_session = session
    adapter.get_positions = positions
    adapter.get_fills = activities
    adapter.get_fee_activities = no_fees
    adapter.get_quote = quote
    adapter._open_symbol_orders = no_open_orders
    adapter._cancel_symbol_orders = cancel
    adapter._client.get = get
    adapter._client.delete = delete
    adapter._wait_for_fill = wait
    monitor = MonitorAgent(MarketRegistry(), EventBus())
    monkeypatch.setattr(monitor.registry, "get", lambda _market: adapter)
    monkeypatch.setattr(monitor, "_publish_close", publish)

    try:
        assert await monitor.run_check() == 1
        assert delete_calls == ["AAPL"]
        assert states_at_close == ["legacy_close_pending"]
        async with database.session() as db:
            persisted = await db.scalar(select(TradeRecord))
            fence = await db.scalar(select(BrokerEntryFence))
            assert persisted.status == "closed"
            assert persisted.reconciliation_status == "close_published"
            assert fence.state == "empty"
            assert fence.order_id is None
    finally:
        await adapter.close()


@pytest.mark.asyncio
async def test_legacy_open_trade_can_exit_from_empty_fence_without_adoption(
    database, monkeypatch
):
    await _exercise_legacy_empty_fence_exit(database, monkeypatch)


@pytest.mark.asyncio
async def test_postgres_legacy_open_trade_can_exit_from_empty_fence(
    postgres_database, monkeypatch
):
    await _exercise_legacy_empty_fence_exit(postgres_database, monkeypatch)
    assert await _postgres_advisory_lock_states(postgres_database) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_status", ["canceled", "expired"])
async def test_monitor_terminal_extended_close_uses_a_new_generation_next_pass(
    database, monkeypatch, terminal_status
):
    intent = _intent(_event(), "fill_received")
    result = _filled()
    trade = _trade("trace-1", protection="software")
    trade.opened_at = result.filled_at.astimezone(UTC).replace(tzinfo=None)
    trade.reconciliation_status = "reconciled"
    await _seed(database, intent, trade)
    adapter = AlpacaAdapter()
    await _establish_entry_fence(adapter, intent, result, database.session)
    broker_quantity = 10.0
    entry_data = {
        "id": result.order_id,
        "symbol": "AAPL",
        "side": "buy",
        "status": "filled",
        "filled_qty": "10",
        "filled_avg_price": str(result.filled_price),
        "submitted_at": (result.filled_at - timedelta(seconds=1)).isoformat(),
        "filled_at": result.filled_at.isoformat(),
    }
    entry_fill = {
        "id": "entry-fill",
        "order_id": result.order_id,
        "symbol": "AAPL",
        "side": "buy",
        "qty": 10,
        "price": result.filled_price,
        "time": result.filled_at,
    }
    close_orders = {}
    payloads = []
    reconcile_calls = 0

    async def session(*_args, **_kwargs):
        return MarketSession.AFTER_HOURS

    async def positions():
        return [_position(quantity=broker_quantity)] if broker_quantity else []

    async def quote(_symbol):
        return Quote(
            symbol="AAPL",
            price=90,
            bid=90,
            ask=90.1,
            timestamp=datetime.now(UTC),
        )

    async def latest_bid_ask(_symbol, _session):
        return 89.9, 90.1

    async def recovered(client_order_id):
        return close_orders.get(client_order_id)

    async def activities(_after):
        return [entry_fill]

    async def cancel(_symbol, **_kwargs):
        return True

    async def get(url, **_kwargs):
        if url.endswith("/v2/positions/AAPL"):
            if not broker_quantity:
                return _HttpResponse(404, {})
            return _HttpResponse(
                200,
                {
                    "qty": str(broker_quantity),
                    "avg_entry_price": str(result.filled_price),
                },
            )
        if url.endswith("/v2/orders"):
            return _HttpResponse(200, [entry_data, *close_orders.values()])
        raise AssertionError(f"unexpected broker read: {url}")

    async def post(_url, json):
        nonlocal broker_quantity
        payloads.append(dict(json))
        client_order_id = json["client_order_id"]
        order_id = f"extended-close-{len(payloads)}"
        if len(payloads) == 1:
            data = {
                "id": order_id,
                "client_order_id": client_order_id,
                "symbol": "AAPL",
                "side": "sell",
                "status": terminal_status,
                "filled_qty": "0",
                "filled_avg_price": None,
                "submitted_at": datetime.now(UTC).isoformat(),
                "filled_at": None,
            }
        else:
            broker_quantity = 0
            filled_at = datetime.now(UTC)
            data = {
                "id": order_id,
                "client_order_id": client_order_id,
                "symbol": "AAPL",
                "side": "sell",
                "status": "filled",
                "filled_qty": "10",
                "filled_avg_price": "90",
                "submitted_at": filled_at.isoformat(),
                "filled_at": filled_at.isoformat(),
            }
        close_orders[client_order_id] = data
        return _HttpResponse(201, data)

    async def wait(_order_id, data):
        return data

    async def accounting():
        nonlocal reconcile_calls
        reconcile_calls += 1
        return 0

    async def no_escalation():
        return None

    adapter.trading_session = session
    adapter.get_positions = positions
    adapter.get_quote = quote
    adapter._latest_bid_ask = latest_bid_ask
    adapter.get_order_by_client_order_id = recovered
    adapter.get_fills = activities
    adapter._cancel_symbol_orders = cancel
    adapter._client.get = get
    adapter._client.post = post
    adapter._wait_for_fill = wait
    monitor = MonitorAgent(MarketRegistry(), EventBus())
    monkeypatch.setattr(monitor.registry, "get", lambda _market: adapter)
    monkeypatch.setattr(monitor, "reconcile_open_trades", accounting)
    monkeypatch.setattr(monitor, "_escalate_protection_failures", no_escalation)

    try:
        assert await monitor.run_check() == 0
        assert len(payloads) == 1
        assert reconcile_calls == 1  # no quote-only terminal exit was requested
        first_client_id = payloads[0]["client_order_id"]
        async with database.session() as db:
            persisted = await db.scalar(select(TradeRecord))
            fence = await db.scalar(select(BrokerEntryFence))
            assert persisted.exit_attempt == 1
            assert persisted.exit_client_order_id is None
            assert persisted.reconciliation_status == "protection_exit_failed"
            assert not persisted.reconciliation_status.startswith("exit_requested:")
            assert fence.state == "active"
            assert fence.order_id == result.order_id

        assert await monitor.run_check() == 0
        assert len(payloads) == 2
        assert reconcile_calls == 3  # initial read plus the real second close
        second_client_id = payloads[1]["client_order_id"]
        assert second_client_id != first_client_id
        async with database.session() as db:
            persisted = await db.scalar(select(TradeRecord))
            fence = await db.scalar(select(BrokerEntryFence))
            assert persisted.exit_attempt == 2
            assert persisted.exit_client_order_id == second_client_id
            assert persisted.reconciliation_status.startswith("exit_requested:")
            assert fence.state == "empty"
            assert fence.order_id is None
    finally:
        await adapter.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("after_server", [False, True])
async def test_postgres_ambiguous_entry_lock_acquisition_invalidates_connection(
    postgres_database, monkeypatch, after_server
):
    adapter = AlpacaAdapter()
    original_execute = AsyncSession.execute
    original_invalidate = AsyncSession.invalidate
    armed = True
    server_completed = False
    target_sessions = []
    invalidated = []

    async def execute(session, statement, *args, **kwargs):
        nonlocal server_completed
        if armed and "pg_try_advisory_lock" in str(statement):
            target_sessions.append(session)
            if not after_server:
                raise asyncio.CancelledError
            await original_execute(session, statement, *args, **kwargs)
            server_completed = True
            # The server acquired the lock, but its client result is ambiguous.
            raise asyncio.CancelledError
        return await original_execute(session, statement, *args, **kwargs)

    async def invalidate(session):
        if session in target_sessions:
            invalidated.append(session)
        return await original_invalidate(session)

    monkeypatch.setattr(AsyncSession, "execute", execute)
    monkeypatch.setattr(AsyncSession, "invalidate", invalidate)

    try:
        with pytest.raises(asyncio.CancelledError):
            async with adapter._entry_coordinator.operation(
                "us_equity", "AAPL", session_factory=postgres_database.session
            ):
                pass
        armed = False
        assert len(target_sessions) == 1
        assert target_sessions[0] in invalidated
        assert server_completed is after_server
        assert await _postgres_advisory_lock_states(postgres_database) == []

        # Reuse the same engine to prove that no server lock or reentrant pooled
        # connection survived the ambiguous acquisition.
        async with adapter._entry_coordinator.operation(
            "us_equity", "AAPL", session_factory=postgres_database.session
        ):
            # The open transaction deliberately pins the lock-owning physical
            # connection until pg_advisory_unlock runs on that same connection.
            assert await _postgres_advisory_lock_states(postgres_database) == [
                "idle in transaction"
            ]
        assert await _postgres_advisory_lock_states(postgres_database) == []
    finally:
        await adapter.close()


async def _exercise_clean_rejection_restores_complete_owner(database):
    intent = _intent(_event(), "fill_received")
    old_result = _filled()
    owner = AlpacaAdapter()
    rejected = AlpacaAdapter()
    await _establish_entry_fence(owner, intent, old_result, database.session)
    order = OrderRequest(
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        direction=TradeDirection.LONG,
        quantity=10,
        client_order_id="ait-clean-rejection-complete-owner",
    )

    async def clean_rejection(_order):
        return OrderResult(
            order_id="order-cleanly-rejected",
            symbol="AAPL",
            status="rejected",
            client_order_id=order.client_order_id,
        )

    rejected._place_order_locked = clean_rejection

    async def open_stop(_url, **_kwargs):
        return _HttpResponse(
            200,
            [
                {
                    "id": "old-native-stop",
                    "symbol": "AAPL",
                    "side": "sell",
                    "type": "stop",
                    "status": "new",
                    "qty": "10",
                    "filled_qty": "0",
                    "stop_price": "95.00",
                    "time_in_force": "day",
                }
            ],
        )

    owner._client.get = open_stop
    try:
        result = await rejected.place_order(order, session_factory=database.session)
        assert result.status == "rejected"
        async with database.session() as db:
            fence = await db.scalar(select(BrokerEntryFence))
            assert fence.state == "active"
            assert fence.order_id == old_result.order_id
            assert fence.direction == "LONG"
            assert fence.filled_quantity == old_result.filled_qty
            assert fence.filled_price == old_result.filled_price
            assert fence.filled_at == old_result.filled_at.astimezone(UTC).replace(
                tzinfo=None
            )

        assert await owner.restore_protective_stop(
            "AAPL",
            TradeDirection.LONG,
            10,
            95,
            expected_entry_order_id=old_result.order_id,
            session_factory=database.session,
        )
    finally:
        await owner.close()
        await rejected.close()


@pytest.mark.asyncio
async def test_clean_rejection_restores_complete_previous_owner(database):
    await _exercise_clean_rejection_restores_complete_owner(database)


@pytest.mark.asyncio
async def test_postgres_clean_rejection_restores_complete_previous_owner(
    postgres_database,
):
    await _exercise_clean_rejection_restores_complete_owner(postgres_database)
    assert await _postgres_advisory_lock_states(postgres_database) == []


async def _exercise_recovered_close_prefailure(database, failure_kind):
    intent = _intent(_event(), "fill_received")
    old_result = _filled()
    adapter = AlpacaAdapter()
    replacement = AlpacaAdapter()
    await _establish_entry_fence(adapter, intent, old_result, database.session)

    async def session(*_args, **_kwargs):
        return (
            MarketSession.CLOSED
            if failure_kind == "closed_market"
            else MarketSession.REGULAR
        )

    async def position_read_failure(_url, **_kwargs):
        raise BrokerDataUnavailable("disposable position-read failure")

    adapter.trading_session = session
    if failure_kind == "position_read_error":
        adapter._client.get = position_read_failure
    close_arguments = {
        "expected_direction": TradeDirection.LONG,
        "expected_quantity": 10,
        "expected_entry_order_id": old_result.order_id,
        "expected_entry_opened_at": old_result.filled_at,
        "allow_legacy_empty": True,
        "session_factory": database.session,
    }
    replacement_order = OrderRequest(
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        direction=TradeDirection.LONG,
        quantity=10,
        client_order_id=f"ait-after-recovered-close-{failure_kind}",
    )
    new_result = OrderResult(
        order_id=f"order-after-recovered-close-{failure_kind}",
        symbol="AAPL",
        status="filled",
        filled_price=100.25,
        filled_qty=10,
        filled_at=old_result.filled_at + timedelta(minutes=2),
        client_order_id=replacement_order.client_order_id,
    )

    async def replacement_fill(_order):
        return new_result

    replacement._place_order_locked = replacement_fill
    try:
        # A brand-new attempt that provably never submitted may return ACTIVE.
        first = await adapter.close_position("AAPL", **close_arguments)
        assert first.status == "failed"
        async with database.session() as db:
            fence = await db.scalar(select(BrokerEntryFence))
            assert fence.state == "active"

        # Simulate a crash after an earlier close became ambiguous. This retry's
        # local failure cannot resolve that earlier request or reopen entries.
        async with adapter._entry_coordinator.operation(
            "us_equity", "AAPL", session_factory=database.session
        ) as operation:
            assert await operation.begin_close(old_result.order_id)
        retry = await adapter.close_position("AAPL", **close_arguments)
        assert retry.status == "failed"
        async with database.session() as db:
            fence = await db.scalar(select(BrokerEntryFence))
            assert fence.state == "close_pending"
            assert fence.order_id == old_result.order_id

        blocked = await replacement.place_order(
            replacement_order, session_factory=database.session
        )
        assert blocked.status == "rejected"

        async def flat(_url, **_kwargs):
            return _HttpResponse(404, {})

        adapter._client.get = flat
        assert await adapter.confirm_owned_flat_close(
            "AAPL", old_result.order_id, session_factory=database.session
        )
        placed = await replacement.place_order(
            replacement_order, session_factory=database.session
        )
        assert placed.status == "filled"
        async with database.session() as db:
            fence = await db.scalar(select(BrokerEntryFence))
            assert fence.state == "active"
            assert fence.order_id == new_result.order_id
    finally:
        await adapter.close()
        await replacement.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_kind", ["closed_market", "position_read_error"])
async def test_recovered_close_prefailure_never_restores_active(
    database, failure_kind
):
    await _exercise_recovered_close_prefailure(database, failure_kind)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_kind", ["closed_market", "position_read_error"])
async def test_postgres_recovered_close_prefailure_never_restores_active(
    postgres_database, failure_kind
):
    await _exercise_recovered_close_prefailure(postgres_database, failure_kind)
    assert await _postgres_advisory_lock_states(postgres_database) == []


async def _exercise_protection_cancellation_recovery(database, mutation_kind):
    intent = _intent(_event(), "fill_received")
    old_result = _filled()
    owner = AlpacaAdapter()
    restarted = AlpacaAdapter()
    replacement = AlpacaAdapter()
    await _establish_entry_fence(owner, intent, old_result, database.session)
    started = asyncio.Event()
    interrupted = asyncio.Event()
    submitted = {}
    late_mutations = []
    stop = (
        {
            "id": "old-stop",
            "client_order_id": "old-stop-client",
            "symbol": "AAPL",
            "side": "sell",
            "type": "stop",
            "status": "new",
            "qty": "10",
            "filled_qty": "0",
            "stop_price": "90.00",
            "time_in_force": "day",
        }
        if mutation_kind == "patch"
        else None
    )

    def apply_late_mutation():
        nonlocal stop
        if mutation_kind == "patch":
            stop.update(
                qty=submitted["qty"],
                stop_price=submitted["stop_price"],
            )
        else:
            stop = {
                "id": "late-created-stop",
                "client_order_id": submitted["client_order_id"],
                "symbol": "AAPL",
                "side": "sell",
                "type": "stop",
                "status": "new",
                "qty": submitted["qty"],
                "filled_qty": "0",
                "stop_price": submitted["stop_price"],
                "time_in_force": submitted["time_in_force"],
            }
        late_mutations.append("old-stop-applied")

    async def get(url, **_kwargs):
        if url.endswith("/v2/orders:by_client_order_id"):
            if stop is not None and mutation_kind == "post":
                return _HttpResponse(200, stop)
            return _HttpResponse(404, {})
        if url.endswith("/v2/orders/old-stop"):
            return _HttpResponse(200, stop)
        if url.endswith("/v2/orders"):
            return _HttpResponse(200, [stop] if stop is not None else [])
        raise AssertionError(f"unexpected protection recovery read: {url}")

    async def patch(_url, json):
        submitted.update(json)
        started.set()
        await interrupted.wait()
        raise AssertionError("the canceled client request must not return a response")

    async def post(_url, json):
        submitted.update(json)
        started.set()
        await interrupted.wait()
        raise AssertionError("the canceled client request must not return a response")

    owner._client.get = get
    owner._client.patch = patch
    owner._client.post = post
    restarted._client.get = get
    replacement_order = OrderRequest(
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        direction=TradeDirection.LONG,
        quantity=10,
        client_order_id=f"ait-after-protection-cancel-{mutation_kind}",
    )
    new_result = OrderResult(
        order_id=f"order-after-protection-cancel-{mutation_kind}",
        symbol="AAPL",
        status="filled",
        filled_price=100.25,
        filled_qty=10,
        filled_at=old_result.filled_at + timedelta(minutes=2),
        client_order_id=replacement_order.client_order_id,
    )

    async def replacement_fill(_order):
        return new_result

    replacement._place_order_locked = replacement_fill
    restore_task = asyncio.create_task(
        owner.restore_protective_stop(
            "AAPL",
            TradeDirection.LONG,
            10,
            95,
            expected_entry_order_id=old_result.order_id,
            session_factory=database.session,
        )
    )
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        restore_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await restore_task
        async with database.session() as db:
            fence = await db.scalar(select(BrokerEntryFence))
            assert fence.state == "protection_pending"
            assert fence.order_id == old_result.order_id
            assert fence.protection_attempt == 1
            if mutation_kind == "patch":
                assert fence.protection_order_id == "old-stop"
            else:
                assert fence.protection_client_order_id == submitted["client_order_id"]

        # An unchanged order/404 does not prove the interrupted request died.
        assert await restarted.restore_protective_stop(
            "AAPL",
            TradeDirection.LONG,
            10,
            95,
            expected_entry_order_id=old_result.order_id,
            session_factory=database.session,
        ) is False
        blocked = await replacement.place_order(
            replacement_order, session_factory=database.session
        )
        assert blocked.status == "rejected"

        # The broker applies the old request only after the client cancellation
        # and replacement rejection. It still cannot leapfrog the durable fence.
        apply_late_mutation()
        assert late_mutations == ["old-stop-applied"]
        async with database.session() as db:
            fence = await db.scalar(select(BrokerEntryFence))
            assert fence.state == "protection_pending"

        assert await restarted.restore_protective_stop(
            "AAPL",
            TradeDirection.LONG,
            10,
            95,
            expected_entry_order_id=old_result.order_id,
            session_factory=database.session,
        )
        placed = await replacement.place_order(
            replacement_order, session_factory=database.session
        )
        assert placed.status == "filled"
        assert late_mutations == ["old-stop-applied"]
        async with database.session() as db:
            fence = await db.scalar(select(BrokerEntryFence))
            assert fence.state == "active"
            assert fence.order_id == new_result.order_id
            assert fence.protection_request is None
    finally:
        interrupted.set()
        if not restore_task.done():
            restore_task.cancel()
            await restore_task
        await owner.close()
        await restarted.close()
        await replacement.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation_kind", ["patch", "post"])
async def test_protection_cancellation_blocks_replacement_until_exact_recovery(
    database, mutation_kind
):
    await _exercise_protection_cancellation_recovery(database, mutation_kind)


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation_kind", ["patch", "post"])
async def test_postgres_protection_cancellation_blocks_replacement_until_recovery(
    postgres_database, mutation_kind
):
    await _exercise_protection_cancellation_recovery(
        postgres_database, mutation_kind
    )
    assert await _postgres_advisory_lock_states(postgres_database) == []


@pytest.mark.asyncio
async def test_alpaca_stop_patch_accepts_exact_replacement_order(database):
    intent = _intent(_event(), "fill_received")
    old_result = _filled()
    adapter = AlpacaAdapter()
    await _establish_entry_fence(adapter, intent, old_result, database.session)
    old_stop = {
        "id": "old-stop",
        "client_order_id": "old-stop-client",
        "symbol": "AAPL",
        "side": "sell",
        "type": "stop",
        "status": "new",
        "qty": "10",
        "filled_qty": "0",
        "stop_price": "90.00",
        "time_in_force": "day",
    }
    replacement = {
        **old_stop,
        "id": "replacement-stop",
        "client_order_id": "replacement-stop-client",
        "replaces": "old-stop",
        "stop_price": "95.0",
    }

    async def get(url, **_kwargs):
        if url.endswith("/v2/orders"):
            return _HttpResponse(200, [old_stop])
        raise AssertionError(f"unexpected stop read: {url}")

    async def patch(url, json):
        assert url.endswith("/v2/orders/old-stop")
        assert json == {"qty": "10", "stop_price": "95.0"}
        return _HttpResponse(200, replacement)

    adapter._client.get = get
    adapter._client.patch = patch
    try:
        assert await adapter.reconcile_protective_stop(
            "AAPL",
            TradeDirection.LONG,
            10,
            95,
            expected_entry_order_id=old_result.order_id,
            session_factory=database.session,
        )
        async with database.session() as db:
            fence = await db.scalar(select(BrokerEntryFence))
            assert fence.state == "active"
            assert fence.protection_order_id is None
            assert fence.protection_request is None
    finally:
        await adapter.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("defect", [None, "lineage", "quantity"])
async def test_alpaca_pending_stop_recovers_only_exact_replacement(database, defect):
    intent = _intent(_event(), "fill_received")
    old_result = _filled()
    adapter = AlpacaAdapter()
    await _establish_entry_fence(adapter, intent, old_result, database.session)
    async with adapter._entry_coordinator.operation(
        "us_equity", "AAPL", session_factory=database.session
    ) as operation:
        pending = await operation.begin_protection(
            old_result.order_id,
            "LONG",
            {
                "payload": {"qty": "10", "stop_price": "95.0"},
                "expected": {
                    "symbol": "AAPL",
                    "side": "sell",
                    "type": "stop",
                    "qty": "10",
                    "stop_price": "95.0",
                    "limit_price": None,
                    "time_in_force": "day",
                },
            },
            broker_order_id="old-stop",
        )
        assert pending is not None
    old_stop = {
        "id": "old-stop",
        "status": "replaced",
        "replaced_by": "replacement-stop",
    }
    replacement = {
        "id": "replacement-stop",
        "replaces": "unrelated-stop" if defect == "lineage" else "old-stop",
        "symbol": "AAPL",
        "side": "sell",
        "type": "stop",
        "status": "new",
        "qty": "11" if defect == "quantity" else "10",
        "filled_qty": "0",
        "stop_price": "95.0",
        "time_in_force": "day",
    }

    async def get(url, **_kwargs):
        if url.endswith("/v2/orders/old-stop"):
            return _HttpResponse(200, old_stop)
        if url.endswith("/v2/orders/replacement-stop"):
            return _HttpResponse(200, replacement)
        raise AssertionError(f"unexpected replacement recovery read: {url}")

    async def forbidden_mutation(*_args, **_kwargs):
        raise AssertionError("replacement recovery must not mutate broker orders")

    adapter._client.get = get
    adapter._client.patch = forbidden_mutation
    adapter._client.post = forbidden_mutation
    try:
        # Entry recovery recognizes the committed owner but must not clear the
        # pending protection mutation before exact broker reconciliation.
        order = OrderRequest.model_validate(intent.request["order"])
        assert await adapter.recover_owned_entry(
            order, old_result, session_factory=database.session
        )
        async with database.session() as db:
            fence = await db.scalar(select(BrokerEntryFence))
            assert fence.state == "protection_pending"
            assert fence.protection_order_id == "old-stop"

        recovered = await adapter.restore_protective_stop(
            "AAPL",
            TradeDirection.LONG,
            10,
            95,
            expected_entry_order_id=old_result.order_id,
            session_factory=database.session,
        )
        assert recovered is (defect is None)
        async with database.session() as db:
            fence = await db.scalar(select(BrokerEntryFence))
            assert fence.state == ("protection_pending" if defect else "active")
            assert (fence.protection_request is None) is (defect is None)
    finally:
        await adapter.close()


@pytest.mark.asyncio
async def test_execute_recovers_replaced_pending_protection_without_resubmission(
    database, monkeypatch
):
    intent = _intent(_event(), "uncertain")
    result = _filled(price=100)
    await _seed(database, intent, _reservation())
    adapter = AlpacaAdapter()
    await _establish_entry_fence(adapter, intent, result, database.session)
    async with adapter._entry_coordinator.operation(
        "us_equity", "AAPL", session_factory=database.session
    ) as operation:
        pending = await operation.begin_protection(
            result.order_id,
            "LONG",
            {
                "payload": {"qty": "10", "stop_price": "95.0"},
                "expected": {
                    "symbol": "AAPL",
                    "side": "sell",
                    "type": "stop",
                    "qty": "10",
                    "stop_price": "95.0",
                    "limit_price": None,
                    "time_in_force": "day",
                },
            },
            broker_order_id="old-stop",
        )
        assert pending is not None

    entry_row = {
        "id": result.order_id,
        "client_order_id": intent.client_order_id,
        "symbol": "AAPL",
        "side": "buy",
        "type": "limit",
        "status": "filled",
        "qty": "10",
        "filled_qty": "10",
        "filled_avg_price": str(result.filled_price),
        "filled_at": result.filled_at.isoformat(),
    }
    old_stop = {
        "id": "old-stop",
        "status": "replaced",
        "replaced_by": "replacement-stop",
    }
    replacement = {
        "id": "replacement-stop",
        "replaces": "old-stop",
        "symbol": "AAPL",
        "side": "sell",
        "type": "stop",
        "status": "new",
        "qty": "10",
        "filled_qty": "0",
        "stop_price": "95.0",
        "time_in_force": "day",
    }

    async def recovered_entry(_client_order_id):
        return entry_row

    async def get(url, **_kwargs):
        if url.endswith("/v2/orders/old-stop"):
            return _HttpResponse(200, old_stop)
        if url.endswith("/v2/orders/replacement-stop"):
            return _HttpResponse(200, replacement)
        raise AssertionError(f"unexpected execution recovery read: {url}")

    async def positions():
        return [_position(quantity=10)]

    async def forbidden_mutation(*_args, **_kwargs):
        raise AssertionError("exact recovery must not submit or replace any order")

    monkeypatch.setattr(adapter, "get_order_by_client_order_id", recovered_entry)
    monkeypatch.setattr(adapter, "get_positions", positions)
    monkeypatch.setattr(adapter._client, "get", get)
    monkeypatch.setattr(adapter._client, "patch", forbidden_mutation)
    monkeypatch.setattr(adapter._client, "post", forbidden_mutation)
    agent = _agent(adapter, monkeypatch)
    try:
        assert await agent.recover() == 1
        async with database.session() as db:
            trade = await db.scalar(select(TradeRecord))
            stored_intent = await db.scalar(select(ExecutionIntent))
            fence = await db.scalar(select(BrokerEntryFence))
            incidents = list((await db.execute(select(RecoveryIncident))).scalars().all())
            assert trade.status == "open"
            assert trade.protection == "broker_stop"
            assert stored_intent.status == "open"
            assert fence.state == "active"
            assert fence.protection_request is None
            assert incidents == []
    finally:
        await adapter.close()


async def _exercise_terminal_pending_protection(database, terminal_status):
    intent = _intent(_event(), "fill_received")
    old_result = _filled()
    adapter = AlpacaAdapter()
    await _establish_entry_fence(adapter, intent, old_result, database.session)
    async with adapter._entry_coordinator.operation(
        "us_equity", "AAPL", session_factory=database.session
    ) as operation:
        pending = await operation.begin_protection(
            old_result.order_id,
            "LONG",
            {
                "payload": {"qty": "10", "stop_price": "95.0"},
                "expected": {
                    "symbol": "AAPL",
                    "side": "sell",
                    "type": "stop",
                    "qty": "10",
                    "stop_price": "95.0",
                    "time_in_force": "day",
                },
            },
            broker_order_id="old-stop",
        )
        assert pending is not None
    terminal_row = {
        "id": "old-stop",
        "symbol": "AAPL",
        "side": "sell",
        "type": "stop",
        "status": terminal_status,
        "qty": "10",
        "filled_qty": "10" if terminal_status == "filled" else "0",
        "filled_avg_price": "95" if terminal_status == "filled" else None,
        "stop_price": "95.0",
        "time_in_force": "day",
    }

    async def get(url, **_kwargs):
        if url.endswith("/v2/orders/old-stop"):
            return _HttpResponse(200, terminal_row)
        if url.endswith("/v2/positions/AAPL"):
            return _HttpResponse(404, {})
        raise AssertionError(f"unexpected terminal protection read: {url}")

    async def forbidden_mutation(*_args, **_kwargs):
        raise AssertionError("terminal recovery must not submit another stop")

    adapter._client.get = get
    adapter._client.post = forbidden_mutation
    adapter._client.patch = forbidden_mutation
    try:
        assert await adapter.restore_protective_stop(
            "AAPL",
            TradeDirection.LONG,
            10,
            95,
            expected_entry_order_id=old_result.order_id,
            session_factory=database.session,
        ) is False
        async with database.session() as db:
            fence = await db.scalar(select(BrokerEntryFence))
            assert fence.state == "active"
            assert fence.order_id == old_result.order_id
            assert fence.protection_request is None
        if terminal_status == "filled":
            assert await adapter.confirm_owned_flat_close(
                "AAPL", old_result.order_id, session_factory=database.session
            )
            async with database.session() as db:
                fence = await db.scalar(select(BrokerEntryFence))
                assert fence.state == "empty"
                assert fence.order_id is None
    finally:
        await adapter.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_status", ["canceled", "filled"])
async def test_terminal_pending_protection_separates_mutation_and_trade_recovery(
    database, terminal_status
):
    await _exercise_terminal_pending_protection(database, terminal_status)


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_status", ["canceled", "filled"])
async def test_postgres_terminal_pending_protection_separates_trade_recovery(
    postgres_database, terminal_status
):
    await _exercise_terminal_pending_protection(postgres_database, terminal_status)
    assert await _postgres_advisory_lock_states(postgres_database) == []


async def _exercise_monitor_flat_with_pending_protection(database, monkeypatch):
    intent = _intent(_event(), "fill_received")
    old_result = _filled()
    owner = AlpacaAdapter()
    restarted = AlpacaAdapter()
    replacement = AlpacaAdapter()
    await _establish_entry_fence(owner, intent, old_result, database.session)
    trade = _trade("trace-1")
    trade.opened_at = old_result.filled_at.astimezone(UTC).replace(tzinfo=None)
    trade.entry_price = old_result.filled_price
    await _seed(database, trade)

    started = asyncio.Event()
    interrupted = asyncio.Event()
    submitted = {}
    stop = None
    locked_flat_reads = 0

    async def get(url, **kwargs):
        nonlocal locked_flat_reads
        if url.endswith("/v2/orders:by_client_order_id"):
            requested = (kwargs.get("params") or {}).get("client_order_id")
            if (
                stop is not None
                and requested == stop["client_order_id"]
            ):
                return _HttpResponse(200, stop)
            return _HttpResponse(404, {})
        if url.endswith("/v2/orders"):
            return _HttpResponse(200, [stop] if stop is not None else [])
        if url.endswith("/v2/positions/AAPL"):
            locked_flat_reads += 1
            return _HttpResponse(404, {})
        raise AssertionError(f"unexpected Monitor protection read: {url}")

    async def post(_url, json):
        submitted.update(json)
        started.set()
        await interrupted.wait()
        raise AssertionError("the canceled client request must not return a response")

    owner._client.get = get
    owner._client.post = post
    restarted._client.get = get

    async def positions():
        return []

    async def fills(_after):
        return [
            {
                "id": "owned-entry-fill",
                "order_id": old_result.order_id,
                "symbol": "AAPL",
                "side": "buy",
                "qty": 10,
                "price": old_result.filled_price,
                "time": old_result.filled_at,
            },
            {
                "id": "external-close-fill",
                "order_id": "external-close",
                "symbol": "AAPL",
                "side": "sell",
                "qty": 10,
                "price": 101.0,
                "time": old_result.filled_at + timedelta(minutes=1),
            },
        ]

    async def fees(_after):
        return []

    restarted.get_positions = positions
    restarted.get_fills = fills
    restarted.get_fee_activities = fees

    replacement_order = OrderRequest(
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        direction=TradeDirection.LONG,
        quantity=10,
        client_order_id="ait-after-monitor-flat-protection-pending",
    )
    new_result = OrderResult(
        order_id="order-after-monitor-flat-protection-pending",
        symbol="AAPL",
        status="filled",
        filled_price=100.25,
        filled_qty=10,
        filled_at=old_result.filled_at + timedelta(minutes=2),
        client_order_id=replacement_order.client_order_id,
    )

    async def replacement_fill(_order):
        return new_result

    replacement._place_order_locked = replacement_fill
    restore_task = asyncio.create_task(
        owner.restore_protective_stop(
            "AAPL",
            TradeDirection.LONG,
            10,
            95,
            expected_entry_order_id=old_result.order_id,
            session_factory=database.session,
        )
    )
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        restore_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await restore_task

        # The restarted exact-ID lookup is still a 404. A closed accounting cycle
        # and broker-flat snapshot must not turn that ambiguity into ownership loss.
        assert await restarted.restore_protective_stop(
            "AAPL",
            TradeDirection.LONG,
            10,
            95,
            expected_entry_order_id=old_result.order_id,
            session_factory=database.session,
        ) is False
        agent = MonitorAgent(MarketRegistry(), EventBus())
        monkeypatch.setattr(agent.registry, "get", lambda _market: restarted)
        published = []

        async def capture(event):
            published.append(event)

        monkeypatch.setattr(agent, "_publish_close", capture)
        assert await agent.reconcile_open_trades() == 0
        async with database.session() as db:
            persisted = await db.scalar(select(TradeRecord))
            fence = await db.scalar(select(BrokerEntryFence))
            assert persisted.status == "reconcile"
            assert persisted.reconciliation_status == "close_flat_confirmation_failed"
            assert fence.state == "protection_pending"
            assert fence.order_id == old_result.order_id
            assert fence.protection_request is not None
        assert published == []
        assert locked_flat_reads == 0
        blocked = await replacement.place_order(
            replacement_order, session_factory=database.session
        )
        assert blocked.status == "rejected"

        # The old POST reaches the broker only after Monitor's flat reconciliation.
        # Its arrival still does not resolve the durable fence by itself.
        stop = {
            "id": "late-monitor-stop",
            "client_order_id": submitted["client_order_id"],
            "symbol": "AAPL",
            "side": "sell",
            "type": "stop",
            "status": "new",
            "qty": submitted["qty"],
            "filled_qty": "0",
            "stop_price": submitted["stop_price"],
            "time_in_force": submitted["time_in_force"],
        }
        async with database.session() as db:
            fence = await db.scalar(select(BrokerEntryFence))
            assert fence.state == "protection_pending"
        blocked_after_late_post = await replacement.place_order(
            replacement_order, session_factory=database.session
        )
        assert blocked_after_late_post.status == "rejected"

        # Exact identity and values resolve the mutation, not the closed trade.
        assert await restarted.restore_protective_stop(
            "AAPL",
            TradeDirection.LONG,
            10,
            95,
            expected_entry_order_id=old_result.order_id,
            session_factory=database.session,
        )
        async with database.session() as db:
            fence = await db.scalar(select(BrokerEntryFence))
            assert fence.state == "active"
            assert fence.order_id == old_result.order_id

        # Model the broker canceling the now-orphaned native stop while flat. Only
        # after exact mutation recovery may Monitor close the ledger/fence cycle.
        stop["status"] = "canceled"
        assert await agent.reconcile_open_trades() == 1
        assert locked_flat_reads == 1
        assert len(published) == 1
        async with database.session() as db:
            persisted = await db.scalar(select(TradeRecord))
            fence = await db.scalar(select(BrokerEntryFence))
            assert persisted.status == "closed"
            assert persisted.reconciliation_status == "close_published"
            assert fence.state == "empty"
            assert fence.order_id is None
        placed = await replacement.place_order(
            replacement_order, session_factory=database.session
        )
        assert placed.status == "filled"
    finally:
        interrupted.set()
        if not restore_task.done():
            restore_task.cancel()
            await restore_task
        await owner.close()
        await restarted.close()
        await replacement.close()


@pytest.mark.asyncio
async def test_monitor_flat_reconciliation_preserves_pending_protection(
    database, monkeypatch
):
    await _exercise_monitor_flat_with_pending_protection(database, monkeypatch)


@pytest.mark.asyncio
async def test_postgres_monitor_flat_reconciliation_preserves_pending_protection(
    postgres_database, monkeypatch
):
    await _exercise_monitor_flat_with_pending_protection(postgres_database, monkeypatch)
    assert await _postgres_advisory_lock_states(postgres_database) == []
