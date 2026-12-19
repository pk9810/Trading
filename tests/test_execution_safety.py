import asyncio
import json
import os
import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
import pytest_asyncio
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from src.agents.execute import ExecuteAgent
from src.agents.monitor import MonitorAgent
from src.agents.safety import refresh_entry_halt_state, trade_date
from src.bus.events import EventBus
from src.markets.alpaca.adapter import AlpacaAdapter
from src.markets.alpaca.sessions import MarketSession
from src.markets.registry import MarketRegistry
from src.models.db import (
    AgentMemo,
    Base,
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
        monkeypatch.setattr("src.agents.execute.async_session", factory)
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

    async def session():
        return MarketSession.REGULAR

    async def positions():
        return [_position(quantity=broker_quantity)] if broker_quantity else []

    async def activities(_after):
        return list(fills)

    async def no_orders(_symbol):
        return []

    async def get(_url, **_kwargs):
        return _HttpResponse(200, {"qty": str(broker_quantity)})

    async def delete(_url, **_kwargs):
        nonlocal broker_quantity
        close_requests.append(broker_quantity)
        closed_quantity = 4 if len(close_requests) == 1 else broker_quantity
        broker_quantity -= closed_quantity
        order_id = f"regular-close-{len(close_requests)}"
        fills.append(
            {
                "id": f"{order_id}-fill",
                "order_id": order_id,
                "symbol": "AAPL",
                "side": "sell",
                "qty": closed_quantity,
                "price": 100,
                "time": datetime.now(UTC),
            }
        )
        return _HttpResponse(
            200,
            {
                "id": order_id,
                # Alpaca can report filled for the close order even when the
                # original position still has a residual quantity.
                "status": "filled",
                "filled_qty": str(closed_quantity),
                "filled_avg_price": "100",
            },
        )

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
        "status": "filled",
        "filled_qty": "10",
        "filled_avg_price": str(result.filled_price),
        "filled_at": result.filled_at.isoformat(),
    }
    close_orders = {
        rejected_client_id: {
            "id": "rejected-cleanup-0001",
            "client_order_id": rejected_client_id,
            "status": "rejected",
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

    async def get(_url, **_kwargs):
        return _HttpResponse(200, {"qty": str(broker_quantity)})

    async def post(_url, json):
        payloads.append(dict(json))
        client_order_id = json["client_order_id"]
        assert client_order_id == next_client_id
        data = {
            "id": "accepted-cleanup-0002",
            "client_order_id": client_order_id,
            "status": "filled",
            "filled_qty": json["qty"],
            "filled_avg_price": json["limit_price"],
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
        "status": "filled",
        "filled_qty": "10",
        "filled_avg_price": str(result.filled_price),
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

    async def get(_url, **_kwargs):
        return _HttpResponse(200, {"qty": str(broker_quantity)})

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
            "status": "filled",
            "filled_qty": str(quantity),
            "filled_avg_price": json["limit_price"],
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
        "status": "filled",
        "filled_qty": "10",
        "filled_avg_price": str(result.filled_price),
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
