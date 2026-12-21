from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.accounting import reconstruct
from src.agents.learn import LearnAgent
from src.agents.monitor import MonitorAgent
from src.bus.events import EventBus
from src.learning.adaptive import AdaptiveRules
from src.markets.alpaca.adapter import AlpacaAdapter
from src.markets.alpaca.sessions import MarketSession
from src.markets.registry import MarketRegistry
from src.models.db import (
    AdaptiveState,
    Base,
    CloseEventReceipt,
    RuleProposal,
    TradeJournal,
    TradeRecord,
)
from src.models.schemas import MarketType, Position, Quote, TradeDirection


class _Result:
    def __init__(self, trade):
        self.trade = trade

    def scalars(self):
        return self

    def all(self):
        return [self.trade]


class _Session:
    def __init__(self, trade):
        self.trade = trade
        self.commits = 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    async def execute(self, _query):
        return _Result(self.trade)

    async def scalar(self, _query):
        return None

    async def commit(self):
        self.commits += 1


class _Broker:
    def __init__(self):
        self.residual_open = True
        self.stop_checks = []

    async def restore_protective_stop(self, symbol, direction, quantity, stop_price):
        self.stop_checks.append((symbol, direction, quantity, stop_price))
        return True

    async def get_positions(self):
        if not self.residual_open:
            return []
        return [
            Position(
                symbol="AAPL",
                market=MarketType.US_EQUITY,
                direction=TradeDirection.LONG,
                quantity=6,
                entry_price=100,
                current_price=107,
            )
        ]

    async def get_fills(self, _after):
        rows = [
            ("entry", "buy", 10, 100, "2026-08-17T15:00:00Z", "order-1"),
            ("partial-exit", "sell", 4, 110, "2026-08-17T15:01:00Z", "stop-1"),
        ]
        if not self.residual_open:
            rows.append(
                ("residual-exit", "sell", 6, 105, "2026-08-17T15:02:00Z", "stop-2")
            )
        return [
            {
                "id": activity_id,
                "order_id": order_id,
                "symbol": "AAPL",
                "side": side,
                "qty": qty,
                "price": price,
                "time": datetime.fromisoformat(timestamp),
            }
            for activity_id, side, qty, price, timestamp, order_id in rows
        ]

    async def get_fee_activities(self, _after):
        rows = [
            {
                "activity_type": "FEE",
                "id": "entry-fee",
                "amount": "1",
                "fill_id": "entry",
                "timestamp": "2026-08-17T15:00:00Z",
            },
            {
                "activity_type": "FEE",
                "id": "partial-fee",
                "amount": "0.20",
                "fill_id": "partial-exit",
                "timestamp": "2026-08-17T15:01:00Z",
            },
        ]
        if not self.residual_open:
            rows.append(
                {
                    "activity_type": "FEE",
                    "id": "residual-fee",
                    "amount": "0.30",
                    "fill_id": "residual-exit",
                    "timestamp": "2026-08-17T15:02:00Z",
                }
            )
        return rows


def _open_trade():
    return TradeRecord(
        trace_id="trace-1",
        symbol="AAPL",
        market="us_equity",
        direction="LONG",
        entry_price=100,
        stop_loss=95,
        target_price=110,
        quantity=10,
        initial_quantity=10,
        status="open",
        opened_at=datetime(2026, 8, 17, 15, 0),
        broker_order_id="order-1",
        protection="broker_stop",
        realized_pnl=0,
        fees=0,
    )


@pytest.mark.asyncio
async def test_partial_exit_then_external_residual_close_reconciles_actual_fills(monkeypatch):
    trade = _open_trade()
    session = _Session(trade)
    monkeypatch.setattr("src.agents.monitor.async_session", lambda: session)
    broker = _Broker()
    agent = MonitorAgent(MarketRegistry(), EventBus())
    monkeypatch.setattr(agent.registry, "get", lambda _market: broker)
    closed_events = []

    async def capture(event):
        closed_events.append(event)

    monkeypatch.setattr(agent, "_publish_close", capture)

    assert await agent.reconcile_open_trades() == 0
    assert trade.status == "open"
    assert trade.quantity == 6
    assert trade.initial_quantity == 10
    assert trade.realized_pnl == pytest.approx(39.40)
    assert trade.fees == pytest.approx(0.60)
    assert trade.last_fill_id == "partial-exit"
    assert trade.reconciliation_status == "partial_exit_reconciled"
    assert broker.stop_checks == [("AAPL", TradeDirection.LONG, 6.0, 95)]
    assert closed_events == []

    broker.residual_open = False
    assert await agent.reconcile_open_trades() == 1
    assert trade.status == "closed"
    assert trade.quantity == 0
    assert trade.exit_price == 107
    assert trade.realized_pnl == pytest.approx(68.50)
    assert trade.fees == pytest.approx(1.50)
    assert trade.closed_at == datetime(2026, 8, 17, 15, 2)
    assert trade.last_fill_id == "residual-exit"
    assert closed_events[0]["realized_pnl"] == pytest.approx(68.50)
    assert closed_events[0]["remaining_quantity"] == 0


@pytest.mark.asyncio
async def test_open_ledger_refreshes_a_stale_missing_position_snapshot(monkeypatch):
    trade = _open_trade()
    session = _Session(trade)
    monkeypatch.setattr("src.agents.monitor.async_session", lambda: session)
    broker = _Broker()
    position_reads = 0

    async def positions():
        nonlocal position_reads
        position_reads += 1
        if position_reads == 1:
            return []
        return await _Broker.get_positions(broker)

    broker.get_positions = positions
    agent = MonitorAgent(MarketRegistry(), EventBus())
    monkeypatch.setattr(agent.registry, "get", lambda _market: broker)

    assert await agent.reconcile_open_trades() == 0
    assert position_reads == 2
    assert trade.status == "open"
    assert trade.reconciliation_status == "partial_exit_reconciled"
    assert trade.protection_failed_at is None


@pytest.mark.asyncio
async def test_failed_stop_restoration_stays_visibly_in_reconcile(monkeypatch):
    trade = _open_trade()
    session = _Session(trade)
    monkeypatch.setattr("src.agents.monitor.async_session", lambda: session)
    broker = _Broker()

    async def failed_restore(*_args):
        return False

    broker.restore_protective_stop = failed_restore
    agent = MonitorAgent(MarketRegistry(), EventBus())
    monkeypatch.setattr(agent.registry, "get", lambda _market: broker)

    assert await agent.reconcile_open_trades() == 0
    assert trade.status == "reconcile"
    assert trade.reconciliation_status == "protection_restore_failed"
    assert trade.quantity == 6


@pytest.mark.asyncio
async def test_rapid_reentry_ledger_starts_at_current_broker_entry_order():
    trade = TradeRecord(
        trace_id="trace-reentry",
        symbol="AAPL",
        market="us_equity",
        direction="LONG",
        entry_price=100,
        stop_loss=95,
        target_price=110,
        quantity=6,
        initial_quantity=6,
        status="open",
        opened_at=datetime(2026, 8, 17, 15, 5),
        broker_order_id="new-entry",
        protection="broker_stop",
        realized_pnl=0,
        fees=0,
    )

    class ReentryBroker:
        async def get_fills(self, _after):
            return [
                {
                    "id": "old-exit",
                    "order_id": "old-stop",
                    "symbol": "AAPL",
                    "side": "sell",
                    "qty": 10,
                    "price": 99,
                    "time": datetime.fromisoformat("2026-08-17T15:04:00+00:00"),
                },
                {
                    "id": "new-fill",
                    "order_id": "new-entry",
                    "symbol": "AAPL",
                    "side": "buy",
                    "qty": 6,
                    "price": 100,
                    "time": datetime.fromisoformat("2026-08-17T15:05:00+00:00"),
                },
            ]

        async def get_fee_activities(self, _after):
            return []

    agent = MonitorAgent(MarketRegistry(), EventBus())
    ledger = await agent._ledger_for_trade(ReentryBroker(), trade)
    kind, cycle = agent._matching_cycle(trade, ledger)

    assert kind == "open"
    assert [component.fill_id for component in cycle.entries] == ["new-fill"]
    assert cycle.side.value == "long"
    assert cycle.remaining_quantity == 6


_ATTRIBUTION_TIME = datetime(2026, 8, 17, 15, tzinfo=UTC)


def _attribution_fill(order_id, seconds, price, side, quantity=10):
    return {
        "id": f"{order_id}-{seconds}",
        "symbol": "AAPL",
        "order_id": order_id,
        "time": _ATTRIBUTION_TIME + timedelta(seconds=seconds),
        "side": side,
        "qty": quantity,
        "price": price,
    }


def _attribution_broker(rows, fees=()):
    async def get_fills(after):
        return [row for row in rows if row["time"].replace(tzinfo=None) >= after]

    async def get_fee_activities(_after):
        return list(fees)

    return SimpleNamespace(get_fills=get_fills, get_fee_activities=get_fee_activities)


@pytest.mark.asyncio
async def test_prior_cycle_symbol_fee_cannot_contaminate_current_round_trip():
    trade = _open_trade()
    broker = _attribution_broker(
        [
            _attribution_fill("old", -90, 100, "buy"),
            _attribution_fill("old-close", -60, 90, "sell"),
            _attribution_fill("order-1", 0, 100, "buy"),
            _attribution_fill("new-close", 30, 101, "sell"),
        ],
        [
            {
                "id": "fee-old",
                "symbol": "AAPL",
                "net_amount": "-12",
                "timestamp": _ATTRIBUTION_TIME - timedelta(seconds=59),
            }
        ],
    )

    agent = MonitorAgent(None, None)
    ledger = await agent._ledger_for_trade(broker, trade)
    kind, trip = agent._matching_cycle(trade, ledger)

    assert kind == "closed"
    assert trip.gross_pnl == 10
    assert trip.fees == 0
    assert trip.net_pnl == 10


@pytest.mark.asyncio
async def test_earlier_partial_entry_is_retrieved_before_profit_attribution():
    trade = _open_trade()
    broker = _attribution_broker(
        [
            _attribution_fill("order-1", -360, 100, "buy", 5),
            _attribution_fill("order-1", 0, 100, "buy", 5),
            _attribution_fill("new-close", 30, 101, "sell"),
        ]
    )

    agent = MonitorAgent(None, None)
    ledger = await agent._ledger_for_trade(broker, trade)
    kind, trip = agent._matching_cycle(trade, ledger)

    assert kind == "closed"
    assert trip.quantity == 10
    assert trip.net_pnl == 10


@pytest.mark.asyncio
async def test_legacy_trade_with_adjacent_matching_cycles_is_ambiguous():
    trade = _open_trade()
    trade.broker_order_id = None
    broker = _attribution_broker(
        [
            _attribution_fill("old", -90, 100, "buy"),
            _attribution_fill("old-close", -60, 90, "sell"),
            _attribution_fill("order-1", 0, 100, "buy"),
            _attribution_fill("new-close", 30, 101, "sell"),
        ]
    )

    agent = MonitorAgent(None, None)
    ledger = await agent._ledger_for_trade(broker, trade)

    assert agent._matching_cycle(trade, ledger) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", [False, True])
async def test_same_order_flat_resume_cycles_merge_without_adopting_replacement(replacement):
    trade = _open_trade()
    trade.quantity = 6
    trade.initial_quantity = 4 if replacement else 10
    final_order = "order-new" if replacement else "order-1"
    broker = _attribution_broker(
        [
            _attribution_fill("order-1", 0, 100, "buy", 4),
            _attribution_fill("external-exit", 30, 110, "sell", 4),
            _attribution_fill(final_order, 60, 100, "buy", 6),
        ]
    )
    agent = MonitorAgent(None, None)
    ledger = await agent._ledger_for_trade(broker, trade)

    matched = agent._matching_cycle(trade, ledger)

    assert matched is not None
    kind, cycle = matched
    if replacement:
        assert kind == "closed"
        assert {component.fill_id for component in cycle.entries} == {"order-1-0"}
    else:
        assert kind == "open"
        assert cycle.remaining_quantity == 6
        assert cycle.entry_quantity == 10
        assert cycle.closed_quantity == 4
        assert cycle.average_entry_price == 100
        assert {component.fill_id for component in cycle.entries} == {
            "order-1-0",
            "order-1-60",
        }


@pytest.mark.asyncio
async def test_same_order_flat_resume_reconciles_open_residual_end_to_end(monkeypatch):
    trade = _open_trade()
    trade.quantity = 6
    session = _Session(trade)
    monkeypatch.setattr("src.agents.monitor.async_session", lambda: session)
    position = Position(
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        direction=TradeDirection.LONG,
        quantity=6,
        entry_price=100,
        current_price=107,
    )
    broker = _cycle_broker(
        [
            _attribution_fill("order-1", 0, 100, "buy", 4),
            _attribution_fill("external-exit", 30, 110, "sell", 4),
            _attribution_fill("order-1", 60, 100, "buy", 6),
        ],
        positions=[position],
    )
    stop_checks = []

    async def restore(symbol, direction, quantity, stop):
        stop_checks.append((symbol, direction, quantity, stop))
        return True

    broker.restore_protective_stop = restore
    agent = MonitorAgent(None, None)
    monkeypatch.setattr(agent, "registry", SimpleNamespace(get=lambda _market: broker))

    assert await agent.reconcile_open_trades() == 0
    assert trade.status == "open"
    assert trade.reconciliation_status == "partial_exit_reconciled"
    assert trade.quantity == 6
    assert trade.initial_quantity == 10
    assert trade.last_fill_id == "external-exit-30"
    assert stop_checks == [("AAPL", TradeDirection.LONG, 6.0, 95)]


def _cycle_broker(rows, fees=(), positions=()):
    async def get_fills(_after):
        return list(rows)

    async def get_fee_activities(_after):
        return list(fees)

    async def get_positions():
        return list(positions)

    return SimpleNamespace(
        get_fills=get_fills,
        get_fee_activities=get_fee_activities,
        get_positions=get_positions,
    )


@pytest.mark.asyncio
async def test_regular_entry_day_stop_is_software_after_hours_with_stale_quote(monkeypatch):
    trade = _open_trade()
    trade.entry_session = MarketSession.REGULAR.value
    session = _Session(trade)
    monkeypatch.setattr("src.agents.monitor.async_session", lambda: session)
    adapter = AlpacaAdapter()

    async def after_hours(*_args, **_kwargs):
        return MarketSession.AFTER_HOURS

    async def positions():
        return [
            Position(
                symbol="AAPL",
                market=MarketType.US_EQUITY,
                direction=TradeDirection.LONG,
                quantity=10,
                entry_price=100,
                current_price=90,
            )
        ]

    async def stale_quote(_symbol):
        return Quote(
            symbol="AAPL",
            price=90,
            bid=90,
            ask=90.05,
            timestamp=datetime.now(UTC) - timedelta(minutes=30),
        )

    async def forbidden_close(*_args, **_kwargs):
        raise AssertionError("a stale quote must never authorize a close")

    async def no_reconciliation():
        return 0

    async def no_escalation():
        return None

    monkeypatch.setattr(adapter, "trading_session", after_hours)
    monkeypatch.setattr(adapter, "get_positions", positions)
    monkeypatch.setattr(adapter, "get_quote", stale_quote)
    monkeypatch.setattr(adapter, "close_position", forbidden_close)
    agent = MonitorAgent(MarketRegistry(), EventBus())
    monkeypatch.setattr(agent.registry, "get", lambda _market: adapter)
    monkeypatch.setattr(agent, "reconcile_open_trades", no_reconciliation)
    monkeypatch.setattr(agent, "_escalate_protection_failures", no_escalation)

    try:
        await agent.run_check()
    finally:
        await adapter.close()

    assert trade.protection == "software"
    assert trade.protection_failed_at is not None
    assert trade.reconciliation_status == "protection_quote_unavailable"
    assert trade.status == "open"


@pytest.mark.asyncio
async def test_external_same_side_entry_is_quarantined_without_adoption(monkeypatch):
    trade = _open_trade()
    session = _Session(trade)
    monkeypatch.setattr("src.agents.monitor.async_session", lambda: session)
    original = (trade.entry_price, trade.stop_loss, trade.opened_at)
    position = Position(
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        direction=TradeDirection.LONG,
        quantity=15,
        entry_price=106.6666666667,
        current_price=120,
    )
    broker = _cycle_broker(
        [
            _attribution_fill("order-1", 0, 100, "buy"),
            _attribution_fill("external-order", 60, 120, "buy", 5),
        ],
        positions=[position],
    )
    restored = []

    async def restore(symbol, direction, quantity, stop):
        restored.append((symbol, direction, quantity, stop))
        return True

    broker.restore_protective_stop = restore
    agent = MonitorAgent(MarketRegistry(), EventBus())
    monkeypatch.setattr(agent.registry, "get", lambda _market: broker)

    assert await agent.reconcile_open_trades() == 0

    assert trade.status == "reconcile"
    assert trade.reconciliation_status == "ambiguous_cycle_ownership"
    assert trade.protection_failed_at is not None
    assert trade.initial_quantity == 10
    assert trade.quantity == 10
    assert (trade.entry_price, trade.stop_loss, trade.opened_at) == original
    assert restored == []

    close_calls = []

    async def forbidden_close(*_args, **_kwargs):
        close_calls.append(trade.symbol)
        raise AssertionError("quarantined quantity must not authorize a close")

    async def no_escalation():
        return None

    broker.close_position = forbidden_close
    monkeypatch.setattr(agent, "_escalate_protection_failures", no_escalation)
    await agent.run_check()
    assert close_calls == []


@pytest.mark.parametrize("order_ids", [("", " "), (None, "")])
def test_legacy_blank_order_ids_do_not_prove_same_order_ownership(order_ids):
    trade = _open_trade()
    trade.broker_order_id = None
    entries = [
        SimpleNamespace(fill_id="entry-1", quantity=Decimal(5)),
        SimpleNamespace(fill_id="entry-2", quantity=Decimal(5)),
    ]
    ledger = SimpleNamespace(
        fills=[
            SimpleNamespace(
                fill=SimpleNamespace(activity_id=component.fill_id, order_id=order_id)
            )
            for component, order_id in zip(entries, order_ids, strict=True)
        ]
    )
    cycle = SimpleNamespace(entries=entries)

    assert MonitorAgent._unowned_entry_fill_ids(trade, cycle, ledger) == ["entry-2"]


@pytest.mark.asyncio
async def test_same_order_multi_fill_entry_and_external_partial_exit_remain_owned(monkeypatch):
    trade = _open_trade()
    session = _Session(trade)
    monkeypatch.setattr("src.agents.monitor.async_session", lambda: session)
    position = Position(
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        direction=TradeDirection.LONG,
        quantity=6,
        entry_price=100,
        current_price=110,
    )
    broker = _cycle_broker(
        [
            _attribution_fill("order-1", -10, 100, "buy", 5),
            _attribution_fill("order-1", 0, 100, "buy", 5),
            _attribution_fill("external-exit", 30, 110, "sell", 4),
        ],
        positions=[position],
    )
    restored = []

    async def restore(_symbol, _direction, quantity, _stop):
        restored.append(quantity)
        return True

    broker.restore_protective_stop = restore
    agent = MonitorAgent(MarketRegistry(), EventBus())
    monkeypatch.setattr(agent.registry, "get", lambda _market: broker)

    assert await agent.reconcile_open_trades() == 0

    assert trade.status == "open"
    assert trade.reconciliation_status == "partial_exit_reconciled"
    assert trade.initial_quantity == 10
    assert trade.quantity == 6
    assert trade.realized_pnl == 40
    assert restored == [6.0]


@pytest.mark.asyncio
async def test_original_order_entry_above_durable_quantity_is_quarantined(monkeypatch):
    trade = _open_trade()
    session = _Session(trade)
    monkeypatch.setattr("src.agents.monitor.async_session", lambda: session)
    position = Position(
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        direction=TradeDirection.LONG,
        quantity=15,
        entry_price=100,
        current_price=110,
    )
    broker = _cycle_broker(
        [
            _attribution_fill("order-1", -10, 100, "buy", 10),
            _attribution_fill("order-1", 0, 100, "buy", 5),
        ],
        positions=[position],
    )
    restored = []

    async def restore(*_args):
        restored.append(True)
        return True

    broker.restore_protective_stop = restore
    agent = MonitorAgent(MarketRegistry(), EventBus())
    monkeypatch.setattr(agent.registry, "get", lambda _market: broker)

    assert await agent.reconcile_open_trades() == 0

    assert trade.status == "reconcile"
    assert trade.reconciliation_status == "ambiguous_cycle_ownership"
    assert trade.initial_quantity == 10
    assert trade.quantity == 10
    assert trade.entry_price == 100
    assert restored == []


@pytest.mark.asyncio
async def test_later_cycle_symbol_fee_does_not_contaminate_owned_close(monkeypatch):
    trade = _open_trade()
    session = _Session(trade)
    monkeypatch.setattr("src.agents.monitor.async_session", lambda: session)
    fees = [
        {
            "id": "external-symbol-fee",
            "activity_type": "FEE",
            "symbol": "AAPL",
            "net_amount": "-4",
            "transaction_time": (_ATTRIBUTION_TIME + timedelta(seconds=180)).isoformat(),
        }
    ]
    broker = _cycle_broker(
        [
            _attribution_fill("order-1", 0, 100, "buy"),
            _attribution_fill("owned-close", 60, 110, "sell"),
            _attribution_fill("external-1", 120, 200, "buy"),
            _attribution_fill("external-2", 180, 210, "sell"),
        ],
        fees,
    )
    agent = MonitorAgent(MarketRegistry(), EventBus())
    monkeypatch.setattr(agent.registry, "get", lambda _market: broker)
    published = []

    async def capture(event):
        published.append(event)

    monkeypatch.setattr(agent, "_publish_close", capture)

    assert await agent.reconcile_open_trades() == 1

    assert trade.realized_pnl == 100
    assert trade.fees == 0
    assert published[0]["realized_pnl"] == 100
    assert trade.reconciliation_status == "close_published"
    ledger = await agent._ledger_for_trade(broker, trade)
    assert ledger.unallocated_fee_ids == ("external-symbol-fee",)


@pytest.mark.asyncio
async def test_close_publication_retries_durable_pending_with_latest_fees(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    monkeypatch.setattr("src.agents.monitor.async_session", factory)
    trade = _open_trade()
    async with factory() as session:
        session.add(trade)
        await session.commit()
        trade_id = trade.id

    fees = []
    broker = _cycle_broker(
        [
            _attribution_fill("order-1", 0, 100, "buy"),
            _attribution_fill("owned-close", 60, 110, "sell"),
        ],
        fees,
    )
    attempts = []

    async def fail_once(event):
        attempts.append(event)
        if len(attempts) == 1:
            raise TimeoutError("mock redis unavailable")

    def new_agent():
        agent = MonitorAgent(MarketRegistry(), EventBus())
        monkeypatch.setattr(agent.registry, "get", lambda _market: broker)
        monkeypatch.setattr(agent, "_publish_close", fail_once)
        return agent

    try:
        assert await new_agent().reconcile_open_trades() == 1
        async with factory() as session:
            persisted = await session.get(TradeRecord, trade_id)
            assert persisted.status == "closed"
            assert persisted.reconciliation_status == "close_publish_pending"
        assert len(attempts) == 1

        fees.append(
            {
                "id": "fee-while-pending",
                "activity_type": "FEE",
                "fill_id": "owned-close-60",
                "net_amount": "-1",
                "timestamp": (_ATTRIBUTION_TIME + timedelta(seconds=61)).isoformat(),
            }
        )
        # A fresh agent and fresh SQL sessions prove recovery is database-driven.
        agent = new_agent()
        assert await agent.reconcile_open_trades() == 1
        async with factory() as session:
            persisted = await session.get(TradeRecord, trade_id)
            assert persisted.reconciliation_status == "close_published"
            assert persisted.realized_pnl == 99
            assert persisted.fees == 1
        assert len(attempts) == 2
        assert attempts[-1]["realized_pnl"] == 99

        assert await agent.reconcile_open_trades() == 0
        assert len(attempts) == 2

        fees.append(
            {
                "id": "fee-after-publication",
                "activity_type": "FEE",
                "order_id": "owned-close",
                "net_amount": "-0.50",
                "timestamp": (_ATTRIBUTION_TIME + timedelta(seconds=62)).isoformat(),
            }
        )
        assert await new_agent().reconcile_open_trades() == 0
        async with factory() as session:
            persisted = await session.get(TradeRecord, trade_id)
            assert persisted.reconciliation_status == "close_published"
            assert persisted.realized_pnl == 98.5
            assert persisted.fees == 1.5
        # Corrections flow through LearnAgent.catch_up, not another close event.
        assert len(attempts) == 2
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_post_publish_commit_crash_redelivers_without_duplicate_learning(monkeypatch):
    """A published close is replayed from pending, but learned effects are once-only."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    monkeypatch.setattr("src.agents.monitor.async_session", factory)
    monkeypatch.setattr("src.agents.learn.async_session", factory)
    monkeypatch.setattr("src.models.db.async_session", factory)
    learning_rules = AdaptiveRules()
    monkeypatch.setattr("src.agents.learn.rules", learning_rules)
    monkeypatch.setattr("src.learning.adaptive.rules", learning_rules)

    trade = _open_trade()
    async with factory() as session:
        session.add(trade)
        await session.commit()
        trade_id = trade.id

    fees = []
    broker = _cycle_broker(
        [
            _attribution_fill("order-1", 0, 100, "buy"),
            _attribution_fill("owned-close", 60, 90, "sell"),
        ],
        fees,
    )
    bus = EventBus()
    learner = LearnAgent(bus)

    async def no_tape_recovery(_trades):
        return {}

    monkeypatch.setattr(learner, "_charts_from_tape", no_tape_recovery)
    deliveries = []
    crash = {"armed": False, "raised": False}
    original_commit = AsyncSession.commit

    async def fail_post_publish_commit(session):
        if crash["armed"]:
            crash["armed"] = False
            crash["raised"] = True
            raise RuntimeError("process lost after publish before close_published commit")
        await original_commit(session)

    async def publish_and_deliver(event):
        deliveries.append(event)
        async with factory() as session:
            persisted = await session.get(TradeRecord, trade_id)
            # Publication completion is never claimed before bus.publish returns.
            assert persisted.reconciliation_status == "close_publish_pending"
        await learner.handle(event)
        if len(deliveries) == 1:
            crash["armed"] = True

    def new_agent():
        agent = MonitorAgent(MarketRegistry(), bus)
        monkeypatch.setattr(agent.registry, "get", lambda _market: broker)
        return agent

    monkeypatch.setattr(AsyncSession, "commit", fail_post_publish_commit)
    monkeypatch.setattr(bus, "publish", publish_and_deliver)

    try:
        with pytest.raises(RuntimeError, match="after publish"):
            await new_agent().reconcile_open_trades()
        assert crash["raised"] is True
        assert len(deliveries) == 1

        async with factory() as session:
            persisted = await session.get(TradeRecord, trade_id)
            assert persisted.reconciliation_status == "close_publish_pending"
            assert len((await session.execute(select(TradeJournal))).scalars().all()) == 1
            assert len((await session.execute(select(RuleProposal))).scalars().all()) == 1
            assert len((await session.execute(select(CloseEventReceipt))).scalars().all()) == 1
            adaptive = (await session.execute(select(AdaptiveState))).scalar_one()
            assert adaptive.payload["recent_pnls"] == [-10.0]
        assert learning_rules.recent_pnls == [-10.0]
        assert learning_rules.consecutive_losses == 1

        # The durable pending monitor row republishes the complete event. The real
        # LearnAgent receives it again, but its committed receipt ends redelivery.
        assert await new_agent().reconcile_open_trades() == 1
        assert len(deliveries) == 2
        assert deliveries[0].model_dump(exclude={"timestamp"}) == deliveries[1].model_dump(
            exclude={"timestamp"}
        )

        async with factory() as session:
            persisted = await session.get(TradeRecord, trade_id)
            assert persisted.reconciliation_status == "close_published"
            assert len((await session.execute(select(TradeJournal))).scalars().all()) == 1
            assert len((await session.execute(select(RuleProposal))).scalars().all()) == 1
            assert len((await session.execute(select(CloseEventReceipt))).scalars().all()) == 1
            adaptive = (await session.execute(select(AdaptiveState))).scalar_one()
            assert adaptive.payload["recent_pnls"] == [-10.0]
        assert learning_rules.recent_pnls == [-10.0]
        assert learning_rules.consecutive_losses == 1

        # Simulate the first idempotency patch: no journal provenance and no
        # receipt payload. The deterministic template must still be recognizable
        # from its own recorded pre-fee facts without touching authored insights.
        async with factory() as session:
            journal = (await session.execute(select(TradeJournal))).scalar_one()
            journal.origin = "authored"
            receipt = (await session.execute(select(CloseEventReceipt))).scalar_one()
            receipt.payload = None
            proposal = (await session.execute(select(RuleProposal))).scalar_one()
            proposal.trace_id = None
            await session.commit()

        fees.append(
            {
                "id": "late-fee-after-redelivery",
                "activity_type": "FEE",
                "fill_id": "owned-close-60",
                "net_amount": "-1",
                "timestamp": (_ATTRIBUTION_TIME + timedelta(seconds=61)).isoformat(),
            }
        )
        assert await new_agent().reconcile_open_trades() == 0
        assert await learner.catch_up() == 1
        assert await learner.catch_up() == 0
        assert len(deliveries) == 2
        assert learning_rules.recent_pnls == [-10.1]
        assert learning_rules.consecutive_losses == 1
        assert "-10.10%" in learning_rules.lesson_by_trace[trade.trace_id]
        async with factory() as session:
            journal = (await session.execute(select(TradeJournal))).scalar_one()
            assert journal.origin == "deterministic"
            assert "-10.10%" in journal.what_failed
            assert "-10.10%" in journal.insights
            assert "-10.00%" not in journal.what_failed
            proposal = (await session.execute(select(RuleProposal))).scalar_one()
            assert proposal.trace_id == trade.trace_id
            assert proposal.description == journal.insights
            assert len((await session.execute(select(CloseEventReceipt))).scalars().all()) == 1
            adaptive = (await session.execute(select(AdaptiveState))).scalar_one()
            assert adaptive.payload["recent_pnls"] == [-10.1]
            assert adaptive.payload["lesson_by_trace"][trade.trace_id] == journal.insights
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_late_direct_fee_corrects_closed_trade_without_duplicate_close(monkeypatch):
    trade = _open_trade()
    session = _Session(trade)
    monkeypatch.setattr("src.agents.monitor.async_session", lambda: session)
    fees = []
    broker = _cycle_broker(
        [
            _attribution_fill("order-1", 0, 100, "buy"),
            _attribution_fill("owned-close", 60, 110, "sell"),
        ],
        fees,
    )
    agent = MonitorAgent(MarketRegistry(), EventBus())
    monkeypatch.setattr(agent.registry, "get", lambda _market: broker)
    published = []

    async def capture(event):
        published.append(event)

    monkeypatch.setattr(agent, "_publish_close", capture)

    assert await agent.reconcile_open_trades() == 1
    assert trade.realized_pnl == 100
    assert len(published) == 1

    late_fee = {
        "id": "late-exit-fee",
        "activity_type": "FEE",
        "fill_id": "owned-close-60",
        "net_amount": "-1",
        "timestamp": (_ATTRIBUTION_TIME + timedelta(seconds=61)).isoformat(),
    }
    # Broker activity IDs are idempotency keys. A repeated feed row must not
    # subtract the same late fee twice during deterministic reconstruction.
    fees.extend([late_fee, dict(late_fee)])

    assert await agent.reconcile_open_trades() == 0
    assert trade.status == "closed"
    assert trade.reconciliation_status == "close_published"
    assert trade.realized_pnl == 99
    assert trade.fees == 1
    assert trade.pnl_pct == pytest.approx(9.9)
    assert len(published) == 1

    assert await agent.reconcile_open_trades() == 0
    assert trade.realized_pnl == 99
    assert len(published) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("allow_superseded", "fence_state", "expected_state_reads", "expected_confirmations"),
    [(True, None, 1, 0), (True, "close_pending", 1, 1), (False, None, 0, 1)],
)
async def test_closed_accounting_only_confirms_an_exact_current_entry_fence(
    monkeypatch,
    allow_superseded,
    fence_state,
    expected_state_reads,
    expected_confirmations,
):
    adapter = AlpacaAdapter()
    trade = _open_trade()
    trade.status = "closed"
    trade.reconciliation_status = "close_published"
    state_reads = []
    confirmations = []

    async def owned_state(*_args, **_kwargs):
        state_reads.append(trade.broker_order_id)
        return fence_state

    async def confirm(*_args, **_kwargs):
        confirmations.append(trade.broker_order_id)
        return True

    monkeypatch.setattr(adapter, "owned_entry_state", owned_state)
    monkeypatch.setattr(adapter, "confirm_owned_flat_close", confirm)

    assert await MonitorAgent._confirm_flat_owned_close(
        adapter, trade, allow_superseded=allow_superseded
    )
    assert len(state_reads) == expected_state_reads
    assert len(confirmations) == expected_confirmations
    await adapter.close()


@pytest.mark.asyncio
async def test_closed_accounting_rotation_is_bounded_durable_and_starvation_free(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    monkeypatch.setattr("src.agents.monitor.async_session", factory)

    active = _open_trade()
    active.trace_id = "active"
    active.symbol = "ACT"
    active.broker_order_id = "order-ACT"

    def closed(symbol, reconciliation_status):
        row = _open_trade()
        row.trace_id = f"trace-{symbol}"
        row.symbol = symbol
        row.broker_order_id = f"order-{symbol}"
        row.status = "closed"
        row.reconciliation_status = reconciliation_status
        row.quantity = 0
        row.exit_price = 110
        row.closed_at = row.opened_at + timedelta(minutes=1)
        return row

    pending_symbols = {"PND", "PN2"}
    history_symbols = {"AAA", "BBB", "CCC"}
    records = [
        active,
        closed("PND", "close_publish_pending"),
        closed("PN2", "close_publish_pending"),
        closed("AAA", "close_published"),
        closed("BBB", "close_published"),
        closed("CCC", "reconciled"),
    ]
    async with factory() as session:
        session.add_all(records)
        await session.commit()
        record_ids = {row.symbol: row.id for row in records}

    async def get_positions():
        return []

    broker = SimpleNamespace(get_positions=get_positions)
    calls = []

    async def fake_ledger(_adapter, row):
        calls.append(row.symbol)
        if row.symbol == "ACT" or row.symbol in pending_symbols or row.symbol == "AAA":
            raise TimeoutError(f"poisoned feed for {row.symbol}")
        return reconstruct(
            [
                {
                    "id": f"{row.symbol}-entry",
                    "order_id": row.broker_order_id,
                    "symbol": row.symbol,
                    "side": "buy",
                    "qty": 10,
                    "price": 100,
                    "time": _ATTRIBUTION_TIME,
                },
                {
                    "id": f"{row.symbol}-exit",
                    "order_id": f"exit-{row.symbol}",
                    "symbol": row.symbol,
                    "side": "sell",
                    "qty": 10,
                    "price": 110,
                    "time": _ATTRIBUTION_TIME + timedelta(minutes=1),
                },
            ]
        )

    def new_agent():
        agent = MonitorAgent(MarketRegistry(), EventBus())
        monkeypatch.setattr(agent.registry, "get", lambda _market: broker)
        monkeypatch.setattr(agent, "_ledger_for_trade", fake_ledger)
        return agent

    try:
        attempts = []
        first_failure_check = None
        for pass_index in range(4):
            calls.clear()
            # Fresh instances prove the cursor is entirely database-backed.
            assert await new_agent().reconcile_open_trades() == 0
            attempts.append(list(calls))
            if pass_index == 0:
                async with factory() as session:
                    failed = await session.get(TradeRecord, record_ids["AAA"])
                    first_failure_check = failed.accounting_checked_at
                    assert first_failure_check is not None
                    assert (
                        await session.get(TradeRecord, record_ids["BBB"])
                    ).accounting_checked_at is None
                    assert (
                        await session.get(TradeRecord, record_ids["CCC"])
                    ).accounting_checked_at is None

        assert [
            [symbol for symbol in attempt if symbol in history_symbols]
            for attempt in attempts
        ] == [["AAA"], ["BBB"], ["CCC"], ["AAA"]]
        for attempt in attempts:
            assert "ACT" in attempt
            assert pending_symbols <= set(attempt)
            assert len(attempt) == 4  # active + two pending + one historical row

        async with factory() as session:
            persisted = {
                symbol: await session.get(TradeRecord, record_ids[symbol])
                for symbol in record_ids
            }
            assert persisted["AAA"].accounting_checked_at is not None
            assert persisted["BBB"].accounting_checked_at is not None
            assert persisted["CCC"].accounting_checked_at is not None
            assert persisted["ACT"].accounting_checked_at is None
            assert all(
                persisted[symbol].accounting_checked_at is not None
                for symbol in pending_symbols
            )
            # AAA failed on passes one and four; BBB/CCC still succeeded behind it.
            assert persisted["AAA"].accounting_checked_at > first_failure_check
            assert persisted["AAA"].last_fill_id is None
            assert persisted["BBB"].last_fill_id == "BBB-exit"
            assert persisted["CCC"].last_fill_id == "CCC-exit"
            assert persisted["CCC"].reconciliation_status == "reconciled"
            assert all(
                persisted[symbol].reconciliation_status == "close_publish_pending"
                for symbol in pending_symbols
            )
    finally:
        await engine.dispose()
