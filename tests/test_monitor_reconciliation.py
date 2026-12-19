from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from src.agents.monitor import MonitorAgent
from src.bus.events import EventBus
from src.markets.registry import MarketRegistry
from src.models.db import TradeRecord
from src.models.schemas import MarketType, Position, TradeDirection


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
