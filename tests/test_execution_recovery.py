from datetime import UTC, datetime

import pytest

from src.agents.execute import ExecuteAgent
from src.agents.safety import trade_date
from src.bus.events import EventBus
from src.markets.alpaca.adapter import AlpacaAdapter
from src.markets.registry import MarketRegistry
from src.models.db import (
    AgentMemo,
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
    Quote,
    TradeDirection,
    TradeEvent,
)


class _Result:
    def __init__(self, values=(), rowcount=0):
        self.values = list(values)
        self.rowcount = rowcount

    def scalars(self):
        return self

    def first(self):
        return self.values[0] if self.values else None

    def all(self):
        return self.values


class _MemoryDatabase:
    def __init__(self):
        self.intents = {}
        self.trades = {}
        self.memos = []
        self.reservations = {}
        self.incidents = {}
        self.daily_risk = {}

    def session(self):
        return _MemorySession(self)


class _MemoryBegin:
    def __init__(self, session):
        self.session = session

    async def __aenter__(self):
        return self.session

    async def __aexit__(self, exc_type, _exc, _tb):
        if exc_type is None:
            await self.session.commit()


class _MemorySession:
    bind = None

    def __init__(self, database):
        self.database = database
        self.pending = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        self.pending.clear()

    def begin(self):
        return _MemoryBegin(self)

    def add(self, item):
        self.pending.append(item)

    async def commit(self):
        for item in self.pending:
            if isinstance(item, ExecutionIntent):
                self.database.intents[item.trace_id] = item
                # Risk approval normally persists this before COMMITTEE_GO.
                if item.trace_id not in self.database.reservations:
                    risk = item.request["event"]["payload"].get("risk", {})
                    self.database.reservations[item.trace_id] = RiskReservation(
                        trace_id=item.trace_id,
                        symbol=item.symbol,
                        risk_pct=risk.get("risk_pct", 0.0005),
                        risk_amount=risk.get("risk_amount", 50),
                        trade_date=trade_date(),
                        status="reserved",
                    )
            elif isinstance(item, TradeRecord):
                self.database.trades[item.trace_id] = item
            elif isinstance(item, AgentMemo):
                self.database.memos.append(item)
            elif isinstance(item, RecoveryIncident):
                self.database.incidents[item.incident_key] = item
            elif isinstance(item, DailyRiskState):
                self.database.daily_risk[item.trade_date] = item
        self.pending.clear()

    async def rollback(self):
        self.pending.clear()

    async def flush(self):
        await self.commit()

    async def get(self, entity, key):
        if entity is DailyRiskState:
            return self.database.daily_risk.get(key)
        return None

    async def scalar(self, query):
        descriptions = getattr(query, "column_descriptions", [])
        entity = descriptions[0].get("entity") if descriptions else None
        expression = descriptions[0].get("expr") if descriptions else None
        values = {
            ExecutionIntent: self.database.intents,
            TradeRecord: self.database.trades,
            RiskReservation: self.database.reservations,
            RecoveryIncident: self.database.incidents,
        }.get(entity)
        if values is not None and expression is entity:
            trace_id = next(
                (
                    criterion.right.value
                    for criterion in getattr(query, "_where_criteria", ())
                    if getattr(criterion.left, "key", None) in {"trace_id", "incident_key"}
                ),
                None,
            )
            if trace_id is not None:
                return values.get(trace_id)
            return next(iter(values.values()), None)
        if "realized_pnl" in str(query):
            return sum(float(row.realized_pnl or 0) for row in self.database.trades.values())
        return sum(
            row.risk_pct
            for row in self.database.reservations.values()
            if row.status == "reserved" and row.trade_date == trade_date()
        )

    async def execute(self, query):
        values = getattr(query, "_values", None)
        if values:
            trace_id = next(
                (
                    criterion.right.value
                    for criterion in getattr(query, "_where_criteria", ())
                    if getattr(criterion.left, "key", None) == "trace_id"
                ),
                None,
            )
            row = self.database.reservations.get(trace_id)
            if row is None or row.status != "reserved":
                return _Result(rowcount=0)
            for key, value in values.items():
                setattr(row, key.key, value.value)
            return _Result(rowcount=1)

        descriptions = getattr(query, "column_descriptions", [])
        entity = descriptions[0].get("entity") if descriptions else None
        if entity is ExecutionIntent:
            return _Result(self.database.intents.values())
        if entity is TradeRecord:
            return _Result(self.database.trades.values())
        if entity is AgentMemo:
            return _Result(self.database.memos)
        if entity is RecoveryIncident:
            rows = list(self.database.incidents.values())
            for criterion in getattr(query, "_where_criteria", ()):
                key = getattr(criterion.left, "key", None)
                if key in {"status", "market", "incident_key", "symbol"}:
                    expected = criterion.right.value
                    rows = [row for row in rows if getattr(row, key) == expected]
            return _Result(rows)
        if entity is RiskReservation:
            return _Result(self.database.reservations.values())
        return _Result()


class _Broker:
    _entry_result = AlpacaAdapter._entry_result

    def __init__(self, entry_result=None, recovered_order=None, protection=True):
        self.entry_result = entry_result
        self.recovered_order = recovered_order
        self.protection = protection
        self.submissions = []
        self.closed = []
        self.stop_reconciliations = []
        self.recovery_ids = []
        self.quote_requests = 0

    async def get_positions(self):
        return []

    async def get_equity(self):
        return 100_000.0

    async def get_fills(self, _after):
        return []

    async def get_quote(self, symbol):
        self.quote_requests += 1
        return Quote(
            symbol=symbol,
            price=100.15,
            bid=100.1,
            ask=100.2,
            timestamp=datetime.now(UTC),
        )

    async def place_order(self, order):
        self.submissions.append(order)
        if self.entry_result is None:
            raise AssertionError("recovery must never blindly resubmit")
        return self.entry_result

    async def close_position(self, symbol):
        self.closed.append(symbol)
        return OrderResult(order_id="cleanup-1", symbol=symbol, status="filled")

    async def reconcile_protective_stop(self, symbol, direction, quantity, stop):
        self.stop_reconciliations.append((symbol, direction, quantity, stop))
        return self.protection

    async def get_order_by_client_order_id(self, client_order_id):
        self.recovery_ids.append(client_order_id)
        return self.recovered_order

    async def _cancel_and_fetch(self, _order_id, data):
        return data


def _event(trace_id="trace-1"):
    return TradeEvent(
        trace_id=trace_id,
        event_type=EventType.COMMITTEE_GO,
        stage=PipelineStage.EXECUTE,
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
                "risk_pct": 0.0005,
                "risk_amount": 50,
            },
            "decision": {"decision": "GO", "entry_confirmed": True},
            "capital_allocation_pct": 1.0,
        },
    )


def _intent(trace_id="trace-1", status="submitting"):
    event = _event(trace_id)
    order = OrderRequest(
        symbol=event.symbol,
        market=event.market,
        direction=TradeDirection.LONG,
        quantity=10,
        stop_price=95,
        reference_price=100,
        client_order_id=ExecuteAgent._client_order_id(trace_id),
    )
    return ExecutionIntent(
        trace_id=trace_id,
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


def _filled(filled_at=datetime(2026, 8, 17, 15, 0, tzinfo=UTC)):
    return OrderResult(
        order_id="broker-entry-1",
        symbol="AAPL",
        status="filled",
        filled_price=100.25,
        filled_qty=10,
        filled_at=filled_at,
        client_order_id=ExecuteAgent._client_order_id("trace-1"),
    )


def _agent(broker, database, monkeypatch):
    agent = ExecuteAgent(MarketRegistry(), EventBus())
    monkeypatch.setattr(agent.registry, "get", lambda _market: broker)
    monkeypatch.setattr(agent.registry, "enabled_markets", lambda: [MarketType.US_EQUITY])
    monkeypatch.setattr("src.agents.execute.async_session", database.session)

    async def publish(*_args, **_kwargs):
        return None

    monkeypatch.setattr("src.agents.execute.publish_stage_event", publish)
    return agent


@pytest.mark.asyncio
async def test_duplicate_committee_event_submits_only_once(monkeypatch):
    database = _MemoryDatabase()
    broker = _Broker(entry_result=_filled())
    agent = _agent(broker, database, monkeypatch)
    monkeypatch.setattr("src.agents.execute.settings.order_submission_enabled", True)

    await agent.handle(_event())
    await agent.handle(_event())

    assert len(broker.submissions) == 1
    assert broker.submissions[0].client_order_id == ExecuteAgent._client_order_id("trace-1")
    assert len(database.intents) == 1
    assert len(database.trades) == 1
    assert database.trades["trace-1"].opened_at == datetime(2026, 8, 17, 15, 0)
    assert broker.quote_requests == 1
    assert database.intents["trace-1"].request["pre_submit_quote"]["ask"] == 100.2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("trace_id", "decision"),
    [
        ("oscr-conditional", {"decision": "GO", "entry_confirmed": False}),
        ("frvo-continuation", {"decision": "GO", "entry_confirmed": False}),
        ("legacy-go", {"decision": "GO"}),
        ("tampered-no-go", {"decision": "NO_GO", "entry_confirmed": True}),
    ],
)
async def test_unconfirmed_or_legacy_go_never_creates_an_intent(
    monkeypatch, trace_id, decision
):
    database = _MemoryDatabase()
    broker = _Broker(entry_result=_filled())
    agent = _agent(broker, database, monkeypatch)
    monkeypatch.setattr("src.agents.execute.settings.order_submission_enabled", True)
    released = []

    async def release(released_trace_id, _session_factory):
        released.append(released_trace_id)
        return True

    monkeypatch.setattr("src.agents.execute.release_daily_risk", release)
    event = _event(trace_id)
    event.payload["decision"] = decision

    await agent.handle(event)
    await agent.handle(event)

    assert broker.submissions == []
    assert broker.quote_requests == 0
    assert database.intents == {}
    assert database.trades == {}
    assert len(database.memos) == 1
    assert database.memos[0].payload["rejection_reason"] == "entry_confirmation_missing"
    assert set(released) == {trace_id}


@pytest.mark.asyncio
async def test_stale_committee_approval_never_reads_or_submits_to_broker(monkeypatch):
    database = _MemoryDatabase()
    broker = _Broker(entry_result=_filled())
    agent = _agent(broker, database, monkeypatch)
    monkeypatch.setattr("src.agents.execute.settings.order_submission_enabled", True)
    released = []

    async def release(trace_id, _session_factory):
        released.append(trace_id)
        return True

    monkeypatch.setattr("src.agents.execute.release_daily_risk", release)
    event = _event("stale-approval")
    event.timestamp = datetime(2020, 1, 1)

    await agent.handle(event)

    assert broker.quote_requests == 0
    assert broker.submissions == []
    assert database.intents == {}
    assert database.memos[0].payload["rejection_reason"] == "committee_approval_stale"
    assert released == ["stale-approval"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "quote",
    [
        Quote(
            symbol="AAPL",
            price=100.15,
            bid=100.1,
            ask=100.2,
            timestamp=datetime(2020, 1, 1, tzinfo=UTC),
        ),
        Quote(
            symbol="AAPL",
            price=100.15,
            bid=100.3,
            ask=100.2,
            timestamp=datetime.now(UTC),
        ),
    ],
)
async def test_stale_or_invalid_execution_quote_is_durable_and_never_submits(
    monkeypatch, quote
):
    database = _MemoryDatabase()
    broker = _Broker(entry_result=_filled())
    agent = _agent(broker, database, monkeypatch)
    monkeypatch.setattr("src.agents.execute.settings.order_submission_enabled", True)
    released = []

    async def stale_quote(_symbol):
        return quote

    async def release(trace_id, _session_factory):
        released.append(trace_id)
        return True

    monkeypatch.setattr(broker, "get_quote", stale_quote)
    monkeypatch.setattr("src.agents.execute.release_daily_risk", release)

    await agent.handle(_event())

    assert broker.submissions == []
    assert database.intents == {}
    assert database.trades == {}
    assert len(database.memos) == 1
    assert database.memos[0].payload["rejection_reason"] == "execution_quote_not_fresh"
    assert released == ["trace-1"]


@pytest.mark.asyncio
async def test_wide_spread_alone_does_not_block_bounded_execution(monkeypatch):
    database = _MemoryDatabase()
    broker = _Broker(entry_result=_filled())
    agent = _agent(broker, database, monkeypatch)
    monkeypatch.setattr("src.agents.execute.settings.order_submission_enabled", True)

    async def wide_quote(symbol):
        return Quote(
            symbol=symbol,
            price=97.6,
            bid=95.0,
            ask=100.2,
            timestamp=datetime.now(UTC),
        )

    monkeypatch.setattr(broker, "get_quote", wide_quote)

    await agent.handle(_event())

    assert len(broker.submissions) == 1
    assert broker.submissions[0].entry_limit_price == pytest.approx(100.50)
    assert database.intents["trace-1"].status == "open"
    assert database.intents["trace-1"].request["pre_submit_quote"]["bid"] == 95.0


@pytest.mark.asyncio
async def test_executable_slippage_limit_still_blocks_without_spread_gate(monkeypatch):
    database = _MemoryDatabase()
    broker = _Broker(entry_result=_filled())
    agent = _agent(broker, database, monkeypatch)
    monkeypatch.setattr("src.agents.execute.settings.order_submission_enabled", True)
    released = []

    async def excessive_slippage_quote(symbol):
        return Quote(
            symbol=symbol,
            price=100.55,
            bid=100.5,
            ask=100.6,
            timestamp=datetime.now(UTC),
        )

    async def release(trace_id, _session_factory):
        released.append(trace_id)
        return True

    monkeypatch.setattr(broker, "get_quote", excessive_slippage_quote)
    monkeypatch.setattr("src.agents.execute.release_daily_risk", release)

    await agent.handle(_event())

    assert broker.submissions == []
    assert database.intents == {}
    assert database.memos[0].payload["rejection_reason"] == "execution_slippage_exceeded"
    assert released == ["trace-1"]


@pytest.mark.asyncio
@pytest.mark.parametrize("executable_price", [94.9, 110.1])
async def test_fresh_quote_that_invalidates_original_levels_never_submits(
    monkeypatch, executable_price
):
    database = _MemoryDatabase()
    broker = _Broker(entry_result=_filled())
    agent = _agent(broker, database, monkeypatch)
    monkeypatch.setattr("src.agents.execute.settings.order_submission_enabled", True)
    released = []

    async def invalidated_quote(symbol):
        return Quote(
            symbol=symbol,
            price=executable_price - 0.05,
            bid=executable_price - 0.1,
            ask=executable_price,
            timestamp=datetime.now(UTC),
        )

    async def release(trace_id, _session_factory):
        released.append(trace_id)
        return True

    monkeypatch.setattr(broker, "get_quote", invalidated_quote)
    monkeypatch.setattr("src.agents.execute.release_daily_risk", release)

    await agent.handle(_event())

    assert broker.submissions == []
    assert database.intents == {}
    assert database.trades == {}
    assert len(database.memos) == 1
    assert database.memos[0].payload["rejection_reason"] == "execution_setup_invalidated"
    assert released == ["trace-1"]


@pytest.mark.asyncio
async def test_reduced_committee_allocation_downsizes_persistent_risk(monkeypatch):
    database = _MemoryDatabase()
    broker = _Broker(entry_result=_filled())
    agent = _agent(broker, database, monkeypatch)
    monkeypatch.setattr("src.agents.execute.settings.order_submission_enabled", False)
    event = _event("risk-reduced")
    event.payload["risk"].update(risk_pct=0.01, risk_amount=1000)
    event.payload["capital_allocation_pct"] = 0.4
    resized = []

    async def resize(trace_id, risk_pct, risk_amount, _session_factory):
        resized.append((trace_id, risk_pct, risk_amount))
        return True

    monkeypatch.setattr("src.agents.execute.resize_daily_risk", resize)
    await agent.handle(event)

    assert resized == [("risk-reduced", pytest.approx(0.004), pytest.approx(400))]
    assert database.intents["risk-reduced"].quantity == 4
    assert database.intents["risk-reduced"].status == "shadow"
    assert broker.submissions == []


@pytest.mark.asyncio
async def test_clean_broker_rejection_releases_unused_reservation(monkeypatch):
    database = _MemoryDatabase()
    rejected = OrderResult(order_id="rejected-entry", symbol="AAPL", status="rejected")
    broker = _Broker(entry_result=rejected)
    agent = _agent(broker, database, monkeypatch)
    monkeypatch.setattr("src.agents.execute.settings.order_submission_enabled", True)
    released = []

    async def release(trace_id, _session_factory):
        released.append(trace_id)
        return True

    monkeypatch.setattr("src.agents.execute.release_daily_risk", release)
    await agent.handle(_event())

    assert released == ["trace-1"]
    assert database.intents["trace-1"].status == "rejected"
    assert broker.closed == []


@pytest.mark.asyncio
async def test_restart_recovers_terminal_fill_by_client_id_without_resubmission(monkeypatch):
    database = _MemoryDatabase()
    database.intents["trace-1"] = _intent()
    broker = _Broker(
        recovered_order={
            "id": "broker-entry-1",
            "status": "filled",
            "filled_avg_price": "100.25",
            "filled_qty": "10",
            "filled_at": "2026-08-17T15:00:00Z",
        }
    )
    agent = _agent(broker, database, monkeypatch)

    recovered = await agent.recover()

    assert recovered == 1
    assert broker.submissions == []
    assert broker.recovery_ids == [ExecuteAgent._client_order_id("trace-1")]
    assert database.trades["trace-1"].entry_price == 100.25
    assert database.trades["trace-1"].status == "open"


@pytest.mark.asyncio
async def test_restart_quarantines_malformed_terminal_fill_without_symbol_liquidation(monkeypatch):
    database = _MemoryDatabase()
    database.intents["trace-1"] = _intent()
    broker = _Broker(
        recovered_order={
            "id": "broker-entry-1",
            "status": "filled",
            "filled_avg_price": "not-a-number",
            "filled_qty": "10",
            "filled_at": "2026-08-17T15:00:00Z",
        }
    )
    agent = _agent(broker, database, monkeypatch)

    assert await agent.recover() == 0
    assert broker.closed == []
    assert database.intents["trace-1"].status == "uncertain"
    assert database.incidents["execution:trace-1"].status == "open"


@pytest.mark.asyncio
async def test_restart_quarantines_fill_missing_timestamp_without_liquidation(monkeypatch):
    database = _MemoryDatabase()
    database.intents["trace-1"] = _intent()
    broker = _Broker(
        recovered_order={
            "id": "broker-entry-1",
            "status": "filled",
            "filled_avg_price": "100.25",
            "filled_qty": "10",
            "filled_at": None,
        }
    )
    agent = _agent(broker, database, monkeypatch)

    recovered = await agent.recover()

    assert recovered == 0
    assert broker.submissions == []
    assert broker.closed == []
    assert database.trades == {}
    assert database.intents["trace-1"].status == "uncertain"
    assert database.incidents["execution:trace-1"].status == "open"


@pytest.mark.asyncio
async def test_failed_stop_reconciliation_quarantines_without_unverified_liquidation(monkeypatch):
    database = _MemoryDatabase()
    database.intents["trace-1"] = _intent(status="fill_received")
    broker = _Broker(protection=False)
    agent = _agent(broker, database, monkeypatch)
    sleeps = []

    async def no_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr("src.agents.execute.asyncio.sleep", no_sleep)

    recorded = await agent._record_fill(database.intents["trace-1"], _filled())

    assert recorded is False
    assert len(broker.stop_reconciliations) == 3
    assert sleeps == [0.5, 0.5]
    assert broker.closed == []
    trade = database.trades["trace-1"]
    assert trade.status == "reconcile"
    assert trade.protection == "unresolved"
    assert trade.close_reason == "execution_risk_failed"
    assert trade.reconciliation_status == "protection_or_levels_failed"
    assert trade.protection_failed_at is not None
    assert database.incidents["protection:trace-1"].status == "open"
    assert database.intents["trace-1"].status == "protection_failed"


@pytest.mark.asyncio
async def test_delayed_stop_leg_is_confirmed_without_cleanup(monkeypatch):
    database = _MemoryDatabase()
    database.intents["trace-1"] = _intent(status="fill_received")
    broker = _Broker(protection=True)
    agent = _agent(broker, database, monkeypatch)
    responses = iter([False, True])
    sleeps = []

    async def no_sleep(seconds):
        sleeps.append(seconds)

    async def delayed_stop(symbol, direction, quantity, stop):
        broker.stop_reconciliations.append((symbol, direction, quantity, stop))
        return next(responses)

    monkeypatch.setattr("src.agents.execute.asyncio.sleep", no_sleep)
    monkeypatch.setattr(broker, "reconcile_protective_stop", delayed_stop)

    recorded = await agent._record_fill(database.intents["trace-1"], _filled())

    assert recorded is True
    assert len(broker.stop_reconciliations) == 2
    assert sleeps == [0.5]
    assert broker.closed == []
    trade = database.trades["trace-1"]
    assert trade.status == "open"
    assert trade.protection == "broker_stop"
    assert trade.close_reason is None
    assert database.intents["trace-1"].status == "open"
