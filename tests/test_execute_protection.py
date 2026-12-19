"""Execute agent protection — trades only execute through validated gates."""

from datetime import UTC, datetime

import pytest

from src.models.schemas import EventType, MarketType, PipelineStage, Quote, TradeEvent


def _fresh_quote(symbol):
    return Quote(
        symbol=symbol,
        price=100.15,
        bid=100.1,
        ask=100.2,
        timestamp=datetime.now(UTC),
    )


class TestExecuteValidation:
    def test_blocks_when_risk_not_approved(self, execute_agent, valid_levels, valid_risk):
        valid_risk["approved"] = False
        assert execute_agent._validate_execution(valid_risk, valid_levels, 1.0) is False

    def test_blocks_zero_allocation(self, execute_agent, valid_levels, valid_risk):
        assert execute_agent._validate_execution(valid_risk, valid_levels, 0.0) is False

    def test_blocks_over_100_percent_allocation(self, execute_agent, valid_levels, valid_risk):
        assert execute_agent._validate_execution(valid_risk, valid_levels, 1.5) is False

    def test_blocks_non_finite_allocation(self, execute_agent, valid_levels, valid_risk):
        assert execute_agent._validate_execution(valid_risk, valid_levels, float("nan")) is False

    def test_blocks_non_finite_position_size(self, execute_agent, valid_levels, valid_risk):
        valid_risk["position_size"] = float("inf")
        assert execute_agent._validate_execution(valid_risk, valid_levels, 1.0) is False

    def test_blocks_missing_stop(self, execute_agent, valid_risk):
        levels = {"entry": 100.0, "stop": None, "target": 110.0}
        assert execute_agent._validate_execution(valid_risk, levels, 1.0) is False

    def test_blocks_missing_entry(self, execute_agent, valid_risk):
        levels = {"entry": None, "stop": 95.0, "target": 110.0}
        assert execute_agent._validate_execution(valid_risk, levels, 1.0) is False

    def test_blocks_missing_target(self, execute_agent, valid_risk):
        levels = {"entry": 100.0, "stop": 95.0, "target": None}
        assert execute_agent._validate_execution(valid_risk, levels, 1.0) is False

    def test_blocks_zero_stop_distance(self, execute_agent, valid_risk):
        levels = {"entry": 100.0, "stop": 100.0, "target": 110.0}
        assert execute_agent._validate_execution(valid_risk, levels, 1.0) is False

    def test_blocks_insufficient_rr(self, execute_agent, valid_risk):
        levels = {"entry": 100.0, "stop": 95.0, "target": 102.0}
        assert execute_agent._validate_execution(valid_risk, levels, 1.0) is False

    def test_blocks_zero_position_size(self, execute_agent, valid_levels):
        risk = {"approved": True, "position_size": 0}
        assert execute_agent._validate_execution(risk, valid_levels, 1.0) is False

    def test_allows_valid_execution(self, execute_agent, valid_levels, valid_risk):
        assert execute_agent._validate_execution(valid_risk, valid_levels, 0.75) is True

    def test_blocks_target_below_entry_on_long(self, execute_agent, valid_risk):
        levels = {"entry": 36.25, "stop": 35.90, "target": 36.19}
        assert execute_agent._validate_execution(valid_risk, levels, 1.0, "LONG") is False

    def test_blocks_target_above_entry_on_short(self, execute_agent, valid_risk):
        levels = {"entry": 100.0, "stop": 105.0, "target": 102.0}
        assert execute_agent._validate_execution(valid_risk, levels, 1.0, "SHORT") is False


class TestExecuteEventGating:
    @pytest.mark.asyncio
    async def test_ignores_non_committee_go_events(self, execute_agent, monkeypatch):
        called = []

        async def fake_place(*args, **kwargs):
            called.append(True)

        monkeypatch.setattr(
            execute_agent.registry.get(MarketType.US_EQUITY),
            "place_order",
            fake_place,
        )

        event = TradeEvent(
            trace_id="x",
            event_type=EventType.RISK_APPROVED,
            stage=PipelineStage.RISK,
            symbol="AAPL",
            market=MarketType.US_EQUITY,
            payload={},
        )
        await execute_agent.handle(event)
        assert called == []

    @pytest.mark.asyncio
    async def test_blocks_tampered_committee_go_without_risk_approval(self, execute_agent, monkeypatch):
        placed = []

        class FakeAdapter:
            async def place_order(self, order):
                placed.append(order)
                from src.models.schemas import OrderResult

                return OrderResult(order_id="1", symbol="AAPL", status="filled", filled_price=100)

        monkeypatch.setattr(execute_agent.registry, "get", lambda m: FakeAdapter())
        monkeypatch.setattr("src.agents.execute.async_session", lambda: _NoDbSession())

        event = TradeEvent(
            trace_id="x",
            event_type=EventType.COMMITTEE_GO,
            stage=PipelineStage.EXECUTE,
            symbol="AAPL",
            market=MarketType.US_EQUITY,
            payload={
                "setup": {"direction": "LONG", "levels": {"entry": 100, "stop": 95, "target": 110}},
                "risk": {"approved": False, "position_size": 10},
                "decision": {"decision": "GO", "entry_confirmed": True},
                "capital_allocation_pct": 1.0,
            },
        )
        await execute_agent.handle(event)
        assert placed == []

    @pytest.mark.asyncio
    async def test_shadow_mode_never_submits_or_cleans_up(self, execute_agent, monkeypatch):
        monkeypatch.setattr("src.agents.execute.settings.order_submission_enabled", False)
        submitted = []
        closed = []

        class FakeAdapter:
            async def get_positions(self):
                return []

            async def get_quote(self, symbol):
                return _fresh_quote(symbol)

            async def place_order(self, order):
                submitted.append(order)
                raise AssertionError("shadow mode must not submit")

            async def close_position(self, symbol):
                closed.append(symbol)
                raise AssertionError("shadow mode has no broker entry to clean up")

        monkeypatch.setattr(execute_agent.registry, "get", lambda _market: FakeAdapter())
        monkeypatch.setattr("src.agents.execute.async_session", lambda: _NoDbSession())

        async def released(_trace_id, _session_factory):
            return True

        monkeypatch.setattr("src.agents.execute.release_daily_risk", released)
        await execute_agent.handle(committee_event("shadow-entry"))

        assert submitted == []
        assert closed == []

    @pytest.mark.asyncio
    async def test_unconfirmed_zero_fill_entry_never_liquidates_a_symbol(self, execute_agent, monkeypatch):
        from src.models.schemas import OrderResult

        monkeypatch.setattr("src.agents.execute.settings.order_submission_enabled", True)
        closed = []

        class FakeAdapter:
            async def get_positions(self):
                return []

            async def get_quote(self, symbol):
                return _fresh_quote(symbol)

            async def place_order(self, _order):
                return OrderResult(order_id="uncertain", symbol="AAPL", status="failed")

            async def close_position(self, symbol):
                closed.append(symbol)
                return OrderResult(order_id="cleanup", symbol=symbol, status="filled")

        monkeypatch.setattr(execute_agent.registry, "get", lambda _market: FakeAdapter())
        monkeypatch.setattr("src.agents.execute.async_session", lambda: _NoDbSession())

        await execute_agent.handle(committee_event("uncertain-entry"))

        assert closed == []

    @pytest.mark.asyncio
    async def test_fill_without_timestamp_is_quarantined_not_liquidated(
        self, execute_agent, monkeypatch
    ):
        from src.models.schemas import OrderResult

        monkeypatch.setattr("src.agents.execute.settings.order_submission_enabled", True)
        closed = []

        class FakeAdapter:
            async def get_positions(self):
                return []

            async def get_quote(self, symbol):
                return _fresh_quote(symbol)

            async def place_order(self, _order):
                return OrderResult(
                    order_id="missing-time",
                    symbol="AAPL",
                    status="filled",
                    filled_price=100,
                    filled_qty=10,
                    filled_at=None,
                )

            async def close_position(self, symbol):
                closed.append(symbol)
                return OrderResult(order_id="cleanup", symbol=symbol, status="filled")

        monkeypatch.setattr(execute_agent.registry, "get", lambda _market: FakeAdapter())
        monkeypatch.setattr("src.agents.execute.async_session", lambda: _NoDbSession())

        await execute_agent.handle(committee_event("missing-fill-time"))

        assert closed == []


def committee_event(trace_id: str) -> TradeEvent:
    return TradeEvent(
        trace_id=trace_id,
        event_type=EventType.COMMITTEE_GO,
        stage=PipelineStage.EXECUTE,
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        payload={
            "setup": {
                "direction": "LONG",
                "levels": {"entry": 100, "stop": 95, "target": 110},
            },
            "risk": {"approved": True, "position_size": 10},
            "decision": {"decision": "GO", "entry_confirmed": True},
            "capital_allocation_pct": 1.0,
        },
    )


class _NoDbSession:
    async def __aenter__(self):
        return _FakeSession()

    async def __aexit__(self, *args):
        pass


class _EmptyQuery:
    def scalars(self):
        return self

    def first(self):
        return None


class _FakeSession:
    def add(self, obj):
        pass

    async def execute(self, _query):
        return _EmptyQuery()

    async def commit(self):
        pass
