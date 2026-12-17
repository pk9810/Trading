"""LLM spend cap protection — must never exceed monthly budget."""

import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.llm.client import HAIKU, LLMResponse, _calc_cost, complete


@pytest.fixture(autouse=True)
def stub_legacy_anthropic_import(monkeypatch):
    """Keep legacy client tests mocked without importing the unused cloud SDK."""
    monkeypatch.setitem(sys.modules, "anthropic", MagicMock())


class TestSpendCapHardStop:
    @pytest.mark.asyncio
    async def test_blocks_call_when_cap_already_reached(self, monkeypatch):
        monkeypatch.setattr("src.llm.client.settings.anthropic_api_key", "sk-test")
        monkeypatch.setattr("src.llm.client.settings.llm_monthly_cap_usd", 5.0)

        async def capped_snapshot():
            return {"cap_reached": True, "spent_usd": 5.0}

        monkeypatch.setattr("src.llm.client.get_usage_snapshot", capped_snapshot)

        result = await complete("test prompt", purpose="test", model=HAIKU)
        assert result is not None
        assert result.capped is True
        assert result.text == ""

    @pytest.mark.asyncio
    async def test_blocks_call_that_would_exceed_cap(self, monkeypatch):
        monkeypatch.setattr("src.llm.client.settings.anthropic_api_key", "sk-test")
        monkeypatch.setattr("src.llm.client.settings.llm_monthly_cap_usd", 5.0)

        call_count = 0

        async def snapshot():
            nonlocal call_count
            call_count += 1
            return {"cap_reached": False, "spent_usd": 4.99}

        monkeypatch.setattr("src.llm.client.get_usage_snapshot", snapshot)

        mock_msg = MagicMock()
        mock_msg.usage.input_tokens = 500_000
        mock_msg.usage.output_tokens = 200_000
        mock_msg.content = [MagicMock(text='{"ok": true}')]

        mock_client = AsyncMock()
        mock_client.messages.create = AsyncMock(return_value=mock_msg)

        with patch("anthropic.AsyncAnthropic", return_value=mock_client):
            result = await complete("expensive call", purpose="test", model=HAIKU)

        assert result is not None
        assert result.capped is True
        cost = _calc_cost(HAIKU, 500_000, 200_000)
        assert 4.99 + cost > 5.0

    @pytest.mark.asyncio
    async def test_no_api_key_returns_none_without_calling(self, monkeypatch):
        monkeypatch.setattr("src.llm.client.settings.anthropic_api_key", "")
        result = await complete("test", purpose="test")
        assert result is None

    @pytest.mark.asyncio
    async def test_records_usage_on_successful_call(self, monkeypatch):
        monkeypatch.setattr("src.llm.client.settings.anthropic_api_key", "sk-test")
        monkeypatch.setattr("src.llm.client.settings.llm_monthly_cap_usd", 5.0)

        async def ok_snapshot():
            return {"cap_reached": False, "spent_usd": 0.0}

        monkeypatch.setattr("src.llm.client.get_usage_snapshot", ok_snapshot)

        recorded = []

        async def fake_record(model, inp, out, cost, purpose):
            recorded.append({"model": model, "cost": cost, "purpose": purpose})

        monkeypatch.setattr("src.llm.client._record_usage", fake_record)

        mock_msg = MagicMock()
        mock_msg.usage.input_tokens = 1000
        mock_msg.usage.output_tokens = 500
        mock_msg.content = [MagicMock(text="response")]

        mock_client = AsyncMock()
        mock_client.messages.create = AsyncMock(return_value=mock_msg)

        with patch("anthropic.AsyncAnthropic", return_value=mock_client):
            result = await complete("small call", purpose="learn_journal", model=HAIKU)

        assert result is not None
        assert result.capped is False
        assert len(recorded) == 1
        assert recorded[0]["purpose"] == "learn_journal"
        assert recorded[0]["cost"] < 5.0

    @pytest.mark.asyncio
    async def test_returns_claude_text_if_usage_record_fails(self, monkeypatch):
        monkeypatch.setattr("src.llm.client.settings.anthropic_api_key", "sk-test")
        monkeypatch.setattr("src.llm.client.settings.llm_monthly_cap_usd", 5.0)

        async def ok_snapshot():
            return {"cap_reached": False, "spent_usd": 0.0}

        monkeypatch.setattr("src.llm.client.get_usage_snapshot", ok_snapshot)

        async def boom(*args, **kwargs):
            raise TypeError("unsupported operand type(s) for +=: 'NoneType' and 'int'")

        monkeypatch.setattr("src.llm.client._record_usage", boom)

        mock_msg = MagicMock()
        mock_msg.usage.input_tokens = 100
        mock_msg.usage.output_tokens = 50
        mock_msg.content = [MagicMock(text='{"insights": "tighten stop"}')]

        mock_client = AsyncMock()
        mock_client.messages.create = AsyncMock(return_value=mock_msg)

        with patch("anthropic.AsyncAnthropic", return_value=mock_client):
            result = await complete("journal", purpose="learn_journal", model=HAIKU)

        assert result is not None
        assert result.capped is False
        assert "tighten stop" in result.text


class TestSpendCapFallbackSafety:
    @pytest.mark.asyncio
    async def test_learn_agent_falls_back_when_capped(self, monkeypatch):
        from src.agents.learn import LearnAgent
        from src.bus.events import EventBus
        from src.models.schemas import EventType, MarketType, PipelineStage, TradeEvent

        monkeypatch.setattr("src.agents.learn.settings.moonshot_api_key", "sk-test")

        async def capped_complete(*args, **kwargs):
            return LLMResponse(text="", input_tokens=0, output_tokens=0, cost_usd=0, model=HAIKU, capped=True)

        monkeypatch.setattr("src.llm.kimi.complete", capped_complete)
        monkeypatch.setattr("src.agents.learn.async_session", _mock_session)
        monkeypatch.setattr("src.agents.learn.LearnAgent._update_kpis", _noop_kpis)

        async def _noop_persist():
            return None

        monkeypatch.setattr("src.agents.learn.persist_rules", _noop_persist)

        agent = LearnAgent(EventBus())
        event = TradeEvent(
            trace_id="t1",
            event_type=EventType.TRADE_CLOSED,
            stage=PipelineStage.LEARN,
            symbol="AAPL",
            market=MarketType.US_EQUITY,
            payload={"pnl_pct": -2.0, "r_multiple": -1.0, "reason": "stop_hit"},
        )
        await agent.handle(event)

    @pytest.mark.asyncio
    async def test_committee_is_no_go_when_capped(self, committee, trade_event, monkeypatch):
        monkeypatch.setattr("src.committee.deliberate.settings.moonshot_api_key", "sk-test")

        async def capped_complete(*args, **kwargs):
            return LLMResponse(text="", input_tokens=0, output_tokens=0, cost_usd=0, model=HAIKU, capped=True)

        monkeypatch.setattr("src.llm.kimi.complete", capped_complete)

        decision = await committee._deliberate(
            trade_event,
            {"direction": "LONG", "levels": {"entry": 100, "stop": 95, "target": 110}},
            {"approved": True},
            [],
        )
        assert decision.decision == "NO_GO"
        assert decision.capital_allocation_pct == 0.0

    @pytest.mark.asyncio
    async def test_learn_journal_parses_fenced_json(self, monkeypatch):
        from src.agents.learn import LearnAgent
        from src.bus.events import EventBus
        from src.models.schemas import EventType, MarketType, PipelineStage, TradeEvent

        async def fenced_complete(*args, **kwargs):
            return LLMResponse(
                text='```json\n{"what_worked":"","what_failed":"late entry","setup_valid":false,"risk_rules_worked":true,"insights":"Wait for a pullback with confirmed follow-through before another entry."}\n```',
                input_tokens=10,
                output_tokens=20,
                cost_usd=0.001,
                model=HAIKU,
            )

        monkeypatch.setattr("src.llm.kimi.complete", fenced_complete)
        agent = LearnAgent(EventBus())
        event = TradeEvent(
            trace_id="t1",
            event_type=EventType.TRADE_CLOSED,
            stage=PipelineStage.LEARN,
            symbol="TG",
            market=MarketType.US_EQUITY,
            payload={},
        )
        out = await agent._llm_journal(event, -0.87, -0.1, "target_hit")
        assert out["insights"] == "Wait for a pullback with confirmed follow-through before another entry."
        assert out["what_failed"] == "late entry"

    @pytest.mark.asyncio
    async def test_learn_journal_rejects_unstructured_prose(self, monkeypatch):
        from src.agents.learn import LearnAgent
        from src.bus.events import EventBus
        from src.models.schemas import EventType, MarketType, PipelineStage, TradeEvent

        async def prose_complete(*args, **kwargs):
            return LLMResponse(
                text="Stop was too tight versus the spread.",
                input_tokens=10,
                output_tokens=20,
                cost_usd=0.001,
                model=HAIKU,
            )

        monkeypatch.setattr("src.llm.kimi.complete", prose_complete)
        agent = LearnAgent(EventBus())
        event = TradeEvent(
            trace_id="t1",
            event_type=EventType.TRADE_CLOSED,
            stage=PipelineStage.LEARN,
            symbol="TG",
            market=MarketType.US_EQUITY,
            payload={},
        )
        out = await agent._llm_journal(event, -0.87, -0.1, "target_hit")
        assert "Stop was too tight" not in out["insights"]
        assert "TG" in out["insights"]


def _mock_session():
    return _NoDbSession()


async def _noop_kpis(self, session):
    return None


class _NoDbSession:
    async def __aenter__(self):
        return _FakeSession()

    async def __aexit__(self, *args):
        pass


class _FakeSession:
    def add(self, obj):
        pass

    async def commit(self):
        pass

    async def execute(self, query):
        return _EmptyResult()


class _EmptyResult:
    def scalars(self):
        return self

    def all(self):
        return []

    def scalar_one_or_none(self):
        return None
