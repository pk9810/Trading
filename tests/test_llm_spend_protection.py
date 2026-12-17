"""Kimi spend-cap and invalid-response fallback safety."""

import pytest

from src.llm.common import LLMResponse
from src.llm.kimi import KIMI


class TestKimiFallbackSafety:
    @pytest.mark.asyncio
    async def test_learn_agent_falls_back_when_capped(self, monkeypatch):
        from src.agents.learn import LearnAgent
        from src.bus.events import EventBus
        from src.models.schemas import EventType, MarketType, PipelineStage, TradeEvent

        monkeypatch.setattr("src.agents.learn.settings.callosum_api_key", "test-key")

        async def capped_complete(*args, **kwargs):
            return LLMResponse(text="", input_tokens=0, output_tokens=0, cost_usd=0, model=KIMI, capped=True)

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
        monkeypatch.setattr("src.committee.deliberate.settings.callosum_api_key", "test-key")

        async def capped_complete(*args, **kwargs):
            return LLMResponse(text="", input_tokens=0, output_tokens=0, cost_usd=0, model=KIMI, capped=True)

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
                model=KIMI,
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
                model=KIMI,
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
