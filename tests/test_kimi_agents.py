import json
from datetime import UTC, datetime, timedelta

import pytest

from src.agents.analysts.panel import AnalystPanel
from src.llm.common import LLMResponse
from src.models.db import AgentMemo
from src.models.schemas import AnalystReport, Bar, EventType, MarketType, PipelineStage, TradeEvent

ROLES = ("news", "fundamental", "technical", "quant")


def _reports():
    return [
        AnalystReport(role=role, summary=f"Deterministic {role} evidence", points=["Observed fact"])
        for role in ROLES
    ]


def _analyst_payload():
    return {
        role: {
            "stance": "neutral",
            "confidence": 0.5,
            "summary": f"{role} analysis uses only supplied evidence.",
            "points": [f"{role} evidence point {i}" for i in range(4)],
        }
        for role in ROLES
    }


def _response(payload):
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return LLMResponse(text, 100, 100, 0.001, "kimi-k3.1:nvidia-b300")


@pytest.mark.asyncio
async def test_kimi_analyst_enrichment_replaces_all_valid_desks(monkeypatch):
    completion_budgets = []

    async def complete(*args, **kwargs):
        completion_budgets.append(kwargs["max_tokens"])
        return _response(_analyst_payload())

    monkeypatch.setattr("src.llm.kimi.complete", complete)
    panel = AnalystPanel(None, None)
    enriched = await panel._llm_enrich("AAPL", {"levels": {"entry": 100}}, _reports(), [])
    assert [r.role for r in enriched] == list(ROLES)
    assert all(r.summary.endswith("supplied evidence.") for r in enriched)
    assert all(len(r.points) == 4 for r in enriched)
    assert completion_budgets == [2400]


@pytest.mark.asyncio
async def test_kimi_analyst_exception_keeps_deterministic_fallback(monkeypatch):
    async def complete(*args, **kwargs):
        raise TimeoutError("model unavailable")

    monkeypatch.setattr("src.llm.kimi.complete", complete)
    panel = AnalystPanel(None, None)
    assert await panel._llm_enrich("AAPL", {}, _reports(), []) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mutation", ["missing_role", "bad_stance", "bad_confidence", "string_confidence", "too_few_points"]
)
async def test_kimi_analyst_enrichment_rejects_invalid_schema(monkeypatch, mutation):
    payload = _analyst_payload()
    if mutation == "missing_role":
        del payload["quant"]
    elif mutation == "bad_stance":
        payload["news"]["stance"] = "very-bullish"
    elif mutation == "bad_confidence":
        payload["news"]["confidence"] = 2
    elif mutation == "string_confidence":
        payload["news"]["confidence"] = "0.5"
    else:
        payload["news"]["points"] = ["only one"]

    async def complete(*args, **kwargs):
        return _response(payload)

    monkeypatch.setattr("src.llm.kimi.complete", complete)
    panel = AnalystPanel(None, None)
    assert await panel._llm_enrich("AAPL", {}, _reports(), []) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("sector", ["Technology", None])
async def test_panel_enriches_only_sector_eligible_setups_without_changing_live_event(
    monkeypatch, sector
):
    now = datetime.now(UTC).replace(microsecond=0)
    bars = [
        Bar(
            timestamp=now - timedelta(hours=29 - index),
            open=100 + index * 0.1,
            high=101 + index * 0.1,
            low=99 + index * 0.1,
            close=100.5 + index * 0.1,
            volume=1_000_000 + index * 1000,
        )
        for index in range(30)
    ]

    class Adapter:
        async def get_bars(self, *args, **kwargs):
            return bars

    class Registry:
        def get(self, _market):
            return Adapter()

    class Session:
        def __init__(self):
            self.added = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        def add(self, item):
            self.added.append(item)

        async def execute(self, _query):
            class Result:
                def scalars(self):
                    return self

                def first(self):
                    return None

            return Result()

        async def commit(self):
            pass

    session = Session()
    published = []
    monkeypatch.setattr("src.agents.analysts.panel.async_session", lambda: session)
    monkeypatch.setattr("src.agents.analysts.panel.settings.callosum_api_key", "test-key")

    async def no_news(_adapter, _symbol):
        return []

    async def fake_publish(_bus, **kwargs):
        published.append(kwargs)

    monkeypatch.setattr("src.agents.analysts.panel.publish_stage_event", fake_publish)
    panel = AnalystPanel(Registry(), None)
    monkeypatch.setattr(panel.news, "fetch", no_news)

    enrich_calls = []

    async def enrich(_symbol, _setup, reports, _articles):
        enrich_calls.append(True)
        return [
            AnalystReport(
                role=report.role,
                stance="bullish",
                confidence=0.7,
                summary=f"Enriched {report.role} uses supplied evidence.",
                points=[f"Enriched {report.role} point {index}" for index in range(4)],
            )
            for report in reports
        ]

    monkeypatch.setattr(panel, "_llm_enrich", enrich)
    setup = {
        "symbol": "AAPL",
        "market": "us_equity",
        "direction": "LONG",
        "scores": {"trend": 20, "momentum": 15, "volume": 12, "catalyst": 8, "risk": 11},
        "levels": {"entry": 103.45, "stop": 101.45, "target": 106.45, "timeframe": "1H"},
        "sector": sector,
        "confidence": "high",
        "memo": "Scored 66/100.",
        "context": {"structure": "uptrend"},
    }
    event = TradeEvent(
        trace_id="panel-shadow",
        event_type=EventType.SETUP_SCORED,
        stage=PipelineStage.ANALYZE,
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        payload={"setup": setup, "total_score": 66},
    )

    await panel.handle(event)

    memos = [item for item in session.added if isinstance(item, AgentMemo)]
    assert len(memos) == 6
    news = next(memo for memo in memos if memo.stage == "news")
    if sector == "Technology":
        assert enrich_calls == [True]
        assert all("shadow_deterministic" in memo.payload for memo in memos)
        assert news.payload["summary"] == "Enriched news uses supplied evidence."
        assert news.payload["shadow_deterministic"]["summary"] != news.payload["summary"]
        assert news.payload["shadow_setup"] == setup
        assert news.payload["shadow_analyst_llm_seconds"] >= 0
        assert "analyst_llm_skipped" not in news.payload
    else:
        assert enrich_calls == []
        assert all("shadow_deterministic" not in memo.payload for memo in session.added)
        assert news.payload["summary"] == "No recent news found for AAPL."
        assert news.payload["analyst_llm_skipped"] == "candidate_sector_unavailable"
    live_analysts = published[0]["payload"]["analysts"]
    assert published[0]["event_type"] == EventType.ANALYSTS_READY
    assert live_analysts["news"]["summary"] == news.payload["summary"]
    assert all(
        not key.startswith("shadow_") and key != "analyst_llm_skipped"
        for report in live_analysts.values()
        for key in report
    )


@pytest.mark.asyncio
async def test_kimi_journal_is_structured_and_receives_chart_context(monkeypatch):
    from src.agents.learn import LearnAgent

    prompts = []

    async def complete(prompt, **kwargs):
        prompts.append(prompt)
        return _response(
            {
                "what_worked": "The predefined stop contained the loss.",
                "what_failed": "Volume did not confirm the entry.",
                "setup_valid": False,
                "risk_rules_worked": True,
                "insights": "This AAPL breakout entry lacked follow-through volume on the supplied hourly chart.",
            }
        )

    monkeypatch.setattr("src.llm.kimi.complete", complete)
    event = TradeEvent(
        trace_id="journal-1",
        event_type=EventType.TRADE_CLOSED,
        stage=PipelineStage.LEARN,
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        payload={"exit_price": 99},
        agent_memo="Trade closed at stop",
    )
    journal = await LearnAgent(None)._llm_journal(
        event, -1.0, -0.5, "stop_hit", 100, 98, 104, "LONG", {"rel_vol": 0.7}
    )
    assert journal["setup_valid"] is False
    assert "follow-through" in journal["insights"]
    assert "rel_vol" in prompts[0]


@pytest.mark.asyncio
async def test_kimi_journal_exception_uses_factual_fallback(monkeypatch):
    from src.agents.learn import LearnAgent

    async def complete(*args, **kwargs):
        raise TimeoutError("model unavailable")

    monkeypatch.setattr("src.llm.kimi.complete", complete)
    event = TradeEvent(
        trace_id="journal-error",
        event_type=EventType.TRADE_CLOSED,
        stage=PipelineStage.LEARN,
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        payload={},
    )
    journal = await LearnAgent(None)._llm_journal(event, -1.0, -0.5, "stop_hit")
    assert "AAPL" in journal["insights"]
    assert journal["risk_rules_worked"] is True


@pytest.mark.asyncio
async def test_kimi_journal_rejects_string_booleans(monkeypatch):
    from src.agents.learn import LearnAgent

    async def complete(*args, **kwargs):
        return _response(
            {
                "what_worked": "",
                "what_failed": "Entry failed",
                "setup_valid": "false",
                "risk_rules_worked": True,
                "insights": "This specific entry did not receive volume confirmation before the stop.",
            }
        )

    monkeypatch.setattr("src.llm.kimi.complete", complete)
    event = TradeEvent(
        trace_id="journal-2",
        event_type=EventType.TRADE_CLOSED,
        stage=PipelineStage.LEARN,
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        payload={},
    )
    journal = await LearnAgent(None)._llm_journal(event, -1.0, -0.5, "stop_hit")
    assert isinstance(journal["setup_valid"], bool)
    assert "AAPL" in journal["insights"]
