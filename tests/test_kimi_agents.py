import json

import pytest

from src.agents.analysts.panel import AnalystPanel
from src.llm.common import LLMResponse
from src.models.schemas import AnalystReport, EventType, MarketType, PipelineStage, TradeEvent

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
