from datetime import datetime

import pytest
from fastapi import HTTPException

from src.api import app as api
from src.markets.alpaca.adapter import AlpacaAdapter
from src.models.db import AgentMemo


@pytest.mark.asyncio
async def test_pnl_returns_503_without_authoritative_alpaca_ledger(monkeypatch):
    monkeypatch.setattr(api.registry, "get", lambda _market: object())

    with pytest.raises(HTTPException) as error:
        await api.pnl_summary()

    assert error.value.status_code == 503
    assert "No authoritative broker ledger" in error.value.detail


@pytest.mark.asyncio
async def test_pnl_broker_failure_does_not_query_database_or_substitute_estimate(monkeypatch):
    adapter = AlpacaAdapter()

    async def unavailable():
        raise RuntimeError("broker offline")

    async def database_must_not_be_used():
        raise AssertionError("database PnL fallback is forbidden")

    monkeypatch.setattr(adapter, "get_pnl_snapshot", unavailable)
    monkeypatch.setattr(api.registry, "get", lambda _market: adapter)
    monkeypatch.setattr(api, "async_session", database_must_not_be_used)

    with pytest.raises(HTTPException) as error:
        await api.pnl_summary()

    assert error.value.status_code == 503
    assert "no database estimate was substituted" in error.value.detail
    await adapter.close()


@pytest.mark.asyncio
async def test_health_reports_shadow_mode_explicitly(monkeypatch):
    monkeypatch.setattr(api.settings, "order_submission_enabled", False)

    result = await api.health()

    assert result["mode"] == "paper"
    assert result["execution_mode"] == "shadow"
    assert result["order_submission_enabled"] is False


def test_dashboard_keeps_pnl_unavailable_instead_of_displaying_zeroes():
    html = api.DASHBOARD_HTML

    assert "if (!r.ok) throw new Error" in html
    assert "fetchJSON('/api/pnl').catch(() => null)" in html
    assert "const pnlSnapshot = validPnlSnapshot(pnl) ? pnl : null" in html
    assert "['profit', 'loss', 'net', 'wins', 'losses', 'trades']" in html
    assert "finiteNumber(value.unrealized)" in html
    assert "const n = Number(v) || 0" not in html
    assert "pnl.daily || {}" not in html
    assert "<h3>PnL unavailable</h3>" in html
    assert "No estimate or zero-value substitute is shown" in html


def test_dashboard_does_not_turn_empty_learning_samples_into_performance():
    html = api.DASHBOARD_HTML

    assert "const hasTradeEvidence = Number.isSafeInteger(tradesAnalyzed) && tradesAnalyzed > 0" in html
    assert "const hasRecentEvidence = Number.isSafeInteger(recentTrades) && recentTrades > 0" in html
    assert "'Insufficient evidence'" in html
    assert "${learning.win_rate}%" not in html
    assert "${learning.expectancy}R" not in html
    assert "${learning.recent_win_rate || 0}% win rate" not in html


def test_dashboard_distinguishes_uncapped_llm_usage_from_a_zero_budget():
    html = api.DASHBOARD_HTML

    assert "const llmUncapped = !llm.hard_cap_enforced;" in html
    assert "Unlimited by application" in html
    assert "ACTIVE · NO APP CAP" in html
    assert "!llmUncapped && llm.cap_reached" in html


def test_dashboard_does_not_call_a_committee_decision_an_execution():
    html = api.DASHBOARD_HTML

    assert "COMMITTEE ${pipeline.committee_decisions || 0} · EXECUTE ${pipeline.execution_events || 0}" in html
    assert "const STAGES = ['SCAN','ANALYZE','ANALYSTS','SETUP','RISK','PAPER TRADE'" not in html


def test_dashboard_has_responsive_mobile_layout_and_scrollable_tables():
    html = api.DASHBOARD_HTML

    assert '<meta name="viewport" content="width=device-width, initial-scale=1.0">' in html
    assert "@media (max-width: 800px)" in html
    assert "@media (max-width: 640px)" in html
    assert ".grid, .desk-grid { grid-template-columns: minmax(0, 1fr); }" in html
    assert ".pnl-grid, .case-grid { grid-template-columns: minmax(0, 1fr); gap: 10px; }" in html
    assert ".funnel { flex-direction: column; align-items: stretch; gap: 8px; }" in html
    assert ".header { padding: 12px; margin-bottom: 12px; flex-direction: column;" in html
    assert html.count('class="table-wrap"') == 2
    assert "overflow-x: auto" in html
    assert "-webkit-overflow-scrolling: touch" in html


@pytest.mark.asyncio
async def test_analysis_feed_exposes_recent_rejections_and_selection_paths(monkeypatch):
    created_at = datetime(2026, 12, 18, 13, 50)
    analyses = [
        AgentMemo(
            trace_id="score-trace",
            stage="analyze",
            symbol="NEW",
            market="us_equity",
            memo="REJECTED: Composite score 54 below required 60",
            payload={
                "status": "below_threshold",
                "total_score": 54,
                "scores": {"trend": 25},
                "direction": "LONG",
                "rejection_reason": "Composite score 54 below required 60",
                "latest_bar_at": "2026-12-18T13:00:00+00:00",
            },
            created_at=created_at,
        ),
        AgentMemo(
            trace_id="data-trace",
            stage="analyze",
            symbol="QUIET",
            market="us_equity",
            memo="REJECTED: current analysis data unavailable",
            payload={"status": "data_rejected", "rejection_reason": "stale bars"},
            created_at=created_at,
        ),
    ]
    research = [
        AgentMemo(
            trace_id="score-trace",
            stage="research",
            symbol="NEW",
            market="us_equity",
            memo="Universe rotation",
            payload={"selection_reason": "universe_rotation"},
        ),
        AgentMemo(
            trace_id="data-trace",
            stage="research",
            symbol="QUIET",
            market="us_equity",
            memo="Flagged mover",
            payload={"selection_reason": "mover"},
        ),
    ]

    class Result:
        def __init__(self, rows):
            self.rows = rows

        def scalars(self):
            return self

        def all(self):
            return self.rows

    class Session:
        def __init__(self):
            self.results = iter([Result(analyses), Result(research)])

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def execute(self, _query):
            return next(self.results)

    monkeypatch.setattr(api, "async_session", Session)

    result = await api.analysis_feed(limit=40)

    assert result[0]["symbol"] == "NEW"
    assert result[0]["selection_reason"] == "universe_rotation"
    assert result[0]["total_score"] == 54
    assert result[0]["latest_bar_at"] == "2026-12-18T13:00:00+00:00"
    assert result[1]["status"] == "data_rejected"
    assert result[1]["selection_reason"] == "mover"
    assert result[1]["total_score"] is None


@pytest.mark.asyncio
async def test_decision_feed_exposes_downstream_reasons_without_internal_payload(monkeypatch):
    created_at = datetime(2026, 12, 18, 14, 45)
    decisions = [
        AgentMemo(
            trace_id="bb-trace",
            stage="risk",
            symbol="BB",
            market="us_equity",
            memo="Risk Engine: REJECTED. Example violation",
            payload={
                "approved": False,
                "violations": ["Example violation"],
                "position_size": 0,
                "risk_amount": 0,
                "risk_pct": 0,
                "exposure_pct": 0,
                "internal_field": "must not be exposed",
            },
            created_at=created_at,
        ),
        AgentMemo(
            trace_id="bb-trace",
            stage="backtest",
            symbol="BB",
            market="us_equity",
            memo="Historical data integrity PASSED",
            payload={"passed": True, "sample_size": 120},
            created_at=created_at,
        ),
    ]

    class Result:
        def scalars(self):
            return self

        def all(self):
            return decisions

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def execute(self, _query):
            return Result()

    monkeypatch.setattr(api, "async_session", Session)
    result = await api.decision_feed(limit=40, symbol="bb")

    assert result[0]["trace_id"] == "bb-trace"
    assert result[0]["details"]["approved"] is False
    assert result[0]["details"]["violations"] == ["Example violation"]
    assert "internal_field" not in result[0]["details"]
    assert result[1]["details"] == {"passed": True, "sample_size": 120}
