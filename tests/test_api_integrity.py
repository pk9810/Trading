import pytest
from fastapi import HTTPException

from src.api import app as api
from src.markets.alpaca.adapter import AlpacaAdapter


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
