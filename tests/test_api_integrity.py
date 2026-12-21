from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from sqlalchemy.dialects import postgresql

from src.api import app as api
from src.markets.alpaca.adapter import AlpacaAdapter
from src.models.db import AgentMemo


@pytest.mark.asyncio
async def test_active_trades_include_reconcile_and_isolate_quote_failures(monkeypatch):
    from src.models.db import TradeRecord

    rows = [
        TradeRecord(
            trace_id="open-trace",
            symbol="AAPL",
            market="us_equity",
            direction="LONG",
            entry_price=100.0,
            stop_loss=95.0,
            target_price=110.0,
            quantity=1,
            status="open",
        ),
        TradeRecord(
            trace_id="reconcile-trace",
            symbol="NVDA",
            market="us_equity",
            direction="LONG",
            entry_price=200.0,
            stop_loss=190.0,
            target_price=220.0,
            quantity=1,
            status="reconcile",
        ),
    ]
    queries = []

    class Result:
        def __init__(self, values=()):
            self.values = list(values)

        def scalars(self):
            return self

        def all(self):
            return self.values

        def scalar_one_or_none(self):
            return None

    class Session:
        def __init__(self):
            self.results = iter([Result(rows), Result(), Result(), Result(), Result()])

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def execute(self, query):
            queries.append(query)
            return next(self.results)

    class Adapter:
        async def get_quote(self, symbol):
            if symbol == "NVDA":
                raise RuntimeError("quote unavailable")
            return SimpleNamespace(price=105.0)

    monkeypatch.setattr(api, "async_session", Session)
    monkeypatch.setattr(api.registry, "get", lambda _market: Adapter())

    result = await api.active_trades()

    trades_query = queries[0].compile(
        dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}
    )
    assert "trades.status IN ('open', 'reconcile')" in str(trades_query)
    assert [trade["status"] for trade in result] == ["open", "reconcile"]
    assert result[0]["current"] == 105.0
    assert result[0]["pnl_pct"] == 5.0
    assert result[1]["current"] is None
    assert result[1]["pnl_pct"] is None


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


@pytest.mark.asyncio
async def test_web_startup_uses_read_only_restore_and_isolates_learning_failure(monkeypatch):
    calls = []
    init_db = AsyncMock(side_effect=lambda: calls.append("init_db"))
    connect = AsyncMock(side_effect=lambda: calls.append("bus.connect"))
    restore_rules = AsyncMock(side_effect=RuntimeError("learning state unavailable"))
    monkeypatch.setattr(api, "init_db", init_db)
    monkeypatch.setattr(api.bus, "connect", connect)
    monkeypatch.setattr("src.learning.adaptive.restore_rules", restore_rules)

    await api.startup()

    init_db.assert_awaited_once_with()
    restore_rules.assert_awaited_once_with(persist_replay=False)
    connect.assert_awaited_once_with()
    assert calls == ["init_db", "bus.connect"]


@pytest.mark.asyncio
async def test_pipeline_reports_reconcile_positions_and_execution_settings(monkeypatch):
    scalar_queries = []

    class MemoResult:
        def all(self):
            return []

    class Session:
        def __init__(self):
            self.scalars = iter([0, 2, 0, None])

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def scalar(self, query):
            scalar_queries.append(query)
            return next(self.scalars)

        async def execute(self, _query):
            return MemoResult()

    monkeypatch.setattr(api, "async_session", Session)
    monkeypatch.setattr(api.settings, "order_submission_enabled", False)

    result = await api.pipeline_status()

    open_trades_query = scalar_queries[1].compile(
        dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}
    )
    assert "trades.status IN ('open', 'reconcile')" in str(open_trades_query)
    assert result["counts"]["monitor"] == 2
    assert result["execution_mode"] == "shadow"
    assert result["order_submission_enabled"] is False


@pytest.mark.parametrize("endpoint", [api.scan_feed, api.top_setups, api.analyst_desk])
@pytest.mark.parametrize(("requested", "expected"), [(0, 1), (1000, 200)])
@pytest.mark.asyncio
async def test_dashboard_list_limits_are_clamped(monkeypatch, endpoint, requested, expected):
    queries = []

    class EmptyResult:
        def scalars(self):
            return self

        def all(self):
            return []

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def execute(self, query):
            queries.append(query)
            return EmptyResult()

    monkeypatch.setattr(api, "async_session", Session)

    assert await endpoint(limit=requested) == []

    compiled = queries[0].compile(dialect=postgresql.dialect())
    limit_key = next(key for key in compiled.params if key.startswith("param_"))
    assert compiled.params[limit_key] == expected


def test_dashboard_day_bounds_follow_the_new_york_date():
    # 04:59 UTC is still 23:59 on December 20 in New York (EST).
    start, end = api._dashboard_day_bounds(datetime(2026, 12, 21, 4, 59, tzinfo=UTC))

    assert start == datetime(2026, 12, 20, 5, 0)
    assert end == datetime(2026, 12, 21, 5, 0)


@pytest.mark.asyncio
async def test_dashboard_daily_sections_exclude_previous_and_future_dates(monkeypatch):
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from src.models.db import Base, TradeSetupRecord

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    factory = async_sessionmaker(engine, expire_on_commit=False)
    day_start = datetime(2026, 12, 21, 5, 0)
    day_end = datetime(2026, 12, 22, 5, 0)
    monkeypatch.setattr(api, "_dashboard_day_bounds", lambda: (day_start, day_end))
    monkeypatch.setattr(api, "async_session", factory)

    def setup(trace_id, symbol, created_at):
        return TradeSetupRecord(
            trace_id=trace_id,
            symbol=symbol,
            market="us_equity",
            direction="LONG",
            total_score=100,
            scores={},
            entry=10,
            stop=9,
            target=12,
            timeframe="1H",
            status="scored",
            created_at=created_at,
        )

    def memo(trace_id, symbol, created_at):
        return AgentMemo(
            trace_id=trace_id,
            stage="news",
            symbol=symbol,
            market="us_equity",
            memo=symbol,
            payload={"stance": "neutral"},
            created_at=created_at,
        )

    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        async with factory() as session:
            session.add_all(
                [
                    setup("old-setup", "OLD", datetime(2026, 12, 21, 4, 59, 59)),
                    setup("today-setup", "TODAY", day_start),
                    setup("future-setup", "FUTURE", day_end),
                    memo("old-memo", "OLD", datetime(2026, 12, 21, 4, 59, 59)),
                    memo("today-memo", "TODAY", day_start),
                    memo("future-memo", "FUTURE", day_end),
                ]
            )
            await session.commit()

        setups = await api.top_setups()
        analysts = await api.analyst_desk()

        assert [row["symbol"] for row in setups] == ["TODAY"]
        assert [row["symbol"] for row in analysts] == ["TODAY"]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_learning_snapshot_uses_read_only_durable_restore(monkeypatch):
    restore_calls = []

    async def restore_rules(*, persist_replay=True):
        restore_calls.append(persist_replay)

    class EmptyResult:
        def scalar_one_or_none(self):
            return None

        def scalars(self):
            return self

        def all(self):
            return []

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def execute(self, _query):
            return EmptyResult()

    monkeypatch.setattr("src.learning.adaptive.restore_rules", restore_rules)
    monkeypatch.setattr("src.agents.learn.async_session", Session)

    result = await api.learning_snapshot()

    assert restore_calls == [False]
    assert result["trades_analyzed"] == 0
    assert result["journals"] == []


def test_dashboard_keeps_pnl_unavailable_instead_of_displaying_zeroes():
    html = api.DASHBOARD_HTML

    assert "if (!r.ok) throw new Error" in html
    assert "loadSection('/api/pnl', pnl => {" in html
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


def test_dashboard_does_not_overlap_automatic_refreshes():
    html = api.DASHBOARD_HTML

    assert "if (refreshInFlight) return;" in html
    assert "await refreshDashboard();" in html
    assert "console.error('Dashboard refresh failed', error);" in html
    assert "finally {\n    refreshInFlight = false;" in html


def test_dashboard_bounds_requests_and_isolates_section_failures():
    html = api.DASHBOARD_HTML

    assert "const FETCH_TIMEOUT_MS = 8000;" in html
    assert "const controller = new AbortController();" in html
    assert "setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS)" in html
    assert "fetch(url, {signal: controller.signal})" in html
    assert "clearTimeout(timeout);" in html
    assert html.count("loadSection('/api/") == 10
    assert "return loadSection(researchAnalysisUrl(), research => {" in html
    assert "updateRefreshHealth(await Promise.all(sections));" in html
    assert "console.error(`Dashboard section failed: ${url}`, error);" in html
    assert "finiteNumber(t.current) ? Number(t.current).toFixed(2) : 'unavailable'" in html
    assert "finiteNumber(t.pnl_pct) ? fmtPct(Number(t.pnl_pct)) : 'unavailable'" in html


def test_dashboard_refresh_health_uses_last_full_success_not_last_attempt():
    html = api.DASHBOARD_HTML

    assert '<span id="refresh-status">STARTING</span>' in html
    assert "if (fullSuccess) lastSuccessfulRefresh = new Date();" in html
    assert "`DEGRADED · ${succeeded}/${results.length} SECTIONS`" in html
    assert ": 'STALE');" in html
    assert "(fullSuccess ? 'UPDATED: ' : 'LAST FULL UPDATE: ') + stamp" in html
    assert '<span class="status-dot"></span>ACTIVE</div>' not in html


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
    assert html.count('class="table-wrap"') == 3
    assert "overflow-x: auto" in html
    assert "-webkit-overflow-scrolling: touch" in html


def test_dashboard_research_analysis_tab_shows_actual_execution_fields():
    html = api.DASHBOARD_HTML

    assert 'id="overview-tab"' in html
    assert 'id="research-tab"' in html
    assert '>Research Analysis</button>' in html
    assert 'id="research-view" class="view" role="tabpanel"' in html
    assert '<select id="research-period">' in html
    assert '<option value="day" selected>Today</option>' in html
    assert '<option value="week">This Week</option>' in html
    assert '<option value="month">This Month</option>' in html
    assert '<option value="date">Specific Date</option>' in html
    assert '<input type="date" id="research-date"' in html
    assert "loadSection(researchAnalysisUrl(), research => {" in html
    assert "params.set('date', researchDate.value)" in html
    assert "<th>Company Name</th><th>Type</th><th>Side</th>" in html
    assert "<th>Entry Price</th><th>Exit Price</th>" in html
    assert "<th>Exit Price</th><th>Net P/L / Unit</th><th>Aggregate Net P/L</th>" in html
    assert "fmtUsd(t.net_pnl_per_unit, true, 4)" in html
    assert "fmtUsd(t.aggregate_net_pnl, true)" in html
    assert "<th>Executed Qty</th><th>Remaining</th><th>Status</th>" in html
    assert "<th>Executed At (UTC)</th><th>Exited At (UTC)</th>" in html
    assert "fmtPrice(t.exit_price)" in html
    assert "fmtUtc(t.exited_at)" in html
    assert "Original fill quantities and UTC execution times" in html
    assert "const researchValid = research && Array.isArray(research.trades)" in html
    assert "No executed paper trades in selected range" in html


@pytest.mark.asyncio
async def test_research_analysis_uses_actual_fills_and_original_quantities(monkeypatch):
    from src.models.db import TradeRecord
    from src.models.schemas import MarketType, SymbolMeta

    opened_long = datetime(2026, 12, 18, 14, 30, 15)
    opened_short = datetime(2026, 12, 17, 19, 45, 2)
    rows = [
        TradeRecord(
            trace_id="long-fill",
            symbol="AAPL",
            market="us_equity",
            direction="LONG",
            entry_price=201.235,
            stop_loss=195.0,
            target_price=210.0,
            quantity=5,
            initial_quantity=12,
            status="open",
            realized_pnl=40.0,
            opened_at=opened_long,
        ),
        TradeRecord(
            trace_id="short-fill",
            symbol="NVDA",
            market="us_equity",
            direction="SHORT",
            entry_price=177.5,
            stop_loss=182.0,
            target_price=168.0,
            quantity=2.5,
            initial_quantity=None,
            status="closed",
            exit_price=171.25,
            realized_pnl=-16.25,
            opened_at=opened_short,
            closed_at=datetime(2026, 12, 17, 20, 15, 3),
        ),
        TradeRecord(
            trace_id="unknown-name-fill",
            symbol="NEW",
            market="us_equity",
            direction="LONG",
            entry_price=25.0,
            stop_loss=24.0,
            target_price=27.0,
            quantity=3,
            initial_quantity=3,
            status="closed",
            opened_at=datetime(2026, 12, 16, 16, 0),
        ),
    ]

    class Result:
        def scalars(self):
            return self

        def all(self):
            return rows

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def execute(self, _query):
            return Result()

    class Adapter:
        async def get_universe(self):
            return [
                SymbolMeta(
                    symbol="AAPL",
                    market=MarketType.US_EQUITY,
                    name="Apple Inc.",
                ),
                SymbolMeta(
                    symbol="NVDA",
                    market=MarketType.US_EQUITY,
                    name="NVIDIA Corp.",
                ),
            ]

    monkeypatch.setattr(api, "async_session", Session)
    monkeypatch.setattr(api.registry, "get", lambda _market: Adapter())

    result = await api.research_analysis(limit=100)

    assert result["as_of"].endswith("+00:00")
    assert result["trades"][0] == {
        "trace_id": "long-fill",
        "symbol": "AAPL",
        "equity_name": "Apple Inc.",
        "market": "us_equity",
        "direction": "LONG",
        "entry_price": 201.235,
        "exit_price": None,
        "net_pnl_per_unit": None,
        "aggregate_net_pnl": None,
        "quantity": 12,
        "remaining_quantity": 5,
        "status": "open",
        "executed_at": "2026-12-18T14:30:15+00:00",
        "exited_at": "",
    }
    assert result["trades"][1]["direction"] == "SHORT"
    assert result["trades"][1]["entry_price"] == 177.5
    assert result["trades"][1]["exit_price"] == 171.25
    assert result["trades"][1]["net_pnl_per_unit"] == -6.5
    assert result["trades"][1]["aggregate_net_pnl"] == -16.25
    assert result["trades"][1]["quantity"] == 2.5
    assert result["trades"][1]["executed_at"] == "2026-12-17T19:45:02+00:00"
    assert result["trades"][1]["exited_at"] == "2026-12-17T20:15:03+00:00"
    assert result["trades"][2]["equity_name"] is None
    assert result["trades"][2]["net_pnl_per_unit"] is None
    assert result["trades"][2]["aggregate_net_pnl"] is None


def test_research_analysis_ranges_follow_new_york_calendar_dates():
    now = datetime(2026, 12, 23, 18, 0, tzinfo=UTC)

    day = api._research_analysis_bounds("day", None, now)
    week = api._research_analysis_bounds("week", None, now)
    month = api._research_analysis_bounds("month", None, now)
    historical = api._research_analysis_bounds("date", "2026-12-18", now)

    assert day[:2] == (datetime(2026, 12, 23, 5, 0), datetime(2026, 12, 24, 5, 0))
    assert week[:2] == (datetime(2026, 12, 21, 5, 0), datetime(2026, 12, 28, 5, 0))
    assert month[:2] == (datetime(2026, 12, 1, 5, 0), datetime(2027, 1, 1, 5, 0))
    assert historical[:2] == (
        datetime(2026, 12, 18, 5, 0),
        datetime(2026, 12, 19, 5, 0),
    )
    assert day[2] == "Today (NY) · 2026-12-23"
    assert historical[2] == "Selected date (NY) · 2026-12-18"


@pytest.mark.asyncio
async def test_research_analysis_rejects_invalid_ranges():
    with pytest.raises(HTTPException) as invalid_period:
        await api.research_analysis(period="year")
    with pytest.raises(HTTPException) as invalid_date:
        await api.research_analysis(period="date", date="2026-2-01")

    assert invalid_period.value.status_code == 400
    assert invalid_date.value.status_code == 400


@pytest.mark.asyncio
async def test_research_analysis_filters_actual_entry_dates(monkeypatch):
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from src.models.db import Base, TradeRecord

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(api, "async_session", factory)
    monkeypatch.setattr(api, "trade_date", lambda _now=None: "2026-12-23")

    class Adapter:
        async def get_universe(self):
            return []

    monkeypatch.setattr(api.registry, "get", lambda _market: Adapter())

    def trade(trace_id, symbol, opened_at):
        return TradeRecord(
            trace_id=trace_id,
            symbol=symbol,
            market="us_equity",
            direction="LONG",
            entry_price=10,
            stop_loss=9,
            target_price=12,
            quantity=1,
            status="closed",
            opened_at=opened_at,
        )

    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        async with factory() as session:
            session.add_all(
                [
                    trade("prior-month", "NOV", datetime(2026, 11, 30, 15, 0)),
                    trade("month-start", "DEC1", datetime(2026, 12, 1, 5, 0)),
                    trade("prior-week", "DEC18", datetime(2026, 12, 18, 15, 0)),
                    trade("week-start", "DEC21", datetime(2026, 12, 21, 5, 0)),
                    trade("prior-day", "DEC22", datetime(2026, 12, 22, 15, 0)),
                    trade("today", "DEC23", datetime(2026, 12, 23, 15, 0)),
                ]
            )
            await session.commit()

        default_day = await api.research_analysis()
        week = await api.research_analysis(period="week")
        month = await api.research_analysis(period="month")
        historical = await api.research_analysis(period="date", date="2026-12-18")

        assert [row["symbol"] for row in default_day["trades"]] == ["DEC23"]
        assert [row["symbol"] for row in week["trades"]] == [
            "DEC23",
            "DEC22",
            "DEC21",
        ]
        assert [row["symbol"] for row in month["trades"]] == [
            "DEC23",
            "DEC22",
            "DEC21",
            "DEC18",
            "DEC1",
        ]
        assert [row["symbol"] for row in historical["trades"]] == ["DEC18"]
    finally:
        await engine.dispose()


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
