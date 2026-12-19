from datetime import UTC, datetime, timedelta

import pytest

from src.agents.analyze import AnalyzeAgent
from src.bus.events import EventBus
from src.markets.errors import MarketDataUnavailable
from src.markets.freshness import require_recent_bars
from src.markets.registry import MarketRegistry
from src.models.db import AgentMemo, StageReceipt, TradeSetupRecord
from src.models.schemas import (
    Bar,
    EventType,
    FactorScores,
    MarketType,
    PipelineStage,
    SetupLevels,
    TradeDirection,
    TradeEvent,
    TradeSetup,
)


def _bars(timestamp: datetime, count: int = 30) -> list[Bar]:
    return [
        Bar(
            timestamp=timestamp - timedelta(hours=count - index - 1),
            open=100 + index,
            high=101 + index,
            low=99 + index,
            close=100.5 + index,
            volume=1_000_000,
        )
        for index in range(count)
    ]


def test_analysis_bars_reject_stale_naive_and_future_timestamps():
    now = datetime(2026, 12, 18, 15, tzinfo=UTC)
    require_recent_bars(_bars(now - timedelta(hours=1)), now=now)

    with pytest.raises(MarketDataUnavailable, match="Stale 1H"):
        require_recent_bars(_bars(now - timedelta(days=30)), now=now)
    with pytest.raises(MarketDataUnavailable, match="timezone"):
        require_recent_bars(_bars(datetime(2026, 12, 18, 14)), now=now)
    with pytest.raises(MarketDataUnavailable, match="future"):
        require_recent_bars(_bars(now + timedelta(hours=1)), now=now)
    with pytest.raises(MarketDataUnavailable, match="No real 1H"):
        require_recent_bars([], now=now)


def test_analysis_bars_exclude_an_incomplete_hour_without_discarding_history():
    latest_start = datetime(2026, 12, 18, 15, tzinfo=UTC)
    bars = _bars(latest_start)

    assert require_recent_bars(bars, now=latest_start + timedelta(minutes=5)) == bars[:-1]
    assert require_recent_bars(bars, now=latest_start + timedelta(minutes=65)) == bars


class _MemoryDatabase:
    def __init__(self):
        self.records = []
        self.memos = []
        self.receipts = []

    def session(self):
        return _MemorySession(self)


class _MemorySession:
    def __init__(self, database):
        self.database = database
        self.pending = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        self.pending.clear()

    def add(self, item):
        self.pending.append(item)

    async def execute(self, query):
        params = query.compile().params
        trace = params.get("trace_id_1")
        stage = params.get("stage_1")
        rows = [
            receipt
            for receipt in self.database.receipts
            if receipt.trace_id == trace and receipt.stage == stage
        ]

        class Result:
            def scalars(self):
                return self

            def first(self):
                return rows[0] if rows else None

        return Result()

    async def scalar(self, _query):
        return None

    async def commit(self):
        for item in self.pending:
            if isinstance(item, TradeSetupRecord):
                self.database.records.append(item)
            elif isinstance(item, AgentMemo):
                self.database.memos.append(item)
            elif isinstance(item, StageReceipt):
                self.database.receipts.append(item)
        self.pending.clear()

    async def rollback(self):
        self.pending.clear()


class _Adapter:
    def __init__(self, bars):
        self.bars = bars

    async def get_universe(self):
        return []

    async def get_bars(self, _symbol, timeframe="1H", limit=100):
        return self.bars


def _event() -> TradeEvent:
    return TradeEvent(
        trace_id="analysis-trace-1",
        event_type=EventType.CANDIDATE_FOUND,
        stage=PipelineStage.RESEARCH,
        symbol="TEST",
        market=MarketType.US_EQUITY,
        payload={},
    )


def _setup(total: float) -> TradeSetup:
    return TradeSetup(
        symbol="TEST",
        direction=TradeDirection.LONG,
        scores=FactorScores(trend=20, momentum=total - 46, volume=8, catalyst=10, risk=8),
        levels=SetupLevels(entry=100, stop=98.5, target=103),
        confidence="low",
        memo="Test score",
    )


def _agent(monkeypatch, bars, database):
    agent = AnalyzeAgent(MarketRegistry(), EventBus())
    monkeypatch.setattr(agent.registry, "get", lambda _market: _Adapter(bars))
    monkeypatch.setattr("src.agents.analyze.settings.flag_score_threshold", 55)
    monkeypatch.setattr("src.agents.analyze.async_session", database.session)
    return agent


@pytest.mark.asyncio
async def test_stale_analysis_data_is_recorded_without_scoring_or_publishing(monkeypatch):
    database = _MemoryDatabase()
    agent = _agent(monkeypatch, _bars(datetime.now(UTC) - timedelta(days=30)), database)
    published = []

    def unexpected_score(*_args, **_kwargs):
        raise AssertionError("Stale bars must never reach the scoring engine")

    async def publish(*_args, **kwargs):
        published.append(kwargs)

    monkeypatch.setattr(agent.engine, "score", unexpected_score)
    monkeypatch.setattr("src.agents.analyze.publish_stage_event", publish)
    await agent.handle(_event())

    assert database.records == []
    assert published == []
    assert len(database.memos) == 1
    assert database.memos[0].payload["status"] == "data_rejected"
    assert "Stale 1H" in database.memos[0].payload["rejection_reason"]


@pytest.mark.asyncio
async def test_analysis_scores_only_completed_bars_from_the_production_call_site(monkeypatch):
    database = _MemoryDatabase()
    bars = _bars(datetime.now(UTC))
    agent = _agent(monkeypatch, bars, database)
    scored_with = []

    def score(_symbol, completed, **_kwargs):
        scored_with.append(completed)
        return _setup(54)

    monkeypatch.setattr(agent.engine, "score", score)
    await agent.handle(_event())

    assert scored_with == [bars[:-1]]


@pytest.mark.asyncio
async def test_below_threshold_score_is_visible_but_does_not_advance(monkeypatch):
    database = _MemoryDatabase()
    agent = _agent(monkeypatch, _bars(datetime.now(UTC)), database)
    published = []

    async def publish(*_args, **kwargs):
        published.append(kwargs)

    monkeypatch.setattr(agent.engine, "score", lambda *_args, **_kwargs: _setup(54))
    monkeypatch.setattr("src.agents.analyze.publish_stage_event", publish)
    await agent.handle(_event())

    assert published == []
    assert agent.setup_count == 0
    assert len(database.records) == 1
    assert database.records[0].status == "below_threshold"
    assert database.records[0].total_score == 54
    assert database.memos[0].payload["status"] == "below_threshold"
    assert "below required 55" in database.memos[0].payload["rejection_reason"]
    assert "latest_bar_at" in database.memos[0].payload


@pytest.mark.asyncio
async def test_qualifying_score_publishes_at_configured_threshold(monkeypatch):
    database = _MemoryDatabase()
    agent = _agent(monkeypatch, _bars(datetime.now(UTC)), database)
    published = []

    async def publish(*_args, **kwargs):
        published.append(kwargs)

    monkeypatch.setattr(agent.engine, "score", lambda *_args, **_kwargs: _setup(55))
    monkeypatch.setattr("src.agents.analyze.publish_stage_event", publish)
    await agent.handle(_event())

    assert agent.setup_count == 1
    assert database.records[0].status == "scored"
    assert database.memos[0].payload["rejection_reason"] is None
    assert len(published) == 1
    assert published[0]["event_type"] == EventType.SETUP_SCORED


@pytest.mark.asyncio
async def test_non_directional_high_score_is_visible_but_does_not_advance(monkeypatch):
    database = _MemoryDatabase()
    agent = _agent(monkeypatch, _bars(datetime.now(UTC)), database)
    published = []

    async def publish(*_args, **kwargs):
        published.append(kwargs)

    setup = _setup(80)
    setup.context["directional"] = False
    monkeypatch.setattr(agent.engine, "score", lambda *_args, **_kwargs: setup)
    monkeypatch.setattr("src.agents.analyze.publish_stage_event", publish)
    await agent.handle(_event())

    assert published == []
    assert agent.setup_count == 0
    assert database.records[0].status == "no_setup"
    assert database.records[0].total_score == 80
    assert database.memos[0].payload["status"] == "no_setup"
    assert "No confirmed non-choppy directional structure" in database.memos[0].payload[
        "rejection_reason"
    ]
