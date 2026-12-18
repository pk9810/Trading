"""End-to-end pipeline security — events must follow the correct gate sequence."""

import pytest

from src.models.schemas import EventType, MarketType, PipelineStage, TradeEvent


class TestPipelineEventGating:
    """Agents must ignore events from wrong pipeline stages."""

    @pytest.mark.asyncio
    async def test_analyze_ignores_wrong_event(self, monkeypatch):
        from src.agents.analyze import AnalyzeAgent
        from src.bus.events import EventBus
        from src.markets.registry import MarketRegistry

        agent = AnalyzeAgent(MarketRegistry(), EventBus())
        called = []

        async def fake_score(*args):
            called.append(True)

        monkeypatch.setattr(agent.engine, "score", fake_score)

        event = TradeEvent(
            trace_id="x",
            event_type=EventType.SETUP_SCORED,
            stage=PipelineStage.ANALYZE,
            symbol="AAPL",
            market=MarketType.US_EQUITY,
        )
        await agent.handle(event)
        assert called == []

    @pytest.mark.asyncio
    async def test_backtest_ignores_failed_candidates(self, monkeypatch):
        from src.agents.backtest import BacktestAgent
        from src.bus.events import EventBus
        from src.markets.registry import MarketRegistry

        agent = BacktestAgent(MarketRegistry(), EventBus())

        event = TradeEvent(
            trace_id="x",
            event_type=EventType.CANDIDATE_FOUND,
            stage=PipelineStage.RESEARCH,
            symbol="AAPL",
            market=MarketType.US_EQUITY,
        )
        published = []

        async def fake_publish(*args, **kwargs):
            published.append(kwargs)

        monkeypatch.setattr("src.agents.backtest.publish_stage_event", fake_publish)
        await agent.handle(event)
        assert published == []

    @pytest.mark.asyncio
    async def test_risk_ignores_unbacktested_setups(self, monkeypatch):
        from src.agents.risk import RiskAgent
        from src.bus.events import EventBus
        from src.markets.registry import MarketRegistry

        agent = RiskAgent(MarketRegistry(), EventBus())
        published = []

        async def fake_publish(*args, **kwargs):
            published.append(kwargs)

        monkeypatch.setattr("src.agents.risk.publish_stage_event", fake_publish)

        event = TradeEvent(
            trace_id="x",
            event_type=EventType.SETUP_SCORED,
            stage=PipelineStage.ANALYZE,
            symbol="AAPL",
            market=MarketType.US_EQUITY,
            payload={"setup": {}},
        )
        await agent.handle(event)
        assert published == []

    @pytest.mark.asyncio
    async def test_learn_only_processes_closed_trades(self, monkeypatch):
        from src.agents.learn import LearnAgent
        from src.bus.events import EventBus

        agent = LearnAgent(EventBus())
        monkeypatch.setattr("src.agents.learn.settings.callosum_api_key", "")
        monkeypatch.setattr("src.agents.learn.async_session", _NoDbSession())

        event = TradeEvent(
            trace_id="x",
            event_type=EventType.TRADE_OPENED,
            stage=PipelineStage.EXECUTE,
            symbol="AAPL",
            market=MarketType.US_EQUITY,
        )
        await agent.handle(event)  # should no-op safely


class TestConfigSafetyDefaults:
    def test_paper_mode_is_default(self, monkeypatch):
        monkeypatch.delenv("TRADING_MODE", raising=False)
        from src.config import Settings

        s = Settings(_env_file=None)
        assert s.trading_mode == "paper"
        assert s.is_paper is True

    def test_risk_defaults_are_conservative(self, monkeypatch):
        monkeypatch.delenv("RISK_PER_TRADE", raising=False)
        from src.config import Settings

        s = Settings(_env_file=None)
        assert s.risk_per_trade <= 0.01
        assert s.daily_risk_limit <= 0.03
        assert s.max_exposure <= 0.05
        assert s.min_risk_reward >= 1.5
        assert s.max_open_positions <= 5

    def test_llm_cap_defaults_to_disabled(self, monkeypatch):
        monkeypatch.delenv("LLM_MONTHLY_CAP_USD", raising=False)
        from src.config import Settings

        s = Settings(_env_file=None)
        assert s.llm_monthly_cap_usd == 0.0

    def test_llm_cap_accepts_an_optional_positive_budget(self, monkeypatch):
        monkeypatch.setenv("LLM_MONTHLY_CAP_USD", "25")
        from src.config import Settings

        s = Settings(_env_file=None)
        assert s.llm_monthly_cap_usd == 25.0

    def test_scan_interval_defaults_to_thirty_seconds(self, monkeypatch):
        monkeypatch.delenv("SCAN_INTERVAL", raising=False)
        from src.config import Settings

        s = Settings(_env_file=None)
        assert s.scan_interval == 30
        assert s.scan_batch_size == 0
        assert s.scan_universe_size == 0
        assert s.scan_max_flagged == 200
        assert s.flag_score_threshold == 55
        assert s.top_setup_score_threshold == 65
        assert s.strategy_version == "score-55-65-paper-v1"


class TestBacktestGate:
    def test_non_chronological_history_fails_without_performance_estimates(self):
        from datetime import UTC, datetime

        from src.agents.backtest import BacktestAgent
        from src.models.schemas import Bar

        agent = BacktestAgent(None, None)
        duplicate_timestamps = [
            Bar(
                timestamp=datetime(2026, 8, 17, 15, 0, tzinfo=UTC),
                open=100,
                high=100.1,
                low=99.9,
                close=100,
                volume=1_000_000,
            )
            for _ in range(100)
        ]

        result = agent._run_backtest(duplicate_timestamps, 100, 95, 110, "LONG")

        assert result.passed is False
        assert result.expectancy is None
        assert result.win_rate is None
        assert "non-chronological" in result.memo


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
