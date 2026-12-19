import asyncio
import copy
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.exc import IntegrityError

from src.agents import analyze as analyze_module
from src.agents import backtest as backtest_module
from src.agents.analysts import panel as panel_module
from src.agents.analysts.panel import AnalystPanel
from src.agents.analyze import AnalyzeAgent
from src.agents.backtest import BacktestAgent
from src.markets import data_plane
from src.markets.data_plane import MARKET_DATA_PAYLOAD_KEY, build_market_data_bundle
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

TRACE = "shared-pipeline-trace"
SYMBOL = "TEST"


def make_bars(count=120, *, now=None):
    current = now or datetime.now(UTC)
    latest = current - timedelta(hours=1)
    return [
        Bar(
            timestamp=latest - timedelta(hours=count - index - 1),
            open=100 + index * 0.25,
            high=101 + index * 0.25,
            low=99 + index * 0.25,
            close=100.5 + index * 0.25,
            volume=1_000_000 + index * 100,
        )
        for index in range(count)
    ]


def make_setup():
    return TradeSetup(
        symbol=SYMBOL,
        market=MarketType.US_EQUITY,
        direction=TradeDirection.LONG,
        scores=FactorScores(trend=20, momentum=20, volume=20, catalyst=15, risk=10),
        levels=SetupLevels(entry=130, stop=125, target=140),
        sector="Technology",
        confidence="high",
        memo="Deterministic shared-data test setup",
        context={"directional": True},
    )


def candidate_event():
    return TradeEvent(
        trace_id=TRACE,
        event_type=EventType.CANDIDATE_FOUND,
        stage=PipelineStage.RESEARCH,
        symbol=SYMBOL,
        market=MarketType.US_EQUITY,
        payload={"sector": "Technology"},
    )


def setup_event(bundle=None):
    payload = {"setup": make_setup().model_dump(mode="json"), "total_score": 85}
    if bundle is not None:
        payload[MARKET_DATA_PAYLOAD_KEY] = bundle.to_payload()
    return TradeEvent(
        trace_id=TRACE,
        event_type=EventType.SETUP_SCORED,
        stage=PipelineStage.ANALYZE,
        symbol=SYMBOL,
        market=MarketType.US_EQUITY,
        payload=payload,
    )


def analysts_event(payload):
    return TradeEvent(
        trace_id=TRACE,
        event_type=EventType.ANALYSTS_READY,
        stage=PipelineStage.ANALYSTS,
        symbol=SYMBOL,
        market=MarketType.US_EQUITY,
        payload=payload,
    )


def event_from_publication(publication, event_type, stage):
    event = TradeEvent(
        trace_id=TRACE,
        event_type=event_type,
        stage=stage,
        symbol=SYMBOL,
        market=MarketType.US_EQUITY,
        payload=publication["payload"],
    )
    # Match EventBus.publish/read serialization instead of passing Python objects
    # directly between handlers in this end-to-end test.
    return TradeEvent.model_validate(event.model_dump(mode="json"))


def shared_bundle(trace=TRACE, bars=None, *, now=None):
    return build_market_data_bundle(
        bars if bars is not None else make_bars(),
        trace_id=trace,
        symbol=SYMBOL,
        timeframe="1H",
        feed="iex",
        adjustment="split",
        requested_limit=120,
        now=now,
    ).with_analysis_tape()


class Adapter:
    bar_feed = "iex"
    bar_adjustment = "split"

    def __init__(self, bars=None):
        self.bars = bars if bars is not None else make_bars()
        self.calls = []
        self.error = None
        self.on_get_bars = None

    async def get_universe(self):
        return []

    async def get_bars(self, symbol, timeframe="1H", limit=100):
        self.calls.append((symbol, timeframe, limit))
        if self.on_get_bars is not None:
            await self.on_get_bars()
        if self.error is not None:
            raise self.error
        return [bar.model_copy(deep=True) for bar in self.bars[-limit:]]


class Registry:
    def __init__(self, adapter):
        self.adapter = adapter

    def get(self, _market):
        return self.adapter


class ScalarResult:
    def __init__(self, values):
        self.values = values

    def all(self):
        return self.values

    def first(self):
        return self.values[0] if self.values else None

    def scalars(self):
        return self


class MemoryDatabase:
    def __init__(self):
        self.memos = []
        self.records = []
        self.receipts = []
        self.rollbacks = 0
        self.fail_commit = False

    def session(self):
        return MemorySession(self)


class MemorySession:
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
        return ScalarResult(rows)

    async def scalars(self, query):
        trace = query.compile().params.get("trace_id_1")
        return ScalarResult([
            memo.stage
            for memo in self.database.memos
            if isinstance(memo, AgentMemo) and memo.trace_id == trace
        ])

    async def scalar(self, query):
        params = query.compile().params
        trace = params.get("trace_id_1")
        stage = params.get("stage_1")
        for memo in self.database.memos:
            if (
                isinstance(memo, AgentMemo)
                and memo.trace_id == trace
                and memo.stage == stage
            ):
                return memo.id
        return None

    async def commit(self):
        if self.database.fail_commit:
            self.database.fail_commit = False
            raise IntegrityError("INSERT", {}, Exception("duplicate memo"))
        for item in self.pending:
            if isinstance(item, AgentMemo):
                item.id = len(self.database.memos) + 1
                self.database.memos.append(item)
            elif isinstance(item, TradeSetupRecord):
                item.id = len(self.database.records) + 1
                self.database.records.append(item)
            elif isinstance(item, StageReceipt):
                self.database.receipts.append(item)
        self.pending.clear()

    async def rollback(self):
        self.database.rollbacks += 1
        self.pending.clear()


async def capture(publications, *_args, **kwargs):
    publications.append(kwargs)


@pytest.mark.asyncio
async def test_one_analyze_fetch_and_one_tape_supply_panel_and_all_120_to_backtest(monkeypatch):
    raw = make_bars()
    adapter = Adapter(raw)
    registry = Registry(adapter)
    database = MemoryDatabase()
    monkeypatch.setattr(analyze_module, "async_session", database.session)
    monkeypatch.setattr(panel_module, "async_session", database.session)
    monkeypatch.setattr(backtest_module, "async_session", database.session)

    tape_calls = []
    original_read_tape = data_plane.read_tape

    def counted_tape(bars):
        tape_calls.append(len(bars))
        return original_read_tape(bars)

    monkeypatch.setattr(data_plane, "read_tape", counted_tape)
    timeouts = []
    original_wait_for = asyncio.wait_for

    async def observed_wait_for(awaitable, timeout):
        timeouts.append(timeout)
        return await original_wait_for(awaitable, timeout=timeout)

    monkeypatch.setattr(analyze_module.asyncio, "wait_for", observed_wait_for)

    analyze_publications = []
    panel_publications = []
    backtest_publications = []
    monkeypatch.setattr(
        analyze_module,
        "publish_stage_event",
        lambda *args, **kwargs: capture(analyze_publications, *args, **kwargs),
    )
    monkeypatch.setattr(
        panel_module,
        "publish_stage_event",
        lambda *args, **kwargs: capture(panel_publications, *args, **kwargs),
    )
    monkeypatch.setattr(
        backtest_module,
        "publish_stage_event",
        lambda *args, **kwargs: capture(backtest_publications, *args, **kwargs),
    )

    analyze = AnalyzeAgent(registry, None)
    scored = {}

    def fixed_score(_symbol, bars, sector=None, tape=None):
        scored.update(bars=bars, sector=sector, tape=tape)
        return make_setup()

    monkeypatch.setattr(analyze.engine, "score", fixed_score)
    await analyze.handle(candidate_event())

    assert adapter.calls == [(SYMBOL, "1H", 120)]
    assert scored["bars"] == raw[-100:]
    assert len(scored["bars"]) == 100
    assert scored["tape"] is not None
    assert scored["tape"]["bars"] == 100
    analyze_payload = analyze_publications[0]["payload"]
    assert len(analyze_payload[MARKET_DATA_PAYLOAD_KEY]["bars"]) == 120

    panel = AnalystPanel(registry, None)

    async def no_news(_adapter, _symbol):
        return []

    monkeypatch.setattr(panel.news, "fetch", no_news)
    desk_windows = []
    original_technical = panel.technical.analyze
    original_quant = panel.quant.analyze

    def technical(symbol, bars, setup, tape=None):
        desk_windows.append(("technical", bars, tape))
        return original_technical(symbol, bars, setup, tape=tape)

    def quant(symbol, bars, setup, tape=None):
        desk_windows.append(("quant", bars, tape))
        return original_quant(symbol, bars, setup, tape=tape)

    monkeypatch.setattr(panel.technical, "analyze", technical)
    monkeypatch.setattr(panel.quant, "analyze", quant)
    panel_event = event_from_publication(
        analyze_publications[0], EventType.SETUP_SCORED, PipelineStage.ANALYZE
    )
    await panel.handle(panel_event)

    assert adapter.calls == [(SYMBOL, "1H", 120)]
    assert [role for role, _bars, _tape in desk_windows] == ["technical", "quant"]
    assert all(bars == raw[-100:] for _role, bars, _tape in desk_windows)
    assert all(tape is desk_windows[0][2] for _role, _bars, tape in desk_windows)
    panel_payload = panel_publications[0]["payload"]
    assert panel_payload[MARKET_DATA_PAYLOAD_KEY] == analyze_payload[MARKET_DATA_PAYLOAD_KEY]

    backtest = BacktestAgent(registry, None)
    await backtest.handle(
        event_from_publication(
            panel_publications[0], EventType.ANALYSTS_READY, PipelineStage.ANALYSTS
        )
    )

    assert adapter.calls == [(SYMBOL, "1H", 120)]
    result = backtest_publications[0]["payload"]["backtest"]
    assert result["passed"] is True
    assert result["sample_size"] == 120
    assert backtest_publications[0]["payload"][MARKET_DATA_PAYLOAD_KEY] == analyze_payload[
        MARKET_DATA_PAYLOAD_KEY
    ]
    assert tape_calls == [100]
    assert timeouts[0] == 15
    assert 10 in timeouts  # independent news timeout
    assert 20 not in timeouts  # Backtest did not refetch a valid shared bundle


@pytest.mark.asyncio
@pytest.mark.parametrize("problem", ["missing", "checksum", "stale"])
async def test_panel_invalid_shared_data_refetches_100_with_15s_timeout(monkeypatch, problem):
    fresh = make_bars()
    adapter = Adapter(fresh)
    panel = AnalystPanel(Registry(adapter), None)
    if problem == "missing":
        event = setup_event()
    else:
        if problem == "stale":
            old_now = datetime.now(UTC) - timedelta(days=30)
            bundle = shared_bundle(bars=make_bars(now=old_now), now=old_now)
            event = setup_event(bundle)
        else:
            bundle = shared_bundle()
            payload = copy.deepcopy(bundle.to_payload())
            payload["bars"][0]["volume"] += 1
            event = setup_event()
            event.payload[MARKET_DATA_PAYLOAD_KEY] = payload

    timeouts = []
    original_wait_for = asyncio.wait_for

    async def observed_wait_for(awaitable, timeout):
        timeouts.append(timeout)
        return await original_wait_for(awaitable, timeout=timeout)

    monkeypatch.setattr(panel_module.asyncio, "wait_for", observed_wait_for)
    bars, bundle = await panel._fetch_or_validate_bars(event, adapter)

    assert adapter.calls == [(SYMBOL, "1H", 100)]
    assert timeouts == [15]
    assert bars == fresh[-100:]
    assert len(bars) == 100
    assert bundle is not None
    assert bundle.key.requested_limit == 100
    assert bundle.tape.window_size == 100


@pytest.mark.asyncio
@pytest.mark.parametrize("problem", ["missing", "checksum", "panel_100_fallback"])
async def test_backtest_invalid_or_short_shared_data_refetches_120_with_20s_timeout(
    monkeypatch, problem
):
    fresh = make_bars()
    adapter = Adapter(fresh)
    backtest = BacktestAgent(Registry(adapter), None)
    if problem == "missing":
        event = analysts_event(setup_event().payload)
    elif problem == "checksum":
        payload = copy.deepcopy(shared_bundle().to_payload())
        payload["bars"][0]["volume"] += 1
        event = analysts_event({**setup_event().payload, MARKET_DATA_PAYLOAD_KEY: payload})
    else:
        panel_bundle = build_market_data_bundle(
            fresh[-100:],
            trace_id=TRACE,
            symbol=SYMBOL,
            feed="iex",
            adjustment="split",
            requested_limit=100,
        ).with_analysis_tape()
        event = analysts_event({
            **setup_event().payload,
            MARKET_DATA_PAYLOAD_KEY: panel_bundle.to_payload(),
        })

    timeouts = []
    original_wait_for = asyncio.wait_for

    async def observed_wait_for(awaitable, timeout):
        timeouts.append(timeout)
        return await original_wait_for(awaitable, timeout=timeout)

    monkeypatch.setattr(backtest_module.asyncio, "wait_for", observed_wait_for)
    bars, bundle = await backtest._fetch_or_validate_bars(event, adapter)

    assert adapter.calls == [(SYMBOL, "1H", 120)]
    assert timeouts == [20]
    assert bars == fresh
    assert len(bars) == 120
    assert bundle is not None
    assert bundle.key.requested_limit == 120


@pytest.mark.asyncio
async def test_panel_news_and_fallback_bars_fetch_concurrently(monkeypatch):
    adapter = Adapter()
    database = MemoryDatabase()
    publications = []
    monkeypatch.setattr(panel_module, "async_session", database.session)
    monkeypatch.setattr(
        panel_module,
        "publish_stage_event",
        lambda *args, **kwargs: capture(publications, *args, **kwargs),
    )
    panel = AnalystPanel(Registry(adapter), None)
    news_started = asyncio.Event()
    bars_started = asyncio.Event()
    rendezvous = []

    async def news_fetch(_adapter, _symbol):
        news_started.set()
        await asyncio.wait_for(bars_started.wait(), timeout=1)
        rendezvous.append("news")
        return [{"headline": "Concurrent desks beat expectations", "summary": "", "source": "test"}]

    async def bar_fetch():
        bars_started.set()
        await asyncio.wait_for(news_started.wait(), timeout=1)
        rendezvous.append("bars")

    adapter.on_get_bars = bar_fetch
    monkeypatch.setattr(panel.news, "fetch", news_fetch)

    await panel.handle(setup_event())

    assert sorted(rendezvous) == ["bars", "news"]
    assert adapter.calls == [(SYMBOL, "1H", 100)]
    analysts = publications[0]["payload"]["analysts"]
    assert analysts["news"]["headlines"] == ["Concurrent desks beat expectations"]
    assert analysts["technical"]["summary"].startswith(f"{SYMBOL} technicals")
    bundle = publications[0]["payload"][MARKET_DATA_PAYLOAD_KEY]
    assert bundle["key"]["requested_limit"] == 100
    assert bundle["tape"]["window_size"] == 100


@pytest.mark.asyncio
async def test_panel_news_and_bar_failures_remain_independent(monkeypatch):
    # Bars fail without suppressing usable news evidence.
    adapter = Adapter()
    adapter.error = RuntimeError("bars offline")
    database = MemoryDatabase()
    publications = []
    monkeypatch.setattr(panel_module, "async_session", database.session)
    monkeypatch.setattr(
        panel_module,
        "publish_stage_event",
        lambda *args, **kwargs: capture(publications, *args, **kwargs),
    )
    panel = AnalystPanel(Registry(adapter), None)

    async def news_fetch(_adapter, _symbol):
        return [{"headline": "Company beats and raises guidance", "summary": "", "source": "test"}]

    monkeypatch.setattr(panel.news, "fetch", news_fetch)
    await panel.handle(setup_event())
    analysts = publications[0]["payload"]["analysts"]
    assert analysts["news"]["stance"] == "bullish"
    assert analysts["technical"]["summary"] == f"{SYMBOL}: insufficient bars."
    assert analysts["quant"]["summary"] == f"{SYMBOL}: no quant window."
    assert MARKET_DATA_PAYLOAD_KEY not in publications[0]["payload"]

    # News failure does not force a refetch or discard a valid shared price window.
    database.memos.clear()
    database.receipts.clear()
    adapter = Adapter()
    panel = AnalystPanel(Registry(adapter), None)

    async def failed_news(_adapter, _symbol):
        raise RuntimeError("news offline")

    monkeypatch.setattr(panel.news, "fetch", failed_news)
    await panel.handle(setup_event(shared_bundle()))
    analysts = publications[1]["payload"]["analysts"]
    assert adapter.calls == []
    assert analysts["news"]["summary"] == f"No recent news found for {SYMBOL}."
    assert not analysts["technical"]["summary"].endswith("insufficient bars.")


@pytest.mark.asyncio
async def test_panel_and_backtest_redelivery_replays_without_duplicate_memos_or_refetch(monkeypatch):
    adapter = Adapter()
    registry = Registry(adapter)
    database = MemoryDatabase()
    monkeypatch.setattr(panel_module, "async_session", database.session)
    monkeypatch.setattr(backtest_module, "async_session", database.session)
    panel_publications = []
    backtest_publications = []
    monkeypatch.setattr(
        panel_module,
        "publish_stage_event",
        lambda *args, **kwargs: capture(panel_publications, *args, **kwargs),
    )
    monkeypatch.setattr(
        backtest_module,
        "publish_stage_event",
        lambda *args, **kwargs: capture(backtest_publications, *args, **kwargs),
    )
    panel = AnalystPanel(registry, None)

    async def no_news(_adapter, _symbol):
        return []

    monkeypatch.setattr(panel.news, "fetch", no_news)
    event = setup_event(shared_bundle())
    await panel.handle(event)
    await panel.handle(event)

    panel_memos = [memo for memo in database.memos if memo.stage != PipelineStage.BACKTEST.value]
    assert len(panel_memos) == 6
    assert len({memo.stage for memo in panel_memos}) == 6
    assert len(panel_publications) == 2
    assert panel_publications[1] == panel_publications[0]
    assert adapter.calls == []

    backtest = BacktestAgent(registry, None)
    event = analysts_event(panel_publications[0]["payload"])
    await backtest.handle(event)
    await backtest.handle(event)

    backtest_memos = [
        memo for memo in database.memos if memo.stage == PipelineStage.BACKTEST.value
    ]
    assert len(backtest_memos) == 1
    assert backtest_memos[0].payload["sample_size"] == 120
    assert len(backtest_publications) == 2
    assert backtest_publications[1] == backtest_publications[0]
    assert adapter.calls == []


@pytest.mark.asyncio
async def test_panel_memo_integrity_error_rolls_back_without_republishing(monkeypatch):
    database = MemoryDatabase()
    database.fail_commit = True
    publications = []
    monkeypatch.setattr(panel_module, "async_session", database.session)
    monkeypatch.setattr(
        panel_module,
        "publish_stage_event",
        lambda *args, **kwargs: capture(publications, *args, **kwargs),
    )
    panel = AnalystPanel(Registry(Adapter()), None)

    async def no_news(_adapter, _symbol):
        return []

    monkeypatch.setattr(panel.news, "fetch", no_news)
    with pytest.raises(IntegrityError):
        await panel.handle(setup_event(shared_bundle()))

    assert database.memos == []
    assert database.receipts == []
    assert database.rollbacks == 1
    assert publications == []


@pytest.mark.asyncio
async def test_backtest_memo_integrity_error_rolls_back_without_republishing(monkeypatch):
    database = MemoryDatabase()
    database.fail_commit = True
    publications = []
    monkeypatch.setattr(backtest_module, "async_session", database.session)
    monkeypatch.setattr(
        backtest_module,
        "publish_stage_event",
        lambda *args, **kwargs: capture(publications, *args, **kwargs),
    )
    backtest = BacktestAgent(Registry(Adapter()), None)
    event = analysts_event(setup_event(shared_bundle()).payload)

    with pytest.raises(IntegrityError):
        await backtest.handle(event)

    assert database.memos == []
    assert database.receipts == []
    assert database.rollbacks == 1
    assert publications == []
