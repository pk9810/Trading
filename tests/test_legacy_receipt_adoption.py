import copy
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import src.agents.analysts.panel as panel_module
import src.agents.analyze as analyze_module
import src.agents.backtest as backtest_module
from src.agents.analysts.panel import ANALYST_ROLES, AnalystPanel
from src.agents.analyze import AnalyzeAgent
from src.agents.backtest import BacktestAgent
from src.markets.data_plane import MARKET_DATA_PAYLOAD_KEY
from src.models.db import AgentMemo, Base, StageReceipt, TradeSetupRecord
from src.models.schemas import (
    AnalystReport,
    BacktestResult,
    EventType,
    MarketType,
    PipelineStage,
    TradeEvent,
)


@pytest.fixture
async def database(tmp_path, monkeypatch):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'legacy-adoption.db'}")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    for module in (analyze_module, panel_module, backtest_module):
        monkeypatch.setattr(module, "async_session", factory)
    try:
        yield factory
    finally:
        await engine.dispose()


def candidate_event(trace_id: str, *, sector="Technology") -> TradeEvent:
    return TradeEvent(
        trace_id=trace_id,
        event_type=EventType.CANDIDATE_FOUND,
        stage=PipelineStage.RESEARCH,
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        payload={} if sector is None else {"sector": sector},
    )


def analysts_event(trace_id: str, *, bundle=True) -> TradeEvent:
    payload = {
        "setup": {
            "symbol": "AAPL",
            "market": "us_equity",
            "direction": "LONG",
            "scores": {"trend": 20, "momentum": 15, "volume": 12, "catalyst": 8, "risk": 11},
            "levels": {"entry": 100, "stop": 95, "target": 110, "timeframe": "1H"},
            "sector": "Technology",
            "context": {"directional": True},
        },
        "total_score": 66,
        "analysts": {"incoming": "is replaced by durable role evidence"},
    }
    if bundle:
        payload[MARKET_DATA_PAYLOAD_KEY] = {"immutable": "incoming shared bundle"}
    return TradeEvent(
        trace_id=trace_id,
        event_type=EventType.ANALYSTS_READY,
        stage=PipelineStage.ANALYSTS,
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        payload=payload,
    )


def setup_scored_event(trace_id: str) -> TradeEvent:
    item = analysts_event(trace_id)
    item.event_type = EventType.SETUP_SCORED
    item.stage = PipelineStage.ANALYZE
    item.payload.pop("analysts")
    return item


def seed_analyze(
    database, trace_id: str, *, accepted=True, scores=None, sector=None
) -> tuple[TradeSetupRecord, AgentMemo]:
    scores = scores or {
        "trend": 20,
        "momentum": 15,
        "volume": 12,
        "catalyst": 8,
        "risk": 11,
    }
    total = sum(scores.values())
    status = "scored" if accepted else "below_threshold"
    reason = None if accepted else "Composite score below the configured floor"
    payload = {
        "scores": scores,
        "levels": {"entry": 100, "stop": 95, "target": 110, "timeframe": "1H"},
        "direction": "LONG",
        "total_score": total,
        "context": {"directional": True, "structure": "stored breakout"},
        "status": status,
        "rejection_reason": reason,
        "timeframe": "1H",
        "latest_bar_at": "2026-12-18T15:00:00+00:00",
    }
    if sector is not None:
        payload["sector"] = sector
    return (
        TradeSetupRecord(
            trace_id=trace_id,
            symbol="AAPL",
            market="us_equity",
            direction="LONG",
            total_score=total,
            scores=scores,
            entry=100,
            stop=95,
            target=110,
            timeframe="1H",
            status=status,
        ),
        AgentMemo(
            trace_id=trace_id,
            stage="analyze",
            symbol="AAPL",
            market="us_equity",
            memo="Stored Analyze decision" if accepted else f"REJECTED: {reason}",
            payload=payload,
        ),
    )


def data_rejection_memo(trace_id: str) -> AgentMemo:
    payload = {
        "status": "data_rejected",
        "rejection_reason": "Stale 1H bars",
        "timeframe": "1H",
    }
    return AgentMemo(
        trace_id=trace_id,
        stage="analyze",
        symbol="AAPL",
        market="us_equity",
        memo="REJECTED: current analysis data unavailable. Stale 1H bars",
        payload=payload,
    )


def seed_analysts(database, trace_id: str, *, roles=ANALYST_ROLES) -> list[AgentMemo]:
    memos = []
    for index, role in enumerate(roles):
        report = AnalystReport(
            role=role,
            stance=("bullish", "bearish", "neutral")[index % 3],
            confidence=0.5 + index * 0.05,
            summary=f"Stored {role} evidence with a complete summary.",
            points=[f"Stored {role} point"],
            headlines=[f"Stored {role} headline"] if role == "news" else [],
        )
        memos.append(
            AgentMemo(
                trace_id=trace_id,
                stage=role,
                symbol="AAPL",
                market="us_equity",
                memo=f"{role}: {report.stance} — {report.summary}",
                payload=report.model_dump(),
            )
        )
    return memos


def forbidden_adapter():
    adapter = SimpleNamespace(
        get_universe=AsyncMock(side_effect=AssertionError("legacy adoption refetched universe")),
        get_bars=AsyncMock(side_effect=AssertionError("legacy adoption refetched bars")),
    )
    registry = SimpleNamespace(get=Mock(return_value=adapter))
    return registry, adapter


async def row_counts(database, *models) -> tuple[int, ...]:
    counts = []
    async with database() as session:
        for model in models:
            counts.append(await session.scalar(select(func.count()).select_from(model)))
    return tuple(counts)


@pytest.mark.asyncio
async def test_analyze_adopts_accepted_legacy_evidence_and_replays_exactly(
    database, monkeypatch
):
    trace_id = str(uuid.uuid4())
    record, memo = seed_analyze(database, trace_id)
    async with database() as session:
        session.add_all([record, memo])
        await session.commit()

    registry, adapter = forbidden_adapter()
    worker = AnalyzeAgent(registry, None)
    worker.engine.score = Mock(side_effect=AssertionError("legacy adoption rescored setup"))
    publish = AsyncMock()
    monkeypatch.setattr(analyze_module, "publish_stage_event", publish)
    item = candidate_event(trace_id, sector="Technology")

    await worker.handle(item)
    first = copy.deepcopy(publish.await_args.kwargs)
    await worker.handle(item)

    assert publish.await_count == 2
    assert publish.await_args.kwargs == first
    assert first["event_type"] is EventType.SETUP_SCORED
    assert first["payload"]["total_score"] == 66
    assert first["payload"]["setup"]["scores"] == record.scores
    assert first["payload"]["setup"]["levels"]["entry"] == 100
    assert first["payload"]["setup"]["context"] == memo.payload["context"]
    assert first["payload"]["setup"]["sector"] == "Technology"
    assert first["payload"]["setup"]["memo"] == memo.memo
    assert MARKET_DATA_PAYLOAD_KEY not in first["payload"]
    assert worker.setup_count == 0
    registry.get.assert_not_called()
    adapter.get_universe.assert_not_awaited()
    adapter.get_bars.assert_not_awaited()
    worker.engine.score.assert_not_called()
    assert await row_counts(database, TradeSetupRecord, AgentMemo, StageReceipt) == (1, 1, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scores", "expected_confidence"),
    [
        (
            {"trend": 25, "momentum": 25, "volume": 20, "catalyst": 10, "risk": 5},
            "high",
        ),
        (
            {"trend": 20, "momentum": 15, "volume": 10, "catalyst": 5, "risk": 5},
            "low",
        ),
    ],
)
async def test_analyze_reconstructs_score_derived_confidence_without_rescoring(
    database, monkeypatch, scores, expected_confidence
):
    trace_id = str(uuid.uuid4())
    record, memo = seed_analyze(database, trace_id, scores=scores)
    async with database() as session:
        session.add_all([record, memo])
        await session.commit()
    registry, adapter = forbidden_adapter()
    worker = AnalyzeAgent(registry, None)
    worker.engine.score = Mock(side_effect=AssertionError("legacy confidence rescore"))
    publish = AsyncMock()
    monkeypatch.setattr(analyze_module, "publish_stage_event", publish)

    await worker.handle(candidate_event(trace_id))

    assert publish.await_args.kwargs["payload"]["setup"]["confidence"] == expected_confidence
    assert publish.await_args.kwargs["payload"]["total_score"] == sum(scores.values())
    registry.get.assert_not_called()
    adapter.get_universe.assert_not_awaited()
    adapter.get_bars.assert_not_awaited()
    worker.engine.score.assert_not_called()


@pytest.mark.asyncio
async def test_analyze_uses_exact_durable_sector_without_universe(database, monkeypatch):
    trace_id = str(uuid.uuid4())
    record, memo = seed_analyze(database, trace_id, sector="Technology")
    async with database() as session:
        session.add_all([record, memo])
        await session.commit()
    registry, adapter = forbidden_adapter()
    worker = AnalyzeAgent(registry, None)
    publish = AsyncMock()
    monkeypatch.setattr(analyze_module, "publish_stage_event", publish)

    await worker.handle(candidate_event(trace_id, sector=None))

    assert publish.await_args.kwargs["payload"]["setup"]["sector"] == "Technology"
    registry.get.assert_not_called()
    adapter.get_universe.assert_not_awaited()
    adapter.get_bars.assert_not_awaited()


@pytest.mark.asyncio
async def test_analyze_missing_input_and_durable_sector_stays_pending(database, monkeypatch):
    trace_id = str(uuid.uuid4())
    record, memo = seed_analyze(database, trace_id)
    async with database() as session:
        session.add_all([record, memo])
        await session.commit()
    registry, adapter = forbidden_adapter()
    worker = AnalyzeAgent(registry, None)
    worker.engine.score = Mock(side_effect=AssertionError("missing sector rescore"))
    publish = AsyncMock()
    monkeypatch.setattr(analyze_module, "publish_stage_event", publish)

    with pytest.raises(ValueError, match="Invalid legacy Analyze evidence"):
        await worker.handle(candidate_event(trace_id, sector=None))

    publish.assert_not_awaited()
    registry.get.assert_not_called()
    adapter.get_universe.assert_not_awaited()
    adapter.get_bars.assert_not_awaited()
    worker.engine.score.assert_not_called()
    assert await row_counts(database, TradeSetupRecord, AgentMemo, StageReceipt) == (1, 1, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["incoming", "durable"])
@pytest.mark.parametrize(
    "malformed_sector",
    [
        pytest.param(False, id="false"),
        pytest.param(0, id="zero"),
        pytest.param("", id="empty-string"),
        pytest.param([], id="empty-list"),
        pytest.param({}, id="empty-dict"),
        pytest.param(None, id="null"),
    ],
)
async def test_analyze_present_malformed_sector_cannot_use_valid_fallback(
    database, monkeypatch, source, malformed_sector
):
    trace_id = str(uuid.uuid4())
    record, memo = seed_analyze(
        database,
        trace_id,
        sector="Technology" if source == "incoming" else None,
    )
    item = candidate_event(trace_id)
    if source == "incoming":
        item.payload["sector"] = malformed_sector
    else:
        memo.payload["sector"] = malformed_sector
    async with database() as session:
        session.add_all([record, memo])
        await session.commit()
    registry, adapter = forbidden_adapter()
    worker = AnalyzeAgent(registry, None)
    worker.engine.score = Mock(side_effect=AssertionError("malformed sector rescore"))
    publish = AsyncMock()
    monkeypatch.setattr(analyze_module, "publish_stage_event", publish)

    with pytest.raises(ValueError, match="Invalid legacy Analyze evidence"):
        await worker.handle(item)

    publish.assert_not_awaited()
    registry.get.assert_not_called()
    adapter.get_universe.assert_not_awaited()
    adapter.get_bars.assert_not_awaited()
    worker.engine.score.assert_not_called()
    assert await row_counts(database, TradeSetupRecord, AgentMemo, StageReceipt) == (1, 1, 0)


@pytest.mark.asyncio
async def test_analyze_adopts_memo_only_data_rejection_and_replays_terminal(
    database, monkeypatch
):
    trace_id = str(uuid.uuid4())
    memo = data_rejection_memo(trace_id)
    async with database() as session:
        session.add(memo)
        await session.commit()
    registry, adapter = forbidden_adapter()
    worker = AnalyzeAgent(registry, None)
    worker.engine.score = Mock(side_effect=AssertionError("data rejection rescore"))
    publish = AsyncMock()
    monkeypatch.setattr(analyze_module, "publish_stage_event", publish)
    item = candidate_event(trace_id, sector=None)

    await worker.handle(item)
    await worker.handle(item)

    publish.assert_not_awaited()
    registry.get.assert_not_called()
    adapter.get_universe.assert_not_awaited()
    adapter.get_bars.assert_not_awaited()
    worker.engine.score.assert_not_called()
    async with database() as session:
        receipt = await session.scalar(select(StageReceipt))
        assert receipt.event_type is None
        assert receipt.payload == memo.payload
        assert receipt.memo == memo.memo
    assert await row_counts(database, TradeSetupRecord, AgentMemo, StageReceipt) == (0, 1, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("malformation", ["missing_timeframe", "duplicate", "wrong_status"])
async def test_analyze_invalid_memo_only_evidence_stays_pending(
    database, monkeypatch, malformation
):
    trace_id = str(uuid.uuid4())
    memo = data_rejection_memo(trace_id)
    if malformation == "missing_timeframe":
        memo.payload.pop("timeframe")
    elif malformation == "wrong_status":
        memo.payload["status"] = "scored"
    rows = [memo, data_rejection_memo(trace_id)] if malformation == "duplicate" else [memo]
    async with database() as session:
        session.add_all(rows)
        await session.commit()
    registry, adapter = forbidden_adapter()
    worker = AnalyzeAgent(registry, None)
    publish = AsyncMock()
    monkeypatch.setattr(analyze_module, "publish_stage_event", publish)

    with pytest.raises(ValueError, match="legacy Analyze evidence"):
        await worker.handle(candidate_event(trace_id, sector=None))

    publish.assert_not_awaited()
    registry.get.assert_not_called()
    adapter.get_universe.assert_not_awaited()
    adapter.get_bars.assert_not_awaited()
    assert await row_counts(database, TradeSetupRecord, AgentMemo, StageReceipt) == (
        0,
        len(rows),
        0,
    )


@pytest.mark.asyncio
async def test_analyze_adopts_rejected_legacy_evidence_as_terminal(database, monkeypatch):
    trace_id = str(uuid.uuid4())
    record, memo = seed_analyze(database, trace_id, accepted=False)
    async with database() as session:
        session.add_all([record, memo])
        await session.commit()

    registry, adapter = forbidden_adapter()
    worker = AnalyzeAgent(registry, None)
    worker.engine.score = Mock(side_effect=AssertionError("legacy adoption rescored setup"))
    publish = AsyncMock()
    monkeypatch.setattr(analyze_module, "publish_stage_event", publish)
    item = candidate_event(trace_id)

    await worker.handle(item)
    await worker.handle(item)

    publish.assert_not_awaited()
    registry.get.assert_not_called()
    adapter.get_bars.assert_not_awaited()
    worker.engine.score.assert_not_called()
    async with database() as session:
        receipt = await session.scalar(select(StageReceipt))
        assert receipt.event_type is None
        assert receipt.payload == memo.payload
        assert receipt.memo == memo.memo
    assert await row_counts(database, TradeSetupRecord, AgentMemo, StageReceipt) == (1, 1, 1)


@pytest.mark.asyncio
async def test_panel_adopts_six_durable_reports_and_replays_exactly(database, monkeypatch):
    trace_id = str(uuid.uuid4())
    memos = seed_analysts(database, trace_id)
    async with database() as session:
        session.add_all(memos)
        await session.commit()

    registry, adapter = forbidden_adapter()
    worker = AnalystPanel(registry, None)
    worker.news.fetch = AsyncMock(side_effect=AssertionError("legacy adoption refetched news"))
    worker._llm_enrich = AsyncMock(side_effect=AssertionError("legacy adoption called LLM"))
    desks = (worker.news, worker.fundamental, worker.technical, worker.quant, worker.bull, worker.bear)
    for desk in desks:
        desk.analyze = Mock(side_effect=AssertionError("legacy adoption reran analyst desk"))
    publish = AsyncMock()
    monkeypatch.setattr(panel_module, "publish_stage_event", publish)
    item = setup_scored_event(trace_id)

    await worker.handle(item)
    first = copy.deepcopy(publish.await_args.kwargs)
    await worker.handle(item)

    assert publish.await_count == 2
    assert publish.await_args.kwargs == first
    assert first["event_type"] is EventType.ANALYSTS_READY
    assert first["payload"]["setup"] == item.payload["setup"]
    assert first["payload"]["total_score"] == item.payload["total_score"]
    assert first["payload"]["analysts"] == {memo.stage: memo.payload for memo in memos}
    assert first["payload"][MARKET_DATA_PAYLOAD_KEY] == item.payload[MARKET_DATA_PAYLOAD_KEY]
    registry.get.assert_not_called()
    adapter.get_bars.assert_not_awaited()
    worker.news.fetch.assert_not_awaited()
    worker._llm_enrich.assert_not_awaited()
    for desk in desks:
        desk.analyze.assert_not_called()
    assert await row_counts(database, AgentMemo, StageReceipt) == (6, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("zero_score", [0, 0.0])
async def test_panel_adopts_valid_zero_score_and_replays_exactly(
    database, monkeypatch, zero_score
):
    trace_id = str(uuid.uuid4())
    async with database() as session:
        session.add_all(seed_analysts(database, trace_id))
        await session.commit()
    registry, adapter = forbidden_adapter()
    worker = AnalystPanel(registry, None)
    worker.news.fetch = AsyncMock(side_effect=AssertionError("zero score fetched news"))
    worker._llm_enrich = AsyncMock(side_effect=AssertionError("zero score called LLM"))
    publish = AsyncMock()
    monkeypatch.setattr(panel_module, "publish_stage_event", publish)
    item = setup_scored_event(trace_id)
    item.payload["total_score"] = zero_score

    await worker.handle(item)
    first = copy.deepcopy(publish.await_args.kwargs)
    await worker.handle(item)

    assert publish.await_count == 2
    assert publish.await_args.kwargs == first
    assert first["event_type"] is EventType.ANALYSTS_READY
    assert first["payload"]["total_score"] == 0.0
    assert first["payload"]["analysts"]["news"]["confidence"] == 0.5
    registry.get.assert_not_called()
    adapter.get_bars.assert_not_awaited()
    worker.news.fetch.assert_not_awaited()
    worker._llm_enrich.assert_not_awaited()
    assert await row_counts(database, AgentMemo, StageReceipt) == (6, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_confidence", [True, "0.75"])
async def test_panel_rejects_coercible_legacy_confidence_without_receipt(
    database, monkeypatch, invalid_confidence
):
    trace_id = str(uuid.uuid4())
    memos = seed_analysts(database, trace_id)
    memos[0].payload["confidence"] = invalid_confidence
    async with database() as session:
        session.add_all(memos)
        await session.commit()
    registry, adapter = forbidden_adapter()
    worker = AnalystPanel(registry, None)
    worker.news.fetch = AsyncMock(side_effect=AssertionError("invalid confidence fetched news"))
    worker._llm_enrich = AsyncMock(side_effect=AssertionError("invalid confidence called LLM"))
    publish = AsyncMock()
    monkeypatch.setattr(panel_module, "publish_stage_event", publish)

    with pytest.raises(ValueError, match="Invalid legacy Analyst evidence"):
        await worker.handle(setup_scored_event(trace_id))

    publish.assert_not_awaited()
    registry.get.assert_not_called()
    adapter.get_bars.assert_not_awaited()
    worker.news.fetch.assert_not_awaited()
    worker._llm_enrich.assert_not_awaited()
    assert await row_counts(database, AgentMemo, StageReceipt) == (6, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_score", [True, "66", False, "", [], {}, None])
async def test_panel_rejects_coercible_incoming_total_score(
    database, monkeypatch, invalid_score
):
    trace_id = str(uuid.uuid4())
    async with database() as session:
        session.add_all(seed_analysts(database, trace_id))
        await session.commit()
    registry, adapter = forbidden_adapter()
    worker = AnalystPanel(registry, None)
    worker.news.fetch = AsyncMock(side_effect=AssertionError("invalid score fetched news"))
    worker._llm_enrich = AsyncMock(side_effect=AssertionError("invalid score called LLM"))
    publish = AsyncMock()
    monkeypatch.setattr(panel_module, "publish_stage_event", publish)
    item = setup_scored_event(trace_id)
    item.payload["total_score"] = invalid_score

    with pytest.raises(ValueError, match="Invalid legacy Analyst evidence"):
        await worker.handle(item)

    publish.assert_not_awaited()
    registry.get.assert_not_called()
    adapter.get_bars.assert_not_awaited()
    worker.news.fetch.assert_not_awaited()
    worker._llm_enrich.assert_not_awaited()
    assert await row_counts(database, AgentMemo, StageReceipt) == (6, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(("passed", "sample_size"), [(True, 120), (False, 120), (False, 0)])
async def test_backtest_adopts_stored_outcome_and_replays_exactly(
    database, monkeypatch, passed, sample_size
):
    trace_id = str(uuid.uuid4())
    result = BacktestResult(
        passed=passed,
        sample_size=sample_size,
        memo=f"Stored historical integrity {'PASS' if passed else 'FAIL'}",
    )
    memo = AgentMemo(
        trace_id=trace_id,
        stage="backtest",
        symbol="AAPL",
        market="us_equity",
        memo=result.memo,
        payload=result.model_dump(),
    )
    async with database() as session:
        session.add(memo)
        await session.commit()

    registry, adapter = forbidden_adapter()
    worker = BacktestAgent(registry, None)
    worker._run_backtest = Mock(side_effect=AssertionError("legacy adoption reran backtest"))
    publish = AsyncMock()
    monkeypatch.setattr(backtest_module, "publish_stage_event", publish)
    item = analysts_event(trace_id)

    await worker.handle(item)
    first = copy.deepcopy(publish.await_args.kwargs)
    await worker.handle(item)

    assert publish.await_count == 2
    assert publish.await_args.kwargs == first
    assert first["event_type"] is (
        EventType.BACKTEST_PASSED if passed else EventType.BACKTEST_FAILED
    )
    assert first["payload"]["backtest"] == result.model_dump()
    assert first["payload"]["setup"] == item.payload["setup"]
    assert first["payload"]["total_score"] == item.payload["total_score"]
    assert first["payload"]["analysts"] == item.payload["analysts"]
    assert first["payload"][MARKET_DATA_PAYLOAD_KEY] == item.payload[MARKET_DATA_PAYLOAD_KEY]
    registry.get.assert_not_called()
    adapter.get_bars.assert_not_awaited()
    worker._run_backtest.assert_not_called()
    assert await row_counts(database, AgentMemo, StageReceipt) == (1, 1)


@pytest.mark.asyncio
async def test_partial_analyze_evidence_stays_pending_without_external_work(
    database, monkeypatch
):
    trace_id = str(uuid.uuid4())
    _record, memo = seed_analyze(database, trace_id)
    async with database() as session:
        session.add(memo)
        await session.commit()
    registry, adapter = forbidden_adapter()
    worker = AnalyzeAgent(registry, None)
    worker.engine.score = Mock(side_effect=AssertionError("partial legacy evidence was rescored"))
    publish = AsyncMock()
    monkeypatch.setattr(analyze_module, "publish_stage_event", publish)

    with pytest.raises(ValueError, match="legacy Analyze evidence"):
        await worker.handle(candidate_event(trace_id))

    publish.assert_not_awaited()
    registry.get.assert_not_called()
    adapter.get_bars.assert_not_awaited()
    worker.engine.score.assert_not_called()
    assert await row_counts(database, AgentMemo, StageReceipt) == (1, 0)


@pytest.mark.asyncio
async def test_partial_panel_evidence_stays_pending_without_model_or_market_work(
    database, monkeypatch
):
    trace_id = str(uuid.uuid4())
    async with database() as session:
        session.add_all(seed_analysts(database, trace_id, roles=ANALYST_ROLES[:-1]))
        await session.commit()
    registry, _adapter = forbidden_adapter()
    worker = AnalystPanel(registry, None)
    worker.news.fetch = AsyncMock(side_effect=AssertionError("partial evidence fetched news"))
    worker._llm_enrich = AsyncMock(side_effect=AssertionError("partial evidence called LLM"))
    publish = AsyncMock()
    monkeypatch.setattr(panel_module, "publish_stage_event", publish)

    with pytest.raises(ValueError, match="legacy Analyst evidence"):
        await worker.handle(setup_scored_event(trace_id))

    publish.assert_not_awaited()
    registry.get.assert_not_called()
    worker.news.fetch.assert_not_awaited()
    worker._llm_enrich.assert_not_awaited()
    assert await row_counts(database, AgentMemo, StageReceipt) == (5, 0)


@pytest.mark.asyncio
async def test_inconsistent_backtest_evidence_stays_pending_without_refetch(
    database, monkeypatch
):
    trace_id = str(uuid.uuid4())
    result = BacktestResult(passed=True, sample_size=120, memo="Stored result")
    payload = result.model_dump()
    payload.pop("avg_r")
    async with database() as session:
        session.add(
            AgentMemo(
                trace_id=trace_id,
                stage="backtest",
                symbol="AAPL",
                market="us_equity",
                memo=result.memo,
                payload=payload,
            )
        )
        await session.commit()
    registry, adapter = forbidden_adapter()
    worker = BacktestAgent(registry, None)
    worker._run_backtest = Mock(side_effect=AssertionError("invalid evidence reran backtest"))
    publish = AsyncMock()
    monkeypatch.setattr(backtest_module, "publish_stage_event", publish)

    with pytest.raises(ValueError, match="legacy Backtest evidence"):
        await worker.handle(analysts_event(trace_id))

    publish.assert_not_awaited()
    registry.get.assert_not_called()
    adapter.get_bars.assert_not_awaited()
    worker._run_backtest.assert_not_called()
    assert await row_counts(database, AgentMemo, StageReceipt) == (1, 0)


@pytest.mark.asyncio
async def test_backtest_rejects_zero_sample_legacy_pass_without_publication(
    database, monkeypatch
):
    """Exact reproduction: shape validation alone used to publish this PASS."""
    trace_id = str(uuid.uuid4())
    result = BacktestResult(
        passed=True,
        sample_size=0,
        memo="Historical data integrity: PASS",
    )
    async with database() as session:
        session.add(
            AgentMemo(
                trace_id=trace_id,
                stage="backtest",
                symbol="AAPL",
                market="us_equity",
                memo=result.memo,
                payload=result.model_dump(),
            )
        )
        await session.commit()
    registry, adapter = forbidden_adapter()
    worker = BacktestAgent(registry, None)
    worker._run_backtest = Mock(side_effect=AssertionError("zero-sample PASS reran backtest"))
    publish = AsyncMock()
    monkeypatch.setattr(backtest_module, "publish_stage_event", publish)

    with pytest.raises(ValueError, match="Invalid legacy Backtest evidence"):
        await worker.handle(analysts_event(trace_id))

    publish.assert_not_awaited()
    registry.get.assert_not_called()
    adapter.get_bars.assert_not_awaited()
    worker._run_backtest.assert_not_called()
    assert await row_counts(database, AgentMemo, StageReceipt) == (1, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides",
    [
        {"win_rate": 0.5},
        {"expectancy": 1.25},
        {"memo": "Historical data integrity: FAIL — contradictory outcome"},
        {"passed": False, "memo": "Historical data integrity: PASS"},
    ],
)
async def test_backtest_rejects_semantically_impossible_legacy_results(
    database, monkeypatch, overrides
):
    trace_id = str(uuid.uuid4())
    values = {
        "passed": True,
        "sample_size": 120,
        "memo": "Historical data integrity: PASS",
    }
    values.update(overrides)
    result = BacktestResult(**values)
    async with database() as session:
        session.add(
            AgentMemo(
                trace_id=trace_id,
                stage="backtest",
                symbol="AAPL",
                market="us_equity",
                memo=result.memo,
                payload=result.model_dump(),
            )
        )
        await session.commit()
    registry, adapter = forbidden_adapter()
    worker = BacktestAgent(registry, None)
    worker._run_backtest = Mock(side_effect=AssertionError("invalid result reran backtest"))
    publish = AsyncMock()
    monkeypatch.setattr(backtest_module, "publish_stage_event", publish)

    with pytest.raises(ValueError, match="Invalid legacy Backtest evidence"):
        await worker.handle(analysts_event(trace_id))

    publish.assert_not_awaited()
    registry.get.assert_not_called()
    adapter.get_bars.assert_not_awaited()
    worker._run_backtest.assert_not_called()
    assert await row_counts(database, AgentMemo, StageReceipt) == (1, 0)


@pytest.mark.asyncio
async def test_backtest_below_threshold_commits_terminal_receipt_on_both_deliveries(
    database, monkeypatch
):
    trace_id = str(uuid.uuid4())
    registry, adapter = forbidden_adapter()
    worker = BacktestAgent(registry, None)
    worker._run_backtest = Mock(side_effect=AssertionError("below-threshold backtest ran"))
    publish = AsyncMock()
    monkeypatch.setattr(backtest_module, "publish_stage_event", publish)
    item = analysts_event(trace_id)
    item.payload["total_score"] = backtest_module.settings.top_setup_score_threshold - 1

    await worker.handle(item)
    async with database() as session:
        first = await session.scalar(select(StageReceipt))
        first_state = (first.payload, first.memo, first.created_at)
    await worker.handle(item)

    publish.assert_not_awaited()
    registry.get.assert_not_called()
    adapter.get_bars.assert_not_awaited()
    worker._run_backtest.assert_not_called()
    async with database() as session:
        receipt = await session.scalar(select(StageReceipt))
        assert (receipt.payload, receipt.memo, receipt.created_at) == first_state
        assert receipt.event_type is None
        assert receipt.payload["status"] == "below_top_threshold"
        assert receipt.payload["total_score"] == item.payload["total_score"]
        assert receipt.payload["setup"] == item.payload["setup"]
        assert receipt.payload["analysts"] == item.payload["analysts"]
        assert receipt.payload[MARKET_DATA_PAYLOAD_KEY] == item.payload[MARKET_DATA_PAYLOAD_KEY]
        assert "backtest" not in receipt.payload
        assert "Backtest skipped" in receipt.memo
    assert await row_counts(database, AgentMemo, StageReceipt) == (0, 1)
