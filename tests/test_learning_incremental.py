import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.agents.learn import LearnAgent, LearningChangeProbe, SQLAlchemyLearningCursor
from src.learning.adaptive import AdaptiveRules
from src.models.db import (
    AgentMemo,
    Base,
    CloseEventReceipt,
    RuleProposal,
    TradeJournal,
    TradeRecord,
)


async def _database(monkeypatch, *, cursor: bool = True):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
        if cursor:
            await connection.execute(
                text(
                    "CREATE TABLE IF NOT EXISTS learning_change_state ("
                    "id INTEGER PRIMARY KEY, version BIGINT NOT NULL, "
                    "checkpoint_version BIGINT NULL, "
                    "checkpoint_generation VARCHAR(64) NULL)"
                )
            )
            await connection.execute(
                text(
                    "INSERT INTO learning_change_state "
                    "(id, version, checkpoint_version, checkpoint_generation) "
                    "VALUES (1, 0, NULL, NULL)"
                )
            )
    monkeypatch.setattr("src.agents.learn.async_session", factory)
    learning_rules = AdaptiveRules()
    monkeypatch.setattr("src.agents.learn.rules", learning_rules)
    monkeypatch.setattr("src.agents.learn.settings.callosum_api_key", "")
    return engine, factory, learning_rules


def _closed_trade(trace_id: str, pnl: float, closed_at: datetime) -> TradeRecord:
    return TradeRecord(
        trace_id=trace_id,
        symbol="AAPL",
        market="us_equity",
        direction="LONG",
        entry_price=100.0,
        stop_loss=98.0,
        target_price=104.0,
        quantity=0,
        initial_quantity=10,
        status="closed",
        exit_price=100 + pnl,
        pnl_pct=pnl,
        r_multiple=pnl / 2,
        realized_pnl=pnl * 10,
        fees=0,
        close_reason="target_hit" if pnl > 0 else "stop_hit",
        opened_at=closed_at - timedelta(minutes=5),
        closed_at=closed_at,
    )


def _close_event(trade: TradeRecord):
    from src.models.schemas import EventType, MarketType, PipelineStage, TradeEvent

    return TradeEvent(
        trace_id=trade.trace_id,
        event_type=EventType.TRADE_CLOSED,
        stage=PipelineStage.MONITOR,
        symbol=trade.symbol,
        market=MarketType.US_EQUITY,
        timestamp=trade.closed_at.replace(tzinfo=UTC),
        payload={
            "pnl_pct": trade.pnl_pct,
            "r_multiple": trade.r_multiple,
            "reason": trade.close_reason,
            "entry": trade.entry_price,
            "stop": trade.stop_loss,
            "target": trade.target_price,
            "direction": trade.direction,
            "closed_at": trade.closed_at.isoformat(),
        },
    )


async def _bump_source_version(session) -> None:
    # Tests write the source row and version in this same transaction, just as the
    # required central PostgreSQL/SQLite triggers must do in production.
    await session.execute(
        text("UPDATE learning_change_state SET version = version + 1 WHERE id = 1")
    )


async def _no_tape(_trades):
    return {}


def _forbid_history_reads(agent, monkeypatch) -> None:
    async def forbidden(*_args, **_kwargs):
        raise AssertionError("unchanged cursor attempted history/tape work")

    monkeypatch.setattr(agent, "_preload_tape_context", forbidden)
    monkeypatch.setattr(agent, "_complete_history", forbidden)
    monkeypatch.setattr(agent, "_canonical_candidate", forbidden)
    monkeypatch.setattr(agent, "_update_kpis", forbidden)


@pytest.mark.asyncio
async def test_unchanged_durable_cursor_skips_history_and_restores_after_restart(
    monkeypatch,
):
    engine, factory, _ = await _database(monkeypatch)
    trade = _closed_trade("unchanged-cursor", -2.0, datetime(2026, 1, 2, 15))
    async with factory() as session:
        session.add(trade)
        await session.commit()
    cursor = SQLAlchemyLearningCursor()
    agent = LearnAgent(None, change_cursor=cursor)
    monkeypatch.setattr(agent, "_charts_from_tape", _no_tape)
    try:
        assert await agent.catch_up() == 1
        async with factory() as session:
            row = (
                (
                    await session.execute(
                        text(
                            "SELECT version, checkpoint_version, checkpoint_generation "
                            "FROM learning_change_state WHERE id = 1"
                        )
                    )
                )
                .mappings()
                .one()
            )
            assert row["version"] == row["checkpoint_version"] == 0
            assert row["checkpoint_generation"] == "receipted-history-v1"

        # A new agent and empty live rules model a process restart. Only the
        # singleton adaptive row and cursor row are needed for this no-op pass.
        restored = AdaptiveRules()
        monkeypatch.setattr("src.agents.learn.rules", restored)
        restarted = LearnAgent(None, change_cursor=cursor)
        _forbid_history_reads(restarted, monkeypatch)
        assert await restarted.catch_up() == 0
        assert restored.recent_pnls == [-2.0]
        assert list(restored.lesson_by_trace) == [trade.trace_id]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_late_fee_and_backdated_memo_invalidate_cursor_and_remain_idempotent(
    monkeypatch,
):
    engine, factory, learning_rules = await _database(monkeypatch)
    trade = _closed_trade("late-fee-and-memo", -10.0, datetime(2026, 1, 2, 15))
    async with factory() as session:
        session.add(trade)
        await session.commit()
        trade_id = trade.id
    agent = LearnAgent(None, change_cursor=SQLAlchemyLearningCursor())
    monkeypatch.setattr(agent, "_charts_from_tape", _no_tape)
    try:
        assert await agent.catch_up() == 1
        async with factory() as session:
            persisted = await session.get(TradeRecord, trade_id)
            persisted.pnl_pct = -10.1
            persisted.r_multiple = -5.05
            persisted.realized_pnl = -101.0
            persisted.fees = 1.0
            # This memo arrives late but carries an old timestamp. A closed_at or
            # created_at high-water mark would incorrectly leave it unseen.
            session.add(
                AgentMemo(
                    trace_id=trade.trace_id,
                    stage="analyze",
                    symbol=trade.symbol,
                    market=trade.market,
                    memo="Late chart reconstruction",
                    payload={"context": {"structure": "uptrend", "candle": "hammer", "adx": 31}},
                    created_at=datetime(2020, 1, 1),
                )
            )
            await _bump_source_version(session)
            await session.commit()

        assert await agent.catch_up() == 1
        assert learning_rules.recent_pnls == [-10.1]
        async with factory() as session:
            journal = (
                await session.execute(
                    select(TradeJournal).where(TradeJournal.trace_id == trade.trace_id)
                )
            ).scalar_one()
            receipt = (
                await session.execute(
                    select(CloseEventReceipt).where(CloseEventReceipt.trace_id == trade.trace_id)
                )
            ).scalar_one()
            assert journal.chart_context["structure"] == "uptrend"
            assert journal.chart_context["candle"] == "hammer"
            assert "-10.10%" in journal.insights
            assert receipt.payload["pnl_pct"] == -10.1
            assert receipt.payload["context"]["structure"] == "uptrend"

        assert await agent.catch_up() == 0
        async with factory() as session:
            assert len((await session.execute(select(CloseEventReceipt))).scalars().all()) == 1
            assert len((await session.execute(select(TradeJournal))).scalars().all()) == 1
            assert len((await session.execute(select(RuleProposal))).scalars().all()) == 1
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_out_of_order_close_arrival_is_not_hidden_by_checkpoint(monkeypatch):
    engine, factory, learning_rules = await _database(monkeypatch)
    newer = _closed_trade("newer-first", 2.0, datetime(2026, 1, 3, 15))
    older = _closed_trade("older-arrives-late", -1.0, datetime(2026, 1, 1, 15))
    async with factory() as session:
        session.add(newer)
        await session.commit()
    agent = LearnAgent(None, change_cursor=SQLAlchemyLearningCursor())
    monkeypatch.setattr(agent, "_charts_from_tape", _no_tape)
    try:
        assert await agent.catch_up() == 1
        async with factory() as session:
            session.add(older)
            await _bump_source_version(session)
            await session.commit()

        assert await agent.catch_up() == 1
        assert learning_rules.recent_pnls == [-1.0, 2.0]
        assert learning_rules.consecutive_losses == 0
        assert list(learning_rules.lesson_by_trace) == [older.trace_id, newer.trace_id]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_failed_catch_up_rolls_back_cursor_and_effects_then_retries(monkeypatch):
    engine, factory, learning_rules = await _database(monkeypatch)
    trade = _closed_trade("catch-up-rollback", -2.0, datetime(2026, 1, 2, 15))
    async with factory() as session:
        session.add(trade)
        await session.commit()
    original_commit = AsyncSession.commit
    failed = False

    async def fail_once(session):
        nonlocal failed
        if not failed:
            failed = True
            raise RuntimeError("interrupted before learning commit")
        await original_commit(session)

    monkeypatch.setattr(AsyncSession, "commit", fail_once)
    agent = LearnAgent(None, change_cursor=SQLAlchemyLearningCursor())
    monkeypatch.setattr(agent, "_charts_from_tape", _no_tape)
    try:
        with pytest.raises(RuntimeError, match="interrupted before learning commit"):
            await agent.catch_up()
        async with factory() as session:
            assert (await session.execute(select(CloseEventReceipt))).scalars().all() == []
            assert (await session.execute(select(TradeJournal))).scalars().all() == []
            checkpoint = (
                await session.execute(
                    text("SELECT checkpoint_version FROM learning_change_state WHERE id = 1")
                )
            ).scalar_one()
            assert checkpoint is None
        assert learning_rules.recent_pnls == []

        monkeypatch.setattr(AsyncSession, "commit", original_commit)
        assert await agent.catch_up() == 1
        assert await agent.catch_up() == 0
        assert learning_rules.recent_pnls == [-2.0]
        async with factory() as session:
            assert len((await session.execute(select(CloseEventReceipt))).scalars().all()) == 1
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_lost_catch_up_commit_response_recovers_from_cursor_without_rescan(
    monkeypatch,
):
    engine, factory, learning_rules = await _database(monkeypatch)
    trade = _closed_trade("catch-up-response-loss", -2.0, datetime(2026, 1, 2, 15))
    async with factory() as session:
        session.add(trade)
        await session.commit()
    original_commit = AsyncSession.commit
    response_lost = False

    async def commit_then_lose_response(session):
        nonlocal response_lost
        if not response_lost:
            response_lost = True
            await original_commit(session)
            raise RuntimeError("catch-up committed but response was lost")
        await original_commit(session)

    monkeypatch.setattr(AsyncSession, "commit", commit_then_lose_response)
    agent = LearnAgent(None, change_cursor=SQLAlchemyLearningCursor())
    monkeypatch.setattr(agent, "_charts_from_tape", _no_tape)
    try:
        with pytest.raises(RuntimeError, match="response was lost"):
            await agent.catch_up()
        assert learning_rules.recent_pnls == []

        # The receipt, snapshot, and checkpoint committed atomically. Retry adopts
        # that durable snapshot instead of repeating a model call or history scan.
        monkeypatch.setattr(AsyncSession, "commit", original_commit)
        _forbid_history_reads(agent, monkeypatch)
        assert await agent.catch_up() == 0
        assert learning_rules.recent_pnls == [-2.0]
        async with factory() as session:
            assert len((await session.execute(select(CloseEventReceipt))).scalars().all()) == 1
            assert len((await session.execute(select(TradeJournal))).scalars().all()) == 1
            assert len((await session.execute(select(RuleProposal))).scalars().all()) == 1
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_writer_racing_rebuild_stays_dirty_for_next_pass(monkeypatch):
    engine, factory, learning_rules = await _database(monkeypatch)
    trade = _closed_trade("racing-late-fee", -10.0, datetime(2026, 1, 2, 15))
    async with factory() as session:
        session.add(trade)
        await session.commit()
        trade_id = trade.id

    class RacingCursor:
        def __init__(self):
            self.version = 0
            self.saved = None
            self.raced = False

        async def probe(self, _session, *, generation):
            assert generation == "receipted-history-v1"
            return LearningChangeProbe(self.version, self.saved)

        async def checkpoint(self, session, version, *, generation):
            assert generation == "receipted-history-v1"
            self.saved = version
            if not self.raced:
                self.raced = True
                # The canonical candidate has already been built. This source write
                # and version advance commit with checkpoint=0, never checkpoint=1.
                persisted = await session.get(TradeRecord, trade_id)
                persisted.pnl_pct = -10.2
                persisted.r_multiple = -5.1
                self.version += 1

    cursor = RacingCursor()
    agent = LearnAgent(None, change_cursor=cursor)
    monkeypatch.setattr(agent, "_charts_from_tape", _no_tape)
    try:
        assert await agent.catch_up() == 1
        assert cursor.saved == 0
        assert cursor.version == 1
        assert learning_rules.recent_pnls == [-10.0]

        # Equality with a post-scan version would have skipped this late fee. The
        # start-version checkpoint deliberately leaves the next pass dirty.
        assert await agent.catch_up() == 1
        assert learning_rules.recent_pnls == [-10.2]
        assert cursor.saved == 1
        assert await agent.catch_up() == 0
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_missing_cursor_conservatively_rescans_and_sees_unversioned_late_fee(
    monkeypatch,
):
    engine, factory, learning_rules = await _database(monkeypatch, cursor=False)
    trade = _closed_trade("full-scan-fallback", -10.0, datetime(2026, 1, 2, 15))
    async with factory() as session:
        session.add(trade)
        await session.commit()
        trade_id = trade.id
    agent = LearnAgent(None)
    monkeypatch.setattr(agent, "_charts_from_tape", _no_tape)
    original_complete = agent._complete_history
    calls = 0

    async def counted_complete(session, tape_context):
        nonlocal calls
        calls += 1
        return await original_complete(session, tape_context)

    monkeypatch.setattr(agent, "_complete_history", counted_complete)
    try:
        assert await agent.catch_up() == 1
        assert await agent.catch_up() == 0
        assert calls == 2
        async with factory() as session:
            persisted = await session.get(TradeRecord, trade_id)
            persisted.pnl_pct = -10.3
            persisted.r_multiple = -5.15
            # No cursor/version exists in this compatibility configuration.
            await session.commit()
        assert await agent.catch_up() == 1
        assert calls == 3
        assert learning_rules.recent_pnls == [-10.3]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_coalesced_slow_journal_does_not_block_unrelated_close(monkeypatch):
    engine, factory, learning_rules = await _database(monkeypatch)
    slow = _closed_trade("slow-journal", -2.0, datetime(2026, 1, 2, 14))
    fast = _closed_trade("fast-journal", -3.0, datetime(2026, 1, 2, 15))
    async with factory() as session:
        session.add_all([slow, fast])
        await session.commit()
    monkeypatch.setattr("src.agents.learn.settings.callosum_api_key", "test-key")
    agent = LearnAgent(None)
    started = asyncio.Event()
    release = asyncio.Event()
    calls = []

    async def model(event, *_args):
        calls.append(event.trace_id)
        if event.trace_id == slow.trace_id:
            started.set()
            await release.wait()
        # Deterministic output is sufficient here; the test is about scheduling and
        # coalescing, not model provenance.
        return agent._fallback_journal(event, *_args[:3], context=_args[-1])

    monkeypatch.setattr(agent, "_llm_journal", model)
    try:
        slow_deliveries = [asyncio.create_task(agent.handle(_close_event(slow))) for _ in range(3)]
        await started.wait()
        await asyncio.wait_for(agent.handle(_close_event(fast)), timeout=2)
        assert calls == [slow.trace_id, fast.trace_id]
        assert learning_rules.recent_pnls == [-3.0]

        release.set()
        await asyncio.gather(*slow_deliveries)
        await agent.handle(_close_event(slow))
        assert calls == [slow.trace_id, fast.trace_id]
        assert learning_rules.recent_pnls == [-2.0, -3.0]
        async with factory() as session:
            assert len((await session.execute(select(CloseEventReceipt))).scalars().all()) == 2
            assert len((await session.execute(select(TradeJournal))).scalars().all()) == 2
    finally:
        release.set()
        await engine.dispose()
