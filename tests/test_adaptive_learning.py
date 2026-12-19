import asyncio
import multiprocessing as mp
import os
import traceback
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from urllib.parse import quote

import pytest
from sqlalchemy import inspect, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.agents.learn import LearnAgent, performance_health
from src.learning.adaptive import (
    AdaptiveRules,
    classify_close,
    is_canned_insight,
    lesson_from_close,
)
from src.models.db import (
    AdaptiveState,
    Base,
    CloseEventReceipt,
    RuleProposal,
    SystemKPI,
    TradeJournal,
    TradeRecord,
)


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
        close_reason="stop_hit",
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


def _sqlite_process_worker(
    database_url, trace_id, index, start, verify, committed, final
):
    """Real spawned writer; queue payloads contain only picklable values."""
    from src.agents import learn

    async def run():
        engine = create_async_engine(database_url)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        learn.async_session = factory
        learn.rules = AdaptiveRules()
        learn.settings.callosum_api_key = ""
        agent = learn.LearnAgent(None)
        try:
            async with factory() as session:
                trade = (
                    await session.execute(
                        select(TradeRecord).where(TradeRecord.trace_id == trace_id)
                    )
                ).scalar_one()
            event = _close_event(trade)
            if index == 0:
                original_commit = AsyncSession.commit

                async def commit_then_lose_response(session):
                    await original_commit(session)
                    raise RuntimeError("SQLite committed but its response was lost")

                AsyncSession.commit = commit_then_lose_response
            await agent.handle(event)
            committed.put(
                {
                    "ok": True,
                    "index": index,
                    "version": learn.rules.snapshot_version,
                }
            )
            if not verify.wait(20):
                raise TimeoutError("parent did not release final verification")

            async with factory() as session:
                adaptive = (await session.execute(select(AdaptiveState))).scalar_one()
                durable_version = adaptive.version
            # Reproduce the old same-version in-memory divergence. Only the
            # authoritative receipt path may repair this, not an ordinary candidate.
            learn.rules.recent_pnls = [999.0]
            learn.rules.snapshot_version = durable_version
            learn.rules._snapshot_loaded = True
            await agent.handle(event)
            final.put(
                {
                    "ok": True,
                    "index": index,
                    "version": learn.rules.snapshot_version,
                    "pnls": learn.rules.recent_pnls,
                }
            )
        except Exception as exc:
            error = {
                "ok": False,
                "index": index,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
            committed.put(error)
            final.put(dict(error))
        finally:
            await engine.dispose()

    try:
        if not start.wait(20):
            raise TimeoutError("parent did not release SQLite writers")
        asyncio.run(run())
    except Exception as exc:
        error = {
            "ok": False,
            "index": index,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        committed.put(error)
        final.put(dict(error))


def _run_sqlite_processes(database_urls, traces):
    ctx = mp.get_context("spawn")
    start = ctx.Event()
    verify = ctx.Event()
    committed = ctx.Queue()
    final = ctx.Queue()
    processes = [
        ctx.Process(
            target=_sqlite_process_worker,
            args=(database_url, trace, index, start, verify, committed, final),
        )
        for index, (database_url, trace) in enumerate(zip(database_urls, traces, strict=True))
    ]
    for process in processes:
        process.start()
    try:
        start.set()
        commits = [committed.get(timeout=45) for _ in processes]
        assert all(result["ok"] for result in commits), commits
        # Every serialized close changed the canonical payload exactly once,
        # including the real commit whose response was lost in worker zero.
        assert sorted(result["version"] for result in commits) == [1, 2, 3, 4]
        verify.set()
        live = [final.get(timeout=45) for _ in processes]
        assert all(result["ok"] for result in live), live
        for result in live:
            assert result["version"] == 4
            assert result["pnls"] == [-1.0, -2.0, -3.0, -4.0]
    finally:
        verify.set()
        for process in processes:
            process.join(10)
            if process.is_alive():
                process.terminate()
                process.join(5)
        committed.close()
        final.close()
    assert all(process.exitcode == 0 for process in processes)
    return commits, live


def _postgres_migration_worker(database_url, start, results, index):
    from src.models import db

    async def run():
        engine = create_async_engine(database_url)
        db.engine = engine
        try:
            await db.init_db()
        finally:
            await engine.dispose()

    try:
        if not start.wait(20):
            raise TimeoutError("parent did not release migration workers")
        asyncio.run(run())
        results.put({"ok": True, "index": index})
    except Exception as exc:
        results.put(
            {
                "ok": False,
                "index": index,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )


async def _learning_database(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    monkeypatch.setattr("src.agents.learn.async_session", factory)
    learning_rules = AdaptiveRules()
    monkeypatch.setattr("src.agents.learn.rules", learning_rules)
    monkeypatch.setattr("src.agents.learn.settings.callosum_api_key", "")
    return engine, factory, learning_rules


@pytest.mark.asyncio
@pytest.mark.parametrize("existing_snapshot", [False, True])
async def test_sqlite_multiprocess_first_writers_converge_and_recover_response_loss(
    tmp_path, existing_snapshot
):
    database_url = f"sqlite+aiosqlite:///{tmp_path / 'learning-multiprocess.db'}"
    engine = create_async_engine(database_url)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    traces = [f"sqlite-process-{index}" for index in range(4)]
    async with factory() as session:
        session.add_all(
            [
                _closed_trade(
                    trace,
                    -float(index + 1),
                    datetime(2026, 1, 1, 14) + timedelta(hours=index),
                )
                for index, trace in enumerate(traces)
            ]
        )
        if existing_snapshot:
            session.add(AdaptiveState(id=1, payload={}, version=0))
        await session.commit()
    await engine.dispose()

    _run_sqlite_processes([database_url] * 4, traces)

    engine = create_async_engine(database_url)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        assert len((await session.execute(select(CloseEventReceipt))).scalars().all()) == 4
        assert len((await session.execute(select(TradeJournal))).scalars().all()) == 4
        assert len((await session.execute(select(RuleProposal))).scalars().all()) == 4
        adaptive = (await session.execute(select(AdaptiveState))).scalar_one()
        assert adaptive.version == 4
        assert adaptive.payload["recent_pnls"] == [-1.0, -2.0, -3.0, -4.0]
    await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("absolute", [False, True], ids=["relative-alias", "absolute-uri"])
@pytest.mark.parametrize("existing_snapshot", [False, True])
async def test_sqlite_uri_aliases_share_one_process_lock(
    tmp_path, monkeypatch, absolute, existing_snapshot
):
    database = tmp_path / "learning alias.db" if absolute else "learning alias.db"
    if not absolute:
        # Spawned children inherit this working directory, so these exercise the
        # exact plain/file:relative aliases rather than two temporary databases.
        monkeypatch.chdir(tmp_path)
    encoded = quote(str(database), safe="/")
    plain_url = f"sqlite+aiosqlite:///{encoded}"
    uri_url = f"sqlite+aiosqlite:///file:{encoded}?uri=true"
    engine = create_async_engine(plain_url)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    traces = [f"sqlite-alias-{absolute}-{index}" for index in range(4)]
    async with factory() as session:
        session.add_all(
            [
                _closed_trade(
                    trace,
                    -float(index + 1),
                    datetime(2026, 1, 1, 14) + timedelta(hours=index),
                )
                for index, trace in enumerate(traces)
            ]
        )
        if existing_snapshot:
            session.add(AdaptiveState(id=1, payload={}, version=0))
        await session.commit()
    await engine.dispose()

    _run_sqlite_processes([plain_url, uri_url, uri_url, plain_url], traces)

    # Read through the URI alias as well: all four workers must have used this
    # one database and one canonical realpath-based sidecar.
    engine = create_async_engine(uri_url)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        assert len((await session.execute(select(CloseEventReceipt))).scalars().all()) == 4
        assert len((await session.execute(select(TradeJournal))).scalars().all()) == 4
        adaptive = (await session.execute(select(AdaptiveState))).scalar_one()
        assert adaptive.version == 4
        assert adaptive.payload["recent_pnls"] == [-1.0, -2.0, -3.0, -4.0]
    await engine.dispose()
    sidecar = tmp_path / "learning alias.db.adaptive.lock"
    assert sidecar.is_file()
    assert list(tmp_path.rglob("*.adaptive.lock")) == [sidecar]


@pytest.mark.asyncio
@pytest.mark.parametrize("uri_enabled", [False, True], ids=["literal-file", "uri-true"])
async def test_sqlite_file_prefix_relative_and_absolute_aliases_converge(
    tmp_path, monkeypatch, uri_enabled
):
    monkeypatch.chdir(tmp_path)
    actual = tmp_path / ("literal.db" if uri_enabled else "file:literal.db")
    unexpected = tmp_path / ("file:literal.db" if uri_enabled else "literal.db")
    encoded_actual = quote(str(actual), safe="/")
    if uri_enabled:
        relative_url = "sqlite+aiosqlite:///file:literal.db?uri=true"
        absolute_url = f"sqlite+aiosqlite:///file:{encoded_actual}?uri=true"
    else:
        relative_url = "sqlite+aiosqlite:///file:literal.db"
        absolute_url = f"sqlite+aiosqlite:///{encoded_actual}"
    engine = create_async_engine(relative_url)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    traces = [f"sqlite-literal-{uri_enabled}-{index}" for index in range(4)]
    async with factory() as session:
        session.add_all(
            [
                _closed_trade(
                    trace,
                    -float(index + 1),
                    datetime(2026, 1, 1, 14) + timedelta(hours=index),
                )
                for index, trace in enumerate(traces)
            ]
        )
        await session.commit()
    await engine.dispose()

    _run_sqlite_processes([relative_url, absolute_url, absolute_url, relative_url], traces)

    engine = create_async_engine(absolute_url)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        assert len((await session.execute(select(CloseEventReceipt))).scalars().all()) == 4
        assert len((await session.execute(select(TradeJournal))).scalars().all()) == 4
        adaptive = (await session.execute(select(AdaptiveState))).scalar_one()
        assert adaptive.version == 4
        assert adaptive.payload["recent_pnls"] == [-1.0, -2.0, -3.0, -4.0]
    await engine.dispose()
    sidecar = actual.with_name(actual.name + ".adaptive.lock")
    assert actual.is_file()
    assert not unexpected.exists()
    assert sidecar.is_file()
    assert list(tmp_path.rglob("*.adaptive.lock")) == [sidecar]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "database_url",
    [
        "sqlite+aiosqlite:///:memory:",
        "sqlite+aiosqlite:///file::memory:?uri=true",
        "sqlite+aiosqlite:///file:learning-shared?mode=memory&cache=shared&uri=true",
    ],
)
async def test_sqlite_memory_urls_do_not_get_filesystem_sidecars(
    monkeypatch, database_url
):
    from src.agents.learn import _sqlite_snapshot_lock_path

    engine = create_async_engine(database_url)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr("src.agents.learn.async_session", factory)
    assert _sqlite_snapshot_lock_path() is None
    await engine.dispose()


@pytest.mark.asyncio
async def test_sqlite_all_driver_uri_true_form_strip_file_prefix(
    tmp_path, monkeypatch
):
    from src.agents.learn import _sqlite_snapshot_lock_path

    monkeypatch.chdir(tmp_path)
    expected = os.path.realpath(tmp_path / "literal.db") + ".adaptive.lock"
    for value in ("true", "TRUE", "1", "yes", "on", "y", "t"):
        engine = create_async_engine(f"sqlite+aiosqlite:///file:literal.db?uri={value}")
        factory = async_sessionmaker(engine, expire_on_commit=False)
        monkeypatch.setattr("src.agents.learn.async_session", factory)
        assert _sqlite_snapshot_lock_path() == expected
        await engine.dispose()


@pytest.mark.asyncio
async def test_postgresql_concurrent_legacy_init_db_is_serialized():
    database_url = os.environ.get("LEARNING_TEST_POSTGRESQL_URL")
    if not database_url:
        pytest.skip("set LEARNING_TEST_POSTGRESQL_URL for isolated PostgreSQL validation")
    engine = create_async_engine(database_url)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.drop_all)
        await connection.execute(
            text(
                "CREATE TABLE trade_journals ("
                "id SERIAL PRIMARY KEY, trace_id VARCHAR(36) NOT NULL, "
                "symbol VARCHAR(32) NOT NULL, what_worked TEXT NOT NULL, "
                "what_failed TEXT NOT NULL, setup_valid BOOLEAN NOT NULL, "
                "risk_rules_worked BOOLEAN NOT NULL, insights TEXT NOT NULL, "
                "created_at TIMESTAMP NOT NULL DEFAULT NOW())"
            )
        )
        await connection.execute(
            text(
                "CREATE TABLE close_event_receipts ("
                "trace_id VARCHAR(36) PRIMARY KEY, symbol VARCHAR(32) NOT NULL, "
                "created_at TIMESTAMP NOT NULL DEFAULT NOW())"
            )
        )
        await connection.execute(
            text(
                "CREATE TABLE adaptive_state (id INTEGER PRIMARY KEY, "
                "payload JSON NOT NULL, updated_at TIMESTAMP NOT NULL DEFAULT NOW())"
            )
        )
        await connection.execute(
            text(
                "CREATE TABLE rule_proposals (id SERIAL PRIMARY KEY, "
                "rule_name VARCHAR(64) NOT NULL, description TEXT NOT NULL, "
                "status VARCHAR(16) NOT NULL, "
                "created_at TIMESTAMP NOT NULL DEFAULT NOW())"
            )
        )
        await connection.execute(
            text(
                "INSERT INTO trade_journals (trace_id, symbol, what_worked, "
                "what_failed, setup_valid, risk_rules_worked, insights) VALUES "
                "('legacy-pg', 'AAPL', '', '', TRUE, TRUE, "
                "'Independent legacy observation preserved during migration')"
            )
        )
        await connection.execute(
            text("INSERT INTO adaptive_state (id, payload) VALUES (1, '{}')")
        )
        await connection.execute(
            text(
                "INSERT INTO rule_proposals (rule_name, description, status) VALUES "
                "('kimi_close_observation', "
                "'Independent legacy observation preserved during migration', 'advisory')"
            )
        )
    await engine.dispose()

    ctx = mp.get_context("spawn")
    start = ctx.Event()
    results = ctx.Queue()
    processes = [
        ctx.Process(
            target=_postgres_migration_worker,
            args=(database_url, start, results, index),
        )
        for index in range(4)
    ]
    for process in processes:
        process.start()
    try:
        start.set()
        outcomes = [results.get(timeout=45) for _ in processes]
        assert all(result["ok"] for result in outcomes), outcomes
    finally:
        for process in processes:
            process.join(10)
            if process.is_alive():
                process.terminate()
                process.join(5)
        results.close()
    assert all(process.exitcode == 0 for process in processes)

    engine = create_async_engine(database_url)
    async with engine.begin() as connection:
        columns = await connection.run_sync(
            lambda sync: {
                table: {column["name"] for column in inspect(sync).get_columns(table)}
                for table in (
                    "trade_journals",
                    "close_event_receipts",
                    "adaptive_state",
                    "rule_proposals",
                )
            }
        )
        indexes = await connection.run_sync(
            lambda sync: {
                index["name"] for index in inspect(sync).get_indexes("rule_proposals")
            }
        )
        origin = (
            await connection.execute(
                text("SELECT origin FROM trade_journals WHERE trace_id='legacy-pg'")
            )
        ).scalar_one()
        version = (
            await connection.execute(text("SELECT version FROM adaptive_state WHERE id=1"))
        ).scalar_one()
    assert {"origin", "chart_context"} <= columns["trade_journals"]
    assert "payload" in columns["close_event_receipts"]
    assert "version" in columns["adaptive_state"]
    assert "trace_id" in columns["rule_proposals"]
    assert "ix_rule_proposals_trace_id" in indexes
    assert origin == "authored"
    assert version == 0
    await engine.dispose()


def test_performance_health_requires_samples_and_positive_expectancy():
    assert performance_health(0, 0.0) == "INSUFFICIENT_EVIDENCE"
    assert performance_health(29, 1.0) == "INSUFFICIENT_EVIDENCE"
    assert performance_health(30, float("nan")) == "INSUFFICIENT_EVIDENCE"
    assert performance_health(30, 0.0) == "NEEDS_REVIEW"
    assert performance_health(30, -0.1) == "NEEDS_REVIEW"
    assert performance_health(30, 0.1) == "OBSERVING"


def test_performance_health_values_fit_database_column():
    max_length = SystemKPI.__table__.c.system_health.type.length
    for count, expectancy in ((0, 0.0), (30, float("nan")), (30, -0.1), (30, 0.1)):
        assert len(performance_health(count, expectancy)) <= max_length


def test_existing_kpi_health_column_is_widened_without_trade_changes(monkeypatch):
    from src.models import db

    class Inspector:
        health_length = 16

        def get_table_names(self):
            return ["trades", "system_kpis"]

        def get_columns(self, table):
            if table == "trades":
                return [{"name": name} for name in db._TRADE_ADDITIONS]
            return [
                {"name": "system_health", "type": SimpleNamespace(length=self.health_length)}
            ]

    class Connection:
        def __init__(self):
            self.statements = []

        def execute(self, statement):
            self.statements.append(str(statement))

    connection = Connection()
    monkeypatch.setattr(db, "inspect", lambda _connection: Inspector())

    db._migrate_columns(connection)

    assert connection.statements == [
        "ALTER TABLE system_kpis ALTER COLUMN system_health TYPE VARCHAR(32)"
    ]

    Inspector.health_length = 32
    repeated = Connection()
    db._migrate_columns(repeated)
    assert repeated.statements == []


@pytest.mark.asyncio
async def test_close_effect_commit_failure_rolls_back_and_retries_once(monkeypatch):
    from src.models.schemas import EventType, MarketType, PipelineStage, TradeEvent

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    monkeypatch.setattr("src.agents.learn.async_session", factory)
    learning_rules = AdaptiveRules()
    monkeypatch.setattr("src.agents.learn.rules", learning_rules)
    event = TradeEvent(
        trace_id="atomic-close",
        event_type=EventType.TRADE_CLOSED,
        stage=PipelineStage.MONITOR,
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        payload={
            "pnl_pct": -2.0,
            "r_multiple": -1.0,
            "reason": "stop_hit",
            "entry": 100,
            "stop": 98,
            "target": 104,
            "direction": "LONG",
        },
    )
    original_commit = AsyncSession.commit
    failed = False

    async def fail_close_commit(session):
        nonlocal failed
        if not failed:
            failed = True
            raise RuntimeError("learning transaction interrupted")
        await original_commit(session)

    monkeypatch.setattr(AsyncSession, "commit", fail_close_commit)
    agent = LearnAgent(None)
    try:
        with pytest.raises(RuntimeError, match="learning transaction"):
            await agent.handle(event)

        async with factory() as session:
            for model in (CloseEventReceipt, TradeJournal, RuleProposal, AdaptiveState):
                assert (await session.execute(select(model))).scalars().all() == []
        assert learning_rules.recent_pnls == []

        await agent.handle(event)
        await agent.handle(event)  # A later ordinary redelivery is also a no-op.

        async with factory() as session:
            for model in (CloseEventReceipt, TradeJournal, RuleProposal, AdaptiveState):
                assert len((await session.execute(select(model))).scalars().all()) == 1
            adaptive = (await session.execute(select(AdaptiveState))).scalar_one()
            assert adaptive.payload["recent_pnls"] == [-2.0]
        assert learning_rules.recent_pnls == [-2.0]
        assert learning_rules.consecutive_losses == 1
    finally:
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("catch_up_first", [True, False])
async def test_catch_up_and_handle_converge_without_duplicate_close_effects(
    monkeypatch, catch_up_first
):
    engine, factory, learning_rules = await _learning_database(monkeypatch)
    closed_at = datetime(2026, 1, 1, 15)
    trade = _closed_trade("shared-close", -10.0, closed_at)
    async with factory() as session:
        session.add(trade)
        # This legacy aggregate is not a receipt and must never be used as an
        # incremental outcome baseline for the same historical close.
        session.add(
            AdaptiveState(
                id=1,
                version=4,
                payload={"recent_pnls": [-10.0], "consecutive_losses": 1},
            )
        )
        await session.commit()

    agent = LearnAgent(None)
    model_calls = []

    async def deterministic_model(event, pnl, r, reason, entry, stop, target, direction, chart):
        model_calls.append(event.trace_id)
        return agent._structured_journal(
            event.symbol, pnl, r, reason, entry, stop, target, direction, chart
        )

    async def no_tape(_trades):
        return {}

    monkeypatch.setattr("src.agents.learn.settings.callosum_api_key", "test-key")
    monkeypatch.setattr(agent, "_llm_journal", deterministic_model)
    monkeypatch.setattr(agent, "_charts_from_tape", no_tape)
    event = _close_event(trade)
    try:
        if catch_up_first:
            assert await agent.catch_up() == 1
            await agent.handle(event)
        else:
            await agent.handle(event)
            assert await agent.catch_up() == 0

        await agent.handle(event)
        assert await agent.catch_up() == 0
        assert model_calls == ([] if catch_up_first else ["shared-close"])
        assert learning_rules.recent_pnls == [-10.0]
        assert learning_rules.consecutive_losses == 1
        assert list(learning_rules.lesson_by_trace) == ["shared-close"]

        async with factory() as session:
            for model in (CloseEventReceipt, TradeJournal, RuleProposal, AdaptiveState):
                assert len((await session.execute(select(model))).scalars().all()) == 1
            adaptive = (await session.execute(select(AdaptiveState))).scalar_one()
            assert adaptive.payload["recent_pnls"] == [-10.0]
            assert adaptive.payload["consecutive_losses"] == 1
            assert adaptive.version == learning_rules.snapshot_version == 5
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_real_commit_then_response_loss_recovers_live_and_redelivery(monkeypatch):
    engine, factory, learning_rules = await _learning_database(monkeypatch)
    trade = _closed_trade("commit-response-loss", -2.0, datetime(2026, 1, 1, 15))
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
            raise RuntimeError("database committed but response was lost")
        await original_commit(session)

    monkeypatch.setattr(AsyncSession, "commit", commit_then_lose_response)
    agent = LearnAgent(None)
    event = _close_event(trade)
    try:
        await agent.handle(event)
        assert response_lost is True
        assert learning_rules.recent_pnls == [-2.0]

        async with factory() as session:
            for model in (CloseEventReceipt, TradeJournal, RuleProposal, AdaptiveState):
                assert len((await session.execute(select(model))).scalars().all()) == 1
            adaptive = (await session.execute(select(AdaptiveState))).scalar_one()
            assert adaptive.payload["recent_pnls"] == [-2.0]
            assert adaptive.version == learning_rules.snapshot_version

        # A separately started consumer has no adopted live state. Its receipt
        # fast path must synchronize from SQL instead of returning stale rules.
        restored_rules = AdaptiveRules()
        monkeypatch.setattr("src.agents.learn.rules", restored_rules)
        await agent.handle(event)
        assert restored_rules.recent_pnls == [-2.0]
        assert restored_rules.snapshot_version == adaptive.version

        # Neither an older nor a same-version replacement may overwrite the
        # snapshot that has already been adopted by this process.
        agent._adopt_live({"recent_pnls": [99.0]}, adaptive.version - 1)
        agent._adopt_live({"recent_pnls": [99.0]}, adaptive.version)
        assert restored_rules.recent_pnls == [-2.0]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_unreconstructable_legacy_receipt_preserves_prior_snapshot(monkeypatch):
    engine, factory, learning_rules = await _learning_database(monkeypatch)
    prior_payload = AdaptiveRules().to_payload()
    prior_payload["recent_pnls"] = [-1.0]
    async with factory() as session:
        session.add(AdaptiveState(id=1, version=7, payload=prior_payload))
        session.add(
            CloseEventReceipt(trace_id="legacy-event-only", symbol="AAPL", payload=None)
        )
        await session.commit()

    agent = LearnAgent(None)
    new_trade = _closed_trade("new-close", -2.0, datetime(2026, 1, 1, 15))
    try:
        with pytest.raises(RuntimeError, match="no durable close facts"):
            await agent.handle(_close_event(new_trade))
        async with factory() as session:
            receipts = (await session.execute(select(CloseEventReceipt))).scalars().all()
            assert [receipt.trace_id for receipt in receipts] == ["legacy-event-only"]
            adaptive = (await session.execute(select(AdaptiveState))).scalar_one()
            assert adaptive.version == 7
            assert adaptive.payload == prior_payload
            assert (await session.execute(select(TradeJournal))).scalars().all() == []
            assert (await session.execute(select(RuleProposal))).scalars().all() == []
        assert learning_rules.recent_pnls == []
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_older_catch_up_finishing_after_handle_uses_newer_locked_history(monkeypatch):
    engine, factory, learning_rules = await _learning_database(monkeypatch)
    old_trade = _closed_trade("historical-close", -1.0, datetime(2026, 1, 1, 14))
    new_trade = _closed_trade("live-close", -2.0, datetime(2026, 1, 1, 15))
    async with factory() as session:
        session.add_all([old_trade, new_trade])
        await session.commit()

    agent = LearnAgent(None)
    tape_started = asyncio.Event()
    finish_tape = asyncio.Event()

    async def paused_tape(_trades):
        tape_started.set()
        await finish_tape.wait()
        return {}

    monkeypatch.setattr(agent, "_charts_from_tape", paused_tape)
    try:
        catch_up_task = asyncio.create_task(agent.catch_up())
        await tape_started.wait()
        await agent.handle(_close_event(new_trade))
        assert learning_rules.recent_pnls == [-2.0]
        live_version = learning_rules.snapshot_version
        live_payload = learning_rules.to_payload()

        finish_tape.set()
        assert await catch_up_task == 1
        assert learning_rules.recent_pnls == [-1.0, -2.0]
        assert learning_rules.snapshot_version > live_version

        async with factory() as session:
            for model in (CloseEventReceipt, TradeJournal, RuleProposal):
                assert len((await session.execute(select(model))).scalars().all()) == 2
            adaptive = (await session.execute(select(AdaptiveState))).scalar_one()
            assert adaptive.payload["recent_pnls"] == [-1.0, -2.0]
            assert adaptive.version == learning_rules.snapshot_version

        # Even if an obsolete candidate is returned by a caller, the version
        # guard prevents it from replacing the newer committed/live snapshot.
        agent._adopt_live(live_payload, live_version)
        assert learning_rules.recent_pnls == [-1.0, -2.0]
    finally:
        finish_tape.set()
        await engine.dispose()


@pytest.mark.asyncio
async def test_late_fee_preserves_authored_llm_journal_and_replaces_only_outcome(
    monkeypatch,
):
    engine, factory, learning_rules = await _learning_database(monkeypatch)
    trade = _closed_trade("authored-late-fee", -10.0, datetime(2026, 1, 1, 15))
    async with factory() as session:
        session.add(trade)
        await session.commit()

    authored = {
        "what_worked": "Kimi observed disciplined risk control throughout the position.",
        "what_failed": "Kimi observed weak follow-through after the entry at -10.00%.",
        "setup_valid": False,
        "risk_rules_worked": True,
        "insights": "Kimi independently observed that breakout volume faded after entry.",
    }
    agent = LearnAgent(None)

    async def model_journal(*_args):
        return dict(authored)

    async def no_tape(_trades):
        return {}

    monkeypatch.setattr("src.agents.learn.settings.callosum_api_key", "test-key")
    monkeypatch.setattr(agent, "_llm_journal", model_journal)
    monkeypatch.setattr(agent, "_charts_from_tape", no_tape)
    try:
        await agent.handle(_close_event(trade))
        async with factory() as session:
            journal = (await session.execute(select(TradeJournal))).scalar_one()
            assert journal.origin == "llm"
            persisted_trade = (await session.execute(select(TradeRecord))).scalar_one()
            persisted_trade.pnl_pct = -10.1
            persisted_trade.r_multiple = -5.05
            persisted_trade.realized_pnl = -101.0
            persisted_trade.fees = 1.0
            await session.commit()

        assert await agent.catch_up() == 1
        assert await agent.catch_up() == 0
        assert learning_rules.recent_pnls == [-10.1]
        assert learning_rules.lesson_by_trace[trade.trace_id] == authored["insights"]
        async with factory() as session:
            journal = (await session.execute(select(TradeJournal))).scalar_one()
            assert journal.origin == "llm"
            assert {
                key: getattr(journal, key)
                for key in (
                    "what_worked",
                    "what_failed",
                    "setup_valid",
                    "risk_rules_worked",
                    "insights",
                )
            } == authored
            proposal = (await session.execute(select(RuleProposal))).scalar_one()
            assert proposal.description == authored["insights"]
            adaptive = (await session.execute(select(AdaptiveState))).scalar_one()
            assert adaptive.payload["recent_pnls"] == [-10.1]
            assert adaptive.payload["lesson_by_trace"][trade.trace_id] == authored["insights"]
            assert len((await session.execute(select(CloseEventReceipt))).scalars().all()) == 1
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_chartless_legacy_fallback_is_recognized_before_tape_enrichment(monkeypatch):
    engine, factory, learning_rules = await _learning_database(monkeypatch)
    trace_id = "chartless-legacy-fee"
    trade = _closed_trade(trace_id, -10.1, datetime(2026, 1, 1, 15))
    old_text = LearnAgent(None)._structured_journal(
        "AAPL", -10.0, -5.0, "stop_hit", 100, 98, 104, "LONG", {}
    )
    chart = {"structure": "uptrend", "candle": "hammer", "adx": 31}
    async with factory() as session:
        session.add(trade)
        session.add(
            TradeJournal(
                trace_id=trace_id,
                symbol="AAPL",
                origin="authored",
                chart_context=None,
                **old_text,
            )
        )
        session.add(CloseEventReceipt(trace_id=trace_id, symbol="AAPL", payload=None))
        session.add(
            RuleProposal(
                trace_id=trace_id,
                rule_name="kimi_close_observation",
                description=old_text["insights"],
                status="advisory",
            )
        )
        await session.commit()

    agent = LearnAgent(None)

    async def recovered_tape(trades):
        assert [row.trace_id for row in trades] == [trace_id]
        return {trace_id: chart}

    monkeypatch.setattr(agent, "_charts_from_tape", recovered_tape)
    try:
        assert await agent.catch_up() == 1
        assert await agent.catch_up() == 0
        async with factory() as session:
            journal = (await session.execute(select(TradeJournal))).scalar_one()
            proposal = (await session.execute(select(RuleProposal))).scalar_one()
            receipt = (await session.execute(select(CloseEventReceipt))).scalar_one()
            assert journal.origin == "deterministic"
            assert journal.chart_context == chart
            assert "-10.10%" in journal.what_failed
            assert "-10.10%" in journal.insights
            assert "-10.00%" not in journal.insights
            assert "Chart:" in journal.insights
            assert proposal.description == journal.insights
            assert receipt.payload["pnl_pct"] == -10.1
            assert receipt.payload["context"] == chart
        assert learning_rules.recent_pnls == [-10.1]
        assert learning_rules.lesson_by_trace[trace_id] == journal.insights
    finally:
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback_first", [True, False])
async def test_duplicate_cleanup_preserves_all_distinct_authored_observations(
    monkeypatch, fallback_first
):
    engine, factory, learning_rules = await _learning_database(monkeypatch)
    trace_id = f"duplicate-authored-{fallback_first}"
    trade = _closed_trade(trace_id, -10.0, datetime(2026, 1, 1, 15))
    fallback_text = LearnAgent(None)._structured_journal(
        "AAPL", -10.0, -5.0, "stop_hit", 100, 98, 104, "LONG"
    )
    llm_text = {
        "what_worked": "Kimi observed disciplined risk control throughout the position.",
        "what_failed": "Kimi observed weak follow-through after entry.",
        "setup_valid": False,
        "risk_rules_worked": True,
        "insights": "Kimi independently observed fading breakout volume after entry.",
    }
    authored_text = {
        "what_worked": "A separately authored review found orderly exit execution.",
        "what_failed": "A separately authored review found late entry confirmation.",
        "setup_valid": True,
        "risk_rules_worked": True,
        "insights": "A separately authored review noted confirmation arrived after the breakout.",
    }

    def journal(text, origin):
        return TradeJournal(trace_id=trace_id, symbol="AAPL", origin=origin, **text)

    fallback = journal(fallback_text, "authored")
    llm = journal(llm_text, "llm")
    authored = journal(authored_text, "authored")
    rows = [fallback, llm, authored] if fallback_first else [llm, authored, fallback]
    async with factory() as session:
        session.add(trade)
        session.add_all(rows)
        session.add(
            RuleProposal(
                trace_id=None,
                rule_name="kimi_close_observation",
                description=fallback_text["insights"],
                status="advisory",
            )
        )
        await session.commit()
        llm_id = llm.id
        authored_id = authored.id
        fallback_id = fallback.id

    agent = LearnAgent(None)

    async def no_tape(_trades):
        return {}

    monkeypatch.setattr(agent, "_charts_from_tape", no_tape)
    try:
        assert await agent.catch_up() == 1
        assert await agent.catch_up() == 0
        async with factory() as session:
            journals = (
                await session.execute(select(TradeJournal).order_by(TradeJournal.id))
            ).scalars().all()
            assert {row.id for row in journals} == {llm_id, authored_id}
            assert fallback_id not in {row.id for row in journals}
            assert {row.insights for row in journals} == {
                llm_text["insights"],
                authored_text["insights"],
            }
            proposal = (await session.execute(select(RuleProposal))).scalar_one()
            assert proposal.trace_id == trace_id
            assert proposal.description == llm_text["insights"]
        # Multiple independent observations remain durable, but one close still
        # contributes exactly one canonical lesson and one outcome.
        assert learning_rules.recent_pnls == [-10.0]
        assert learning_rules.lesson_by_trace == {trace_id: llm_text["insights"]}
        assert learning_rules.lessons == [llm_text["insights"]]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback_first", [True, False])
async def test_receipt_only_duplicate_cleanup_prefers_distinct_llm(
    monkeypatch, fallback_first
):
    engine, factory, learning_rules = await _learning_database(monkeypatch)
    trace_id = f"receipt-only-duplicate-{fallback_first}"
    trade = _closed_trade(trace_id, -10.1, datetime(2026, 1, 1, 15))
    event = _close_event(trade)
    fact = LearnAgent._event_close_fact(event, {})
    fallback_text = LearnAgent(None)._structured_journal(
        "AAPL", -10.0, -5.0, "stop_hit", 100, 98, 104, "LONG"
    )
    llm_text = {
        "what_worked": "Kimi observed disciplined risk control throughout the position.",
        "what_failed": "Kimi observed weak follow-through after entry.",
        "setup_valid": False,
        "risk_rules_worked": True,
        "insights": "Kimi independently observed fading breakout volume after entry.",
    }
    fallback = TradeJournal(
        trace_id=trace_id, symbol="AAPL", origin="authored", **fallback_text
    )
    llm = TradeJournal(trace_id=trace_id, symbol="AAPL", origin="llm", **llm_text)
    rows = [fallback, llm] if fallback_first else [llm, fallback]
    async with factory() as session:
        # Deliberately no TradeRecord: the valid event receipt is the sole close
        # fact source and must drive the same survivor classification.
        session.add(CloseEventReceipt(trace_id=trace_id, symbol="AAPL", payload=fact))
        session.add_all(rows)
        await session.commit()
        llm_id = llm.id
        fallback_id = fallback.id

    agent = LearnAgent(None)
    try:
        assert await agent.catch_up() == 1
        assert await agent.catch_up() == 0
        async with factory() as session:
            assert (await session.execute(select(TradeRecord))).scalars().all() == []
            journals = (await session.execute(select(TradeJournal))).scalars().all()
            assert [row.id for row in journals] == [llm_id]
            assert fallback_id not in {row.id for row in journals}
            assert journals[0].insights == llm_text["insights"]
            assert len((await session.execute(select(CloseEventReceipt))).scalars().all()) == 1
            adaptive = (await session.execute(select(AdaptiveState))).scalar_one()
            assert adaptive.payload["recent_pnls"] == [-10.1]
            assert adaptive.payload["lesson_by_trace"] == {
                trace_id: llm_text["insights"]
            }
        assert learning_rules.recent_pnls == [-10.1]
        assert learning_rules.lesson_by_trace == {trace_id: llm_text["insights"]}
        assert learning_rules.lessons == [llm_text["insights"]]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("correction", ["gain", "protection_failed"])
async def test_live_corrected_legacy_close_reconciles_without_catch_up(
    monkeypatch, correction
):
    engine, factory, learning_rules = await _learning_database(monkeypatch)
    trace_id = f"live-corrected-legacy-{correction}"
    pnl = 1.0 if correction == "gain" else -10.1
    trade = _closed_trade(trace_id, pnl, datetime(2026, 1, 1, 15))
    trade.close_reason = "target_hit" if correction == "gain" else "protection_failed"
    if correction == "protection_failed":
        trade.protection = "unresolved"
    old_text = LearnAgent(None)._structured_journal(
        "AAPL", -10.0, -5.0, "stop_hit", 100, 98, 104, "LONG"
    )
    async with factory() as session:
        session.add(trade)
        session.add(
            TradeJournal(
                trace_id=trace_id,
                symbol="AAPL",
                origin="authored",
                **old_text,
            )
        )
        session.add(
            RuleProposal(
                trace_id=None,
                rule_name="kimi_close_observation",
                description=old_text["insights"],
                status="advisory",
            )
        )
        await session.commit()

    agent = LearnAgent(None)
    event = _close_event(trade)

    async def no_tape(_trades):
        return {}

    monkeypatch.setattr(agent, "_charts_from_tape", no_tape)
    try:
        await agent.handle(event)
        await agent.handle(event)
        assert await agent.catch_up() == 0
        async with factory() as session:
            journal = (await session.execute(select(TradeJournal))).scalar_one()
            proposal = (await session.execute(select(RuleProposal))).scalar_one()
            assert journal.origin == "deterministic"
            assert proposal.trace_id == trace_id
            assert proposal.status == "superseded"
            if correction == "gain":
                assert "+1.00%" in journal.what_worked
            else:
                assert "protection_failed" in journal.what_failed
        assert learning_rules.recent_pnls == ([1.0] if correction == "gain" else [])
    finally:
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("correction", ["gain", "protection_failed"])
async def test_corrected_close_supersedes_generated_loss_proposal(
    monkeypatch, correction
):
    engine, factory, learning_rules = await _learning_database(monkeypatch)
    trace_id = f"obsolete-loss-{correction}"
    trade = _closed_trade(trace_id, -10.0, datetime(2026, 1, 1, 15))
    async with factory() as session:
        session.add(trade)
        await session.commit()
    agent = LearnAgent(None)
    event = _close_event(trade)

    async def no_tape(_trades):
        return {}

    monkeypatch.setattr(agent, "_charts_from_tape", no_tape)
    try:
        await agent.handle(event)
        async with factory() as session:
            proposal = (await session.execute(select(RuleProposal))).scalar_one()
            assert proposal.status == "advisory"
            persisted = (await session.execute(select(TradeRecord))).scalar_one()
            if correction == "gain":
                persisted.pnl_pct = 1.0
                persisted.r_multiple = 0.5
                persisted.realized_pnl = 10.0
                persisted.exit_price = 101.0
            else:
                persisted.protection = "unresolved"
                persisted.close_reason = "broker_exit"
            await session.commit()

        assert await agent.catch_up() == 1
        assert await agent.catch_up() == 0
        async with factory() as session:
            adaptive = (await session.execute(select(AdaptiveState))).scalar_one()
            corrected_version = adaptive.version
            proposal = (await session.execute(select(RuleProposal))).scalar_one()
            assert proposal.status == "superseded"
        # An old close delivery cannot reactivate the obsolete loss proposal.
        await agent.handle(event)
        assert await agent.catch_up() == 0
        async with factory() as session:
            proposal = (await session.execute(select(RuleProposal))).scalar_one()
            adaptive = (await session.execute(select(AdaptiveState))).scalar_one()
            assert proposal.status == "superseded"
            assert adaptive.version == corrected_version
        expected = [] if correction == "protection_failed" else [1.0]
        assert learning_rules.recent_pnls == expected
    finally:
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("trace_linked", [True, False], ids=["traced", "untraced"])
@pytest.mark.parametrize("status", ["rejected", "approved", "custom-reviewed", "pending"])
async def test_reviewed_close_proposals_are_read_only_through_corrections(
    monkeypatch, trace_linked, status
):
    engine, factory, learning_rules = await _learning_database(monkeypatch)
    trace_id = f"reviewed-{trace_linked}-{status}"
    trade = _closed_trade(trace_id, -10.1, datetime(2026, 1, 1, 15))
    old_text = LearnAgent(None)._structured_journal(
        "AAPL", -10.0, -5.0, "stop_hit", 100, 98, 104, "LONG"
    )
    reviewed_text = "Reviewer intentionally kept this custom close observation unchanged."
    # The old generated journal carries the pre-review proposal text. Catch-up
    # must recognize the untraced mapping before regenerating its stale facts.
    old_text["insights"] = reviewed_text
    proposal = RuleProposal(
        trace_id=trace_id if trace_linked else None,
        rule_name="kimi_close_observation",
        description=reviewed_text,
        status=status,
    )
    async with factory() as session:
        session.add(trade)
        session.add(
            TradeJournal(
                trace_id=trace_id,
                symbol="AAPL",
                origin="deterministic",
                **old_text,
            )
        )
        session.add(proposal)
        await session.commit()
        proposal_id = proposal.id

    agent = LearnAgent(None)

    async def no_tape(_trades):
        return {}

    monkeypatch.setattr(agent, "_charts_from_tape", no_tape)

    async def assert_reviewed_row_unchanged():
        async with factory() as session:
            rows = (await session.execute(select(RuleProposal))).scalars().all()
            assert len(rows) == 1
            assert rows[0].id == proposal_id
            assert rows[0].trace_id == (trace_id if trace_linked else None)
            assert rows[0].status == status
            assert rows[0].description == reviewed_text
            receipt = (await session.execute(select(CloseEventReceipt))).scalar_one()
            associated = receipt.payload.get("_reviewed_proposal_ids")
            assert associated == (None if trace_linked else [proposal_id])

    try:
        assert await agent.catch_up() == 1
        await assert_reviewed_row_unchanged()

        # Restart before repeating the unchanged loss. The regenerated journal no
        # longer contains the custom text, so only durable receipt metadata can
        # prevent the former advisory twin on this pass.
        agent = LearnAgent(None)
        monkeypatch.setattr(agent, "_charts_from_tape", no_tape)
        learning_rules = AdaptiveRules()
        monkeypatch.setattr("src.agents.learn.rules", learning_rules)
        assert await agent.catch_up() == 0
        await assert_reviewed_row_unchanged()

        # A loss-to-gain correction must not supersede a reviewed decision or
        # replace its edited description, and it must not add a generated twin.
        async with factory() as session:
            persisted = (await session.execute(select(TradeRecord))).scalar_one()
            persisted.pnl_pct = 1.0
            persisted.r_multiple = 0.5
            persisted.realized_pnl = 10.0
            persisted.exit_price = 101.0
            persisted.close_reason = "target_hit"
            await session.commit()
        assert await agent.catch_up() == 1
        assert await agent.catch_up() == 0
        await assert_reviewed_row_unchanged()
        assert learning_rules.recent_pnls == [1.0]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_handle_adopts_legacy_proposal_before_creating_new_one(monkeypatch):
    engine, factory, learning_rules = await _learning_database(monkeypatch)
    trade = _closed_trade("legacy-proposal-live", -2.0, datetime(2026, 1, 1, 15))
    text = LearnAgent(None)._structured_journal(
        "AAPL", -2.0, -1.0, "stop_hit", 100, 98, 104, "LONG"
    )
    async with factory() as session:
        session.add(trade)
        session.add(
            TradeJournal(
                trace_id=trade.trace_id,
                symbol=trade.symbol,
                origin="authored",
                **text,
            )
        )
        session.add(
            RuleProposal(
                trace_id=None,
                rule_name="kimi_close_observation",
                description=text["insights"],
                status="advisory",
            )
        )
        await session.commit()

    agent = LearnAgent(None)
    event = _close_event(trade)

    async def no_tape(_trades):
        return {}

    monkeypatch.setattr(agent, "_charts_from_tape", no_tape)
    try:
        await agent.handle(event)
        await agent.handle(event)
        assert await agent.catch_up() == 0
        async with factory() as session:
            proposals = (await session.execute(select(RuleProposal))).scalars().all()
            assert len(proposals) == 1
            assert proposals[0].trace_id == trade.trace_id
            assert proposals[0].status == "advisory"
            assert len((await session.execute(select(CloseEventReceipt))).scalars().all()) == 1
        assert learning_rules.recent_pnls == [-2.0]

        # Repair the exact durable state left by the former handle-then-adopt
        # race: one traced proposal plus an identical untraced generated row.
        async with factory() as session:
            session.add(
                RuleProposal(
                    trace_id=None,
                    rule_name="kimi_close_observation",
                    description=text["insights"],
                    status="advisory",
                )
            )
            await session.commit()
        assert await agent.catch_up() == 1
        assert await agent.catch_up() == 0
        await agent.handle(event)
        async with factory() as session:
            proposals = (await session.execute(select(RuleProposal))).scalars().all()
            assert len(proposals) == 2
            assert [row.status for row in proposals if row.trace_id == trade.trace_id] == [
                "advisory"
            ]
            assert [row.status for row in proposals if row.trace_id is None] == [
                "superseded"
            ]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_identical_legacy_proposals_coalesce_idempotently(monkeypatch):
    engine, factory, learning_rules = await _learning_database(monkeypatch)
    trade = _closed_trade("identical-legacy-proposals", -2.0, datetime(2026, 1, 1, 15))
    journal_text = LearnAgent(None)._structured_journal(
        "AAPL", -2.0, -1.0, "stop_hit", 100, 98, 104, "LONG"
    )
    async with factory() as session:
        session.add(trade)
        session.add(
            TradeJournal(
                trace_id=trade.trace_id,
                symbol="AAPL",
                origin="deterministic",
                **journal_text,
            )
        )
        session.add_all(
            [
                RuleProposal(
                    trace_id=None,
                    rule_name="kimi_close_observation",
                    description=journal_text["insights"],
                    status="advisory",
                )
                for _ in range(2)
            ]
        )
        await session.commit()
        first_id = (
            await session.execute(select(RuleProposal.id).order_by(RuleProposal.id).limit(1))
        ).scalar_one()

    agent = LearnAgent(None)

    async def no_tape(_trades):
        return {}

    monkeypatch.setattr(agent, "_charts_from_tape", no_tape)
    try:
        assert await agent.catch_up() == 1
        assert await agent.catch_up() == 0
        assert await agent.catch_up() == 0
        async with factory() as session:
            proposals = (
                await session.execute(select(RuleProposal).order_by(RuleProposal.id))
            ).scalars().all()
            assert len(proposals) == 2
            assert proposals[0].id == first_id
            assert proposals[0].trace_id == trade.trace_id
            assert proposals[0].status == "advisory"
            assert proposals[1].trace_id is None
            assert proposals[1].status == "superseded"
            assert proposals[0].description == proposals[1].description
        assert learning_rules.recent_pnls == [-2.0]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["advisory", "rejected"])
async def test_distinct_legacy_proposals_remain_ambiguous_without_duplicates(
    monkeypatch, status
):
    engine, factory, learning_rules = await _learning_database(monkeypatch)
    trade = _closed_trade("ambiguous-legacy-proposals", -2.0, datetime(2026, 1, 1, 15))
    observations = [
        {
            "what_worked": "Independent reviewer A observed disciplined risk control.",
            "what_failed": "Independent reviewer A observed weak follow-through.",
            "setup_valid": False,
            "risk_rules_worked": True,
            "insights": "Independent reviewer A kept this distinct close observation.",
        },
        {
            "what_worked": "Independent reviewer B observed an orderly exit.",
            "what_failed": "Independent reviewer B observed late confirmation.",
            "setup_valid": True,
            "risk_rules_worked": True,
            "insights": "Independent reviewer B kept a different close observation.",
        },
    ]
    async with factory() as session:
        session.add(trade)
        for observation in observations:
            session.add(
                TradeJournal(
                    trace_id=trade.trace_id,
                    symbol="AAPL",
                    origin="authored",
                    **observation,
                )
            )
            session.add(
                RuleProposal(
                    trace_id=None,
                    rule_name="kimi_close_observation",
                    description=observation["insights"],
                    status=status,
                )
            )
        await session.commit()

    agent = LearnAgent(None)

    async def no_tape(_trades):
        return {}

    monkeypatch.setattr(agent, "_charts_from_tape", no_tape)
    try:
        assert await agent.catch_up() == 1
        assert await agent.catch_up() == 0
        async with factory() as session:
            proposals = (
                await session.execute(select(RuleProposal).order_by(RuleProposal.id))
            ).scalars().all()
            assert len(proposals) == 2
            assert [row.trace_id for row in proposals] == [None, None]
            assert [row.status for row in proposals] == [status, status]
            assert {row.description for row in proposals} == {
                observation["insights"] for observation in observations
            }
            assert len((await session.execute(select(TradeJournal))).scalars().all()) == 2
            receipt = (await session.execute(select(CloseEventReceipt))).scalar_one()
            assert "_reviewed_proposal_ids" not in receipt.payload
        assert learning_rules.recent_pnls == [-2.0]
        assert learning_rules.lesson_by_trace == {
            trade.trace_id: observations[0]["insights"]
        }
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_obsolete_close_does_not_supersede_manual_proposal(monkeypatch):
    engine, factory, _ = await _learning_database(monkeypatch)
    trade = _closed_trade("manual-proposal", 1.0, datetime(2026, 1, 1, 15))
    async with factory() as session:
        session.add(trade)
        session.add(
            RuleProposal(
                trace_id=trade.trace_id,
                rule_name="manual_close_review",
                description="An independently authored rule review must remain active.",
                status="advisory",
            )
        )
        await session.commit()
    agent = LearnAgent(None)

    async def no_tape(_trades):
        return {}

    monkeypatch.setattr(agent, "_charts_from_tape", no_tape)
    try:
        assert await agent.catch_up() == 1
        async with factory() as session:
            proposal = (await session.execute(select(RuleProposal))).scalar_one()
            assert proposal.rule_name == "manual_close_review"
            assert proposal.description == "An independently authored rule review must remain active."
            assert proposal.status == "advisory"
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_concurrent_duplicate_handle_coalesces_model_call(monkeypatch):
    engine, factory, learning_rules = await _learning_database(monkeypatch)
    trade = _closed_trade("in-flight-model", -2.0, datetime(2026, 1, 1, 15))
    async with factory() as session:
        session.add(trade)
        await session.commit()
    monkeypatch.setattr("src.agents.learn.settings.callosum_api_key", "test-key")
    agent = LearnAgent(None)
    started = asyncio.Event()
    release = asyncio.Event()
    calls = 0
    authored = {
        "what_worked": "Kimi observed controlled exit execution.",
        "what_failed": "Kimi observed weak entry follow-through.",
        "setup_valid": True,
        "risk_rules_worked": True,
        "insights": "Kimi observed weak follow-through after this specific breakout entry.",
    }

    async def blocked_model(*_args):
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return dict(authored)

    monkeypatch.setattr(agent, "_llm_journal", blocked_model)
    event = _close_event(trade)
    try:
        deliveries = [asyncio.create_task(agent.handle(event)) for _ in range(2)]
        await started.wait()
        await asyncio.sleep(0)
        assert calls == 1
        release.set()
        await asyncio.gather(*deliveries)
        await agent.handle(event)
        assert calls == 1
        async with factory() as session:
            assert len((await session.execute(select(CloseEventReceipt))).scalars().all()) == 1
            journal = (await session.execute(select(TradeJournal))).scalar_one()
            assert journal.origin == "llm"
            assert journal.insights == authored["insights"]
        assert learning_rules.recent_pnls == [-2.0]
    finally:
        release.set()
        await engine.dispose()


@pytest.mark.asyncio
async def test_inflight_failure_is_shared_and_cleaned_for_retry(monkeypatch):
    engine, factory, learning_rules = await _learning_database(monkeypatch)
    trade = _closed_trade("in-flight-retry", -2.0, datetime(2026, 1, 1, 15))
    async with factory() as session:
        session.add(trade)
        await session.commit()
    monkeypatch.setattr("src.agents.learn.settings.callosum_api_key", "test-key")
    agent = LearnAgent(None)
    calls = 0
    authored = {
        "what_worked": "Kimi observed controlled exit execution.",
        "what_failed": "Kimi observed weak entry follow-through.",
        "setup_valid": True,
        "risk_rules_worked": True,
        "insights": "Kimi observed weak follow-through after this specific breakout entry.",
    }

    async def fail_once(*_args):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("unexpected model transport failure")
        return dict(authored)

    monkeypatch.setattr(agent, "_llm_journal", fail_once)
    event = _close_event(trade)
    try:
        results = await asyncio.gather(
            agent.handle(event), agent.handle(event), return_exceptions=True
        )
        assert calls == 1
        assert len(results) == 2
        assert all(isinstance(result, RuntimeError) for result in results)
        async with factory() as session:
            assert (await session.execute(select(CloseEventReceipt))).scalars().all() == []
        assert learning_rules.recent_pnls == []

        await agent.handle(event)
        assert calls == 2
        async with factory() as session:
            assert len((await session.execute(select(CloseEventReceipt))).scalars().all()) == 1
        assert learning_rules.recent_pnls == [-2.0]
    finally:
        await engine.dispose()


def test_loss_is_recorded_as_evidence_without_adaptive_controls():
    r = AdaptiveRules()
    r.record_outcome("TY", -0.9, "stop_hit")
    assert r.recent_pnls == [-0.9]
    assert r.consecutive_losses == 1
    assert "TY" in r.last_lesson
    assert not hasattr(r, "min_score")
    assert not hasattr(r, "min_stop_pct")
    assert not hasattr(r, "min_hold_seconds")
    assert not hasattr(r, "require_candle")
    assert not hasattr(r, "symbol_blocked")
    assert r.snapshot()["evidence_only"] is True


def test_close_anomalies_are_observations_not_candle_rules():
    r = AdaptiveRules()
    assert "fake_target" in classify_close("TG", -0.87, "target_hit", 8.06, 7.4, 7.68)
    r.record_outcome("TG", -0.87, "target_hit", 8.06, 7.4, 7.68)
    r.record_outcome("FC", -0.43, "target_hit", 19.55, 19.0, 19.4)
    assert r.patterns["fake_target"] == 2
    assert not hasattr(r, "require_candle")
    assert any("classification" in x for x in r.lessons)


def test_structured_fallback_journal_is_factual():
    agent = LearnAgent(None)
    out = agent._structured_journal("TG", -0.87, -0.2, "target_hit", 8.06, 7.4, 7.68, "LONG")
    assert not is_canned_insight(out["insights"])
    assert "TG" in out["insights"]
    assert out["what_failed"]
    assert "next entry needs" not in out["insights"].lower()


def test_catch_up_journal_uses_recorded_reason_and_only_matches_legacy_fallback():
    agent = LearnAgent(None)
    trade = SimpleNamespace(
        symbol="INTC",
        pnl_pct=0.4202,
        r_multiple=0.2801,
        entry_price=57.12,
        stop_loss=56.2632,
        target_price=59.0212,
        direction="LONG",
        close_reason="stall_exit",
    )

    text, legacy_text = agent._catch_up_journal(trade)

    assert "stall_exit" in text["what_worked"]
    assert "stall_exit" in text["insights"]
    assert "target_hit" in legacy_text["insights"]
    existing = SimpleNamespace(**legacy_text)
    assert agent._matches_structured_journal(existing, legacy_text)
    existing.insights = "Kimi observed a specific loss of momentum after entry."
    assert not agent._matches_structured_journal(existing, legacy_text)


def test_protection_cleanup_is_operational_not_strategy_performance():
    r = AdaptiveRules()
    r.record_outcome(
        "FLNC",
        -0.1572,
        "protection_failed",
        6.36,
        6.11,
        6.74,
        context={"structure": "uptrend", "candle": "hammer", "adx": 48},
    )

    assert r.recent_pnls == []
    assert r.consecutive_losses == 0
    assert r.patterns == {}
    assert r.chart_book == {}
    assert "execution-protection evidence" in r.lessons[-1]

    journal = LearnAgent(None)._structured_journal(
        "FLNC",
        -0.1572,
        -0.0393,
        "protection_failed",
        6.36,
        6.11,
        6.74,
        "LONG",
        {"structure": "uptrend", "candle": "hammer", "adx": 48},
    )
    assert "protection_failed" in journal["what_failed"]
    assert "execution-protection evidence" in journal["insights"]
    assert "hammer" not in journal["insights"]


def test_history_replay_excludes_operational_cleanup_from_setup_aggregates():
    trade = SimpleNamespace(
        symbol="FLNC",
        pnl_pct=-0.1572,
        entry_price=6.36,
        stop_loss=6.11,
        target_price=6.74,
        direction="LONG",
        close_reason="protection_failed",
    )
    previous = lesson_from_close("FLNC", -0.1572, "broker_exit", 6.36, 6.11, 6.74, "LONG")
    r = AdaptiveRules()
    r.recent_pnls = [-0.1572]
    r.consecutive_losses = 1
    r.patterns = {"spread_chop": 1}
    r.lessons = [previous]

    r.absorb_history([trade])

    assert r.recent_pnls == []
    assert r.consecutive_losses == 0
    assert r.patterns == {}
    assert previous not in r.lessons
    assert any("protection_failed" in lesson for lesson in r.lessons)


def test_history_replay_prefers_recorded_close_reason():
    trade = SimpleNamespace(
        symbol="INTC",
        pnl_pct=0.4202,
        entry_price=57.12,
        stop_loss=56.2632,
        target_price=59.0212,
        direction="LONG",
        close_reason="stall_exit",
    )
    kimi_insight = "Kimi observed a specific loss of momentum after entry."

    for previous_reason in ("target_hit", "replay"):
        r = AdaptiveRules()
        previous = (
            lesson_from_close(
                "INTC", 0.4202, previous_reason, 57.12, 56.2632, 59.0212, "LONG"
            )
            if previous_reason == "target_hit"
            else lesson_from_close("INTC", 0.4202, "replay")
        )
        r.lessons = [previous, kimi_insight]

        r.absorb_history([trade])

        assert any("on stall_exit" in lesson for lesson in r.lessons)
        assert not any("target_hit" in lesson for lesson in r.lessons)
        assert not any("on replay" in lesson for lesson in r.lessons)
        assert kimi_insight in r.lessons


@pytest.mark.asyncio
async def test_catch_up_replaces_operational_journals_and_removes_duplicates(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    monkeypatch.setattr("src.agents.learn.async_session", factory)
    learning_rules = AdaptiveRules()
    monkeypatch.setattr("src.agents.learn.rules", learning_rules)
    opened_at = datetime.now(UTC).replace(tzinfo=None) - timedelta(minutes=5)
    trade = TradeRecord(
        trace_id="flnc-trace",
        symbol="FLNC",
        market="us_equity",
        direction="LONG",
        entry_price=6.36,
        stop_loss=6.11,
        target_price=6.74,
        quantity=0,
        initial_quantity=10,
        status="closed",
        pnl_pct=-0.1572,
        r_multiple=-0.0393,
        close_reason="broker_exit",
        protection="unresolved",
        opened_at=opened_at,
        closed_at=opened_at + timedelta(minutes=1),
    )
    old_text = LearnAgent(None)._structured_journal(
        "FLNC", -0.1572, -0.0393, "broker_exit", 6.36, 6.11, 6.74, "LONG"
    )
    async with factory() as session:
        session.add(trade)
        session.add_all(
            [
                TradeJournal(
                    trace_id="flnc-trace",
                    symbol="FLNC",
                    origin="authored",
                    **old_text,
                ),
                TradeJournal(
                    trace_id="flnc-trace",
                    symbol="FLNC",
                    origin="deterministic",
                    what_worked="Duplicate fallback",
                    what_failed="Duplicate fallback",
                    setup_valid=True,
                    risk_rules_worked=True,
                    insights="Duplicate fallback with enough detail to avoid canned classification.",
                ),
            ]
        )
        await session.commit()

    agent = LearnAgent(None)
    try:
        assert await agent.catch_up() == 1
        async with factory() as session:
            persisted_trade = (
                await session.execute(select(TradeRecord))
            ).scalar_one()
            assert persisted_trade.close_reason == "protection_failed"
            journal = (await session.execute(select(TradeJournal))).scalar_one()
            assert "protection_failed" in journal.what_failed
            assert "execution-protection evidence" in journal.insights
            assert "spread/noise" not in journal.insights
            assert journal.origin == "deterministic"
            assert (await session.execute(select(CloseEventReceipt))).scalar_one()
            adaptive = (await session.execute(select(AdaptiveState))).scalar_one()
            assert adaptive.payload["recent_pnls"] == []
        assert learning_rules.recent_pnls == []
        assert await agent.catch_up() == 0
    finally:
        await engine.dispose()


def test_legacy_payload_cannot_restore_adaptive_gates():
    r = AdaptiveRules()
    r.load_payload(
        {
            "min_score": 88,
            "min_stop_pct": 0.9,
            "min_hold_seconds": 99999,
            "require_candle": True,
            "symbol_cooldown_until": {"A": 9e12},
            "recent_pnls": [-1.0],
            "consecutive_losses": 1,
        }
    )
    assert not hasattr(r, "min_score")
    assert not hasattr(r, "min_stop_pct")
    assert not hasattr(r, "symbol_cooldown_until")
    assert r.recent_pnls == [-1.0]


def test_kimi_insight_is_retained_when_history_is_rebuilt():
    r = AdaptiveRules()
    insight = "AAPL entry followed a breakout, but the hourly close lacked follow-through volume."
    r.record_outcome("AAPL", -0.8, "stop_hit", insight=insight)
    trade = SimpleNamespace(
        symbol="AAPL",
        pnl_pct=-0.8,
        entry_price=100.0,
        stop_loss=98.0,
        target_price=103.0,
        direction="LONG",
    )
    r.absorb_history([trade])
    assert insight in r.lessons


def test_playbook_keeps_training_and_live_history_for_display():
    r = AdaptiveRules()
    r.apply_train_fit(
        {
            "trades": 100,
            "win_rate": 53.0,
            "min_score": 80,
            "expectancy": 0.04,
            "require_candle": False,
            "lesson": "Alpaca 40 names, 100 simulated trades, WR 53%, EV 0.04R.",
            "score_buckets": {"80": {"n": 35, "win_rate": 60.0, "expectancy": 0.105}},
            "candle_on": {"n": 30, "expectancy": 0.01},
            "candle_off": {"n": 70, "expectancy": 0.05},
            "reasons": {"target_hit": 60, "stop_hit": 40},
        }
    )
    r.patterns = {"fake_target": 2}
    r.recent_pnls = [-0.9, 1.3]
    r.refresh_playbook()
    assert "365d" in r.last_lesson
    assert any("History" in x for x in r.playbook_cache["supports"])
    assert any("negative pnl" in x.lower() for x in r.playbook_cache["objections"])
    assert r.playbook_cache["observations"]
    assert "rules" not in r.playbook_cache
    display_text = str(r.playbook_cache).lower()
    assert "size down" not in display_text
    assert "skip thin" not in display_text


def test_chart_history_is_aggregated_without_sizing_output():
    r = AdaptiveRules()
    ctx = {"structure": "uptrend", "pullback_long": True, "candle": "hammer", "adx": 28}
    r.record_outcome("AAPL", -0.8, "stop_hit", 100, 98, 103, "LONG", context=ctx)
    r.record_outcome("MSFT", 1.2, "target_hit", 100, 98, 103, "LONG", context=ctx)
    assert r.chart_book["pullback"]["n"] == 2
    snapshot = r.snapshot()
    assert "allocation" not in snapshot
    assert "veto" not in snapshot


def test_scored_stop_uses_fixed_minimum():
    from datetime import datetime, timezone

    from src.models.schemas import Bar
    from src.scoring.engine import ScoringEngine

    bars = [
        Bar(
            timestamp=datetime.now(timezone.utc),
            open=36.25,
            high=36.25 * 1.002,
            low=36.25 * 0.998,
            close=36.25,
            volume=1_000_000,
        )
        for _ in range(60)
    ]
    setup = ScoringEngine().score("TY", bars)
    stop_pct = abs(setup.levels.entry - setup.levels.stop) / setup.levels.entry
    assert stop_pct >= 0.014
    assert setup.levels.risk_reward >= 1.49
