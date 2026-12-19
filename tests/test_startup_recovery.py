import asyncio
import signal
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import src.main as main_module
from src.main import Orchestrator


def _worker():
    learn = SimpleNamespace(catch_up=AsyncMock())
    bus = SimpleNamespace(
        connect=AsyncMock(), ensure_group=AsyncMock(), consume=AsyncMock(), close=AsyncMock()
    )
    execute = SimpleNamespace(recover=AsyncMock())
    monitor = SimpleNamespace(reconcile_open_trades=AsyncMock())
    calls = {"scan": 0, "monitor": 0}

    async def scan_loop():
        calls["scan"] += 1

    async def monitor_loop():
        calls["monitor"] += 1

    async def learning_loop():
        return None

    async def latency_report_loop():
        return None

    worker = SimpleNamespace(
        learn=learn,
        bus=bus,
        registry=SimpleNamespace(close_all=AsyncMock()),
        execute=execute,
        monitor=monitor,
        _scan_loop=scan_loop,
        _monitor_loop=monitor_loop,
        _learning_loop=learning_loop,
        _latency_report_loop=latency_report_loop,
        _route_event=AsyncMock(),
        _route_learning_event=AsyncMock(),
        _running=False,
        _consumer_task=None,
        _learning_consumer_task=None,
        _scan_task=None,
        _monitor_task=None,
        _learning_task=None,
        _latency_reporter_task=None,
        _start_task=None,
        _stop_lock=asyncio.Lock(),
        _stop_requested=False,
        _started_once=False,
        _stopped=False,
    )
    worker._ensure_start_allowed = Orchestrator._ensure_start_allowed.__get__(worker)
    worker.start = Orchestrator.start.__get__(worker)
    worker.stop = Orchestrator.stop.__get__(worker)
    return worker, calls


def _capture_tasks(monkeypatch):
    created = []
    create_task = asyncio.create_task

    def capture(coro):
        task = create_task(coro)
        created.append(task)
        return task

    monkeypatch.setattr("src.main.asyncio.create_task", capture)
    return created


@pytest.mark.asyncio
async def test_blocked_learning_does_not_delay_recovery_or_initial_protection(monkeypatch):
    worker, _calls = _worker()
    init_db = AsyncMock()
    restore_rules = AsyncMock()
    monkeypatch.setattr("src.main.init_db", init_db)
    monkeypatch.setattr("src.learning.adaptive.restore_rules", restore_rules)
    monkeypatch.setattr(main_module.settings, "monitor_interval", 0)
    monkeypatch.setattr(main_module.settings, "alpaca_stream_enabled", False)
    _capture_tasks(monkeypatch)

    order = []
    learning_started = asyncio.Event()
    release_learning = asyncio.Event()
    worker.bus.connect.side_effect = lambda: order.append("connect")
    worker.execute.recover.side_effect = lambda: order.append("recover")
    worker.monitor.reconcile_open_trades.side_effect = lambda: order.append("reconcile")

    async def blocked_catch_up():
        order.append("learning")
        learning_started.set()
        await release_learning.wait()
        raise RuntimeError("learning unavailable")

    async def learning_loop():
        await Orchestrator._learning_loop(worker)

    worker.learn.catch_up.side_effect = blocked_catch_up
    worker._learning_loop = learning_loop
    start_task = asyncio.create_task(Orchestrator.start(worker))
    try:
        await asyncio.wait_for(learning_started.wait(), timeout=1)

        # The sole cursor-equipped catch-up is blocked, yet all critical startup
        # work has completed. No uncursored restore or second catch-up competes.
        assert order == ["connect", "recover", "reconcile", "learning"]
        assert restore_rules.await_count == 0
        assert worker.learn.catch_up.await_count == 1
        assert worker.execute.recover.await_count == 1
        assert worker.monitor.reconcile_open_trades.await_count == 1
        assert worker.bus.consume.await_count == 2
        assert worker.bus.ensure_group.await_count == 1
        assert worker._running is True

        release_learning.set()
        worker._running = False
        # The supervised loop contains the learning failure and startup finishes.
        await asyncio.wait_for(start_task, timeout=1)
        assert worker.learn.catch_up.await_count == 1
    finally:
        release_learning.set()
        worker._running = False
        start_task.cancel()
        await asyncio.gather(start_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_startup_does_not_run_a_synchronous_learning_pass(monkeypatch):
    worker, calls = _worker()
    init_db = AsyncMock()
    restore_rules = AsyncMock()
    monkeypatch.setattr("src.main.init_db", init_db)
    monkeypatch.setattr("src.learning.adaptive.restore_rules", restore_rules)
    tasks = _capture_tasks(monkeypatch)

    await Orchestrator.start(worker)

    assert init_db.await_count == 1
    assert restore_rules.await_count == 0
    assert worker.learn.catch_up.await_count == 0
    assert worker.bus.connect.await_count == 1
    assert worker.execute.recover.await_count == 1
    assert worker.monitor.reconcile_open_trades.await_count == 1
    assert worker.bus.consume.await_count == 2
    assert worker.bus.ensure_group.await_count == 1
    assert calls == {"scan": 1, "monitor": 1}
    assert worker._running is True
    assert len(tasks) == 6
    assert all(task.done() and not task.cancelled() for task in tasks)


@pytest.mark.asyncio
async def test_database_initialization_remains_an_essential_startup_failure(monkeypatch):
    worker, _calls = _worker()
    init_db = AsyncMock(side_effect=RuntimeError("database unavailable"))
    monkeypatch.setattr("src.main.init_db", init_db)
    tasks = _capture_tasks(monkeypatch)

    with pytest.raises(RuntimeError, match="database unavailable"):
        await Orchestrator.start(worker)

    assert init_db.await_count == 1
    assert worker.learn.catch_up.await_count == 0
    assert worker.bus.connect.await_count == 0
    assert worker.execute.recover.await_count == 0
    assert worker.monitor.reconcile_open_trades.await_count == 0
    assert tasks == []


@pytest.mark.asyncio
async def test_bus_connection_remains_an_essential_startup_failure(monkeypatch):
    worker, _calls = _worker()
    worker.bus.connect.side_effect = ConnectionError("redis unavailable")
    init_db = AsyncMock()
    monkeypatch.setattr("src.main.init_db", init_db)
    tasks = _capture_tasks(monkeypatch)

    with pytest.raises(ConnectionError, match="redis unavailable"):
        await Orchestrator.start(worker)

    assert init_db.await_count == 1
    assert worker.learn.catch_up.await_count == 0
    assert worker.bus.connect.await_count == 1
    assert worker.execute.recover.await_count == 0
    assert worker.monitor.reconcile_open_trades.await_count == 0
    assert tasks == []


@pytest.mark.asyncio
async def test_start_retains_tasks_and_stop_awaits_consumer_before_redis_close(
    monkeypatch,
):
    worker, _calls = _worker()
    monkeypatch.setattr("src.main.init_db", AsyncMock())
    consume_started = asyncio.Event()
    consume_cancelled = asyncio.Event()
    close_order = []

    async def consume(_consumer_name, _handler, **_kwargs):
        consume_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            consume_cancelled.set()

    worker.bus.consume = consume

    def close_bus():
        assert worker._consumer_task.done()
        assert worker._latency_reporter_task.done()
        assert consume_cancelled.is_set()
        close_order.append("redis")

    worker.bus.close = AsyncMock(side_effect=close_bus)
    worker.registry.close_all = AsyncMock(side_effect=lambda: close_order.append("registry"))
    start_task = asyncio.create_task(Orchestrator.start(worker))
    try:
        await asyncio.wait_for(consume_started.wait(), timeout=1)
        assert worker._consumer_task is not None
        assert worker._scan_task is not None
        assert worker._monitor_task is not None

        await Orchestrator.stop(worker)
        await asyncio.wait_for(start_task, timeout=1)
        assert worker._consumer_task.cancelled()
        assert close_order == ["redis", "registry"]

        # SIGTERM/main cleanup can call stop again without repeating side effects.
        await Orchestrator.stop(worker)
        assert worker.bus.close.await_count == 1
        assert worker.registry.close_all.await_count == 1
    finally:
        start_task.cancel()
        await asyncio.gather(start_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_stop_during_bus_connection_blocks_remaining_startup(monkeypatch):
    worker, _calls = _worker()
    monkeypatch.setattr("src.main.init_db", AsyncMock())
    connection_started = asyncio.Event()
    connection_cancelled = asyncio.Event()

    async def connect():
        connection_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            connection_cancelled.set()
            # Deliberately suppress cancellation to exercise the individual gate
            # before group creation, recovery, and protective reconciliation.
            return

    worker.bus.connect.side_effect = connect
    start_task = asyncio.create_task(Orchestrator.start(worker))
    try:
        await asyncio.wait_for(connection_started.wait(), timeout=1)
        await asyncio.wait_for(Orchestrator.stop(worker), timeout=1)
        await asyncio.wait_for(start_task, timeout=1)
        assert connection_cancelled.is_set()
        assert worker.bus.connect.await_count == 1
        assert worker.bus.ensure_group.await_count == 0
        assert worker.execute.recover.await_count == 0
        assert worker.monitor.reconcile_open_trades.await_count == 0
        assert worker.learn.catch_up.await_count == 0
        assert worker.bus.consume.await_count == 0
        assert worker._consumer_task is None
        assert worker._stopped and worker._stop_requested
        assert worker.bus.close.await_count == 1
        assert worker.registry.close_all.await_count == 1
    finally:
        start_task.cancel()
        await asyncio.gather(start_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_direct_stop_cancels_paused_start_and_duplicate_lifecycle_calls(
    monkeypatch,
):
    worker, _calls = _worker()
    monkeypatch.setattr("src.main.init_db", AsyncMock())
    recover_started = asyncio.Event()
    recover_cancelled = asyncio.Event()

    async def recover():
        recover_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            recover_cancelled.set()
            # Even a startup hook that suppresses cancellation cannot make the
            # retained start task proceed through the next lifecycle gate.
            return

    worker.execute.recover = recover
    start_task = asyncio.create_task(Orchestrator.start(worker))

    def close_bus():
        assert start_task.done()
        assert not worker._running
        assert worker._consumer_task is None

    worker.bus.close = AsyncMock(side_effect=close_bus)
    try:
        await asyncio.wait_for(recover_started.wait(), timeout=1)
        assert worker.bus.connect.await_count == 1
        with pytest.raises(RuntimeError, match="not restartable"):
            await Orchestrator.start(worker)
        assert not recover_cancelled.is_set()

        # Concurrent duplicate stops serialize. Both cancel/await the same
        # retained startup, but only one performs final resource cleanup.
        await asyncio.wait_for(
            asyncio.gather(Orchestrator.stop(worker), Orchestrator.stop(worker)),
            timeout=1,
        )
        await asyncio.wait_for(start_task, timeout=1)
        assert recover_cancelled.is_set()
        assert worker._stopped and worker._stop_requested
        assert worker._start_task is None
        assert worker._consumer_task is None
        assert worker._scan_task is None
        assert worker._monitor_task is None
        assert worker.monitor.reconcile_open_trades.await_count == 0
        assert worker.bus.consume.await_count == 0
        assert worker.bus.close.await_count == 1
        assert worker.registry.close_all.await_count == 1

        await Orchestrator.stop(worker)
        with pytest.raises(RuntimeError, match="not restartable"):
            await Orchestrator.start(worker)
        assert worker.bus.close.await_count == 1
        assert worker.registry.close_all.await_count == 1
    finally:
        start_task.cancel()
        await asyncio.gather(start_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_consumer_failure_cancels_siblings_and_cleans_up_before_raising(
    monkeypatch,
):
    worker, _calls = _worker()
    monkeypatch.setattr("src.main.init_db", AsyncMock())
    scan_started = asyncio.Event()
    monitor_started = asyncio.Event()
    siblings_cancelled = []

    async def scan_loop():
        scan_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            siblings_cancelled.append("scan")

    async def monitor_loop():
        monitor_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            siblings_cancelled.append("monitor")

    async def failed_consume(_consumer_name, _handler, **_kwargs):
        await asyncio.wait_for(scan_started.wait(), timeout=1)
        await asyncio.wait_for(monitor_started.wait(), timeout=1)
        raise RuntimeError("consumer failed")

    worker._scan_loop = scan_loop
    worker._monitor_loop = monitor_loop
    worker.bus.consume = failed_consume
    worker.bus.close = AsyncMock(side_effect=lambda: siblings_cancelled.append("redis-close"))
    start_task = asyncio.create_task(Orchestrator.start(worker))
    try:
        with pytest.raises(RuntimeError, match="consumer failed"):
            await asyncio.wait_for(start_task, timeout=1)
        assert sorted(siblings_cancelled[:2]) == ["monitor", "scan"]
        assert siblings_cancelled[-1] == "redis-close"
        assert worker._scan_task.cancelled()
        assert worker._monitor_task.cancelled()
        assert worker._stopped and not worker._running
        assert worker.bus.close.await_count == 1
        assert worker.registry.close_all.await_count == 1

        await Orchestrator.stop(worker)
        assert worker.bus.close.await_count == 1
        assert worker.registry.close_all.await_count == 1
    finally:
        start_task.cancel()
        await asyncio.gather(start_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_sigterm_cancels_retained_start_task_and_awaits_idempotent_stop(
    monkeypatch,
):
    started = asyncio.Event()
    start_cancelled = asyncio.Event()
    stop_calls = 0

    class FakeOrchestrator:
        async def start(self):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                start_cancelled.set()
                raise

        async def stop(self):
            nonlocal stop_calls
            stop_calls += 1
            assert start_cancelled.is_set()

    handlers = {}
    fake_loop = SimpleNamespace(
        add_signal_handler=lambda sig, callback: handlers.__setitem__(sig, callback)
    )
    monkeypatch.setattr(main_module, "Orchestrator", FakeOrchestrator)
    monkeypatch.setattr(main_module.asyncio, "get_event_loop", lambda: fake_loop)
    task = asyncio.create_task(main_module.main())
    try:
        await asyncio.wait_for(started.wait(), timeout=1)
        handlers[signal.SIGTERM]()
        handlers[signal.SIGTERM]()
        await asyncio.wait_for(task, timeout=1)
        assert start_cancelled.is_set()
        assert stop_calls == 1
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_sigterm_sets_permanent_gate_before_suppressed_recovery_cancellation(
    monkeypatch,
):
    worker, _calls = _worker()
    monkeypatch.setattr("src.main.init_db", AsyncMock())
    recover_started = asyncio.Event()
    recover_cancelled = asyncio.Event()

    async def recover():
        recover_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            recover_cancelled.set()
            # This exact suppression previously allowed reconciliation and all
            # long-running children to start after SIGTERM.
            return

    worker.execute.recover = recover
    handlers = {}
    fake_loop = SimpleNamespace(
        add_signal_handler=lambda sig, callback: handlers.__setitem__(sig, callback)
    )
    monkeypatch.setattr(main_module, "Orchestrator", lambda: worker)
    monkeypatch.setattr(main_module.asyncio, "get_event_loop", lambda: fake_loop)
    task = asyncio.create_task(main_module.main())
    try:
        await asyncio.wait_for(recover_started.wait(), timeout=1)
        assert worker.bus.connect.await_count == 1
        handlers[signal.SIGTERM]()
        handlers[signal.SIGTERM]()
        await asyncio.wait_for(task, timeout=1)

        assert recover_cancelled.is_set()
        assert worker._stop_requested and worker._stopped
        assert not worker._running
        assert worker.monitor.reconcile_open_trades.await_count == 0
        assert worker.bus.consume.await_count == 0
        assert worker._consumer_task is None
        assert worker._scan_task is None
        assert worker._monitor_task is None
        assert worker._start_task is None
        assert worker.bus.close.await_count == 1
        assert worker.registry.close_all.await_count == 1
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
