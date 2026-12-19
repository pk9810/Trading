import asyncio
import signal

from sqlalchemy import select

from src.agents.analysts import AnalystPanel
from src.agents.analyze import AnalyzeAgent
from src.agents.backtest import BacktestAgent
from src.agents.execute import ExecuteAgent
from src.agents.learn import LearnAgent, SQLAlchemyLearningCursor
from src.agents.monitor import MonitorAgent
from src.agents.research import ResearchAgent
from src.agents.risk import RiskAgent
from src.bus.events import STREAM_KEY, EventBus
from src.committee.deliberate import InvestmentCommittee
from src.config import settings
from src.logging_config import logger
from src.markets.alpaca.stream import AlpacaMarketDataStream, StreamWakeup
from src.markets.registry import MarketRegistry
from src.models.db import TradeRecord, async_session, init_db
from src.models.schemas import (
    EventType,
    TradeEvent,
)
from src.observability import latency_metrics
from src.observability.bus import LatencyEventObserver

ORCHESTRATOR_SHUTDOWN_TIMEOUT = 5.0
LEARNING_CONSUMER_GROUP = "ai_trader_learning"
LATENCY_REPORT_INTERVAL_SECONDS = 5.0
PIPELINE_HANDLED_EVENT_TYPES = frozenset(
    {
        EventType.CANDIDATE_FOUND,
        EventType.SETUP_SCORED,
        EventType.ANALYSTS_READY,
        EventType.BACKTEST_PASSED,
        EventType.RISK_APPROVED,
        EventType.COMMITTEE_GO,
    }
)


async def _wait_for_tasks(tasks: list[asyncio.Task]) -> bool:
    """Retrieve completed failures and never wait forever on malicious code."""
    if not tasks:
        return True
    done, pending = await asyncio.wait(
        set(tasks),
        timeout=ORCHESTRATOR_SHUTDOWN_TIMEOUT,
    )
    for task in done:
        if not task.cancelled():
            task.exception()
    return not pending


class Orchestrator:
    """Always-on worker that coordinates all agents via the event bus."""

    def __init__(self) -> None:
        self.registry = MarketRegistry()
        self.bus = EventBus(
            observer=LatencyEventObserver(include_event_types=PIPELINE_HANDLED_EVENT_TYPES)
        )
        self.research = ResearchAgent(self.registry, self.bus)
        self.analyze = AnalyzeAgent(self.registry, self.bus)
        self.analysts = AnalystPanel(self.registry, self.bus)
        self.backtest = BacktestAgent(self.registry, self.bus)
        self.risk = RiskAgent(self.registry, self.bus)
        self.committee = InvestmentCommittee(self.bus)
        self.execute = ExecuteAgent(self.registry, self.bus)
        self.monitor = MonitorAgent(self.registry, self.bus, batch_reads=True)
        self.learn = LearnAgent(self.bus, change_cursor=SQLAlchemyLearningCursor())
        self.stream = AlpacaMarketDataStream(on_wakeup=self._stream_wakeup)
        self._running = False
        self._consumer_task: asyncio.Task | None = None
        self._learning_consumer_task: asyncio.Task | None = None
        self._scan_task: asyncio.Task | None = None
        self._monitor_task: asyncio.Task | None = None
        self._learning_task: asyncio.Task | None = None
        self._latency_reporter_task: asyncio.Task | None = None
        self._start_task: asyncio.Task | None = None
        self._protection_wakeup = asyncio.Event()
        self._stop_lock = asyncio.Lock()
        self._stop_requested = False
        self._started_once = False
        self._stopped = False

    def _ensure_start_allowed(self) -> None:
        if self._stop_requested:
            raise asyncio.CancelledError

    async def start(self) -> None:
        current = asyncio.current_task()
        if self._started_once or self._stop_requested:
            raise RuntimeError("orchestrator startup is not restartable")
        self._started_once = True
        self._start_task = current
        self._stopped = False
        try:
            await init_db()
            self._ensure_start_allowed()
            from src.learning.adaptive import restore_rules

            try:
                await restore_rules()
                self._ensure_start_allowed()
                await self.learn.catch_up()
            except Exception as exc:  # noqa: BLE001
                # Learning restores evidence only. It must never prevent bus
                # recovery, exact-order reconciliation, or protective monitoring.
                # No learned-rule or approval fallback is installed on failure.
                logger.error("startup_learning_failed", error=str(exc))
            self._ensure_start_allowed()
            await self.bus.connect()
            self._ensure_start_allowed()
            # The independent learning group must exist before recovery or scans
            # can publish and before acknowledged-history trimming can run.
            await self.bus.ensure_group(LEARNING_CONSUMER_GROUP, stream_key=STREAM_KEY)
            self._ensure_start_allowed()
            # Resolve durable pre-submission intents before consuming new events.
            # A recovery outage must not disable broker-position monitoring.
            try:
                await self.execute.recover()
            except Exception as exc:  # noqa: BLE001
                logger.error("startup_recovery_failed", error=str(exc))
            self._ensure_start_allowed()
            try:
                await self.monitor.reconcile_open_trades()
            except Exception as exc:  # noqa: BLE001
                logger.error("startup_reconciliation_failed", error=str(exc))
            self._ensure_start_allowed()
            if settings.alpaca_stream_enabled:
                try:
                    await self._refresh_stream_watchlist()
                    await self.stream.start()
                except Exception as exc:  # noqa: BLE001
                    # Streaming is only an optimization. Polling remains the
                    # authoritative protection path when startup cannot connect.
                    logger.error("stream_startup_failed", error=str(exc)[:300])
            self._ensure_start_allowed()

            # No await occurs between this final check and task retention. A
            # concurrent stop therefore sees either no running state or all tasks.
            self._running = True
            logger.info("orchestrator_started", mode=settings.trading_mode)
            self._consumer_task = asyncio.create_task(
                self.bus.consume(
                    "worker-1",
                    self._route_event,
                    max_concurrency=settings.event_handler_max_concurrency,
                )
            )
            self._learning_consumer_task = asyncio.create_task(
                self.bus.consume(
                    "learner-1",
                    self._route_learning_event,
                    max_concurrency=settings.learning_handler_max_concurrency,
                    stream_key=STREAM_KEY,
                    group_name=LEARNING_CONSUMER_GROUP,
                    observer=LatencyEventObserver(
                        include_event_types={EventType.TRADE_CLOSED}
                    ),
                )
            )
            self._scan_task = asyncio.create_task(self._scan_loop())
            self._monitor_task = asyncio.create_task(self._monitor_loop())
            self._learning_task = asyncio.create_task(self._learning_loop())
            self._latency_reporter_task = asyncio.create_task(self._latency_report_loop())

            await asyncio.gather(
                self._consumer_task,
                self._learning_consumer_task,
                self._scan_task,
                self._monitor_task,
                self._learning_task,
                self._latency_reporter_task,
            )
        except asyncio.CancelledError:
            logger.info("orchestrator_stopping")
            if self._stop_requested:
                # An external stop owns cleanup and is awaiting this task.
                return
            # SIGTERM/direct task cancellation still needs bounded child cleanup.
            await self.stop()
            raise
        except Exception:
            # gather() does not cancel siblings when one child fails. Route every
            # startup/supervision failure through the same bounded shutdown path.
            await self.stop()
            raise
        finally:
            if self._start_task is current:
                self._start_task = None

    async def stop(self) -> None:
        async with self._stop_lock:
            if self._stopped:
                return
            self._stop_requested = True
            self._running = False
            current = asyncio.current_task()
            start_task = self._start_task
            consumer = self._consumer_task
            others = [
                task
                for task in (
                    getattr(self, "_learning_consumer_task", None),
                    self._scan_task,
                    self._monitor_task,
                    getattr(self, "_learning_task", None),
                    getattr(self, "_latency_reporter_task", None),
                )
                if task is not None
            ]
            tasks = [start_task, consumer, *others]
            tasks = [task for task in tasks if task is not None and task is not current]
            for task in tasks:
                task.cancel()

            # Startup cannot be allowed to outlive this cleanup and launch later.
            # The consumer likewise finishes bounded lease containment before the
            # async Redis connection closes, preventing a close/reconnect race.
            all_stopped = await _wait_for_tasks(tasks)
            if not all_stopped:
                logger.error("orchestrator_task_shutdown_timeout")
                # A later stop may retry. Never report completion while startup or
                # a consumer can still run; process exit is the final boundary.
                return
            stream = getattr(self, "stream", None)
            if stream is not None:
                await stream.close()
            await self.bus.close()
            await self.registry.close_all()
            self._stopped = True

    async def _route_event(self, event: TradeEvent) -> None:
        try:
            if event.event_type == EventType.CANDIDATE_FOUND:
                await self.analyze.handle(event)
            elif event.event_type == EventType.SETUP_SCORED:
                await self.analysts.handle(event)
            elif event.event_type == EventType.ANALYSTS_READY:
                await self.backtest.handle(event)
            elif event.event_type == EventType.BACKTEST_PASSED:
                await self.risk.handle(event)
            elif event.event_type == EventType.RISK_APPROVED:
                await self.committee.handle(event)
            elif event.event_type == EventType.COMMITTEE_GO:
                await self.execute.handle(event)
            # TRADE_CLOSED is acknowledged by the pipeline group without doing
            # model/database learning work. Its independent durable group below
            # owns that slower, isolated failure domain.
        except Exception as e:
            logger.error(
                "route_error",
                event_type=event.event_type.value,
                symbol=event.symbol,
                error=str(e),
            )
            # EventBus must leave the input pending when any downstream write or
            # publication fails. Logging is not acknowledgement-safe handling.
            raise

    async def _route_learning_event(self, event: TradeEvent) -> None:
        if event.event_type == EventType.TRADE_CLOSED:
            # Receipts and adaptive snapshots make this redelivery-safe. Every
            # other event is only retained for this independent group's cursor.
            await self.learn.handle(event)

    async def _scan_loop(self) -> None:
        while self._running:
            latency_metrics.scheduler_tick("scan", expected_interval_seconds=settings.scan_interval)
            try:
                await self.research.run_scan()
            except Exception as e:  # noqa: BLE001
                logger.error("scan_loop_error", error=str(e))
            await asyncio.sleep(settings.scan_interval)

    async def _stream_wakeup(self, wakeup: StreamWakeup) -> None:
        """Coalesce validated hints into an authoritative monitor pass only."""
        if not self._running or not isinstance(wakeup, StreamWakeup):
            return
        # Do not use the hinted price to authorize anything. MonitorAgent fetches
        # fresh positions/quotes and repeats all session/risk/protection checks.
        self._protection_wakeup.set()

    async def _refresh_stream_watchlist(self) -> None:
        if not settings.alpaca_stream_enabled:
            return
        async with async_session() as session:
            rows = await session.execute(
                select(TradeRecord.symbol)
                .where(
                    TradeRecord.market == "us_equity",
                    TradeRecord.status.in_(("open", "reconcile")),
                )
                .order_by(TradeRecord.id.asc())
                .limit(settings.alpaca_stream_max_symbols)
            )
            symbols = list(rows.scalars().all())
        await self.stream.update_watchlist(symbols)

    async def _wait_for_protection_wakeup(self) -> None:
        try:
            await asyncio.wait_for(
                self._protection_wakeup.wait(), timeout=settings.monitor_interval
            )
        except TimeoutError:
            return
        # The websocket dispatcher is serial and bounded. A short coalescing delay
        # avoids running one full broker pass per quote during an active burst.
        await asyncio.sleep(settings.alpaca_stream_wakeup_debounce_seconds)

    async def _monitor_loop(self) -> None:
        while self._running:
            # Clear before, not after, the pass: a hint arriving during broker I/O
            # must schedule another authoritative pass rather than be lost.
            self._protection_wakeup.clear()
            latency_metrics.scheduler_tick(
                "protection", expected_interval_seconds=settings.monitor_interval
            )
            # Recovery, protection, and circuit breakers have isolated failure
            # domains. Learning has its own consumer and scheduler entirely.
            try:
                await self.execute.recover()
            except Exception as exc:  # noqa: BLE001
                logger.error("continuous_recovery_error", error=str(exc))
            try:
                await self.monitor.run_check()
            except Exception as exc:  # noqa: BLE001
                logger.error("monitor_loop_error", error=str(exc))
            try:
                risk = getattr(self, "risk", None)
                if risk is not None:
                    await risk.refresh_entry_circuit_breakers()
            except Exception as exc:  # noqa: BLE001
                logger.error("risk_circuit_loop_error", error=str(exc))
            if settings.alpaca_stream_enabled:
                try:
                    await self._refresh_stream_watchlist()
                except Exception as exc:  # noqa: BLE001
                    logger.error("stream_watchlist_error", error=str(exc)[:300])
            await self._wait_for_protection_wakeup()

    async def _latency_report_loop(self) -> None:
        """Publish aggregate worker telemetry off the event-handler hot path."""
        while self._running:
            try:
                await self.bus.publish_latency_snapshot(
                    latency_metrics.snapshot(include_records=False)
                )
            except Exception as exc:  # noqa: BLE001
                # Observability is best-effort and has its own failure domain.
                # Log only the class, never a provider/client exception message.
                logger.warning("latency_report_failed", error=type(exc).__name__)
            await asyncio.sleep(LATENCY_REPORT_INTERVAL_SECONDS)

    async def _learning_loop(self) -> None:
        while self._running:
            await asyncio.sleep(settings.monitor_interval)
            if not self._running:
                break
            latency_metrics.scheduler_tick(
                "learning", expected_interval_seconds=settings.monitor_interval
            )
            try:
                await self.learn.catch_up()
            except Exception as exc:  # noqa: BLE001
                logger.error("learn_loop_error", error=str(exc))


async def main() -> None:
    orchestrator = Orchestrator()
    loop = asyncio.get_event_loop()
    start_task = asyncio.create_task(orchestrator.start())
    stopping = asyncio.Event()

    def shutdown():
        if not stopping.is_set():
            stopping.set()
            # Set the permanent gate synchronously before cancellation. Even a
            # startup hook that suppresses CancelledError cannot advance into the
            # next recovery step or launch children after this signal.
            orchestrator._stop_requested = True
            orchestrator._running = False
            start_task.cancel()

    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, shutdown)

    try:
        await start_task
    except asyncio.CancelledError:
        if not stopping.is_set():
            raise
    finally:
        await orchestrator.stop()


if __name__ == "__main__":
    asyncio.run(main())
