import asyncio
import signal

from src.agents.analysts import AnalystPanel
from src.agents.analyze import AnalyzeAgent
from src.agents.backtest import BacktestAgent
from src.agents.execute import ExecuteAgent
from src.agents.learn import LearnAgent
from src.agents.monitor import MonitorAgent
from src.agents.research import ResearchAgent
from src.agents.risk import RiskAgent
from src.bus.events import EventBus
from src.committee.deliberate import InvestmentCommittee
from src.config import settings
from src.logging_config import logger
from src.markets.registry import MarketRegistry
from src.models.db import init_db
from src.models.schemas import (
    EventType,
    TradeEvent,
)

ORCHESTRATOR_SHUTDOWN_TIMEOUT = 5.0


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
        self.bus = EventBus()
        self.research = ResearchAgent(self.registry, self.bus)
        self.analyze = AnalyzeAgent(self.registry, self.bus)
        self.analysts = AnalystPanel(self.registry, self.bus)
        self.backtest = BacktestAgent(self.registry, self.bus)
        self.risk = RiskAgent(self.registry, self.bus)
        self.committee = InvestmentCommittee(self.bus)
        self.execute = ExecuteAgent(self.registry, self.bus)
        self.monitor = MonitorAgent(self.registry, self.bus)
        self.learn = LearnAgent(self.bus)
        self._running = False
        self._consumer_task: asyncio.Task | None = None
        self._scan_task: asyncio.Task | None = None
        self._monitor_task: asyncio.Task | None = None
        self._start_task: asyncio.Task | None = None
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

            # No await occurs between this final check and task retention. A
            # concurrent stop therefore sees either no running state or all tasks.
            self._running = True
            logger.info("orchestrator_started", mode=settings.trading_mode)
            self._consumer_task = asyncio.create_task(
                self.bus.consume("worker-1", self._route_event)
            )
            self._scan_task = asyncio.create_task(self._scan_loop())
            self._monitor_task = asyncio.create_task(self._monitor_loop())

            await asyncio.gather(
                self._consumer_task,
                self._scan_task,
                self._monitor_task,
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
            others = [task for task in (self._scan_task, self._monitor_task) if task is not None]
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
            elif event.event_type == EventType.TRADE_CLOSED:
                await self.learn.handle(event)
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

    async def _scan_loop(self) -> None:
        while self._running:
            try:
                await self.research.run_scan()
            except Exception as e:  # noqa: BLE001
                logger.error("scan_loop_error", error=str(e))
            await asyncio.sleep(settings.scan_interval)

    async def _monitor_loop(self) -> None:
        while self._running:
            # Recovery, protection, circuit breakers, and learning have isolated
            # failure domains: one unavailable dependency cannot silence the rest.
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
            try:
                await self.learn.catch_up()
            except Exception as exc:  # noqa: BLE001
                logger.error("learn_loop_error", error=str(exc))
            await asyncio.sleep(settings.monitor_interval)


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
