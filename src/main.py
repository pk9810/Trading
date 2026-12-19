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

    async def start(self) -> None:
        await init_db()
        from src.learning.adaptive import restore_rules

        await restore_rules()
        await self.learn.catch_up()
        await self.bus.connect()
        # Resolve durable pre-submission intents before consuming any new events.
        # A recovery outage must not disable broker-position monitoring.
        try:
            await self.execute.recover()
        except Exception as exc:  # noqa: BLE001
            logger.error("startup_recovery_failed", error=str(exc))
        try:
            await self.monitor.reconcile_open_trades()
        except Exception as exc:  # noqa: BLE001
            logger.error("startup_reconciliation_failed", error=str(exc))
        self._running = True
        logger.info("orchestrator_started", mode=settings.trading_mode)

        consumer_task = asyncio.create_task(
            self.bus.consume("worker-1", self._route_event)
        )
        scan_task = asyncio.create_task(self._scan_loop())
        monitor_task = asyncio.create_task(self._monitor_loop())

        try:
            await asyncio.gather(consumer_task, scan_task, monitor_task)
        except asyncio.CancelledError:
            logger.info("orchestrator_stopping")

    async def stop(self) -> None:
        self._running = False
        await self.bus.close()
        await self.registry.close_all()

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

    def shutdown():
        asyncio.create_task(orchestrator.stop())

    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, shutdown)

    try:
        await orchestrator.start()
    finally:
        await orchestrator.stop()


if __name__ == "__main__":
    asyncio.run(main())
