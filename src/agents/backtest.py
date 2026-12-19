import asyncio
import math

from src.bus.events import EventBus, publish_stage_event
from src.config import settings
from src.logging_config import logger
from src.markets.freshness import require_recent_bars
from src.markets.registry import MarketRegistry
from src.models.db import AgentMemo, async_session
from src.models.schemas import BacktestResult, EventType, PipelineStage, TradeEvent


class BacktestAgent:
    """Validates setup on historical data before approval."""

    def __init__(self, registry: MarketRegistry, bus: EventBus) -> None:
        self.registry = registry
        self.bus = bus

    async def handle(self, event: TradeEvent) -> None:
        if event.event_type != EventType.ANALYSTS_READY:
            return

        setup_data = event.payload.get("setup", {})
        levels = setup_data.get("levels", {})
        direction = setup_data.get("direction", "LONG")
        total_score = event.payload.get("total_score", 0)

        if total_score < settings.top_setup_score_threshold:
            logger.info(
                "setup_below_top_threshold",
                symbol=event.symbol,
                score=total_score,
                floor=settings.top_setup_score_threshold,
            )
            return

        logger.info("backtest_started", symbol=event.symbol, score=total_score)
        adapter = self.registry.get(event.market)
        try:
            bars = await asyncio.wait_for(
                adapter.get_bars(event.symbol, timeframe="1H", limit=120),
                timeout=20,
            )
            bars = require_recent_bars(bars, timeframe="1H")
        except Exception as e:  # noqa: BLE001
            logger.warning("backtest_bars_unavailable", symbol=event.symbol, error=str(e))
            bars = []

        entry = levels.get("entry", 0)
        stop = levels.get("stop", 0)
        target = levels.get("target", 0)

        result = self._run_backtest(bars, entry, stop, target, direction)

        async with async_session() as session:
            memo = AgentMemo(
                trace_id=event.trace_id,
                stage=PipelineStage.BACKTEST.value,
                symbol=event.symbol,
                market=event.market.value,
                memo=result.memo,
                payload=result.model_dump(),
            )
            session.add(memo)
            await session.commit()

        event_type = EventType.BACKTEST_PASSED if result.passed else EventType.BACKTEST_FAILED
        await publish_stage_event(
            self.bus,
            trace_id=event.trace_id,
            event_type=event_type,
            stage=PipelineStage.BACKTEST.value,
            symbol=event.symbol,
            market=event.market.value,
            payload={
                "backtest": result.model_dump(),
                "setup": setup_data,
                "total_score": total_score,
                "analysts": event.payload.get("analysts"),
            },
            memo=result.memo,
        )
        logger.info(
            "backtest_complete",
            symbol=event.symbol,
            passed=result.passed,
            win_rate=result.win_rate,
        )

    def _run_backtest(
        self, bars: list, entry: float, stop: float, target: float, direction: str
    ) -> BacktestResult:
        """Validate history only; this is deliberately not an expectancy test."""
        invalid_reason = None
        if len(bars) < 30:
            invalid_reason = "Insufficient real historical bars"
        else:
            previous = None
            for bar in bars:
                values = (bar.open, bar.high, bar.low, bar.close, bar.volume)
                if (
                    not all(math.isfinite(float(value)) for value in values)
                    or min(bar.open, bar.high, bar.low, bar.close) <= 0
                    or bar.volume < 0
                    or bar.high < max(bar.open, bar.close)
                    or bar.low > min(bar.open, bar.close)
                    or bar.high < bar.low
                    or bar.timestamp.tzinfo is None
                    or bar.timestamp.utcoffset() is None
                    or (previous is not None and bar.timestamp <= previous)
                ):
                    invalid_reason = "Malformed or non-chronological historical bars"
                    break
                previous = bar.timestamp

        passed = invalid_reason is None
        memo = (
            "Historical data integrity: PASS (not profitability or expectancy evidence). "
            "No win rate or expectancy is inferred; use the immutable offline "
            "event-driven replay for performance evidence."
            if passed
            else f"Historical data integrity: FAIL — {invalid_reason}"
        )
        return BacktestResult(
            passed=passed,
            sample_size=len(bars),
            memo=memo,
        )
