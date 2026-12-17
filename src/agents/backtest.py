import asyncio

from src.bus.events import EventBus, publish_stage_event
from src.config import settings
from src.logging_config import logger
from src.markets.registry import MarketRegistry
from src.models.db import AgentMemo, async_session
from src.models.schemas import BacktestResult, EventType, PipelineStage, TradeDirection, TradeEvent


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

        from src.learning.adaptive import rules

        if total_score < rules.min_score:
            logger.info("setup_below_top_threshold", symbol=event.symbol, score=total_score, floor=rules.min_score)
            return
        if rules.symbol_blocked(event.symbol):
            logger.info("symbol_cooled_after_loss", symbol=event.symbol)
            return

        logger.info("backtest_started", symbol=event.symbol, score=total_score)
        adapter = self.registry.get(event.market)
        try:
            bars = await asyncio.wait_for(
                adapter.get_bars(event.symbol, timeframe="1H", limit=120),
                timeout=20,
            )
        except Exception as e:
            logger.warning("backtest_bars_timeout", symbol=event.symbol, error=str(e))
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
        if len(bars) < 30:
            return BacktestResult(
                passed=False,
                win_rate=0,
                expectancy=0,
                max_drawdown=0,
                sample_size=0,
                avg_r=0,
                memo="Insufficient historical data for backtest",
            )

        trades = []
        if not entry or entry <= 0:
            entry = bars[-1].close
        stop_pct = abs(entry - stop) / entry if stop else 0.02
        target_pct = abs(target - entry) / entry if target else 0.03
        r_ratio = target_pct / stop_pct if stop_pct else 0

        for i in range(20, len(bars) - 5):
            price = bars[i].close
            future = bars[i + 5].close
            risk = price * stop_pct
            if risk <= 0:
                continue
            if direction == TradeDirection.LONG.value:
                pnl = (future - price) / risk
            else:
                pnl = (price - future) / risk
            trades.append(max(min(pnl, r_ratio if r_ratio else 3.0), -1.0))

        if not trades:
            return BacktestResult(
                passed=False,
                win_rate=0,
                expectancy=0,
                max_drawdown=0,
                sample_size=0,
                avg_r=0,
                memo="No trades generated in backtest window",
            )

        wins = [t for t in trades if t > 0]
        win_rate = len(wins) / len(trades) * 100
        avg_r = sum(trades) / len(trades)
        expectancy = avg_r

        cumulative = 0
        peak = 0
        max_dd = 0
        for t in trades:
            cumulative += t
            peak = max(peak, cumulative)
            max_dd = max(max_dd, peak - cumulative)

        passed = expectancy > 0 and win_rate >= settings.backtest_min_win_rate and len(trades) >= 15

        memo = (
            f"Backtest: {len(trades)} trades, win_rate={win_rate:.1f}%, "
            f"expectancy={expectancy:.2f}R, max_dd={max_dd:.2f}R. "
            f"{'PASSED' if passed else 'FAILED'}"
        )

        return BacktestResult(
            passed=passed,
            win_rate=round(win_rate, 2),
            expectancy=round(expectancy, 2),
            max_drawdown=round(max_dd, 2),
            sample_size=len(trades),
            avg_r=round(avg_r, 2),
            memo=memo,
        )
