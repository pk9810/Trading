from datetime import datetime

from sqlalchemy import select

from src.bus.events import EventBus, publish_stage_event
from src.config import settings
from src.logging_config import logger
from src.markets.alpaca.adapter import AlpacaAdapter
from src.markets.alpaca.sessions import MarketSession
from src.markets.registry import MarketRegistry
from src.models.db import TradeRecord, async_session
from src.models.schemas import EventType, PipelineStage, TradeDirection
from src.scoring.levels import levels_are_sane, rebase_levels

MIN_TARGET_PNL_PCT = 0.25
PROFIT_MIN_HOLD_SECONDS = 480  # 8 minutes — book winners without waiting out the target hold
TRAIL_ARM_R = 0.5
TRAIL_GIVEBACK = 0.4
BOOK_AT_R = 1.0
STALL_SECONDS = 900
STALL_MIN_PNL_PCT = 0.40
TIME_BOOK_SECONDS = 1800
TIME_BOOK_MIN_PNL_PCT = 0.35


def should_software_exit(
    opened_at: datetime | None,
    now: datetime,
    hit_stop: bool,
    hit_target: bool,
    min_hold_seconds: int,
    pnl_pct: float = 0.0,
    min_target_pnl_pct: float = MIN_TARGET_PNL_PCT,
) -> bool:
    """Stops exit immediately. Targets wait for hold time and a real profit after spread."""
    if hit_stop:
        return True
    if not hit_target:
        return False
    if pnl_pct < min_target_pnl_pct:
        return False
    if opened_at is None:
        return True
    held = (now - opened_at).total_seconds()
    return held >= min_hold_seconds


def evaluate_exit(
    entry: float,
    stop: float,
    target: float,
    current: float,
    direction: str,
) -> tuple[bool, bool, float, float]:
    """Pure exit logic: returns (hit_stop, hit_target, pnl_pct, r_multiple)."""
    sane = levels_are_sane(direction, entry, stop, target)
    if direction == TradeDirection.LONG.value:
        hit_stop = current <= stop
        hit_target = sane and current >= target
        pnl_pct = (current - entry) / entry * 100
        risk = abs(entry - stop)
        r_multiple = (current - entry) / risk if risk > 0 else 0.0
    else:
        hit_stop = current >= stop
        hit_target = sane and current <= target
        pnl_pct = (entry - current) / entry * 100
        risk = abs(entry - stop)
        r_multiple = (entry - current) / risk if risk > 0 else 0.0

    return hit_stop, hit_target, pnl_pct, r_multiple


def update_peak(direction: str, entry: float, current: float, peak: float | None) -> float:
    seed = peak if peak and peak > 0 else current
    if direction == TradeDirection.SHORT.value or direction == "SHORT":
        return min(seed, current, entry)
    return max(seed, current, entry)


def _held_seconds(opened_at: datetime | None, now: datetime) -> float:
    if opened_at is None:
        return 10_000.0
    return (now - opened_at).total_seconds()


def decide_exit(
    direction: str,
    entry: float,
    stop: float,
    target: float,
    current: float,
    peak: float,
    opened_at: datetime | None,
    now: datetime,
    min_hold_seconds: int,
    profit_min_hold: int = PROFIT_MIN_HOLD_SECONDS,
    stall_seconds: int = STALL_SECONDS,
    time_book_seconds: int = TIME_BOOK_SECONDS,
) -> str | None:
    """Stop, full target, then active profit: 1R, trail, stall, time-book."""
    hit_stop, hit_target, pnl_pct, r_multiple = evaluate_exit(
        entry, stop, target, current, direction
    )
    if should_software_exit(
        opened_at, now, hit_stop, hit_target, min_hold_seconds, pnl_pct=pnl_pct
    ):
        return "stop_hit" if hit_stop else "target_hit"

    if pnl_pct < MIN_TARGET_PNL_PCT:
        return None
    held = _held_seconds(opened_at, now)
    if held < profit_min_hold:
        return None

    is_short = direction in {TradeDirection.SHORT.value, "SHORT"}
    peak_gain = (entry - peak) if is_short else (peak - entry)
    giveback = (current - peak) if is_short else (peak - current)
    peak_r = peak_gain / abs(entry - stop) if entry != stop else 0.0
    giveback_frac = giveback / peak_gain if peak_gain > 0 else 0.0

    if peak_r >= TRAIL_ARM_R and giveback_frac >= TRAIL_GIVEBACK:
        return "trail_exit"
    if r_multiple >= BOOK_AT_R:
        return "book_1r"
    if held >= stall_seconds and pnl_pct >= STALL_MIN_PNL_PCT and giveback_frac >= 0.15:
        return "stall_exit"
    if held >= time_book_seconds and pnl_pct >= TIME_BOOK_MIN_PNL_PCT:
        return "time_book"
    return None
    return None


class MonitorAgent:
    """Tracks open positions and auto-closes on stop/target hit."""

    def __init__(self, registry: MarketRegistry, bus: EventBus) -> None:
        self.registry = registry
        self.bus = bus
        self._peaks: dict[int, float] = {}

    async def run_check(self) -> int:
        closed = 0
        async with async_session() as session:
            result = await session.execute(
                select(TradeRecord).where(TradeRecord.status == "open")
            )
            open_trades = result.scalars().all()

            for trade in open_trades:
                from src.models.schemas import MarketType

                if not levels_are_sane(
                    trade.direction, trade.entry_price, trade.stop_loss, trade.target_price
                ):
                    stop, target = rebase_levels(
                        trade.direction,
                        trade.entry_price,
                        trade.entry_price,
                        trade.stop_loss,
                        trade.target_price,
                        settings.min_risk_reward,
                    )
                    logger.warning(
                        "levels_rebased",
                        symbol=trade.symbol,
                        old_stop=trade.stop_loss,
                        old_target=trade.target_price,
                        stop=stop,
                        target=target,
                    )
                    trade.stop_loss = stop
                    trade.target_price = target

                adapter = self.registry.get(MarketType(trade.market))
                if isinstance(adapter, AlpacaAdapter):
                    trading_session = await adapter.trading_session()
                    if trading_session is MarketSession.CLOSED:
                        continue
                try:
                    quote = await adapter.get_quote(trade.symbol)
                except Exception as exc:
                    logger.warning(
                        "monitor_quote_failed", symbol=trade.symbol, error=str(exc)
                    )
                    continue
                current = quote.price
                peak = update_peak(
                    trade.direction,
                    trade.entry_price,
                    current,
                    self._peaks.get(trade.id),
                )
                self._peaks[trade.id] = peak

                hit_stop, hit_target, pnl_pct, r_multiple = evaluate_exit(
                    trade.entry_price,
                    trade.stop_loss,
                    trade.target_price,
                    current,
                    trade.direction,
                )
                reason = decide_exit(
                    trade.direction,
                    trade.entry_price,
                    trade.stop_loss,
                    trade.target_price,
                    current,
                    peak,
                    trade.opened_at,
                    datetime.utcnow(),
                    settings.target_min_hold_seconds,
                )

                if reason:
                    close_result = await adapter.close_position(trade.symbol)
                    if getattr(close_result, "status", "") not in {"filled", "closed"}:
                        logger.warning(
                            "profit_close_failed",
                            symbol=trade.symbol,
                            reason=reason,
                            status=getattr(close_result, "status", "unknown"),
                        )
                        continue
                    exit_px = close_result.filled_price or current
                    # A later order can contain only the remaining quantity after
                    # a partial close; retain the original size on the trade record.
                    qty = trade.quantity
                    if trade.direction == TradeDirection.LONG.value:
                        pnl_pct = (exit_px - trade.entry_price) / trade.entry_price * 100
                        risk = abs(trade.entry_price - trade.stop_loss)
                        r_multiple = (exit_px - trade.entry_price) / risk if risk > 0 else 0.0
                    else:
                        pnl_pct = (trade.entry_price - exit_px) / trade.entry_price * 100
                        risk = abs(trade.entry_price - trade.stop_loss)
                        r_multiple = (trade.entry_price - exit_px) / risk if risk > 0 else 0.0
                    if reason != "stop_hit" and pnl_pct < MIN_TARGET_PNL_PCT:
                        logger.info(
                            "profit_fill_not_green",
                            symbol=trade.symbol,
                            reason=reason,
                            pnl=pnl_pct,
                        )
                    trade.status = "closed"
                    trade.exit_price = exit_px
                    trade.quantity = qty
                    trade.pnl_pct = round(pnl_pct, 2)
                    trade.r_multiple = round(r_multiple, 2)
                    trade.closed_at = datetime.utcnow()
                    self._peaks.pop(trade.id, None)
                    closed += 1

                    await publish_stage_event(
                        self.bus,
                        trace_id=trade.trace_id,
                        event_type=EventType.TRADE_CLOSED,
                        stage=PipelineStage.MONITOR.value,
                        symbol=trade.symbol,
                        market=trade.market,
                        payload={
                            "exit_price": exit_px,
                            "pnl_pct": pnl_pct,
                            "r_multiple": r_multiple,
                            "reason": reason,
                            "entry": trade.entry_price,
                            "stop": trade.stop_loss,
                            "target": trade.target_price,
                            "direction": trade.direction,
                            "quantity": qty,
                        },
                        memo=f"Trade closed: {reason}, PnL={pnl_pct:.2f}%, R={r_multiple:.2f}",
                    )
                    logger.info(
                        "trade_closed",
                        symbol=trade.symbol,
                        reason=reason,
                        pnl=pnl_pct,
                        r=r_multiple,
                        exit=exit_px,
                    )
                else:
                    await publish_stage_event(
                        self.bus,
                        trace_id=trade.trace_id,
                        event_type=EventType.POSITION_UPDATE,
                        stage=PipelineStage.MONITOR.value,
                        symbol=trade.symbol,
                        market=trade.market,
                        payload={
                            "current_price": current,
                            "pnl_pct": round(pnl_pct, 2),
                            "entry": trade.entry_price,
                            "stop": trade.stop_loss,
                            "target": trade.target_price,
                        },
                        memo=f"Monitoring: {trade.symbol} @ {current:.4f}, PnL={pnl_pct:.2f}%",
                    )

            await session.commit()

        return closed
