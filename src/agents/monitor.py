import math
from datetime import UTC, datetime, timedelta

from sqlalchemy import select

from src.accounting import reconstruct
from src.bus.events import EventBus, publish_stage_event
from src.config import settings
from src.logging_config import logger
from src.markets.alpaca.adapter import AlpacaAdapter
from src.markets.alpaca.sessions import MarketSession
from src.markets.registry import MarketRegistry
from src.models.db import TradeRecord, async_session
from src.models.schemas import EventType, PipelineStage, TradeDirection
from src.scoring.levels import levels_are_sane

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
        return False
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
        return 0.0
    return (now - opened_at).total_seconds()


def executable_quote_price(quote, direction: str) -> float:
    """Return a trustworthy executable-side exit price, never a midpoint fallback."""
    if quote.bid is None or quote.ask is None:
        raise ValueError("Executable bid/ask is unavailable")
    try:
        bid = float(quote.bid)
        ask = float(quote.ask)
    except (TypeError, ValueError) as exc:
        raise ValueError("Executable bid/ask is not numeric") from exc
    if (
        not math.isfinite(bid)
        or not math.isfinite(ask)
        or bid <= 0
        or ask <= 0
        or ask < bid
    ):
        raise ValueError("Executable bid/ask has invalid geometry")

    midpoint = (bid + ask) / 2
    spread_pct = (ask - bid) / midpoint * 100
    if spread_pct > settings.monitor_max_spread_pct:
        raise ValueError(
            f"Quote spread {spread_pct:.4f}% exceeds monitor limit "
            f"{settings.monitor_max_spread_pct:.4f}%"
        )
    return bid if direction == TradeDirection.LONG.value else ask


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


def _naive_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value
    return value.astimezone(UTC).replace(tzinfo=None)


class MonitorAgent:
    """Broker-led position reconciliation followed by deterministic software exits."""

    def __init__(self, registry: MarketRegistry, bus: EventBus) -> None:
        self.registry = registry
        self.bus = bus

    async def reconcile_open_trades(self) -> int:
        """Apply actual FILL activities, including partial and external exits."""
        closed_events: list[dict] = []
        async with async_session() as session:
            rows = await session.execute(
                select(TradeRecord).where(TradeRecord.status.in_(("open", "reconcile")))
            )
            trades = rows.scalars().all()
            for trade in trades:
                from src.models.schemas import MarketType

                adapter = self.registry.get(MarketType(trade.market))
                try:
                    positions = await adapter.get_positions()
                    position = next(
                        (p for p in positions if p.symbol.upper() == trade.symbol.upper()), None
                    )
                    ledger = await self._ledger_for_trade(adapter, trade)
                    cycle = self._matching_cycle(trade, ledger)
                    if cycle is None:
                        trade.status = "reconcile"
                        trade.reconciliation_status = "matching_fill_cycle_not_found"
                        continue

                    kind, item = cycle
                    if kind == "closed":
                        if position is not None:
                            trade.status = "reconcile"
                            trade.reconciliation_status = "closed_cycle_but_broker_position_exists"
                            continue
                        self._apply_round_trip(trade, item)
                        closed_events.append(self._close_event(trade))
                        continue

                    if position is None:
                        trade.status = "reconcile"
                        trade.reconciliation_status = "open_ledger_but_no_broker_position"
                        continue
                    expected_direction = (
                        TradeDirection.LONG if item.side.value == "long" else TradeDirection.SHORT
                    )
                    if (
                        position.direction != expected_direction
                        or abs(position.quantity - float(item.remaining_quantity)) > 1e-7
                    ):
                        trade.status = "reconcile"
                        trade.reconciliation_status = "broker_ledger_quantity_mismatch"
                        continue

                    prior_status = trade.reconciliation_status or ""
                    trade.entry_price = float(item.average_entry_price)
                    trade.initial_quantity = float(item.entry_quantity)
                    trade.quantity = float(item.remaining_quantity)
                    trade.opened_at = _naive_utc(item.opened_at)
                    trade.realized_pnl = float(item.net_realized_pnl)
                    trade.fees = float(item.realized_fees)
                    if item.exits:
                        trade.last_fill_id = item.exits[-1].fill_id
                    if trade.protection == "broker_stop":
                        restore_stop = getattr(adapter, "restore_protective_stop", None)
                        if restore_stop is None:
                            trade.status = "reconcile"
                            trade.reconciliation_status = "protection_restore_unsupported"
                            continue
                        if not await restore_stop(
                            trade.symbol,
                            expected_direction,
                            float(item.remaining_quantity),
                            trade.stop_loss,
                        ):
                            trade.status = "reconcile"
                            trade.reconciliation_status = "protection_restore_failed"
                            logger.error(
                                "trade_protection_restore_failed",
                                symbol=trade.symbol,
                                quantity=float(item.remaining_quantity),
                            )
                            continue
                    trade.reconciliation_status = (
                        "partial_exit_reconciled" if item.exits else "reconciled"
                    )
                    if not prior_status.startswith("protection") or trade.protection == "broker_stop":
                        trade.status = "open"

                    if trade.protection == "unresolved":
                        trade.status = "reconcile"
                        cleanup = await adapter.close_position(trade.symbol)
                        trade.reconciliation_status = f"protection_cleanup_{cleanup.status}"
                except Exception as exc:  # noqa: BLE001
                    trade.status = "reconcile"
                    trade.reconciliation_status = "broker_data_unavailable"
                    logger.error("trade_reconcile_failed", symbol=trade.symbol, error=str(exc))
            await session.commit()

        for event in closed_events:
            await self._publish_close(event)
        return len(closed_events)

    async def _ledger_for_trade(self, adapter, trade: TradeRecord):
        after = trade.opened_at - timedelta(minutes=5)
        fills = [
            row
            for row in await adapter.get_fills(after)
            if row["symbol"].upper() == trade.symbol.upper()
        ]
        fills.sort(key=lambda row: row["time"])
        if trade.broker_order_id:
            entry_indexes = [
                index
                for index, row in enumerate(fills)
                if row.get("order_id") == trade.broker_order_id
            ]
            if not entry_indexes:
                return reconstruct([], [])
            # An earlier exit in the lookback can otherwise become an exit-only
            # short cycle and consume a rapid re-entry. The durable entry order
            # ID is the cycle boundary; fills before it belong to another trade.
            fills = fills[entry_indexes[0] :]
        fill_ids = {row["id"] for row in fills}
        order_ids = {row.get("order_id") for row in fills if row.get("order_id")}
        fee_rows = await adapter.get_fee_activities(after)
        fees = [
            row
            for row in fee_rows
            if (row.get("symbol") or "").upper() == trade.symbol.upper()
            or row.get("order_id") in order_ids
            or row.get("fill_id") in fill_ids
            or row.get("fill_activity_id") in fill_ids
        ]
        return reconstruct(fills, fees)

    @staticmethod
    def _matching_cycle(trade: TradeRecord, ledger):
        order_by_fill = {
            item.fill.activity_id: item.fill.order_id
            for item in ledger.fills
        }

        def matches(entries) -> bool:
            if trade.broker_order_id:
                return any(
                    order_by_fill.get(component.fill_id) == trade.broker_order_id
                    for component in entries
                )
            return any(
                abs((_naive_utc(component.timestamp) - trade.opened_at).total_seconds()) <= 300
                for component in entries
            )

        for trip in ledger.round_trips:
            if trip.symbol == trade.symbol.upper() and matches(trip.entries):
                return "closed", trip
        for position in ledger.open_positions:
            if position.symbol == trade.symbol.upper() and matches(position.entries):
                return "open", position
        return None

    @staticmethod
    def _apply_round_trip(trade: TradeRecord, trip) -> None:
        entry = float(trip.average_entry_price)
        quantity = float(trip.quantity)
        net_pnl = float(trip.net_pnl)
        trade.entry_price = entry
        trade.initial_quantity = quantity
        trade.quantity = 0.0
        trade.exit_price = float(trip.average_exit_price)
        trade.realized_pnl = net_pnl
        trade.fees = float(trip.fees)
        trade.pnl_pct = round(net_pnl / (entry * quantity) * 100, 4) if entry and quantity else 0.0
        initial_risk = abs(entry - trade.stop_loss) * quantity
        trade.r_multiple = round(net_pnl / initial_risk, 4) if initial_risk > 0 else 0.0
        trade.opened_at = _naive_utc(trip.opened_at)
        trade.closed_at = _naive_utc(trip.closed_at)
        trade.last_fill_id = trip.exits[-1].fill_id
        trade.close_reason = trade.close_reason or "broker_exit"
        trade.status = "closed"
        trade.reconciliation_status = "reconciled"

    @staticmethod
    def _close_event(trade: TradeRecord) -> dict:
        return {
            "trace_id": trade.trace_id,
            "symbol": trade.symbol,
            "market": trade.market,
            "exit_price": trade.exit_price,
            "pnl_pct": trade.pnl_pct,
            "r_multiple": trade.r_multiple,
            "reason": trade.close_reason,
            "entry": trade.entry_price,
            "stop": trade.stop_loss,
            "target": trade.target_price,
            "direction": trade.direction,
            "quantity": trade.initial_quantity,
            "remaining_quantity": 0.0,
            "realized_pnl": trade.realized_pnl,
            "fees": trade.fees,
            "fill_id": trade.last_fill_id,
            "closed_at": trade.closed_at.isoformat() if trade.closed_at else None,
        }

    async def _publish_close(self, event: dict) -> None:
        await publish_stage_event(
            self.bus,
            trace_id=event["trace_id"],
            event_type=EventType.TRADE_CLOSED,
            stage=PipelineStage.MONITOR.value,
            symbol=event["symbol"],
            market=event["market"],
            payload=event,
            memo=(
                f"Trade closed from broker fills: {event['reason']}, "
                f"net PnL=${event['realized_pnl']:.2f}, R={event['r_multiple']:.2f}"
            ),
        )
        logger.info(
            "trade_closed_reconciled",
            symbol=event["symbol"],
            reason=event["reason"],
            net_pnl=event["realized_pnl"],
            exit=event["exit_price"],
        )

    async def run_check(self) -> int:
        closed = await self.reconcile_open_trades()
        exit_requested = False
        async with async_session() as session:
            result = await session.execute(select(TradeRecord).where(TradeRecord.status == "open"))
            open_trades = result.scalars().all()

            for trade in open_trades:
                from src.models.schemas import MarketType

                if not levels_are_sane(
                    trade.direction, trade.entry_price, trade.stop_loss, trade.target_price
                ):
                    trade.status = "reconcile"
                    trade.reconciliation_status = "invalid_stored_levels"
                    logger.error("levels_reconcile_required", symbol=trade.symbol)
                    continue

                adapter = self.registry.get(MarketType(trade.market))
                if isinstance(adapter, AlpacaAdapter):
                    trading_session = await adapter.trading_session()
                    if trading_session is MarketSession.CLOSED:
                        continue
                try:
                    quote = await adapter.get_quote(trade.symbol)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("monitor_quote_failed", symbol=trade.symbol, error=str(exc))
                    continue
                try:
                    current = executable_quote_price(quote, trade.direction)
                except (TypeError, ValueError) as exc:
                    logger.warning(
                        "monitor_executable_quote_unavailable",
                        symbol=trade.symbol,
                        error=str(exc),
                    )
                    continue
                peak = update_peak(
                    trade.direction, trade.entry_price, current, trade.peak_price
                )
                trade.peak_price = peak

                _hit_stop, _hit_target, pnl_pct, _r_multiple = evaluate_exit(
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
                    datetime.now(UTC).replace(tzinfo=None),
                    settings.target_min_hold_seconds,
                )

                if reason:
                    close_result = await adapter.close_position(trade.symbol)
                    trade.close_reason = reason
                    trade.reconciliation_status = f"exit_requested:{reason}"
                    exit_requested = True
                    if getattr(close_result, "status", "") not in {"filled", "closed"}:
                        logger.warning(
                            "profit_close_pending",
                            symbol=trade.symbol,
                            reason=reason,
                            status=getattr(close_result, "status", "unknown"),
                        )
                    # No quote-based PnL is written here. The following broker
                    # ledger pass records actual partial or complete fills.
                    continue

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
                        "quantity": trade.quantity,
                        "realized_pnl": trade.realized_pnl,
                        "peak_price": trade.peak_price,
                    },
                    memo=f"Monitoring: {trade.symbol} @ {current:.4f}, PnL={pnl_pct:.2f}%",
                )

            await session.commit()

        if exit_requested:
            closed += await self.reconcile_open_trades()
        return closed
