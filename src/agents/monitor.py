import asyncio
import hashlib
import math
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from sqlalchemy import select

from src.accounting import FeeActivity, Fill, OpenPosition, RoundTrip, reconstruct
from src.agents.safety import record_incident, resolve_incident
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

CLOSE_PUBLISH_PENDING = "close_publish_pending"
CLOSE_PUBLISHED = "close_published"
CLOSE_ROTATION_STATUSES = (CLOSE_PUBLISHED, "reconciled")
CLOSED_ACCOUNTING_BATCH_SIZE = 1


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
    """Return a fresh trustworthy executable-side exit price, never a midpoint."""
    timestamp = getattr(quote, "timestamp", None)
    if timestamp is None or timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("Executable quote timestamp must include a timezone")
    age = datetime.now(UTC) - timestamp.astimezone(UTC)
    if age > timedelta(seconds=settings.quote_max_age_seconds) or age < -timedelta(minutes=5):
        raise ValueError("Executable quote is stale or future-dated")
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

    held = _held_seconds(opened_at, now)
    is_short = direction in {TradeDirection.SHORT.value, "SHORT"}
    peak_gain = (entry - peak) if is_short else (peak - entry)
    giveback = (current - peak) if is_short else (peak - current)
    peak_r = peak_gain / abs(entry - stop) if entry != stop else 0.0
    giveback_frac = giveback / peak_gain if peak_gain > 0 else 0.0

    # Once armed, a fast reversal must not disarm the trail merely because the
    # current quote fell below the profit-booking threshold. Stops still win above.
    if held >= profit_min_hold and peak_r >= TRAIL_ARM_R and giveback_frac >= TRAIL_GIVEBACK:
        return "trail_exit"
    if pnl_pct < MIN_TARGET_PNL_PCT or held < profit_min_hold:
        return None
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

    def __init__(
        self,
        registry: MarketRegistry,
        bus: EventBus,
        *,
        batch_reads: bool = False,
    ) -> None:
        self.registry = registry
        self.bus = bus
        # Explicit opt-in keeps small embedded adapters/tests on their original
        # get_quote contract. Production enables the multi-symbol Alpaca path.
        self.batch_reads = batch_reads

    async def _position_snapshots(self, markets) -> dict:
        """One authoritative position read per market and protection phase."""
        markets = list(markets)

        async def read(market):
            return market, await self.registry.get(market).get_positions()

        if not markets:
            return {}
        pairs = await asyncio.gather(
            *(read(market) for market in markets),
            return_exceptions=True,
        )
        snapshots = {}
        for market, pair in zip(markets, pairs, strict=True):
            if isinstance(pair, BaseException):
                snapshots[market] = pair
            else:
                _returned_market, positions = pair
                snapshots[market] = positions
        return snapshots

    async def _quote_snapshots(self, trades) -> tuple[dict, dict]:
        """Batch quote reads when supported, with per-symbol fail-closed fallback."""
        from src.models.schemas import MarketType

        by_market: dict[MarketType, list[str]] = {}
        for trade in trades:
            market = MarketType(trade.market)
            by_market.setdefault(market, []).append(trade.symbol.upper())

        async def read(market, symbols):
            adapter = self.registry.get(market)
            batch = getattr(adapter, "get_quotes", None) if self.batch_reads else None
            if batch is not None:
                return await batch(list(dict.fromkeys(symbols)))
            # Non-Alpaca test/embedded adapters retain their original interface.
            rows = await asyncio.gather(
                *(adapter.get_quote(symbol) for symbol in dict.fromkeys(symbols)),
                return_exceptions=True,
            )
            quotes = {}
            errors = {}
            for symbol, row in zip(dict.fromkeys(symbols), rows, strict=True):
                if isinstance(row, BaseException):
                    errors[symbol] = row
                else:
                    quotes[symbol] = row
            return quotes, errors

        quotes: dict[MarketType, dict] = {}
        errors: dict[MarketType, dict | BaseException] = {}
        for market, symbols in by_market.items():
            try:
                result = await read(market, symbols)
                if isinstance(result, tuple):
                    market_quotes, market_errors = result
                else:
                    market_quotes, market_errors = result, {}
                quotes[market] = market_quotes
                errors[market] = market_errors
            except Exception as exc:  # noqa: BLE001
                quotes[market] = {}
                errors[market] = exc
        return quotes, errors

    @staticmethod
    def _snapshot_value(snapshot: dict, key):
        value = snapshot.get(key, [])
        if isinstance(value, BaseException):
            raise value
        return value

    async def reconcile_open_trades(self) -> int:
        """Reconcile owned fills and retry durable close publication."""
        closed_publications: list[tuple[TradeRecord, dict]] = []
        protection_resolved: list[str] = []
        ownership_resolved: list[str] = []
        async with async_session() as session:
            # Active risk and every unpublished close always run immediately.
            rows = await session.execute(
                select(TradeRecord).where(
                    TradeRecord.status.in_(("open", "reconcile"))
                    | (
                        (TradeRecord.status == "closed")
                        & (TradeRecord.reconciliation_status == CLOSE_PUBLISH_PENDING)
                    )
                )
            )
            trades = [
                row
                for row in rows.scalars().all()
                if row.status in {"open", "reconcile"}
                or (
                    row.status == "closed"
                    and row.reconciliation_status == CLOSE_PUBLISH_PENDING
                )
            ]
            # Historical late-fee refresh is a durable one-row rotation. NULLS
            # FIRST seeds unseen rows; checked_at moves each attempted row behind
            # its peers so a broken broker feed cannot monopolize monitor passes.
            rotation_rows = await session.execute(
                select(TradeRecord)
                .where(
                    (TradeRecord.status == "closed")
                    & TradeRecord.reconciliation_status.in_(CLOSE_ROTATION_STATUSES)
                )
                .order_by(
                    TradeRecord.accounting_checked_at.asc().nulls_first(),
                    TradeRecord.id.asc(),
                )
                .limit(CLOSED_ACCOUNTING_BATCH_SIZE)
            )
            trades.extend(
                row
                for row in rotation_rows.scalars().all()
                if row.status == "closed"
                and row.reconciliation_status in CLOSE_ROTATION_STATUSES
            )
            from src.models.schemas import MarketType

            position_snapshots = await self._position_snapshots(
                {
                    MarketType(row.market)
                    for row in trades
                    if row.status in {"open", "reconcile"}
                }
            )
            symbol_counts = {}
            for row in trades:
                if row.status == "closed":
                    continue
                key = (row.market, row.symbol.upper())
                symbol_counts[key] = symbol_counts.get(key, 0) + 1
            for trade in trades:
                from src.models.schemas import MarketType

                if trade.status == "closed":
                    # Every attempted refresh advances the durable rotation cursor,
                    # including unavailable, ambiguous, and poisoned broker rows.
                    trade.accounting_checked_at = datetime.now(UTC).replace(tzinfo=None)
                    # A closed row remains accounting-active: direct fees can arrive
                    # late, and an unpublished close must survive process restarts.
                    prior_status = trade.reconciliation_status or ""
                    try:
                        adapter = self.registry.get(MarketType(trade.market))
                        ledger = await self._ledger_for_trade(adapter, trade)
                        cycle = self._matching_cycle(trade, ledger)
                        if cycle is None or cycle[0] != "closed":
                            logger.error(
                                "closed_trade_fill_cycle_unavailable",
                                symbol=trade.symbol,
                                status=prior_status,
                            )
                            continue
                        item = cycle[1]
                        if self._unowned_entry_fill_ids(trade, item, ledger):
                            # Never publish or adopt accounting from an ambiguous
                            # cycle, even if an earlier feed snapshot looked complete.
                            logger.error(
                                "closed_trade_cycle_ownership_ambiguous",
                                symbol=trade.symbol,
                            )
                            continue
                        if not await self._confirm_flat_owned_close(
                            adapter,
                            trade,
                            allow_superseded=prior_status in CLOSE_ROTATION_STATUSES,
                        ):
                            # The closed accounting row remains retryable, but a
                            # crashed CLOSE_PENDING fence must not strand re-entry.
                            logger.error(
                                "closed_trade_flat_fence_unresolved",
                                symbol=trade.symbol,
                            )
                        previous_accounting = (
                            trade.realized_pnl,
                            trade.fees,
                            trade.pnl_pct,
                            trade.r_multiple,
                        )
                        self._apply_round_trip(
                            trade, item, publication_status=prior_status
                        )
                        if prior_status == CLOSE_PUBLISH_PENDING:
                            closed_publications.append((trade, self._close_event(trade)))
                        elif previous_accounting != (
                            trade.realized_pnl,
                            trade.fees,
                            trade.pnl_pct,
                            trade.r_multiple,
                        ):
                            # LearnAgent.catch_up rereads this durable correction.
                            # A second ordinary TRADE_CLOSED would double-count it.
                            logger.info(
                                "closed_trade_accounting_corrected",
                                symbol=trade.symbol,
                                net_pnl=trade.realized_pnl,
                                fees=trade.fees,
                            )
                    except Exception as exc:  # noqa: BLE001
                        # Accounting recovery must never reopen a closed trade or
                        # erase its durable publication state.
                        logger.error(
                            "closed_trade_reconcile_failed",
                            symbol=trade.symbol,
                            error=str(exc),
                        )
                    continue

                if symbol_counts[(trade.market, trade.symbol.upper())] != 1:
                    trade.status = "reconcile"
                    trade.reconciliation_status = "ambiguous_trade_ownership"
                    trade.protection_failed_at = trade.protection_failed_at or datetime.now(
                        UTC
                    ).replace(tzinfo=None)
                    continue
                adapter = self.registry.get(MarketType(trade.market))
                position = None
                try:
                    positions = self._snapshot_value(
                        position_snapshots, MarketType(trade.market)
                    )
                    position = next(
                        (p for p in positions if p.symbol.upper() == trade.symbol.upper()), None
                    )
                    ledger = await self._ledger_for_trade(adapter, trade)
                    cycle = self._matching_cycle(trade, ledger)
                    if cycle is None:
                        if (
                            position is not None
                            and position.direction.value == trade.direction
                            and abs(position.quantity - trade.quantity) <= 1e-7
                            and trade.broker_order_id
                        ):
                            # The exact broker entry ID and current residual are
                            # known; a delayed activities feed must not disable exits.
                            trade.reconciliation_status = "accounting_unavailable"
                        else:
                            trade.status = "reconcile"
                            trade.reconciliation_status = "matching_fill_cycle_not_found"
                            trade.protection_failed_at = trade.protection_failed_at or datetime.now(
                                UTC
                            ).replace(tzinfo=None)
                        continue

                    kind, item = cycle
                    unowned_entries = self._unowned_entry_fill_ids(trade, item, ledger)
                    if unowned_entries:
                        # Entries from the original order may arrive as multiple
                        # fills, but this strategy has no scale-in path. Any other
                        # same-side entry makes weighted-average ownership unsafe.
                        trade.status = "reconcile"
                        trade.reconciliation_status = "ambiguous_cycle_ownership"
                        trade.protection_failed_at = trade.protection_failed_at or datetime.now(
                            UTC
                        ).replace(tzinfo=None)
                        logger.error(
                            "trade_cycle_ownership_ambiguous",
                            symbol=trade.symbol,
                            fill_ids=unowned_entries,
                        )
                        continue
                    if kind == "closed":
                        if position is not None:
                            trade.status = "reconcile"
                            trade.reconciliation_status = "closed_cycle_but_broker_position_exists"
                            trade.protection_failed_at = trade.protection_failed_at or datetime.now(
                                UTC
                            ).replace(tzinfo=None)
                            continue
                        if not await self._confirm_flat_owned_close(adapter, trade):
                            trade.status = "reconcile"
                            trade.reconciliation_status = "close_flat_confirmation_failed"
                            trade.protection_failed_at = (
                                trade.protection_failed_at
                                or datetime.now(UTC).replace(tzinfo=None)
                            )
                            continue
                        self._apply_round_trip(trade, item)
                        closed_publications.append((trade, self._close_event(trade)))
                        continue

                    if position is None:
                        # The shared snapshot predates this trade's ledger read. A
                        # fill can become visible between them, so refresh this
                        # inconsistency instead of skipping software protection.
                        refreshed_positions = await adapter.get_positions()
                        position = next(
                            (
                                row
                                for row in refreshed_positions
                                if row.symbol.upper() == trade.symbol.upper()
                            ),
                            None,
                        )
                        if position is None:
                            trade.status = "reconcile"
                            trade.reconciliation_status = "open_ledger_but_no_broker_position"
                            trade.protection_failed_at = (
                                trade.protection_failed_at
                                or datetime.now(UTC).replace(tzinfo=None)
                            )
                            continue
                        position_snapshots[MarketType(trade.market)] = refreshed_positions
                    expected_direction = (
                        TradeDirection.LONG if item.side.value == "long" else TradeDirection.SHORT
                    )
                    if (
                        position.direction != expected_direction
                        or abs(position.quantity - float(item.remaining_quantity)) > 1e-7
                    ):
                        trade.status = "reconcile"
                        trade.reconciliation_status = "broker_ledger_quantity_mismatch"
                        trade.protection_failed_at = trade.protection_failed_at or datetime.now(
                            UTC
                        ).replace(tzinfo=None)
                        continue
                    entry_fence_state = None
                    if isinstance(adapter, AlpacaAdapter) and trade.broker_order_id:
                        entry_fence_state = await adapter.owned_entry_state(
                            trade.symbol,
                            trade.broker_order_id,
                            session_factory=async_session,
                        )
                    prior_status = trade.reconciliation_status or ""
                    eod_pending = trade.close_reason == "eod_flat"
                    if entry_fence_state == "close_pending":
                        # Do not restore a stop while a close response is unresolved.
                        # run_check may retry only this entry's deterministic close.
                        if not prior_status.startswith(("entry_cleanup_", "entry_risk")):
                            trade.reconciliation_status = "entry_close_pending"
                        continue
                    if (
                        isinstance(adapter, AlpacaAdapter)
                        and trade.broker_order_id
                        and entry_fence_state not in {"active", "protection_pending"}
                    ):
                        # Accounting may describe a historical cycle, but only
                        # the latest coordinated entry can authorize stop changes.
                        # A durable pending stop is retried through the same exact
                        # entry; it is never treated as replacement ownership.
                        trade.status = "reconcile"
                        trade.reconciliation_status = "entry_fence_mismatch"
                        trade.protection_failed_at = (
                            trade.protection_failed_at
                            or datetime.now(UTC).replace(tzinfo=None)
                        )
                        continue
                    trade.entry_price = float(item.average_entry_price)
                    if trade.initial_quantity is None:
                        trade.initial_quantity = float(item.entry_quantity)
                    trade.quantity = float(item.remaining_quantity)
                    trade.opened_at = _naive_utc(item.opened_at)
                    trade.realized_pnl = float(item.net_realized_pnl)
                    trade.fees = float(item.realized_fees)
                    if item.exits:
                        trade.last_fill_id = item.exits[-1].fill_id
                    trading_session = MarketSession.REGULAR
                    if isinstance(adapter, AlpacaAdapter):
                        trading_session = await adapter.trading_session(require_known=True)
                    if (
                        trading_session is not MarketSession.REGULAR
                        and trade.protection == "broker_stop"
                    ):
                        # App-created Alpaca stops are day-only. Entry session does
                        # not extend native protection beyond regular hours.
                        trade.protection = "software"
                    if trade.protection == "broker_stop" and trading_session is MarketSession.REGULAR:
                        restore_stop = getattr(adapter, "restore_protective_stop", None)
                        if restore_stop is None:
                            trade.status = "reconcile"
                            trade.reconciliation_status = "protection_restore_unsupported"
                            trade.protection_failed_at = trade.protection_failed_at or datetime.now(UTC).replace(tzinfo=None)
                            continue
                        if isinstance(adapter, AlpacaAdapter):
                            restored = await restore_stop(
                                trade.symbol,
                                expected_direction,
                                float(item.remaining_quantity),
                                trade.stop_loss,
                                expected_entry_order_id=trade.broker_order_id or "",
                                session_factory=async_session,
                            )
                        else:
                            restored = await restore_stop(
                                trade.symbol,
                                expected_direction,
                                float(item.remaining_quantity),
                                trade.stop_loss,
                            )
                        if not restored:
                            trade.status = "reconcile"
                            trade.reconciliation_status = "protection_restore_failed"
                            trade.protection_failed_at = trade.protection_failed_at or datetime.now(UTC).replace(tzinfo=None)
                            logger.error(
                                "trade_protection_restore_failed",
                                symbol=trade.symbol,
                                quantity=float(item.remaining_quantity),
                            )
                            continue
                    if eod_pending:
                        trade.reconciliation_status = "eod_flat_pending"
                    else:
                        trade.reconciliation_status = (
                            "partial_exit_reconciled" if item.exits else "reconciled"
                        )
                    entry_failure = prior_status.startswith(
                        ("entry_risk", "entry_cleanup", "execution_", "fill_risk")
                    )
                    if not entry_failure and (
                        not prior_status.startswith("protection")
                        or trade.protection == "broker_stop"
                    ):
                        trade.status = "open"
                    elif entry_failure:
                        trade.reconciliation_status = prior_status

                    if trade.protection == "unresolved":
                        # Never flatten a whole symbol from accounting recovery.
                        # The owned trade remains eligible for software protection.
                        trade.status = "reconcile"
                        trade.reconciliation_status = "protection_unresolved"
                        trade.protection_failed_at = trade.protection_failed_at or datetime.now(
                            UTC
                        ).replace(tzinfo=None)
                    else:
                        if (
                            trade.protection == "broker_stop"
                            and trading_session is MarketSession.REGULAR
                            and not eod_pending
                        ):
                            # Reaching this point means restore_protective_stop
                            # confirmed native protection during this accounting pass.
                            # An unfinished EOD liquidation instead remains due until
                            # broker fills confirm that the owned position is flat.
                            trade.protection_failed_at = None
                            protection_resolved.append(trade.trace_id)
                        # Software protection is cleared only by run_check after a
                        # fresh quote and successful protective evaluation. Accounting
                        # reconstruction alone cannot prove that exits are operational.
                        ownership_resolved.extend(
                            (
                                f"orphan:{trade.market}:{trade.symbol.upper()}",
                                f"orphan_position:{trade.market}:{trade.symbol.upper()}",
                                f"ownership_conflict:{trade.market}:{trade.symbol.upper()}",
                            )
                        )
                except Exception as exc:  # noqa: BLE001
                    position_matches = position is not None and (
                        position.direction.value == trade.direction
                    )
                    if position_matches:
                        # Fill/fee accounting is independent of emergency exits.
                        # run_check re-verifies this position and quote before acting.
                        trade.reconciliation_status = "accounting_unavailable"
                    else:
                        trade.status = "reconcile"
                        trade.reconciliation_status = "broker_data_unavailable"
                        trade.protection_failed_at = trade.protection_failed_at or datetime.now(
                            UTC
                        ).replace(tzinfo=None)
                    logger.error("trade_reconcile_failed", symbol=trade.symbol, error=str(exc))
            # The closed row and pending marker commit before any external side
            # effect. A process crash can therefore only retry, never lose, it.
            await session.commit()
            for closed_trade, event in closed_publications:
                await resolve_incident(
                    f"protection:{event['trace_id']}", session_factory=async_session
                )
                await resolve_incident(
                    f"entry_risk:{event['trace_id']}", session_factory=async_session
                )
                await resolve_incident(
                    f"execution:{event['trace_id']}", session_factory=async_session
                )
                try:
                    await self._publish_close(event)
                except Exception as exc:  # noqa: BLE001
                    # Keep the durable pending marker for the next monitor pass.
                    logger.error(
                        "trade_close_publication_failed",
                        symbol=event["symbol"],
                        error=str(exc),
                    )
                    continue
                closed_trade.reconciliation_status = CLOSE_PUBLISHED
                await session.commit()

        for key in ownership_resolved:
            await resolve_incident(key, session_factory=async_session)
        for trace_id in protection_resolved:
            await resolve_incident(f"protection:{trace_id}", session_factory=async_session)
        return len(closed_publications)

    @staticmethod
    async def _confirm_flat_owned_close(
        adapter, trade: TradeRecord, *, allow_superseded: bool = False
    ) -> bool:
        if not isinstance(adapter, AlpacaAdapter) or not trade.broker_order_id:
            return True
        if allow_superseded and await adapter.owned_entry_state(
            trade.symbol,
            trade.broker_order_id,
            session_factory=async_session,
        ) is None:
            # Late-fee accounting for an old published close must not clear or
            # complain about a newer entry's fence. An empty fence also needs no
            # broker read. Unpublished closes never take this relaxed path.
            return True
        return await adapter.confirm_owned_flat_close(
            trade.symbol,
            trade.broker_order_id,
            session_factory=async_session,
        )

    async def _ledger_for_trade(self, adapter, trade: TradeRecord):
        symbol = trade.symbol.upper()
        after = trade.opened_at - timedelta(minutes=5)

        async def read_fills(since: datetime) -> list[Fill]:
            rows = await adapter.get_fills(since)
            normalized = [
                Fill.from_activity(row)
                for row in rows
                if str(row.get("symbol") or "").upper() == symbol
            ]
            return sorted(normalized, key=lambda row: row.timestamp)

        fills = await read_fills(after)
        if trade.broker_order_id:
            expected = Decimal(str(trade.initial_quantity or trade.quantity or 0))
            entry_quantity = sum(
                (row.quantity for row in fills if row.order_id == trade.broker_order_id),
                Decimal(0),
            )
            if not any(row.order_id == trade.broker_order_id for row in fills) or (
                expected > 0 and entry_quantity + Decimal("0.0000001") < expected
            ):
                # opened_at initially records the terminal fill. A partial entry
                # can precede the five-minute window; entries are day orders, so
                # one prior UTC day retrieves the complete same-session order.
                earlier = trade.opened_at - timedelta(days=1)
                fills = await read_fills(earlier)
                after = min(after, earlier)

            entry_indexes = [
                index
                for index, row in enumerate(fills)
                if row.order_id == trade.broker_order_id
            ]
            if not entry_indexes:
                return reconstruct([], [])
            # An earlier exit in the lookback can otherwise become an exit-only
            # short cycle and consume a rapid re-entry. The durable entry order
            # ID is the cycle boundary; fills before it belong to another trade.
            fills = fills[entry_indexes[0] :]

        if not fills:
            return reconstruct([], [])
        cycle_start = fills[0].timestamp
        after = min(after, _naive_utc(cycle_start))
        fill_ids = {row.activity_id for row in fills}
        order_ids = {row.order_id for row in fills if row.order_id}
        fee_rows = await adapter.get_fee_activities(after)
        fees = []
        for row in fee_rows:
            fee = FeeActivity.from_activity(row)
            direct_attribution = fee.fill_id in fill_ids or fee.order_id in order_ids
            symbol_only = (
                fee.fill_id is None
                and fee.order_id is None
                and fee.symbol == symbol
                and fee.timestamp >= cycle_start
            )
            if direct_attribution or symbol_only:
                fees.append(fee)
        # Symbol-only fees remain visible as unallocated, never pro-rata across
        # adjacent cycles. Direct fill/order evidence remains authoritative.
        return reconstruct(fills, fees, allocate_symbol_fees=False)

    @staticmethod
    def _matching_cycle(trade: TradeRecord, ledger):
        order_by_fill = {
            item.fill.activity_id: item.fill.order_id for item in ledger.fills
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

        cycles = [
            ("closed", trip)
            for trip in ledger.round_trips
            if trip.symbol == trade.symbol.upper()
        ]
        cycles.extend(
            ("open", position)
            for position in ledger.open_positions
            if position.symbol == trade.symbol.upper()
        )
        candidates = [item for item in cycles if matches(item[1].entries)]
        if len(candidates) == 1:
            return candidates[0]
        if not trade.broker_order_id or len(candidates) != len(cycles) or not cycles:
            # A legacy row without its entry order ID cannot safely choose between
            # adjacent cycles that both match its coarse timestamp. An exact-order
            # merge is also forbidden when any other entry cycle is present.
            return None
        if any(
            not cycle.entries
            or any(
                order_by_fill.get(component.fill_id) != trade.broker_order_id
                for component in cycle.entries
            )
            or cycle.side != cycles[0][1].side
            for _kind, cycle in cycles
        ):
            return None

        # One order can fill around an external exit that briefly made the account
        # flat. Accounting represents that as adjacent cycles; merge them only
        # when every entry since the durable boundary belongs to this same order.
        cycles.sort(key=lambda item: item[1].opened_at)
        entries = tuple(
            component for _kind, cycle in cycles for component in cycle.entries
        )
        exits = tuple(component for _kind, cycle in cycles for component in cycle.exits)
        open_cycles = [cycle for kind, cycle in cycles if kind == "open"]
        if len(open_cycles) > 1 or (
            open_cycles and cycles[-1][1] is not open_cycles[0]
        ):
            return None
        if open_cycles:
            current = open_cycles[0]
            return "open", OpenPosition(
                symbol=current.symbol,
                side=current.side,
                opened_at=cycles[0][1].opened_at,
                last_activity_at=cycles[-1][1].last_activity_at,
                entries=entries,
                exits=exits,
                remaining_quantity=current.remaining_quantity,
                cost_basis=current.cost_basis,
                gross_realized_pnl=sum(
                    (
                        cycle.gross_pnl if kind == "closed" else cycle.gross_realized_pnl
                        for kind, cycle in cycles
                    ),
                    Decimal(0),
                ),
                realized_fees=sum(
                    (
                        cycle.fees if kind == "closed" else cycle.realized_fees
                        for kind, cycle in cycles
                    ),
                    Decimal(0),
                ),
                carried_entry_fees=current.carried_entry_fees,
            )
        return "closed", RoundTrip(
            symbol=cycles[0][1].symbol,
            side=cycles[0][1].side,
            opened_at=cycles[0][1].opened_at,
            closed_at=cycles[-1][1].closed_at,
            entries=entries,
            exits=exits,
            gross_pnl=sum((cycle.gross_pnl for _kind, cycle in cycles), Decimal(0)),
        )

    @staticmethod
    def _unowned_entry_fill_ids(trade: TradeRecord, cycle, ledger) -> list[str]:
        """Identify entries outside the durable order and quantity boundary."""
        entries = list(cycle.entries)
        if not entries:
            return []

        def normalized_order(value) -> str | None:
            if not isinstance(value, str) or not value.strip():
                return None
            return value.strip()

        order_by_fill = {
            item.fill.activity_id: normalized_order(item.fill.order_id)
            for item in ledger.fills
        }
        broker_order = normalized_order(trade.broker_order_id)
        if broker_order:
            owned_entries = [
                component
                for component in entries
                if order_by_fill.get(component.fill_id) == broker_order
            ]
            conflicts = [
                component.fill_id
                for component in entries
                if order_by_fill.get(component.fill_id) != broker_order
            ]
        else:
            # Legacy rows can accept multiple fills only from one non-blank,
            # evidenced order. Blank IDs provide no same-order evidence.
            first_order = order_by_fill.get(entries[0].fill_id)
            if first_order is None:
                owned_entries = entries[:1]
                conflicts = [component.fill_id for component in entries[1:]]
            else:
                owned_entries = [
                    component
                    for component in entries
                    if order_by_fill.get(component.fill_id) == first_order
                ]
                conflicts = [
                    component.fill_id
                    for component in entries
                    if order_by_fill.get(component.fill_id) != first_order
                ]

        if owned_entries and trade.initial_quantity is not None:
            try:
                initial = Decimal(str(trade.initial_quantity))
                owned_quantity = sum(
                    (component.quantity for component in owned_entries), Decimal(0)
                )
                invalid_quantity = (
                    not initial.is_finite()
                    or initial < 0
                    or owned_quantity > initial + Decimal("0.0000001")
                )
            except (ArithmeticError, TypeError, ValueError):
                invalid_quantity = True
            if invalid_quantity:
                # An overfill beyond the durable intent is not owned scale-in,
                # even when every component carries the original order ID.
                return [component.fill_id for component in entries]
        return conflicts

    @staticmethod
    def _apply_round_trip(
        trade: TradeRecord,
        trip,
        publication_status: str = CLOSE_PUBLISH_PENDING,
    ) -> None:
        entry = float(trip.average_entry_price)
        quantity = float(trip.quantity)
        net_pnl = float(trip.net_pnl)
        trade.entry_price = entry
        if trade.initial_quantity is None:
            trade.initial_quantity = quantity
        trade.quantity = 0.0
        trade.exit_price = float(trip.average_exit_price)
        trade.realized_pnl = net_pnl
        trade.fees = float(trip.fees)
        trade.pnl_pct = (
            round(net_pnl / (entry * quantity) * 100, 4) if entry and quantity else 0.0
        )
        initial_risk = abs(entry - trade.stop_loss) * quantity
        trade.r_multiple = round(net_pnl / initial_risk, 4) if initial_risk > 0 else 0.0
        trade.opened_at = _naive_utc(trip.opened_at)
        trade.closed_at = _naive_utc(trip.closed_at)
        trade.last_fill_id = trip.exits[-1].fill_id
        trade.close_reason = trade.close_reason or "broker_exit"
        trade.status = "closed"
        trade.reconciliation_status = publication_status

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
        check_time = datetime.now(UTC)
        exit_requested = False
        protection_upgraded = []
        protection_checked = []
        protected_reconcile = {
            "accounting_unavailable",
            "broker_data_unavailable",
            "protection_restore_failed",
            "protection_restore_unsupported",
            "protection_or_levels_failed",
            "protection_session_unavailable",
            "protection_quote_unavailable",
            "protection_exit_failed",
            "protection_unresolved",
            "execution_price_limit_exceeded",
            "fill_risk_limit_exceeded",
            "open_ledger_but_no_broker_position",
            "entry_close_pending",
            "eod_flat_pending",
            # Pre-fence rows remain software-protected. The adapter permits only
            # an empty-fence legacy exit and still requires exact broker evidence.
            "entry_fence_mismatch",
        }
        async with async_session() as session:
            result = await session.execute(
                select(TradeRecord).where(TradeRecord.status.in_(("open", "reconcile")))
            )
            monitored_trades = result.scalars().all()
            from src.models.schemas import MarketType

            external_candidates = [
                row
                for row in monitored_trades
                if not (
                    row.status == "reconcile"
                    and (row.reconciliation_status or "") not in protected_reconcile
                    and not (row.reconciliation_status or "").startswith(
                        ("protection_cleanup_", "entry_cleanup_")
                    )
                )
                and levels_are_sane(
                    row.direction, row.entry_price, row.stop_loss, row.target_price
                )
            ]
            markets = list({MarketType(row.market) for row in external_candidates})

            async def read_session(market):
                adapter = self.registry.get(market)
                if isinstance(adapter, AlpacaAdapter):
                    return await adapter.trading_session(require_known=True)
                return MarketSession.REGULAR

            session_results = await asyncio.gather(
                *(read_session(market) for market in markets),
                return_exceptions=True,
            )
            session_snapshots = dict(zip(markets, session_results, strict=True))
            external_candidates = [
                row
                for row in external_candidates
                if not isinstance(session_snapshots.get(MarketType(row.market)), BaseException)
                and session_snapshots.get(MarketType(row.market)) is not MarketSession.CLOSED
            ]
            open_markets = {MarketType(row.market) for row in external_candidates}
            liquidation_markets = {
                market
                for market in open_markets
                if isinstance(self.registry.get(market), AlpacaAdapter)
                and session_snapshots.get(market) is MarketSession.REGULAR
                and self.registry.get(market).intraday_liquidation_due(check_time)
            }
            position_snapshots, quote_bundle = await asyncio.gather(
                self._position_snapshots(open_markets),
                self._quote_snapshots(external_candidates),
            )
            quote_snapshots, quote_errors = quote_bundle

            for trade in monitored_trades:
                from src.models.schemas import MarketType

                reconciliation = trade.reconciliation_status or ""
                if (
                    trade.status == "reconcile"
                    and reconciliation not in protected_reconcile
                    and not reconciliation.startswith(
                        ("protection_cleanup_", "entry_cleanup_")
                    )
                ):
                    continue
                if not levels_are_sane(
                    trade.direction, trade.entry_price, trade.stop_loss, trade.target_price
                ):
                    trade.status = "reconcile"
                    trade.reconciliation_status = "invalid_stored_levels"
                    trade.protection_failed_at = trade.protection_failed_at or datetime.now(
                        UTC
                    ).replace(tzinfo=None)
                    logger.error("levels_reconcile_required", symbol=trade.symbol)
                    continue

                market = MarketType(trade.market)
                adapter = self.registry.get(market)
                trading_session = session_snapshots.get(market, MarketSession.REGULAR)
                entry_failure = reconciliation.startswith(
                    ("entry_risk", "entry_cleanup", "execution_", "fill_risk")
                )
                eod_eligible = not entry_failure and trade.close_reason in (None, "", "eod_flat")
                eod_flat = eod_eligible and (
                    market in liquidation_markets
                    or (
                        isinstance(adapter, AlpacaAdapter)
                        and trading_session is MarketSession.REGULAR
                        and trade.close_reason == "eod_flat"
                    )
                )
                if isinstance(trading_session, BaseException):
                    exc = trading_session
                    if trade.protection != "broker_stop":
                        if not (trade.reconciliation_status or "").startswith(
                            ("entry_risk", "entry_cleanup", "execution_", "fill_risk")
                        ):
                            trade.reconciliation_status = "protection_session_unavailable"
                        trade.protection_failed_at = (
                            trade.protection_failed_at
                            or datetime.now(UTC).replace(tzinfo=None)
                        )
                    logger.warning(
                        "monitor_session_failed", symbol=trade.symbol, error=str(exc)
                    )
                    continue
                if isinstance(adapter, AlpacaAdapter):
                    if (
                        trading_session is not MarketSession.REGULAR
                        and trade.protection == "broker_stop"
                    ):
                        # Alpaca day stops are software-only outside regular hours,
                        # including for positions originally entered in regular hours.
                        trade.protection = "software"
                    if trading_session is MarketSession.CLOSED:
                        continue

                # Accounting degradation is not proof that a position vanished.
                # Require current broker ownership/direction before any exit request.
                try:
                    positions = self._snapshot_value(
                        position_snapshots, MarketType(trade.market)
                    )
                except Exception as exc:  # noqa: BLE001
                    trade.reconciliation_status = "broker_data_unavailable"
                    trade.protection_failed_at = trade.protection_failed_at or datetime.now(
                        UTC
                    ).replace(tzinfo=None)
                    logger.warning("monitor_positions_failed", symbol=trade.symbol, error=str(exc))
                    continue
                position = next(
                    (p for p in positions if p.symbol.upper() == trade.symbol.upper()), None
                )
                if position is None:
                    continue
                same_symbol = [
                    row
                    for row in monitored_trades
                    if row.symbol.upper() == trade.symbol.upper()
                ]
                if len(same_symbol) != 1:
                    trade.status = "reconcile"
                    trade.reconciliation_status = "ambiguous_trade_ownership"
                    trade.protection_failed_at = trade.protection_failed_at or datetime.now(
                        UTC
                    ).replace(tzinfo=None)
                    logger.error("monitor_trade_ownership_ambiguous", symbol=trade.symbol)
                    continue
                if (
                    position.direction.value != trade.direction
                    or abs(position.quantity - trade.quantity) > 1e-7
                ):
                    trade.status = "reconcile"
                    trade.reconciliation_status = "broker_position_ownership_mismatch"
                    trade.protection_failed_at = trade.protection_failed_at or datetime.now(
                        UTC
                    ).replace(tzinfo=None)
                    logger.error("monitor_position_ownership_mismatch", symbol=trade.symbol)
                    continue

                if eod_flat and trade.close_reason != "eod_flat":
                    # Persist the scheduled liquidation before any broker request.
                    # If this pass or the process fails, the next regular session
                    # resumes eod_flat immediately instead of waiting another day.
                    trade.close_reason = "eod_flat"
                    trade.reconciliation_status = "eod_flat_pending"
                    await session.commit()

                if trading_session is MarketSession.REGULAR and trade.protection == "software":
                    # Upgrade software-only entries when native protection becomes
                    # available; failure never disables the software checks below.
                    restore = getattr(adapter, "restore_protective_stop", None)
                    restored = False
                    if restore is not None:
                        try:
                            if isinstance(adapter, AlpacaAdapter):
                                restored = await restore(
                                    trade.symbol,
                                    position.direction,
                                    float(position.quantity),
                                    trade.stop_loss,
                                    expected_entry_order_id=trade.broker_order_id or "",
                                    session_factory=async_session,
                                )
                            else:
                                restored = await restore(
                                    trade.symbol,
                                    position.direction,
                                    float(position.quantity),
                                    trade.stop_loss,
                                )
                        except Exception as exc:  # noqa: BLE001
                            logger.warning(
                                "monitor_protection_upgrade_failed",
                                symbol=trade.symbol,
                                error=str(exc),
                            )
                    if restored:
                        trade.protection = "broker_stop"
                        trade.reconciliation_status = (
                            "eod_flat_pending" if eod_flat else "native_stop_active"
                        )
                        if not eod_flat:
                            trade.protection_failed_at = None
                            protection_upgraded.append(trade.trace_id)
                    else:
                        trade.protection_failed_at = trade.protection_failed_at or datetime.now(
                            UTC
                        ).replace(tzinfo=None)

                try:
                    market = MarketType(trade.market)
                    market_error = quote_errors.get(market)
                    if isinstance(market_error, BaseException):
                        raise market_error
                    if isinstance(market_error, dict) and trade.symbol.upper() in market_error:
                        raise market_error[trade.symbol.upper()]
                    quote = quote_snapshots.get(market, {}).get(trade.symbol.upper())
                    if quote is None:
                        raise RuntimeError("No usable authoritative quote in this protection pass")
                except Exception as exc:  # noqa: BLE001
                    # Scheduled liquidation is mandatory even while a native stop
                    # is active. A quote outage must therefore remain an incident
                    # instead of silently carrying the position beyond the cutoff.
                    if trade.protection != "broker_stop" or eod_flat:
                        if not (trade.reconciliation_status or "").startswith(
                            ("entry_risk", "entry_cleanup", "execution_", "fill_risk")
                        ):
                            trade.reconciliation_status = "protection_quote_unavailable"
                        trade.protection_failed_at = (
                            trade.protection_failed_at or datetime.now(UTC).replace(tzinfo=None)
                        )
                    logger.warning("monitor_quote_failed", symbol=trade.symbol, error=str(exc))
                    continue
                try:
                    current = executable_quote_price(quote, trade.direction)
                except (TypeError, ValueError) as exc:
                    if trade.protection != "broker_stop" or eod_flat:
                        if not (trade.reconciliation_status or "").startswith(
                            ("entry_risk", "entry_cleanup", "execution_", "fill_risk")
                        ):
                            trade.reconciliation_status = "protection_quote_unavailable"
                        trade.protection_failed_at = (
                            trade.protection_failed_at or datetime.now(UTC).replace(tzinfo=None)
                        )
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
                reason = (
                    "eod_flat"
                    if eod_flat
                    else decide_exit(
                        trade.direction,
                        trade.entry_price,
                        trade.stop_loss,
                        trade.target_price,
                        current,
                        peak,
                        trade.opened_at,
                        check_time.replace(tzinfo=None),
                        settings.target_min_hold_seconds,
                    )
                )

                if reason:
                    if eod_flat:
                        logger.info("intraday_liquidation_requested", symbol=trade.symbol)
                    try:
                        if isinstance(adapter, AlpacaAdapter):
                            if not trade.exit_client_order_id:
                                trade.exit_attempt = max(0, int(trade.exit_attempt or 0)) + 1
                                trade.exit_client_order_id = (
                                    "aitm-"
                                    + hashlib.sha256(
                                        f"{trade.trace_id}:{trade.exit_attempt}".encode()
                                    ).hexdigest()[:32]
                                )
                                # The exact close generation must survive a crash
                                # before any broker request can be attempted.
                                await session.commit()
                            close_result = await adapter.close_position(
                                trade.symbol,
                                expected_direction=TradeDirection(trade.direction),
                                expected_quantity=float(position.quantity),
                                expected_entry_order_id=trade.broker_order_id or "",
                                expected_entry_opened_at=trade.opened_at,
                                client_order_id=trade.exit_client_order_id,
                                # Only an actually empty durable fence is eligible;
                                # a newer ACTIVE generation still rejects this trade.
                                allow_legacy_empty=True,
                                session_factory=async_session,
                            )
                        else:
                            close_result = await adapter.close_position(trade.symbol)
                    except Exception as exc:  # noqa: BLE001
                        trade.protection_failed_at = trade.protection_failed_at or datetime.now(
                            UTC
                        ).replace(tzinfo=None)
                        logger.error(
                            "monitor_exit_request_failed",
                            symbol=trade.symbol,
                            reason=reason,
                            error=str(exc),
                        )
                        continue
                    close_status = getattr(close_result, "status", "")
                    if close_status in {"failed", "rejected", "canceled", "expired"}:
                        if close_status in {"rejected", "canceled", "expired"}:
                            # This exact generation is terminal. The next pass may
                            # use a new client ID; ambiguous failures retain theirs.
                            trade.exit_client_order_id = None
                        if getattr(close_result, "filled_qty", None):
                            exit_requested = True
                        if not (trade.reconciliation_status or "").startswith(
                            ("entry_risk", "entry_cleanup", "execution_", "fill_risk")
                        ):
                            trade.reconciliation_status = "protection_exit_failed"
                        trade.protection_failed_at = (
                            trade.protection_failed_at or datetime.now(UTC).replace(tzinfo=None)
                        )
                        logger.error(
                            "monitor_exit_request_rejected",
                            symbol=trade.symbol,
                            reason=reason,
                            status=close_status,
                        )
                        continue
                    trade.close_reason = reason
                    trade.reconciliation_status = f"exit_requested:{reason}"
                    exit_requested = True
                    if close_status not in {"filled", "closed"}:
                        logger.warning(
                            "profit_close_pending",
                            symbol=trade.symbol,
                            reason=reason,
                            status=close_status or "unknown",
                        )
                    # No quote-based PnL is written here. The following broker
                    # ledger pass records actual partial or complete fills.
                    continue

                if trade.protection == "software" and not (
                    trade.reconciliation_status or ""
                ).startswith(("entry_risk", "entry_cleanup", "execution_", "fill_risk")):
                    # A fresh executable quote and completed no-exit evaluation prove
                    # the software protection path is operational again.
                    trade.protection_failed_at = None
                    protection_checked.append(trade.trace_id)

                try:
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
                            "reconciliation_status": trade.reconciliation_status,
                            "protection": trade.protection,
                        },
                        memo=f"Monitoring: {trade.symbol} @ {current:.4f}, PnL={pnl_pct:.2f}%",
                    )
                except Exception as exc:  # noqa: BLE001
                    # Informational publication for one symbol must not suppress
                    # another position's protective checks during a Redis outage.
                    logger.error(
                        "monitor_position_update_failed",
                        symbol=trade.symbol,
                        error=str(exc),
                    )
                    continue

            await session.commit()

        for trace_id in dict.fromkeys(protection_upgraded + protection_checked):
            await resolve_incident(f"protection:{trace_id}", session_factory=async_session)
        await self._escalate_protection_failures()
        if exit_requested:
            closed += await self.reconcile_open_trades()
        return closed

    async def _escalate_protection_failures(self) -> None:
        cutoff = datetime.now(UTC).replace(tzinfo=None) - timedelta(
            seconds=settings.protection_incident_grace_seconds
        )
        async with async_session() as session:
            rows = await session.execute(
                select(TradeRecord).where(
                    TradeRecord.status.in_(("open", "reconcile")),
                    TradeRecord.protection_failed_at.is_not(None),
                    TradeRecord.protection_failed_at <= cutoff,
                )
            )
            incidents = [
                (
                    f"protection:{trade.trace_id}",
                    trade.symbol,
                    trade.market,
                    trade.reconciliation_status or "protection_unavailable",
                )
                for trade in rows.scalars().all()
            ]
        for key, symbol, market, detail in incidents:
            await record_incident(
                key, symbol, market, "protection", detail, session_factory=async_session
            )
            logger.error("protection_incident_open", symbol=symbol, detail=detail)
