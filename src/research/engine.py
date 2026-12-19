"""Offline event-driven portfolio replay with quote-only execution."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any

from .data import MarketData
from .metrics import BenchmarkResult, Summary, summarize, summarize_benchmark
from .models import (
    Bar,
    ClosedTrade,
    CorporateAction,
    DailyEquity,
    Direction,
    EntrySignal,
    Fill,
    FillSide,
    LookaheadError,
    MissingDataError,
    PositionView,
    Quote,
    ReplayConfig,
    ResearchDataError,
    mark_price,
)
from .strategies import ReplayStrategy, StrategyContext


@dataclass(slots=True)
class _Position:
    symbol: str
    direction: Direction
    quantity: Decimal
    entry_quantity: Decimal
    entry_notional: Decimal
    entry_fees: Decimal
    opened_at: datetime
    stop: Decimal | None
    target: Decimal | None
    peak_price: Decimal
    exit_at_session_close: bool
    exit_notional: Decimal = Decimal(0)
    exit_fees: Decimal = Decimal(0)
    dividends: Decimal = Decimal(0)
    exit_reason: str = ""

    @property
    def entry_price(self) -> Decimal:
        return self.entry_notional / self.entry_quantity

    def view(self) -> PositionView:
        return PositionView(
            symbol=self.symbol,
            direction=self.direction,
            quantity=self.quantity,
            entry_price=self.entry_price,
            stop=self.stop,
            target=self.target,
            opened_at=self.opened_at,
            peak_price=self.peak_price,
        )


@dataclass(slots=True)
class _Pending:
    order_id: str
    symbol: str
    side: FillSide
    remaining: Decimal
    signal_at: datetime
    not_before: datetime
    expires_at: datetime | None
    reason: str
    stop: Decimal | None = None
    target: Decimal | None = None
    exit_at_session_close: bool = False
    # Non-null identifies an entry and preserves its direction; null is an exit.
    direction: Direction | None = None


@dataclass(frozen=True, slots=True)
class ReplayResult:
    dataset_id: str
    strategy_name: str
    strategy_version: str
    config: ReplayConfig
    fills: tuple[Fill, ...]
    closed_trades: tuple[ClosedTrade, ...]
    daily_equity: tuple[DailyEquity, ...]
    open_positions: tuple[PositionView, ...]
    benchmarks: tuple[BenchmarkResult, ...]
    summary: Summary
    issues: tuple[str, ...]
    data_errors: tuple[str, ...]


def _close_quote_problem(
    quote: Quote | None,
    close_at: datetime,
    max_quote_age_seconds: int,
) -> str | None:
    """Return why a quote cannot represent liquidation or marking at the close."""
    if quote is None:
        return "missing same-session quote"
    if quote.timestamp > close_at:
        return f"future/post-close quote at {quote.timestamp.isoformat()}"
    age = close_at - quote.timestamp
    if age > timedelta(seconds=max_quote_age_seconds):
        return (
            f"stale quote at {quote.timestamp.isoformat()} "
            f"(age {age} exceeds {max_quote_age_seconds}s maximum)"
        )
    return None


class _Replay:
    def __init__(self, data: MarketData, strategy: ReplayStrategy, config: ReplayConfig) -> None:
        self.data = data
        self.strategy = strategy
        self.config = config
        self.cash = config.initial_cash
        self.positions: dict[str, _Position] = {}
        self.pending: dict[str, _Pending] = {}
        self.fills: list[Fill] = []
        self.trades: list[ClosedTrade] = []
        self.daily: list[DailyEquity] = []
        self.last_quotes: dict[tuple[str, date], Quote] = {}
        self.issues: list[str] = []
        self.data_errors: list[str] = []
        self.clock = config.start
        self._fill_sequence = 0
        self._order_sequence = 0
        self._trade_sequence = 0

    def _id(self, prefix: str, sequence: int) -> str:
        return f"{prefix}{sequence:06d}"

    def _execution_price(self, side: FillSide, quote: Quote) -> Decimal:
        slip = self.config.slippage_bps / Decimal(10000)
        if side is FillSide.BUY:
            return quote.ask * (Decimal(1) + slip)
        return quote.bid * (Decimal(1) - slip)

    def _new_fill(
        self,
        pending: _Pending,
        quote: Quote,
        quantity: Decimal,
        price: Decimal,
    ) -> Fill:
        if quote.timestamp > self.config.as_of or quote.timestamp > self.config.end:
            raise LookaheadError("future-dated execution is forbidden")
        if quote.timestamp <= pending.signal_at:
            raise LookaheadError("a fill must occur after its signal timestamp")
        self._fill_sequence += 1
        fill = Fill(
            fill_id=self._id("F", self._fill_sequence),
            symbol=pending.symbol,
            side=pending.side,
            quantity=quantity,
            price=price,
            fee=self.config.fee_per_fill,
            timestamp=quote.timestamp,
            signal_at=pending.signal_at,
            quote_bid=quote.bid,
            quote_ask=quote.ask,
            reason=pending.reason,
        )
        self.fills.append(fill)
        return fill

    def _close_trade_if_done(self, position: _Position, timestamp: datetime) -> None:
        if position.quantity != 0:
            return
        if position.exit_notional <= 0 or position.entry_quantity <= 0:
            raise ResearchDataError("cannot close a trade without actual entry and exit fills")
        self._trade_sequence += 1
        gross = (
            position.exit_notional - position.entry_notional
            if position.direction is Direction.LONG
            else position.entry_notional - position.exit_notional
        )
        fees = position.entry_fees + position.exit_fees
        net = gross - fees + position.dividends
        self.trades.append(
            ClosedTrade(
                trade_id=self._id("T", self._trade_sequence),
                symbol=position.symbol,
                direction=position.direction,
                quantity=position.entry_quantity,
                entry_price=position.entry_price,
                exit_price=position.exit_notional / position.entry_quantity,
                opened_at=position.opened_at,
                closed_at=timestamp,
                gross_pnl=gross,
                fees=fees,
                dividends=position.dividends,
                net_pnl=net,
                exit_reason=position.exit_reason,
            )
        )
        del self.positions[position.symbol]

    def _execute_pending(
        self,
        pending: _Pending,
        quote: Quote,
        *,
        scheduled_close: bool = False,
    ) -> None:
        if quote.symbol != pending.symbol:
            return
        if not scheduled_close and (
            quote.timestamp <= pending.signal_at or quote.timestamp < pending.not_before
        ):
            return
        if pending.expires_at is not None and quote.timestamp > pending.expires_at:
            return
        is_entry = pending.direction is not None
        if is_entry and not self.data.is_universe_member(pending.symbol, quote.timestamp):
            self.issues.append(
                f"{pending.order_id}: inactive universe membership at {quote.timestamp}"
            )
            return

        price = self._execution_price(pending.side, quote)
        fee = self.config.fee_per_fill
        if is_entry:
            direction = pending.direction
            if direction is Direction.LONG:
                if pending.stop is not None and pending.stop >= price:
                    raise ResearchDataError("long stop must be below every actual entry fill")
                if pending.target is not None and pending.target <= price:
                    raise ResearchDataError("long target must be above every actual entry fill")
            else:
                if pending.stop is not None and pending.stop <= price:
                    raise ResearchDataError("short stop must be above every actual entry fill")
                if pending.target is not None and pending.target >= price:
                    raise ResearchDataError("short target must be below every actual entry fill")
            # Short proceeds remain reserved together with equal collateral. This
            # prevents recycling sale proceeds into leveraged offline exposure.
            short_reserve = sum(
                2 * position.entry_price * position.quantity
                for position in self.positions.values()
                if position.direction is Direction.SHORT
            )
            available_cash = self.cash - short_reserve
            cash_capacity = (
                (available_cash - fee) / price if available_cash > fee else Decimal(0)
            )
            quoted_size = quote.ask_size if pending.side is FillSide.BUY else quote.bid_size
            quantity = min(pending.remaining, quoted_size, cash_capacity)
        else:
            position = self.positions.get(pending.symbol)
            if position is None:
                self.pending.pop(pending.order_id, None)
                return
            quoted_size = quote.bid_size if pending.side is FillSide.SELL else quote.ask_size
            quantity = min(pending.remaining, position.quantity, quoted_size)
        if quantity <= 0 or price <= 0:
            return

        self._new_fill(pending, quote, quantity, price)
        if is_entry:
            direction = pending.direction
            if direction is Direction.LONG:
                self.cash -= quantity * price + fee
            else:
                self.cash += quantity * price - fee
            position = self.positions.get(pending.symbol)
            if position is None:
                position = _Position(
                    symbol=pending.symbol,
                    direction=direction,
                    quantity=Decimal(0),
                    entry_quantity=Decimal(0),
                    entry_notional=Decimal(0),
                    entry_fees=Decimal(0),
                    opened_at=quote.timestamp,
                    stop=pending.stop,
                    target=pending.target,
                    peak_price=(quote.bid if direction is Direction.LONG else quote.ask),
                    exit_at_session_close=pending.exit_at_session_close,
                )
                self.positions[pending.symbol] = position
            position.quantity += quantity
            position.entry_quantity += quantity
            position.entry_notional += quantity * price
            position.entry_fees += fee
            if direction is Direction.LONG:
                position.peak_price = max(position.peak_price, quote.bid)
            else:
                position.peak_price = min(position.peak_price, quote.ask)
        else:
            position = self.positions[pending.symbol]
            if position.direction is Direction.LONG:
                self.cash += quantity * price - fee
            else:
                self.cash -= quantity * price + fee
            position.quantity -= quantity
            position.exit_notional += quantity * price
            position.exit_fees += fee
            position.exit_reason = pending.reason
            self._close_trade_if_done(position, quote.timestamp)

        pending.remaining -= quantity
        if pending.remaining == 0:
            self.pending.pop(pending.order_id, None)

    def _expire_stale_entries(self, timestamp: datetime) -> None:
        for order_id, order in list(self.pending.items()):
            if (
                order.direction is not None
                and order.expires_at is not None
                and order.expires_at < timestamp
            ):
                self.issues.append(f"expired unfilled entry {order_id} without a fabricated fill")
                del self.pending[order_id]

    def _entry(self, signal: EntrySignal) -> None:
        if signal.signal_at != self.clock:
            raise LookaheadError("entry signals must be created at the current event timestamp")
        self._expire_stale_entries(self.clock)
        if signal.symbol in self.positions or any(
            order.symbol == signal.symbol for order in self.pending.values()
        ):
            self.issues.append(f"ignored duplicate entry for {signal.symbol} at {self.clock}")
            return
        session = self.data.session_for(signal.symbol, self.clock)
        if session is None:
            raise MissingDataError(f"no regular session for entry signal {signal.symbol}")
        if signal.expires_at > session.close_at:
            raise ResearchDataError("entry intents cannot remain valid beyond their signal session")
        if not self.data.is_universe_member(signal.symbol, self.clock):
            self.issues.append(f"ignored {signal.symbol}: outside point-in-time universe")
            return
        self._order_sequence += 1
        order_id = self._id("E", self._order_sequence)
        self.pending[order_id] = _Pending(
            order_id=order_id,
            symbol=signal.symbol,
            side=(FillSide.BUY if signal.direction is Direction.LONG else FillSide.SELL),
            remaining=signal.quantity,
            signal_at=signal.signal_at,
            not_before=signal.not_before,
            expires_at=signal.expires_at,
            reason=signal.reason,
            stop=signal.stop,
            target=signal.target,
            exit_at_session_close=signal.exit_at_session_close,
            direction=signal.direction,
        )

    def _exit(self, signal: Any) -> None:
        if signal.signal_at != self.clock or signal.symbol not in self.positions:
            raise LookaheadError("exit signal timestamp or symbol is invalid")
        if any(
            order.symbol == signal.symbol and order.direction is None
            for order in self.pending.values()
        ):
            return
        for order_id, order in list(self.pending.items()):
            if order.symbol == signal.symbol and order.direction is not None:
                del self.pending[order_id]
                self.issues.append(f"cancelled remaining entry {order_id} after exit signal")
        position = self.positions[signal.symbol]
        position.exit_at_session_close = False
        self._order_sequence += 1
        order_id = self._id("X", self._order_sequence)
        self.pending[order_id] = _Pending(
            order_id=order_id,
            symbol=signal.symbol,
            side=(
                FillSide.SELL
                if position.direction is Direction.LONG
                else FillSide.BUY
            ),
            remaining=position.quantity,
            signal_at=signal.signal_at,
            not_before=signal.signal_at,
            expires_at=signal.expires_at,
            reason=signal.reason,
        )

    def _on_bar(self, bar: Bar) -> None:
        session = self.data.session_for(bar.symbol, bar.end)
        if session is None:
            return
        context = StrategyContext(self.data, self.clock)
        signal = self.strategy.on_bar(bar, context)
        if signal is not None:
            self._entry(signal)

    def _on_quote(self, quote: Quote) -> None:
        session = self.data.session_for(quote.symbol, quote.timestamp)
        if session is None:
            return
        self.last_quotes[(quote.symbol, session.session_date)] = quote
        self._expire_stale_entries(quote.timestamp)
        for order in sorted(self.pending.values(), key=lambda item: item.order_id):
            if order.symbol == quote.symbol:
                self._execute_pending(order, quote)
        position = self.positions.get(quote.symbol)
        if position is None:
            return
        if position.direction is Direction.LONG:
            position.peak_price = max(position.peak_price, quote.bid)
        else:
            position.peak_price = min(position.peak_price, quote.ask)
        has_exit = any(
            order.symbol == quote.symbol and order.direction is None
            for order in self.pending.values()
        )
        if has_exit:
            return
        context = StrategyContext(self.data, self.clock)
        signal = self.strategy.on_quote(quote, position.view(), context)
        if signal is not None:
            self._exit(signal)

    def _corporate_action(self, action: CorporateAction) -> None:
        position = self.positions.get(action.symbol)
        if position is None or action.known_at > action.effective_at:
            return
        if action.kind == "CASH_DIVIDEND":
            amount = position.quantity * action.value
            if position.direction is Direction.LONG:
                self.cash += amount
                position.dividends += amount
            else:
                self.cash -= amount
                position.dividends -= amount
            return
        position.quantity *= action.value
        position.entry_quantity *= action.value
        if position.stop is not None:
            position.stop /= action.value
        if position.target is not None:
            position.target /= action.value
        position.peak_price /= action.value
        for order in self.pending.values():
            if order.symbol == action.symbol and order.direction is None:
                order.remaining *= action.value

    def _regular_close(self, session_date: date, close_at: datetime) -> None:
        for symbol, position in sorted(self.positions.items()):
            session = self.data.session_on(symbol, session_date)
            if (
                not position.exit_at_session_close
                or session is None
                or session.close_at != close_at
                or session.known_at > self.clock
            ):
                continue
            quote = self.last_quotes.get((symbol, session_date))
            quote_problem = _close_quote_problem(
                quote, close_at, self.config.max_quote_age_seconds
            )
            if quote_problem is not None or (
                quote is not None and quote.timestamp <= position.opened_at
            ):
                detail = quote_problem or "quote is not later than the entry fill"
                self.data_errors.append(
                    f"{symbol} {session_date}: no eligible post-entry bid/ask for "
                    f"scheduled regular-close exit ({detail})"
                )
                continue
            assert quote is not None
            self._order_sequence += 1
            order_id = self._id("C", self._order_sequence)
            pending = _Pending(
                order_id=order_id,
                symbol=symbol,
                side=(
                    FillSide.SELL
                    if position.direction is Direction.LONG
                    else FillSide.BUY
                ),
                remaining=position.quantity,
                signal_at=position.opened_at,
                not_before=position.opened_at,
                expires_at=close_at,
                reason="regular_session_close",
            )
            self._execute_pending(pending, quote, scheduled_close=True)
            if pending.remaining > 0:
                self.data_errors.append(
                    f"{symbol} {session_date}: insufficient executable-side quoted size for regular-close exit"
                )

        for order_id, order in list(self.pending.items()):
            if (
                order.direction is not None
                and order.expires_at is not None
                and order.expires_at <= close_at
            ):
                self.issues.append(f"expired unfilled entry {order_id} without a fabricated fill")
                del self.pending[order_id]

        marked: list[str] = []
        missing: list[str] = []
        mark_problems: list[str] = []
        equity = self.cash
        for symbol, position in sorted(self.positions.items()):
            quote = self.last_quotes.get((symbol, session_date))
            quote_problem = _close_quote_problem(
                quote, close_at, self.config.max_quote_age_seconds
            )
            if quote_problem is not None:
                missing.append(symbol)
                mark_problems.append(f"{symbol} ({quote_problem})")
                continue
            assert quote is not None
            marked.append(symbol)
            market_value = position.quantity * mark_price(position.direction, quote)
            equity += (
                market_value if position.direction is Direction.LONG else -market_value
            )
        if missing:
            self.data_errors.append(
                f"{session_date}: missing or stale same-session marks: "
                f"{', '.join(mark_problems)}"
            )
        self.daily.append(
            DailyEquity(
                session_date=session_date,
                timestamp=close_at,
                cash=self.cash,
                equity=None if missing else equity,
                marked_symbols=tuple(marked),
                missing_symbols=tuple(missing),
            )
        )

    def run(self) -> ReplayResult:
        cutoff = min(self.config.end, self.config.as_of)
        events: list[tuple[datetime, int, int, str, Any]] = []
        sequence = 0

        def add(timestamp: datetime, priority: int, kind: str, payload: Any) -> None:
            nonlocal sequence
            if self.config.start <= timestamp <= cutoff:
                events.append((timestamp, priority, sequence, kind, payload))
                sequence += 1

        for action in self.data.corporate_actions:
            add(action.effective_at, 0, "action", action)
        for bar in self.data.bars:
            add(bar.end, 1, "bar", bar)
        for quote in self.data.quotes:
            add(quote.timestamp, 2, "quote", quote)
        closes = {
            (session.session_date, session.close_at)
            for session in self.data.sessions
            if self.config.start <= session.close_at <= cutoff
        }
        for session_date, close_at in sorted(closes):
            add(close_at, 3, "close", (session_date, close_at))

        for timestamp, _, _, kind, payload in sorted(events, key=lambda item: item[:4]):
            self.clock = timestamp
            if kind == "action":
                self._corporate_action(payload)
            elif kind == "bar":
                self._on_bar(payload)
            elif kind == "quote":
                self._on_quote(payload)
            else:
                self._regular_close(*payload)

        data_errors = tuple(self.data_errors)
        daily = tuple(self.daily)
        summary = summarize(
            self.config,
            daily,
            tuple(self.trades),
            data_errors,
            fills=tuple(self.fills),
            terminal_cash=self.cash,
            terminal_open_positions=bool(self.positions),
        )
        benchmarks = _build_benchmarks(self.data, self.config, daily)
        return ReplayResult(
            dataset_id=self.data.manifest.dataset_id,
            strategy_name=self.strategy.name,
            strategy_version=self.strategy.version,
            config=self.config,
            fills=tuple(self.fills),
            closed_trades=tuple(self.trades),
            daily_equity=daily,
            open_positions=tuple(
                self.positions[symbol].view() for symbol in sorted(self.positions)
            ),
            benchmarks=benchmarks,
            summary=summary,
            issues=tuple(self.issues),
            data_errors=data_errors,
        )


def _build_benchmarks(
    data: MarketData,
    config: ReplayConfig,
    strategy_daily: tuple[DailyEquity, ...],
) -> tuple[BenchmarkResult, ...]:
    if config.benchmark == "NONE":
        return ()
    if config.benchmark == "CASH":
        daily = tuple(
            DailyEquity(
                session_date=point.session_date,
                timestamp=point.timestamp,
                cash=config.initial_cash,
                equity=config.initial_cash,
                marked_symbols=(),
                missing_symbols=(),
            )
            for point in strategy_daily
        )
        return (summarize_benchmark("CASH", daily, config.initial_cash),)

    cash = config.initial_cash
    shares = Decimal(0)
    fee = config.fee_per_fill
    slip = config.slippage_bps / Decimal(10000)
    cutoff = min(config.end, config.as_of)
    allocation_complete = False
    last_quotes: dict[date, Quote] = {}
    daily_points: list[DailyEquity] = []
    terminal_mark: DailyEquity | None = None
    events: list[tuple[datetime, int, int, str, Any]] = []
    sequence = 0

    def add(timestamp: datetime, priority: int, kind: str, payload: Any) -> None:
        nonlocal sequence
        events.append((timestamp, priority, sequence, kind, payload))
        sequence += 1

    for action in data.corporate_actions:
        if (
            action.symbol == "SPY"
            and action.known_at <= action.effective_at
            and config.start <= action.effective_at <= cutoff
        ):
            add(action.effective_at, 0, "action", action)
    for quote in data.quotes:
        if quote.symbol == "SPY" and config.start <= quote.timestamp <= cutoff:
            add(quote.timestamp, 2, "quote", quote)
    for point in strategy_daily:
        add(point.timestamp, 3, "daily", point)
    if not strategy_daily or cutoff > strategy_daily[-1].timestamp:
        add(cutoff, 4, "terminal", None)

    def marked_point(timestamp: datetime, session_date: date) -> DailyEquity:
        session = data.session_for("SPY", timestamp)
        last_quote = last_quotes.get(session.session_date) if session is not None else None
        if (
            _close_quote_problem(last_quote, timestamp, config.max_quote_age_seconds)
            is not None
        ):
            last_quote = None
        if shares > 0 and last_quote is None:
            equity = None
            missing = ("SPY",)
            marked = ()
        else:
            equity = cash + (shares * last_quote.bid if last_quote is not None else Decimal(0))
            missing = ()
            marked = ("SPY",) if last_quote is not None else ()
        return DailyEquity(
            session_date=session_date,
            timestamp=timestamp,
            cash=cash,
            equity=equity,
            marked_symbols=marked,
            missing_symbols=missing,
        )

    for timestamp, _, _, kind, payload in sorted(events, key=lambda item: item[:4]):
        if kind == "action":
            if payload.kind == "SPLIT":
                shares *= payload.value
            elif payload.kind == "CASH_DIVIDEND":
                cash += shares * payload.value
            continue
        if kind == "quote":
            quote = payload
            session = data.session_for("SPY", timestamp)
            if session is None:
                continue
            last_quotes[session.session_date] = quote
            if not allocation_complete:
                price = quote.ask * (Decimal(1) + slip)
                capacity = (cash - fee) / price if cash > fee else Decimal(0)
                if capacity <= 0:
                    allocation_complete = True
                    continue
                quantity = min(capacity, quote.ask_size)
                if quantity > 0:
                    cash -= quantity * price + fee
                    shares += quantity
                    if quantity == capacity or cash <= fee:
                        allocation_complete = True
            continue
        if kind == "daily":
            daily_points.append(marked_point(timestamp, payload.session_date))
            continue
        session = data.session_for("SPY", timestamp)
        terminal_mark = marked_point(
            timestamp, session.session_date if session is not None else timestamp.date()
        )

    return (
        summarize_benchmark(
            "SPY",
            tuple(daily_points),
            config.initial_cash,
            terminal_mark=terminal_mark,
        ),
    )


def replay(data: MarketData, strategy: ReplayStrategy, config: ReplayConfig) -> ReplayResult:
    """Run a deterministic replay; this function has no live side effects."""
    return _Replay(data, strategy, config).run()


__all__ = ["ReplayResult", "replay"]
