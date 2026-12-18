"""Frozen strategy interfaces with point-in-time visibility."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, time
from decimal import Decimal
from typing import Protocol
from zoneinfo import ZoneInfo

from .data import MarketData, PointInTimeMarketData
from .models import (
    Bar,
    Direction,
    EntryDecision,
    EntrySignal,
    ExitSignal,
    LookaheadError,
    MissingDataError,
    PositionView,
    Quote,
    TradingSession,
)

ET = ZoneInfo("America/New_York")


@dataclass(frozen=True, slots=True)
class StrategyContext:
    data: MarketData | PointInTimeMarketData
    now: datetime

    def __post_init__(self) -> None:
        # Never retain the source dataset in a public strategy callback. The
        # detached view has no private back-reference that can bypass filtering.
        object.__setattr__(self, "data", self.data.visible_at(self.now))

    def completed_bars(self, symbol: str, timeframe: str | None = None) -> tuple[Bar, ...]:
        return self.data.bars_until(symbol, self.now, timeframe)

    def session(self, symbol: str) -> TradingSession:
        session = self.data.session_for(symbol, self.now)
        if session is None:
            raise MissingDataError(
                f"no known regular session for {symbol} at {self.now.isoformat()}"
            )
        return session

    def previous_regular_close(self, symbol: str) -> tuple[TradingSession, Bar]:
        current = self.session(symbol)
        previous = self.data.previous_session(symbol, current.session_date)
        if previous is None or previous.close_at >= current.open_at:
            raise MissingDataError(f"no previous regular session for {symbol}")
        candidates = [
            bar
            for bar in self.completed_bars(symbol, "1d")
            if bar.start == previous.open_at and bar.end == previous.close_at
        ]
        if len(candidates) != 1:
            raise MissingDataError(
                f"exact completed daily bar for previous regular session {previous.session_date} is required"
            )
        return previous, candidates[0]


class ReplayStrategy(Protocol):
    name: str
    version: str

    def on_bar(self, bar: Bar, context: StrategyContext) -> EntrySignal | None:
        """Create an entry intent from a completed bar."""

    def on_quote(
        self, quote: Quote, position: PositionView, context: StrategyContext
    ) -> ExitSignal | None:
        """Create an exit intent, which can only execute on a later quote."""


EntryCallable = Callable[[Bar, tuple[Bar, ...]], EntryDecision | None]
MonitorDecideExit = Callable[..., str | None]


@dataclass(frozen=True, slots=True)
class TechnicalCoreStrategy:
    """Adapt frozen technical entries and the full production exit evaluator.

    ``entry`` receives the just-completed bar and a tuple containing only bars
    completed at that instant.  ``decide_exit`` is required and dependency-injected
    because importing the application's monitor module would also import its live
    broker adapter.  The composition root must supply the actual production pure
    function; a stops/targets-only fallback would not be a production-style replay.
    """

    entry: EntryCallable
    decide_exit: MonitorDecideExit
    min_hold_seconds: int = 0
    name: str = "technical-core"
    version: str = "1.0.0"

    def __post_init__(self) -> None:
        if not callable(self.entry):
            raise TypeError("entry must be callable")
        if not callable(self.decide_exit):
            raise TypeError(
                "the full production decide_exit callable is required; "
                "stops/targets-only exits are not production-style"
            )
        if self.min_hold_seconds < 0:
            raise ValueError("min_hold_seconds cannot be negative")

    def on_bar(self, bar: Bar, context: StrategyContext) -> EntrySignal | None:
        if bar.end != context.now:
            raise LookaheadError("technical entries can only react to the current completed bar")
        history = context.completed_bars(bar.symbol, bar.timeframe)
        if not history or history[-1] != bar or any(item.end > context.now for item in history):
            raise LookaheadError("technical entry history contains an incomplete or future bar")
        decision = self.entry(bar, history)
        if decision is None:
            return None
        session = context.session(bar.symbol)
        if session.close_at <= bar.end:
            return None
        return EntrySignal(
            symbol=bar.symbol,
            signal_at=bar.end,
            quantity=decision.quantity,
            stop=decision.stop,
            target=decision.target,
            not_before=bar.end,
            expires_at=session.close_at,
            direction=decision.direction,
            reason="technical_completed_bar",
        )

    def on_quote(
        self, quote: Quote, position: PositionView, context: StrategyContext
    ) -> ExitSignal | None:
        if quote.symbol != position.symbol:
            return None
        current = quote.bid if position.direction is Direction.LONG else quote.ask
        if position.stop is None or position.target is None:
            raise MissingDataError("monitor-style exits require frozen stop and target levels")
        reason = self.decide_exit(
            direction=position.direction.value,
            entry=float(position.entry_price),
            stop=float(position.stop),
            target=float(position.target),
            current=float(current),
            peak=float(position.peak_price),
            opened_at=position.opened_at,
            now=quote.timestamp,
            min_hold_seconds=self.min_hold_seconds,
        )
        if reason is None:
            return None
        return ExitSignal(symbol=quote.symbol, signal_at=quote.timestamp, reason=reason)


@dataclass(frozen=True, slots=True)
class SPYIntradayMomentumStrategy:
    """Frozen long-only SPY first/last-half-hour momentum rule.

    A positive return from the previous regular close to the completed 09:30-10:00
    ET bar creates an entry intent.  The engine fills at the first SPY ask at or
    after 15:30:01 ET and schedules a regular-close exit.  Quantity is sizing,
    not an optimized signal parameter.
    """

    quantity: Decimal = Decimal(1)
    name: str = "spy-first-last-half-hour-momentum"
    version: str = "1.0.0"

    def __post_init__(self) -> None:
        if self.quantity <= 0:
            raise ValueError("quantity must be positive")

    def on_bar(self, bar: Bar, context: StrategyContext) -> EntrySignal | None:
        if bar.symbol != "SPY" or bar.timeframe != "30m":
            return None
        session = context.session("SPY")
        if (
            bar.start.astimezone(ET).time() != time(9, 30)
            or bar.end.astimezone(ET).time() != time(10, 0)
            or bar.start != session.open_at
            or bar.end.astimezone(ET).date() != bar.start.astimezone(ET).date()
        ):
            return None
        _, previous_close = context.previous_regular_close("SPY")
        if bar.close <= previous_close.close:
            return None
        not_before = datetime.combine(session.session_date, time(15, 30, 1), tzinfo=ET)
        if not_before >= session.close_at:
            # The frozen 15:30 entry does not exist on early-close sessions.  Skip
            # the session rather than moving the entry into a differently timed bar.
            return None
        return EntrySignal(
            symbol="SPY",
            signal_at=bar.end,
            quantity=self.quantity,
            stop=None,
            target=None,
            not_before=not_before,
            expires_at=session.close_at,
            direction=Direction.LONG,
            exit_at_session_close=True,
            reason="previous_regular_close_to_1000_positive",
        )

    def on_quote(
        self, quote: Quote, position: PositionView, context: StrategyContext
    ) -> ExitSignal | None:
        return None


__all__ = [
    "ET",
    "EntryCallable",
    "MonitorDecideExit",
    "ReplayStrategy",
    "SPYIntradayMomentumStrategy",
    "StrategyContext",
    "TechnicalCoreStrategy",
]
