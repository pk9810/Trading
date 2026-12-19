"""Immutable records used by the offline research replay.

All timestamps are timezone-aware and all monetary values use ``Decimal``.  The
module deliberately contains no broker, network, or application dependencies.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from typing import Any


class ResearchDataError(ValueError):
    """Base error for invalid research inputs."""


class SyntheticDataError(ResearchDataError):
    """Raised when a data manifest declares synthetic data."""


class MissingDataError(ResearchDataError):
    """Raised when required point-in-time data is absent."""


class ChecksumError(ResearchDataError):
    """Raised when a source checksum does not match its records."""


class LookaheadError(ResearchDataError):
    """Raised when a strategy attempts to use or execute future information."""


class Direction(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"


class FillSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


def require_aware(value: datetime, name: str = "timestamp") -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ResearchDataError(f"{name} must be timezone-aware")


def _positive(value: Decimal, name: str, *, allow_zero: bool = False) -> None:
    if not isinstance(value, Decimal) or not value.is_finite():
        raise ResearchDataError(f"{name} must be a finite Decimal")
    if value < 0 or (value == 0 and not allow_zero):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ResearchDataError(f"{name} must be {qualifier}")


@dataclass(frozen=True, slots=True)
class Quote:
    symbol: str
    timestamp: datetime
    bid: Decimal
    ask: Decimal
    bid_size: Decimal
    ask_size: Decimal

    def __post_init__(self) -> None:
        require_aware(self.timestamp)
        if not self.symbol:
            raise ResearchDataError("quote symbol is required")
        _positive(self.bid, "bid")
        _positive(self.ask, "ask")
        _positive(self.bid_size, "bid_size", allow_zero=True)
        _positive(self.ask_size, "ask_size", allow_zero=True)
        if self.ask < self.bid:
            raise ResearchDataError("ask cannot be below bid")


@dataclass(frozen=True, slots=True)
class Bar:
    symbol: str
    start: datetime
    end: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    timeframe: str = "1m"

    def __post_init__(self) -> None:
        require_aware(self.start, "bar start")
        require_aware(self.end, "bar end")
        if not self.symbol or not self.timeframe:
            raise ResearchDataError("bar symbol and timeframe are required")
        if self.end <= self.start:
            raise ResearchDataError("a completed bar must end after it starts")
        for name in ("open", "high", "low", "close"):
            _positive(getattr(self, name), name)
        _positive(self.volume, "volume", allow_zero=True)
        if self.high < max(self.open, self.close) or self.low > min(self.open, self.close):
            raise ResearchDataError("bar OHLC values are inconsistent")
        if self.low > self.high:
            raise ResearchDataError("bar low cannot exceed high")


@dataclass(frozen=True, slots=True)
class TradingSession:
    symbol: str
    session_date: date
    open_at: datetime
    close_at: datetime
    known_at: datetime

    def __post_init__(self) -> None:
        require_aware(self.open_at, "session open_at")
        require_aware(self.close_at, "session close_at")
        require_aware(self.known_at, "session known_at")
        if not self.symbol:
            raise ResearchDataError("session symbol is required")
        if self.close_at <= self.open_at:
            raise ResearchDataError("session close must follow open")
        if self.known_at > self.open_at:
            raise LookaheadError("session calendar was not known before the open")


@dataclass(frozen=True, slots=True)
class CorporateAction:
    symbol: str
    kind: str
    effective_at: datetime
    known_at: datetime
    value: Decimal

    def __post_init__(self) -> None:
        require_aware(self.effective_at, "corporate action effective_at")
        require_aware(self.known_at, "corporate action known_at")
        if not self.symbol:
            raise ResearchDataError("corporate action symbol is required")
        if self.kind not in {"SPLIT", "CASH_DIVIDEND"}:
            raise ResearchDataError("corporate action must be SPLIT or CASH_DIVIDEND")
        _positive(self.value, "corporate action value")
        if self.known_at > self.effective_at:
            raise LookaheadError("corporate action was not known before effectiveness")


@dataclass(frozen=True, slots=True)
class UniverseRecord:
    symbol: str
    effective_from: datetime
    known_at: datetime
    active: bool = True
    effective_to: datetime | None = None

    def __post_init__(self) -> None:
        require_aware(self.effective_from, "universe effective_from")
        require_aware(self.known_at, "universe known_at")
        if self.effective_to is not None:
            require_aware(self.effective_to, "universe effective_to")
            if self.effective_to <= self.effective_from:
                raise ResearchDataError("universe effective_to must follow effective_from")
        if not self.symbol:
            raise ResearchDataError("universe symbol is required")
        if self.known_at > self.effective_from:
            raise LookaheadError("universe membership was not known when effective")


@dataclass(frozen=True, slots=True)
class DataSource:
    kind: str
    origin: str
    sha256: str
    record_count: int
    synthetic: bool = False

    def __post_init__(self) -> None:
        if not self.kind or not self.origin:
            raise ResearchDataError("source kind and origin are required")
        if self.origin.startswith(("http://", "https://")):
            raise ResearchDataError("research sources must be local")
        if len(self.sha256) != 64 or any(c not in "0123456789abcdef" for c in self.sha256):
            raise ResearchDataError("sha256 must be a lowercase SHA-256 hex digest")
        if self.record_count < 0:
            raise ResearchDataError("record_count cannot be negative")
        if self.synthetic:
            raise SyntheticDataError("synthetic research data is forbidden")


@dataclass(frozen=True, slots=True)
class DataManifest:
    dataset_id: str
    created_at: datetime
    sources: tuple[DataSource, ...]
    synthetic: bool = False
    source_manifest_sha256: str | None = None

    def __post_init__(self) -> None:
        require_aware(self.created_at, "manifest created_at")
        if not self.dataset_id:
            raise ResearchDataError("dataset_id is required")
        if self.synthetic:
            raise SyntheticDataError("synthetic research manifests are forbidden")
        kinds = [source.kind for source in self.sources]
        if len(kinds) != len(set(kinds)):
            raise ResearchDataError("manifest source kinds must be unique")

    def source(self, kind: str) -> DataSource:
        for source in self.sources:
            if source.kind == kind:
                return source
        raise MissingDataError(f"manifest has no {kind} source")


@dataclass(frozen=True, slots=True)
class EntryDecision:
    """A technical-core entry decision; execution remains engine-controlled."""

    quantity: Decimal
    stop: Decimal
    target: Decimal
    direction: Direction = Direction.LONG

    def __post_init__(self) -> None:
        _positive(self.quantity, "entry quantity")
        _positive(self.stop, "entry stop")
        _positive(self.target, "entry target")


@dataclass(frozen=True, slots=True)
class EntrySignal:
    symbol: str
    signal_at: datetime
    quantity: Decimal
    stop: Decimal | None
    target: Decimal | None
    not_before: datetime
    expires_at: datetime
    direction: Direction = Direction.LONG
    exit_at_session_close: bool = False
    reason: str = "entry"

    def __post_init__(self) -> None:
        require_aware(self.signal_at, "signal_at")
        require_aware(self.not_before, "not_before")
        require_aware(self.expires_at, "expires_at")
        _positive(self.quantity, "signal quantity")
        if self.stop is not None:
            _positive(self.stop, "signal stop")
        if self.target is not None:
            _positive(self.target, "signal target")
        if self.not_before < self.signal_at:
            raise LookaheadError("not_before cannot precede the signal")
        if self.expires_at <= self.signal_at:
            raise ResearchDataError("entry expiry must follow the signal")


@dataclass(frozen=True, slots=True)
class ExitSignal:
    symbol: str
    signal_at: datetime
    reason: str
    expires_at: datetime | None = None

    def __post_init__(self) -> None:
        require_aware(self.signal_at, "exit signal_at")
        if self.expires_at is not None:
            require_aware(self.expires_at, "exit expires_at")
            if self.expires_at <= self.signal_at:
                raise ResearchDataError("exit expiry must follow the signal")


@dataclass(frozen=True, slots=True)
class PositionView:
    symbol: str
    direction: Direction
    quantity: Decimal
    entry_price: Decimal
    stop: Decimal | None
    target: Decimal | None
    opened_at: datetime
    peak_price: Decimal


@dataclass(frozen=True, slots=True)
class Fill:
    fill_id: str
    symbol: str
    side: FillSide
    quantity: Decimal
    price: Decimal
    fee: Decimal
    timestamp: datetime
    signal_at: datetime
    quote_bid: Decimal
    quote_ask: Decimal
    reason: str


@dataclass(frozen=True, slots=True)
class ClosedTrade:
    trade_id: str
    symbol: str
    direction: Direction
    quantity: Decimal
    entry_price: Decimal
    exit_price: Decimal
    opened_at: datetime
    closed_at: datetime
    gross_pnl: Decimal
    fees: Decimal
    dividends: Decimal
    net_pnl: Decimal
    exit_reason: str


@dataclass(frozen=True, slots=True)
class DailyEquity:
    session_date: date
    timestamp: datetime
    cash: Decimal
    equity: Decimal | None
    marked_symbols: tuple[str, ...]
    missing_symbols: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ReplayConfig:
    start: datetime
    end: datetime
    as_of: datetime
    initial_cash: Decimal = Decimal(100000)
    slippage_bps: Decimal = Decimal(0)
    fee_per_fill: Decimal = Decimal(0)
    max_quote_age_seconds: int = 60
    benchmark: str = "CASH"
    minimum_trades: int = 30
    minimum_days: int = 252

    def __post_init__(self) -> None:
        for name in ("start", "end", "as_of"):
            require_aware(getattr(self, name), name)
        if self.end < self.start:
            raise ResearchDataError("replay end cannot precede start")
        if self.end > self.as_of:
            raise LookaheadError("replay end cannot be later than as_of")
        _positive(self.initial_cash, "initial_cash")
        _positive(self.slippage_bps, "slippage_bps", allow_zero=True)
        _positive(self.fee_per_fill, "fee_per_fill", allow_zero=True)
        if self.slippage_bps >= Decimal(10000):
            raise ResearchDataError("slippage_bps must be below 10000")
        if (
            isinstance(self.max_quote_age_seconds, bool)
            or not isinstance(self.max_quote_age_seconds, int)
            or self.max_quote_age_seconds <= 0
        ):
            raise ResearchDataError("max_quote_age_seconds must be a positive integer")
        if self.benchmark not in {"CASH", "SPY", "NONE"}:
            raise ResearchDataError("benchmark must be CASH, SPY, or NONE")
        if self.minimum_trades < 1 or self.minimum_days < 2:
            raise ResearchDataError("sample thresholds are invalid")


def _json_value(value: Any) -> Any:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {field.name: _json_value(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in sorted(value.items())}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


def canonical_record_bytes(records: tuple[Any, ...] | list[Any]) -> bytes:
    """Return stable bytes for in-memory record checksums and lineage."""
    payload = [_json_value(record) for record in records]
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def mark_price(direction: Direction, quote: Quote) -> Decimal:
    """Liquidate longs at the bid and shorts at the ask, never at mid/last."""
    return quote.bid if direction is Direction.LONG else quote.ask


__all__ = [
    "Bar",
    "ChecksumError",
    "ClosedTrade",
    "CorporateAction",
    "DailyEquity",
    "DataManifest",
    "DataSource",
    "Direction",
    "EntryDecision",
    "EntrySignal",
    "ExitSignal",
    "Fill",
    "FillSide",
    "LookaheadError",
    "MissingDataError",
    "PositionView",
    "Quote",
    "ReplayConfig",
    "ResearchDataError",
    "SyntheticDataError",
    "TradingSession",
    "UniverseRecord",
    "canonical_record_bytes",
    "mark_price",
    "require_aware",
]
