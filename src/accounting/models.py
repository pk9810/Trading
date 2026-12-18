"""Validated, immutable inputs for broker-ledger reconstruction.

Money and quantity arithmetic uses :class:`decimal.Decimal`.  Broker cash-flow
amounts are converted to fee *expense* amounts at the input boundary: a positive
fee amount is a charge and a negative amount is a rebate.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Any

ZERO = Decimal(0)


class AccountingError(ValueError):
    """Base error for accounting input or reconstruction failures."""


class MalformedActivityError(AccountingError):
    """An activity is missing required data or contains invalid data."""


class ActivityConflictError(AccountingError):
    """An activity ID was reused for different normalized activities."""


class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"


class PositionSide(str, Enum):
    LONG = "long"
    SHORT = "short"


class FillRole(str, Enum):
    ENTRY = "entry"
    EXIT = "exit"


def _activity_label(activity_id: Any) -> str:
    return f"activity {activity_id!r}" if activity_id is not None else "activity"


def _required_value(raw: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in raw and raw[key] is not None:
            return raw[key]
    raise MalformedActivityError(f"missing required field; expected one of {', '.join(keys)}")


def _normalize_id(value: Any, *, field: str = "activity_id") -> str:
    if not isinstance(value, str) or not value.strip():
        raise MalformedActivityError(f"{field} must be a non-empty string")
    return value.strip()


def _normalize_optional_id(value: Any, *, field: str) -> str | None:
    if value is None:
        return None
    return _normalize_id(value, field=field)


def _normalize_symbol(value: Any, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value.strip():
        raise MalformedActivityError("symbol must be a non-empty string")
    return value.strip().upper()


def _normalize_decimal(value: Any, *, field: str, positive: bool = False) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise MalformedActivityError(f"{field} must be a finite number")
    try:
        # str(float) avoids importing its binary representation into the ledger.
        number = Decimal(str(value).strip() if isinstance(value, str) else str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise MalformedActivityError(f"{field} must be a finite number") from exc
    if not number.is_finite():
        raise MalformedActivityError(f"{field} must be a finite number")
    if positive and number <= ZERO:
        raise MalformedActivityError(f"{field} must be greater than zero")
    return number


def _normalize_timestamp(value: Any) -> datetime:
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise MalformedActivityError("timestamp must be a timezone-aware ISO timestamp")
        try:
            value = datetime.fromisoformat(text)
        except ValueError as exc:
            raise MalformedActivityError(
                "timestamp must be a valid timezone-aware ISO timestamp"
            ) from exc
    if not isinstance(value, datetime):
        raise MalformedActivityError("timestamp must be a datetime or ISO timestamp string")
    try:
        offset = value.utcoffset()
    except (TypeError, ValueError) as exc:
        raise MalformedActivityError("timestamp must be timezone-aware") from exc
    if value.tzinfo is None or offset is None:
        raise MalformedActivityError(
            "timestamp must include a timezone; naive timestamps are not assumed to be UTC"
        )
    return value.astimezone(UTC)


def _normalize_side(value: Any) -> Side:
    if isinstance(value, Side):
        return value
    if isinstance(value, str):
        try:
            return Side(value.strip().lower())
        except ValueError as exc:
            raise MalformedActivityError("side must be 'buy' or 'sell'") from exc
    raise MalformedActivityError("side must be 'buy' or 'sell'")


@dataclass(frozen=True, slots=True)
class Fill:
    """One unique, executed broker fill.

    ``timestamp`` is normalized to UTC.  Naive timestamps are rejected rather
    than silently interpreted in a local or UTC timezone.
    """

    activity_id: str
    symbol: str
    side: Side
    quantity: Decimal
    price: Decimal
    timestamp: datetime
    order_id: str | None = None

    def __post_init__(self) -> None:
        label = _activity_label(self.activity_id)
        try:
            object.__setattr__(self, "activity_id", _normalize_id(self.activity_id))
            object.__setattr__(self, "symbol", _normalize_symbol(self.symbol))
            object.__setattr__(self, "side", _normalize_side(self.side))
            object.__setattr__(
                self,
                "quantity",
                _normalize_decimal(self.quantity, field="quantity", positive=True),
            )
            object.__setattr__(
                self,
                "price",
                _normalize_decimal(self.price, field="price", positive=True),
            )
            object.__setattr__(self, "timestamp", _normalize_timestamp(self.timestamp))
            object.__setattr__(
                self,
                "order_id",
                _normalize_optional_id(self.order_id, field="order_id"),
            )
        except MalformedActivityError as exc:
            raise MalformedActivityError(f"{label}: {exc}") from exc

    @classmethod
    def from_activity(cls, raw: Mapping[str, Any]) -> Fill:
        """Normalize an Alpaca-style FILL or an already normalized mapping."""

        if not isinstance(raw, Mapping):
            raise MalformedActivityError("FILL must be a mapping or Fill instance")
        activity_type = raw.get("activity_type")
        if activity_type is not None and str(activity_type).upper() != "FILL":
            raise MalformedActivityError(
                f"expected activity_type FILL, got {activity_type!r}"
            )
        try:
            return cls(
                activity_id=_required_value(raw, "activity_id", "id"),
                symbol=_required_value(raw, "symbol"),
                side=_required_value(raw, "side"),
                quantity=_required_value(raw, "quantity", "qty"),
                price=_required_value(raw, "price"),
                timestamp=_required_value(
                    raw, "transaction_time", "timestamp", "time", "date"
                ),
                order_id=raw.get("order_id"),
            )
        except MalformedActivityError:
            raise
        except (TypeError, ValueError) as exc:
            raise MalformedActivityError(f"invalid FILL: {exc}") from exc

    @property
    def id(self) -> str:
        return self.activity_id

    @property
    def qty(self) -> Decimal:
        return self.quantity

    @property
    def time(self) -> datetime:
        return self.timestamp

    @property
    def notional(self) -> Decimal:
        return self.quantity * self.price


@dataclass(frozen=True, slots=True)
class FeeActivity:
    """A fee expense, optionally associated with a fill, order, or symbol.

    ``amount > 0`` is a charge and ``amount < 0`` is a rebate.  Use
    :meth:`from_activity` to convert Alpaca ``net_amount`` cash flow, whose sign
    is the opposite of fee expense.
    """

    activity_id: str
    amount: Decimal
    timestamp: datetime
    symbol: str | None = None
    fill_id: str | None = None
    order_id: str | None = None
    activity_type: str | None = None

    def __post_init__(self) -> None:
        label = _activity_label(self.activity_id)
        try:
            object.__setattr__(self, "activity_id", _normalize_id(self.activity_id))
            object.__setattr__(
                self,
                "amount",
                _normalize_decimal(self.amount, field="amount"),
            )
            object.__setattr__(self, "timestamp", _normalize_timestamp(self.timestamp))
            object.__setattr__(
                self,
                "symbol",
                _normalize_symbol(self.symbol, optional=True),
            )
            object.__setattr__(
                self,
                "fill_id",
                _normalize_optional_id(self.fill_id, field="fill_id"),
            )
            object.__setattr__(
                self,
                "order_id",
                _normalize_optional_id(self.order_id, field="order_id"),
            )
            if self.activity_type is not None:
                object.__setattr__(
                    self,
                    "activity_type",
                    _normalize_id(self.activity_type, field="activity_type").upper(),
                )
        except MalformedActivityError as exc:
            raise MalformedActivityError(f"{label}: {exc}") from exc

    @classmethod
    def from_activity(cls, raw: Mapping[str, Any]) -> FeeActivity:
        """Normalize a fee mapping.

        Exactly one amount representation is required:

        * ``amount`` or ``fee``: expense sign (positive is a charge);
        * ``net_amount``: broker cash-flow sign (negative is a charge).
        """

        if not isinstance(raw, Mapping):
            raise MalformedActivityError("fee must be a mapping or FeeActivity instance")
        activity_type = raw.get("activity_type")
        if activity_type is not None and str(activity_type).upper() == "FILL":
            raise MalformedActivityError("FILL activity cannot be normalized as a fee")
        amount_keys = [key for key in ("amount", "fee", "net_amount") if key in raw]
        if len(amount_keys) != 1:
            raise MalformedActivityError(
                "fee requires exactly one of amount, fee, or net_amount"
            )
        amount_key = amount_keys[0]
        raw_amount = raw[amount_key]
        try:
            amount = _normalize_decimal(raw_amount, field=amount_key)
            if amount_key == "net_amount":
                amount = -amount
            return cls(
                activity_id=_required_value(raw, "activity_id", "id"),
                amount=amount,
                timestamp=_required_value(
                    raw, "transaction_time", "timestamp", "time", "date"
                ),
                symbol=raw.get("symbol"),
                fill_id=raw.get("fill_id", raw.get("fill_activity_id")),
                order_id=raw.get("order_id"),
                activity_type=activity_type,
            )
        except MalformedActivityError:
            raise
        except (TypeError, ValueError) as exc:
            raise MalformedActivityError(f"invalid fee activity: {exc}") from exc

    @property
    def id(self) -> str:
        return self.activity_id


@dataclass(frozen=True, slots=True)
class FillComponent:
    """The opening or closing part of a fill assigned to one position cycle."""

    fill_id: str
    role: FillRole
    side: Side
    quantity: Decimal
    price: Decimal
    timestamp: datetime
    fee: Decimal = ZERO

    @property
    def notional(self) -> Decimal:
        return self.quantity * self.price


@dataclass(frozen=True, slots=True)
class LedgerFill:
    """A normalized fill, its allocated fee, and its accounting components."""

    fill: Fill
    fee: Decimal
    components: tuple[FillComponent, ...]

    @property
    def activity_id(self) -> str:
        return self.fill.activity_id


@dataclass(frozen=True, slots=True)
class RoundTrip:
    """A complete flat-to-flat position cycle."""

    symbol: str
    side: PositionSide
    opened_at: datetime
    closed_at: datetime
    entries: tuple[FillComponent, ...]
    exits: tuple[FillComponent, ...]
    gross_pnl: Decimal

    @property
    def round_trip_id(self) -> str:
        return f"{self.symbol}:{self.entries[0].fill_id}"

    @property
    def quantity(self) -> Decimal:
        return sum((item.quantity for item in self.entries), ZERO)

    @property
    def average_entry_price(self) -> Decimal:
        return sum((item.notional for item in self.entries), ZERO) / self.quantity

    @property
    def average_exit_price(self) -> Decimal:
        return sum((item.notional for item in self.exits), ZERO) / self.quantity

    @property
    def entry_fees(self) -> Decimal:
        return sum((item.fee for item in self.entries), ZERO)

    @property
    def exit_fees(self) -> Decimal:
        return sum((item.fee for item in self.exits), ZERO)

    @property
    def fees(self) -> Decimal:
        return self.entry_fees + self.exit_fees

    @property
    def net_pnl(self) -> Decimal:
        return self.gross_pnl - self.fees


@dataclass(frozen=True, slots=True)
class OpenPosition:
    """An incomplete position cycle, including any realized partial exits."""

    symbol: str
    side: PositionSide
    opened_at: datetime
    last_activity_at: datetime
    entries: tuple[FillComponent, ...]
    exits: tuple[FillComponent, ...]
    remaining_quantity: Decimal
    cost_basis: Decimal
    gross_realized_pnl: Decimal
    realized_fees: Decimal
    carried_entry_fees: Decimal

    @property
    def entry_quantity(self) -> Decimal:
        return sum((item.quantity for item in self.entries), ZERO)

    @property
    def closed_quantity(self) -> Decimal:
        return sum((item.quantity for item in self.exits), ZERO)

    @property
    def average_entry_price(self) -> Decimal:
        """Weighted average across all entries in this incomplete cycle."""

        return sum((item.notional for item in self.entries), ZERO) / self.entry_quantity

    @property
    def average_cost(self) -> Decimal:
        """Weighted-average cost of only the remaining residual quantity."""

        return self.cost_basis / self.remaining_quantity

    @property
    def fee_adjusted_cost_basis(self) -> Decimal:
        return self.cost_basis + self.carried_entry_fees

    @property
    def entry_fees(self) -> Decimal:
        return sum((item.fee for item in self.entries), ZERO)

    @property
    def exit_fees(self) -> Decimal:
        return sum((item.fee for item in self.exits), ZERO)

    @property
    def net_realized_pnl(self) -> Decimal:
        """Realized PnL after fees relieved by partial exits.

        Entry fees carried by the remaining quantity are not subtracted here.
        """

        return self.gross_realized_pnl - self.realized_fees


@dataclass(frozen=True, slots=True)
class RealizedEvent:
    """Gross PnL recognized by one actual exit fill/component."""

    symbol: str
    fill_id: str
    timestamp: datetime
    quantity: Decimal
    gross_pnl: Decimal


@dataclass(frozen=True, slots=True)
class Ledger:
    """Deterministic reconstruction result; all monetary totals are Decimal."""

    fills: tuple[LedgerFill, ...]
    fee_activities: tuple[FeeActivity, ...]
    round_trips: tuple[RoundTrip, ...]
    open_positions: tuple[OpenPosition, ...]
    unallocated_fee_ids: tuple[str, ...]
    realized_events: tuple[RealizedEvent, ...] = ()

    def open_position(self, symbol: str) -> OpenPosition | None:
        normalized = symbol.strip().upper()
        return next((item for item in self.open_positions if item.symbol == normalized), None)

    @property
    def closed_gross_pnl(self) -> Decimal:
        return sum((item.gross_pnl for item in self.round_trips), ZERO)

    @property
    def open_realized_gross_pnl(self) -> Decimal:
        return sum((item.gross_realized_pnl for item in self.open_positions), ZERO)

    @property
    def gross_realized_pnl(self) -> Decimal:
        """Gross PnL from all exits, including exits in incomplete cycles."""

        return self.closed_gross_pnl + self.open_realized_gross_pnl

    @property
    def total_fees(self) -> Decimal:
        return sum((item.amount for item in self.fee_activities), ZERO)

    @property
    def allocated_fees(self) -> Decimal:
        return sum((item.fee for item in self.fills), ZERO)

    @property
    def unallocated_fees(self) -> Decimal:
        by_id = {item.activity_id: item.amount for item in self.fee_activities}
        return sum((by_id[item] for item in self.unallocated_fee_ids), ZERO)

    @property
    def closed_net_pnl(self) -> Decimal:
        """Net of complete round trips, before any unallocated/account fees."""

        return sum((item.net_pnl for item in self.round_trips), ZERO)

    @property
    def net_realized_pnl(self) -> Decimal:
        """Gross realized PnL less every fee activity, including open/account fees."""

        return self.gross_realized_pnl - self.total_fees

    @property
    def total_net_pnl(self) -> Decimal:
        return self.net_realized_pnl
