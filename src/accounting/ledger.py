"""Pure weighted-average broker-ledger reconstruction."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from typing import Any

from .models import (
    ZERO,
    AccountingError,
    ActivityConflictError,
    FeeActivity,
    Fill,
    FillComponent,
    FillRole,
    Ledger,
    LedgerFill,
    MalformedActivityError,
    OpenPosition,
    PositionSide,
    RealizedEvent,
    RoundTrip,
    Side,
)


@dataclass(slots=True)
class _Cycle:
    symbol: str
    side: PositionSide
    opened_at: datetime
    last_activity_at: datetime
    entries: list[FillComponent]
    exits: list[FillComponent]
    quantity: Decimal = ZERO
    cost_basis: Decimal = ZERO
    remaining_entry_fees: Decimal = ZERO
    gross_realized_pnl: Decimal = ZERO
    realized_fees: Decimal = ZERO

    def as_open_position(self) -> OpenPosition:
        return OpenPosition(
            symbol=self.symbol,
            side=self.side,
            opened_at=self.opened_at,
            last_activity_at=self.last_activity_at,
            entries=tuple(self.entries),
            exits=tuple(self.exits),
            remaining_quantity=self.quantity,
            cost_basis=self.cost_basis,
            gross_realized_pnl=self.gross_realized_pnl,
            realized_fees=self.realized_fees,
            carried_entry_fees=self.remaining_entry_fees,
        )


def _normalize_activities(
    fills: Iterable[Fill | Mapping[str, Any]],
    fees: Iterable[FeeActivity | Mapping[str, Any]],
) -> tuple[list[Fill], list[FeeActivity]]:
    seen: dict[str, Fill | FeeActivity] = {}
    normalized_fills: list[tuple[int, Fill]] = []
    normalized_fees: list[tuple[int, FeeActivity]] = []

    try:
        fill_iterator = iter(fills)
    except TypeError as exc:
        raise MalformedActivityError("fills must be an iterable") from exc
    for index, item in enumerate(fill_iterator):
        if isinstance(item, Fill):
            fill = item
        elif isinstance(item, Mapping):
            try:
                fill = Fill.from_activity(item)
            except MalformedActivityError as exc:
                raise MalformedActivityError(f"FILL at index {index}: {exc}") from exc
        else:
            raise MalformedActivityError(
                f"FILL at index {index} must be a mapping or Fill instance"
            )
        previous = seen.get(fill.activity_id)
        if previous is not None:
            if previous != fill:
                raise ActivityConflictError(
                    f"activity ID {fill.activity_id!r} has conflicting activity payloads"
                )
            continue
        seen[fill.activity_id] = fill
        normalized_fills.append((index, fill))

    try:
        fee_iterator = iter(fees)
    except TypeError as exc:
        raise MalformedActivityError("fees must be an iterable") from exc
    for index, item in enumerate(fee_iterator):
        if isinstance(item, FeeActivity):
            fee = item
        elif isinstance(item, Mapping):
            try:
                fee = FeeActivity.from_activity(item)
            except MalformedActivityError as exc:
                raise MalformedActivityError(f"fee at index {index}: {exc}") from exc
        else:
            raise MalformedActivityError(
                f"fee at index {index} must be a mapping or FeeActivity instance"
            )
        previous = seen.get(fee.activity_id)
        if previous is not None:
            if previous != fee:
                raise ActivityConflictError(
                    f"activity ID {fee.activity_id!r} has conflicting activity payloads"
                )
            continue
        seen[fee.activity_id] = fee
        normalized_fees.append((index, fee))

    # Python's sort is stable; the original index makes that guarantee explicit.
    ordered_fills = [
        item
        for _index, item in sorted(
            normalized_fills, key=lambda pair: (pair[1].timestamp, pair[0])
        )
    ]
    ordered_fees = [
        item
        for _index, item in sorted(
            normalized_fees, key=lambda pair: (pair[1].timestamp, pair[0])
        )
    ]
    return ordered_fills, ordered_fees


def _validate_fee_target(fee: FeeActivity, fill: Fill) -> None:
    if fee.symbol is not None and fee.symbol != fill.symbol:
        raise ActivityConflictError(
            f"fee {fee.activity_id!r} symbol {fee.symbol!r} does not match "
            f"target fill {fill.activity_id!r} symbol {fill.symbol!r}"
        )
    if fee.order_id is not None and fee.order_id != fill.order_id:
        raise ActivityConflictError(
            f"fee {fee.activity_id!r} order_id does not match target fill {fill.activity_id!r}"
        )


def _allocate_fees(
    fills: list[Fill],
    fees: list[FeeActivity],
    allocate_symbol_fees: bool,
) -> tuple[dict[str, Decimal], list[str]]:
    """Allocate direct fees, then order/symbol fees pro-rata by filled quantity.

    An account-level fee, or a fee whose explicit target is outside the supplied
    fill window, remains visible in ``unallocated_fee_ids``.  It is never
    dropped or guessed onto an unrelated fill.
    """

    allocations = {fill.activity_id: ZERO for fill in fills}
    by_id = {fill.activity_id: fill for fill in fills}
    unallocated: list[str] = []

    for fee in fees:
        candidates: list[Fill]
        if fee.fill_id is not None:
            target = by_id.get(fee.fill_id)
            if target is None:
                unallocated.append(fee.activity_id)
                continue
            _validate_fee_target(fee, target)
            candidates = [target]
        elif fee.order_id is not None:
            candidates = [fill for fill in fills if fill.order_id == fee.order_id]
            if not candidates:
                unallocated.append(fee.activity_id)
                continue
            for candidate in candidates:
                _validate_fee_target(fee, candidate)
        elif fee.symbol is not None:
            if not allocate_symbol_fees:
                # A symbol does not identify a position cycle. Trade-owned
                # accounting leaves these fees visible but unallocated rather
                # than spreading a later cycle's charge across earlier fills.
                unallocated.append(fee.activity_id)
                continue
            candidates = [fill for fill in fills if fill.symbol == fee.symbol]
            if not candidates:
                unallocated.append(fee.activity_id)
                continue
        else:
            unallocated.append(fee.activity_id)
            continue

        if len(candidates) == 1:
            allocations[candidates[0].activity_id] += fee.amount
            continue

        # Assign the rounding residual to the last chronological fill so the
        # allocated parts add up exactly to the source fee amount.
        total_quantity = sum((fill.quantity for fill in candidates), ZERO)
        remaining = fee.amount
        for candidate in candidates[:-1]:
            share = fee.amount * candidate.quantity / total_quantity
            allocations[candidate.activity_id] += share
            remaining -= share
        allocations[candidates[-1].activity_id] += remaining

    return allocations, unallocated


def _side_for_fill(side: Side) -> PositionSide:
    return PositionSide.LONG if side is Side.BUY else PositionSide.SHORT


def _component(
    fill: Fill,
    role: FillRole,
    quantity: Decimal,
    fee: Decimal,
) -> FillComponent:
    return FillComponent(
        fill_id=fill.activity_id,
        role=role,
        side=fill.side,
        quantity=quantity,
        price=fill.price,
        timestamp=fill.timestamp,
        fee=fee,
    )


def _add_entry(
    cycle: _Cycle | None,
    fill: Fill,
    quantity: Decimal,
    fee: Decimal,
) -> _Cycle:
    side = _side_for_fill(fill.side)
    if cycle is None:
        cycle = _Cycle(
            symbol=fill.symbol,
            side=side,
            opened_at=fill.timestamp,
            last_activity_at=fill.timestamp,
            entries=[],
            exits=[],
        )
    elif cycle.side is not side:
        raise AccountingError("internal error: attempted to add an entry to the opposite cycle")
    cycle.entries.append(_component(fill, FillRole.ENTRY, quantity, fee))
    cycle.quantity += quantity
    cycle.cost_basis += quantity * fill.price
    cycle.remaining_entry_fees += fee
    cycle.last_activity_at = fill.timestamp
    return cycle


def _close_entry(
    cycle: _Cycle,
    fill: Fill,
    quantity: Decimal,
    fee: Decimal,
) -> tuple[RoundTrip | None, Decimal]:
    """Close part/all of a cycle and return a round trip and its gross PnL."""

    old_quantity = cycle.quantity
    if quantity <= ZERO or quantity > old_quantity:
        raise AccountingError("internal error: invalid closing quantity")
    closing_entire_cycle = quantity == old_quantity

    if closing_entire_cycle:
        remaining_basis = ZERO
        basis_relieved = cycle.cost_basis
        entry_fees_relieved = cycle.remaining_entry_fees
    else:
        remaining_quantity = old_quantity - quantity
        remaining_basis = cycle.cost_basis * remaining_quantity / old_quantity
        basis_relieved = cycle.cost_basis - remaining_basis
        entry_fees_relieved = cycle.remaining_entry_fees * quantity / old_quantity
        cycle.remaining_entry_fees -= entry_fees_relieved

    exit_notional = quantity * fill.price
    if cycle.side is PositionSide.LONG:
        gross_delta = exit_notional - basis_relieved
    else:
        gross_delta = basis_relieved - exit_notional

    cycle.exits.append(_component(fill, FillRole.EXIT, quantity, fee))
    cycle.gross_realized_pnl += gross_delta
    cycle.realized_fees += entry_fees_relieved + fee
    cycle.quantity -= quantity
    cycle.cost_basis = remaining_basis
    cycle.last_activity_at = fill.timestamp

    if not closing_entire_cycle:
        return None, gross_delta

    # Once flat, the cash-flow identity is exact and avoids carrying any
    # weighted-average division residue into the closed round-trip result.
    entry_notional = sum((item.notional for item in cycle.entries), ZERO)
    all_exit_notional = sum((item.notional for item in cycle.exits), ZERO)
    if cycle.side is PositionSide.LONG:
        final_gross = all_exit_notional - entry_notional
    else:
        final_gross = entry_notional - all_exit_notional
    cycle.remaining_entry_fees = ZERO
    cycle.cost_basis = ZERO
    round_trip = RoundTrip(
        symbol=cycle.symbol,
        side=cycle.side,
        opened_at=cycle.opened_at,
        closed_at=fill.timestamp,
        entries=tuple(cycle.entries),
        exits=tuple(cycle.exits),
        gross_pnl=final_gross,
    )
    return round_trip, gross_delta


def _build_ledger(
    fills: list[Fill],
    fees: list[FeeActivity],
    fee_allocations: dict[str, Decimal],
    unallocated_fee_ids: list[str],
) -> Ledger:
    active: dict[str, _Cycle] = {}
    closed: list[RoundTrip] = []
    ledger_fills: list[LedgerFill] = []
    realized_events: list[RealizedEvent] = []

    for fill in fills:
        fee = fee_allocations[fill.activity_id]
        components: list[FillComponent] = []
        cycle = active.get(fill.symbol)
        remaining = fill.quantity
        remaining_fee = fee

        if cycle is not None and cycle.side is not _side_for_fill(fill.side):
            closing_quantity = min(remaining, cycle.quantity)
            closing_fee = remaining_fee * closing_quantity / remaining
            components.append(_component(fill, FillRole.EXIT, closing_quantity, closing_fee))
            round_trip, gross_delta = _close_entry(
                cycle, fill, closing_quantity, closing_fee
            )
            realized_events.append(
                RealizedEvent(
                    symbol=fill.symbol,
                    fill_id=fill.activity_id,
                    timestamp=fill.timestamp,
                    quantity=closing_quantity,
                    gross_pnl=gross_delta,
                )
            )
            if round_trip is not None:
                closed.append(round_trip)
                del active[fill.symbol]
            remaining -= closing_quantity
            remaining_fee -= closing_fee
            cycle = active.get(fill.symbol)

        if remaining > ZERO:
            components.append(_component(fill, FillRole.ENTRY, remaining, remaining_fee))
            active[fill.symbol] = _add_entry(cycle, fill, remaining, remaining_fee)

        ledger_fills.append(LedgerFill(fill=fill, fee=fee, components=tuple(components)))

    return Ledger(
        fills=tuple(ledger_fills),
        fee_activities=tuple(fees),
        round_trips=tuple(closed),
        open_positions=tuple(cycle.as_open_position() for cycle in active.values()),
        unallocated_fee_ids=tuple(unallocated_fee_ids),
        realized_events=tuple(realized_events),
    )


def reconstruct(
    fills: Iterable[Fill | Mapping[str, Any]],
    fees: Iterable[FeeActivity | Mapping[str, Any]] = (),
    *,
    allocate_symbol_fees: bool = True,
) -> Ledger:
    """Reconstruct closed round trips and open residuals from broker activities.

    Activities are deduplicated by their required broker activity ID.  Exact
    duplicates are ignored; reusing an ID for different normalized content is an
    error.  Fills are processed in chronological, input-stable order.

    Opposite-side fills close the current cycle first.  If the fill quantity is
    larger than the open position, its remainder opens a new opposite-side cycle
    (a conservative reversal split).  External/broker-initiated exits therefore
    need no special order metadata.

    ``allocate_symbol_fees=False`` keeps symbol-only fees visible as unallocated.
    Trade-owned reconciliation uses this because a symbol alone cannot identify
    one cycle; direct fill/order fees remain allocated in either mode.

    ``Decimal`` arithmetic uses a local precision of 50 and half-even rounding
    without changing the caller's decimal context.
    """

    with localcontext() as context:
        context.prec = 50
        context.rounding = ROUND_HALF_EVEN
        normalized_fills, normalized_fees = _normalize_activities(fills, fees)
        fee_allocations, unallocated_fee_ids = _allocate_fees(
            normalized_fills,
            normalized_fees,
            allocate_symbol_fees,
        )
        return _build_ledger(
            normalized_fills,
            normalized_fees,
            fee_allocations,
            unallocated_fee_ids,
        )
