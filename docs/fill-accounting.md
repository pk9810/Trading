# Broker fill accounting

`src.accounting` is a pure, deterministic ledger for executed broker `FILL` and
fee activities. It does not call a broker, read application state, submit orders,
or invent missing market data.

## API

```python
from src.accounting import reconstruct

ledger = reconstruct(raw_fill_activities, raw_fee_activities)

for item in ledger.fills:
    print(item.fill.activity_id, item.fill.quantity, item.fee, item.components)

for trade in ledger.round_trips:       # complete flat-to-flat cycles only
    print(trade.gross_pnl, trade.fees, trade.net_pnl)

for position in ledger.open_positions: # incomplete cycles, including residuals
    print(
        position.remaining_quantity,
        position.cost_basis,
        position.average_cost,
        position.gross_realized_pnl,
    )

print(ledger.gross_realized_pnl)
print(ledger.total_fees)
print(ledger.total_net_pnl)
```

The main public models are:

- `Fill` and `FeeActivity`: frozen input dataclasses, also constructible with
  `from_activity(mapping)`.
- `LedgerFill`: a normalized fill, allocated fee, and one or two
  `FillComponent` records. A reversal has an `EXIT` component followed by an
  `ENTRY` component.
- `RoundTrip`: a complete position cycle with all entry/exit components,
  weighted-average prices, gross PnL, fees, and net PnL.
- `OpenPosition`: residual quantity and cost basis, plus any gross/net PnL
  already realized by partial exits. Entry fees still carried by the residual
  are reported separately as `carried_entry_fees`.
- `Ledger`: chronologically ordered fills and closed round trips, open
  residuals, fee activities, and aggregate totals.

Quantities, prices, fees, cost basis, and PnL use `Decimal`, including fractional
quantities. Results are not silently rounded to cents; serialization/rounding is
an integration concern.

## Input contract

A FILL requires a non-empty unique `id`/`activity_id`, `symbol`, `buy` or `sell`
side, positive finite `qty`/`quantity` and `price`, and a valid timezone-aware
`transaction_time`/`timestamp`/`time`. Timestamps are normalized to UTC. Naive
or date-only timestamps are rejected instead of being assumed to be UTC or
midnight. Missing values never default to the current time, zero, a notional
price, or an account balance.

Exact duplicate activity IDs are deduplicated after normalization. Reusing an ID
for a different payload raises `ActivityConflictError`; malformed activity data
raises `MalformedActivityError`. Fills are sorted by timestamp, preserving input
order for equal timestamps.

For fees, exactly one amount representation is required:

- `amount` or `fee` uses expense sign: positive is a charge, negative a rebate.
- Alpaca-style `net_amount` uses cash-flow sign and is negated during
  normalization: `"-0.03"` becomes a fee expense of `Decimal("0.03")`.

A fee can identify `fill_id`, `order_id`, or `symbol`. Allocation is performed in
that priority order. Multi-fill order/symbol fees are allocated pro-rata by
filled quantity, with the decimal division residual assigned to the last
chronological candidate so allocations sum exactly to the source fee. Direct
references are preferable when available. Account-level fees and fees targeting
a fill outside the supplied window remain in `unallocated_fee_ids`; their amount
is included in `unallocated_fees` and `total_fees`, never dropped or assigned to
an unrelated fill.

## Accounting conventions

Each symbol has at most one active flat-to-flat position cycle. Same-side fills
scale in using weighted-average cost. Opposite-side fills close existing quantity
first; a partial exit leaves an `OpenPosition`, not a closed `RoundTrip`. An
external stop/liquidation needs no application order record: its broker FILL is
the exit. If an opposite-side fill exceeds the residual, the excess opens a new
opposite-side cycle, and its fee is split by component quantity.

For a long cycle, gross PnL is exit proceeds minus entry cost. For a short cycle,
it is short-sale entry proceeds minus cover cost. Closed-cycle gross PnL is
calculated from component cash flows at flat, avoiding weighted-average division
residue.

Aggregate fields have deliberately distinct meanings:

- `closed_gross_pnl`: gross PnL of complete round trips only.
- `open_realized_gross_pnl`: gross PnL from partial exits in still-open cycles.
- `gross_realized_pnl`: sum of both preceding values.
- `closed_net_pnl`: net PnL of complete round trips after their allocated fees,
  before account/unallocated fees.
- `OpenPosition.net_realized_pnl`: partial-exit gross PnL less exit fees and the
  relieved proportion of entry fees. Fees carried by residual quantity remain in
  its fee-adjusted cost basis.
- `net_realized_pnl` / `total_net_pnl`: all gross realized PnL less **all**
  supplied fee activities, including fees carried by open positions and
  account-level/unallocated fees.

No unrealized PnL is inferred. A caller must supply an actual quote separately if
it wants mark-to-market reporting.

## Integration notes

- `AlpacaAdapter.get_fills` can pass raw FILL rows directly. Preserve the broker
  `id`, `order_id`, fractional `qty`, `price`, and timezone-aware
  `transaction_time`; do not replace malformed rows or timestamps.
- `get_pnl_snapshot` reconstructs fills from account creation, reconstructs dated
  fee cash flows, and requires signed residual quantities to match current broker
  positions. Missing history, unsupported corporate-action differences, and
  duplicate or mismatched positions make the snapshot unavailable rather than
  fabricating an opening basis or silently accepting inconsistent accounts.
- `MonitorAgent` reconciles `remaining_quantity`, cost basis, and carried entry
  fees from `open_positions`, while keeping incomplete cycles out of closed-trade
  win/loss counts. When the durable broker entry order ID is available, it starts
  the trade ledger at that entry fill so a prior exit in the lookback cannot
  consume a rapid re-entry.
- Keep the same activity window for fills and fees when possible. Explicit fee
  targets outside the window remain visible as unallocated rather than causing a
  fabricated allocation.
