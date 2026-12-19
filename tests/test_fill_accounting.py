from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from src.accounting import (
    ActivityConflictError,
    FeeActivity,
    FillRole,
    MalformedActivityError,
    PositionSide,
    reconstruct,
)

D = Decimal


def at(minute: int) -> str:
    return datetime(2026, 8, 17, 15, minute, tzinfo=UTC).isoformat()


def fill(
    activity_id: str,
    side: str = "buy",
    qty: str = "1",
    price: str = "100",
    minute: int = 0,
    symbol: str = "ABC",
    **extra,
) -> dict:
    return {
        "activity_type": "FILL",
        "id": activity_id,
        "symbol": symbol,
        "side": side,
        "qty": qty,
        "price": price,
        "transaction_time": at(minute),
        **extra,
    }


def fee(
    activity_id: str,
    amount: str,
    minute: int = 0,
    amount_key: str = "amount",
    **extra,
) -> dict:
    return {
        "activity_type": "FEE",
        "id": activity_id,
        amount_key: amount,
        "timestamp": at(minute),
        **extra,
    }


def test_partial_exit_then_residual_close_is_one_complete_round_trip():
    rows = [
        fill("entry", qty="10", price="100", minute=0),
        fill("partial-exit", side="sell", qty="4", price="110", minute=1),
        fill("residual-exit", side="sell", qty="6", price="105", minute=2),
    ]

    intermediate = reconstruct(rows[:2])
    assert intermediate.round_trips == ()
    residual = intermediate.open_position("abc")
    assert residual is not None
    assert residual.remaining_quantity == D("6")
    assert residual.cost_basis == D("600")
    assert residual.average_cost == D("100")
    assert residual.gross_realized_pnl == D("40")
    assert intermediate.gross_realized_pnl == D("40")
    assert intermediate.closed_gross_pnl == D("0")

    result = reconstruct(rows)
    assert result.open_positions == ()
    assert len(result.round_trips) == 1
    trade = result.round_trips[0]
    assert trade.quantity == D("10")
    assert trade.average_entry_price == D("100")
    assert trade.average_exit_price == D("107")
    assert trade.gross_pnl == D("70")
    assert [item.fill_id for item in trade.exits] == ["partial-exit", "residual-exit"]
    assert result.gross_realized_pnl == D("70")


def test_external_broker_stop_exit_closes_without_order_metadata():
    result = reconstruct(
        [
            fill("external-entry", qty="2.5", price="40", minute=0),
            fill("broker-stop", side="sell", qty="2.5", price="38", minute=1),
        ]
    )

    assert len(result.round_trips) == 1
    trade = result.round_trips[0]
    assert trade.gross_pnl == D("-5.0")
    assert trade.exits[0].fill_id == "broker-stop"
    assert trade.closed_at == datetime(2026, 8, 17, 15, 1, tzinfo=UTC)
    assert result.open_positions == ()


def test_partial_entries_scale_out_and_weighted_average_remaining_basis():
    entries = [
        fill("entry-1", qty="1", price="10", minute=0),
        fill("entry-2", qty="3", price="20", minute=1),
    ]
    scaled = reconstruct(entries)
    position = scaled.open_position("ABC")
    assert position is not None
    assert position.remaining_quantity == D("4")
    assert position.cost_basis == D("70")
    assert position.average_entry_price == D("17.5")
    assert position.average_cost == D("17.5")

    partial = reconstruct([*entries, fill("exit-1", side="sell", qty="2", price="25", minute=2)])
    position = partial.open_position("ABC")
    assert position is not None
    assert position.remaining_quantity == D("2")
    assert position.cost_basis == D("35")
    assert position.average_cost == D("17.5")
    assert position.gross_realized_pnl == D("15")

    result = reconstruct(
        [
            *entries,
            fill("exit-1", side="sell", qty="2", price="25", minute=2),
            fill("exit-2", side="sell", qty="2", price="15", minute=3),
        ]
    )
    trade = result.round_trips[0]
    assert trade.average_entry_price == D("17.5")
    assert trade.average_exit_price == D("20")
    assert trade.gross_pnl == D("10")


def test_short_partial_cover_and_residual_close():
    rows = [
        fill("short-entry", side="sell", qty="5", price="100", minute=0),
        fill("cover-1", side="buy", qty="2", price="90", minute=1),
        fill("cover-2", side="buy", qty="3", price="80", minute=2),
    ]

    partial = reconstruct(rows[:2])
    position = partial.open_position("ABC")
    assert position is not None
    assert position.side is PositionSide.SHORT
    assert position.remaining_quantity == D("3")
    assert position.cost_basis == D("300")
    assert position.gross_realized_pnl == D("20")

    result = reconstruct(rows)
    assert result.open_positions == ()
    assert result.round_trips[0].side is PositionSide.SHORT
    assert result.round_trips[0].gross_pnl == D("80")
    assert result.round_trips[0].average_exit_price == D("84")


def test_reversal_is_split_into_closing_and_opening_components():
    result = reconstruct(
        [
            fill("long-entry", qty="4", price="10", minute=0),
            fill("reversal", side="sell", qty="10", price="15", minute=1),
            fill("short-exit", side="buy", qty="6", price="12", minute=2),
        ]
    )

    assert len(result.round_trips) == 2
    long_trade, short_trade = result.round_trips
    assert long_trade.side is PositionSide.LONG
    assert long_trade.gross_pnl == D("20")
    assert short_trade.side is PositionSide.SHORT
    assert short_trade.gross_pnl == D("18")
    assert result.open_positions == ()

    reversal = result.fills[1]
    assert [item.role for item in reversal.components] == [FillRole.EXIT, FillRole.ENTRY]
    assert [item.quantity for item in reversal.components] == [D("4"), D("6")]
    assert sum((item.quantity for item in reversal.components), D(0)) == D("10")


def test_direct_fees_follow_entry_residual_and_closed_round_trip():
    rows = [
        fill("entry", qty="10", price="100", minute=0),
        fill("exit-1", side="sell", qty="4", price="110", minute=1),
        fill("exit-2", side="sell", qty="6", price="105", minute=2),
    ]
    fees = [
        fee("entry-fee", "1", fill_id="entry"),
        fee("exit-fee-1", "0.20", minute=1, fill_id="exit-1"),
        # Alpaca net_amount is cash flow, so a negative value is a positive fee expense.
        fee("exit-fee-2", "-0.30", minute=2, amount_key="net_amount", fill_id="exit-2"),
    ]

    partial = reconstruct(rows[:2], fees[:2])
    position = partial.open_position("ABC")
    assert position is not None
    assert position.carried_entry_fees == D("0.60")
    assert position.fee_adjusted_cost_basis == D("600.60")
    assert position.realized_fees == D("0.60")
    assert position.net_realized_pnl == D("39.40")
    assert partial.net_realized_pnl == D("38.80")  # all fees, including carried entry fees

    result = reconstruct(rows, fees)
    trade = result.round_trips[0]
    assert trade.entry_fees == D("1")
    assert trade.exit_fees == D("0.50")
    assert trade.fees == D("1.50")
    assert trade.gross_pnl == D("70")
    assert trade.net_pnl == D("68.50")
    assert result.total_fees == D("1.50")
    assert result.allocated_fees == D("1.50")
    assert result.unallocated_fees == D("0")
    assert result.total_net_pnl == D("68.50")


def test_order_and_symbol_fees_allocate_deterministically_and_account_fee_is_visible():
    rows = [
        fill("fill-1", qty="1", price="10", minute=0, order_id="order-1"),
        fill("fill-2", qty="3", price="10", minute=1, order_id="order-2"),
    ]
    fees = [
        fee("order-fee", "0.40", order_id="order-1"),
        fee("symbol-fee", "0.80", symbol="abc"),
        fee("account-fee", "2", symbol=None),
    ]

    result = reconstruct(rows, fees)
    assert [item.fee for item in result.fills] == [D("0.60"), D("0.60")]
    assert result.allocated_fees == D("1.20")
    assert result.unallocated_fee_ids == ("account-fee",)
    assert result.unallocated_fees == D("2")
    assert result.total_fees == D("3.20")
    assert result.total_net_pnl == D("-3.20")


def test_trade_ledger_can_leave_symbol_fee_unallocated_without_losing_it():
    rows = [
        fill("fill-1", qty="1", price="10", minute=0, order_id="order-1"),
        fill("fill-2", qty="3", price="10", minute=1, order_id="order-2"),
    ]
    fees = [
        fee("order-fee", "0.40", order_id="order-1"),
        fee("symbol-fee", "0.80", symbol="abc"),
    ]

    result = reconstruct(rows, fees, allocate_symbol_fees=False)

    assert [item.fee for item in result.fills] == [D("0.40"), D("0")]
    assert result.unallocated_fee_ids == ("symbol-fee",)
    assert result.unallocated_fees == D("0.80")
    assert result.total_fees == D("1.20")


def test_fee_with_target_outside_fill_window_is_unallocated_not_dropped():
    result = reconstruct(
        [fill("known", qty="1", price="10")],
        [fee("late-fee", "0.25", fill_id="not-in-window")],
    )
    assert result.fills[0].fee == D("0")
    assert result.unallocated_fee_ids == ("late-fee",)
    assert result.unallocated_fees == D("0.25")
    assert result.total_net_pnl == D("-0.25")


def test_deduplicates_by_activity_id_and_preserves_equal_timestamp_input_order():
    rows = [
        fill("later", qty="0.25", minute=2),
        fill("first-at-time", qty="0.5", minute=1),
        fill("second-at-time", qty="0.75", minute=1),
        fill("first-at-time", qty="0.5", minute=1),
    ]
    fees = [fee("fee-1", "0.01", fill_id="later"), fee("fee-1", "0.01", fill_id="later")]

    result = reconstruct(rows, fees)
    assert [item.activity_id for item in result.fills] == [
        "first-at-time",
        "second-at-time",
        "later",
    ]
    assert [item.fill.quantity for item in result.fills] == [D("0.5"), D("0.75"), D("0.25")]
    assert len(result.fee_activities) == 1
    assert result.total_fees == D("0.01")
    with pytest.raises(FrozenInstanceError):
        result.fills[0].fill.symbol = "OTHER"


def test_conflicting_duplicate_activity_id_fails():
    with pytest.raises(ActivityConflictError, match="conflicting"):
        reconstruct([fill("same", qty="1"), fill("same", qty="2")])

    with pytest.raises(ActivityConflictError, match="conflicting"):
        reconstruct([fill("same")], [fee("same", "1")])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("id", ""),
        ("symbol", " "),
        ("side", "hold"),
        ("qty", "0"),
        ("qty", "-1"),
        ("qty", "NaN"),
        ("price", "0"),
        ("price", "Infinity"),
        ("transaction_time", "not-a-time"),
        ("transaction_time", "2026-08-17T15:00:00"),  # no timezone: never assume UTC
        ("transaction_time", "2026-08-17"),  # no invented midnight timestamp
    ],
)
def test_malformed_fill_data_fails(field, value):
    row = fill("bad")
    row[field] = value
    with pytest.raises(MalformedActivityError):
        reconstruct([row])


@pytest.mark.parametrize("field", ["id", "symbol", "side", "qty", "price", "transaction_time"])
def test_missing_required_fill_data_fails(field):
    row = fill("missing")
    del row[field]
    with pytest.raises(MalformedActivityError):
        reconstruct([row])


@pytest.mark.parametrize(
    "row",
    [
        {"id": "fee", "timestamp": at(0)},
        {"id": "fee", "timestamp": at(0), "amount": "NaN"},
        {"id": "fee", "timestamp": at(0), "amount": "1", "net_amount": "-1"},
        {"id": "fee", "amount": "1"},
        {"id": "fee", "amount": "1", "timestamp": "2026-08-17T15:00:00"},
    ],
)
def test_malformed_fee_data_fails(row):
    with pytest.raises(MalformedActivityError):
        reconstruct([], [row])


def test_normalized_models_accept_fractional_decimal_and_utc_offset():
    from src.accounting import Fill

    raw = fill("fractional", qty="0.000001", price="12.345", minute=0)
    raw["transaction_time"] = "2026-08-17T11:00:00-04:00"
    normalized = Fill.from_activity(raw)
    assert normalized.quantity == D("0.000001")
    assert normalized.timestamp == datetime(2026, 8, 17, 15, 0, tzinfo=UTC)

    normalized_fee = FeeActivity.from_activity(
        fee("rebate", "0.01", amount_key="net_amount", symbol="ABC")
    )
    assert normalized_fee.amount == D("-0.01")


def test_empty_input_has_explicit_zero_totals():
    result = reconstruct([])
    assert result.fills == ()
    assert result.round_trips == ()
    assert result.open_positions == ()
    assert result.gross_realized_pnl == D("0")
    assert result.total_fees == D("0")
    assert result.total_net_pnl == D("0")
