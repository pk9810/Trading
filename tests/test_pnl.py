from datetime import UTC, datetime

from src.accounting import reconstruct
from src.api.pnl import ny_period_starts, summarize_ledger_pnls


def fill(activity_id, symbol, side, qty, price, timestamp):
    return {
        "activity_type": "FILL",
        "id": activity_id,
        "symbol": symbol,
        "side": side,
        "qty": str(qty),
        "price": str(price),
        "transaction_time": timestamp,
    }


def test_period_boundaries_use_new_york_calendar():
    now = datetime(2026, 8, 17, 15, 0, tzinfo=UTC)

    day_start, month_start = ny_period_starts(now)

    assert day_start == datetime(2026, 8, 17, 4, 0)
    assert month_start == datetime(2026, 8, 1, 4, 0)


def test_daily_and_monthly_pnl_uses_actual_exits_and_dated_fees():
    rows = [
        fill("ty-entry", "TY", "buy", 104, "36.25", "2026-08-17T15:15:00Z"),
        fill("ty-exit", "TY", "sell", 104, "35.92", "2026-08-17T15:16:00Z"),
        fill("tg-entry", "TG", "buy", 100, "8.06", "2026-08-17T15:40:00Z"),
        fill("tg-exit", "TG", "sell", 100, "7.99", "2026-08-17T15:50:00Z"),
        fill("old-entry", "OLD", "buy", 2, 20, "2026-08-03T14:00:00Z"),
        fill("old-exit", "OLD", "sell", 2, 15, "2026-08-03T15:00:00Z"),
    ]
    fees = [
        {
            "activity_type": "FEE",
            "id": "daily-fee",
            "net_amount": "-0.10",
            "transaction_time": "2026-08-17T15:51:00Z",
        }
    ]
    ledger = reconstruct(rows, fees)
    now = datetime(2026, 8, 17, 16, 0, tzinfo=UTC)
    day_start, month_start = ny_period_starts(now)

    result = summarize_ledger_pnls(ledger, day_start, month_start, unrealized=-27.09)

    assert result["daily"]["gross_realized"] == -41.32
    assert result["daily"]["fees"] == 0.10
    assert result["daily"]["net"] == -41.42
    assert result["daily"]["losses"] == 2
    assert result["monthly"]["gross_realized"] == -51.32
    assert result["monthly"]["net"] == -51.42
    assert result["monthly"]["losses"] == 3
    # Open-position marks remain explicit and never change realized buckets.
    assert result["unrealized"] == -27.09
    assert result["accounting"] == "actual_exit_fills_and_dated_fees"


def test_broker_equity_change_is_not_used_to_align_trade_pnl():
    ledger = reconstruct(
        [
            fill("entry", "ABC", "buy", 1, 100, "2026-08-17T15:00:00Z"),
            fill("exit", "ABC", "sell", 1, 101, "2026-08-17T15:01:00Z"),
        ]
    )
    day_start, month_start = ny_period_starts(
        datetime(2026, 8, 17, 16, 0, tzinfo=UTC)
    )

    result = summarize_ledger_pnls(ledger, day_start, month_start, unrealized=250)

    assert result["daily"]["net"] == 1.0
    assert result["monthly"]["net"] == 1.0
    assert result["unrealized"] == 250.0
    assert "broker_daily_change" not in result
