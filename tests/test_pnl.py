from datetime import datetime, timezone
from types import SimpleNamespace

from src.api.pnl import (
    align_net,
    apply_unrealized,
    coalesce_symbol_pnls,
    dollar_pnl,
    ny_period_starts,
    round_trip_pnls,
    split_profit_loss,
    summarize_fill_pnls,
    summarize_pnl,
)


def test_long_profit_and_short_loss():
    assert dollar_pnl(100, 110, 10, "LONG") == 100.0
    assert dollar_pnl(100, 90, 10, "SHORT") == 100.0
    assert dollar_pnl(100, 110, 10, "SHORT") == -100.0


def test_falls_back_to_pnl_pct():
    assert dollar_pnl(50, None, 20, "LONG", pnl_pct=2.0) == 20.0


def test_split_profit_loss():
    out = split_profit_loss([120.0, -40.0, 10.0, 0.0])
    assert out["profit"] == 130.0
    assert out["loss"] == 40.0
    assert out["net"] == 90.0
    assert out["wins"] == 2
    assert out["losses"] == 1


def test_summarize_daily_and_monthly():
    now = datetime(2026, 8, 17, 15, 0, tzinfo=timezone.utc)
    day_start, month_start = ny_period_starts(now)
    assert month_start < day_start

    trades = [
        SimpleNamespace(
            symbol="WIN",
            direction="LONG",
            entry_price=10.0,
            quantity=5.0,
            status="closed",
            exit_price=12.0,
            pnl_pct=20.0,
            closed_at=datetime(2026, 8, 17, 14, 0),
        ),
        SimpleNamespace(
            symbol="LOSS",
            direction="LONG",
            entry_price=20.0,
            quantity=2.0,
            status="closed",
            exit_price=15.0,
            pnl_pct=-25.0,
            closed_at=datetime(2026, 8, 3, 12, 0),
        ),
        SimpleNamespace(
            symbol="OPEN",
            direction="LONG",
            entry_price=30.0,
            quantity=3.0,
            status="open",
            exit_price=None,
            pnl_pct=None,
            closed_at=None,
        ),
    ]
    result = summarize_pnl(trades, quotes={"OPEN": 32.0}, now=now)
    assert result["daily"]["profit"] == 10.0 + 6.0  # closed win today + open
    assert result["daily"]["loss"] == 0.0
    assert result["monthly"]["profit"] == 16.0
    assert result["monthly"]["loss"] == 10.0  # Aug 3 loser
    assert result["unrealized"] == 6.0


def test_round_trip_matches_alpaca_ty_loss():
    fills = [
        {"symbol": "TY", "side": "buy", "qty": 104, "price": 36.25, "time": datetime(2026, 8, 17, 15, 15)},
        {"symbol": "TY", "side": "sell", "qty": 104, "price": 35.92, "time": datetime(2026, 8, 17, 15, 16)},
    ]
    trips = round_trip_pnls(fills)
    assert round(sum(t[1] for t in trips), 2) == -34.32
    now = datetime(2026, 8, 17, 16, 0, tzinfo=timezone.utc)
    day_start, month_start = ny_period_starts(now)
    out = summarize_fill_pnls(trips, day_start, month_start)
    assert out["daily"]["profit"] == 0
    assert out["daily"]["loss"] == 34.32
    assert out["daily"]["net"] == -34.32


def test_align_net_uses_broker_daily_change():
    aligned = align_net(
        {"profit": 0, "loss": 0, "net": 0, "wins": 0, "losses": 0, "trades": 0},
        -34.32,
    )
    assert aligned["net"] == -34.32
    assert aligned["loss"] == 34.32
    assert aligned["profit"] == 0
    assert aligned["losses"] == 1


def test_coalesce_keeps_separate_round_trips():
    ts1 = datetime(2026, 8, 17, 15, 16)
    ts2 = datetime(2026, 8, 17, 15, 50)
    trips = [(ts1, -34.32, "TY"), (ts2, -12.10, "TY"), (ts2, -1.02, "TY")]
    out = coalesce_symbol_pnls(trips)
    assert len(out) == 2
    by_minute = {t[0].minute: t[1] for t in out}
    assert by_minute[16] == -34.32
    assert by_minute[50] == -13.12


def test_monthly_includes_unrealized_so_nets_match_on_same_day():
    fills = [
        {"symbol": "TY", "side": "buy", "qty": 104, "price": 36.25, "time": datetime(2026, 8, 17, 15, 15)},
        {"symbol": "TY", "side": "sell", "qty": 104, "price": 35.92, "time": datetime(2026, 8, 17, 15, 16)},
        {"symbol": "TG", "side": "buy", "qty": 100, "price": 8.06, "time": datetime(2026, 8, 17, 15, 40)},
        {"symbol": "TG", "side": "sell", "qty": 100, "price": 7.99, "time": datetime(2026, 8, 17, 15, 50)},
    ]
    trips = round_trip_pnls(fills)
    now = datetime(2026, 8, 17, 16, 0, tzinfo=timezone.utc)
    day_start, month_start = ny_period_starts(now)
    out = summarize_fill_pnls(trips, day_start, month_start, unrealized=-27.09)
    assert out["daily"]["net"] == out["monthly"]["net"]
    assert out["daily"]["losses"] == 2
    assert out["unrealized"] == -27.09
    assert out["monthly"]["net"] == round(-34.32 + -7.0 + -27.09, 2)


def test_apply_unrealized_adds_open_loss():
    out = apply_unrealized({"profit": 0, "loss": 279.07, "net": -279.07, "wins": 0, "losses": 4, "trades": 4}, -27.09)
    assert out["loss"] == 306.16
    assert out["net"] == -306.16
    assert out["losses"] == 4
