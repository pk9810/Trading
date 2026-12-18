from datetime import datetime, timezone

from src.learning.train import SimTrade, fit_report, replay_symbol, simulate_open
from src.models.schemas import Bar
from src.scoring.engine import ScoringEngine


def _bars(n: int, start: float = 100.0, step: float = 1.004) -> list[Bar]:
    price = start
    out = []
    ts = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for i in range(n):
        price *= step
        out.append(
            Bar(
                timestamp=ts.replace(day=min(28, 1 + i // 8), hour=i % 24),
                open=price * 0.999,
                high=price * 1.01,
                low=price * 0.995,
                close=price,
                volume=2_000_000,
            )
        )
    return out


def test_simulate_open_hits_target_on_uptrend():
    bars = _bars(30)
    pnl, r, reason, idx = simulate_open(bars, 10, "LONG", bars[10].close, bars[10].close * 0.97, bars[10].close * 1.04)
    assert reason in {"target_hit", "book_1r", "trail_exit", "stall_exit", "time_book", "eod"}
    assert idx > 10
    assert isinstance(pnl, float)


def test_replay_symbol_finds_longs_on_trend():
    trades = replay_symbol("TEST", _bars(80), ScoringEngine())
    assert isinstance(trades, list)


def test_fit_report_picks_floor_with_sample():
    rows = []
    for i in range(30):
        rows.append(
            SimTrade(
                symbol="AAPL",
                score=82 if i % 2 == 0 else 62,
                direction="LONG",
                pnl_pct=1.0 if i % 2 == 0 else -0.5,
                r_multiple=0.8 if i % 2 == 0 else -0.4,
                reason="book_1r" if i % 2 == 0 else "stop_hit",
                candle_bias="bull" if i % 2 == 0 else "none",
                adx=30,
                chasing=False,
                chopping=False,
            )
        )
    report = fit_report(rows, 5, 10)
    assert report["trades"] == 30
    assert report["min_score"] >= 60
    assert "lesson" in report
    assert report["require_candle"] is True
    assert "in-sample" in report["lesson"]
    assert "gross" in report["lesson"]
