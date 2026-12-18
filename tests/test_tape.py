from datetime import datetime, timezone

import pytest

from src.models.schemas import Bar
from src.scoring.tape import (
    adx,
    bollinger,
    efficiency_ratio,
    fib_retracement,
    money_flow_index,
    read_candle,
    read_tape,
    stochastic,
    swing_points,
)


def _bars(n: int, start: float = 100.0, step: float = 1.01, vol: float = 1_000_000) -> list[Bar]:
    price = start
    out = []
    for _ in range(n):
        price *= step
        out.append(
            Bar(
                timestamp=datetime.now(timezone.utc),
                open=price * 0.999,
                high=price * 1.01,
                low=price * 0.99,
                close=price,
                volume=vol,
            )
        )
    return out


def test_efficiency_is_high_on_straight_trend():
    closes = [100 + i for i in range(30)]
    assert efficiency_ratio(closes, 20) > 0.8


def test_efficiency_is_low_on_chop():
    closes = [100 + (5 if i % 2 == 0 else -5) for i in range(30)]
    assert efficiency_ratio(closes, 20) < 0.3


def test_swing_points_find_higher_highs():
    high = [10, 12, 11, 14, 13, 16, 15, 18, 17]
    low = [9, 10, 9.5, 12, 11.5, 14, 13.5, 16, 15.5]
    s = swing_points(high, low, lookback=1)
    assert s["structure"] in {"uptrend", "range"}
    assert s["swing_high"] >= s["prev_high"] or s["hh"]


def test_read_tape_marks_vertical_move_as_chase():
    bars = []
    price = 100.0
    for i in range(40):
        price *= 1.05
        bars.append(
            Bar(
                timestamp=datetime.now(timezone.utc),
                open=price * 0.99,
                high=price * 1.02,
                low=price * 0.98,
                close=price,
                volume=1_000_000,
            )
        )
    tape = read_tape(bars)
    assert tape["chasing"] is True or tape["ext_ma_atr"] >= 1.5
    assert tape["structure"] in {"uptrend", "range"}


def test_hammer_is_bullish_rejection():
    c = read_candle(
        [100, 99],
        [101, 100],
        [98, 94],
        [99, 99.4],
    )
    assert c["candle"] == "hammer"
    assert c["candle_bias"] == "bull"
    assert c["rejection_low"] is True


def test_shooting_star_is_bearish_rejection():
    c = read_candle(
        [100, 101],
        [102, 107],
        [99, 100.2],
        [101, 100.6],
    )
    assert c["candle"] == "shooting_star"
    assert c["candle_bias"] == "bear"


def test_bullish_engulfing_swallows_prior_red():
    c = read_candle(
        [100, 96],
        [101, 102],
        [97, 95.5],
        [97.5, 101.5],
    )
    assert c["candle"] == "bullish_engulfing"
    assert c["candle_bias"] == "bull"


def test_inside_bar_is_compression():
    c = read_candle(
        [100, 100.2],
        [104, 102],
        [96, 98],
        [101, 100.5],
    )
    assert c["candle"] == "inside_bar"
    assert c["candle_bias"] == "none"


def test_adx_is_high_on_a_trend_and_low_on_chop():
    trend = _bars(60, step=1.012)
    chop_price = 100.0
    chop = []
    for i in range(60):
        chop_price = 100 + (4 if i % 2 == 0 else -4)
        chop.append(
            Bar(
                timestamp=datetime.now(timezone.utc),
                open=chop_price,
                high=chop_price + 0.5,
                low=chop_price - 0.5,
                close=chop_price,
                volume=1_000_000,
            )
        )
    t = adx([b.high for b in trend], [b.low for b in trend], [b.close for b in trend])
    c = adx([b.high for b in chop], [b.low for b in chop], [b.close for b in chop])
    assert t["adx_ready"] is True
    assert t["adx"] > c["adx"]
    assert t["plus_di"] > t["minus_di"]


def test_bollinger_marks_outside_upper_band():
    closes = [100.0] * 20 + [130.0]
    bb = bollinger(closes)
    assert bb["pct_b"] > 1.0
    assert bb["bb_upper"] is not None


def test_stochastic_is_high_at_range_highs():
    high = list(range(20, 50))
    low = [h - 2 for h in high]
    close = high[:]
    s = stochastic(high, low, close)
    assert s["stoch_k"] >= 80


def test_mfi_rises_when_up_bars_have_volume():
    n = 30
    high = [100 + i for i in range(n)]
    low = [99 + i for i in range(n)]
    close = [99.5 + i for i in range(n)]
    volume = [2_000_000] * n
    assert money_flow_index(high, low, close, volume) > 70


def test_fib_value_zone_is_mid_swing():
    fib = fib_retracement(105, 110, 100)
    assert fib["fib_value"] is True
    assert fib["fib_zone"] in {"38", "50", "62", "value"}


def test_read_tape_exposes_new_indicators():
    tape = read_tape(_bars(50, step=1.008))
    for key in (
        "adx",
        "plus_di",
        "minus_di",
        "pct_b",
        "stoch_k",
        "mfi",
        "cmf",
        "fib_zone",
        "ema9",
        "rsi_div",
        "donchian_pos",
    ):
        assert key in tape
    assert tape["adx_ready"] is True
    assert tape["bar_vol"] > 0
    assert tape["ann_vol"] == pytest.approx(tape["bar_vol"] * (252 ** 0.5))
