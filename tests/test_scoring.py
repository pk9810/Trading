import pytest

from src.models.schemas import Bar, FactorScores, SetupLevels, TradeDirection
from src.scoring.engine import ScoringEngine


def make_bars(n: int = 50, trend: str = "up") -> list[Bar]:
    from datetime import datetime, timezone

    bars = []
    price = 100.0
    for i in range(n):
        if trend == "up":
            price *= 1.002
        else:
            price *= 0.998
        bars.append(
            Bar(
                timestamp=datetime.now(timezone.utc),
                open=price * 0.999,
                high=price * 1.005,
                low=price * 0.995,
                close=price,
                volume=1_000_000 + i * 5000,
            )
        )
    return bars


def test_scoring_engine_uptrend():
    engine = ScoringEngine()
    bars = make_bars(50, "up")
    setup = engine.score("TEST", bars)
    assert setup.scores.total > 0
    assert setup.direction == TradeDirection.LONG
    assert setup.levels.risk_reward >= 1.0


def test_setup_levels_rr():
    levels = SetupLevels(entry=100, stop=95, target=110)
    assert levels.risk_reward == 2.0


def test_factor_scores_total():
    scores = FactorScores(trend=20, momentum=20, volume=20, catalyst=10, risk=8)
    assert scores.total == 78


def test_chop_does_not_score_as_a_trend():
    from datetime import datetime, timezone

    bars = []
    for i in range(50):
        price = 100 + (3 if i % 2 == 0 else -3)
        bars.append(
            Bar(
                timestamp=datetime.now(timezone.utc),
                open=price,
                high=price + 0.4,
                low=price - 0.4,
                close=price,
                volume=1_000_000,
            )
        )
    setup = ScoringEngine().score("CHOP", bars)
    assert setup.scores.trend <= 12
    assert setup.scores.total < 70


def test_stop_sits_beyond_structure_on_uptrend():
    bars = make_bars(50, "up")
    setup = ScoringEngine().score("TEST", bars)
    assert setup.direction == TradeDirection.LONG
    assert setup.levels.stop < setup.levels.entry < setup.levels.target


def test_scoring_memo_mentions_adx():
    setup = ScoringEngine().score("TEST", make_bars(60, "up"))
    assert "ADX" in setup.memo or "structure=" in setup.memo


def _mirrored_tape(direction: TradeDirection) -> dict:
    is_long = direction == TradeDirection.LONG
    return {
        "bars": 60,
        "last": 100.0,
        "ma20": 98.0 if is_long else 102.0,
        "ma50": 96.0 if is_long else 104.0,
        "ema9": 99.0 if is_long else 101.0,
        "ema21": 98.0 if is_long else 102.0,
        "structure": "uptrend" if is_long else "downtrend",
        "chopping": False,
        "chasing": False,
        "adx": 30.0,
        "di_bull": is_long,
        "di_bear": not is_long,
        "candle_bias": "bull" if is_long else "bear",
        "candle": "bullish_engulfing" if is_long else "bearish_engulfing",
        "stoch_k": 40.0 if is_long else 60.0,
        "mfi": 50.0,
        "rsi_div": "none",
        "rsi": 50.0,
        "roc": 1.0 if is_long else -1.0,
        "macd": 1.0 if is_long else -1.0,
        "macd_rising": is_long,
        "pullback_long": is_long,
        "pullback_short": not is_long,
        "fib_value": None,
        "fib_zone": "none",
        "rel_vol": 1.5,
        "vol_rising": True,
        "pct_from_high": -0.2 if is_long else -5.0,
        "pct_from_low": 5.0 if is_long else 0.2,
        "cmf": 0.2 if is_long else -0.2,
        "atr": 2.0,
        "swing_low": 98.0 if is_long else 96.0,
        "swing_high": 104.0 if is_long else 102.0,
        "bb_squeeze": False,
    }


def _score_tape(monkeypatch, tape: dict):
    monkeypatch.setattr("src.scoring.engine.read_tape", lambda _bars: tape)
    return ScoringEngine().score("TEST", make_bars(20))


def test_mirrored_bullish_and_bearish_structures_receive_equal_scores(monkeypatch):
    long_setup = _score_tape(monkeypatch, _mirrored_tape(TradeDirection.LONG))
    short_setup = _score_tape(monkeypatch, _mirrored_tape(TradeDirection.SHORT))

    assert long_setup.direction == TradeDirection.LONG
    assert short_setup.direction == TradeDirection.SHORT
    assert long_setup.context["directional"] is True
    assert short_setup.context["directional"] is True
    assert long_setup.scores.model_dump() == short_setup.scores.model_dump()
    assert long_setup.scores.total == short_setup.scores.total == 88
    assert long_setup.levels.stop < long_setup.levels.entry < long_setup.levels.target
    assert short_setup.levels.target < short_setup.levels.entry < short_setup.levels.stop
    assert long_setup.levels.entry - long_setup.levels.stop == pytest.approx(
        short_setup.levels.stop - short_setup.levels.entry
    )
    assert long_setup.levels.target - long_setup.levels.entry == pytest.approx(
        short_setup.levels.entry - short_setup.levels.target
    )


def test_directional_factor_penalties_are_symmetric(monkeypatch):
    scenarios = [
        ({"di_bear": True}, {"di_bull": True}),
        (
            {"candle": "shooting_star", "rsi_div": "bear"},
            {"candle": "hammer", "rsi_div": "bull"},
        ),
        (
            {"pullback_long": False, "stoch_k": 90.0, "mfi": 90.0},
            {"pullback_short": False, "stoch_k": 10.0, "mfi": 10.0},
        ),
        ({"cmf": -0.2}, {"cmf": 0.2}),
        ({"chasing": True}, {"chasing": True}),
    ]
    for long_changes, short_changes in scenarios:
        long_tape = _mirrored_tape(TradeDirection.LONG) | long_changes
        short_tape = _mirrored_tape(TradeDirection.SHORT) | short_changes
        long_setup = _score_tape(monkeypatch, long_tape)
        short_setup = _score_tape(monkeypatch, short_tape)
        assert long_setup.scores.model_dump() == short_setup.scores.model_dump()
        assert long_setup.context["directional"] == short_setup.context["directional"]


def test_choppy_structure_cannot_become_a_contrarian_short(monkeypatch):
    tape = _mirrored_tape(TradeDirection.LONG) | {"chopping": True}
    setup = _score_tape(monkeypatch, tape)

    assert setup.direction == TradeDirection.LONG
    assert setup.context["directional"] is False
    assert setup.scores.total >= 55
    assert "no directional setup" in setup.memo
