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
