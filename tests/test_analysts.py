from datetime import datetime, timezone

from src.agents.analysts.common import headline_sentiment
from src.agents.analysts.fundamental import FundamentalAnalyst
from src.agents.analysts.news import NewsAnalyst
from src.agents.analysts.quant import QuantAnalyst
from src.agents.analysts.technical import TechnicalAnalyst
from src.models.schemas import Bar


def _bars(n: int = 40, start: float = 100.0, step: float = 1.002) -> list[Bar]:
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
                volume=1_000_000,
            )
        )
    return out


def test_news_sentiment_upgrade_is_bullish():
    score = headline_sentiment(["Acme beats estimates, raises guidance, shares surge"])
    assert score > 0


def test_news_sentiment_miss_is_bearish():
    score = headline_sentiment(["Acme misses, cuts outlook after lawsuit"])
    assert score < 0


def test_news_analyst_empty_tape():
    report = NewsAnalyst().analyze("AAPL", [])
    assert report.role == "news"
    assert report.stance == "neutral"


def test_news_analyst_uses_headlines():
    report = NewsAnalyst().analyze(
        "AAPL",
        [{"headline": "Apple beats, upgrade to buy", "summary": "Record profit"}],
    )
    assert report.stance == "bullish"
    assert report.headlines


def test_fundamental_flags_dilution():
    report = FundamentalAnalyst().analyze(
        "XYZ",
        [{"headline": "XYZ announces dilution and debt raise", "summary": ""}],
        "Technology",
    )
    assert report.role == "fundamental"
    assert report.stance == "bearish"


def test_technical_uptrend_stack():
    report = TechnicalAnalyst().analyze(
        "AAPL",
        _bars(),
        {"direction": "LONG", "scores": {"trend": 25}},
    )
    assert report.role == "technical"
    assert report.stance in {"bullish", "neutral"}


def test_quant_computes_rr():
    report = QuantAnalyst().analyze(
        "AAPL",
        _bars(),
        {"levels": {"entry": 100, "stop": 95, "target": 110}},
    )
    assert report.role == "quant"
    assert "R:R" in report.summary
    assert any("ATR" in p for p in report.points)
    assert any("Money flow" in p for p in report.points)
    assert any("ADX" in p for p in report.points)
    assert any("per bar" in p for p in report.points)
    assert not any("after costs" in p for p in report.points)
    assert len(report.points) >= 4


def test_technical_flags_chop_and_chase():
    chop = []
    price = 100.0
    for i in range(40):
        price = 100 + (4 if i % 2 == 0 else -4)
        chop.append(
            Bar(
                timestamp=datetime.now(timezone.utc),
                open=price,
                high=price + 0.5,
                low=price - 0.5,
                close=price,
                volume=1_000_000,
            )
        )
    report = TechnicalAnalyst().analyze("CHOP", chop, {"direction": "LONG", "scores": {"trend": 8}})
    assert report.stance == "bearish"
    assert any("Chop" in p or "efficiency" in p.lower() for p in report.points)

    rocket = _bars(40, start=100.0, step=1.04)
    report = TechnicalAnalyst().analyze(
        "CHASE",
        rocket,
        {"direction": "LONG", "scores": {"trend": 25, "momentum": 6}},
    )
    assert report.stance == "bearish"
    assert any("Chase" in p or "structure" in p.lower() for p in report.points)


def test_technical_includes_range_and_plan():
    report = TechnicalAnalyst().analyze(
        "AAPL",
        _bars(),
        {
            "direction": "LONG",
            "scores": {"trend": 25, "momentum": 18},
            "levels": {"entry": 100, "stop": 97, "target": 104.5},
        },
    )
    assert any("20-bar range" in p for p in report.points)
    assert any("plan:" in p for p in report.points)
    assert any("ADX" in p or "ADX" in report.summary for p in report.points)
    assert any("Momentum:" in p for p in report.points)
    assert "ADX" in report.summary


def test_technical_reads_last_candle():
    bars = _bars()
    # Force a shooting star on the last bar
    last = bars[-1]
    bars[-1] = Bar(
        timestamp=last.timestamp,
        open=last.close * 0.999,
        high=last.close * 1.04,
        low=last.close * 0.998,
        close=last.close * 0.9995,
        volume=last.volume,
    )
    report = TechnicalAnalyst().analyze(
        "AAPL",
        bars,
        {"direction": "LONG", "scores": {"trend": 25, "momentum": 18}},
    )
    assert any("Candle:" in p for p in report.points)
    assert "candle" in report.summary.lower()


def test_news_points_include_sentiment_and_story():
    report = NewsAnalyst().analyze(
        "AAPL",
        [{"headline": "Apple beats, upgrade to buy", "summary": "Record profit", "source": "Reuters"}],
    )
    assert any("Sentiment" in p for p in report.points)
    assert any("Reuters" in p for p in report.points)
