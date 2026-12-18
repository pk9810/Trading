from datetime import UTC, datetime, timedelta

from src.agents.backtest import BacktestAgent
from src.models.schemas import Bar, TradeDirection


def historical_bars(count: int = 100) -> list[Bar]:
    start = datetime(2026, 8, 17, 14, 0, tzinfo=UTC)
    bars = []
    for index in range(count):
        price = 100.0 + index * 0.1
        bars.append(
            Bar(
                timestamp=start + timedelta(hours=index),
                open=price,
                high=price * 1.01,
                low=price * 0.99,
                close=price,
                volume=1_000_000,
            )
        )
    return bars


def test_backtest_is_a_chronological_data_integrity_gate_only():
    agent = BacktestAgent(None, None)

    result = agent._run_backtest(
        historical_bars(),
        entry=100,
        stop=95,
        target=110,
        direction=TradeDirection.LONG.value,
    )

    assert result.sample_size == 100
    assert result.passed is True
    assert result.win_rate is None
    assert result.expectancy is None
    assert result.max_drawdown is None
    assert result.avg_r is None
    assert "PASS (not profitability or expectancy evidence)" in result.memo
    assert "No win rate or expectancy is inferred" in result.memo


def test_backtest_rejects_non_chronological_history():
    agent = BacktestAgent(None, None)
    bars = historical_bars()
    bars[50], bars[51] = bars[51], bars[50]

    result = agent._run_backtest(bars, 100, 95, 110, TradeDirection.LONG.value)

    assert result.passed is False
    assert "non-chronological" in result.memo
    assert result.sample_size == 100


def test_backtest_rejects_naive_timestamps():
    agent = BacktestAgent(None, None)
    bars = historical_bars()
    bars[0].timestamp = bars[0].timestamp.replace(tzinfo=None)

    result = agent._run_backtest(bars, 100, 95, 110, TradeDirection.LONG.value)

    assert result.passed is False
    assert "Malformed or non-chronological" in result.memo


def test_backtest_rejects_insufficient_history():
    agent = BacktestAgent(None, None)

    result = agent._run_backtest(
        historical_bars(29), 100, 95, 110, TradeDirection.LONG.value
    )

    assert result.passed is False
    assert "Insufficient real historical bars" in result.memo
