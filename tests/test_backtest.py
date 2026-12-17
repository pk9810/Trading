import pytest

from src.agents.backtest import BacktestAgent
from src.models.schemas import TradeDirection


def test_backtest_generates_result():
    from datetime import datetime, timezone

    from src.models.schemas import Bar

    agent = BacktestAgent(None, None)
    bars = []
    price = 100.0
    for i in range(100):
        price *= 1.001
        bars.append(
            Bar(
                timestamp=datetime.now(timezone.utc),
                open=price,
                high=price * 1.01,
                low=price * 0.99,
                close=price,
                volume=1_000_000,
            )
        )

    result = agent._run_backtest(bars, entry=100, stop=95, target=110, direction=TradeDirection.LONG.value)
    assert result.sample_size > 0
    assert result.passed is True
    assert result.win_rate >= 30
