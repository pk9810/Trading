"""US-equity market registry tests."""

import pytest

from src.markets.registry import MarketRegistry
from src.models.schemas import MarketType


def test_us_equity_is_the_only_enabled_market():
    registry = MarketRegistry()
    assert registry.enabled_markets() == [MarketType.US_EQUITY]
    assert registry.get(MarketType.US_EQUITY) is not None


def test_unknown_market_raises():
    registry = MarketRegistry()
    with pytest.raises(KeyError):
        registry.get("unsupported")
