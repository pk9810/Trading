"""Market registry tests."""

from src.config import settings
from src.markets.registry import MarketRegistry
from src.models.schemas import MarketType


def test_crypto_disabled_by_default(monkeypatch):
    monkeypatch.setattr(settings, "enable_crypto", False)
    registry = MarketRegistry()
    assert registry.enabled_markets() == [MarketType.US_EQUITY]
    assert MarketType.CRYPTO not in registry.enabled_markets()


def test_crypto_enabled_when_flag_set(monkeypatch):
    monkeypatch.setattr(settings, "enable_crypto", True)
    registry = MarketRegistry()
    assert MarketType.US_EQUITY in registry.enabled_markets()
    assert MarketType.CRYPTO in registry.enabled_markets()


def test_get_disabled_market_raises(monkeypatch):
    monkeypatch.setattr(settings, "enable_crypto", False)
    registry = MarketRegistry()
    try:
        registry.get(MarketType.CRYPTO)
        raised = False
    except KeyError:
        raised = True
    assert raised
