from src.config import settings
from src.markets.alpaca.adapter import AlpacaAdapter
from src.markets.base import MarketAdapter
from src.models.schemas import MarketType


class MarketRegistry:
    def __init__(self) -> None:
        self._adapters: dict[MarketType, MarketAdapter] = {
            MarketType.US_EQUITY: AlpacaAdapter(),
        }
        if settings.enable_crypto:
            from src.markets.binance.adapter import BinanceAdapter

            self._adapters[MarketType.CRYPTO] = BinanceAdapter()

    def get(self, market: MarketType) -> MarketAdapter:
        if market not in self._adapters:
            raise KeyError(f"Market {market.value} is not enabled")
        return self._adapters[market]

    def all(self) -> list[MarketAdapter]:
        return list(self._adapters.values())

    def enabled_markets(self) -> list[MarketType]:
        return list(self._adapters.keys())

    async def close_all(self) -> None:
        for adapter in self._adapters.values():
            await adapter.close()
