from abc import ABC, abstractmethod
from datetime import datetime

from src.models.schemas import Bar, MarketType, OrderRequest, OrderResult, Position, Quote, SymbolMeta


class MarketDataProvider(ABC):
    @abstractmethod
    async def get_quote(self, symbol: str) -> Quote:
        ...

    @abstractmethod
    async def get_bars(
        self, symbol: str, timeframe: str = "1H", limit: int = 200
    ) -> list[Bar]:
        ...

    @abstractmethod
    async def get_universe(self) -> list[SymbolMeta]:
        ...

    @abstractmethod
    def is_market_open(self) -> bool:
        ...


class BrokerAdapter(ABC):
    @abstractmethod
    async def get_equity(self) -> float:
        ...

    @abstractmethod
    async def place_order(self, order: OrderRequest) -> OrderResult:
        ...

    @abstractmethod
    async def get_positions(self) -> list[Position]:
        ...

    @abstractmethod
    async def close_position(self, symbol: str) -> OrderResult:
        ...


class MarketAdapter(MarketDataProvider, BrokerAdapter, ABC):
    market_type: MarketType

    @abstractmethod
    async def scan_market(self) -> list[Quote]:
        ...
