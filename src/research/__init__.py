"""Isolated, deterministic, offline US-equity research replay.

No module in this package imports live execution agents, broker adapters, or
network clients.  Public helpers operate on immutable local records only.
"""

from .data import MarketData, PointInTimeMarketData, in_memory_manifest, load_market_data
from .engine import ReplayResult, replay
from .models import (
    Bar,
    CorporateAction,
    Direction,
    EntryDecision,
    Quote,
    ReplayConfig,
    TradingSession,
    UniverseRecord,
)
from .strategies import SPYIntradayMomentumStrategy, TechnicalCoreStrategy

__all__ = [
    "Bar",
    "CorporateAction",
    "Direction",
    "EntryDecision",
    "MarketData",
    "PointInTimeMarketData",
    "Quote",
    "ReplayConfig",
    "ReplayResult",
    "SPYIntradayMomentumStrategy",
    "TechnicalCoreStrategy",
    "TradingSession",
    "UniverseRecord",
    "in_memory_manifest",
    "load_market_data",
    "replay",
]
