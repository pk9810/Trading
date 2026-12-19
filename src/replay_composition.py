"""Application composition for production-style, read-only offline replay.

The pure research package deliberately cannot import this module's live-agent
 dependency graph. Callers use this factory at the application boundary; replay
 itself still receives only immutable local market records and cannot submit orders.
"""

from src.agents.monitor import decide_exit
from src.config import settings
from src.research.strategies import EntryCallable, TechnicalCoreStrategy


def production_technical_strategy(
    entry: EntryCallable,
    *,
    name: str = "technical-core-production",
    version: str | None = None,
) -> TechnicalCoreStrategy:
    """Inject the actual production exit evaluator and its configured hold time."""
    return TechnicalCoreStrategy(
        entry=entry,
        decide_exit=decide_exit,
        min_hold_seconds=settings.target_min_hold_seconds,
        name=name,
        version=version or settings.strategy_version,
    )


__all__ = ["production_technical_strategy"]
