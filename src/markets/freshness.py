"""Freshness checks for market data used by the live decision pipeline."""

from datetime import UTC, datetime, timedelta

from src.markets.errors import MarketDataUnavailable
from src.models.schemas import Bar

# Bar timestamps identify the start of their interval. Allow one complete interval
# plus a feed-delay margin, while rejecting data from an earlier trading session.
MAX_ANALYSIS_BAR_AGE = {
    "15Min": timedelta(minutes=45),
    "1H": timedelta(hours=2),
    "4H": timedelta(hours=8),
    "1D": timedelta(days=2),
}
_FUTURE_TOLERANCE = timedelta(minutes=5)


def require_recent_bars(
    bars: list[Bar], timeframe: str = "1H", now: datetime | None = None
) -> None:
    """Fail closed when decision-stage bars are empty, naive, future, or stale."""
    if not bars:
        raise MarketDataUnavailable(f"No real {timeframe} bars available for analysis")
    max_age = MAX_ANALYSIS_BAR_AGE.get(timeframe)
    if max_age is None:
        raise MarketDataUnavailable(f"Unsupported analysis timeframe: {timeframe}")

    current = now or datetime.now(UTC)
    if current.tzinfo is None or current.utcoffset() is None:
        raise ValueError("Freshness check time must include a timezone")
    current = current.astimezone(UTC)

    timestamps = []
    for bar in bars:
        timestamp = bar.timestamp
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise MarketDataUnavailable("Analysis bar timestamp must include a timezone")
        timestamps.append(timestamp.astimezone(UTC))

    latest = max(timestamps)
    age = current - latest
    if age < -_FUTURE_TOLERANCE:
        raise MarketDataUnavailable(
            f"Latest {timeframe} analysis bar is in the future: {latest.isoformat()}"
        )
    if age > max_age:
        raise MarketDataUnavailable(
            f"Stale {timeframe} analysis bars: latest={latest.isoformat()}, "
            f"age={age}, maximum={max_age}"
        )
