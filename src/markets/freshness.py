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
_BAR_DURATION = {
    "15Min": timedelta(minutes=15),
    "1H": timedelta(hours=1),
    "4H": timedelta(hours=4),
    "1D": timedelta(days=1),
}
_FUTURE_TOLERANCE = timedelta(minutes=5)


def require_recent_bars(
    bars: list[Bar], timeframe: str = "1H", now: datetime | None = None
) -> list[Bar]:
    """Return fresh completed bars; never score an interval still in progress."""
    if not bars:
        raise MarketDataUnavailable(f"No real {timeframe} bars available for analysis")
    max_age = MAX_ANALYSIS_BAR_AGE.get(timeframe)
    duration = _BAR_DURATION.get(timeframe)
    if max_age is None or duration is None:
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
    if current - latest < -_FUTURE_TOLERANCE:
        raise MarketDataUnavailable(
            f"Latest {timeframe} analysis bar is in the future: {latest.isoformat()}"
        )

    completed = [
        bar
        for bar, timestamp in zip(bars, timestamps, strict=True)
        if timestamp + duration <= current
    ]
    if not completed:
        raise MarketDataUnavailable(f"No completed {timeframe} bars available for analysis")
    latest_completed = max(bar.timestamp for bar in completed).astimezone(UTC)
    age = current - latest_completed
    if age > max_age:
        raise MarketDataUnavailable(
            f"Stale {timeframe} analysis bars: latest={latest_completed.isoformat()}, "
            f"age={age}, maximum={max_age}"
        )
    return completed
