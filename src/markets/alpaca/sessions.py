"""Alpaca US-equity sessions, including holiday-aware 24/5 overnight trading."""

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from enum import Enum
from zoneinfo import ZoneInfo

NY_TZ = ZoneInfo("America/New_York")
FULL_REGULAR_CLOSE = time(16, 0)


class MarketSession(str, Enum):
    CLOSED = "closed"
    OVERNIGHT = "overnight"
    PRE_MARKET = "pre_market"
    REGULAR = "regular"
    AFTER_HOURS = "after_hours"

    @property
    def extended(self) -> bool:
        return self in {self.OVERNIGHT, self.PRE_MARKET, self.AFTER_HOURS}

    @property
    def data_feed(self) -> str:
        # The free plan provides indicative real-time overnight quotes through
        # this feed. Historical bars deliberately remain on the existing IEX feed.
        return "overnight" if self is self.OVERNIGHT else "iex"


@dataclass(frozen=True)
class TradingDay:
    regular_open: time
    regular_close: time


def parse_calendar(rows: list[dict]) -> dict[date, TradingDay]:
    days: dict[date, TradingDay] = {}
    for row in rows:
        try:
            day = date.fromisoformat(row["date"])
            days[day] = TradingDay(
                regular_open=time.fromisoformat(row["open"]),
                regular_close=time.fromisoformat(row["close"]),
            )
        except (KeyError, TypeError, ValueError):
            continue
    return days


def intraday_deadlines(
    now: datetime,
    days: dict[date, TradingDay],
    *,
    entry_minutes_before_close: int,
    liquidation_minutes_before_close: int,
) -> tuple[datetime, datetime] | None:
    """Return aware New York entry and liquidation cutoffs for the current session.

    Alpaca's calendar supplies the real close, so normal and early-close days use
    identical buffers without assuming that every regular session ends at 16:00.
    """
    if entry_minutes_before_close <= liquidation_minutes_before_close:
        raise ValueError("Entry cutoff must precede intraday liquidation")
    local = _local(now)
    trading_day = days.get(local.date())
    if trading_day is None:
        return None
    regular_close = datetime.combine(
        local.date(), trading_day.regular_close, tzinfo=NY_TZ
    )
    return (
        regular_close - timedelta(minutes=entry_minutes_before_close),
        regular_close - timedelta(minutes=liquidation_minutes_before_close),
    )


def _next_trading_day(start: date, days: dict[date, TradingDay]) -> date | None:
    # Look across a normal weekend or holiday weekend, but never infer beyond
    # the calendar range supplied by Alpaca.
    for offset in range(8):
        candidate = start + timedelta(days=offset)
        if candidate in days:
            return candidate
    return None


def _overnight_evening(day: date, days: dict[date, TradingDay]) -> bool:
    """Whether the 20:00 session starting on *day* runs until 04:00 next day."""
    following_day = day + timedelta(days=1)

    if day.weekday() in {0, 1, 2, 3, 6}:
        # Sunday evening opens Monday's trade date. Monday-Thursday evenings
        # require the following calendar day to trade. The current evening may
        # itself be a full holiday: Alpaca resumes on Thanksgiving evening for
        # Friday, while staying closed on Wednesday evening before the holiday.
        return following_day in days

    if day.weekday() == 4:
        # Ordinarily there is no Friday-night session. Alpaca explicitly runs
        # the full overnight session after a half-day (for example, the Friday
        # after US Thanksgiving), even though post-market trading does not run.
        trading_day = days.get(day)
        return bool(
            trading_day
            and trading_day.regular_close < FULL_REGULAR_CLOSE
            and _next_trading_day(following_day, days)
        )

    return False


def _local(now: datetime) -> datetime:
    if now.tzinfo is None:
        now = now.replace(tzinfo=NY_TZ)
    return now.astimezone(NY_TZ)


def session_at(now: datetime, days: dict[date, TradingDay]) -> MarketSession:
    local = _local(now)
    day = local.date()
    current = local.time()

    if current < time(4, 0):
        previous_evening = day - timedelta(days=1)
        if _overnight_evening(previous_evening, days) and (
            day in days or day.weekday() == 5
        ):
            # Saturday morning is possible only after the documented half-day
            # Friday exception; _overnight_evening rejects ordinary Fridays.
            return MarketSession.OVERNIGHT
        return MarketSession.CLOSED

    trading_day = days.get(day)
    if trading_day:
        if time(4, 0) <= current < trading_day.regular_open:
            return MarketSession.PRE_MARKET
        if trading_day.regular_open <= current < trading_day.regular_close:
            return MarketSession.REGULAR
        # Half-days have no post-market session, but retain their documented
        # overnight session. Full days run post-market until 20:00 ET.
        if (
            trading_day.regular_close >= FULL_REGULAR_CLOSE
            and trading_day.regular_close <= current < time(20, 0)
        ):
            return MarketSession.AFTER_HOURS

    if time(20, 0) <= current and _overnight_evening(day, days):
        return MarketSession.OVERNIGHT
    return MarketSession.CLOSED


def trade_date_at(now: datetime, days: dict[date, TradingDay]) -> date | None:
    """Return Alpaca's trade date, which starts at 20:00 ET for overnight fills."""
    local = _local(now)
    session = session_at(local, days)
    if session is MarketSession.CLOSED:
        return None
    if session is MarketSession.OVERNIGHT:
        start = local.date() if local.time() < time(4, 0) else local.date() + timedelta(days=1)
        return _next_trading_day(start, days)
    return local.date()
