from datetime import date, datetime, time

from src.markets.alpaca.sessions import (
    NY_TZ,
    MarketSession,
    TradingDay,
    intraday_deadlines,
    session_at,
    trade_date_at,
)


def ny(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=NY_TZ)


def calendar(*rows: tuple[int, int, int, str, str]) -> dict[date, TradingDay]:
    return {
        date(year, month, day): TradingDay(
            time.fromisoformat(regular_open), time.fromisoformat(regular_close)
        )
        for year, month, day, regular_open, regular_close in rows
    }


def test_intraday_deadlines_use_normal_and_early_regular_closes():
    days = calendar(
        (2026, 12, 21, "09:30", "16:00"),
        (2026, 11, 27, "09:30", "13:00"),
    )

    assert intraday_deadlines(
        ny(2026, 12, 21, 14, 59),
        days,
        entry_minutes_before_close=60,
        liquidation_minutes_before_close=30,
    ) == (ny(2026, 12, 21, 15, 0), ny(2026, 12, 21, 15, 30))
    assert intraday_deadlines(
        ny(2026, 11, 27, 11, 59),
        days,
        entry_minutes_before_close=60,
        liquidation_minutes_before_close=30,
    ) == (ny(2026, 11, 27, 12, 0), ny(2026, 11, 27, 12, 30))
    assert intraday_deadlines(
        ny(2026, 12, 20, 12, 0),
        days,
        entry_minutes_before_close=60,
        liquidation_minutes_before_close=30,
    ) is None


def test_regular_extended_and_overnight_boundaries():
    days = calendar(
        (2026, 12, 17, "09:30", "16:00"),
        (2026, 12, 18, "09:30", "16:00"),
    )
    assert session_at(ny(2026, 12, 17, 3, 59), days) is MarketSession.OVERNIGHT
    assert session_at(ny(2026, 12, 17, 4, 0), days) is MarketSession.PRE_MARKET
    assert session_at(ny(2026, 12, 17, 9, 29), days) is MarketSession.PRE_MARKET
    assert session_at(ny(2026, 12, 17, 9, 30), days) is MarketSession.REGULAR
    assert session_at(ny(2026, 12, 17, 15, 59), days) is MarketSession.REGULAR
    assert session_at(ny(2026, 12, 17, 16, 0), days) is MarketSession.AFTER_HOURS
    assert session_at(ny(2026, 12, 17, 19, 59), days) is MarketSession.AFTER_HOURS
    assert session_at(ny(2026, 12, 17, 20, 0), days) is MarketSession.OVERNIGHT


def test_sunday_evening_opens_monday_trade_date():
    days = calendar((2026, 12, 21, "09:30", "16:00"))
    assert session_at(ny(2026, 12, 20, 19, 59), days) is MarketSession.CLOSED
    assert session_at(ny(2026, 12, 20, 20, 0), days) is MarketSession.OVERNIGHT
    assert session_at(ny(2026, 12, 21, 3, 59), days) is MarketSession.OVERNIGHT
    assert trade_date_at(ny(2026, 12, 20, 20, 0), days) == date(2026, 12, 21)
    assert trade_date_at(ny(2026, 12, 21, 3, 59), days) == date(2026, 12, 21)


def test_weekend_and_normal_friday_night_are_closed():
    days = calendar(
        (2026, 12, 18, "09:30", "16:00"),
        (2026, 12, 21, "09:30", "16:00"),
    )
    assert session_at(ny(2026, 12, 18, 20, 0), days) is MarketSession.CLOSED
    assert session_at(ny(2026, 12, 19, 3, 59), days) is MarketSession.CLOSED
    assert session_at(ny(2026, 12, 19, 12, 0), days) is MarketSession.CLOSED
    assert session_at(ny(2026, 12, 20, 12, 0), days) is MarketSession.CLOSED
    assert trade_date_at(ny(2026, 12, 18, 20, 0), days) is None


def test_full_holiday_suppresses_prior_session_and_resumes_on_holiday_evening():
    # US Thanksgiving: Thursday is a full holiday and Friday is a half-day.
    days = calendar(
        (2026, 11, 25, "09:30", "16:00"),
        (2026, 11, 27, "09:30", "13:00"),
        (2026, 11, 30, "09:30", "16:00"),
    )
    assert session_at(ny(2026, 11, 25, 20, 0), days) is MarketSession.CLOSED
    assert session_at(ny(2026, 11, 26, 3, 0), days) is MarketSession.CLOSED
    assert session_at(ny(2026, 11, 26, 12, 0), days) is MarketSession.CLOSED
    assert session_at(ny(2026, 11, 26, 20, 0), days) is MarketSession.OVERNIGHT
    assert session_at(ny(2026, 11, 27, 3, 59), days) is MarketSession.OVERNIGHT
    assert trade_date_at(ny(2026, 11, 26, 20, 0), days) == date(2026, 11, 27)


def test_monday_holiday_reopens_for_tuesday_on_monday_evening():
    days = calendar((2026, 12, 29, "09:30", "16:00"))
    assert session_at(ny(2026, 12, 27, 20, 0), days) is MarketSession.CLOSED
    assert session_at(ny(2026, 12, 28, 3, 0), days) is MarketSession.CLOSED
    assert session_at(ny(2026, 12, 28, 20, 0), days) is MarketSession.OVERNIGHT
    assert session_at(ny(2026, 12, 29, 3, 0), days) is MarketSession.OVERNIGHT
    assert trade_date_at(ny(2026, 12, 28, 20, 0), days) == date(2026, 12, 29)


def test_half_day_has_no_post_market_but_keeps_documented_overnight_exception():
    days = calendar(
        (2026, 11, 25, "09:30", "16:00"),
        (2026, 11, 27, "09:30", "13:00"),
        (2026, 11, 30, "09:30", "16:00"),
    )
    assert session_at(ny(2026, 11, 27, 12, 59), days) is MarketSession.REGULAR
    assert session_at(ny(2026, 11, 27, 13, 0), days) is MarketSession.CLOSED
    assert session_at(ny(2026, 11, 27, 16, 0), days) is MarketSession.CLOSED
    assert session_at(ny(2026, 11, 27, 20, 0), days) is MarketSession.OVERNIGHT
    assert session_at(ny(2026, 11, 28, 3, 59), days) is MarketSession.OVERNIGHT
    assert session_at(ny(2026, 11, 28, 4, 0), days) is MarketSession.CLOSED
    assert trade_date_at(ny(2026, 11, 27, 20, 0), days) == date(2026, 11, 30)
    assert trade_date_at(ny(2026, 11, 28, 3, 59), days) == date(2026, 11, 30)


def test_evening_overnight_belongs_to_next_trade_date():
    days = calendar(
        (2026, 12, 21, "09:30", "16:00"),
        (2026, 12, 22, "09:30", "16:00"),
    )
    assert trade_date_at(ny(2026, 12, 21, 15, 0), days) == date(2026, 12, 21)
    assert trade_date_at(ny(2026, 12, 21, 20, 0), days) == date(2026, 12, 22)
    assert trade_date_at(ny(2026, 12, 22, 3, 59), days) == date(2026, 12, 22)
