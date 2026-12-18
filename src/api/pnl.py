"""Reporting helpers for authoritative broker-fill accounting.

This module deliberately has no database-estimate, quote-forced, current-time,
or broker-equity-alignment fallback. Missing broker data is handled by the API
as unavailable rather than converted into a synthetic PnL value.
"""

from datetime import UTC, datetime
from decimal import Decimal
from zoneinfo import ZoneInfo

NY_TZ = ZoneInfo("America/New_York")
ZERO = Decimal(0)


def ny_period_starts(now: datetime | None = None) -> tuple[datetime, datetime]:
    """Return naive UTC boundaries for the New York calendar day and month."""
    stamp = now or datetime.now(UTC)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=UTC)
    ny = stamp.astimezone(NY_TZ)
    day_start = ny.replace(hour=0, minute=0, second=0, microsecond=0)
    month_start = ny.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    return (
        day_start.astimezone(UTC).replace(tzinfo=None),
        month_start.astimezone(UTC).replace(tzinfo=None),
    )


def summarize_ledger_pnls(
    ledger,
    day_start: datetime,
    month_start: datetime,
    unrealized: float = 0.0,
) -> dict:
    """Summarize realized exit fills and dated fees; keep unrealized separate."""

    def aware(value: datetime) -> datetime:
        # Period boundaries above are internal naive-UTC values. Broker activity
        # timestamps have already been validated as timezone-aware by the ledger.
        return (
            value.replace(tzinfo=UTC)
            if value.tzinfo is None
            else value.astimezone(UTC)
        )

    def money(value: Decimal) -> float:
        return round(float(value), 2)

    def bucket(start: datetime) -> dict:
        boundary = aware(start)
        events = [event for event in ledger.realized_events if event.timestamp >= boundary]
        fees = [fee for fee in ledger.fee_activities if fee.timestamp >= boundary]
        trips = [trip for trip in ledger.round_trips if trip.closed_at >= boundary]
        gross_profit = sum(
            (event.gross_pnl for event in events if event.gross_pnl > ZERO), ZERO
        )
        gross_loss = sum(
            (-event.gross_pnl for event in events if event.gross_pnl < ZERO), ZERO
        )
        fee_expense = sum((fee.amount for fee in fees), ZERO)
        # Rebates are profit and charges are loss. Net remains exact without
        # assigning account-level fees to an unrelated symbol or trade.
        profit = gross_profit + max(ZERO, -fee_expense)
        loss = gross_loss + max(ZERO, fee_expense)
        return {
            "profit": money(profit),
            "loss": money(loss),
            "net": money(gross_profit - gross_loss - fee_expense),
            "wins": sum(1 for trip in trips if trip.net_pnl > ZERO),
            "losses": sum(1 for trip in trips if trip.net_pnl < ZERO),
            "trades": len(trips),
            "exit_events": len(events),
            "gross_realized": money(gross_profit - gross_loss),
            "fees": money(fee_expense),
        }

    return {
        "timezone": "America/New_York",
        "daily": bucket(day_start),
        "monthly": bucket(month_start),
        "unrealized": round(unrealized, 2),
        "accounting": "actual_exit_fills_and_dated_fees",
        "source": "alpaca",
    }
