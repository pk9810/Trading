"""Persistent entry halts for recovery incidents and actual account drawdown.

Protective exits never consult these gates. They only prevent new risk when the
account cannot be reconciled or actual losses exceed their independent budgets.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, time

from sqlalchemy import func, select

from src.config import settings
from src.markets.alpaca.sessions import NY_TZ
from src.models.db import DailyRiskState, RecoveryIncident, TradeRecord, async_session


def utc_now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


def trade_date(now: datetime | None = None) -> str:
    stamp = now or datetime.now(UTC)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=UTC)
    return stamp.astimezone(NY_TZ).date().isoformat()


def trade_day_start_utc(value: str) -> datetime:
    day = datetime.strptime(value, "%Y-%m-%d").date()
    return datetime.combine(day, time.min, tzinfo=NY_TZ).astimezone(UTC).replace(tzinfo=None)


async def record_incident(
    incident_key: str,
    symbol: str,
    market: str,
    kind: str,
    detail: str,
    session_factory=async_session,
) -> None:
    """Create or refresh an unresolved incident without liquidating anything."""
    async with session_factory() as session:
        row = await session.scalar(
            select(RecoveryIncident).where(RecoveryIncident.incident_key == incident_key)
        )
        now = utc_now()
        if row is None:
            row = RecoveryIncident(
                incident_key=incident_key,
                symbol=symbol,
                market=market,
                kind=kind,
                status="open",
                detail=detail,
                first_seen_at=now,
                updated_at=now,
            )
            session.add(row)
        else:
            row.status = "open"
            row.detail = detail
            row.updated_at = now
            row.resolved_at = None
        await session.commit()


async def resolve_incident(incident_key: str, session_factory=async_session) -> None:
    async with session_factory() as session:
        row = await session.scalar(
            select(RecoveryIncident).where(RecoveryIncident.incident_key == incident_key)
        )
        if row is not None and row.status == "open":
            row.status = "resolved"
            row.resolved_at = utc_now()
            row.updated_at = utc_now()
            await session.commit()


async def unresolved_incidents(session) -> list[RecoveryIncident]:
    rows = await session.execute(
        select(RecoveryIncident)
        .where(RecoveryIncident.status == "open")
        .order_by(RecoveryIncident.first_seen_at)
    )
    return list(rows.scalars().all())


async def entry_halt_state(equity: float, session) -> dict:
    """Return independent realized-loss and mark-to-market circuit breakers.

    The first observed equity for each New York trading date is persistent. Closed
    trade P/L uses broker-reconciled net amounts; equity drawdown also includes
    open positions, partial exits, gaps, fees, and external account activity.
    """
    if not math.isfinite(equity) or equity <= 0:
        raise ValueError("Circuit breaker requires positive finite broker equity")
    day = trade_date()
    state = await session.get(DailyRiskState, day)
    now = utc_now()
    if state is None:
        state = DailyRiskState(
            trade_date=day,
            start_equity=equity,
            last_equity=equity,
            updated_at=now,
        )
        session.add(state)
        await session.flush()
    if not math.isfinite(state.start_equity) or state.start_equity <= 0:
        raise ValueError("Persisted daily starting equity is invalid")

    realized_pnl = float(
        await session.scalar(
            select(func.coalesce(func.sum(TradeRecord.realized_pnl), 0.0)).where(
                TradeRecord.closed_at >= trade_day_start_utc(day),
                TradeRecord.closed_at.is_not(None),
            )
        )
        or 0.0
    )
    realized_loss_pct = max(0.0, -realized_pnl) / state.start_equity
    equity_drawdown_pct = max(0.0, state.start_equity - equity) / state.start_equity
    reasons = []
    if realized_loss_pct >= settings.daily_realized_loss_limit - 1e-12:
        reasons.append("realized_daily_loss_limit")
    if equity_drawdown_pct >= settings.daily_equity_drawdown_limit - 1e-12:
        reasons.append("equity_drawdown_limit")

    state.last_equity = equity
    state.updated_at = now
    return {
        "halted": bool(reasons),
        "reasons": reasons,
        "trade_date": day,
        "start_equity": state.start_equity,
        "current_equity": equity,
        "realized_pnl": realized_pnl,
        "realized_loss_pct": realized_loss_pct,
        "equity_drawdown_pct": equity_drawdown_pct,
        "realized_loss_limit_pct": settings.daily_realized_loss_limit,
        "equity_drawdown_limit_pct": settings.daily_equity_drawdown_limit,
    }


async def refresh_entry_halt_state(equity: float, session_factory=async_session) -> dict:
    async with session_factory() as session:
        state = await entry_halt_state(equity, session)
        await session.commit()
        return state
