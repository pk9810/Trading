"""Shared monthly model-usage ledger and optional estimate-cap accounting."""

from datetime import datetime

from sqlalchemy import select

from src.config import settings
from src.logging_config import logger
from src.models.db import LLMUsageMonthly, async_session


def _current_month() -> str:
    return datetime.utcnow().strftime("%Y-%m")


async def get_usage_snapshot() -> dict:
    month = _current_month()
    async with async_session() as session:
        result = await session.execute(
            select(LLMUsageMonthly).where(LLMUsageMonthly.month == month)
        )
        record = result.scalar_one_or_none()

    spent = (record.total_spend_usd if record else 0.0) or 0.0
    calls = (record.call_count if record else 0) or 0
    cap = settings.llm_monthly_cap_usd
    cap_enabled = cap > 0
    remaining = max(0.0, cap - spent) if cap_enabled else 0.0
    pct = min(100.0, spent / cap * 100) if cap_enabled else 0.0

    return {
        "month": month,
        "spent_usd": round(spent, 4),
        "cap_usd": cap,
        "remaining_usd": round(remaining, 4),
        "usage_pct": round(pct, 1),
        "call_count": calls,
        "input_tokens": (record.input_tokens if record else 0) or 0,
        "output_tokens": (record.output_tokens if record else 0) or 0,
        "cap_reached": cap_enabled and spent >= cap,
        "hard_cap_enforced": cap_enabled,
    }


def _bump_usage(record, input_tokens: int, output_tokens: int, cost: float) -> None:
    """Increment usage counters, treating SQL NULL as zero."""
    record.call_count = (record.call_count or 0) + 1
    record.input_tokens = (record.input_tokens or 0) + int(input_tokens or 0)
    record.output_tokens = (record.output_tokens or 0) + int(output_tokens or 0)
    record.total_spend_usd = round((record.total_spend_usd or 0.0) + float(cost or 0), 6)
    record.updated_at = datetime.utcnow()


async def record_usage(
    model: str, input_tokens: int, output_tokens: int, cost: float, purpose: str
) -> None:
    month = _current_month()
    async with async_session() as session:
        result = await session.execute(
            select(LLMUsageMonthly).where(LLMUsageMonthly.month == month)
        )
        record = result.scalar_one_or_none()
        if not record:
            record = LLMUsageMonthly(month=month)
            session.add(record)

        _bump_usage(record, input_tokens, output_tokens, cost)
        await session.commit()

    logger.info(
        "llm_usage_recorded",
        purpose=purpose,
        model=model,
        cost_usd=round(cost, 6),
        month_total=record.total_spend_usd,
        calls=record.call_count,
    )
