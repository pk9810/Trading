import json
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import select

from src.config import settings
from src.logging_config import logger
from src.models.db import LLMUsageMonthly, async_session

MODEL_PRICING = {
    "claude-haiku-4-5-20251001": {"input": 1.00, "output": 5.00},
    "claude-haiku-4-5": {"input": 1.00, "output": 5.00},
    "claude-sonnet-4-5-20250929": {"input": 3.00, "output": 15.00},
    "claude-sonnet-4-5": {"input": 3.00, "output": 15.00},
    "claude-3-5-haiku-20241022": {"input": 0.80, "output": 4.00},
    "claude-sonnet-4-20250514": {"input": 3.00, "output": 15.00},
}

HAIKU = "claude-haiku-4-5-20251001"
SONNET = "claude-sonnet-4-5-20250929"

# Anthropic account has no credits — skip further API calls this process.
_billing_blocked = False


class SpendCapExceeded(Exception):
    """Raised when monthly LLM spend cap is reached."""


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    model: str
    capped: bool = False


def _current_month() -> str:
    return datetime.utcnow().strftime("%Y-%m")


def message_text(msg) -> str:
    """Join text blocks; skip thinking so journals are not the chain-of-thought."""
    parts: list[str] = []
    for block in getattr(msg, "content", None) or []:
        if getattr(block, "type", None) in ("thinking", "redacted_thinking"):
            continue
        text = getattr(block, "text", None)
        if text:
            parts.append(str(text))
    return "\n".join(parts).strip()


def parse_json_object(text: str) -> dict | None:
    """Parse a JSON object from model output, including markdown fences and preamble."""
    if not text or not str(text).strip():
        return None
    raw = str(text).strip()
    candidates = [raw]
    if raw.startswith("```"):
        chunks = raw.split("```")
        if len(chunks) >= 2:
            body = chunks[1]
            stripped = body.lstrip()
            if stripped.lower().startswith("json"):
                body = stripped[4:]
            candidates.append(body.strip())
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        candidates.append(raw[start : end + 1])
    for candidate in candidates:
        if not candidate:
            continue
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    return None


def _calc_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    pricing = MODEL_PRICING.get(model, MODEL_PRICING[SONNET])
    return (input_tokens * pricing["input"] + output_tokens * pricing["output"]) / 1_000_000


def _estimate_max_cost(model: str, prompt: str, max_tokens: int) -> float:
    """Conservative pre-call estimate to avoid exceeding cap on Anthropic's bill."""
    pricing = MODEL_PRICING.get(model, MODEL_PRICING[SONNET])
    input_tokens = max(len(prompt) // 3, 500)
    return (input_tokens * pricing["input"] + max_tokens * pricing["output"]) / 1_000_000


def _affordable_max_tokens(model: str, prompt: str, remaining_usd: float, requested: int) -> int:
    """Reduce max_tokens so estimated cost fits remaining budget."""
    if remaining_usd <= 0:
        return 0
    pricing = MODEL_PRICING.get(model, MODEL_PRICING[SONNET])
    input_cost = max(len(prompt) // 3, 500) * pricing["input"] / 1_000_000
    output_budget = remaining_usd - input_cost
    if output_budget <= 0:
        return 0
    affordable = int(output_budget / (pricing["output"] / 1_000_000))
    return max(0, min(requested, affordable))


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
    remaining = max(0.0, cap - spent)
    pct = min(100.0, spent / cap * 100) if cap > 0 else 0.0

    return {
        "month": month,
        "spent_usd": round(spent, 4),
        "cap_usd": cap,
        "remaining_usd": round(remaining, 4),
        "usage_pct": round(pct, 1),
        "call_count": calls,
        "input_tokens": (record.input_tokens if record else 0) or 0,
        "output_tokens": (record.output_tokens if record else 0) or 0,
        "cap_reached": spent >= cap,
        "hard_cap_enforced": True,
    }


def _bump_usage(record, input_tokens: int, output_tokens: int, cost: float) -> None:
    """Increment usage counters, treating SQL NULL as zero."""
    record.call_count = (record.call_count or 0) + 1
    record.input_tokens = (record.input_tokens or 0) + int(input_tokens or 0)
    record.output_tokens = (record.output_tokens or 0) + int(output_tokens or 0)
    record.total_spend_usd = round((record.total_spend_usd or 0.0) + float(cost or 0), 6)
    record.updated_at = datetime.utcnow()


async def _record_usage(model: str, input_tokens: int, output_tokens: int, cost: float, purpose: str) -> None:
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


async def _check_cap() -> tuple[bool, float]:
    snapshot = await get_usage_snapshot()
    return snapshot["cap_reached"], snapshot["spent_usd"]


async def complete(
    prompt: str,
    *,
    purpose: str,
    model: str = HAIKU,
    max_tokens: int = 500,
) -> LLMResponse | None:
    """Call Claude API with spend cap enforcement. Returns None if cap reached or no API key."""
    global _billing_blocked
    if not settings.anthropic_api_key:
        return None
    if _billing_blocked:
        logger.info("llm_skipped_anthropic_billing", purpose=purpose)
        return LLMResponse(text="", input_tokens=0, output_tokens=0, cost_usd=0, model=model, capped=True)

    cap = settings.llm_monthly_cap_usd
    snapshot = await get_usage_snapshot()
    spent = snapshot["spent_usd"]
    remaining = max(0.0, cap - spent)

    if spent >= cap or remaining <= 0:
        logger.warning("llm_cap_reached", spent_usd=spent, cap_usd=cap, purpose=purpose)
        return LLMResponse(text="", input_tokens=0, output_tokens=0, cost_usd=0, model=model, capped=True)

    estimated = _estimate_max_cost(model, prompt, max_tokens)
    if spent + estimated > cap:
        max_tokens = _affordable_max_tokens(model, prompt, remaining, max_tokens)
        if max_tokens <= 0:
            logger.warning(
                "llm_cap_insufficient_budget",
                spent_usd=spent,
                cap_usd=cap,
                purpose=purpose,
            )
            return LLMResponse(text="", input_tokens=0, output_tokens=0, cost_usd=0, model=model, capped=True)
        logger.info("llm_tokens_clamped", purpose=purpose, max_tokens=max_tokens, cap_usd=cap)

    try:
        import anthropic

        client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
        msg = await client.messages.create(
            model=model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        input_tokens = msg.usage.input_tokens
        output_tokens = msg.usage.output_tokens
        cost = _calc_cost(model, input_tokens, output_tokens)

        snapshot = await get_usage_snapshot()
        if snapshot["spent_usd"] + cost > cap:
            logger.warning(
                "llm_call_exceeded_cap_not_recorded",
                purpose=purpose,
                call_cost=cost,
                spent=snapshot["spent_usd"],
                cap=cap,
            )
            return LLMResponse(text="", input_tokens=0, output_tokens=0, cost_usd=0, model=model, capped=True)

        # Record only up to cap (should not truncate if pre-flight works)
        record_cost = min(cost, max(0.0, cap - snapshot["spent_usd"]))
        try:
            await _record_usage(model, input_tokens, output_tokens, record_cost, purpose)
        except Exception as rec_err:
            logger.warning("llm_usage_record_failed", purpose=purpose, error=str(rec_err))
        text = message_text(msg)
        return LLMResponse(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=record_cost,
            model=model,
        )
    except Exception as e:
        err = str(e)
        logger.warning("llm_call_failed", purpose=purpose, error=err)
        if "credit balance is too low" in err.lower() or "purchase credits" in err.lower():
            _billing_blocked = True
            logger.warning("llm_anthropic_billing_blocked", purpose=purpose)
            return LLMResponse(text="", input_tokens=0, output_tokens=0, cost_usd=0, model=model, capped=True)
        return None
