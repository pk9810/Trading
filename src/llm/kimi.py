"""Kimi chat completions with the shared monthly LLM spend cap.

The API is OpenAI-compatible. Calls are intentionally non-streaming and are never
retried automatically, so a timeout cannot duplicate model spend.
"""

import math

import httpx

from src.config import settings
from src.llm.client import LLMResponse, get_usage_snapshot, _record_usage
from src.logging_config import logger

KIMI = "kimi-k3"

# USD per 1M tokens, using uncached input for conservative budget accounting.
# https://platform.kimi.ai/docs/pricing/chat
MODEL_PRICING = {
    "kimi-k3": {"input": 3.00, "output": 15.00},
    "kimi-k3.1-pro": {"input": 2.00, "output": 10.00},
    "kimi-k3.1-pro-highspeed": {"input": 4.00, "output": 20.00},
}
_UNKNOWN_MODEL_PRICING = {"input": 4.00, "output": 20.00}
_billing_blocked = False


def _pricing(model: str) -> dict:
    return MODEL_PRICING.get(model, _UNKNOWN_MODEL_PRICING)


def _calc_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    pricing = _pricing(model)
    return (input_tokens * pricing["input"] + output_tokens * pricing["output"]) / 1_000_000


def _estimated_input_tokens(text: str) -> int:
    return max(len(text) // 3, 500)


def _estimate_max_cost(model: str, prompt: str, max_tokens: int) -> float:
    return _calc_cost(model, _estimated_input_tokens(prompt), max_tokens)


def _affordable_max_tokens(model: str, prompt: str, remaining_usd: float, requested: int) -> int:
    if remaining_usd <= 0:
        return 0
    pricing = _pricing(model)
    input_cost = _calc_cost(model, _estimated_input_tokens(prompt), 0)
    output_budget = remaining_usd - input_cost
    if output_budget <= 0:
        return 0
    affordable = int(output_budget / (pricing["output"] / 1_000_000))
    return max(0, min(requested, affordable))


def _message_content(payload: dict) -> str:
    choices = payload.get("choices") or []
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return ""
    message = choices[0].get("message") or {}
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict) and part.get("type") in (None, "text")
        ).strip()
    return ""


async def complete(
    prompt: str,
    *,
    purpose: str,
    model: str = KIMI,
    max_tokens: int = 700,
    system_prompt: str = "Return only the requested JSON object.",
) -> LLMResponse | None:
    """Call Kimi once, returning None on unavailable service and a capped response on budget stop."""
    global _billing_blocked
    if not settings.moonshot_api_key:
        return None
    if _billing_blocked:
        logger.info("kimi_skipped_billing", purpose=purpose)
        return LLMResponse("", 0, 0, 0.0, model, capped=True)

    cap = settings.llm_monthly_cap_usd
    try:
        snapshot = await get_usage_snapshot()
        spent = float(snapshot["spent_usd"])
    except Exception as exc:
        logger.warning("kimi_usage_check_failed", purpose=purpose, error=str(exc)[:300])
        return None
    remaining = max(0.0, cap - spent)
    combined_prompt = f"{system_prompt}\n{prompt}"
    if remaining <= 0:
        logger.warning("kimi_cap_reached", purpose=purpose, spent_usd=spent, cap_usd=cap)
        return LLMResponse("", 0, 0, 0.0, model, capped=True)

    if spent + _estimate_max_cost(model, combined_prompt, max_tokens) > cap:
        max_tokens = _affordable_max_tokens(model, combined_prompt, remaining, max_tokens)
        if max_tokens <= 0:
            logger.warning("kimi_cap_insufficient_budget", purpose=purpose, cap_usd=cap)
            return LLMResponse("", 0, 0, 0.0, model, capped=True)

    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    effort = (settings.kimi_reasoning_effort or "").strip()
    if effort:
        body["reasoning_effort"] = effort

    try:
        async with httpx.AsyncClient(timeout=settings.kimi_timeout_seconds) as client:
            response = await client.post(
                f"{settings.moonshot_base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {settings.moonshot_api_key}"},
                json=body,
            )
        if response.status_code == 402:
            _billing_blocked = True
            logger.warning("kimi_billing_blocked", purpose=purpose)
            return LLMResponse("", 0, 0, 0.0, model, capped=True)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("Kimi response was not a JSON object")
    except Exception as exc:
        logger.warning("kimi_call_failed", purpose=purpose, error=str(exc)[:500])
        return None

    try:
        usage = payload.get("usage") or {}
        input_tokens = int(usage.get("prompt_tokens") or _estimated_input_tokens(combined_prompt))
        output_tokens = int(usage.get("completion_tokens") or max_tokens)
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("Negative token usage")
        cost = _calc_cost(model, input_tokens, output_tokens)
        if not math.isfinite(cost):
            raise ValueError("Non-finite token cost")
    except (TypeError, ValueError, OverflowError) as exc:
        logger.warning("kimi_usage_invalid", purpose=purpose, error=str(exc)[:300])
        return None

    try:
        latest = await get_usage_snapshot()
        latest_spent = float(latest["spent_usd"])
    except Exception as exc:
        logger.warning("kimi_usage_recheck_failed", purpose=purpose, error=str(exc)[:300])
        return None
    if latest_spent + cost > cap:
        logger.warning(
            "kimi_call_exceeded_cap_not_returned",
            purpose=purpose,
            call_cost=cost,
            spent=latest_spent,
            cap=cap,
        )
        return LLMResponse("", 0, 0, 0.0, model, capped=True)

    record_cost = min(cost, max(0.0, cap - latest_spent))
    try:
        await _record_usage(model, input_tokens, output_tokens, record_cost, purpose)
    except Exception as exc:
        # Unaccounted analysis is never allowed to reach a trading decision.
        logger.warning("kimi_usage_record_failed", purpose=purpose, error=str(exc)[:300])
        return None

    return LLMResponse(
        text=_message_content(payload),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=record_cost,
        model=model,
    )
