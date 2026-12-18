"""Deployment smoke checks; never places or modifies an order."""

import json
import sys

import httpx

from src.config import settings


def fail(message: str) -> None:
    raise RuntimeError(message)


def verify_streaming_completion(client: httpx.Client, model: str) -> None:
    """Verify actual model access; tenant catalogues can omit enabled models."""
    with client.stream(
        "POST",
        settings.callosum_base_url.rstrip("/") + "/chat/completions",
        headers={"Authorization": f"Bearer {settings.callosum_api_key}"},
        json={
            "model": model,
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        },
    ) as response:
        if response.status_code != 200:
            fail(f"Callosum completion for {model} returned HTTP {response.status_code}")
        received = False
        for line in response.iter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            event = json.loads(data)
            for choice in event.get("choices", []):
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    received = True
        if not received:
            fail(f"Callosum completion for {model} returned no streamed content")


def main() -> None:
    if not settings.is_paper or not settings.alpaca_paper:
        fail("Refusing smoke check: TRADING_MODE=paper and ALPACA_PAPER=true are required")

    credentials = {
        "CALLOSUM_API_KEY": settings.callosum_api_key,
        "ALPACA_API_KEY": settings.alpaca_api_key,
        "ALPACA_SECRET_KEY": settings.alpaca_secret_key,
    }
    missing = [name for name, value in credentials.items() if not value.strip()]
    if missing:
        fail("Missing required credentials: " + ", ".join(missing))

    required_models = {
        settings.llm_analyst_model,
        settings.llm_committee_model,
        settings.llm_learn_model,
    }
    with httpx.Client(timeout=settings.kimi_timeout_seconds) as client:
        for model in sorted(required_models):
            verify_streaming_completion(client, model)

        response = client.get(
            "https://paper-api.alpaca.markets/v2/account",
            headers={
                "APCA-API-KEY-ID": settings.alpaca_api_key,
                "APCA-API-SECRET-KEY": settings.alpaca_secret_key,
            },
        )
        if response.status_code != 200:
            fail(f"Alpaca paper account returned HTTP {response.status_code}")
        account = response.json()
        if account.get("status") != "ACTIVE":
            fail("Alpaca paper account is not ACTIVE")
        if account.get("trading_blocked") is True:
            fail("Alpaca paper account is trading-blocked")

    print("Smoke checks passed: paper mode, Callosum streaming completion, Alpaca paper account")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, httpx.HTTPError, ValueError) as exc:
        print(f"Deployment smoke check failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
