"""Deployment smoke checks; never places or modifies an order."""

import json
import sys
from datetime import datetime, timedelta, timezone

import httpx

from src.config import settings
from src.markets.alpaca.sessions import parse_calendar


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


def verify_structured_completion(client: httpx.Client, model: str) -> None:
    """Verify the production non-streaming JSON path before worker replacement."""
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Return only the requested JSON object."},
            {"role": "user", "content": 'Return {"ok":true}.'},
        ],
        "max_tokens": 512,
        "response_format": {"type": "json_object"},
    }
    if settings.kimi_reasoning_effort:
        body["reasoning_effort"] = settings.kimi_reasoning_effort
    response = client.post(
        settings.callosum_base_url.rstrip("/") + "/chat/completions",
        headers={"Authorization": f"Bearer {settings.callosum_api_key}"},
        json=body,
    )
    if response.status_code != 200:
        fail(f"Callosum structured completion for {model} returned HTTP {response.status_code}")
    payload = response.json()
    choices = payload.get("choices") if isinstance(payload, dict) else None
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    message = choice.get("message") or {}
    content = message.get("content") if isinstance(message, dict) else None
    finish_reason = choice.get("finish_reason")
    if finish_reason == "length":
        fail(f"Callosum structured completion for {model} was truncated")
    if not isinstance(content, str) or not content.strip():
        fail(f"Callosum structured completion for {model} returned empty content")
    try:
        decision = json.loads(content)
    except json.JSONDecodeError:
        fail(f"Callosum structured completion for {model} returned invalid JSON")
    if decision != {"ok": True}:
        fail(f"Callosum structured completion for {model} returned unexpected JSON")


def verify_overnight_access(client: httpx.Client, headers: dict[str, str]) -> None:
    """Read-only 24/5 capability checks; safe on weekends and never submits orders."""
    base = "https://paper-api.alpaca.markets"
    data_base = "https://data.alpaca.markets"

    response = client.get(base + "/v2/account/configurations", headers=headers)
    if response.status_code != 200:
        fail(f"Alpaca account configurations returned HTTP {response.status_code}")
    if response.json().get("disable_overnight_trading") is not False:
        fail("Alpaca paper account does not have overnight trading enabled")

    today = datetime.now(timezone.utc).date()
    response = client.get(
        base + "/v2/calendar",
        headers=headers,
        params={"start": (today - timedelta(days=1)).isoformat(), "end": (today + timedelta(days=7)).isoformat()},
    )
    if response.status_code != 200 or not parse_calendar(response.json() or []):
        fail("Alpaca trading calendar is unavailable")

    response = client.get(
        base + "/v2/assets",
        headers=headers,
        params={"status": "active", "asset_class": "us_equity"},
    )
    if response.status_code != 200:
        fail(f"Alpaca assets returned HTTP {response.status_code}")
    eligible = []
    for asset in response.json() or []:
        attributes = set(asset.get("attributes") or [])
        tradable = asset.get("overnight_tradable") is True or "overnight_tradable" in attributes
        halted = asset.get("overnight_halted") is True or "overnight_halted" in attributes
        if tradable and not halted and asset.get("symbol"):
            eligible.append(asset["symbol"])
    if not eligible:
        fail("Alpaca paper account has no eligible overnight assets")
    symbol = "AAPL" if "AAPL" in eligible else eligible[0]

    response = client.get(
        f"{data_base}/v2/stocks/{symbol}/quotes/latest",
        headers=headers,
        params={"feed": "overnight"},
    )
    quote = (response.json().get("quote") or {}) if response.status_code == 200 else {}
    if (
        response.status_code != 200
        or float(quote.get("bp") or 0) <= 0
        or float(quote.get("ap") or 0) < float(quote.get("bp") or 0)
    ):
        fail("Alpaca overnight latest-quote feed is unavailable")

    response = client.get(
        data_base + "/v2/stocks/snapshots",
        headers=headers,
        params={"symbols": symbol, "feed": "overnight"},
    )
    payload = response.json() if response.status_code == 200 else {}
    snapshots = payload.get("snapshots") if isinstance(payload.get("snapshots"), dict) else payload
    snapshot = (snapshots or {}).get(symbol) or {}
    quote = snapshot.get("latestQuote") or {}
    if (
        response.status_code != 200
        or float(quote.get("bp") or 0) <= 0
        or float(quote.get("ap") or 0) < float(quote.get("bp") or 0)
    ):
        fail("Alpaca overnight snapshot feed is unavailable")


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
            verify_structured_completion(client, model)

        alpaca_headers = {
            "APCA-API-KEY-ID": settings.alpaca_api_key,
            "APCA-API-SECRET-KEY": settings.alpaca_secret_key,
        }
        response = client.get(
            "https://paper-api.alpaca.markets/v2/account",
            headers=alpaca_headers,
        )
        if response.status_code != 200:
            fail(f"Alpaca paper account returned HTTP {response.status_code}")
        account = response.json()
        if account.get("status") != "ACTIVE":
            fail("Alpaca paper account is not ACTIVE")
        if account.get("trading_blocked") is True:
            fail("Alpaca paper account is trading-blocked")
        verify_overnight_access(client, alpaca_headers)

    print(
        "Smoke checks passed: paper mode, Callosum streaming and structured completions, "
        "Alpaca paper account and read-only 24/5 access"
    )


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, httpx.HTTPError, ValueError) as exc:
        print(f"Deployment smoke check failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
