"""Read-only deployment smoke checks; never places or modifies an order."""

import sys

import httpx

from src.config import settings


def fail(message: str) -> None:
    raise RuntimeError(message)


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

    with httpx.Client(timeout=30.0) as client:
        catalogue_url = settings.callosum_base_url.rstrip("/") + "/models"
        response = client.get(
            catalogue_url,
            headers={"Authorization": f"Bearer {settings.callosum_api_key}"},
        )
        if response.status_code != 200:
            fail(f"Callosum catalogue returned HTTP {response.status_code}")
        catalogue = response.json()
        entries = catalogue.get("data", []) if isinstance(catalogue, dict) else []
        available = {
            entry.get("id") for entry in entries if isinstance(entry, dict) and entry.get("id")
        }
        required_models = {
            settings.llm_analyst_model,
            settings.llm_committee_model,
            settings.llm_learn_model,
        }
        missing_models = sorted(required_models - available)
        if missing_models:
            fail("Models absent from Callosum catalogue: " + ", ".join(missing_models))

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

    print("Smoke checks passed: paper mode, Callosum Kimi catalogue, Alpaca paper account")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, httpx.HTTPError, ValueError) as exc:
        print(f"Deployment smoke check failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
