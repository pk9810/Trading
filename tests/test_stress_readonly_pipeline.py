import importlib
import os

import httpx
import pytest


def _benchmark_module(monkeypatch):
    module = importlib.import_module("scripts.stress_readonly_pipeline")
    for name in module.CREDENTIAL_ENV_VARS:
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("DATABASE_URL", "sqlite+aiosqlite:///:memory:")
    process_settings = (
        *module.BLOCKED_ENV,
        "TRADING_MODE",
        "ALPACA_PAPER",
        "ORDER_SUBMISSION_ENABLED",
        "ALPACA_STREAM_ENABLED",
    )
    for name in process_settings:
        monkeypatch.setenv(name, os.environ.get(name, ""))
    module.configure_safe_environment()
    return module


@pytest.mark.asyncio
async def test_scan_counts_and_no_external_bus_broker_or_execution_calls(monkeypatch):
    benchmark = _benchmark_module(monkeypatch)
    from src.agents.research import settings
    from src.bus.events import EventBus
    from src.markets.alpaca.adapter import AlpacaAdapter
    from src.markets.registry import MarketRegistry

    async def forbidden_async(*_args, **_kwargs):
        raise AssertionError("external bus, HTTP, or execution call attempted")

    def forbidden_init(*_args, **_kwargs):
        raise AssertionError("real MarketRegistry construction attempted")

    monkeypatch.setattr(EventBus, "connect", forbidden_async)
    monkeypatch.setattr(EventBus, "publish", forbidden_async)
    monkeypatch.setattr(httpx.AsyncClient, "send", forbidden_async)
    monkeypatch.setattr(AlpacaAdapter, "place_order", forbidden_async)
    monkeypatch.setattr(AlpacaAdapter, "close_position", forbidden_async)
    monkeypatch.setattr(AlpacaAdapter, "get_quote", forbidden_async)
    monkeypatch.setattr(AlpacaAdapter, "get_quotes", forbidden_async)
    monkeypatch.setattr(AlpacaAdapter, "_refresh_calendar", forbidden_async)
    monkeypatch.setattr(MarketRegistry, "__init__", forbidden_init)
    for name in (
        "callosum_api_key",
        "alpaca_api_key",
        "alpaca_secret_key",
        "trading_mode",
        "alpaca_paper",
        "order_submission_enabled",
        "alpaca_stream_enabled",
    ):
        # Preserve the embedded test process when the benchmark defensively clears these.
        monkeypatch.setattr(settings, name, getattr(settings, name))
    monkeypatch.setattr(settings, "scan_max_flagged", 200)
    monkeypatch.setattr(settings, "scan_min_price", 5.0)
    monkeypatch.setattr(settings, "scan_min_daily_volume", 250_000)
    monkeypatch.setattr(settings, "scan_min_dollar_volume", 2_000_000)
    monkeypatch.setattr(settings, "scan_max_spread_pct", 0.5)
    monkeypatch.setattr(settings, "scan_momentum_threshold", 2.5)
    monkeypatch.setattr(settings, "scan_volume_threshold", 50.0)

    result = await benchmark.run_iteration(100, seed=7)

    assert result["parsed"] == 100
    assert result["persisted"] == 100
    assert result["synthetic_movers"] == 6
    assert result["flagged"] == 6
    # Exploration fills unused candidate capacity: 6 movers + 94 rotations here.
    assert result["candidate_count"] == 100
    assert result["published_event_count"] == 100
    assert result["persisted_agent_memos"] == 100
    assert result["database_state"] == "fresh_in_memory_sqlite"
    assert result["elapsed_seconds"] > 0
    assert result["symbols_per_second"] > 0


def test_every_nonempty_live_credential_is_rejected(monkeypatch):
    benchmark = _benchmark_module(monkeypatch)

    for name in benchmark.CREDENTIAL_ENV_VARS:
        monkeypatch.setenv(name, "test-nonempty-credential")
        with pytest.raises(RuntimeError, match=name):
            benchmark.configure_safe_environment()
        monkeypatch.setenv(name, "")
