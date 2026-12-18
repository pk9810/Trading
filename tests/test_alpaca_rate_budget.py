from datetime import UTC, datetime, timedelta

import pytest

from src.markets.alpaca.adapter import AlpacaAdapter


@pytest.mark.asyncio
async def test_rate_headers_reserve_next_snapshot_and_downstream_requests():
    adapter = AlpacaAdapter()
    now = datetime.now(UTC)
    reset = int((now + timedelta(minutes=1)).timestamp())
    adapter._last_snapshot_request_count = 43

    adapter._observe_data_rate_limit(
        {"x-ratelimit-limit": "200", "x-ratelimit-remaining": "157", "x-ratelimit-reset": str(reset)}
    )
    assert adapter.analysis_request_budget(now) == 94

    # Concurrent responses can arrive out of order: trust the lowest remaining
    # value for the current window, not a more optimistic earlier response.
    adapter._observe_data_rate_limit(
        {"x-ratelimit-limit": "200", "x-ratelimit-remaining": "150", "x-ratelimit-reset": str(reset)}
    )
    adapter._observe_data_rate_limit(
        {"x-ratelimit-limit": "200", "x-ratelimit-remaining": "155", "x-ratelimit-reset": str(reset)}
    )
    assert adapter.analysis_request_budget(now) == 87

    # A late response from an older window cannot overwrite current evidence.
    adapter._observe_data_rate_limit(
        {
            "x-ratelimit-limit": "200",
            "x-ratelimit-remaining": "199",
            "x-ratelimit-reset": str(reset - 60),
        }
    )
    assert adapter.analysis_request_budget(now) == 87
    await adapter.close()


@pytest.mark.asyncio
async def test_expired_rate_window_restores_budget_without_exceeding_provider_limit():
    adapter = AlpacaAdapter()
    now = datetime.now(UTC)
    adapter._last_snapshot_request_count = 43
    adapter._observe_data_rate_limit(
        {
            "x-ratelimit-limit": "200",
            "x-ratelimit-remaining": "0",
            "x-ratelimit-reset": str(int((now - timedelta(seconds=1)).timestamp())),
        }
    )

    assert adapter.analysis_request_budget(now) == 137
    await adapter.close()
