import json
from datetime import UTC, datetime, timedelta

import pytest

from src.markets.alpaca.adapter import AlpacaAdapter
from src.markets.errors import MarketDataUnavailable


class _Response:
    def __init__(self, payload):
        self.status_code = 200
        self.payload = payload
        self.text = json.dumps(payload)

    def json(self):
        return self.payload


def _raw_bars(count: int, start: datetime) -> list[dict]:
    return [
        {
            "t": (start + timedelta(hours=index)).isoformat(),
            "o": 100 + index,
            "h": 101 + index,
            "l": 99 + index,
            "c": 100.5 + index,
            "v": 1_000,
        }
        for index in range(count)
    ]


@pytest.mark.asyncio
async def test_fetch_bars_keeps_latest_window_then_restores_chronology():
    adapter = AlpacaAdapter()
    start = datetime(2026, 11, 3, 13, tzinfo=UTC)
    available = _raw_bars(150, start)
    requests = []

    async def get(_url, params):
        requests.append(params)
        ordered = list(reversed(available)) if params.get("sort") == "desc" else available
        return _Response(
            {"bars": ordered[: params["limit"]], "next_page_token": None}
        )

    adapter._client.get = get
    bars = await adapter._fetch_bars(
        "TEST", "1Hour", start.isoformat(), 100, newest_first=True
    )

    assert requests[0]["sort"] == "desc"
    assert "extended_hours" not in requests[0]
    assert len(bars) == 100
    assert bars[0].timestamp == start + timedelta(hours=50)
    assert bars[-1].timestamp == start + timedelta(hours=149)
    assert bars == sorted(bars, key=lambda bar: bar.timestamp)
    await adapter.close()


@pytest.mark.asyncio
async def test_current_bars_do_not_assume_session_coverage(monkeypatch):
    adapter = AlpacaAdapter()
    captured = []

    async def fetch(*args, **kwargs):
        captured.append((args, kwargs))
        return []

    async def unexpected_session():
        raise AssertionError("Bar freshness, not a session assumption, must gate analysis")

    monkeypatch.setattr(adapter, "trading_session", unexpected_session)
    monkeypatch.setattr(adapter, "_fetch_bars", fetch)
    with pytest.raises(MarketDataUnavailable, match="Insufficient real bars"):
        await adapter.get_bars("TEST", limit=20)

    assert len(captured) == 1
    assert captured[0][1] == {"newest_first": True}
    await adapter.close()


@pytest.mark.asyncio
async def test_historical_bars_keep_earliest_first_pagination():
    adapter = AlpacaAdapter()
    available = _raw_bars(150, datetime.now(UTC) - timedelta(days=30))
    requests = []

    async def get(_url, params):
        requests.append(params)
        return _Response(
            {"bars": available[: params["limit"]], "next_page_token": None}
        )

    adapter._client.get = get
    bars = await adapter.get_bars_history("TEST", limit=100)

    assert "sort" not in requests[0]
    assert len(bars) == 100
    assert bars[0].timestamp == datetime.fromisoformat(available[0]["t"])
    assert bars[-1].timestamp == datetime.fromisoformat(available[99]["t"])
    await adapter.close()


@pytest.mark.asyncio
async def test_historical_bars_do_not_depend_on_current_session(monkeypatch):
    adapter = AlpacaAdapter()
    captured = []

    async def fetch(*args):
        captured.append(args)
        return []

    async def unexpected_session():
        raise AssertionError("Offline history must not depend on the current trading session")

    monkeypatch.setattr(adapter, "_fetch_bars", fetch)
    monkeypatch.setattr(adapter, "trading_session", unexpected_session)
    assert await adapter.get_bars_history("TEST") == []
    assert len(captured) == 1
    await adapter.close()
