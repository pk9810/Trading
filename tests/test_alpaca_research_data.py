import json
from datetime import date, datetime, time
from zoneinfo import ZoneInfo

import httpx
import pytest

from src.learning.alpaca_research_data import AlpacaHistoryClient, download_dataset
from src.research.data import load_market_data

ET = ZoneInfo("America/New_York")
DAYS = (date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4))


def _timestamp(day, hour, minute=0):
    return datetime.combine(day, time(hour, minute), tzinfo=ET).isoformat().replace("+00:00", "Z")


def _bar(day, close, *, half=False):
    start = datetime.combine(day, time(9, 30) if half else time(), tzinfo=ET)
    price = float(close)
    return {
        "t": start.isoformat().replace("+00:00", "Z"),
        "o": price - 0.2,
        "h": price + 0.5,
        "l": price - 0.5,
        "c": price,
        "v": 1000000,
    }


def _quote(day, sort):
    timestamp = (
        datetime.combine(day, time(15, 30, 2), tzinfo=ET).isoformat()
        if sort == "asc"
        else _timestamp(day, 16)
    )
    return {
        "t": timestamp,
        "bp": 100.0,
        "ap": 100.1,
        "bs": 100,
        "as": 100,
        "bx": "P",
        "ax": "P",
        "c": ["R"],
    }


def _handler(request):
    path = request.url.path
    params = request.url.params
    if path == "/v2/calendar":
        payload = [{"date": day.isoformat(), "open": "09:30", "close": "16:00"} for day in DAYS]
    elif path == "/v2/stocks/SPY/bars":
        half = params["timeframe"] == "30Min"
        closes = (100, 101, 99)
        bars = [_bar(day, close, half=half) for day, close in zip(DAYS, closes)]
        if half:
            overnight = _bar(DAYS[0], 101, half=True)
            overnight["t"] = "2024-01-07T02:00:00Z"
            bars.append(overnight)
        payload = {"bars": bars, "next_page_token": None}
    elif path == "/v1/corporate-actions":
        payload = {"corporate_actions": {"cash_dividends": []}, "next_page_token": None}
    elif path == "/v2/stocks/SPY/quotes":
        # Convert the request timestamp back to its New York session date.
        start = datetime.fromisoformat(params["start"]).astimezone(ET)
        day = start.date()
        quotes = [] if day == DAYS[2] and params["sort"] == "desc" else [_quote(day, params["sort"])]
        payload = {"quotes": quotes, "next_page_token": None}
    else:
        raise AssertionError(f"unexpected request: {request.url}")
    return httpx.Response(200, json=payload, headers={"x-ratelimit-limit": "200"})


@pytest.mark.asyncio
async def test_alpaca_history_is_authentic_normalized_and_resumable(tmp_path):
    output = tmp_path / "dataset"
    requests = []

    def counting_handler(request):
        requests.append(str(request.url))
        return _handler(request)

    client = AlpacaHistoryClient(
        "test-key",
        "test-secret",
        requests_per_minute=60000,
        transport=httpx.MockTransport(counting_handler),
    )
    try:
        manifest_path = await download_dataset(output, date(2024, 1, 2), date(2024, 1, 5), client)
    finally:
        await client.close()

    data = load_market_data(manifest_path)
    assert len(data.sessions) == 3
    assert len(data.bars) == 6
    # Two closing quotes plus one positive-signal late-entry quote. The other
    # non-entry session retains an explicit missing-close data gap.
    assert len(data.quotes) == 3
    assert sum(quote.timestamp.astimezone(ET).time().hour == 15 for quote in data.quotes) == 1
    assert len(requests) == 9
    manifest = json.loads(manifest_path.read_text())
    assert manifest["synthetic"] is False
    assert manifest["source"]["bar_and_quote_feed"] == "SIP"
    assert manifest["source"]["bar_adjustment"] == "raw"
    assert manifest["raw_archive"]["request_count"] == 9
    assert manifest["selection"]["close_fallback_sessions"] == []
    assert manifest["selection"]["missing_close_sessions"] == [DAYS[2].isoformat()]
    assert "365 days" in manifest["visibility_conventions"]["calendar_known_at"]
    for path in output.rglob("*.json"):
        content = path.read_text()
        assert "test-key" not in content
        assert "test-secret" not in content

    original_bytes = {path: path.read_bytes() for path in output.rglob("*.json")}

    def no_network(_request):
        raise AssertionError("resume must use immutable cached responses")

    resumed = AlpacaHistoryClient(
        "test-key",
        "test-secret",
        requests_per_minute=60000,
        transport=httpx.MockTransport(no_network),
    )
    try:
        resumed_path = await download_dataset(output, date(2024, 1, 2), date(2024, 1, 5), resumed)
    finally:
        await resumed.close()
    assert resumed_path == manifest_path
    assert {path: path.read_bytes() for path in output.rglob("*.json")} == original_bytes


@pytest.mark.asyncio
async def test_raw_response_tampering_fails_closed(tmp_path):
    output = tmp_path / "dataset"
    client = AlpacaHistoryClient(
        "test-key",
        "test-secret",
        requests_per_minute=60000,
        transport=httpx.MockTransport(_handler),
    )
    try:
        await download_dataset(output, date(2024, 1, 2), date(2024, 1, 5), client)
    finally:
        await client.close()
    raw_path = next((output / "raw").glob("calendar-*.json"))
    envelope = json.loads(raw_path.read_text())
    envelope["response"]["body_base64"] = "e30="
    raw_path.write_text(json.dumps(envelope))

    resumed = AlpacaHistoryClient(
        "test-key",
        "test-secret",
        requests_per_minute=60000,
        transport=httpx.MockTransport(_handler),
    )
    try:
        with pytest.raises(ValueError, match="checksum"):
            await download_dataset(output, date(2024, 1, 2), date(2024, 1, 5), resumed)
    finally:
        await resumed.close()
