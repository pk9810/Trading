"""Mocked Kimi HTTP and shared monthly spend-cap tests."""

import httpx
import pytest

from src.llm import kimi


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class FakeHTTPClient:
    payload = {
        "choices": [{"message": {"content": '{"ok":true}'}}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 200},
    }
    status_code = 200
    requests = []
    error = None

    def __init__(self, *args, **kwargs):
        self.kwargs = kwargs

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    async def post(self, url, **kwargs):
        type(self).requests.append({"url": url, **kwargs})
        if type(self).error:
            raise type(self).error
        return FakeResponse(type(self).payload, type(self).status_code)


@pytest.fixture(autouse=True)
def reset_kimi(monkeypatch):
    monkeypatch.setattr(kimi, "_billing_blocked", False)
    monkeypatch.setattr(kimi.settings, "callosum_api_key", "test-key")
    monkeypatch.setattr(kimi.settings, "callosum_base_url", "https://api.callosum.ai/v1")
    monkeypatch.setattr(kimi.settings, "llm_monthly_cap_usd", 5.0)
    monkeypatch.setattr(kimi.settings, "kimi_reasoning_effort", "low")
    FakeHTTPClient.requests = []
    FakeHTTPClient.error = None
    FakeHTTPClient.status_code = 200
    FakeHTTPClient.payload = {
        "choices": [{"message": {"content": '{"ok":true}'}}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 200},
    }


def _snapshot(spent=0.0):
    async def snapshot():
        return {"spent_usd": spent, "cap_reached": spent >= 5.0}

    return snapshot


@pytest.mark.asyncio
async def test_successful_kimi_call_uses_openai_format_and_records_usage(monkeypatch):
    monkeypatch.setattr(kimi, "get_usage_snapshot", _snapshot())
    monkeypatch.setattr(kimi.httpx, "AsyncClient", FakeHTTPClient)
    recorded = []

    async def record(*args):
        recorded.append(args)

    monkeypatch.setattr(kimi, "record_usage", record)
    result = await kimi.complete("Analyze this", purpose="test", max_tokens=200)

    assert result.text == '{"ok":true}'
    assert result.cost_usd == pytest.approx(0.008)
    request = FakeHTTPClient.requests[0]
    assert request["url"] == "https://api.callosum.ai/v1/chat/completions"
    assert request["headers"]["Authorization"] == "Bearer test-key"
    assert request["json"]["model"] == "kimi-k3.1:nvidia-b300"
    assert request["json"]["response_format"] == {"type": "json_object"}
    assert request["json"]["reasoning_effort"] == "low"
    assert request["json"]["max_tokens"] == 200
    assert recorded[0][-1] == "test"


@pytest.mark.asyncio
async def test_empty_length_completion_is_visible_and_not_retried(monkeypatch):
    monkeypatch.setattr(kimi, "get_usage_snapshot", _snapshot())
    monkeypatch.setattr(kimi.httpx, "AsyncClient", FakeHTTPClient)
    FakeHTTPClient.payload = {
        "choices": [
            {
                "finish_reason": "length",
                "message": {"content": "", "reasoning_content": "unreturned reasoning"},
            }
        ],
        "usage": {"prompt_tokens": 3281, "completion_tokens": 900},
    }
    recorded = []

    async def record(*args):
        recorded.append(args)

    monkeypatch.setattr(kimi, "record_usage", record)

    result = await kimi.complete("Committee review", purpose="committee", max_tokens=900)

    assert result.text == ""
    assert result.finish_reason == "length"
    assert len(FakeHTTPClient.requests) == 1
    assert recorded[0][1:3] == (3281, 900)


@pytest.mark.asyncio
async def test_missing_key_never_constructs_http_client(monkeypatch):
    monkeypatch.setattr(kimi.settings, "callosum_api_key", "")

    class FailClient:
        def __init__(self, *args, **kwargs):
            raise AssertionError("HTTP client must not be constructed")

    monkeypatch.setattr(kimi.httpx, "AsyncClient", FailClient)
    assert await kimi.complete("test", purpose="test") is None


@pytest.mark.asyncio
async def test_zero_cap_allows_call_and_records_full_estimated_cost(monkeypatch):
    monkeypatch.setattr(kimi.settings, "llm_monthly_cap_usd", 0.0)
    monkeypatch.setattr(kimi, "get_usage_snapshot", _snapshot(100.0))
    monkeypatch.setattr(kimi.httpx, "AsyncClient", FakeHTTPClient)
    recorded = []

    async def record(*args):
        recorded.append(args)

    monkeypatch.setattr(kimi, "record_usage", record)
    result = await kimi.complete("Analyze this", purpose="test", max_tokens=200)

    assert result.capped is False
    assert result.text == '{"ok":true}'
    assert result.cost_usd == pytest.approx(0.008)
    assert FakeHTTPClient.requests[0]["json"]["max_tokens"] == 200
    assert recorded[0][3] == pytest.approx(0.008)


@pytest.mark.asyncio
async def test_cap_reached_blocks_http_call(monkeypatch):
    monkeypatch.setattr(kimi, "get_usage_snapshot", _snapshot(5.0))
    monkeypatch.setattr(kimi.httpx, "AsyncClient", FakeHTTPClient)
    result = await kimi.complete("test", purpose="test")
    assert result.capped is True
    assert FakeHTTPClient.requests == []


@pytest.mark.asyncio
async def test_actual_usage_that_exceeds_cap_is_not_returned_or_recorded(monkeypatch):
    snapshots = iter([{"spent_usd": 0.0}, {"spent_usd": 4.99}])

    async def snapshot():
        return next(snapshots)

    monkeypatch.setattr(kimi, "get_usage_snapshot", snapshot)
    monkeypatch.setattr(kimi.httpx, "AsyncClient", FakeHTTPClient)
    FakeHTTPClient.payload["usage"] = {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000}

    async def record(*args):
        raise AssertionError("Over-cap usage must not be recorded as a successful call")

    monkeypatch.setattr(kimi, "record_usage", record)
    result = await kimi.complete("small request", purpose="test", max_tokens=1)
    assert result.capped is True
    assert result.text == ""


@pytest.mark.asyncio
async def test_timeout_returns_none_without_retry(monkeypatch):
    monkeypatch.setattr(kimi, "get_usage_snapshot", _snapshot())
    monkeypatch.setattr(kimi.httpx, "AsyncClient", FakeHTTPClient)
    FakeHTTPClient.error = httpx.TimeoutException("timed out")
    assert await kimi.complete("test", purpose="test") is None
    assert len(FakeHTTPClient.requests) == 1


@pytest.mark.asyncio
async def test_usage_ledger_failure_returns_no_analysis(monkeypatch):
    monkeypatch.setattr(kimi, "get_usage_snapshot", _snapshot())
    monkeypatch.setattr(kimi.httpx, "AsyncClient", FakeHTTPClient)

    async def record(*args):
        raise RuntimeError("ledger unavailable")

    monkeypatch.setattr(kimi, "record_usage", record)
    assert await kimi.complete("test", purpose="test") is None


@pytest.mark.asyncio
async def test_usage_preflight_failure_blocks_http_call(monkeypatch):
    async def snapshot():
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(kimi, "get_usage_snapshot", snapshot)
    monkeypatch.setattr(kimi.httpx, "AsyncClient", FakeHTTPClient)
    assert await kimi.complete("test", purpose="test") is None
    assert FakeHTTPClient.requests == []


@pytest.mark.asyncio
async def test_billing_error_blocks_later_calls(monkeypatch):
    monkeypatch.setattr(kimi, "get_usage_snapshot", _snapshot())
    monkeypatch.setattr(kimi.httpx, "AsyncClient", FakeHTTPClient)
    FakeHTTPClient.status_code = 402
    first = await kimi.complete("test", purpose="test")
    second = await kimi.complete("test again", purpose="test")
    assert first.capped is True
    assert second.capped is True
    assert len(FakeHTTPClient.requests) == 1
