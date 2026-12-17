import asyncio
import json
from unittest.mock import AsyncMock

import httpx
import pytest

from src.llm import local_news
from src.markets.alpaca.adapter import AlpacaAdapter
from src.models.schemas import AnalystReport, MarketType, OrderRequest, TradeDirection


@pytest.fixture(autouse=True)
def reset_cache(monkeypatch):
    local_news._cache.clear()
    monkeypatch.setattr(local_news, "_lock", asyncio.Lock())


def response(content):
    return httpx.Response(
        200,
        request=httpx.Request("POST", "http://localhost/api/chat"),
        json={"done": True, "message": {"content": json.dumps(content)}},
    )


@pytest.mark.asyncio
async def test_valid_output_cached_and_bounded(monkeypatch):
    post = AsyncMock(
        return_value=response(
            {
                "stance": "bullish",
                "confidence": 0.6,
                "summary": "Raised outlook",
                "points": ["Raised outlook"],
            }
        )
    )
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    fallback = AnalystReport(role="news", headlines=["Raised outlook"])
    stories = [{"headline": "Raised outlook", "summary": "x" * 5000}] * 8
    first = await local_news.analyze_news("AAPL", stories, fallback)
    second = await local_news.analyze_news("AAPL", stories, fallback)
    assert first == second
    assert first.stance == "bullish"
    assert first.headlines == fallback.headlines
    assert post.await_count == 1
    payload = post.call_args.kwargs["json"]
    assert payload["think"] is False
    assert payload["options"]["num_ctx"] == 4096
    assert len(json.loads(payload["messages"][1]["content"])["articles"]) == 4


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content",
    [
        {"stance": "buy", "confidence": 0.6, "summary": "x", "points": ["x"]},
        {"stance": "bullish", "confidence": 8, "summary": "x", "points": ["x"]},
        {},
    ],
)
async def test_invalid_output_falls_back(monkeypatch, content):
    monkeypatch.setattr(httpx.AsyncClient, "post", AsyncMock(return_value=response(content)))
    fallback = AnalystReport(role="news")
    assert await local_news.analyze_news("AAPL", [{"headline": "x"}], fallback) is fallback


@pytest.mark.asyncio
async def test_offline_falls_back(monkeypatch):
    post = AsyncMock(side_effect=httpx.ConnectError("offline"))
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    fallback = AnalystReport(role="news")
    assert await local_news.analyze_news("AAPL", [{"headline": "x"}], fallback) is fallback
    assert await local_news.analyze_news("AAPL", [], fallback) is fallback
    assert post.await_count == 1


@pytest.mark.asyncio
async def test_queue_deadline_falls_back(monkeypatch):
    monkeypatch.setattr(local_news.settings, "local_news_timeout", 0.01)
    fallback = AnalystReport(role="news")
    async with local_news._lock:
        assert await local_news.analyze_news("AAPL", [{"headline": "x"}], fallback) is fallback


@pytest.mark.asyncio
@pytest.mark.parametrize("target", [None, 110])
async def test_rejected_protection_never_retried(target):
    adapter = AlpacaAdapter()
    await adapter._client.aclose()
    adapter._client = AsyncMock()
    adapter._client.post.return_value = httpx.Response(422, text="invalid protection")
    order = OrderRequest(
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        direction=TradeDirection.LONG,
        quantity=2,
        stop_price=95,
        limit_price=target,
    )
    result = await adapter.place_order(order)
    assert result.status == "rejected"
    assert adapter._client.post.await_count == 1
    payload = adapter._client.post.call_args.kwargs["json"]
    assert payload["stop_loss"] == {"stop_price": "95.0"}
    assert payload["order_class"] == ("bracket" if target else "oto")
