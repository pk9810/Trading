import json
from datetime import UTC, date, datetime, time

import pytest

from src.markets.alpaca.adapter import AlpacaAdapter
from src.markets.alpaca.sessions import NY_TZ, MarketSession, TradingDay
from src.markets.errors import MarketDataUnavailable
from src.models.schemas import MarketType, OrderRequest, TradeDirection


@pytest.fixture(autouse=True)
def extended_entry_test_opt_in(monkeypatch):
    """Extended-order mechanics are tested explicitly; production default stays off."""
    monkeypatch.setattr("src.markets.alpaca.adapter.settings.extended_hours_entries_enabled", True)


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.text = text
        self.content = json.dumps(self._payload).encode()

    def json(self):
        return self._payload


def order(reference=100.0):
    return OrderRequest(
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        direction=TradeDirection.LONG,
        quantity=10,
        stop_price=95,
        reference_price=reference,
    )


def filled(order_id="order-1", qty=10, price=100.01, status="filled"):
    return {
        "id": order_id,
        "status": status,
        "filled_qty": str(qty),
        "filled_avg_price": str(price),
        "filled_at": "2026-08-17T15:00:00Z",
    }


def patch_session(monkeypatch, adapter, session):
    async def current_session():
        return session

    monkeypatch.setattr(adapter, "trading_session", current_session)


def patch_quote(monkeypatch, adapter, bid=99.99, ask=100.01):
    async def latest_quote(_symbol, _session):
        return bid, ask

    monkeypatch.setattr(adapter, "_latest_bid_ask", latest_quote)


@pytest.mark.asyncio
async def test_regular_entry_keeps_market_order_and_broker_stop(monkeypatch):
    adapter = AlpacaAdapter()
    patch_session(monkeypatch, adapter, MarketSession.REGULAR)
    requests = []

    async def post(_url, json):
        requests.append(json)
        return FakeResponse(201, filled(price=100))

    monkeypatch.setattr(adapter._client, "post", post)
    result = await adapter.place_order(order())

    assert result.status == "filled"
    assert requests[0]["type"] == "market"
    assert requests[0]["order_class"] == "oto"
    assert requests[0]["stop_loss"] == {"stop_price": "95.0"}
    assert "extended_hours" not in requests[0]
    await adapter.close()


def test_intraday_entry_and_liquidation_cutoff_boundaries():
    adapter = AlpacaAdapter()
    trading_date = date(2026, 12, 21)
    adapter._calendar_days = {
        trading_date: TradingDay(regular_open=time(9, 30), regular_close=time(16, 0))
    }
    adapter._calendar_start = trading_date
    adapter._calendar_end = trading_date

    before_entry_cutoff = datetime(2026, 12, 21, 14, 59, 59, tzinfo=NY_TZ)
    at_entry_cutoff = datetime(2026, 12, 21, 15, 0, tzinfo=NY_TZ)
    before_liquidation = datetime(2026, 12, 21, 15, 29, 59, tzinfo=NY_TZ)
    at_liquidation = datetime(2026, 12, 21, 15, 30, tzinfo=NY_TZ)

    assert not adapter.intraday_entry_cutoff_passed(before_entry_cutoff)
    assert adapter.intraday_entry_cutoff_passed(at_entry_cutoff)
    assert not adapter.intraday_liquidation_due(at_entry_cutoff)
    assert not adapter.intraday_liquidation_due(before_liquidation)
    assert adapter.intraday_liquidation_due(at_liquidation)


@pytest.mark.asyncio
async def test_regular_entry_is_rejected_at_final_broker_boundary_after_cutoff(monkeypatch):
    adapter = AlpacaAdapter()
    patch_session(monkeypatch, adapter, MarketSession.REGULAR)
    monkeypatch.setattr(adapter, "intraday_entry_cutoff_passed", lambda: True)
    submitted = []

    async def post(*args, **kwargs):
        submitted.append((args, kwargs))
        return FakeResponse(201, filled())

    monkeypatch.setattr(adapter._client, "post", post)
    result = await adapter.place_order(order())

    assert result.status == "rejected"
    assert submitted == []
    await adapter.close()


@pytest.mark.asyncio
async def test_extended_entry_is_disabled_unless_explicitly_enabled(monkeypatch):
    adapter = AlpacaAdapter()
    patch_session(monkeypatch, adapter, MarketSession.OVERNIGHT)
    monkeypatch.setattr("src.markets.alpaca.adapter.settings.extended_hours_entries_enabled", False)
    submitted = []

    async def post(*args, **kwargs):
        submitted.append((args, kwargs))
        return FakeResponse(201, filled())

    monkeypatch.setattr(adapter._client, "post", post)
    result = await adapter.place_order(order())

    assert result.status == "rejected"
    assert submitted == []
    await adapter.close()


@pytest.mark.asyncio
async def test_overnight_entry_is_limit_only_and_uses_asset_eligibility(monkeypatch):
    adapter = AlpacaAdapter()
    patch_session(monkeypatch, adapter, MarketSession.OVERNIGHT)
    patch_quote(monkeypatch, adapter)
    requests = []
    eligibility = []

    async def is_overnight_tradable(symbol):
        eligibility.append(symbol)
        return True

    async def post(_url, json):
        requests.append(json)
        return FakeResponse(201, filled())

    monkeypatch.setattr(adapter._universe, "is_overnight_tradable", is_overnight_tradable)
    monkeypatch.setattr(adapter._client, "post", post)
    result = await adapter.place_order(order())

    assert eligibility == ["AAPL"]
    assert result.status == "filled"
    assert len(requests) == 1
    client_order_id = requests[0].pop("client_order_id")
    assert client_order_id.startswith("ait-") and len(client_order_id) == 36
    assert requests == [
        {
            "symbol": "AAPL",
            "qty": "10",
            "side": "buy",
            "type": "limit",
            "limit_price": "100.01",
            "time_in_force": "day",
            "extended_hours": True,
        }
    ]
    await adapter.close()


@pytest.mark.asyncio
async def test_overnight_ineligible_asset_never_submits_order(monkeypatch):
    adapter = AlpacaAdapter()
    patch_session(monkeypatch, adapter, MarketSession.OVERNIGHT)
    submitted = []

    async def is_overnight_tradable(_symbol):
        return False

    async def post(*args, **kwargs):
        submitted.append((args, kwargs))
        return FakeResponse(201, filled())

    monkeypatch.setattr(adapter._universe, "is_overnight_tradable", is_overnight_tradable)
    monkeypatch.setattr(adapter._client, "post", post)
    result = await adapter.place_order(order())

    assert result.status == "rejected"
    assert submitted == []
    await adapter.close()


@pytest.mark.asyncio
async def test_extended_entry_rejects_excessive_slippage(monkeypatch):
    adapter = AlpacaAdapter()
    patch_session(monkeypatch, adapter, MarketSession.PRE_MARKET)
    patch_quote(monkeypatch, adapter, bid=100.5, ask=100.6)
    submitted = []

    async def post(*args, **kwargs):
        submitted.append((args, kwargs))
        return FakeResponse(201, filled())

    monkeypatch.setattr(adapter._client, "post", post)
    result = await adapter.place_order(order(reference=100))

    assert result.status == "rejected"
    assert submitted == []
    await adapter.close()


@pytest.mark.asyncio
async def test_unfilled_extended_entry_is_canceled(monkeypatch):
    adapter = AlpacaAdapter()
    patch_session(monkeypatch, adapter, MarketSession.AFTER_HOURS)
    patch_quote(monkeypatch, adapter)
    canceled = []

    async def post(_url, json):
        return FakeResponse(201, {"id": "entry-1", "status": "new"})

    async def wait_for_fill(_order_id, data):
        return data

    async def cancel_and_fetch(order_id, data):
        canceled.append(order_id)
        return {"id": order_id, "status": "canceled", "filled_qty": "0"}

    monkeypatch.setattr(adapter._client, "post", post)
    monkeypatch.setattr(adapter, "_wait_for_fill", wait_for_fill)
    monkeypatch.setattr(adapter, "_cancel_and_fetch", cancel_and_fetch)
    result = await adapter.place_order(order())

    assert canceled == ["entry-1"]
    assert result.status == "canceled"
    assert result.filled_price is None
    await adapter.close()


@pytest.mark.asyncio
async def test_partially_filled_canceled_entry_remains_tracked(monkeypatch):
    adapter = AlpacaAdapter()
    patch_session(monkeypatch, adapter, MarketSession.OVERNIGHT)
    patch_quote(monkeypatch, adapter)

    async def is_overnight_tradable(_symbol):
        return True

    async def post(_url, json):
        return FakeResponse(201, {"id": "entry-2", "status": "partially_filled"})

    async def wait_for_fill(_order_id, data):
        return data

    async def cancel_and_fetch(order_id, _data):
        return filled(order_id=order_id, qty=4, status="canceled")

    monkeypatch.setattr(adapter._universe, "is_overnight_tradable", is_overnight_tradable)
    monkeypatch.setattr(adapter._client, "post", post)
    monkeypatch.setattr(adapter, "_wait_for_fill", wait_for_fill)
    monkeypatch.setattr(adapter, "_cancel_and_fetch", cancel_and_fetch)
    result = await adapter.place_order(order())

    assert result.status == "filled"
    assert result.filled_qty == 4
    assert result.filled_price == 100.01
    await adapter.close()


@pytest.mark.asyncio
async def test_extended_close_cancels_open_orders_and_uses_limit(monkeypatch):
    adapter = AlpacaAdapter()
    patch_session(monkeypatch, adapter, MarketSession.OVERNIGHT)
    patch_quote(monkeypatch, adapter)
    requests = []

    async def get(url, **kwargs):
        assert url.endswith("/v2/positions/AAPL")
        return FakeResponse(200, {"qty": "10"})

    async def cancel_symbol_orders(symbol):
        assert symbol == "AAPL"
        return True

    async def post(_url, json):
        requests.append(json)
        return FakeResponse(201, filled(order_id="close-1", qty=10, price=99.99))

    monkeypatch.setattr(adapter._client, "get", get)
    monkeypatch.setattr(adapter, "_cancel_symbol_orders", cancel_symbol_orders)
    monkeypatch.setattr(adapter._client, "post", post)
    result = await adapter.close_position("AAPL")

    assert result.status == "filled"
    assert requests == [
        {
            "symbol": "AAPL",
            "qty": "10.0",
            "side": "sell",
            "type": "limit",
            "limit_price": "99.99",
            "time_in_force": "day",
            "extended_hours": True,
        }
    ]
    await adapter.close()


@pytest.mark.asyncio
async def test_partial_extended_close_is_not_reported_as_closed(monkeypatch):
    adapter = AlpacaAdapter()
    patch_session(monkeypatch, adapter, MarketSession.PRE_MARKET)
    patch_quote(monkeypatch, adapter)

    async def get(url, **kwargs):
        return FakeResponse(200, {"qty": "10"})

    async def cancel_symbol_orders(_symbol):
        return True

    async def post(_url, json):
        return FakeResponse(201, {"id": "close-2", "status": "partially_filled"})

    async def wait_for_fill(_order_id, data):
        return data

    async def cancel_and_fetch(order_id, _data):
        return filled(order_id=order_id, qty=4, status="canceled")

    monkeypatch.setattr(adapter._client, "get", get)
    monkeypatch.setattr(adapter, "_cancel_symbol_orders", cancel_symbol_orders)
    monkeypatch.setattr(adapter._client, "post", post)
    monkeypatch.setattr(adapter, "_wait_for_fill", wait_for_fill)
    monkeypatch.setattr(adapter, "_cancel_and_fetch", cancel_and_fetch)
    result = await adapter.close_position("AAPL")

    assert result.status == "failed"
    await adapter.close()


@pytest.mark.asyncio
async def test_closed_market_entry_is_never_submitted(monkeypatch):
    adapter = AlpacaAdapter()
    patch_session(monkeypatch, adapter, MarketSession.CLOSED)
    submitted = []

    async def post(*args, **kwargs):
        submitted.append((args, kwargs))
        return FakeResponse(201, filled())

    monkeypatch.setattr(adapter._client, "post", post)
    result = await adapter.place_order(order())

    assert result.status == "rejected"
    assert submitted == []
    await adapter.close()


@pytest.mark.asyncio
async def test_unfilled_regular_entry_is_also_canceled(monkeypatch):
    adapter = AlpacaAdapter()
    patch_session(monkeypatch, adapter, MarketSession.REGULAR)
    canceled = []

    async def post(_url, json):
        return FakeResponse(201, {"id": "regular-1", "status": "new"})

    async def wait_for_fill(_order_id, data):
        return data

    async def cancel_and_fetch(order_id, _data):
        canceled.append(order_id)
        return {"id": order_id, "status": "canceled", "filled_qty": "0"}

    monkeypatch.setattr(adapter._client, "post", post)
    monkeypatch.setattr(adapter, "_wait_for_fill", wait_for_fill)
    monkeypatch.setattr(adapter, "_cancel_and_fetch", cancel_and_fetch)
    result = await adapter.place_order(order())

    assert canceled == ["regular-1"]
    assert result.status == "canceled"
    await adapter.close()


@pytest.mark.asyncio
async def test_unconfirmed_partial_entry_is_not_reported_as_filled(monkeypatch):
    adapter = AlpacaAdapter()
    patch_session(monkeypatch, adapter, MarketSession.AFTER_HOURS)
    patch_quote(monkeypatch, adapter)

    partial = filled(order_id="uncertain-1", qty=4, status="partially_filled")

    async def post(_url, json):
        return FakeResponse(201, partial)

    async def wait_for_fill(_order_id, data):
        return data

    async def cancel_and_fetch(_order_id, data):
        return data

    monkeypatch.setattr(adapter._client, "post", post)
    monkeypatch.setattr(adapter, "_wait_for_fill", wait_for_fill)
    monkeypatch.setattr(adapter, "_cancel_and_fetch", cancel_and_fetch)
    result = await adapter.place_order(order())

    assert result.status == "failed"
    assert result.filled_qty == 4
    await adapter.close()


@pytest.mark.asyncio
async def test_filled_close_with_short_quantity_is_not_reported_as_closed(monkeypatch):
    adapter = AlpacaAdapter()
    patch_session(monkeypatch, adapter, MarketSession.OVERNIGHT)
    patch_quote(monkeypatch, adapter)

    async def get(_url, **kwargs):
        return FakeResponse(200, {"qty": "10"})

    async def cancel_symbol_orders(_symbol):
        return True

    async def post(_url, json):
        return FakeResponse(201, filled(order_id="short-close", qty=4, price=99.99))

    monkeypatch.setattr(adapter._client, "get", get)
    monkeypatch.setattr(adapter, "_cancel_symbol_orders", cancel_symbol_orders)
    monkeypatch.setattr(adapter._client, "post", post)
    result = await adapter.close_position("AAPL")

    assert result.status == "failed"
    await adapter.close()


@pytest.mark.asyncio
async def test_extended_order_rejects_stale_quote(monkeypatch):
    from datetime import datetime, timedelta

    adapter = AlpacaAdapter()
    stale = (datetime.now(UTC) - timedelta(minutes=30)).isoformat()

    async def get(_url, **kwargs):
        return FakeResponse(
            200,
            {"quote": {"bp": 99.99, "ap": 100.01, "t": stale}},
        )

    monkeypatch.setattr(adapter._client, "get", get)
    with pytest.raises(RuntimeError, match="Stale iex quote"):
        await adapter._latest_bid_ask("AAPL", MarketSession.PRE_MARKET)
    await adapter.close()


@pytest.mark.asyncio
async def test_extended_cleanup_cancels_orders_even_without_a_position(monkeypatch):
    adapter = AlpacaAdapter()
    patch_session(monkeypatch, adapter, MarketSession.OVERNIGHT)
    canceled = []

    async def cancel_symbol_orders(symbol):
        canceled.append(symbol)
        return True

    async def get(url, **kwargs):
        assert url.endswith("/v2/positions/AAPL")
        return FakeResponse(404)

    monkeypatch.setattr(adapter, "_cancel_symbol_orders", cancel_symbol_orders)
    monkeypatch.setattr(adapter._client, "get", get)
    result = await adapter.close_position("AAPL")

    assert canceled == ["AAPL"]
    assert result.status == "filled"
    await adapter.close()


@pytest.mark.asyncio
async def test_symbol_cancellation_requires_a_terminal_order_status(monkeypatch):
    adapter = AlpacaAdapter()
    checked = []

    async def get(_url, **kwargs):
        return FakeResponse(200, [{"id": "open-1", "status": "new"}])

    async def cancel_and_fetch(order_id, data):
        checked.append(order_id)
        return data

    monkeypatch.setattr(adapter._client, "get", get)
    monkeypatch.setattr(adapter, "_cancel_and_fetch", cancel_and_fetch)

    assert await adapter._cancel_symbol_orders("AAPL") is False
    assert checked == ["open-1"]
    await adapter.close()


@pytest.mark.asyncio
async def test_missing_calendar_fails_order_routing_closed(monkeypatch):
    adapter = AlpacaAdapter()

    async def no_calendar(_now):
        return None

    monkeypatch.setattr(adapter, "_refresh_calendar", no_calendar)

    assert await adapter.trading_session() is MarketSession.CLOSED
    with pytest.raises(MarketDataUnavailable, match="calendar is unavailable"):
        await adapter.trading_session(require_known=True)
    await adapter.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("session", [MarketSession.REGULAR, MarketSession.OVERNIGHT])
async def test_ambiguous_submission_failure_requires_reconciliation(monkeypatch, session):
    adapter = AlpacaAdapter()
    patch_session(monkeypatch, adapter, session)
    patch_quote(monkeypatch, adapter)

    async def is_overnight_tradable(_symbol):
        return True

    async def post(_url, json):
        raise RuntimeError("connection lost after send")

    monkeypatch.setattr(adapter._universe, "is_overnight_tradable", is_overnight_tradable)
    monkeypatch.setattr(adapter._client, "post", post)
    result = await adapter.place_order(order())

    assert result.status == "failed"
    await adapter.close()


@pytest.mark.asyncio
async def test_regular_cleanup_cancels_orders_even_without_a_position(monkeypatch):
    adapter = AlpacaAdapter()
    patch_session(monkeypatch, adapter, MarketSession.REGULAR)
    canceled = []

    async def cancel_symbol_orders(symbol, orders=None):
        canceled.append(symbol)
        return True

    async def delete(url, **kwargs):
        assert url.endswith("/v2/positions/AAPL")
        return FakeResponse(404)

    async def open_orders(_symbol):
        return []

    monkeypatch.setattr(adapter, "_open_symbol_orders", open_orders)
    monkeypatch.setattr(adapter, "_cancel_symbol_orders", cancel_symbol_orders)
    monkeypatch.setattr(adapter._client, "delete", delete)
    result = await adapter.close_position("AAPL")

    assert canceled == ["AAPL"]
    assert result.status == "filled"
    await adapter.close()


@pytest.mark.asyncio
async def test_failed_regular_close_restores_stop_for_remaining_quantity(monkeypatch):
    adapter = AlpacaAdapter()
    patch_session(monkeypatch, adapter, MarketSession.REGULAR)
    original_stop = {
        "id": "stop-1",
        "side": "sell",
        "type": "stop",
        "status": "new",
        "stop_price": "95.00",
        "time_in_force": "day",
    }
    restored = []

    async def open_orders(_symbol):
        return [original_stop]

    async def cancel_and_fetch(_order_id, data):
        return {**data, "status": "canceled"}

    async def delete(_url, **_kwargs):
        return FakeResponse(500, text="close unavailable")

    async def get(url, **_kwargs):
        if url.endswith("/v2/positions/AAPL"):
            return FakeResponse(200, {"qty": "6"})
        if url.endswith("/v2/orders"):
            return FakeResponse(200, [])
        raise AssertionError(url)

    async def post(_url, json):
        restored.append(json)
        return FakeResponse(
            201,
            {
                "id": "stop-2",
                "side": "sell",
                "type": "stop",
                "status": "new",
                "qty": json["qty"],
                "stop_price": json["stop_price"],
            },
        )

    monkeypatch.setattr(adapter, "_open_symbol_orders", open_orders)
    monkeypatch.setattr(adapter, "_cancel_and_fetch", cancel_and_fetch)
    monkeypatch.setattr(adapter._client, "delete", delete)
    monkeypatch.setattr(adapter._client, "get", get)
    monkeypatch.setattr(adapter._client, "post", post)

    result = await adapter.close_position("AAPL")

    assert result.status == "failed"
    assert restored == [
        {
            "symbol": "AAPL",
            "qty": "6",
            "side": "sell",
            "type": "stop",
            "stop_price": "95.0",
            "time_in_force": "day",
        }
    ]
    await adapter.close()


@pytest.mark.asyncio
async def test_partial_regular_close_restores_residual_stop(monkeypatch):
    adapter = AlpacaAdapter()
    patch_session(monkeypatch, adapter, MarketSession.REGULAR)
    original_stop = {
        "id": "stop-1",
        "side": "sell",
        "type": "stop",
        "status": "new",
        "stop_price": "95.00",
        "time_in_force": "day",
    }
    restored = []

    async def open_orders(_symbol):
        return [original_stop]

    async def cancel_and_fetch(_order_id, data):
        return {**data, "status": "canceled"}

    async def delete(_url, **_kwargs):
        return FakeResponse(200, filled(order_id="close-1", qty=4, price=100))

    async def wait_for_fill(_order_id, data):
        return data

    async def get(url, **_kwargs):
        if url.endswith("/v2/positions/AAPL"):
            return FakeResponse(200, {"qty": "6"})
        if url.endswith("/v2/orders"):
            return FakeResponse(200, [])
        raise AssertionError(url)

    async def post(_url, json):
        restored.append(json)
        return FakeResponse(
            201,
            {
                "id": "stop-2",
                "side": "sell",
                "type": "stop",
                "status": "new",
                "qty": json["qty"],
                "stop_price": json["stop_price"],
            },
        )

    monkeypatch.setattr(adapter, "_open_symbol_orders", open_orders)
    monkeypatch.setattr(adapter, "_cancel_and_fetch", cancel_and_fetch)
    monkeypatch.setattr(adapter._client, "delete", delete)
    monkeypatch.setattr(adapter, "_wait_for_fill", wait_for_fill)
    monkeypatch.setattr(adapter._client, "get", get)
    monkeypatch.setattr(adapter._client, "post", post)

    result = await adapter.close_position("AAPL")

    assert result.status == "filled"
    assert result.filled_qty == 4
    assert restored[0]["qty"] == "6"
    assert restored[0]["stop_price"] == "95.0"
    await adapter.close()


@pytest.mark.asyncio
async def test_flat_regular_close_does_not_recreate_stop(monkeypatch):
    adapter = AlpacaAdapter()
    patch_session(monkeypatch, adapter, MarketSession.REGULAR)
    original_stop = {
        "id": "stop-1",
        "side": "sell",
        "type": "stop",
        "status": "new",
        "stop_price": "95.00",
        "time_in_force": "day",
    }
    submitted = []

    async def open_orders(_symbol):
        return [original_stop]

    async def cancel_and_fetch(_order_id, data):
        return {**data, "status": "canceled"}

    async def delete(_url, **_kwargs):
        return FakeResponse(200, filled(order_id="close-1", qty=10, price=100))

    async def wait_for_fill(_order_id, data):
        return data

    async def get(url, **_kwargs):
        assert url.endswith("/v2/positions/AAPL")
        return FakeResponse(404)

    async def post(*args, **kwargs):
        submitted.append((args, kwargs))
        raise AssertionError("a flat position must not receive a new stop")

    monkeypatch.setattr(adapter, "_open_symbol_orders", open_orders)
    monkeypatch.setattr(adapter, "_cancel_and_fetch", cancel_and_fetch)
    monkeypatch.setattr(adapter._client, "delete", delete)
    monkeypatch.setattr(adapter, "_wait_for_fill", wait_for_fill)
    monkeypatch.setattr(adapter._client, "get", get)
    monkeypatch.setattr(adapter._client, "post", post)

    result = await adapter.close_position("AAPL")

    assert result.status == "filled"
    assert submitted == []
    await adapter.close()
