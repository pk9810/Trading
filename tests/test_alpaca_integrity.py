import json
from datetime import UTC, datetime

import pytest

from src.accounting import reconstruct
from src.markets.alpaca.adapter import AlpacaAdapter
from src.markets.alpaca.sessions import MarketSession
from src.markets.errors import BrokerDataUnavailable, MarketDataUnavailable
from src.models.schemas import MarketType, OrderRequest, Position, TradeDirection


class _Response:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self.payload = payload
        self.content = json.dumps(payload).encode()
        self.text = self.content.decode()

    def json(self):
        return self.payload


def _order(quantity=10):
    return OrderRequest(
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        direction=TradeDirection.LONG,
        quantity=quantity,
        stop_price=95,
        client_order_id="ait-test",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("filled_at", [None, "2026-08-17T15:00:00"])
async def test_priced_fill_without_aware_timestamp_is_not_a_success(filled_at):
    adapter = AlpacaAdapter()

    result = adapter._entry_result(
        _order(),
        {
            "id": "entry-1",
            "status": "filled",
            "filled_avg_price": "100.25",
            "filled_qty": "10",
            "filled_at": filled_at,
        },
    )

    assert result.status == "failed"
    assert result.filled_qty == 10
    assert result.filled_price == 100.25
    await adapter.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("price", "quantity"),
    [("NaN", "10"), ("Infinity", "10"), ("100.25", "NaN"), ("0", "10")],
)
async def test_non_finite_or_inconsistent_fill_is_not_recordable(price, quantity):
    adapter = AlpacaAdapter()

    result = adapter._entry_result(
        _order(),
        {
            "id": "entry-1",
            "status": "filled",
            "filled_avg_price": price,
            "filled_qty": quantity,
            "filled_at": "2026-08-17T15:00:00Z",
        },
    )

    assert result.status == "failed"
    await adapter.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("http_status", "expected"),
    [(500, "failed"), (503, "failed"), (408, "failed"), (409, "failed"), (429, "failed"), (422, "rejected")],
)
async def test_post_submission_http_ambiguity_is_not_a_clean_rejection(
    monkeypatch, http_status, expected
):
    adapter = AlpacaAdapter()

    async def post(_url, json):
        return _Response(http_status, {"code": "broker response"})

    monkeypatch.setattr(adapter._client, "post", post)
    result = await adapter._place_regular_order(_order())

    assert result.status == expected
    if expected == "failed":
        assert result.order_id.startswith("uncertain-")
    await adapter.close()


@pytest.mark.asyncio
async def test_naive_broker_activity_timestamp_fails_closed():
    adapter = AlpacaAdapter()

    async def activities(_path, _params):
        return [
            {
                "id": "fill-1",
                "order_id": "order-1",
                "symbol": "AAPL",
                "side": "buy",
                "qty": "1",
                "price": "100",
                "transaction_time": "2026-08-17T15:00:00",
            }
        ]

    adapter._get_activity_pages = activities
    with pytest.raises(BrokerDataUnavailable, match="Malformed broker fill"):
        await adapter.get_fills(datetime(2026, 8, 17, tzinfo=UTC))
    await adapter.close()


@pytest.mark.asyncio
async def test_naive_quote_timestamp_is_not_assumed_utc():
    adapter = AlpacaAdapter()

    with pytest.raises(MarketDataUnavailable, match="timezone"):
        adapter._validated_bid_ask(
            "AAPL",
            {
                "bp": 100,
                "ap": 100.1,
                "t": datetime(2026, 8, 17, 15, 0).isoformat(),
            },
            "iex",
        )
    await adapter.close()


@pytest.mark.asyncio
async def test_account_and_position_read_errors_are_not_replaced_with_defaults():
    adapter = AlpacaAdapter()

    async def account_error(_url, **_kwargs):
        return _Response(503, {"message": "unavailable"})

    adapter._client.get = account_error
    with pytest.raises(BrokerDataUnavailable, match="HTTP 503"):
        await adapter.get_equity()

    async def malformed_position(_url, **_kwargs):
        return _Response(200, [{"symbol": "AAPL", "qty": "1", "avg_entry_price": "100"}])

    adapter._client.get = malformed_position
    with pytest.raises(BrokerDataUnavailable, match="Malformed broker positions"):
        await adapter.get_positions()
    await adapter.close()


def test_pnl_residuals_must_match_actual_broker_positions():
    ledger = reconstruct(
        [
            {
                "id": "entry",
                "symbol": "AAPL",
                "side": "buy",
                "qty": "10",
                "price": "100",
                "transaction_time": "2026-08-17T15:00:00Z",
            },
            {
                "id": "partial-exit",
                "symbol": "AAPL",
                "side": "sell",
                "qty": "4",
                "price": "101",
                "transaction_time": "2026-08-17T16:00:00Z",
            },
        ]
    )

    def position(quantity, direction=TradeDirection.LONG):
        return Position(
            symbol="AAPL",
            market=MarketType.US_EQUITY,
            direction=direction,
            quantity=quantity,
            entry_price=100,
            current_price=101,
        )

    AlpacaAdapter._validate_ledger_positions(ledger, [position(6)])
    with pytest.raises(BrokerDataUnavailable, match="fill residuals"):
        AlpacaAdapter._validate_ledger_positions(ledger, [position(5)])
    with pytest.raises(BrokerDataUnavailable, match="fill residuals"):
        AlpacaAdapter._validate_ledger_positions(ledger, [])
    with pytest.raises(BrokerDataUnavailable, match="fill residuals"):
        AlpacaAdapter._validate_ledger_positions(ledger, [position(6, TradeDirection.SHORT)])
    with pytest.raises(BrokerDataUnavailable, match="duplicate symbol"):
        AlpacaAdapter._validate_ledger_positions(ledger, [position(3), position(3)])


@pytest.mark.asyncio
async def test_protective_stop_is_patched_to_actual_fill_quantity_and_rebased_stop():
    adapter = AlpacaAdapter()
    patches = []

    async def open_orders(_url, **_kwargs):
        return _Response(
            200,
            [{"id": "stop-1", "side": "sell", "type": "stop", "status": "new"}],
        )

    async def patch(url, json):
        patches.append((url, json))
        return _Response(
            200,
            {
                "id": "stop-1",
                "side": "sell",
                "type": "stop",
                "status": "new",
                "qty": json["qty"],
                "stop_price": json["stop_price"],
            },
        )

    adapter._client.get = open_orders
    adapter._client.patch = patch

    assert await adapter.reconcile_protective_stop(
        "AAPL", TradeDirection.LONG, 4, 94.876
    )
    assert patches == [
        (
            "https://paper-api.alpaca.markets/v2/orders/stop-1",
            {"qty": "4", "stop_price": "94.88"},
        )
    ]
    await adapter.close()


@pytest.mark.asyncio
async def test_matching_protective_stop_is_not_patched_again():
    adapter = AlpacaAdapter()

    async def matching_stop(_url, **_kwargs):
        return _Response(
            200,
            [
                {
                    "id": "stop-1",
                    "side": "sell",
                    "type": "stop",
                    "status": "new",
                    "qty": "4",
                    "stop_price": "94.88",
                }
            ],
        )

    async def unexpected_patch(*_args, **_kwargs):
        raise AssertionError("an already matching stop must not be patched")

    adapter._client.get = matching_stop
    adapter._client.patch = unexpected_patch

    assert await adapter.restore_protective_stop("AAPL", TradeDirection.LONG, 4, 94.876)
    await adapter.close()


@pytest.mark.asyncio
async def test_restore_protective_stop_recreates_canceled_stop():
    adapter = AlpacaAdapter()
    submissions = []

    async def no_open_stops(_url, **_kwargs):
        return _Response(200, [])

    async def post(_url, json):
        submissions.append(json)
        return _Response(
            201,
            {
                "id": "stop-restored",
                "side": "buy",
                "type": "stop",
                "status": "new",
                "qty": json["qty"],
                "stop_price": json["stop_price"],
            },
        )

    adapter._client.get = no_open_stops
    adapter._client.post = post

    assert await adapter.restore_protective_stop("AAPL", TradeDirection.SHORT, 3, 105)
    assert submissions == [
        {
            "symbol": "AAPL",
            "qty": "3",
            "side": "buy",
            "type": "stop",
            "stop_price": "105.0",
            "time_in_force": "day",
        }
    ]
    await adapter.close()


@pytest.mark.asyncio
async def test_protective_stop_rejects_fractional_or_sub_one_share_quantities():
    adapter = AlpacaAdapter()
    called = []

    async def get(*args, **kwargs):
        called.append((args, kwargs))
        raise AssertionError("invalid quantity must not trigger broker reads")

    adapter._client.get = get
    assert not await adapter.reconcile_protective_stop("AAPL", TradeDirection.LONG, 0.5, 95)
    assert not await adapter.reconcile_protective_stop("AAPL", TradeDirection.LONG, 1.5, 95)
    assert called == []
    await adapter.close()


@pytest.mark.asyncio
async def test_naive_bar_timestamp_is_rejected():
    adapter = AlpacaAdapter()

    async def bars(_url, **_kwargs):
        return _Response(
            200,
            {
                "bars": [
                    {
                        "t": "2026-08-17T15:00:00",
                        "o": 100,
                        "h": 101,
                        "l": 99,
                        "c": 100.5,
                        "v": 1000,
                    }
                ],
                "next_page_token": None,
            },
        )

    adapter._client.get = bars
    with pytest.raises(MarketDataUnavailable, match="timezone"):
        await adapter._fetch_bars("AAPL", "1Hour", "2026-08-17T00:00:00Z", 10)
    await adapter.close()


@pytest.mark.asyncio
async def test_non_finite_snapshot_values_fail_closed():
    adapter = AlpacaAdapter()
    snapshot = {
        "dailyBar": {"c": 100, "v": 1_000_000, "h": 101, "l": 99, "o": 100},
        "prevDailyBar": {"c": 99, "v": 900_000},
        "latestTrade": {"p": float("nan")},
        "latestQuote": {"bp": 99.9, "ap": 100.1},
    }

    assert adapter._parse_snapshot("AAPL", snapshot, None) is None
    await adapter.close()


@pytest.mark.asyncio
async def test_extended_close_reconciles_deterministic_id_without_resubmission():
    adapter = AlpacaAdapter()
    client_order_id = "aitc-deterministic-cleanup-0001"
    recovered = {
        "id": "cleanup-broker-order",
        "client_order_id": client_order_id,
        "status": "filled",
        "filled_qty": "10",
        "filled_avg_price": "99.99",
    }
    submissions = []

    async def session():
        return MarketSession.AFTER_HOURS

    async def get_exact(order_id):
        assert order_id == client_order_id
        return recovered

    async def unexpected_cancel(_symbol):
        raise AssertionError("a recovered terminal close must not be canceled or resubmitted")

    async def unexpected_post(*_args, **_kwargs):
        submissions.append(True)
        raise AssertionError("a recovered terminal close must not be resubmitted")

    adapter.trading_session = session
    adapter.get_order_by_client_order_id = get_exact
    adapter._cancel_symbol_orders = unexpected_cancel
    adapter._client.post = unexpected_post

    result = await adapter.close_position("AAPL", client_order_id=client_order_id)

    assert result.status == "filled"
    assert result.order_id == "cleanup-broker-order"
    assert result.client_order_id == client_order_id
    assert submissions == []
    await adapter.close()


def test_recovered_terminal_extended_rejection_keeps_retryable_status():
    result = AlpacaAdapter._extended_close_result(
        "AAPL",
        {
            "id": "rejected-cleanup",
            "client_order_id": "aitc-deterministic-cleanup-0001",
            "status": "rejected",
        },
        "aitc-deterministic-cleanup-0001",
        expected_quantity=None,
    )

    assert result.status == "rejected"
    assert result.filled_qty is None


@pytest.mark.asyncio
async def test_extended_close_reconciles_after_ambiguous_post_response():
    adapter = AlpacaAdapter()
    client_order_id = "aitc-deterministic-cleanup-0001"
    recovered = {
        "id": "accepted-cleanup",
        "client_order_id": client_order_id,
        "status": "filled",
        "filled_qty": "10",
        "filled_avg_price": "99.99",
    }
    lookups = 0
    submissions = 0

    async def session():
        return MarketSession.AFTER_HOURS

    async def get_exact(order_id):
        nonlocal lookups
        assert order_id == client_order_id
        lookups += 1
        return None if lookups == 1 else recovered

    async def cancel(_symbol):
        return True

    async def position(_url, **_kwargs):
        return _Response(200, {"qty": "10"})

    async def quote(_symbol, _session):
        return 99.0, 101.0

    async def lost_response(_url, json):
        nonlocal submissions
        submissions += 1
        assert json["client_order_id"] == client_order_id
        raise TimeoutError("broker accepted the order but the response was lost")

    adapter.trading_session = session
    adapter.get_order_by_client_order_id = get_exact
    adapter._cancel_symbol_orders = cancel
    adapter._latest_bid_ask = quote
    adapter._client.get = position
    adapter._client.post = lost_response

    result = await adapter.close_position("AAPL", client_order_id=client_order_id)

    assert result.status == "filled"
    assert result.order_id == "accepted-cleanup"
    assert lookups == 2
    assert submissions == 1
    await adapter.close()


@pytest.mark.asyncio
async def test_nan_position_quantity_fails_close_precheck_without_side_effects():
    adapter = AlpacaAdapter()

    async def session():
        return MarketSession.REGULAR

    async def malformed_position(_url, **_kwargs):
        return _Response(200, {"qty": "NaN"})

    async def unexpected_side_effect(*_args, **_kwargs):
        raise AssertionError("malformed position quantity must not cancel or submit anything")

    adapter.trading_session = session
    adapter._client.get = malformed_position
    adapter._open_symbol_orders = unexpected_side_effect
    adapter._cancel_symbol_orders = unexpected_side_effect
    adapter._client.delete = unexpected_side_effect
    adapter._client.post = unexpected_side_effect

    result = await adapter.close_position(
        "AAPL",
        expected_direction=TradeDirection.SHORT,
        expected_quantity=10,
    )

    assert result.status == "failed"
    await adapter.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("quantity", ["NaN", "Infinity", "-Infinity"])
async def test_extended_close_rejects_non_finite_position_quantity(quantity):
    adapter = AlpacaAdapter()

    async def session():
        return MarketSession.AFTER_HOURS

    async def cancel(_symbol):
        return True

    async def malformed_position(_url, **_kwargs):
        return _Response(200, {"qty": quantity})

    async def unexpected_order(*_args, **_kwargs):
        raise AssertionError("non-finite position quantity must not produce an order")

    adapter.trading_session = session
    adapter._cancel_symbol_orders = cancel
    adapter._client.get = malformed_position
    adapter._client.delete = unexpected_order
    adapter._client.post = unexpected_order

    result = await adapter.close_position("AAPL")

    assert result.status == "failed"
    await adapter.close()
