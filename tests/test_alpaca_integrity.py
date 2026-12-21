import json
from datetime import UTC, datetime, timedelta

import pytest

from src.accounting import reconstruct
from src.markets.alpaca.adapter import AlpacaAdapter
from src.markets.alpaca.sessions import MarketSession
from src.markets.errors import BrokerDataUnavailable, MarketDataUnavailable
from src.models.schemas import MarketType, OrderRequest, OrderResult, Position, TradeDirection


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


async def _own_entry(adapter, order_id, quantity=10, direction=TradeDirection.LONG):
    """Establish ownership through the same terminal fill path as production."""

    async def fill(order):
        return OrderResult(
            order_id=order_id,
            symbol=order.symbol,
            status="filled",
            filled_price=100,
            filled_qty=quantity,
            filled_at=datetime.now(UTC),
            client_order_id=order.client_order_id,
        )

    adapter._place_order_locked = fill
    result = await adapter.place_order(
        OrderRequest(
            symbol="AAPL",
            market=MarketType.US_EQUITY,
            direction=direction,
            quantity=quantity,
            client_order_id=f"ait-owner-{order_id}",
        )
    )
    assert result.status == "filled"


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
async def test_short_regular_entry_submits_sell_limit_with_attached_stop(monkeypatch):
    adapter = AlpacaAdapter()
    submissions = []

    async def post(_url, json):
        submissions.append(json)
        return _Response(
            201,
            {
                "id": "short-entry",
                "client_order_id": json["client_order_id"],
                "symbol": "AAPL",
                "side": "sell",
                "status": "filled",
                "filled_qty": "3",
                "filled_avg_price": "100.10",
                "filled_at": "2026-08-17T15:00:00Z",
            },
        )

    monkeypatch.setattr(adapter._client, "post", post)
    order = OrderRequest(
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        direction=TradeDirection.SHORT,
        quantity=3,
        entry_limit_price=99.50,
        stop_price=105,
        client_order_id="ait-short",
    )

    result = await adapter._place_regular_order(order)

    assert result.status == "filled"
    assert submissions == [
        {
            "symbol": "AAPL",
            "qty": "3",
            "side": "sell",
            "type": "limit",
            "time_in_force": "day",
            "client_order_id": "ait-short",
            "limit_price": "99.5",
            "order_class": "oto",
            "stop_loss": {"stop_price": "105.0"},
        }
    ]
    await adapter.close()


@pytest.mark.asyncio
async def test_short_extended_close_submits_buy_limit_at_ask():
    adapter = AlpacaAdapter()
    submissions = []

    async def cancel(_symbol):
        return True

    async def position(_url, **_kwargs):
        return _Response(200, {"qty": "-3"})

    async def quote(_symbol, _session):
        return 99.90, 100.10

    async def post(_url, json):
        submissions.append(json)
        return _Response(
            201,
            {
                "id": "short-close",
                "status": "filled",
                "filled_qty": "3",
                "filled_avg_price": "100.10",
            },
        )

    adapter._cancel_symbol_orders = cancel
    adapter._client.get = position
    adapter._latest_bid_ask = quote
    adapter._client.post = post

    result = await adapter._close_extended_position("AAPL", MarketSession.AFTER_HOURS)

    assert result.status == "filled"
    assert result.filled_qty == 3
    assert submissions == [
        {
            "symbol": "AAPL",
            "qty": "3.0",
            "side": "buy",
            "type": "limit",
            "limit_price": "100.1",
            "time_in_force": "day",
            "extended_hours": True,
        }
    ]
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
                "symbol": "AAPL",
                "side": "sell",
                "type": "stop",
                "status": "new",
                "qty": json["qty"],
                "stop_price": json["stop_price"],
            },
        )

    adapter._client.get = open_orders
    adapter._client.patch = patch

    await _own_entry(adapter, "order-entry", 4)
    assert await adapter.reconcile_protective_stop(
        "AAPL",
        TradeDirection.LONG,
        4,
        94.876,
        expected_entry_order_id="order-entry",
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

    await _own_entry(adapter, "order-entry", 4)
    assert await adapter.restore_protective_stop(
        "AAPL",
        TradeDirection.LONG,
        4,
        94.876,
        expected_entry_order_id="order-entry",
    )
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
                "client_order_id": json["client_order_id"],
                "symbol": "AAPL",
                "side": "buy",
                "type": "stop",
                "status": "new",
                "qty": json["qty"],
                "stop_price": json["stop_price"],
                "time_in_force": json["time_in_force"],
            },
        )

    adapter._client.get = no_open_stops
    adapter._client.post = post

    await _own_entry(adapter, "order-entry", 3, TradeDirection.SHORT)
    assert await adapter.restore_protective_stop(
        "AAPL",
        TradeDirection.SHORT,
        3,
        105,
        expected_entry_order_id="order-entry",
    )
    assert len(submissions) == 1
    client_order_id = submissions[0].pop("client_order_id")
    assert client_order_id.startswith("aips-")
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
async def test_close_rejects_same_quantity_position_from_a_new_entry_cycle():
    adapter = AlpacaAdapter()
    opened_at = datetime.now(UTC) - timedelta(minutes=10)

    async def session():
        return MarketSession.REGULAR

    async def broker_state(url, **_kwargs):
        if url.endswith("/v2/positions/AAPL"):
            return _Response(200, {"qty": "10", "avg_entry_price": "100"})
        if url.endswith("/v2/orders"):
            return _Response(200, orders)
        raise AssertionError(f"unexpected broker read: {url}")

    fills = [
        {
            "id": "old-entry",
            "order_id": "order-old",
            "symbol": "AAPL",
            "side": "buy",
            "qty": 10,
            "price": 95,
            "time": opened_at,
        },
        {
            "id": "old-exit",
            "order_id": "order-old-exit",
            "symbol": "AAPL",
            "side": "sell",
            "qty": 10,
            "price": 90,
            "time": opened_at + timedelta(minutes=5),
        },
        {
            "id": "new-entry",
            "order_id": "order-new",
            "symbol": "AAPL",
            "side": "buy",
            "qty": 10,
            "price": 100,
            "time": opened_at + timedelta(minutes=6),
        },
    ]
    orders = [
        {
            "id": "order-new",
            "symbol": "AAPL",
            "side": "buy",
            "status": "filled",
            "filled_qty": "10",
            "filled_avg_price": "100",
            "submitted_at": (opened_at + timedelta(minutes=6)).isoformat(),
            "filled_at": (opened_at + timedelta(minutes=6)).isoformat(),
        },
        {
            "id": "order-old-exit",
            "symbol": "AAPL",
            "side": "sell",
            "status": "filled",
            "filled_qty": "10",
            "filled_avg_price": "90",
            "submitted_at": (opened_at + timedelta(minutes=5)).isoformat(),
            "filled_at": (opened_at + timedelta(minutes=5)).isoformat(),
        },
        {
            "id": "order-old",
            "symbol": "AAPL",
            "side": "buy",
            "status": "filled",
            "filled_qty": "10",
            "filled_avg_price": "95",
            "submitted_at": opened_at.isoformat(),
            "filled_at": opened_at.isoformat(),
        },
    ]

    async def activities(_after):
        return fills

    async def unexpected_side_effect(*_args, **_kwargs):
        raise AssertionError("a new fill cycle must not be closed by the old trade")

    adapter.trading_session = session
    adapter._client.get = broker_state
    adapter.get_fills = activities
    adapter._open_symbol_orders = unexpected_side_effect
    adapter._cancel_symbol_orders = unexpected_side_effect
    adapter._client.delete = unexpected_side_effect
    adapter._client.post = unexpected_side_effect

    await _own_entry(adapter, "order-new")
    result = await adapter.close_position(
        "AAPL",
        expected_direction=TradeDirection.LONG,
        expected_quantity=10,
        expected_entry_order_id="order-old",
        expected_entry_opened_at=opened_at,
    )

    assert result.status == "failed"
    assert await adapter._entry_order_owns_open_position(
        "AAPL", "order-new", opened_at, TradeDirection.LONG, 10
    )
    await adapter.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("delayed_activities", [True, False])
async def test_close_rejects_reentry_when_activities_are_delayed_or_reordered(
    delayed_activities,
):
    adapter = AlpacaAdapter()
    stamp = datetime.now(UTC) - timedelta(minutes=10)
    old_entry = {
        "id": "old-entry",
        "order_id": "order-old",
        "symbol": "AAPL",
        "side": "buy",
        "qty": 10,
        "price": 100,
        "time": stamp,
    }
    old_exit = dict(
        old_entry,
        id="old-exit",
        order_id="order-old-exit",
        side="sell",
        time=stamp if not delayed_activities else stamp + timedelta(minutes=1),
    )
    new_entry = dict(
        old_entry,
        id="new-entry",
        order_id="order-new",
        time=stamp if not delayed_activities else stamp + timedelta(minutes=2),
    )
    fills = [old_entry] if delayed_activities else [old_exit, new_entry, old_entry]

    def order(order_id, side, submitted_offset, filled_at):
        return {
            "id": order_id,
            "symbol": "AAPL",
            "side": side,
            "status": "filled",
            "filled_qty": "10",
            "filled_avg_price": "100",
            "submitted_at": (stamp + timedelta(seconds=submitted_offset)).isoformat(),
            "filled_at": filled_at.isoformat(),
        }

    orders = [
        order("order-new", "buy", 3, new_entry["time"]),
        order("order-old-exit", "sell", 2, old_exit["time"]),
        order("order-old", "buy", 1, stamp),
    ]

    async def session():
        return MarketSession.REGULAR

    async def broker_state(url, **_kwargs):
        if url.endswith("/v2/positions/AAPL"):
            # Identical prices ensure only current order ownership can reject this.
            return _Response(200, {"qty": "10", "avg_entry_price": "100"})
        if url.endswith("/v2/orders"):
            return _Response(200, orders)
        raise AssertionError(f"unexpected broker read: {url}")

    async def activities(_after):
        return fills

    async def unexpected_side_effect(*_args, **_kwargs):
        raise AssertionError("delayed/reordered activities must not authorize a close")

    adapter.trading_session = session
    adapter._client.get = broker_state
    adapter.get_fills = activities
    adapter._open_symbol_orders = unexpected_side_effect
    adapter._cancel_symbol_orders = unexpected_side_effect
    adapter._client.delete = unexpected_side_effect
    adapter._client.post = unexpected_side_effect

    await _own_entry(adapter, "order-new")
    result = await adapter.close_position(
        "AAPL",
        expected_direction=TradeDirection.LONG,
        expected_quantity=10,
        expected_entry_order_id="order-old",
        expected_entry_opened_at=stamp,
    )

    assert result.status == "failed"
    await adapter.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_first", [True, False])
async def test_close_allows_same_timestamp_partial_exit_in_any_activity_order(exit_first):
    adapter = AlpacaAdapter()
    stamp = datetime.now(UTC) - timedelta(minutes=10)
    entry = {
        "id": "entry",
        "order_id": "order-entry",
        "symbol": "AAPL",
        "side": "buy",
        "qty": 10,
        "price": 95,
        "time": stamp,
    }
    partial_exit = dict(
        entry,
        id="partial-exit",
        order_id="order-exit",
        side="sell",
        qty=5,
    )
    orders = [
        {
            "id": "order-exit",
            "symbol": "AAPL",
            "side": "sell",
            "status": "filled",
            "filled_qty": "5",
            "filled_avg_price": "95",
            "submitted_at": (stamp - timedelta(seconds=1)).isoformat(),
            "filled_at": stamp.isoformat(),
        },
        {
            "id": "order-entry",
            "symbol": "AAPL",
            "side": "buy",
            "status": "filled",
            "filled_qty": "10",
            "filled_avg_price": "95",
            "submitted_at": (stamp - timedelta(seconds=2)).isoformat(),
            "filled_at": stamp.isoformat(),
        },
    ]

    async def session():
        return MarketSession.REGULAR

    async def broker_state(url, **_kwargs):
        if url.endswith("/v2/positions/AAPL"):
            return _Response(200, {"qty": "5", "avg_entry_price": "95"})
        if url.endswith("/v2/orders"):
            return _Response(200, orders)
        raise AssertionError(f"unexpected broker read: {url}")

    async def activities(_after):
        return [partial_exit, entry] if exit_first else [entry, partial_exit]

    close_calls = []

    async def close(symbol):
        close_calls.append(symbol)
        return OrderResult(order_id="close-1", symbol=symbol, status="filled", filled_qty=5)

    adapter.trading_session = session
    adapter._client.get = broker_state
    adapter.get_fills = activities
    adapter._close_regular_position = close
    await _own_entry(adapter, "order-entry")

    result = await adapter.close_position(
        "AAPL",
        expected_direction=TradeDirection.LONG,
        expected_quantity=5,
        expected_entry_order_id="order-entry",
        expected_entry_opened_at=stamp,
    )

    assert result.status == "filled"
    assert close_calls == ["AAPL"]
    await adapter.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("current_order", [None, "order-new"])
async def test_close_fails_without_current_entry_fence_when_order_history_is_incomplete(
    current_order,
):
    adapter = AlpacaAdapter()
    opened_at = datetime.now(UTC) - timedelta(minutes=10)

    async def unexpected_read(*_args, **_kwargs):
        raise AssertionError("an unattested close must stop before broker side effects")

    adapter.trading_session = unexpected_read
    adapter._client.get = unexpected_read
    adapter._client.delete = unexpected_read
    adapter._client.post = unexpected_read
    if current_order is not None:
        await _own_entry(adapter, current_order)

    result = await adapter.close_position(
        "AAPL",
        expected_direction=TradeDirection.LONG,
        expected_quantity=10,
        expected_entry_order_id="order-old",
        expected_entry_opened_at=opened_at,
    )

    assert result.status == "failed"
    await adapter.close()


@pytest.mark.asyncio
async def test_new_filled_entry_invalidates_an_older_close_fence():
    adapter = AlpacaAdapter()

    async def new_fill(_order):
        return OrderResult(
            order_id="order-new",
            symbol="AAPL",
            status="filled",
            filled_price=100,
            filled_qty=10,
            filled_at=datetime.now(UTC),
        )

    async def unexpected_read(*_args, **_kwargs):
        raise AssertionError("the stale close must stop at the changed entry fence")

    adapter._place_order_locked = new_fill
    result = await adapter.place_order(_order())
    assert result.order_id == "order-new"
    adapter.trading_session = unexpected_read

    closed = await adapter.close_position(
        "AAPL",
        expected_direction=TradeDirection.LONG,
        expected_quantity=10,
        expected_entry_order_id="order-old",
        expected_entry_opened_at=datetime.now(UTC) - timedelta(minutes=10),
    )

    assert closed.status == "failed"
    await adapter.close()


@pytest.mark.asyncio
async def test_close_rejects_malformed_later_filled_order():
    adapter = AlpacaAdapter()
    stamp = datetime.now(UTC) - timedelta(minutes=10)
    old_order = {
        "id": "order-old",
        "symbol": "AAPL",
        "side": "buy",
        "status": "filled",
        "filled_qty": "10",
        "filled_avg_price": "100",
        "submitted_at": (stamp - timedelta(seconds=1)).isoformat(),
        "filled_at": stamp.isoformat(),
    }
    malformed_replacement = dict(
        old_order,
        id="order-new",
        submitted_at=(stamp + timedelta(seconds=1)).isoformat(),
    )
    malformed_replacement.pop("filled_qty")

    async def session():
        return MarketSession.REGULAR

    async def broker_state(url, **_kwargs):
        if url.endswith("/v2/positions/AAPL"):
            return _Response(200, {"qty": "10", "avg_entry_price": "100"})
        if url.endswith("/v2/orders"):
            return _Response(200, [malformed_replacement, old_order])
        raise AssertionError(f"unexpected broker read: {url}")

    async def activities(_after):
        return [
            {
                "id": "old-entry",
                "order_id": "order-old",
                "symbol": "AAPL",
                "side": "buy",
                "qty": 10,
                "price": 100,
                "time": stamp,
            }
        ]

    async def unexpected_close(_symbol):
        raise AssertionError("a malformed filled replacement must block the close")

    adapter.trading_session = session
    adapter._client.get = broker_state
    adapter.get_fills = activities
    adapter._close_regular_position = unexpected_close
    await _own_entry(adapter, "order-old")

    result = await adapter.close_position(
        "AAPL",
        expected_direction=TradeDirection.LONG,
        expected_quantity=10,
        expected_entry_order_id="order-old",
        expected_entry_opened_at=stamp,
    )

    assert result.status == "failed"
    await adapter.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_status", ["canceled", "expired"])
async def test_terminal_partial_entry_can_prove_close_ownership(terminal_status):
    adapter = AlpacaAdapter()
    stamp = datetime.now(UTC) - timedelta(minutes=10)
    order = {
        "id": "order-entry",
        "symbol": "AAPL",
        "side": "buy",
        "status": terminal_status,
        "filled_qty": "10",
        "filled_avg_price": "100",
        "submitted_at": (stamp - timedelta(seconds=1)).isoformat(),
        "filled_at": stamp.isoformat(),
    }

    async def broker_state(url, **_kwargs):
        if url.endswith("/v2/positions/AAPL"):
            return _Response(200, {"qty": "10", "avg_entry_price": "100"})
        if url.endswith("/v2/orders"):
            return _Response(200, [order])
        raise AssertionError(f"unexpected broker read: {url}")

    async def activities(_after):
        return [
            {
                "id": "entry-fill",
                "order_id": "order-entry",
                "symbol": "AAPL",
                "side": "buy",
                "qty": 10,
                "price": 100,
                "time": stamp,
            }
        ]

    adapter._client.get = broker_state
    adapter.get_fills = activities

    assert await adapter._entry_order_owns_open_position(
        "AAPL", "order-entry", stamp, TradeDirection.LONG, 10
    )
    await adapter.close()


@pytest.mark.asyncio
async def test_same_order_split_fill_can_resume_after_temporary_flat_residual():
    adapter = AlpacaAdapter()
    stamp = datetime.now(UTC) - timedelta(minutes=10)
    entry_order = {
        "id": "order-entry",
        "symbol": "AAPL",
        "side": "buy",
        "status": "filled",
        "filled_qty": "10",
        "filled_avg_price": "100",
        "submitted_at": (stamp - timedelta(seconds=1)).isoformat(),
        "filled_at": (stamp + timedelta(minutes=2)).isoformat(),
    }
    exit_order = dict(
        entry_order,
        id="order-exit",
        side="sell",
        filled_qty="4",
        filled_at=(stamp + timedelta(minutes=1)).isoformat(),
    )

    async def broker_state(url, **_kwargs):
        if url.endswith("/v2/positions/AAPL"):
            return _Response(200, {"qty": "6", "avg_entry_price": "100"})
        if url.endswith("/v2/orders"):
            return _Response(200, [exit_order, entry_order])
        raise AssertionError(f"unexpected broker read: {url}")

    async def activities(_after):
        return [
            {
                "id": "entry-4",
                "order_id": "order-entry",
                "symbol": "AAPL",
                "side": "buy",
                "qty": 4,
                "price": 100,
                "time": stamp,
            },
            {
                "id": "exit-4",
                "order_id": "order-exit",
                "symbol": "AAPL",
                "side": "sell",
                "qty": 4,
                "price": 100,
                "time": stamp + timedelta(minutes=1),
            },
            {
                "id": "entry-6",
                "order_id": "order-entry",
                "symbol": "AAPL",
                "side": "buy",
                "qty": 6,
                "price": 100,
                "time": stamp + timedelta(minutes=2),
            },
        ]

    adapter._client.get = broker_state
    adapter.get_fills = activities

    assert await adapter._entry_order_owns_open_position(
        "AAPL", "order-entry", stamp, TradeDirection.LONG, 6
    )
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
