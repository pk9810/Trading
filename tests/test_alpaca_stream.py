import asyncio
import json
import logging
from datetime import UTC, datetime, timedelta

import pytest

from src.config import Settings
from src.markets.alpaca.stream import AlpacaMarketDataStream

NOW = datetime(2026, 12, 19, 15, 0, tzinfo=UTC)
SECRET = "test-only-super-secret"
KEY = "test-only-key"


class FakeWebSocket:
    def __init__(self, *, authenticated=True, responsive=True):
        self.incoming = asyncio.Queue()
        self.sent = []
        self.closed = False
        self.responsive = responsive
        self.pings = 0
        if authenticated:
            self.incoming.put_nowait(json.dumps([{"T": "success", "msg": "connected"}]))
            self.incoming.put_nowait(json.dumps([{"T": "success", "msg": "authenticated"}]))

    async def send(self, raw):
        if self.closed:
            raise RuntimeError("websocket is closed")
        self.sent.append(json.loads(raw))

    async def recv(self):
        item = await self.incoming.get()
        if isinstance(item, BaseException):
            raise item
        return item

    async def ping(self):
        self.pings += 1
        if not self.responsive:
            raise ConnectionError("heartbeat failed")
        pong = asyncio.get_running_loop().create_future()
        pong.set_result(None)
        return pong

    async def close(self):
        if not self.closed:
            self.closed = True
            self.incoming.put_nowait(RuntimeError("websocket closed"))

    def push(self, item):
        self.incoming.put_nowait(item)


class FakeConnector:
    def __init__(self, *sockets):
        self.sockets = list(sockets)
        self.calls = []
        self.created = []

    async def __call__(self, url, **kwargs):
        self.calls.append((url, kwargs))
        if self.sockets:
            ws = self.sockets.pop(0)
        else:
            ws = FakeWebSocket()
        self.created.append(ws)
        return ws


def make_stream(connector=None, **overrides):
    options = {
        "enabled": True,
        "api_key": KEY,
        "secret_key": SECRET,
        "url": "wss://stream.data.alpaca.markets/v2/iex",
        "connector": connector,
        "clock": lambda: NOW,
        "heartbeat_seconds": 0.01,
        "stale_after_seconds": 1.0,
        "reconnect_initial_seconds": 0.005,
        "reconnect_max_seconds": 0.02,
        "reconnect_jitter": 0.0,
    }
    options.update(overrides)
    return AlpacaMarketDataStream(**options)


def quote(symbol="AAPL", *, timestamp=NOW, bid=100.0, ask=100.1):
    return {
        "T": "q",
        "S": symbol,
        "t": timestamp.isoformat(),
        "bp": bid,
        "ap": ask,
        "bs": 2,
        "as": 3,
    }


def trade(symbol="AAPL", *, timestamp=NOW):
    return {"T": "t", "S": symbol, "t": timestamp.isoformat(), "p": 100.05, "s": 10}


def bar(symbol="AAPL", *, timestamp=NOW):
    return {
        "T": "b",
        "S": symbol,
        "t": timestamp.isoformat(),
        "o": 99.8,
        "h": 100.3,
        "l": 99.7,
        "c": 100.1,
        "v": 1200,
    }


async def eventually(predicate, timeout=1.0):
    async def poll():
        while not predicate():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(poll(), timeout=timeout)


def test_streaming_is_opt_in_and_disabled_client_never_connects():
    assert Settings.model_fields["alpaca_stream_enabled"].default is False
    assert Settings.model_fields["order_submission_enabled"].default is False

    async def scenario():
        connector = FakeConnector(FakeWebSocket())
        stream = make_stream(connector, enabled=False)
        assert await stream.start() is False
        assert connector.calls == []
        assert stream.running is False
        await stream.close()
        assert await stream.start() is False

    asyncio.run(scenario())


def test_authentication_and_bounded_dynamic_subscription_updates():
    async def scenario():
        ws = FakeWebSocket()
        connector = FakeConnector(ws)
        stream = make_stream(connector, max_symbols=4, subscription_batch_size=2)
        await stream.update_watchlist(["aapl", "msft", "nvda", "goog"])
        assert await stream.start() is True
        await eventually(lambda: len(ws.sent) >= 3)

        assert ws.sent[0] == {"action": "auth", "key": KEY, "secret": SECRET}
        subscriptions = ws.sent[1:3]
        assert all(message["action"] == "subscribe" for message in subscriptions)
        assert sum(len(message["quotes"]) for message in subscriptions) == 4
        assert all(len(message["trades"]) <= 2 for message in subscriptions)
        assert all(
            set(message) == {"action", "trades", "quotes", "bars"}
            for message in subscriptions
        )
        assert connector.calls[0][1]["ping_interval"] is None
        assert connector.calls[0][1]["ping_timeout"] == 0.01

        await stream.update_watchlist(["MSFT", "GOOG"])
        await eventually(lambda: len(ws.sent) >= 4)
        assert ws.sent[3] == {
            "action": "unsubscribe",
            "trades": ["AAPL", "NVDA"],
            "quotes": ["AAPL", "NVDA"],
            "bars": ["AAPL", "NVDA"],
        }
        assert stream.watchlist == frozenset({"MSFT", "GOOG"})

        with pytest.raises(ValueError, match="exceeds"):
            await stream.update_watchlist(["A", "B", "C", "D", "E"])
        with pytest.raises(ValueError, match="Invalid"):
            await stream.update_watchlist(["*"])
        assert stream.watchlist == frozenset({"MSFT", "GOOG"})
        await stream.close()

    asyncio.run(scenario())


def test_valid_quote_bar_and_trade_become_timestamped_wakeup_hints():
    async def scenario():
        stream = make_stream()
        await stream.update_watchlist(["AAPL"])
        await stream._handle_raw(json.dumps([quote(), bar(), trade()]))

        quote_wakeup = await asyncio.wait_for(stream.get_wakeup(), timeout=0.1)
        bar_wakeup = await asyncio.wait_for(stream.get_wakeup(), timeout=0.1)
        trade_wakeup = await asyncio.wait_for(stream.get_wakeup(), timeout=0.1)
        assert [quote_wakeup.kind, bar_wakeup.kind, trade_wakeup.kind] == [
            "quote",
            "bar",
            "trade",
        ]
        for wakeup in (quote_wakeup, bar_wakeup, trade_wakeup):
            assert wakeup.source == "alpaca"
            assert wakeup.feed == "iex"
            assert wakeup.symbol == "AAPL"
            assert wakeup.source_timestamp == NOW
            assert wakeup.observed_at == NOW
            assert wakeup.source_timestamp.tzinfo is not None
            assert wakeup.observed_at.tzinfo is not None
            assert wakeup.price > 0
            assert not hasattr(wakeup, "exit_trigger")
        assert quote_wakeup.bid == 100.0
        assert quote_wakeup.ask == 100.1
        assert quote_wakeup.price == pytest.approx(100.05)
        assert bar_wakeup.high == 100.3
        assert bar_wakeup.volume == 1200
        assert trade_wakeup.size == 10
        await stream.close()
        assert await stream.get_wakeup() is None

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "replacement",
    [
        {"t": "2026-12-19T15:00:00"},
        {"t": "not-a-time"},
        {"t": None},
        {"bp": 0},
        {"ap": -1},
        {"bp": True},
        {"ap": "100.1"},
        {"bp": float("nan")},
        {"ap": float("inf")},
        {"bp": 10**4000},
        {"t": "0001-01-01T00:00:00+14:00"},
        {"bp": 101, "ap": 100},
        {"bs": 0},
        {"as": None},
        {"S": "aapl"},
    ],
)
def test_malformed_or_crossed_quotes_are_dropped(replacement):
    async def scenario():
        stream = make_stream()
        await stream.update_watchlist(["AAPL"])
        message = quote()
        message.update(replacement)
        await stream._handle_raw(json.dumps([message]))
        assert stream._queue.empty()
        assert stream.stats["wakeups_emitted"] == 0
        assert stream.stats["malformed_dropped"] == 1
        await stream.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "message",
    [
        {"T": "t", "S": "AAPL", "t": NOW.isoformat(), "p": -2, "s": 1},
        {"T": "t", "S": "AAPL", "t": NOW.isoformat(), "p": 100, "s": 0},
        {
            "T": "b",
            "S": "AAPL",
            "t": NOW.isoformat(),
            "o": 100,
            "h": 99,
            "l": 98,
            "c": 100,
            "v": 10,
        },
        {
            "T": "b",
            "S": "AAPL",
            "t": NOW.isoformat(),
            "o": 100,
            "h": 101,
            "l": 99,
            "c": 102,
            "v": 10,
        },
        {
            "T": "b",
            "S": "AAPL",
            "t": NOW.isoformat(),
            "o": 100,
            "h": 101,
            "l": 99,
            "c": 100,
            "v": 0,
        },
    ],
)
def test_invalid_trade_and_bar_values_are_dropped(message):
    async def scenario():
        stream = make_stream()
        await stream.update_watchlist(["AAPL"])
        await stream._handle_raw(json.dumps(message))
        assert stream._queue.empty()
        assert stream.stats["malformed_dropped"] == 1
        await stream.close()

    asyncio.run(scenario())


def test_stale_future_wide_and_unwatched_quotes_never_enter_queue():
    async def scenario():
        stream = make_stream(
            max_quote_age_seconds=1,
            max_future_skew_seconds=1,
            max_spread_pct=1,
        )
        await stream.update_watchlist(["AAPL"])
        await stream._handle_raw(
            json.dumps(
                [
                    quote(timestamp=NOW - timedelta(seconds=2)),
                    quote(timestamp=NOW + timedelta(seconds=2)),
                    quote(bid=100, ask=103),
                    quote(symbol="MSFT"),
                ]
            )
        )
        assert stream._queue.empty()
        assert stream.stats["stale_dropped"] == 1
        assert stream.stats["future_dropped"] == 1
        assert stream.stats["wide_quotes_dropped"] == 1
        assert stream.stats["watchlist_dropped"] == 1
        assert stream.stats["wakeups_emitted"] == 0
        await stream.close()

    asyncio.run(scenario())


def test_malformed_frames_and_oversized_messages_are_bounded_and_dropped():
    async def scenario():
        stream = make_stream(max_message_bytes=1024)
        await stream.update_watchlist(["AAPL"])
        await stream._handle_raw("not json")
        await stream._handle_raw(json.dumps([42, None]))
        await stream._handle_raw(json.dumps({"T": "q", "padding": "x" * 1100}))
        assert stream._queue.empty()
        assert stream.stats["malformed_dropped"] == 4
        await stream.close()

    asyncio.run(scenario())


def test_queue_backpressure_drops_oldest_and_retains_newest():
    async def scenario():
        stream = make_stream(queue_size=2)
        await stream.update_watchlist(["AAPL", "MSFT", "NVDA"])
        await stream._handle_raw(
            json.dumps([quote(symbol="AAPL"), quote(symbol="MSFT"), quote(symbol="NVDA")])
        )
        first = await stream.get_wakeup()
        second = await stream.get_wakeup()
        assert [first.symbol, second.symbol] == ["MSFT", "NVDA"]
        assert stream._queue.maxsize == 2
        assert stream.stats["queue_dropped"] == 1
        assert stream.stats["wakeups_emitted"] == 3
        await stream.close()

    asyncio.run(scenario())


def test_reconnects_after_connection_loss_and_close_is_permanent(caplog):
    async def scenario():
        first = FakeWebSocket()
        second = FakeWebSocket()
        connector = FakeConnector(first, second)
        stream = make_stream(connector)
        await stream.update_watchlist(["AAPL"])
        await stream.start()
        await eventually(lambda: len(first.sent) >= 2)
        first.push(ConnectionError(f"provider echoed {SECRET}"))
        await eventually(lambda: len(connector.calls) >= 2)
        await eventually(lambda: len(second.sent) >= 2)
        assert stream.stats["reconnects"] >= 1
        assert first.closed

        await stream.close()
        calls_at_close = len(connector.calls)
        await asyncio.sleep(0.05)
        assert len(connector.calls) == calls_at_close
        assert second.closed
        assert stream.closed
        assert stream.running is False
        assert await stream.start() is False
        assert await stream.update_watchlist(["MSFT"]) is False

    with caplog.at_level(logging.WARNING, logger="src.markets.alpaca.stream"):
        asyncio.run(scenario())
    assert SECRET not in caplog.text
    assert KEY not in caplog.text


def test_no_reconnect_after_close_during_backoff_and_no_secret_leakage(caplog):
    async def scenario():
        calls = 0

        async def failing_connector(_url, **_kwargs):
            nonlocal calls
            calls += 1
            raise RuntimeError(f"authentication details: {KEY} {SECRET}")

        stream = make_stream(failing_connector, reconnect_initial_seconds=0.02)
        await stream.start()
        await eventually(lambda: calls >= 1)
        await stream.close()
        calls_at_close = calls
        await asyncio.sleep(0.06)
        assert calls == calls_at_close
        assert stream.closed

    with caplog.at_level(logging.WARNING, logger="src.markets.alpaca.stream"):
        asyncio.run(scenario())
    assert SECRET not in caplog.text
    assert KEY not in caplog.text


def test_successful_heartbeats_keep_an_idle_market_connection_alive():
    async def scenario():
        ws = FakeWebSocket()
        connector = FakeConnector(ws)
        stream = make_stream(connector, stale_after_seconds=0.035)
        await stream.start()
        await eventually(lambda: ws.pings >= 3)
        await asyncio.sleep(0.04)
        assert len(connector.calls) == 1
        assert not ws.closed
        await stream.close()

    asyncio.run(scenario())


def test_silent_connection_is_considered_stale_and_reconnected():
    async def scenario():
        first = FakeWebSocket(responsive=False)
        second = FakeWebSocket(responsive=False)
        connector = FakeConnector(first, second)
        stream = make_stream(connector, stale_after_seconds=0.02)
        await stream.start()
        await eventually(lambda: len(connector.calls) >= 2)
        assert first.closed
        assert first.pings >= 1
        assert connector.calls[0][1]["ping_interval"] is None
        await stream.close()

    asyncio.run(scenario())


def test_reconnect_delay_is_exponential_capped_and_jittered(monkeypatch):
    monkeypatch.setattr("src.markets.alpaca.stream.random.uniform", lambda low, high: high)
    stream = make_stream(
        reconnect_initial_seconds=1,
        reconnect_max_seconds=4,
        reconnect_jitter=0.5,
    )
    assert [stream._reconnect_delay(failures) for failures in range(4)] == [1.5, 3.0, 6.0, 6.0]


def test_callback_receives_valid_wakeup_without_exposing_order_controls():
    async def scenario():
        received = []
        delivered = asyncio.Event()

        async def on_wakeup(wakeup):
            received.append(wakeup)
            delivered.set()

        ws = FakeWebSocket()
        stream = make_stream(FakeConnector(ws), on_wakeup=on_wakeup)
        await stream.update_watchlist(["AAPL"])
        await stream.start()
        await eventually(lambda: len(ws.sent) >= 2)
        ws.push(json.dumps(trade()))
        await asyncio.wait_for(delivered.wait(), timeout=0.2)
        assert len(received) == 1
        assert received[0].kind == "trade"
        assert received[0].source_timestamp == NOW
        with pytest.raises(RuntimeError, match="callback"):
            await stream.get_wakeup()
        await stream.close()

    asyncio.run(scenario())
