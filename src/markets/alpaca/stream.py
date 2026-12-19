"""Optional Alpaca market-data wakeups, isolated from all trading authority.

The client emits immutable, validated hints only. Consumers must still fetch and
validate authoritative market data before making any trading decision.
"""

import asyncio
import inspect
import json
import logging
import math
import random
import re
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from src.config import settings

logger = logging.getLogger(__name__)

_SOURCE = "alpaca"
_SYMBOL = re.compile(r"(?=.{1,16}\Z)[A-Z][A-Z0-9]*(?:[.-][A-Z0-9]+)*")
_CHANNELS = ("trades", "quotes", "bars")
_HANDSHAKE_TIMEOUT_SECONDS = 10.0
_CLOSE_TIMEOUT_SECONDS = 5.0
# websockets can log complete frames at DEBUG, including the auth action. Keep
# its frame logger out of application logging; this client emits safe summaries.
_WEBSOCKET_LIBRARY_LOGGER = logging.Logger(
    f"{__name__}.websocket", level=logging.CRITICAL + 1
)

WakeupCallback = Callable[["StreamWakeup"], Awaitable[None] | None]


@dataclass(frozen=True, slots=True)
class StreamWakeup:
    """A prefetch/wakeup hint, never an exit trigger or authoritative quote."""

    source: str
    feed: str
    symbol: str
    kind: Literal["quote", "bar", "trade"]
    source_timestamp: datetime
    observed_at: datetime
    price: float
    bid: float | None = None
    ask: float | None = None
    bid_size: float | None = None
    ask_size: float | None = None
    open: float | None = None
    high: float | None = None
    low: float | None = None
    close: float | None = None
    volume: float | None = None
    size: float | None = None

    @property
    def timestamp(self) -> datetime:
        """Alias for consumers that use a conventional market-data timestamp."""
        return self.source_timestamp


class _DropRecord(ValueError):
    def __init__(self, category: str = "malformed_dropped") -> None:
        super().__init__(category)
        self.category = category


class _AuthenticationError(RuntimeError):
    pass


class _StaleConnectionError(RuntimeError):
    pass


class AlpacaMarketDataStream:
    """Bounded Alpaca websocket client for an explicitly managed watchlist.

    Use either ``on_wakeup`` or ``get_wakeup()``. With a callback, a serial
    dispatcher consumes the same bounded queue. A slow consumer drops the oldest
    queued hint rather than applying backpressure to the websocket indefinitely.
    ``close()`` is permanent for an instance; construct a new instance to restart.
    """

    def __init__(
        self,
        *,
        enabled: bool | None = None,
        api_key: str | None = None,
        secret_key: str | None = None,
        url: str | None = None,
        on_wakeup: WakeupCallback | None = None,
        connector: Callable[..., Awaitable[Any]] | None = None,
        max_symbols: int | None = None,
        queue_size: int | None = None,
        subscription_batch_size: int | None = None,
        heartbeat_seconds: float | None = None,
        stale_after_seconds: float | None = None,
        reconnect_initial_seconds: float | None = None,
        reconnect_max_seconds: float | None = None,
        reconnect_jitter: float | None = None,
        max_quote_age_seconds: float | None = None,
        max_event_age_seconds: float | None = None,
        max_future_skew_seconds: float | None = None,
        max_spread_pct: float | None = None,
        max_message_bytes: int | None = None,
        clock: Callable[[], datetime] | None = None,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        self.enabled = settings.alpaca_stream_enabled if enabled is None else enabled
        self._api_key = settings.alpaca_api_key if api_key is None else api_key
        self._secret_key = settings.alpaca_secret_key if secret_key is None else secret_key
        self._url = settings.alpaca_stream_url if url is None else url
        if not self._url.startswith("wss://"):
            raise ValueError("Alpaca streaming requires a wss:// URL")

        self._max_symbols = self._positive_int(
            settings.alpaca_stream_max_symbols if max_symbols is None else max_symbols,
            "max_symbols",
        )
        self._subscription_batch_size = self._positive_int(
            (
                settings.alpaca_stream_subscription_batch_size
                if subscription_batch_size is None
                else subscription_batch_size
            ),
            "subscription_batch_size",
        )
        queue_capacity = self._positive_int(
            settings.alpaca_stream_queue_size if queue_size is None else queue_size,
            "queue_size",
        )
        self._heartbeat_seconds = self._positive_float(
            settings.alpaca_stream_heartbeat_seconds
            if heartbeat_seconds is None
            else heartbeat_seconds,
            "heartbeat_seconds",
        )
        self._stale_after_seconds = self._positive_float(
            settings.alpaca_stream_stale_after_seconds
            if stale_after_seconds is None
            else stale_after_seconds,
            "stale_after_seconds",
        )
        self._reconnect_initial_seconds = self._positive_float(
            settings.alpaca_stream_reconnect_initial_seconds
            if reconnect_initial_seconds is None
            else reconnect_initial_seconds,
            "reconnect_initial_seconds",
        )
        self._reconnect_max_seconds = self._positive_float(
            settings.alpaca_stream_reconnect_max_seconds
            if reconnect_max_seconds is None
            else reconnect_max_seconds,
            "reconnect_max_seconds",
        )
        self._reconnect_jitter = self._nonnegative_float(
            settings.alpaca_stream_reconnect_jitter
            if reconnect_jitter is None
            else reconnect_jitter,
            "reconnect_jitter",
        )
        if self._reconnect_jitter > 1:
            raise ValueError("reconnect_jitter must be <= 1")
        self._max_quote_age = timedelta(
            seconds=self._positive_float(
                settings.alpaca_stream_max_quote_age_seconds
                if max_quote_age_seconds is None
                else max_quote_age_seconds,
                "max_quote_age_seconds",
            )
        )
        self._max_event_age = timedelta(
            seconds=self._positive_float(
                settings.alpaca_stream_max_event_age_seconds
                if max_event_age_seconds is None
                else max_event_age_seconds,
                "max_event_age_seconds",
            )
        )
        self._max_future_skew = timedelta(
            seconds=self._nonnegative_float(
                settings.alpaca_stream_max_future_skew_seconds
                if max_future_skew_seconds is None
                else max_future_skew_seconds,
                "max_future_skew_seconds",
            )
        )
        self._max_spread_pct = self._positive_float(
            settings.alpaca_stream_max_spread_pct if max_spread_pct is None else max_spread_pct,
            "max_spread_pct",
        )
        self._max_message_bytes = self._positive_int(
            settings.alpaca_stream_max_message_bytes
            if max_message_bytes is None
            else max_message_bytes,
            "max_message_bytes",
        )
        self._clock = clock or (lambda: datetime.now(UTC))
        self._monotonic = monotonic or time.monotonic
        self._on_wakeup = on_wakeup
        self._connector = connector or self._default_connector

        path_component = self._url.rstrip("/").rsplit("/", 1)[-1]
        self._feed = (
            path_component
            if re.fullmatch(r"[A-Za-z0-9_-]+", path_component)
            else "unknown"
        )
        self._queue: asyncio.Queue[StreamWakeup] = asyncio.Queue(maxsize=queue_capacity)
        self._target_symbols: set[str] = set()
        self._subscribed_symbols: set[str] = set()
        self._subscription_lock = asyncio.Lock()
        self._ws: Any | None = None
        self._authenticated = False
        self._task: asyncio.Task[None] | None = None
        self._dispatch_task: asyncio.Task[None] | None = None
        self._closed = False
        self._close_event = asyncio.Event()
        self._stats = {
            "connections": 0,
            "reconnects": 0,
            "messages_received": 0,
            "wakeups_emitted": 0,
            "malformed_dropped": 0,
            "stale_dropped": 0,
            "future_dropped": 0,
            "wide_quotes_dropped": 0,
            "watchlist_dropped": 0,
            "queue_dropped": 0,
            "subscription_updates": 0,
        }

    @staticmethod
    def _positive_int(value: int, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
        return value

    @staticmethod
    def _positive_float(value: float, name: str) -> float:
        if isinstance(value, bool):
            raise ValueError(f"{name} must be positive and finite")
        result = float(value)
        if not math.isfinite(result) or result <= 0:
            raise ValueError(f"{name} must be positive and finite")
        return result

    @staticmethod
    def _nonnegative_float(value: float, name: str) -> float:
        if isinstance(value, bool):
            raise ValueError(f"{name} must be nonnegative and finite")
        result = float(value)
        if not math.isfinite(result) or result < 0:
            raise ValueError(f"{name} must be nonnegative and finite")
        return result

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    @property
    def watchlist(self) -> frozenset[str]:
        return frozenset(self._target_symbols)

    @property
    def stats(self) -> Mapping[str, int]:
        return dict(self._stats)

    async def start(self) -> bool:
        """Start background reconnection, or return False when disabled/closed."""
        if self._closed or not self.enabled:
            return False
        if self.running:
            return True
        if not self._api_key or not self._secret_key:
            logger.error("Alpaca stream is enabled but credentials are missing")
            return False
        if self._on_wakeup is not None:
            self._dispatch_task = asyncio.create_task(self._dispatch_loop())
        self._task = asyncio.create_task(self._run())
        return True

    async def close(self) -> None:
        """Permanently close this client and prevent every future reconnect."""
        if self._closed:
            return
        self._closed = True
        self._close_event.set()
        self._api_key = ""
        self._secret_key = ""
        ws = self._ws
        self._ws = None
        self._authenticated = False
        if ws is not None:
            await self._close_socket(ws)
        current = asyncio.current_task()
        tasks = [task for task in (self._task, self._dispatch_task) if task is not None]
        for task in tasks:
            if task is not current and not task.done():
                task.cancel()
        waits = [task for task in tasks if task is not current]
        if waits:
            await asyncio.gather(*waits, return_exceptions=True)

    async def update_watchlist(self, symbols: Iterable[str]) -> bool:
        """Atomically replace the bounded watchlist and send only symbol deltas.

        While disconnected, the latest set is retained for the next connection.
        There is no unbounded pending-subscription queue and no market wildcard.
        """
        if self._closed:
            return False
        if isinstance(symbols, (str, bytes)):
            raise TypeError("symbols must be an iterable of symbols, not a string")
        normalized: set[str] = set()
        for raw_symbol in symbols:
            if not isinstance(raw_symbol, str):
                raise ValueError("Invalid stream symbol")
            symbol = raw_symbol.strip().upper()
            if not _SYMBOL.fullmatch(symbol):
                raise ValueError("Invalid stream symbol")
            normalized.add(symbol)
            if len(normalized) > self._max_symbols:
                raise ValueError(f"Stream watchlist exceeds {self._max_symbols} symbols")
        async with self._subscription_lock:
            if self._closed:
                return False
            self._target_symbols = normalized
            try:
                await self._sync_watchlist_locked()
            except asyncio.CancelledError:
                raise
            except Exception:
                # The desired set remains intact for the reconnect handshake.
                logger.warning("Alpaca stream subscription update failed")
                ws = self._ws
                if ws is not None:
                    await self._close_socket(ws)
        return True

    async def get_wakeup(self) -> StreamWakeup | None:
        """Consume one hint; return None after permanent close and queue drain."""
        if self._on_wakeup is not None:
            raise RuntimeError("Use the configured wakeup callback, not get_wakeup()")
        if self._closed:
            try:
                return self._queue.get_nowait()
            except asyncio.QueueEmpty:
                return None
        get_task = asyncio.create_task(self._queue.get())
        close_task = asyncio.create_task(self._close_event.wait())
        try:
            await asyncio.wait(
                (get_task, close_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if get_task.done() and not get_task.cancelled():
                return get_task.result()
            return None
        finally:
            for task in (get_task, close_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(get_task, close_task, return_exceptions=True)

    async def _default_connector(self, url: str, **kwargs: Any) -> Any:
        try:
            from websockets import connect
        except ImportError as exc:
            raise RuntimeError(
                "Alpaca streaming requires websockets supplied by uvicorn[standard]"
            ) from exc
        return await connect(url, **kwargs)

    async def _run(self) -> None:
        failures = 0
        while not self._closed:
            ws: Any | None = None
            connected_at: float | None = None
            try:
                ws = await self._connector(
                    self._url,
                    # The receive loop owns heartbeat liveness so idle markets do
                    # not look stale merely because no market messages arrive.
                    ping_interval=None,
                    ping_timeout=self._heartbeat_seconds,
                    open_timeout=_HANDSHAKE_TIMEOUT_SECONDS,
                    close_timeout=_CLOSE_TIMEOUT_SECONDS,
                    max_size=self._max_message_bytes,
                    logger=_WEBSOCKET_LIBRARY_LOGGER,
                )
                if self._closed:
                    break
                self._ws = ws
                await self._authenticate(ws)
                if self._closed:
                    break
                self._authenticated = True
                async with self._subscription_lock:
                    self._subscribed_symbols = set()
                    await self._sync_watchlist_locked()
                self._stats["connections"] += 1
                connected_at = self._monotonic()
                await self._receive_loop(ws)
            except asyncio.CancelledError:
                raise
            except Exception:
                # Provider errors can contain request details. Never stringify them.
                logger.warning("Alpaca stream connection failed")
            finally:
                if self._ws is ws:
                    self._ws = None
                self._authenticated = False
                self._subscribed_symbols = set()
                if ws is not None:
                    await self._close_socket(ws)
            if self._closed:
                break
            if (
                connected_at is not None
                and self._monotonic() - connected_at >= self._stale_after_seconds
            ):
                failures = 0
            delay = self._reconnect_delay(failures)
            failures = min(failures + 1, 32)
            self._stats["reconnects"] += 1
            logger.warning("Alpaca stream reconnect scheduled in %.3f seconds", delay)
            try:
                await asyncio.wait_for(self._close_event.wait(), timeout=delay)
            except TimeoutError:
                pass

    def _reconnect_delay(self, failures: int) -> float:
        capped = min(
            self._reconnect_max_seconds,
            self._reconnect_initial_seconds * (2 ** min(failures, 32)),
        )
        return capped * (1.0 + random.uniform(0.0, self._reconnect_jitter))

    async def _authenticate(self, ws: Any) -> None:
        greeting = await asyncio.wait_for(ws.recv(), timeout=_HANDSHAKE_TIMEOUT_SECONDS)
        if not self._control_success(greeting, "connected"):
            raise _AuthenticationError("Alpaca stream did not complete its greeting")
        # Do not pass this payload to logs or exception messages.
        await ws.send(
            json.dumps({"action": "auth", "key": self._api_key, "secret": self._secret_key})
        )
        response = await asyncio.wait_for(ws.recv(), timeout=_HANDSHAKE_TIMEOUT_SECONDS)
        if not self._control_success(response, "authenticated"):
            raise _AuthenticationError("Alpaca stream authentication failed")

    def _control_success(self, raw: str | bytes, expected: str) -> bool:
        try:
            messages = self._decode_messages(raw)
        except (TypeError, ValueError, UnicodeError, json.JSONDecodeError) as exc:
            raise _AuthenticationError("Malformed Alpaca stream control frame") from exc
        for message in messages:
            if not isinstance(message, dict):
                continue
            if message.get("T") == "error":
                raise _AuthenticationError("Alpaca stream rejected a control action")
            if (
                message.get("T") == "success"
                and isinstance(message.get("msg"), str)
                and message["msg"].lower() == expected
            ):
                return True
        return False

    async def _sync_watchlist_locked(self) -> None:
        if not self._authenticated or self._ws is None or self._closed:
            return
        removed = sorted(self._subscribed_symbols - self._target_symbols)
        added = sorted(self._target_symbols - self._subscribed_symbols)
        for action, symbols in (("unsubscribe", removed), ("subscribe", added)):
            for offset in range(0, len(symbols), self._subscription_batch_size):
                batch = symbols[offset : offset + self._subscription_batch_size]
                await self._ws.send(
                    json.dumps({"action": action, **{channel: batch for channel in _CHANNELS}})
                )
                self._stats["subscription_updates"] += 1
                if action == "subscribe":
                    self._subscribed_symbols.update(batch)
                else:
                    self._subscribed_symbols.difference_update(batch)

    async def _receive_loop(self, ws: Any) -> None:
        # Application messages can legitimately be absent outside market hours.
        # Successful websocket pongs prove liveness; missing pongs or an interval
        # longer than the stale bound without any network activity force reconnect.
        last_activity = self._monotonic()
        while not self._closed and self._ws is ws:
            now = self._monotonic()
            idle = now - last_activity
            if idle >= self._stale_after_seconds:
                raise _StaleConnectionError("Alpaca stream stopped delivering messages")
            timeout = min(self._heartbeat_seconds, self._stale_after_seconds - idle)
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=max(timeout, 0.001))
            except TimeoutError:
                now = self._monotonic()
                if now - last_activity >= self._stale_after_seconds:
                    raise _StaleConnectionError("Alpaca stream heartbeat became stale")
                try:
                    pong = await ws.ping()
                    await asyncio.wait_for(pong, timeout=self._heartbeat_seconds)
                except TimeoutError as exc:
                    raise _StaleConnectionError("Alpaca stream pong timed out") from exc
                last_activity = self._monotonic()
                continue
            last_activity = self._monotonic()
            await self._handle_raw(raw)

    async def _handle_raw(self, raw: str | bytes) -> None:
        if self._closed:
            return
        try:
            messages = self._decode_messages(raw)
        except (TypeError, ValueError, UnicodeError, json.JSONDecodeError, RecursionError):
            self._stats["malformed_dropped"] += 1
            return
        for message in messages:
            self._stats["messages_received"] += 1
            if not isinstance(message, dict):
                self._stats["malformed_dropped"] += 1
                continue
            message_type = message.get("T")
            if message_type == "error":
                # Do not include the provider's message, which can echo input.
                raise RuntimeError("Alpaca stream reported a provider error")
            if message_type not in ("q", "b", "t"):
                continue
            observed_at = self._clock()
            if observed_at.tzinfo is None or observed_at.utcoffset() is None:
                raise RuntimeError("Stream clock must return a timezone-aware timestamp")
            observed_at = observed_at.astimezone(UTC)
            try:
                wakeup = self._parse_record(message, observed_at)
            except _DropRecord as exc:
                self._stats[exc.category] += 1
                continue
            self._offer(wakeup)

    def _decode_messages(self, raw: str | bytes) -> list[Any]:
        if not isinstance(raw, (str, bytes)):
            raise TypeError("Websocket frame must be text or bytes")
        size = len(raw) if isinstance(raw, bytes) else len(raw.encode("utf-8"))
        if size > self._max_message_bytes:
            raise ValueError("Websocket frame exceeds the configured bound")
        payload = json.loads(raw, parse_constant=self._reject_json_constant)
        if isinstance(payload, dict):
            return [payload]
        if not isinstance(payload, list):
            raise ValueError("Alpaca stream frame must contain an object or array")
        return payload

    @staticmethod
    def _reject_json_constant(value: str) -> None:
        raise ValueError("Non-finite JSON number")

    def _parse_record(self, message: dict[str, Any], observed_at: datetime) -> StreamWakeup:
        symbol = message.get("S")
        if not isinstance(symbol, str) or not _SYMBOL.fullmatch(symbol):
            raise _DropRecord()
        if symbol not in self._target_symbols:
            raise _DropRecord("watchlist_dropped")
        timestamp = self._timestamp(message.get("t"))
        message_type = message["T"]
        max_age = self._max_quote_age if message_type == "q" else self._max_event_age
        if observed_at - timestamp > max_age:
            raise _DropRecord("stale_dropped")
        if timestamp - observed_at > self._max_future_skew:
            raise _DropRecord("future_dropped")
        common = {
            "source": _SOURCE,
            "feed": self._feed,
            "symbol": symbol,
            "source_timestamp": timestamp,
            "observed_at": observed_at,
        }
        if message_type == "q":
            bid = self._positive_number(message.get("bp"))
            ask = self._positive_number(message.get("ap"))
            bid_size = self._positive_number(message.get("bs"))
            ask_size = self._positive_number(message.get("as"))
            if ask < bid:
                raise _DropRecord()
            midpoint = (bid + ask) / 2
            if not math.isfinite(midpoint):
                raise _DropRecord()
            if (ask - bid) / midpoint * 100 > self._max_spread_pct:
                raise _DropRecord("wide_quotes_dropped")
            return StreamWakeup(
                **common,
                kind="quote",
                price=midpoint,
                bid=bid,
                ask=ask,
                bid_size=bid_size,
                ask_size=ask_size,
            )
        if message_type == "t":
            price = self._positive_number(message.get("p"))
            size = self._positive_number(message.get("s"))
            return StreamWakeup(**common, kind="trade", price=price, size=size)

        open_price = self._positive_number(message.get("o"))
        high = self._positive_number(message.get("h"))
        low = self._positive_number(message.get("l"))
        close = self._positive_number(message.get("c"))
        volume = self._positive_number(message.get("v"))
        if high < low or high < max(open_price, close) or low > min(open_price, close):
            raise _DropRecord()
        return StreamWakeup(
            **common,
            kind="bar",
            price=close,
            open=open_price,
            high=high,
            low=low,
            close=close,
            volume=volume,
        )

    @staticmethod
    def _timestamp(value: Any) -> datetime:
        if not isinstance(value, str):
            raise _DropRecord()
        try:
            timestamp = datetime.fromisoformat(value)
            if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                raise _DropRecord()
            return timestamp.astimezone(UTC)
        except (ValueError, OverflowError) as exc:
            raise _DropRecord() from exc

    @staticmethod
    def _positive_number(value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _DropRecord()
        try:
            result = float(value)
        except (ValueError, OverflowError) as exc:
            raise _DropRecord() from exc
        if not math.isfinite(result) or result <= 0:
            raise _DropRecord()
        return result

    def _offer(self, wakeup: StreamWakeup) -> None:
        if self._closed:
            return
        if self._queue.full():
            try:
                self._queue.get_nowait()
                self._stats["queue_dropped"] += 1
            except asyncio.QueueEmpty:
                pass
        try:
            self._queue.put_nowait(wakeup)
        except asyncio.QueueFull:
            self._stats["queue_dropped"] += 1
            return
        self._stats["wakeups_emitted"] += 1

    async def _dispatch_loop(self) -> None:
        while not self._closed:
            wakeup = await self._queue.get()
            if self._closed:
                return
            try:
                assert self._on_wakeup is not None
                result = self._on_wakeup(wakeup)
                if inspect.isawaitable(result):
                    await result
            except asyncio.CancelledError:
                raise
            except Exception:
                # A consumer failure must not kill market-data reconnection.
                logger.warning("Alpaca stream wakeup callback failed")

    async def _close_socket(self, ws: Any) -> None:
        try:
            await asyncio.wait_for(ws.close(), timeout=_CLOSE_TIMEOUT_SECONDS)
        except asyncio.CancelledError:
            raise
        except Exception:
            # Cleanup is best effort and must not expose provider exception text.
            pass
