import asyncio
import inspect
import json
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import redis as sync_redis
import redis.asyncio as redis

from src.config import settings
from src.logging_config import logger
from src.models.schemas import EventType, TradeEvent

STREAM_KEY = "trade_events"
CONSUMER_GROUP = "ai_trader_workers"
# Soft threshold for reclaiming acknowledged history. Pending and undelivered
# entries are never subject to MAXLEN trimming and can keep the stream larger.
EVENT_STREAM_MAXLEN = 2_000
# Group inspection is deliberately bounded; an unexpected topology skips trim.
EVENT_STREAM_MAX_GROUPS = 8
# A stable consumer name owns at most one active loop. The random lease token
# distinguishes incarnations without changing the consumer whose PEL is recovered.
CONSUMER_LEASE_TTL_MS = 30_000
CONSUMER_LEASE_RENEW_SECONDS = 10.0
CONSUMER_LEASE_RETRY_SECONDS = 0.1
CONSUMER_CANCEL_GRACE_SECONDS = 1.0
CONSUMER_LEASE_CLEANUP_SECONDS = 2.0
# Concurrent consumers must notice a head ACK soon enough to reclaim that
# trace's deferred durable successors, even when normal empty reads block longer.
CONCURRENT_ACTIVE_READ_BLOCK_MS = 100
# Publication only marks a stream dirty. One background worker coalesces and
# rate-limits the acknowledged-history Lua transaction across all streams.
EVENT_STREAM_TRIM_INTERVAL_SECONDS = 5.0

# One expiring JSON value shares aggregate worker telemetry with separate API
# processes. Per-record data is deliberately excluded by the reporter.
LATENCY_SNAPSHOT_KEY = "ai_trader:latency_metrics:snapshot"
LATENCY_SNAPSHOT_TTL_SECONDS = 30

# Observers receive (hook, details), where hook is one of dequeue, start, end,
# ack, or redelivery. A callback may be synchronous or asynchronous. Observer
# failures are isolated from durable consumption and never affect ACK decisions.
EventObserver = Callable[[str, dict[str, Any]], Any]


class NoOpEventObserver:
    """Optional observer default with no dependency on observability modules."""

    def __call__(self, _hook: str, _details: dict[str, Any]) -> None:
        return None


@dataclass
class _BufferedEvent:
    msg_id: str
    event: TradeEvent
    ordering_key: str
    details: dict[str, Any]
    sequence: int
    redelivery: bool = False
    retry_at: float = 0.0


RENEW_CONSUMER_LEASE_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('PEXPIRE', KEYS[1], ARGV[2])
end
return 0
"""

RELEASE_CONSUMER_LEASE_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('DEL', KEYS[1])
end
return 0
"""

ACK_CONSUMER_EVENT_LUA = """
if redis.call('GET', KEYS[1]) ~= ARGV[1] then
    return -1
end
return redis.call('XACK', KEYS[2], ARGV[2], ARGV[3])
"""


class ConsumerLeaseLost(RuntimeError):
    """The consume loop no longer owns its stable consumer identity."""


class EventBusClosed(RuntimeError):
    """An operation was attempted on an EventBus after close()."""


class _RedisConsumerLeaseWatchdog:
    """Renew and release a lease independently of the consumer event loop.

    The thread uses a separate synchronous Redis connection. Python handlers that
    block the event loop therefore cannot pause renewal. Release is requested by
    actual worker termination, never merely by requesting task cancellation.
    """

    def __init__(
        self,
        lease_key: str,
        token: str,
        consumer_name: str,
        ttl_ms: int,
        on_lost: Callable[[BaseException], None],
        *,
        client: Any | None = None,
    ) -> None:
        self._lease_key = lease_key
        self._token = token
        self._consumer_name = consumer_name
        self._ttl_ms = ttl_ms
        self._on_lost = on_lost
        self._client = client or sync_redis.Redis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_timeout=5,
            socket_connect_timeout=5,
        )
        self._stop = threading.Event()
        self._release_requested = threading.Event()
        self._error: BaseException | None = None
        self._thread = threading.Thread(
            target=self._run,
            name=f"consumer-lease-{consumer_name}",
            daemon=True,
        )

    @property
    def error(self) -> BaseException | None:
        return self._error

    def start(self) -> None:
        self._thread.start()

    def request_release(self) -> None:
        self._release_requested.set()
        self._stop.set()

    async def finish(self) -> None:
        """Request release and bound cleanup without waiting on handler code."""
        self.request_release()
        await asyncio.to_thread(
            self._thread.join,
            CONSUMER_LEASE_CLEANUP_SECONDS,
        )
        if self._thread.is_alive():
            logger.warning(
                "consumer_lease_watchdog_cleanup_timeout",
                consumer=self._consumer_name,
            )

    def _run(self) -> None:
        try:
            while not self._stop.wait(CONSUMER_LEASE_RENEW_SECONDS):
                renewed = self._client.eval(
                    RENEW_CONSUMER_LEASE_LUA,
                    1,
                    self._lease_key,
                    self._token,
                    self._ttl_ms,
                )
                if renewed != 1:
                    raise ConsumerLeaseLost(self._consumer_name)
        except Exception as exc:  # noqa: BLE001
            self._error = exc
            if not self._stop.is_set():
                try:
                    self._on_lost(exc)
                except Exception as callback_error:  # noqa: BLE001
                    logger.error(
                        "consumer_lease_loss_notification_failed",
                        error=str(callback_error)[:500],
                    )
        finally:
            if self._release_requested.is_set():
                try:
                    self._client.eval(
                        RELEASE_CONSUMER_LEASE_LUA,
                        1,
                        self._lease_key,
                        self._token,
                    )
                except Exception as exc:  # noqa: BLE001
                    # Expiry remains the crash-safe fallback; compare-and-delete
                    # still ensures that a successor's token cannot be removed.
                    logger.warning("consumer_lease_release_failed", error=str(exc)[:500])
            try:
                self._client.close()
            except Exception as exc:  # noqa: BLE001
                logger.warning("consumer_lease_client_close_failed", error=str(exc)[:500])


# This script is the trim transaction. In particular, XGROUP CREATE cannot
# appear between XINFO/XPENDING and XTRIM and invalidate the inspected topology.
# redis.call uses RESP2 here: XINFO GROUPS is an array of flat field/value maps,
# and XPENDING is an array of [id, consumer, idle, deliveries] arrays. The field
# helpers also tolerate map-shaped responses without weakening validation.
ACKNOWLEDGED_HISTORY_TRIM_LUA = """
local key = KEYS[1]
local max_length = tonumber(ARGV[1])
local max_groups = tonumber(ARGV[2])
if not max_length or not max_groups or max_length < 0 or max_groups < 1 then
    return 0
end

local length = redis.call('XLEN', key)
if type(length) ~= 'number' or length <= max_length then
    return 0
end

local function map_field(value, name)
    local direct = value[name]
    if direct ~= nil then
        return direct
    end
    for index = 1, #value - 1, 2 do
        if value[index] == name then
            return value[index + 1]
        end
    end
    return nil
end

-- Compare decimal ID components as normalized strings, avoiding Lua-number
-- precision loss for valid 64-bit Redis stream IDs.
local function normalize_part(value)
    local normalized = string.gsub(value, '^0+', '')
    if normalized == '' then
        return '0'
    end
    return normalized
end

local function parse_id(value)
    if type(value) ~= 'string' then
        return nil
    end
    local milliseconds, sequence = string.match(value, '^(%d+)%-(%d+)$')
    if not milliseconds then
        return nil
    end
    return normalize_part(milliseconds), normalize_part(sequence)
end

local function id_less(left_ms, left_seq, right_ms, right_seq)
    if #left_ms ~= #right_ms then
        return #left_ms < #right_ms
    end
    if left_ms ~= right_ms then
        return left_ms < right_ms
    end
    if #left_seq ~= #right_seq then
        return #left_seq < #right_seq
    end
    return left_seq < right_seq
end

local groups = redis.call('XINFO', 'GROUPS', key)
if type(groups) ~= 'table' or #groups == 0 or #groups > max_groups then
    return 0
end

local trim_id = nil
local trim_ms = nil
local trim_seq = nil
for index = 1, #groups do
    local group = groups[index]
    if type(group) ~= 'table' then
        return 0
    end
    local name = map_field(group, 'name')
    local delivered_id = map_field(group, 'last-delivered-id')
    local pending_count = map_field(group, 'pending')
    if type(name) ~= 'string' or type(pending_count) ~= 'number'
        or pending_count < 0 or pending_count % 1 ~= 0 then
        return 0
    end
    local delivered_ms, delivered_seq = parse_id(delivered_id)
    if not delivered_ms then
        return 0
    end

    local group_id = delivered_id
    local group_ms = delivered_ms
    local group_seq = delivered_seq
    local pending = redis.call('XPENDING', key, name, '-', '+', 1)
    if type(pending) ~= 'table' then
        return 0
    end
    if pending_count == 0 then
        if #pending ~= 0 then
            return 0
        end
    else
        if #pending ~= 1 or type(pending[1]) ~= 'table' then
            return 0
        end
        local first = pending[1]
        local pending_id = first['message_id'] or map_field(first, 'message_id')
        if pending_id == nil then
            local candidate = first[1]
            local candidate_ms, candidate_seq = parse_id(candidate)
            if candidate_ms then
                pending_id = candidate
            end
        end
        local pending_ms, pending_seq = parse_id(pending_id)
        if not pending_ms then
            return 0
        end
        if id_less(pending_ms, pending_seq, group_ms, group_seq) then
            group_id = pending_id
            group_ms = pending_ms
            group_seq = pending_seq
        end
    end

    if trim_id == nil or id_less(group_ms, group_seq, trim_ms, trim_seq) then
        trim_id = group_id
        trim_ms = group_ms
        trim_seq = group_seq
    end
end

if trim_id == nil or (trim_ms == '0' and trim_seq == '0') then
    return 0
end
-- Exact MINID retains the cursor and every successor, including pending holes.
return redis.call('XTRIM', key, 'MINID', trim_id)
"""


class EventBus:
    def __init__(
        self,
        lease_watchdog_factory: Callable[..., Any] | None = None,
        *,
        observer: EventObserver | None = None,
    ) -> None:
        self._redis: redis.Redis | None = None
        self._lease_watchdog_factory = lease_watchdog_factory or _RedisConsumerLeaseWatchdog
        self._observer = observer
        self._closed = False
        self._closed_event = asyncio.Event()
        self._trim_streams: set[str] = set()
        self._trim_wakeup = asyncio.Event()
        self._trim_task: asyncio.Task | None = None
        self._trim_not_before = 0.0

    def _ensure_open(self) -> None:
        if self._closed:
            raise EventBusClosed("event bus is closed")

    def _client(self) -> redis.Redis:
        self._ensure_open()
        client = self._redis
        if client is None:
            raise RuntimeError("event bus is not connected")
        return client

    async def connect(
        self,
        stream_key: str = STREAM_KEY,
        group_name: str = CONSUMER_GROUP,
    ) -> None:
        self._ensure_open()
        client = redis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_timeout=10,
            socket_connect_timeout=5,
        )
        self._redis = client
        await self._ensure_consumer_group(stream_key, group_name)
        # close() may have detached and closed this client during the await.
        self._ensure_open()

    async def ensure_group(
        self,
        group_name: str,
        *,
        stream_key: str = STREAM_KEY,
    ) -> None:
        """Create a durable independent group before any publisher can trim history."""
        self._ensure_open()
        if self._redis is None:
            await self.connect(stream_key, group_name)
        else:
            await self._ensure_consumer_group(stream_key, group_name)
        self._ensure_open()

    async def _ensure_consumer_group(self, stream_key: str, group_name: str) -> None:
        client = self._client()
        try:
            await client.xgroup_create(stream_key, group_name, id="0", mkstream=True)
        except redis.ResponseError as e:
            if "BUSYGROUP" not in str(e):
                raise

    async def publish(self, event: TradeEvent, *, stream_key: str = STREAM_KEY) -> str:
        self._ensure_open()
        if self._redis is None:
            await self.connect()
        client = self._client()
        data = event.model_dump(mode="json")
        # XADD MAXLEN can remove payloads whose IDs remain in a consumer-group
        # PEL. Append durably first, then independently reclaim only history
        # proven to be acknowledged/delivered by every group.
        self._ensure_open()
        msg_id = await client.xadd(stream_key, {"data": json.dumps(data)})
        # Never await capacity management on the publication hot path. The
        # scheduler checkpoint preserves cooperative/nonblocking fake clients,
        # while a real Redis EVAL remains exclusively in the background task.
        self._request_history_trim(stream_key)
        await asyncio.sleep(0)
        logger.info(
            "event_published",
            trace_id=event.trace_id,
            event_type=event.event_type.value,
            symbol=event.symbol,
        )
        return msg_id

    async def publish_latency_snapshot(
        self,
        snapshot: dict[str, Any],
        *,
        ttl_seconds: int = LATENCY_SNAPSHOT_TTL_SECONDS,
    ) -> None:
        """Replace the bounded cross-process telemetry snapshot.

        Unlike event publication, this method never reconnects lazily: reporters
        run only after startup has connected, and a closed bus stays closed.
        """
        client = self._client()
        if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, int):
            raise TypeError("ttl_seconds must be an integer")
        if ttl_seconds < 1:
            raise ValueError("ttl_seconds must be positive")
        # Enforce the transport boundary even if a future caller accidentally
        # supplies snapshot(include_records=True).
        shared_snapshot = {**snapshot, "records": []}
        encoded = json.dumps(shared_snapshot, separators=(",", ":"), allow_nan=False)
        self._ensure_open()
        await client.set(LATENCY_SNAPSHOT_KEY, encoded, ex=ttl_seconds)
        self._ensure_open()

    async def read_latency_snapshot(self) -> dict[str, Any] | None:
        """Read a valid aggregate snapshot without connecting or retaining records."""
        client = self._client()
        encoded = await client.get(LATENCY_SNAPSHOT_KEY)
        self._ensure_open()
        if not encoded:
            return None
        try:
            snapshot = json.loads(encoded)
        except (TypeError, ValueError):
            return None
        if not isinstance(snapshot, dict) or not snapshot:
            return None
        required_mappings = ("stages", "dependencies", "schedulers", "backlog", "counters")
        if any(not isinstance(snapshot.get(key), dict) for key in required_mappings):
            return None
        # A shared publisher is expected to use include_records=False. Never let
        # an older or accidental writer expose per-record data through this API.
        snapshot["records"] = []
        return snapshot

    def _request_history_trim(self, stream_key: str) -> None:
        if self._closed:
            return
        self._trim_streams.add(stream_key)
        self._trim_wakeup.set()
        task = self._trim_task
        if task is None or task.done():
            self._trim_task = asyncio.create_task(self._trim_maintenance_loop())

    async def _trim_maintenance_loop(self) -> None:
        """Single-flight, rate-limited retention; never runs inside publish()."""
        while not self._closed:
            if not self._trim_streams:
                self._trim_wakeup.clear()
                await self._trim_wakeup.wait()
                continue
            delay = self._trim_not_before - time.monotonic()
            if delay > 0:
                self._trim_wakeup.clear()
                try:
                    await asyncio.wait_for(self._trim_wakeup.wait(), timeout=delay)
                except TimeoutError:
                    pass
                continue
            self._trim_wakeup.clear()
            streams = tuple(self._trim_streams)
            # Clear this generation before awaiting Redis. A publish during the
            # in-flight trim then creates a new dirty generation instead of being
            # discarded with the completed snapshot.
            self._trim_streams.difference_update(streams)
            for stream_key in streams:
                if self._closed:
                    break
                try:
                    await self._trim_acknowledged_history(stream_key)
                except Exception as exc:  # noqa: BLE001
                    # Failure remains retryable, while a concurrent publisher's
                    # newer dirty generation is preserved by the idempotent add.
                    self._trim_streams.add(stream_key)
                    self._trim_wakeup.set()
                    # Retention is best-effort. A durable append must never be
                    # turned into an apparent publication or consumption failure.
                    logger.warning("event_stream_trim_failed", error=str(exc)[:500])
                finally:
                    self._trim_not_before = (
                        time.monotonic() + EVENT_STREAM_TRIM_INTERVAL_SECONDS
                    )

    async def _trim_acknowledged_history(self, stream_key: str = STREAM_KEY) -> int:
        """Atomically inspect all groups and trim only acknowledged history.

        One Lua invocation closes the group-creation race: a new id=0 group is
        either included with a 0-0 cursor (disabling trim) or created after the
        trim has linearized. Unexpected metadata/topology returns zero, and the
        caller treats every script failure as retention, never as an XADD error.
        """
        if self._closed or self._redis is None:
            return 0
        client = self._client()
        result = await client.eval(
            ACKNOWLEDGED_HISTORY_TRIM_LUA,
            1,
            stream_key,
            EVENT_STREAM_MAXLEN,
            EVENT_STREAM_MAX_GROUPS,
        )
        return int(result or 0)

    async def consume(
        self,
        consumer_name: str,
        handler: Callable[[TradeEvent], Any],
        count: int = 10,
        block_ms: int = 5000,
        *,
        max_concurrency: int = 1,
        stream_key: str = STREAM_KEY,
        group_name: str = CONSUMER_GROUP,
        observer: EventObserver | None = None,
    ) -> None:
        """Supervise one fenced consume loop for a stable consumer identity.

        ``max_concurrency`` bounds handler/ACK lifecycles. Local read-ahead is
        capped and retains at most one current head per ordering trace; later
        successors remain durable in Redis's PEL until that head is ACKed.
        A trace is one ordering partition (symbol is the fallback for legacy
        events with an empty trace), so unrelated traces can run concurrently.
        ``stream_key``/``group_name`` allow durable independent consumers such
        as a learning group without changing the trade_events defaults.

        An independent watchdog renews while the event loop is blocked. Cleanup is
        bounded: if handler code suppresses cancellation, this coroutine exits but
        the watchdog retains ownership until the worker *actually* terminates.
        """
        self._ensure_open()
        if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int):
            raise TypeError("max_concurrency must be an integer")
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")
        if self._redis is None:
            await self.connect(stream_key, group_name)
        elif (stream_key, group_name) != (STREAM_KEY, CONSUMER_GROUP):
            await self._ensure_consumer_group(stream_key, group_name)
        self._client()

        lease_key = self._consumer_lease_key(consumer_name, stream_key, group_name)
        token = uuid4().hex
        while not await self._acquire_consumer_lease(lease_key, token, CONSUMER_LEASE_TTL_MS):
            self._ensure_open()
            await asyncio.sleep(CONSUMER_LEASE_RETRY_SECONDS)
            self._ensure_open()
        # Do not start a watchdog or worker if close raced lease acquisition.
        self._ensure_open()

        lease_lost = asyncio.Event()
        stop_requested = asyncio.Event()
        loop = asyncio.get_running_loop()

        def on_lease_lost(_error: BaseException) -> None:
            loop.call_soon_threadsafe(lease_lost.set)

        try:
            watchdog = self._lease_watchdog_factory(
                lease_key,
                token,
                consumer_name,
                CONSUMER_LEASE_TTL_MS,
                on_lease_lost,
            )
            watchdog.start()
        except BaseException:
            # The watchdog never accepted ownership. Release the exact acquired
            # incarnation through a client independent of close()/cancellation.
            await self._release_pre_handoff_consumer_lease(lease_key, token)
            raise

        worker = asyncio.create_task(
            self._consume_loop(
                consumer_name,
                handler,
                count,
                block_ms,
                lease_key,
                token,
                lease_lost,
                stop_requested,
                max_concurrency=max_concurrency,
                stream_key=stream_key,
                group_name=group_name,
                observer=observer if observer is not None else self._observer,
            )
        )

        def worker_finished(task: asyncio.Task) -> None:
            # Cancellation is only a request. Actual task completion is the sole
            # normal path that permits compare-and-delete lease release.
            watchdog.request_release()
            if not task.cancelled():
                task.exception()  # Retrieve detached failures before process exit.

        worker.add_done_callback(worker_finished)
        loss_waiter = asyncio.create_task(lease_lost.wait())
        close_waiter = asyncio.create_task(self._closed_event.wait())
        try:
            done, _pending = await asyncio.wait(
                (worker, loss_waiter, close_waiter),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if close_waiter in done:
                raise EventBusClosed("event bus is closed")
            if loss_waiter in done:
                error = ConsumerLeaseLost(consumer_name)
                if watchdog.error is not None:
                    raise error from watchdog.error
                raise error
            await worker
        finally:
            stop_requested.set()
            worker.cancel()
            # asyncio.wait has a real upper bound even when handler code catches
            # CancelledError. Never gather an uncancellable handler indefinitely.
            await asyncio.wait(
                {worker},
                timeout=CONSUMER_CANCEL_GRACE_SECONDS,
            )
            if worker.done():
                await watchdog.finish()
            # Otherwise worker_finished retains renewal until it is safe to release.
            loss_waiter.cancel()
            close_waiter.cancel()
            await asyncio.wait(
                {loss_waiter, close_waiter},
                timeout=CONSUMER_CANCEL_GRACE_SECONDS,
            )

    @staticmethod
    def _consumer_lease_key(
        consumer_name: str,
        stream_key: str = STREAM_KEY,
        group_name: str = CONSUMER_GROUP,
    ) -> str:
        return f"{stream_key}:{group_name}:{consumer_name}:consume-lease"

    async def _acquire_consumer_lease(self, lease_key: str, token: str, ttl_ms: int) -> bool:
        client = self._client()
        # SET NX PX is atomic: exactly one incarnation of this name can acquire.
        acquired = bool(await client.set(lease_key, token, nx=True, px=ttl_ms))
        if not acquired:
            return False
        try:
            # A known-successful SET needs one cancellation/close checkpoint
            # before the watchdog handoff. Otherwise a closed bus can strand its
            # random token until TTL even though no worker or watchdog exists.
            await asyncio.sleep(0)
            self._ensure_open()
        except BaseException:
            await self._release_pre_handoff_consumer_lease(lease_key, token)
            raise
        return True

    async def _release_pre_handoff_consumer_lease(self, lease_key: str, token: str) -> bool:
        """Compare-delete an acquired token without reusing a detached client.

        This short-lived synchronous connection is exclusively cleanup: unlike a
        retained redis-py async client, it cannot transparently reconnect an old
        EventBus for later reads or ACKs. Cancellation of the awaiting task does
        not stop the already-submitted worker thread from finishing the release.
        """

        def release() -> bool:
            client = sync_redis.Redis.from_url(
                settings.redis_url,
                decode_responses=True,
                socket_timeout=CONSUMER_LEASE_CLEANUP_SECONDS,
                socket_connect_timeout=CONSUMER_LEASE_CLEANUP_SECONDS,
            )
            try:
                return (
                    client.eval(
                        RELEASE_CONSUMER_LEASE_LUA,
                        1,
                        lease_key,
                        token,
                    )
                    == 1
                )
            finally:
                client.close()

        try:
            return await asyncio.to_thread(release)
        except Exception as exc:  # noqa: BLE001
            # TTL remains the crash-safe fallback; preserve the original failure.
            logger.warning("pre_handoff_consumer_lease_release_failed", error=str(exc)[:500])
            return False

    async def _renew_consumer_lease(self, lease_key: str, token: str, ttl_ms: int) -> bool:
        client = self._client()
        result = await client.eval(
            RENEW_CONSUMER_LEASE_LUA,
            1,
            lease_key,
            token,
            ttl_ms,
        )
        return result == 1

    async def _release_consumer_lease(self, lease_key: str, token: str) -> bool:
        client = self._client()
        result = await client.eval(
            RELEASE_CONSUMER_LEASE_LUA,
            1,
            lease_key,
            token,
        )
        return result == 1

    async def _ack_consumer_event(
        self,
        lease_key: str,
        token: str,
        consumer_name: str,
        msg_id: str,
        lease_lost: asyncio.Event,
        stream_key: str = STREAM_KEY,
        group_name: str = CONSUMER_GROUP,
    ) -> int:
        # close() during a handler is observed here, before any Lua/XACK request.
        client = self._client()
        result = await client.eval(
            ACK_CONSUMER_EVENT_LUA,
            2,
            lease_key,
            stream_key,
            token,
            group_name,
            msg_id,
        )
        if result == -1:
            lease_lost.set()
            raise ConsumerLeaseLost(consumer_name)
        return int(result or 0)

    @staticmethod
    def _event_ordering_key(event: TradeEvent) -> str:
        # A trace may contain multiple symbols/stages; partitioning by symbol
        # first would permit stage overlap within that trace. Empty legacy trace
        # IDs retain a deterministic per-symbol fallback.
        return f"trace:{event.trace_id}" if event.trace_id else f"symbol:{event.symbol}"

    @staticmethod
    async def _notify_observer(
        observer: EventObserver | None,
        hook: str,
        **details: Any,
    ) -> None:
        if observer is None:
            return
        try:
            result = observer(hook, details)
            if inspect.isawaitable(result):
                await result
        except Exception as exc:  # noqa: BLE001
            logger.warning("event_observer_error", hook=hook, error=str(exc)[:500])

    def _ensure_consumer_active(
        self,
        consumer_name: str,
        lease_lost: asyncio.Event,
        stop_requested: asyncio.Event,
    ) -> None:
        self._ensure_open()
        if stop_requested.is_set():
            raise asyncio.CancelledError
        if lease_lost.is_set():
            raise ConsumerLeaseLost(consumer_name)

    async def _consume_loop(
        self,
        consumer_name: str,
        handler: Callable[[TradeEvent], Any],
        count: int,
        block_ms: int,
        lease_key: str,
        token: str,
        lease_lost: asyncio.Event,
        stop_requested: asyncio.Event,
        *,
        max_concurrency: int = 1,
        stream_key: str = STREAM_KEY,
        group_name: str = CONSUMER_GROUP,
        observer: EventObserver | None = None,
    ) -> None:
        if max_concurrency == 1:
            await self._consume_loop_serial(
                consumer_name,
                handler,
                count,
                block_ms,
                lease_key,
                token,
                lease_lost,
                stop_requested,
                stream_key,
                group_name,
                observer,
            )
        else:
            await self._consume_loop_concurrent(
                consumer_name,
                handler,
                count,
                block_ms,
                lease_key,
                token,
                lease_lost,
                stop_requested,
                max_concurrency,
                stream_key,
                group_name,
                observer,
            )

    async def _consume_loop_serial(
        self,
        consumer_name: str,
        handler: Callable[[TradeEvent], Any],
        count: int,
        block_ms: int,
        lease_key: str,
        token: str,
        lease_lost: asyncio.Event,
        stop_requested: asyncio.Event,
        stream_key: str,
        group_name: str,
        observer: EventObserver | None,
    ) -> None:
        """Compatibility path: one handler, one ACK, then one bounded read."""
        self._client()
        recovered_pending = False
        pending_cursor = "0"
        next_pending_read = 0.0
        retry_after: dict[str, float] = {}
        failed_traces: dict[str, str] = {}
        # A poison pending entry must not prevent independent new events from
        # reaching their handlers. Retries remain pending and use bounded backoff.
        retry_delay = min(max(block_ms / 1000, 0.1), 5.0)
        while True:
            self._ensure_consumer_active(consumer_name, lease_lost, stop_requested)
            client = self._client()
            now = time.monotonic()
            reading_pending = not recovered_pending or now >= next_pending_read
            try:
                if reading_pending:
                    messages = await client.xreadgroup(
                        group_name,
                        consumer_name,
                        {stream_key: pending_cursor},
                        count=count,
                        block=1,
                    )
                    recovered_pending = True
                    pending_ids = [
                        msg_id
                        for _stream, entries in (messages or [])
                        for msg_id, _fields in entries
                    ]
                    if pending_ids:
                        # Advance even when handling fails. Otherwise the oldest
                        # poison batch hides every later pending ID forever.
                        pending_cursor = pending_ids[-1]
                        next_pending_read = time.monotonic()
                    else:
                        # A complete pass restarts at zero after bounded backoff so
                        # failed IDs are retried without blocking this pass or new work.
                        pending_cursor = "0"
                        next_pending_read = time.monotonic() + retry_delay
                else:
                    messages = await client.xreadgroup(
                        group_name,
                        consumer_name,
                        {stream_key: ">"},
                        count=count,
                        block=block_ms,
                    )
            except (redis.TimeoutError, TimeoutError):
                continue
            except redis.ConnectionError as e:
                logger.warning("redis_connection_error", error=str(e))
                self._ensure_consumer_active(consumer_name, lease_lost, stop_requested)
                await self.connect(stream_key, group_name)
                continue

            if not self._has_entries(messages):
                continue
            for _stream, entries in messages:
                for msg_id, fields in entries:
                    self._ensure_consumer_active(consumer_name, lease_lost, stop_requested)
                    if reading_pending and retry_after.get(msg_id, 0.0) > time.monotonic():
                        continue
                    details = {
                        "consumer_name": consumer_name,
                        "stream_key": stream_key,
                        "group_name": group_name,
                        "msg_id": msg_id,
                        "redelivery": reading_pending,
                    }
                    try:
                        raw = json.loads(fields["data"])
                        event = TradeEvent.model_validate(raw)
                    except (ConsumerLeaseLost, EventBusClosed):
                        raise
                    except Exception as e:  # noqa: BLE001
                        retry_after[msg_id] = time.monotonic() + retry_delay
                        await self._notify_observer(
                            observer, "dequeue", **details, event=None
                        )
                        if reading_pending:
                            await self._notify_observer(observer, "redelivery", **details)
                        await self._notify_observer(
                            observer,
                            "end",
                            **details,
                            event=None,
                            success=False,
                            error=str(e),
                        )
                        logger.error(
                            "event_handler_error",
                            msg_id=msg_id,
                            error=str(e),
                            retry_seconds=retry_delay,
                        )
                        continue

                    ordering_key = self._event_ordering_key(event)
                    details.update(
                        event=event,
                        trace_id=event.trace_id,
                        symbol=event.symbol,
                        ordering_key=ordering_key,
                    )
                    await self._notify_observer(observer, "dequeue", **details)
                    if reading_pending:
                        await self._notify_observer(observer, "redelivery", **details)
                    # A failed predecessor stays pending and pins its whole trace.
                    # Other traces remain eligible, so poison cannot starve them.
                    if failed_traces.get(ordering_key, msg_id) != msg_id:
                        continue
                    try:
                        self._ensure_consumer_active(consumer_name, lease_lost, stop_requested)
                        await self._notify_observer(observer, "start", **details)
                        await handler(event)
                    except (ConsumerLeaseLost, EventBusClosed):
                        raise
                    except Exception as e:  # noqa: BLE001
                        # Failed downstream publication stays pending. ACKing it
                        # would silently discard durable work.
                        retry_after[msg_id] = time.monotonic() + retry_delay
                        failed_traces[ordering_key] = msg_id
                        await self._notify_observer(
                            observer,
                            "end",
                            **details,
                            success=False,
                            error=str(e),
                        )
                        logger.error(
                            "event_handler_error",
                            msg_id=msg_id,
                            error=str(e),
                            retry_seconds=retry_delay,
                        )
                        continue
                    await self._notify_observer(observer, "end", **details, success=True)
                    self._ensure_consumer_active(consumer_name, lease_lost, stop_requested)
                    try:
                        acknowledged = await self._ack_consumer_event(
                            lease_key,
                            token,
                            consumer_name,
                            msg_id,
                            lease_lost,
                            stream_key,
                            group_name,
                        )
                    except (ConsumerLeaseLost, EventBusClosed):
                        raise
                    except Exception as e:  # noqa: BLE001
                        retry_after[msg_id] = time.monotonic() + retry_delay
                        failed_traces[ordering_key] = msg_id
                        logger.error("event_ack_error", msg_id=msg_id, error=str(e))
                        continue
                    retry_after.pop(msg_id, None)
                    if failed_traces.get(ordering_key) == msg_id:
                        failed_traces.pop(ordering_key, None)
                    await self._notify_observer(
                        observer, "ack", **details, result=acknowledged
                    )

    async def _consume_loop_concurrent(
        self,
        consumer_name: str,
        handler: Callable[[TradeEvent], Any],
        count: int,
        block_ms: int,
        lease_key: str,
        token: str,
        lease_lost: asyncio.Event,
        stop_requested: asyncio.Event,
        max_concurrency: int,
        stream_key: str,
        group_name: str,
        observer: EventObserver | None,
    ) -> None:
        """Dispatch one local head per trace without cross-trace starvation."""
        self._client()
        recovered_pending = False
        pending_cursor = "0"
        next_pending_read = 0.0
        pending_reset_generation = 0
        # Malformed entries remain durable in the PEL. This OrderedDict retains
        # only their bounded local backoff metadata, oldest retry first.
        retry_after: OrderedDict[str, float] = OrderedDict()
        queues: dict[str, deque[_BufferedEvent]] = {}
        active_traces: set[str] = set()
        # Buffered/active trace heads and malformed backoffs share bounded local
        # admission. Known IDs fence duplicate pending scans; successors stay solely
        # in the durable PEL and require no unbounded local deferred-ID set.
        known_ids: set[str] = set()
        tasks: set[asyncio.Task] = set()
        retry_delay = min(max(block_ms / 1000, 0.1), 5.0)
        # At most one configured read batch may wait beyond active handler slots.
        read_capacity = max_concurrency + max(1, count)
        admission_sequence = 0

        def collect_done() -> None:
            for task in tuple(tasks):
                if not task.done():
                    continue
                tasks.discard(task)
                if task.cancelled():
                    raise asyncio.CancelledError
                error = task.exception()
                if error is not None:
                    raise error

        def prune_retry_after(now: float) -> None:
            # Expiry is eviction from local memory only. A later pending scan
            # rediscovers the durable ID and validates its current payload again.
            for msg_id, retry_at in tuple(retry_after.items()):
                if retry_at <= now:
                    retry_after.pop(msg_id, None)

        def remember_malformed_retry(msg_id: str) -> None:
            retry_after.pop(msg_id, None)
            retry_after[msg_id] = time.monotonic() + retry_delay
            # A response is bounded by the capacity available when its read began.
            # Keep this defensive overflow guard for stale/unusual Redis responses:
            # local backoff never grows beyond the valid-work admission budget.
            while retry_after and (
                len(retry_after) > read_capacity
                or len(known_ids) + len(retry_after) > read_capacity
            ):
                retry_after.popitem(last=False)

        def next_retry_seconds() -> float | None:
            now = time.monotonic()
            delays = [
                queue[0].retry_at - now
                for key, queue in queues.items()
                if queue and key not in active_traces and queue[0].retry_at > now
            ]
            delays.extend(
                retry_at - now for retry_at in retry_after.values() if retry_at > now
            )
            return max(0.0, min(delays)) if delays else None

        def dispatch_ready() -> int:
            for key in tuple(queues):
                if not queues[key] and key not in active_traces:
                    queues.pop(key, None)
            available = max_concurrency - len(tasks)
            if available <= 0:
                return 0
            now = time.monotonic()
            ready = sorted(
                (
                    queue[0]
                    for key, queue in queues.items()
                    if queue and key not in active_traces and queue[0].retry_at <= now
                ),
                key=lambda work: work.sequence,
            )
            dispatched = 0
            for work in ready[:available]:
                queue = queues[work.ordering_key]
                # Each trace exposes only its head. A failed head is reinserted at
                # the left, so no successor can overtake it before successful ACK.
                queue.popleft()
                active_traces.add(work.ordering_key)
                task = asyncio.create_task(run_message(work))
                tasks.add(task)
                dispatched += 1
            return dispatched

        def retry(work: _BufferedEvent) -> None:
            work.retry_at = time.monotonic() + retry_delay
            work.redelivery = True
            queues[work.ordering_key].appendleft(work)

        async def run_message(work: _BufferedEvent) -> None:
            nonlocal next_pending_read, pending_cursor, pending_reset_generation
            details = {**work.details, "redelivery": work.redelivery}
            head_acknowledged = False
            try:
                self._ensure_consumer_active(consumer_name, lease_lost, stop_requested)
                if work.redelivery:
                    await self._notify_observer(observer, "redelivery", **details)
                self._ensure_consumer_active(consumer_name, lease_lost, stop_requested)
                await self._notify_observer(observer, "start", **details)
                try:
                    await handler(work.event)
                except (ConsumerLeaseLost, EventBusClosed):
                    raise
                except Exception as e:  # noqa: BLE001
                    retry(work)
                    await self._notify_observer(
                        observer,
                        "end",
                        **details,
                        success=False,
                        error=str(e),
                    )
                    logger.error(
                        "event_handler_error",
                        msg_id=work.msg_id,
                        error=str(e),
                        retry_seconds=retry_delay,
                    )
                    return
                await self._notify_observer(observer, "end", **details, success=True)
                self._ensure_consumer_active(consumer_name, lease_lost, stop_requested)
                try:
                    acknowledged = await self._ack_consumer_event(
                        lease_key,
                        token,
                        consumer_name,
                        work.msg_id,
                        lease_lost,
                        stream_key,
                        group_name,
                    )
                except (ConsumerLeaseLost, EventBusClosed):
                    raise
                except Exception as e:  # noqa: BLE001
                    retry(work)
                    logger.error("event_ack_error", msg_id=work.msg_id, error=str(e))
                    return
                known_ids.discard(work.msg_id)
                await self._notify_observer(observer, "ack", **details, result=acknowledged)
                head_acknowledged = True
            finally:
                active_traces.discard(work.ordering_key)
                if head_acknowledged:
                    # The next pending pass starts at the oldest surviving PEL
                    # entry. Any successors deferred behind this head are now the
                    # only local work eligible for that ordering trace.
                    pending_cursor = "0"
                    next_pending_read = 0.0
                    pending_reset_generation += 1

        try:
            while True:
                collect_done()
                self._ensure_consumer_active(consumer_name, lease_lost, stop_requested)
                prune_retry_after(time.monotonic())
                dispatched = dispatch_ready()
                if dispatched:
                    # Let immediate handlers/fakes enter before another read. A
                    # network XREADGROUP yields naturally; an AsyncMock may not.
                    await asyncio.sleep(0)
                    collect_done()
                self._ensure_consumer_active(consumer_name, lease_lost, stop_requested)

                if len(known_ids) + len(retry_after) >= read_capacity:
                    # Valid heads and malformed backoff share one bounded local
                    # admission domain. Expired retries were pruned above, so this
                    # wait always has a durable rediscovery path after backoff.
                    retry_seconds = next_retry_seconds()
                    if tasks:
                        await asyncio.wait(
                            tuple(tasks),
                            timeout=retry_seconds,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                    else:
                        await asyncio.sleep(
                            retry_seconds if retry_seconds is not None else retry_delay
                        )
                    continue

                capacity = read_capacity - len(known_ids) - len(retry_after)
                client = self._client()
                now = time.monotonic()
                reading_pending = not recovered_pending or now >= next_pending_read
                read_count = min(count, capacity)
                # These bounded snapshots fence an in-flight response if a
                # handler ACKs while Redis is answering this read.
                ids_known_at_read = set(known_ids)
                read_pending_reset_generation = pending_reset_generation
                try:
                    if reading_pending:
                        messages = await client.xreadgroup(
                            group_name,
                            consumer_name,
                            {stream_key: pending_cursor},
                            count=read_count,
                            block=1,
                        )
                        recovered_pending = True
                        pending_ids = [
                            msg_id
                            for _stream, entries in (messages or [])
                            for msg_id, _fields in entries
                        ]
                        if read_pending_reset_generation != pending_reset_generation:
                            # An ACK completed during this read. Its request to
                            # restart at the oldest PEL entry is newer than this
                            # response's cursor and must not be overwritten.
                            pending_cursor = "0"
                            next_pending_read = 0.0
                        elif pending_ids:
                            pending_cursor = pending_ids[-1]
                            next_pending_read = time.monotonic()
                        else:
                            pending_cursor = "0"
                            next_pending_read = time.monotonic() + retry_delay
                    else:
                        effective_block = block_ms
                        if known_ids or tasks:
                            # Do not sit in a multi-second new-event read while a
                            # head ACK is waiting to release durable successors.
                            effective_block = min(
                                effective_block,
                                CONCURRENT_ACTIVE_READ_BLOCK_MS,
                            )
                        retry_seconds = next_retry_seconds()
                        if retry_seconds is not None:
                            effective_block = min(
                                effective_block,
                                max(1, int(retry_seconds * 1000)),
                            )
                        messages = await client.xreadgroup(
                            group_name,
                            consumer_name,
                            {stream_key: ">"},
                            count=read_count,
                            block=effective_block,
                        )
                except (redis.TimeoutError, TimeoutError):
                    continue
                except redis.ConnectionError as e:
                    logger.warning("redis_connection_error", error=str(e))
                    self._ensure_consumer_active(consumer_name, lease_lost, stop_requested)
                    await self.connect(stream_key, group_name)
                    continue

                if not self._has_entries(messages):
                    continue
                for _stream, entries in messages:
                    for msg_id, fields in entries:
                        self._ensure_consumer_active(consumer_name, lease_lost, stop_requested)
                        if msg_id in known_ids or msg_id in ids_known_at_read:
                            # A pending scan may return buffered/executing work or
                            # a head ACKed while this read was in flight. Neither
                            # may be dispatched or ACKed for a second time.
                            await self._notify_observer(
                                observer,
                                "dequeue",
                                consumer_name=consumer_name,
                                stream_key=stream_key,
                                group_name=group_name,
                                msg_id=msg_id,
                                event=None,
                                redelivery=reading_pending,
                                duplicate=True,
                            )
                            continue
                        if reading_pending and retry_after.get(msg_id, 0.0) > time.monotonic():
                            continue
                        details = {
                            "consumer_name": consumer_name,
                            "stream_key": stream_key,
                            "group_name": group_name,
                            "msg_id": msg_id,
                            "redelivery": reading_pending,
                            "duplicate": False,
                        }
                        try:
                            raw = json.loads(fields["data"])
                            event = TradeEvent.model_validate(raw)
                        except (ConsumerLeaseLost, EventBusClosed):
                            raise
                        except Exception as e:  # noqa: BLE001
                            remember_malformed_retry(msg_id)
                            await self._notify_observer(
                                observer, "dequeue", **details, event=None
                            )
                            if reading_pending:
                                await self._notify_observer(observer, "redelivery", **details)
                            await self._notify_observer(
                                observer,
                                "end",
                                **details,
                                event=None,
                                success=False,
                                error=str(e),
                            )
                            logger.error(
                                "event_handler_error",
                                msg_id=msg_id,
                                error=str(e),
                                retry_seconds=retry_delay,
                            )
                            continue

                        # A repaired payload is no longer malformed. Drop its old
                        # backoff before normal bounded valid-head admission.
                        retry_after.pop(msg_id, None)
                        ordering_key = self._event_ordering_key(event)
                        details.update(
                            event=event,
                            trace_id=event.trace_id,
                            symbol=event.symbol,
                            ordering_key=ordering_key,
                        )
                        if ordering_key in active_traces or queues.get(ordering_key):
                            # This is a durable successor, not another local unit
                            # of work. Pending scans may encounter it repeatedly,
                            # but only the current trace head can be dispatched or
                            # ACKed; no successor IDs are retained locally.
                            details["duplicate"] = True
                            details["deferred"] = True
                            await self._notify_observer(observer, "dequeue", **details)
                            continue
                        await self._notify_observer(observer, "dequeue", **details)
                        self._ensure_consumer_active(consumer_name, lease_lost, stop_requested)
                        admission_sequence += 1
                        work = _BufferedEvent(
                            msg_id=msg_id,
                            event=event,
                            ordering_key=ordering_key,
                            details=details,
                            sequence=admission_sequence,
                            redelivery=reading_pending,
                        )
                        queues.setdefault(ordering_key, deque()).append(work)
                        known_ids.add(msg_id)
        finally:
            # Children are contained by the worker's lifetime. If one suppresses
            # cancellation, this worker remains alive and its watchdog retains the
            # stable lease until the handler actually exits; no child can ACK after
            # this local stop gate is set. Buffered IDs remain in Redis's PEL.
            stop_requested.set()
            for task in tuple(tasks):
                task.cancel()
            if tasks:
                await asyncio.gather(*tuple(tasks), return_exceptions=True)

    async def read_recent(
        self,
        count: int = 50,
        *,
        stream_key: str = STREAM_KEY,
    ) -> list[TradeEvent]:
        self._ensure_open()
        if self._redis is None:
            await self.connect()
        client = self._client()
        entries = await client.xrevrange(stream_key, count=count)
        self._ensure_open()
        events = []
        for _msg_id, fields in entries:
            events.append(TradeEvent.model_validate(json.loads(fields["data"])))
        return events

    async def close(self) -> None:
        # Detach first so every subsequent public operation fails closed and no
        # redis-py call can transparently reconnect through self._redis. Active
        # workers observe _closed before dispatch/ACK; their independent watchdog
        # retains its own client solely until actual worker termination/release.
        self._closed = True
        self._closed_event.set()
        self._trim_wakeup.set()
        trim_task = self._trim_task
        if trim_task is not None:
            trim_task.cancel()
        client = self._redis
        self._redis = None
        try:
            if client is not None:
                await client.aclose()
        finally:
            if trim_task is not None:
                await asyncio.wait(
                    {trim_task},
                    timeout=CONSUMER_CANCEL_GRACE_SECONDS,
                )

    @staticmethod
    def _has_entries(messages) -> bool:
        return bool(messages) and any(entries for _stream, entries in messages)


async def publish_stage_event(
    bus: EventBus,
    trace_id: str,
    event_type: EventType,
    stage: str,
    symbol: str,
    market: str,
    payload: dict,
    memo: str = "",
) -> None:
    from src.models.schemas import MarketType, PipelineStage

    event = TradeEvent(
        trace_id=trace_id,
        event_type=event_type,
        stage=PipelineStage(stage),
        symbol=symbol,
        market=MarketType(market),
        payload=payload,
        agent_memo=memo,
    )
    await bus.publish(event)
