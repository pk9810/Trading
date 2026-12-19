import asyncio
import json
import threading
import time
from collections.abc import Callable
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
    def __init__(self, lease_watchdog_factory: Callable[..., Any] | None = None) -> None:
        self._redis: redis.Redis | None = None
        self._lease_watchdog_factory = lease_watchdog_factory or _RedisConsumerLeaseWatchdog
        self._closed = False
        self._closed_event = asyncio.Event()

    def _ensure_open(self) -> None:
        if self._closed:
            raise EventBusClosed("event bus is closed")

    def _client(self) -> redis.Redis:
        self._ensure_open()
        client = self._redis
        if client is None:
            raise RuntimeError("event bus is not connected")
        return client

    async def connect(self) -> None:
        self._ensure_open()
        client = redis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_timeout=10,
            socket_connect_timeout=5,
        )
        self._redis = client
        try:
            await client.xgroup_create(STREAM_KEY, CONSUMER_GROUP, id="0", mkstream=True)
        except redis.ResponseError as e:
            if "BUSYGROUP" not in str(e):
                raise
        # close() may have detached and closed this client during the await.
        self._ensure_open()

    async def publish(self, event: TradeEvent) -> str:
        self._ensure_open()
        if self._redis is None:
            await self.connect()
        client = self._client()
        data = event.model_dump(mode="json")
        # XADD MAXLEN can remove payloads whose IDs remain in a consumer-group
        # PEL. Append durably first, then independently reclaim only history
        # proven to be acknowledged/delivered by every group.
        self._ensure_open()
        msg_id = await client.xadd(STREAM_KEY, {"data": json.dumps(data)})
        try:
            # A close racing an already-issued XADD must not issue a post-close
            # trim. The successful append retains its original return semantics.
            await self._trim_acknowledged_history()
        except Exception as exc:  # noqa: BLE001
            # Capacity management is best-effort and must never turn a durable
            # publication into an apparent failure or acknowledge pending work.
            logger.warning("event_stream_trim_failed", error=str(exc)[:500])
        logger.info(
            "event_published",
            trace_id=event.trace_id,
            event_type=event.event_type.value,
            symbol=event.symbol,
        )
        return msg_id

    async def _trim_acknowledged_history(self) -> int:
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
            STREAM_KEY,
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
    ) -> None:
        """Supervise one fenced consume loop for a stable consumer identity.

        An independent watchdog renews while the event loop is blocked. Cleanup is
        bounded: if handler code suppresses cancellation, this coroutine exits but
        the watchdog retains ownership until the worker *actually* terminates.
        """
        self._ensure_open()
        if self._redis is None:
            await self.connect()
        self._client()

        lease_key = self._consumer_lease_key(consumer_name)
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
    def _consumer_lease_key(consumer_name: str) -> str:
        return f"{STREAM_KEY}:{CONSUMER_GROUP}:{consumer_name}:consume-lease"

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
    ) -> int:
        # close() during a handler is observed here, before any Lua/XACK request.
        client = self._client()
        result = await client.eval(
            ACK_CONSUMER_EVENT_LUA,
            2,
            lease_key,
            STREAM_KEY,
            token,
            CONSUMER_GROUP,
            msg_id,
        )
        if result == -1:
            lease_lost.set()
            raise ConsumerLeaseLost(consumer_name)
        return int(result or 0)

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
    ) -> None:
        self._client()
        recovered_pending = False
        pending_cursor = "0"
        next_pending_read = 0.0
        retry_after: dict[str, float] = {}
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
                        CONSUMER_GROUP,
                        consumer_name,
                        {STREAM_KEY: pending_cursor},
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
                        CONSUMER_GROUP,
                        consumer_name,
                        {STREAM_KEY: ">"},
                        count=count,
                        block=block_ms,
                    )
            except (redis.TimeoutError, TimeoutError):
                continue
            except redis.ConnectionError as e:
                logger.warning("redis_connection_error", error=str(e))
                self._ensure_consumer_active(consumer_name, lease_lost, stop_requested)
                await self.connect()
                continue

            if not self._has_entries(messages):
                continue
            for _stream, entries in messages:
                for msg_id, fields in entries:
                    self._ensure_consumer_active(consumer_name, lease_lost, stop_requested)
                    if reading_pending and retry_after.get(msg_id, 0.0) > time.monotonic():
                        continue
                    try:
                        raw = json.loads(fields["data"])
                        event = TradeEvent.model_validate(raw)
                        self._ensure_consumer_active(consumer_name, lease_lost, stop_requested)
                        await handler(event)
                    except (ConsumerLeaseLost, EventBusClosed):
                        raise
                    except Exception as e:  # noqa: BLE001
                        # Malformed events and failed downstream publication stay
                        # pending. Acknowledging either would silently discard work.
                        retry_after[msg_id] = time.monotonic() + retry_delay
                        logger.error(
                            "event_handler_error",
                            msg_id=msg_id,
                            error=str(e),
                            retry_seconds=retry_delay,
                        )
                        continue
                    self._ensure_consumer_active(consumer_name, lease_lost, stop_requested)
                    retry_after.pop(msg_id, None)
                    try:
                        await self._ack_consumer_event(
                            lease_key,
                            token,
                            consumer_name,
                            msg_id,
                            lease_lost,
                        )
                    except (ConsumerLeaseLost, EventBusClosed):
                        raise
                    except Exception as e:  # noqa: BLE001
                        logger.error("event_ack_error", msg_id=msg_id, error=str(e))

    async def read_recent(self, count: int = 50) -> list[TradeEvent]:
        self._ensure_open()
        if self._redis is None:
            await self.connect()
        client = self._client()
        entries = await client.xrevrange(STREAM_KEY, count=count)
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
        client = self._redis
        self._redis = None
        if client is not None:
            await client.aclose()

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
