import asyncio
import json
import shutil
import subprocess
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
import redis.asyncio as redis_client

from src.bus.events import (
    ACKNOWLEDGED_HISTORY_TRIM_LUA,
    CONSUMER_GROUP,
    EVENT_STREAM_MAX_GROUPS,
    EVENT_STREAM_MAXLEN,
    STREAM_KEY,
    ConsumerLeaseLost,
    EventBus,
    EventBusClosed,
    publish_stage_event,
)
from src.main import Orchestrator
from src.models.schemas import EventType, MarketType, PipelineStage, TradeEvent


def _id_key(value):
    milliseconds, sequence = value.split("-")
    return int(milliseconds), int(sequence)


def _valid_id(value):
    if not isinstance(value, str):
        return False
    try:
        _id_key(value)
    except (TypeError, ValueError):
        return False
    return True


class _RedisStream:
    """Atomic Redis EVAL semantics, including PELs independent of payloads."""

    def __init__(self, entries, groups):
        self.entries = list(entries)
        self.groups = groups
        self.trim_calls = []
        self.eval_calls = 0
        self.pending_error = None
        self.operation_log = []
        self.on_eval_start = None

    async def xadd(self, stream, fields):
        assert stream == STREAM_KEY
        latest = max((_id_key(msg_id)[0] for msg_id, _ in self.entries), default=0)
        msg_id = f"{latest + 1}-0"
        self.entries.append((msg_id, fields))
        return msg_id

    async def eval(self, script, numkeys, *args):
        assert script == ACKNOWLEDGED_HISTORY_TRIM_LUA
        assert (numkeys, *args) == (
            1,
            STREAM_KEY,
            EVENT_STREAM_MAXLEN,
            EVENT_STREAM_MAX_GROUPS,
        )
        self.eval_calls += 1
        self.operation_log.append("eval-start")
        if self.on_eval_start is not None:
            self.on_eval_start()
        try:
            # No await occurs between inspection and trim: like Redis Lua, this
            # entire operation is atomic with respect to other client commands.
            return self._atomic_trim()
        finally:
            self.operation_log.append("eval-end")

    async def xgroup_create(self, stream, group, *, id, mkstream=False):
        assert stream == STREAM_KEY and not mkstream
        self.operation_log.append(f"group-create:{group}")
        self.groups[group] = {"last_delivered": id, "pending": []}

    def _atomic_trim(self):
        if len(self.entries) <= EVENT_STREAM_MAXLEN:
            return 0
        if not self.groups or len(self.groups) > EVENT_STREAM_MAX_GROUPS:
            return 0
        if self.pending_error is not None:
            raise self.pending_error

        trim_id = None
        for state in self.groups.values():
            delivered = state["last_delivered"]
            pending = state["pending"]
            if not _valid_id(delivered) or any(not _valid_id(item) for item in pending):
                return 0
            cursor = delivered
            if pending:
                cursor = min(cursor, min(pending, key=_id_key), key=_id_key)
            trim_id = cursor if trim_id is None else min(trim_id, cursor, key=_id_key)

        if trim_id is None or _id_key(trim_id) == (0, 0):
            return 0
        self.trim_calls.append(trim_id)
        retained = [
            (msg_id, fields)
            for msg_id, fields in self.entries
            if _id_key(msg_id) >= _id_key(trim_id)
        ]
        removed = len(self.entries) - len(retained)
        self.entries = retained
        # Redis trimming does not remove IDs from any group's PEL.
        return removed


def _entries(count=EVENT_STREAM_MAXLEN):
    return [(f"{index}-0", {"data": json.dumps({"old": index})}) for index in range(1, count + 1)]


def _group(last_delivered="2000-0", pending=()):
    return {CONSUMER_GROUP: {"last_delivered": last_delivered, "pending": list(pending)}}


def _ids(redis):
    return {msg_id for msg_id, _fields in redis.entries}


@pytest.mark.asyncio
async def test_publication_never_maxlen_trims_unacknowledged_or_poison_work():
    # Entry 1-0 remains in the PEL although its malformed payload is poison.
    entries = _entries()
    entries[0] = ("1-0", {"data": "not-json"})
    redis = _RedisStream(entries, _group(pending=["1-0"]))
    bus = EventBus()
    bus._redis = redis

    await publish_stage_event(
        bus,
        trace_id="new-scan-work",
        event_type=EventType.CANDIDATE_FOUND,
        stage=PipelineStage.RESEARCH.value,
        symbol="TEST",
        market="us_equity",
        payload={},
    )

    assert "1-0" in redis.groups[CONSUMER_GROUP]["pending"]
    assert "1-0" in _ids(redis)
    assert f"{EVENT_STREAM_MAXLEN + 1}-0" in _ids(redis)
    assert redis.trim_calls == ["1-0"]
    assert redis.eval_calls == 1


@pytest.mark.asyncio
async def test_trim_stops_at_oldest_pending_hole_and_keeps_all_later_work():
    redis = _RedisStream(
        _entries(EVENT_STREAM_MAXLEN + 1),
        _group(last_delivered="1900-0", pending=["1500-0", "1700-0"]),
    )
    bus = EventBus()
    bus._redis = redis

    removed = await bus._trim_acknowledged_history()

    assert removed == 1499
    assert min(_ids(redis), key=_id_key) == "1500-0"
    assert {"1500-0", "1700-0", "2000-0"} <= _ids(redis)


@pytest.mark.asyncio
async def test_no_pending_trims_only_contiguous_delivered_history():
    redis = _RedisStream(_entries(EVENT_STREAM_MAXLEN + 1), _group(last_delivered="1800-0"))
    bus = EventBus()
    bus._redis = redis

    removed = await bus._trim_acknowledged_history()

    assert removed == 1799
    # The cursor and every possibly undelivered successor are retained.
    assert min(_ids(redis), key=_id_key) == "1800-0"
    assert len(redis.entries) == 202


@pytest.mark.asyncio
async def test_every_consumer_group_bounds_the_trim_cursor():
    groups = _group(last_delivered="2000-0")
    groups["archive-workers"] = {"last_delivered": "1200-0", "pending": ["1300-0"]}
    redis = _RedisStream(_entries(EVENT_STREAM_MAXLEN + 1), groups)
    bus = EventBus()
    bus._redis = redis

    await bus._trim_acknowledged_history()

    assert redis.trim_calls == ["1200-0"]
    assert min(_ids(redis), key=_id_key) == "1200-0"


@pytest.mark.asyncio
@pytest.mark.parametrize("groups", [{}, _group(last_delivered="0-0")])
async def test_empty_or_never_delivered_groups_disable_trimming(groups):
    redis = _RedisStream(_entries(EVENT_STREAM_MAXLEN + 1), groups)
    bus = EventBus()
    bus._redis = redis

    assert await bus._trim_acknowledged_history() == 0
    assert redis.trim_calls == []
    assert len(redis.entries) == EVENT_STREAM_MAXLEN + 1


@pytest.mark.asyncio
async def test_malformed_pending_metadata_fails_safe_without_trimming():
    redis = _RedisStream(_entries(EVENT_STREAM_MAXLEN + 1), _group(pending=["not-a-stream-id"]))
    bus = EventBus()
    bus._redis = redis

    assert await bus._trim_acknowledged_history() == 0
    assert redis.trim_calls == []
    assert len(redis.entries) == EVENT_STREAM_MAXLEN + 1


@pytest.mark.asyncio
async def test_trim_inspection_failure_does_not_undo_durable_publication():
    redis = _RedisStream(_entries(), _group(pending=["1-0"]))
    redis.pending_error = TimeoutError("atomic trim unavailable")
    bus = EventBus()
    bus._redis = redis

    msg_id = await bus.publish(
        TradeEvent(
            trace_id="durable-despite-trim-outage",
            event_type=EventType.CANDIDATE_FOUND,
            stage=PipelineStage.RESEARCH,
            symbol="AAPL",
            market=MarketType.US_EQUITY,
        )
    )

    assert msg_id == f"{EVENT_STREAM_MAXLEN + 1}-0"
    assert msg_id in _ids(redis)
    assert "1-0" in _ids(redis)
    assert redis.trim_calls == []
    assert redis.eval_calls == 1


@pytest.mark.asyncio
async def test_unexpected_group_fanout_skips_bounded_trim_work():
    groups = {
        f"group-{index}": {"last_delivered": "2000-0", "pending": []}
        for index in range(EVENT_STREAM_MAX_GROUPS + 1)
    }
    redis = _RedisStream(_entries(EVENT_STREAM_MAXLEN + 1), groups)
    bus = EventBus()
    bus._redis = redis

    assert await bus._trim_acknowledged_history() == 0
    assert redis.trim_calls == []


@pytest.mark.asyncio
async def test_group_creation_cannot_interleave_atomic_snapshot_and_trim():
    redis = _RedisStream(_entries(EVENT_STREAM_MAXLEN + 1), _group(last_delivered="1800-0"))
    bus = EventBus()
    bus._redis = redis
    group_task = None

    def create_group_when_eval_starts():
        nonlocal group_task
        group_task = asyncio.create_task(redis.xgroup_create(STREAM_KEY, "late-group", id="0-0"))

    redis.on_eval_start = create_group_when_eval_starts
    removed = await bus._trim_acknowledged_history()
    await group_task

    # The new command is queued before or after the whole EVAL, never between
    # XINFO/XPENDING and XTRIM. Here it linearizes after a non-empty trim.
    assert removed == 1799
    assert redis.operation_log == ["eval-start", "eval-end", "group-create:late-group"]


@pytest_asyncio.fixture
async def real_redis(monkeypatch):
    executable = shutil.which("redis-server")
    if executable is None:
        pytest.skip("redis-server is not installed")
    with tempfile.TemporaryDirectory(prefix="trade-redis-") as directory:
        socket_path = f"{directory}/redis.sock"
        process = await asyncio.create_subprocess_exec(
            executable,
            "--port",
            "0",
            "--unixsocket",
            socket_path,
            "--unixsocketperm",
            "700",
            "--dir",
            directory,
            "--save",
            "",
            "--appendonly",
            "no",
            "--loglevel",
            "warning",
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        client = redis_client.Redis(
            unix_socket_path=socket_path,
            decode_responses=True,
            protocol=2,
            socket_timeout=2,
            socket_connect_timeout=1,
        )
        # Production watchdogs create independent synchronous connections. Point
        # them only at this isolated socket, never at the configured environment.
        monkeypatch.setattr(
            "src.bus.events.settings.redis_url",
            f"unix://{socket_path}",
        )
        try:
            for _attempt in range(100):
                if process.returncode is not None:
                    raise RuntimeError("isolated redis-server exited during startup")
                try:
                    await client.ping()
                    break
                except (redis_client.ConnectionError, redis_client.TimeoutError, OSError):
                    await asyncio.sleep(0.02)
            else:
                raise RuntimeError("isolated redis-server did not become ready")
            yield client
        finally:
            await client.aclose()
            if process.returncode is None:
                process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=3)
            except TimeoutError:
                process.kill()
                await process.wait()


@pytest.mark.asyncio
async def test_atomic_lua_against_real_resp2_redis(real_redis):
    """Exercise actual RESP2 XINFO/XPENDING shapes on an isolated server."""
    bus = EventBus()
    bus._redis = real_redis

    async def append(first, last):
        pipeline = real_redis.pipeline(transaction=False)
        for index in range(first, last + 1):
            pipeline.xadd(
                STREAM_KEY,
                {"data": json.dumps({"index": index})},
                id=f"{index}-0",
            )
        await pipeline.execute()

    async def read_new(count):
        messages = await real_redis.xreadgroup(
            CONSUMER_GROUP,
            "worker-real",
            {STREAM_KEY: ">"},
            count=count,
            block=1,
        )
        return [msg_id for _stream, entries in messages for msg_id, _fields in entries]

    await append(1, EVENT_STREAM_MAXLEN + 1)

    # No groups: retain everything.
    assert await bus._trim_acknowledged_history() == 0
    assert await real_redis.xlen(STREAM_KEY) == EVENT_STREAM_MAXLEN + 1
    await real_redis.xgroup_create(STREAM_KEY, CONSUMER_GROUP, id="0-0")

    delivered = await read_new(1800)
    assert delivered == [f"{index}-0" for index in range(1, 1801)]
    await real_redis.xack(STREAM_KEY, CONSUMER_GROUP, *delivered)

    # RESP2 XINFO flat maps: trim only the acknowledged prefix, retaining the
    # last-delivered cursor and all 201 potentially undelivered successors.
    assert await bus._trim_acknowledged_history() == 1799
    assert await real_redis.xlen(STREAM_KEY) == 202
    assert (await real_redis.xrange(STREAM_KEY, count=1))[0][0] == "1800-0"

    # Advance the acknowledged cursor, then exceed the soft threshold again.
    # Without the late group, 1800-0 through 1899-0 would now be trimmable.
    delivered = await read_new(100)
    assert delivered == [f"{index}-0" for index in range(1801, 1901)]
    await real_redis.xack(STREAM_KEY, CONSUMER_GROUP, *delivered)
    await append(2002, 3901)
    assert await real_redis.xlen(STREAM_KEY) == 2102

    # A group created at id=0 before EVAL is included atomically and pins all
    # retained history. It cannot appear between inspection and XTRIM.
    await real_redis.xgroup_create(STREAM_KEY, "late-group", id="0-0")
    assert await bus._trim_acknowledged_history() == 0
    assert await real_redis.xlen(STREAM_KEY) == 2102
    await real_redis.xgroup_destroy(STREAM_KEY, "late-group")

    # Create a pending hole at 1950-0 while the stream remains above the soft
    # threshold. The atomic trim must stop at that hole, not at last-delivered.
    delivered = await read_new(100)
    assert delivered == [f"{index}-0" for index in range(1901, 2001)]
    await real_redis.xack(
        STREAM_KEY,
        CONSUMER_GROUP,
        *(msg_id for msg_id in delivered if msg_id != "1950-0"),
    )
    assert await real_redis.xlen(STREAM_KEY) > EVENT_STREAM_MAXLEN
    assert await bus._trim_acknowledged_history() == 150
    assert (await real_redis.xrange(STREAM_KEY, count=1))[0][0] == "1950-0"
    await real_redis.xack(STREAM_KEY, CONSUMER_GROUP, "1950-0")

    # Nine otherwise-trimmable groups exceed the bounded topology. Exceed the
    # threshold again so the test cannot pass merely because XLEN is too small.
    await append(3902, 4001)
    for index in range(EVENT_STREAM_MAX_GROUPS):
        await real_redis.xgroup_create(STREAM_KEY, f"extra-{index}", id="2000-0")
    retained = await real_redis.xlen(STREAM_KEY)
    assert retained > EVENT_STREAM_MAXLEN
    assert await bus._trim_acknowledged_history() == 0
    assert await real_redis.xlen(STREAM_KEY) == retained
    assert (await real_redis.xrange(STREAM_KEY, count=1))[0][0] == "1950-0"


@pytest.mark.asyncio
async def test_time_sleep_past_ttl_does_not_allow_external_consumer_overlap(
    real_redis, monkeypatch
):
    monkeypatch.setattr("src.bus.events.CONSUMER_LEASE_TTL_MS", 180)
    monkeypatch.setattr("src.bus.events.CONSUMER_LEASE_RENEW_SECONDS", 0.03)
    monkeypatch.setattr("src.bus.events.CONSUMER_LEASE_RETRY_SECONDS", 0.01)
    monkeypatch.setattr("src.bus.events.CONSUMER_CANCEL_GRACE_SECONDS", 0.1)
    bus = EventBus()
    bus._redis = real_redis
    await real_redis.xgroup_create(STREAM_KEY, CONSUMER_GROUP, id="0-0", mkstream=True)
    event = TradeEvent(
        trace_id="sync-blocked-live-owner",
        event_type=EventType.RISK_APPROVED,
        stage=PipelineStage.COMMITTEE,
        symbol="AAPL",
        market=MarketType.US_EQUITY,
    )
    await real_redis.xadd(STREAM_KEY, {"data": event.model_dump_json()})
    socket_path = real_redis.connection_pool.connection_kwargs["path"]
    second_entered = threading.Event()
    second_ready = threading.Event()
    second_references = {}
    second_errors = []
    first_started = asyncio.Event()
    first_calls = 0

    def run_external_contender():
        async def contend():
            client = redis_client.Redis(
                unix_socket_path=socket_path,
                decode_responses=True,
                protocol=2,
                socket_timeout=2,
                socket_connect_timeout=1,
            )
            contender_bus = EventBus()
            contender_bus._redis = client

            async def contender_handler(_event):
                second_entered.set()

            task = asyncio.create_task(
                contender_bus.consume("worker-1", contender_handler, block_ms=10)
            )
            second_references["loop"] = asyncio.get_running_loop()
            second_references["task"] = task
            second_ready.set()
            try:
                await task
            except asyncio.CancelledError:
                pass
            finally:
                task.cancel()
                await asyncio.wait({task}, timeout=0.5)
                await client.aclose()

        try:
            asyncio.run(contend())
        except Exception as exc:  # noqa: BLE001 - surface thread failures
            second_errors.append(exc)

    contender_thread = threading.Thread(target=run_external_contender, daemon=True)

    async def first_handler(_event):
        nonlocal first_calls
        first_calls += 1
        contender_thread.start()
        # Let the independent contender start attempting SET NX before blocking
        # this event loop for substantially longer than the original lease TTL.
        assert second_ready.wait(timeout=1)
        first_started.set()
        time.sleep(0.45)  # noqa: ASYNC251 - deliberately block the event loop

    first = asyncio.create_task(bus.consume("worker-1", first_handler, block_ms=10))
    try:
        await asyncio.wait_for(first_started.wait(), timeout=2)
        for _attempt in range(100):
            groups = await real_redis.xinfo_groups(STREAM_KEY)
            if groups[0]["pending"] == 0:
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("synchronous handler's event was not acknowledged")
        assert first_calls == 1
        assert not second_entered.is_set()
    finally:
        first.cancel()
        await asyncio.wait({first}, timeout=1)
        loop = second_references.get("loop")
        task = second_references.get("task")
        if loop is not None and task is not None:
            loop.call_soon_threadsafe(task.cancel)
        if contender_thread.ident is not None:
            await asyncio.to_thread(contender_thread.join, 2)

    assert not contender_thread.is_alive()
    assert second_errors == []
    assert not second_entered.is_set()


@pytest.mark.asyncio
async def test_real_redis_consumer_lease_expiry_token_and_release(real_redis):
    bus = EventBus()
    bus._redis = real_redis
    key = bus._consumer_lease_key("worker-expiry")

    assert await bus._acquire_consumer_lease(key, "crashed-owner", 60)
    assert not await bus._acquire_consumer_lease(key, "successor", 1_000)
    assert not await bus._renew_consumer_lease(key, "wrong-token", 60)
    assert not await bus._release_consumer_lease(key, "wrong-token")
    assert await real_redis.get(key) == "crashed-owner"
    assert await bus._renew_consumer_lease(key, "crashed-owner", 60)

    # No release models a crashed owner. Redis expiry makes the stable identity
    # available without changing the consumer name or discarding its PEL.
    await asyncio.sleep(0.12)
    assert await real_redis.get(key) is None
    assert await bus._acquire_consumer_lease(key, "successor", 1_000)
    assert not await bus._renew_consumer_lease(key, "crashed-owner", 1_000)
    assert not await bus._release_consumer_lease(key, "crashed-owner")
    assert await real_redis.get(key) == "successor"
    assert await bus._release_consumer_lease(key, "successor")
    assert await real_redis.get(key) is None


@pytest.mark.asyncio
async def test_real_redis_renewal_loss_fails_loop_and_preserves_successor(real_redis, monkeypatch):
    monkeypatch.setattr("src.bus.events.CONSUMER_LEASE_TTL_MS", 500)
    monkeypatch.setattr("src.bus.events.CONSUMER_LEASE_RENEW_SECONDS", 0.02)
    bus = EventBus()
    bus._redis = real_redis
    await real_redis.xgroup_create(STREAM_KEY, CONSUMER_GROUP, id="0-0", mkstream=True)
    key = bus._consumer_lease_key("worker-1")
    handled = []

    async def handler(event):
        handled.append(event)

    task = asyncio.create_task(bus.consume("worker-1", handler, block_ms=10))
    try:
        for _attempt in range(100):
            token = await real_redis.get(key)
            if token is not None:
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("consume loop did not acquire its lease")

        # A replacement value makes the next token-checked PEXPIRE return zero.
        await real_redis.set(key, "successor")
        with pytest.raises(ConsumerLeaseLost):
            await asyncio.wait_for(task, timeout=1)
        assert handled == []
        # Finally/release used the old token and therefore cannot delete the successor.
        assert await real_redis.get(key) == "successor"
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_real_redis_same_name_loops_serialize_and_recover_pending(real_redis, monkeypatch):
    monkeypatch.setattr("src.bus.events.CONSUMER_LEASE_TTL_MS", 300)
    monkeypatch.setattr("src.bus.events.CONSUMER_LEASE_RENEW_SECONDS", 0.05)
    monkeypatch.setattr("src.bus.events.CONSUMER_LEASE_RETRY_SECONDS", 0.01)
    first_bus = EventBus()
    second_bus = EventBus()
    first_bus._redis = real_redis
    second_bus._redis = real_redis
    await real_redis.xgroup_create(STREAM_KEY, CONSUMER_GROUP, id="0-0", mkstream=True)
    event = TradeEvent(
        trace_id="real-lease-recovery",
        event_type=EventType.RISK_APPROVED,
        stage=PipelineStage.COMMITTEE,
        symbol="AAPL",
        market=MarketType.US_EQUITY,
    )
    msg_id = await real_redis.xadd(STREAM_KEY, {"data": event.model_dump_json()})
    first_started = asyncio.Event()
    second_handled = asyncio.Event()
    calls = 0
    active = 0
    max_active = 0

    async def handler(_event):
        nonlocal calls, active, max_active
        calls += 1
        active += 1
        max_active = max(max_active, active)
        try:
            if calls == 1:
                first_started.set()
                await asyncio.Event().wait()
            else:
                second_handled.set()
        finally:
            active -= 1

    first = asyncio.create_task(first_bus.consume("worker-1", handler, block_ms=10))
    second = None
    try:
        await asyncio.wait_for(first_started.wait(), timeout=1)
        second = asyncio.create_task(second_bus.consume("worker-1", handler, block_ms=10))
        # Exceed the original TTL: successful periodic renewals still exclude the
        # contender throughout the first handler, not merely until initial expiry.
        await asyncio.sleep(0.4)
        assert calls == 1
        assert max_active == 1
        pending = await real_redis.xpending_range(
            STREAM_KEY, CONSUMER_GROUP, min="-", max="+", count=10
        )
        assert [entry["message_id"] for entry in pending] == [msg_id]

        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
        await asyncio.wait_for(second_handled.wait(), timeout=1)
        for _attempt in range(100):
            groups = await real_redis.xinfo_groups(STREAM_KEY)
            if groups[0]["pending"] == 0:
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("recovered pending event was not acknowledged")
        assert calls == 2
        assert max_active == 1
    finally:
        first.cancel()
        tasks = [first]
        if second is not None:
            second.cancel()
            tasks.append(second)
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["close", "cancel"])
async def test_real_redis_post_acquire_failure_releases_before_watchdog_handoff(
    real_redis,
    outcome,
):
    bus = EventBus()
    bus._redis = real_redis
    consumer_name = f"worker-acquire-{outcome}"
    lease_key = bus._consumer_lease_key(consumer_name)
    set_returned = asyncio.Event()
    original_set = real_redis.set
    original_watchdog_factory = bus._lease_watchdog_factory
    watchdog_calls = []

    async def paused_after_successful_set(*args, **kwargs):
        result = await original_set(*args, **kwargs)
        key = args[0] if args else kwargs.get("key")
        if result and key == lease_key and not set_returned.is_set():
            # The server has applied SET NX PX, but _acquire_consumer_lease has
            # not resumed or reached its watchdog handoff. Win that exact race
            # inside the instrumented call rather than depending on task ordering.
            if outcome == "close":
                await bus.close()
            else:
                asyncio.current_task().cancel()
            set_returned.set()
        return result

    def tracked_watchdog_factory(*args, **kwargs):
        watchdog_calls.append((args, kwargs))
        return original_watchdog_factory(*args, **kwargs)

    real_redis.set = paused_after_successful_set
    bus._lease_watchdog_factory = tracked_watchdog_factory
    consumer = asyncio.create_task(bus.consume(consumer_name, AsyncMock(), block_ms=10))
    try:
        if outcome == "close":
            with pytest.raises(EventBusClosed, match="closed"):
                await asyncio.wait_for(consumer, timeout=2)
        else:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(consumer, timeout=2)

        assert set_returned.is_set()
        assert watchdog_calls == []
        # Cleanup has completed before consume exits. A successor can acquire
        # immediately instead of waiting for the original 30-second TTL.
        assert await real_redis.set(lease_key, "successor", nx=True, px=1_000)
        await asyncio.sleep(0.05)
        assert await real_redis.get(lease_key) == "successor"
    finally:
        real_redis.set = original_set
        consumer.cancel()
        await asyncio.gather(consumer, return_exceptions=True)
        await real_redis.delete(lease_key)


@pytest.mark.asyncio
async def test_real_redis_close_during_handler_blocks_ack_reads_and_allows_recovery(
    real_redis,
):
    bus = EventBus()
    bus._redis = real_redis
    await real_redis.xgroup_create(STREAM_KEY, CONSUMER_GROUP, id="0-0", mkstream=True)
    event = TradeEvent(
        trace_id="close-during-handler",
        event_type=EventType.RISK_APPROVED,
        stage=PipelineStage.COMMITTEE,
        symbol="AAPL",
        market=MarketType.US_EQUITY,
    )
    msg_id = await real_redis.xadd(STREAM_KEY, {"data": event.model_dump_json()})
    read_calls = 0
    original_xreadgroup = real_redis.xreadgroup

    async def tracked_xreadgroup(*args, **kwargs):
        nonlocal read_calls
        read_calls += 1
        return await original_xreadgroup(*args, **kwargs)

    real_redis.xreadgroup = tracked_xreadgroup
    handler_started = asyncio.Event()
    finish_handler = asyncio.Event()

    async def blocked_handler(_event):
        handler_started.set()
        await finish_handler.wait()

    consumer = asyncio.create_task(bus.consume("worker-1", blocked_handler, block_ms=10))
    restart = None
    try:
        await asyncio.wait_for(handler_started.wait(), timeout=1)
        await bus.close()
        assert bus._closed
        assert bus._redis is None
        reads_at_close = read_calls

        # The old handler returns only after close. Its next lifecycle gate must
        # fail before atomic ACK, and its consumer must not issue another read.
        finish_handler.set()
        with pytest.raises(EventBusClosed, match="closed"):
            await asyncio.wait_for(consumer, timeout=2)
        await asyncio.sleep(0.05)
        assert consumer.done()
        assert read_calls == reads_at_close
        pending = await real_redis.xpending_range(
            STREAM_KEY, CONSUMER_GROUP, min="-", max="+", count=10
        )
        assert [entry["message_id"] for entry in pending] == [msg_id]

        # Closing detaches only the old bus, not the stable consumer identity.
        # A fresh incarnation recovers and acknowledges the retained pending ID.
        recovered = asyncio.Event()
        restart_bus = EventBus()
        restart_bus._redis = real_redis

        async def recover_handler(_event):
            recovered.set()

        restart = asyncio.create_task(restart_bus.consume("worker-1", recover_handler, block_ms=10))
        await asyncio.wait_for(recovered.wait(), timeout=1)
        for _attempt in range(100):
            groups = await real_redis.xinfo_groups(STREAM_KEY)
            if groups[0]["pending"] == 0:
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("closed consumer's pending event was not recovered")
    finally:
        finish_handler.set()
        consumer.cancel()
        tasks = [consumer]
        if restart is not None:
            restart.cancel()
            tasks.append(restart)
        await asyncio.gather(*tasks, return_exceptions=True)
        real_redis.xreadgroup = original_xreadgroup


@pytest.mark.asyncio
async def test_live_redis_stop_awaits_consumer_and_prevents_reconnect(real_redis):
    bus = EventBus()
    bus._redis = real_redis
    await real_redis.xgroup_create(STREAM_KEY, CONSUMER_GROUP, id="0-0", mkstream=True)
    orchestrator = Orchestrator.__new__(Orchestrator)
    orchestrator.bus = bus
    orchestrator.registry = SimpleNamespace(close_all=AsyncMock())
    orchestrator._running = True
    orchestrator._scan_task = None
    orchestrator._monitor_task = None
    orchestrator._start_task = None
    orchestrator._stop_lock = asyncio.Lock()
    orchestrator._stop_requested = False
    orchestrator._stopped = False
    connect_calls = 0
    close_saw_consumer_done = []
    original_connect = bus.connect
    original_close = bus.close

    async def tracked_connect():
        nonlocal connect_calls
        connect_calls += 1
        return await original_connect()

    async def tracked_close():
        close_saw_consumer_done.append(orchestrator._consumer_task.done())
        return await original_close()

    bus.connect = tracked_connect
    bus.close = tracked_close

    async def handler(_event):
        raise AssertionError("no event was published")

    consumer = asyncio.create_task(bus.consume("worker-1", handler, block_ms=20))
    orchestrator._consumer_task = consumer
    key = bus._consumer_lease_key("worker-1")
    try:
        for _attempt in range(100):
            if await real_redis.get(key) is not None:
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("consumer did not acquire its lease")

        await asyncio.wait_for(orchestrator.stop(), timeout=2)
        assert consumer.done()
        assert close_saw_consumer_done == [True]
        assert connect_calls == 0
        await asyncio.sleep(0.1)
        assert connect_calls == 0
        orchestrator.registry.close_all.assert_awaited_once()
    finally:
        consumer.cancel()
        await asyncio.gather(consumer, return_exceptions=True)
