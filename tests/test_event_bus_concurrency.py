import asyncio
import json
import shutil
import subprocess
import tempfile
from collections import OrderedDict, defaultdict

import pytest
import pytest_asyncio
import redis.asyncio as redis_client

from src.bus.events import (
    ACK_CONSUMER_EVENT_LUA,
    ACKNOWLEDGED_HISTORY_TRIM_LUA,
    CONSUMER_GROUP,
    EVENT_STREAM_MAX_GROUPS,
    EVENT_STREAM_MAXLEN,
    LATENCY_SNAPSHOT_KEY,
    LATENCY_SNAPSHOT_TTL_SECONDS,
    RELEASE_CONSUMER_LEASE_LUA,
    RENEW_CONSUMER_LEASE_LUA,
    STREAM_KEY,
    ConsumerLeaseLost,
    EventBus,
    EventBusClosed,
)
from src.config import settings
from src.models.schemas import EventType, MarketType, PipelineStage, TradeEvent


def _id_key(msg_id):
    milliseconds, sequence = msg_id.split("-")
    return int(milliseconds), int(sequence)


def _event(trace_id, sequence=0, symbol="AAPL"):
    return TradeEvent(
        trace_id=trace_id,
        event_type=EventType.RISK_APPROVED,
        stage=PipelineStage.COMMITTEE,
        symbol=symbol,
        market=MarketType.US_EQUITY,
        payload={"sequence": sequence},
    )


async def _until(predicate, timeout=2):
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.005)


class _FakeRedis:
    """Stateful stream/group/PEL/lease semantics with real asyncio interleaving."""

    def __init__(self):
        self.entries = {STREAM_KEY: []}
        self.groups = {
            STREAM_KEY: {
                CONSUMER_GROUP: {"last_delivered": "0-0", "pel": {}},
            }
        }
        self.leases = {}
        self.next_ms = 1
        self.read_calls = []
        self.ack_log = []
        self.trim_calls = []
        self.trim_eval_calls = 0
        self.trim_failures = 0
        self.trim_started = None
        self.trim_release = None
        self.before_ack = None

    async def xgroup_create(self, stream, group, *, id="0", mkstream=False):
        stream_groups = self.groups.setdefault(stream, {})
        self.entries.setdefault(stream, [])
        if group in stream_groups:
            raise redis_client.ResponseError("BUSYGROUP consumer group already exists")
        stream_groups[group] = {"last_delivered": "0-0", "pel": {}}

    async def xadd(self, stream, fields):
        entries = self.entries.setdefault(stream, [])
        msg_id = f"{self.next_ms}-0"
        self.next_ms += 1
        entries.append((msg_id, dict(fields)))
        self.groups.setdefault(stream, {})
        return msg_id

    async def set(self, key, value, *, nx=False, px=None):
        assert nx and px > 0
        if key in self.leases:
            return None
        self.leases[key] = value
        return True

    async def xreadgroup(self, group, consumer, streams, *, count, block):
        stream, cursor = next(iter(streams.items()))
        state = self.groups[stream][group]
        self.read_calls.append(
            {"stream": stream, "group": group, "cursor": cursor, "count": count}
        )
        if cursor == ">":
            selected = [
                (msg_id, fields)
                for msg_id, fields in self.entries[stream]
                if _id_key(msg_id) > _id_key(state["last_delivered"])
            ][:count]
            if selected:
                state["last_delivered"] = selected[-1][0]
                for msg_id, fields in selected:
                    state["pel"][msg_id] = fields
                return [(stream, selected)]
            # Return bounded empty reads like Redis BLPOP-style timeouts. Tests
            # cancel the consumer; no fake coroutine is left waiting forever.
            await asyncio.sleep(min(max(block, 1), 20) / 1000)
            return []

        pending_cursor = (0, 0) if cursor == "0" else _id_key(cursor)
        pending = [
            (msg_id, fields)
            for msg_id, fields in sorted(state["pel"].items(), key=lambda item: _id_key(item[0]))
            if _id_key(msg_id) > pending_cursor
        ][:count]
        return [(stream, pending)] if pending else []

    async def eval(self, script, numkeys, *args):
        if script == ACK_CONSUMER_EVENT_LUA:
            assert numkeys == 2
            lease_key, stream, token, group, msg_id = args
            if self.before_ack is not None:
                self.before_ack()
            if self.leases.get(lease_key) != token:
                return -1
            removed = int(self.groups[stream][group]["pel"].pop(msg_id, None) is not None)
            self.ack_log.append((stream, group, msg_id))
            return removed
        if script == RENEW_CONSUMER_LEASE_LUA:
            lease_key, token, _ttl = args
            return int(self.leases.get(lease_key) == token)
        if script == RELEASE_CONSUMER_LEASE_LUA:
            lease_key, token = args
            if self.leases.get(lease_key) != token:
                return 0
            del self.leases[lease_key]
            return 1
        assert script == ACKNOWLEDGED_HISTORY_TRIM_LUA
        assert numkeys == 1
        stream, max_length, max_groups = args
        assert (max_length, max_groups) == (EVENT_STREAM_MAXLEN, EVENT_STREAM_MAX_GROUPS)
        self.trim_eval_calls += 1
        if self.trim_started is not None:
            self.trim_started.set()
        if self.trim_release is not None:
            await self.trim_release.wait()
        if self.trim_failures:
            self.trim_failures -= 1
            raise TimeoutError("trim unavailable")
        return self._atomic_trim(stream, max_length, max_groups)

    def _atomic_trim(self, stream, max_length, max_groups):
        entries = self.entries[stream]
        groups = self.groups.get(stream, {})
        if len(entries) <= max_length or not groups or len(groups) > max_groups:
            return 0
        cursors = []
        for state in groups.values():
            cursor = state["last_delivered"]
            if state["pel"]:
                cursor = min(
                    (cursor, *state["pel"]),
                    key=_id_key,
                )
            cursors.append(cursor)
        trim_id = min(cursors, key=_id_key)
        if _id_key(trim_id) == (0, 0):
            return 0
        retained = [item for item in entries if _id_key(item[0]) >= _id_key(trim_id)]
        removed = len(entries) - len(retained)
        self.entries[stream] = retained
        self.trim_calls.append(trim_id)
        return removed

    def pending_ids(self, group=CONSUMER_GROUP, stream=STREAM_KEY):
        return set(self.groups[stream][group]["pel"])

    async def aclose(self):
        return None


class _FakeWatchdog:
    def __init__(self, redis, key, token, consumer_name, on_lost):
        self.redis = redis
        self.key = key
        self.token = token
        self.consumer_name = consumer_name
        self.on_lost = on_lost
        self.error = None
        self.release_task = None

    def start(self):
        return None

    def lose(self, error):
        self.error = error
        self.on_lost(error)

    def request_release(self):
        if self.release_task is None:
            self.release_task = asyncio.create_task(
                self.redis.eval(RELEASE_CONSUMER_LEASE_LUA, 1, self.key, self.token)
            )

    async def finish(self):
        self.request_release()
        await asyncio.gather(self.release_task, return_exceptions=True)


def _bus(redis):
    watchdogs = []

    def factory(key, token, consumer_name, _ttl_ms, on_lost):
        watchdog = _FakeWatchdog(redis, key, token, consumer_name, on_lost)
        watchdogs.append(watchdog)
        return watchdog

    bus = EventBus(lease_watchdog_factory=factory)
    bus._redis = redis
    return bus, watchdogs


async def _seed(redis, *events):
    msg_ids = []
    for event in events:
        msg_ids.append(await redis.xadd(STREAM_KEY, {"data": event.model_dump_json()}))
    return msg_ids


async def _cancel(*tasks):
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


def _capture_retry_after(monkeypatch):
    retry_states = []

    class _TrackedRetryAfter(OrderedDict):
        def __init__(self):
            super().__init__()
            self.high_watermark = 0

        def __setitem__(self, key, value):
            super().__setitem__(key, value)
            self.high_watermark = max(self.high_watermark, len(self))

    def factory():
        state = _TrackedRetryAfter()
        retry_states.append(state)
        return state

    monkeypatch.setattr("src.bus.events.OrderedDict", factory)
    return retry_states


@pytest.mark.asyncio
async def test_unrelated_traces_overlap_while_same_trace_waits():
    redis = _FakeRedis()
    bus, _watchdogs = _bus(redis)
    msg_ids = await _seed(redis, _event("a", 1), _event("a", 2), _event("b", 1))
    release_a = asyncio.Event()
    a_started = asyncio.Event()
    b_started = asyncio.Event()
    starts = []
    active = 0
    max_active = 0

    async def handler(event):
        nonlocal active, max_active
        sequence = event.payload["sequence"]
        starts.append((event.trace_id, sequence))
        active += 1
        max_active = max(max_active, active)
        try:
            if event.trace_id == "a" and sequence == 1:
                a_started.set()
                await release_a.wait()
            elif event.trace_id == "b":
                b_started.set()
        finally:
            active -= 1

    consumer = asyncio.create_task(
        bus.consume("worker", handler, count=10, block_ms=1, max_concurrency=2)
    )
    try:
        await asyncio.wait_for(a_started.wait(), timeout=1)
        await asyncio.wait_for(b_started.wait(), timeout=1)
        await _until(lambda: (STREAM_KEY, CONSUMER_GROUP, msg_ids[2]) in redis.ack_log)
        assert max_active == 2
        assert starts[:2] == [("a", 1), ("b", 1)]
        assert ("a", 2) not in starts
        assert redis.pending_ids() == {msg_ids[0], msg_ids[1]}

        release_a.set()
        await _until(lambda: len(redis.ack_log) == 3)
        assert starts.index(("a", 1)) < starts.index(("a", 2))
        assert not redis.pending_ids()
    finally:
        release_a.set()
        await _cancel(consumer)
        await bus.close()


@pytest.mark.asyncio
async def test_same_trace_handlers_are_serialized_in_stream_order():
    redis = _FakeRedis()
    bus, _watchdogs = _bus(redis)
    await _seed(redis, *(_event("ordered", sequence) for sequence in range(5)))
    starts = []
    active = 0
    max_active = 0

    async def handler(event):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        starts.append(event.payload["sequence"])
        try:
            await asyncio.sleep(0.005)
        finally:
            active -= 1

    consumer = asyncio.create_task(
        bus.consume("worker", handler, count=10, block_ms=1, max_concurrency=4)
    )
    try:
        await _until(lambda: len(redis.ack_log) == 5)
        assert starts == list(range(5))
        assert max_active == 1
    finally:
        await _cancel(consumer)
        await bus.close()


@pytest.mark.asyncio
async def test_failure_redelivery_preserves_trace_order_and_other_trace_progress():
    redis = _FakeRedis()
    bus, _watchdogs = _bus(redis)
    msg_ids = await _seed(redis, _event("a", 1), _event("a", 2), _event("b", 1))
    attempts = defaultdict(int)
    starts = []
    hooks = []

    def observer(hook, details):
        hooks.append((hook, details["msg_id"], details.get("success")))

    async def handler(event):
        key = (event.trace_id, event.payload["sequence"])
        attempts[key] += 1
        starts.append(key)
        if key == ("a", 1) and attempts[key] <= 2:
            raise TimeoutError("downstream unavailable")

    consumer = asyncio.create_task(
        bus.consume(
            "worker",
            handler,
            count=10,
            block_ms=1,
            max_concurrency=2,
            observer=observer,
        )
    )
    try:
        await _until(lambda: len(redis.ack_log) == 3, timeout=3)
        assert attempts[("a", 1)] == 3
        assert attempts[("a", 2)] == 1
        assert attempts[("b", 1)] == 1
        assert starts[-1] == ("a", 2)
        # B succeeds during A's bounded backoff rather than behind its retries.
        assert redis.ack_log.index((STREAM_KEY, CONSUMER_GROUP, msg_ids[2])) < redis.ack_log.index(
            (STREAM_KEY, CONSUMER_GROUP, msg_ids[0])
        )
        redeliveries = [msg_id for hook, msg_id, _success in hooks if hook == "redelivery"]
        assert redeliveries.count(msg_ids[0]) == 2
        assert [msg_id for hook, msg_id, _success in hooks if hook == "ack"].count(msg_ids[0]) == 1
        assert sum(
            hook == "end" and msg_id == msg_ids[0] and success is False
            for hook, msg_id, success in hooks
        ) == 2
    finally:
        await _cancel(consumer)
        await bus.close()


@pytest.mark.asyncio
async def test_pending_scan_never_duplicates_buffered_or_inflight_work():
    redis = _FakeRedis()
    bus, _watchdogs = _bus(redis)
    await _seed(redis, _event("a"), _event("b"))
    release = asyncio.Event()
    starts = []
    duplicates = []

    def observer(hook, details):
        if hook == "dequeue" and details.get("duplicate"):
            duplicates.append(details["msg_id"])

    async def handler(event):
        starts.append(event.trace_id)
        await release.wait()

    consumer = asyncio.create_task(
        bus.consume(
            "worker",
            handler,
            count=1,
            block_ms=1,
            max_concurrency=2,
            observer=observer,
        )
    )
    try:
        await _until(lambda: len(starts) == 2)
        await _until(lambda: len(duplicates) >= 2)
        assert sorted(starts) == ["a", "b"]
        assert redis.ack_log == []
        release.set()
        await _until(lambda: len(redis.ack_log) == 2)
        assert sorted(starts) == ["a", "b"]
    finally:
        release.set()
        await _cancel(consumer)
        await bus.close()


@pytest.mark.asyncio
async def test_read_admission_is_bounded_and_stops_at_full_capacity():
    redis = _FakeRedis()
    bus, _watchdogs = _bus(redis)
    await _seed(redis, *(_event(f"trace-{index}") for index in range(20)))
    release = asyncio.Event()
    started = asyncio.Event()

    async def handler(_event):
        started.set()
        await release.wait()

    consumer = asyncio.create_task(
        bus.consume("worker", handler, count=2, block_ms=1, max_concurrency=2)
    )
    try:
        await asyncio.wait_for(started.wait(), timeout=1)
        await _until(lambda: len(redis.pending_ids()) == 4)
        calls_at_capacity = len(redis.read_calls)
        await asyncio.sleep(0.05)
        # Two active handlers plus one count=2 read batch are the complete
        # bounded admission budget. The remaining 16 entries stay undelivered.
        assert len(redis.pending_ids()) == 4
        assert len(redis.read_calls) == calls_at_capacity
        assert max(call["count"] for call in redis.read_calls) <= 2
        assert redis.ack_log == []
    finally:
        release.set()
        await _cancel(consumer)
        await bus.close()


@pytest.mark.asyncio
async def test_malformed_pending_retry_state_is_bounded_and_recoverable(monkeypatch):
    retry_states = _capture_retry_after(monkeypatch)
    redis = _FakeRedis()
    bus, _watchdogs = _bus(redis)
    malformed_ids = []
    state = redis.groups[STREAM_KEY][CONSUMER_GROUP]
    for _index in range(25):
        msg_id = await redis.xadd(STREAM_KEY, {"data": "{malformed"})
        malformed_ids.append(msg_id)
        state["pel"][msg_id] = redis.entries[STREAM_KEY][-1][1]
    state["last_delivered"] = malformed_ids[-1]

    malformed_seen = set()
    independent_started = asyncio.Event()
    repaired_started = asyncio.Event()
    retry_sizes_at_valid_start = []

    def observer(hook, details):
        if (
            hook == "end"
            and details.get("event") is None
            and details.get("success") is False
        ):
            malformed_seen.add(details["msg_id"])

    async def handler(event):
        retry_sizes_at_valid_start.append(len(retry_states[0]))
        if event.trace_id == "independent":
            independent_started.set()
        elif event.trace_id == "repaired-malformed":
            repaired_started.set()

    consumer = asyncio.create_task(
        bus.consume(
            "worker",
            handler,
            count=10,
            block_ms=20,
            max_concurrency=settings.event_handler_max_concurrency,
            observer=observer,
        )
    )
    try:
        # Every distinct malformed PEL entry is scanned, but only the production
        # 4 + count(10) local admission budget can be retained for backoff.
        await _until(lambda: len(malformed_seen) == 25, timeout=3)
        assert len(retry_states) == 1
        retry_state = retry_states[0]
        assert retry_state.high_watermark == 14

        independent_id = (
            await _seed(redis, _event("independent", 1, symbol="MSFT"))
        )[0]
        await asyncio.wait_for(independent_started.wait(), timeout=2)
        await _until(
            lambda: (STREAM_KEY, CONSUMER_GROUP, independent_id) in redis.ack_log
        )
        assert malformed_ids[-1] in redis.pending_ids()
        assert independent_id not in redis.pending_ids()
        assert retry_state.high_watermark == 14

        # Expiration/eviction drops only local metadata. Repairing the durable PEL
        # payload lets a later pending scan rediscover, dispatch, and ACK that ID.
        repaired_id = malformed_ids[0]
        await _until(lambda: repaired_id not in retry_state, timeout=2)
        state["pel"][repaired_id]["data"] = _event(
            "repaired-malformed", 1, symbol="MSFT"
        ).model_dump_json()
        await asyncio.wait_for(repaired_started.wait(), timeout=2)
        await _until(lambda: (STREAM_KEY, CONSUMER_GROUP, repaired_id) in redis.ack_log)
        assert repaired_id not in redis.pending_ids()
        assert repaired_id not in retry_state
        assert redis.pending_ids() == set(malformed_ids[1:])
        # A valid head and malformed retry metadata never exceed 14 combined.
        assert retry_sizes_at_valid_start
        assert all(size <= 13 for size in retry_sizes_at_valid_start)
    finally:
        await _cancel(consumer)
        await bus.close()


@pytest.mark.asyncio
async def test_production_capacity_poison_trace_does_not_starve_later_trace():
    redis = _FakeRedis()
    bus, _watchdogs = _bus(redis)
    poison_ids = await _seed(redis, *(_event("poison", sequence) for sequence in range(14)))
    independent_started = asyncio.Event()
    attempts = defaultdict(int)
    starts = []

    async def handler(event):
        key = (event.trace_id, event.payload["sequence"])
        attempts[key] += 1
        starts.append(key)
        if event.trace_id == "poison" and event.payload["sequence"] == 0:
            raise RuntimeError("permanent poison head")
        if event.trace_id == "independent":
            independent_started.set()

    consumer = asyncio.create_task(
        bus.consume(
            "worker",
            handler,
            count=10,
            block_ms=50,
            max_concurrency=settings.event_handler_max_concurrency,
        )
    )
    try:
        # This is the production default admission domain: 4 + count(10) = 14.
        # The old implementation retained all 14 successors and stopped reading.
        await _until(lambda: len(redis.pending_ids()) == 14 and attempts[("poison", 0)] > 0)
        independent_id = (
            await _seed(redis, _event("independent", 1, symbol="MSFT"))
        )[0]
        await asyncio.wait_for(independent_started.wait(), timeout=1)
        await _until(lambda: (STREAM_KEY, CONSUMER_GROUP, independent_id) in redis.ack_log)
        assert attempts[("independent", 1)] == 1
        assert not any(trace == "poison" and sequence > 0 for trace, sequence in starts)
        assert set(redis.pending_ids()) == set(poison_ids)
    finally:
        await _cancel(consumer)
        await bus.close()


@pytest.mark.asyncio
async def test_deferred_successors_resume_promptly_in_order_after_head_ack():
    redis = _FakeRedis()
    bus, _watchdogs = _bus(redis)
    msg_ids = await _seed(redis, *(_event("ordered", sequence) for sequence in range(14)))
    release_head = asyncio.Event()
    head_started = asyncio.Event()
    starts = []

    async def handler(event):
        sequence = event.payload["sequence"]
        starts.append(sequence)
        if sequence == 0:
            head_started.set()
            await release_head.wait()

    consumer = asyncio.create_task(
        bus.consume("worker", handler, count=10, block_ms=1000, max_concurrency=4)
    )
    try:
        await asyncio.wait_for(head_started.wait(), timeout=1)
        await _until(lambda: len(redis.pending_ids()) == 14)
        release_head.set()
        # The normal pending scan has a one-second backoff at this setting. An
        # ACK must force a fresh scan instead of waiting for that backoff.
        await _until(lambda: 1 in starts, timeout=0.5)
        await _until(lambda: len(redis.ack_log) == 14, timeout=2)
        assert starts == list(range(14))
        assert all(redis.ack_log.count((STREAM_KEY, CONSUMER_GROUP, msg_id)) == 1 for msg_id in msg_ids)
        assert not redis.pending_ids()
    finally:
        release_head.set()
        await _cancel(consumer)
        await bus.close()


@pytest.mark.asyncio
async def test_concurrent_close_cancels_dispatch_and_never_acks():
    redis = _FakeRedis()
    bus, _watchdogs = _bus(redis)
    await _seed(redis, _event("a"), _event("b"))
    starts = []
    both_started = asyncio.Event()

    async def handler(event):
        starts.append(event.trace_id)
        if len(starts) == 2:
            both_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            # Even a handler that suppresses cancellation and returns cannot pass
            # the worker's closed/stopped gate into its ACK.
            return

    consumer = asyncio.create_task(
        bus.consume("worker", handler, count=2, block_ms=1, max_concurrency=2)
    )
    await asyncio.wait_for(both_started.wait(), timeout=1)
    reads_at_close = len(redis.read_calls)
    await bus.close()
    with pytest.raises(EventBusClosed):
        await asyncio.wait_for(consumer, timeout=1)
    await asyncio.sleep(0.02)
    assert redis.ack_log == []
    assert len(redis.pending_ids()) == 2
    assert len(redis.read_calls) == reads_at_close


@pytest.mark.asyncio
async def test_concurrent_cancellation_containment_releases_only_after_handler_exit(
    monkeypatch,
):
    monkeypatch.setattr("src.bus.events.CONSUMER_CANCEL_GRACE_SECONDS", 0.02)
    monkeypatch.setattr("src.bus.events.CONSUMER_LEASE_RETRY_SECONDS", 0.005)
    redis = _FakeRedis()
    first_bus, _first_watchdogs = _bus(redis)
    second_bus, _second_watchdogs = _bus(redis)
    msg_id = (await _seed(redis, _event("recover")))[0]
    started = asyncio.Event()
    suppressed = asyncio.Event()
    allow_exit = asyncio.Event()
    recovered = asyncio.Event()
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
                started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    suppressed.set()
                    await allow_exit.wait()
            else:
                recovered.set()
        finally:
            active -= 1

    first = asyncio.create_task(
        first_bus.consume("stable", handler, count=2, block_ms=1, max_concurrency=2)
    )
    second = None
    try:
        await asyncio.wait_for(started.wait(), timeout=1)
        key = first_bus._consumer_lease_key("stable")
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
        await asyncio.wait_for(suppressed.wait(), timeout=1)
        assert calls == 1
        assert redis.ack_log == []
        assert key in redis.leases

        second = asyncio.create_task(
            second_bus.consume("stable", handler, count=2, block_ms=1, max_concurrency=2)
        )
        await asyncio.sleep(0.03)
        assert calls == 1
        assert redis.ack_log == []

        allow_exit.set()
        await asyncio.wait_for(recovered.wait(), timeout=1)
        await _until(lambda: (STREAM_KEY, CONSUMER_GROUP, msg_id) in redis.ack_log)
        assert calls == 2
        assert max_active == 1
        assert not redis.pending_ids()
    finally:
        allow_exit.set()
        tasks = [first] if second is None else [first, second]
        await _cancel(*tasks)
        await first_bus.close()
        await second_bus.close()


@pytest.mark.asyncio
async def test_concurrent_lease_loss_stops_reads_and_fences_acks():
    redis = _FakeRedis()
    bus, watchdogs = _bus(redis)
    await _seed(redis, _event("a"), _event("b"))
    both_started = asyncio.Event()
    starts = []

    async def handler(event):
        starts.append(event.trace_id)
        if len(starts) == 2:
            both_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return

    consumer = asyncio.create_task(
        bus.consume("worker", handler, count=2, block_ms=1, max_concurrency=2)
    )
    try:
        await asyncio.wait_for(both_started.wait(), timeout=1)
        key = bus._consumer_lease_key("worker")
        redis.leases[key] = "successor"
        reads_at_loss = len(redis.read_calls)
        watchdogs[0].lose(ConsumerLeaseLost("worker"))
        with pytest.raises(ConsumerLeaseLost):
            await asyncio.wait_for(consumer, timeout=1)
        await asyncio.sleep(0.02)
        assert redis.ack_log == []
        assert len(redis.pending_ids()) == 2
        assert len(redis.read_calls) == reads_at_loss
        assert redis.leases[key] == "successor"
    finally:
        await _cancel(consumer)
        await bus.close()


@pytest.mark.asyncio
async def test_secondary_group_gets_independent_delivery_ack_and_lease():
    redis = _FakeRedis()
    trade_bus, _trade_watchdogs = _bus(redis)
    learning_bus, _learning_watchdogs = _bus(redis)
    msg_id = (await _seed(redis, _event("shared")))[0]
    handled = []

    async def trade_handler(event):
        handled.append(("trade", event.trace_id))

    async def learning_handler(event):
        handled.append(("learning", event.trace_id))

    trade = asyncio.create_task(
        trade_bus.consume("same-name", trade_handler, block_ms=1, max_concurrency=2)
    )
    learning = asyncio.create_task(
        learning_bus.consume(
            "same-name",
            learning_handler,
            block_ms=1,
            max_concurrency=2,
            group_name="learning_workers",
        )
    )
    try:
        await _until(lambda: len(redis.ack_log) == 2)
        assert sorted(handled) == [("learning", "shared"), ("trade", "shared")]
        assert (STREAM_KEY, CONSUMER_GROUP, msg_id) in redis.ack_log
        assert (STREAM_KEY, "learning_workers", msg_id) in redis.ack_log
        assert not redis.pending_ids(CONSUMER_GROUP)
        assert not redis.pending_ids("learning_workers")
        assert trade_bus._consumer_lease_key("same-name") != learning_bus._consumer_lease_key(
            "same-name", STREAM_KEY, "learning_workers"
        )
    finally:
        await _cancel(trade, learning)
        await trade_bus.close()
        await learning_bus.close()


@pytest.mark.asyncio
async def test_background_trim_preserves_pending_and_all_group_cursors():
    redis = _FakeRedis()
    for _index in range(EVENT_STREAM_MAXLEN):
        await redis.xadd(STREAM_KEY, {"data": json.dumps({"old": True})})
    await redis.xgroup_create(STREAM_KEY, "learning_workers", id="0", mkstream=True)
    redis.groups[STREAM_KEY][CONSUMER_GROUP]["last_delivered"] = "2000-0"
    redis.groups[STREAM_KEY]["learning_workers"]["last_delivered"] = "1500-0"
    pending_fields = redis.entries[STREAM_KEY][1399][1]
    redis.groups[STREAM_KEY]["learning_workers"]["pel"]["1400-0"] = pending_fields
    redis.trim_started = asyncio.Event()
    redis.trim_release = asyncio.Event()
    bus, _watchdogs = _bus(redis)

    # The fake EVAL is paused. Publication still returns after its durable XADD;
    # retention neither blocks the hot path nor uses XADD MAXLEN.
    msg_id = await asyncio.wait_for(bus.publish(_event("new")), timeout=0.2)
    assert msg_id == f"{EVENT_STREAM_MAXLEN + 1}-0"
    assert redis.trim_started.is_set()
    assert redis.trim_calls == []
    assert "1400-0" in redis.pending_ids("learning_workers")

    redis.trim_release.set()
    await _until(lambda: bool(redis.trim_calls))
    assert redis.trim_calls == ["1400-0"]
    retained = {msg_id for msg_id, _fields in redis.entries[STREAM_KEY]}
    assert "1399-0" not in retained
    assert "1400-0" in retained
    assert msg_id in retained
    assert "1400-0" in redis.pending_ids("learning_workers")
    await bus.close()


@pytest.mark.asyncio
async def test_publish_during_inflight_trim_schedules_another_generation(monkeypatch):
    monkeypatch.setattr("src.bus.events.EVENT_STREAM_TRIM_INTERVAL_SECONDS", 0)
    redis = _FakeRedis()
    for index in range(EVENT_STREAM_MAXLEN + 1):
        await redis.xadd(STREAM_KEY, {"data": json.dumps({"old": index})})
    redis.groups[STREAM_KEY][CONSUMER_GROUP]["last_delivered"] = (
        f"{EVENT_STREAM_MAXLEN + 1}-0"
    )
    redis.trim_started = asyncio.Event()
    redis.trim_release = asyncio.Event()
    bus, _watchdogs = _bus(redis)
    bus._request_history_trim(STREAM_KEY)
    try:
        await asyncio.wait_for(redis.trim_started.wait(), timeout=1)
        await bus.publish(_event("published-during-trim"))
        assert STREAM_KEY in bus._trim_streams
        redis.trim_release.set()
        await _until(lambda: redis.trim_eval_calls >= 2)
        # The second EVAL is the newer dirty generation even if the first trim
        # already reduced the stream below its soft length threshold.
        assert redis.trim_eval_calls == 2
        assert STREAM_KEY not in bus._trim_streams
    finally:
        redis.trim_release.set()
        await bus.close()


@pytest.mark.asyncio
async def test_failed_trim_remains_dirty_and_retries(monkeypatch):
    monkeypatch.setattr("src.bus.events.EVENT_STREAM_TRIM_INTERVAL_SECONDS", 0)
    redis = _FakeRedis()
    redis.trim_failures = 1
    bus, _watchdogs = _bus(redis)
    bus._request_history_trim(STREAM_KEY)
    try:
        await _until(lambda: redis.trim_eval_calls >= 2)
        assert redis.trim_eval_calls == 2
        assert STREAM_KEY not in bus._trim_streams
    finally:
        await bus.close()


@pytest.mark.asyncio
async def test_concurrency_option_is_validated_before_redis_access():
    bus = EventBus()
    with pytest.raises(ValueError, match="at least 1"):
        await bus.consume("worker", lambda _event: None, max_concurrency=0)
    with pytest.raises(TypeError, match="integer"):
        await bus.consume("worker", lambda _event: None, max_concurrency=True)


@pytest_asyncio.fixture
async def real_redis(monkeypatch):
    executable = shutil.which("redis-server")
    if executable is None:
        pytest.skip("redis-server is not installed")
    with tempfile.TemporaryDirectory(prefix="trade-redis-concurrency-") as directory:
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
        monkeypatch.setattr("src.bus.events.settings.redis_url", f"unix://{socket_path}")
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
async def test_real_redis_concurrent_progress_and_trace_order(real_redis, monkeypatch):
    monkeypatch.setattr("src.bus.events.CONSUMER_LEASE_TTL_MS", 500)
    monkeypatch.setattr("src.bus.events.CONSUMER_LEASE_RENEW_SECONDS", 0.05)
    bus = EventBus()
    bus._redis = real_redis
    await real_redis.xgroup_create(STREAM_KEY, CONSUMER_GROUP, id="0-0", mkstream=True)
    for event in (_event("a", 1), _event("a", 2), _event("b", 1)):
        await real_redis.xadd(STREAM_KEY, {"data": event.model_dump_json()})
    release_a = asyncio.Event()
    a_started = asyncio.Event()
    b_started = asyncio.Event()
    starts = []
    active = 0
    max_active = 0

    async def handler(event):
        nonlocal active, max_active
        key = (event.trace_id, event.payload["sequence"])
        starts.append(key)
        active += 1
        max_active = max(max_active, active)
        try:
            if key == ("a", 1):
                a_started.set()
                await release_a.wait()
            elif key == ("b", 1):
                b_started.set()
        finally:
            active -= 1

    consumer = asyncio.create_task(
        bus.consume("worker-real", handler, count=10, block_ms=10, max_concurrency=2)
    )
    try:
        await asyncio.wait_for(a_started.wait(), timeout=1)
        await asyncio.wait_for(b_started.wait(), timeout=1)
        assert max_active == 2
        assert ("a", 2) not in starts
        release_a.set()

        async def fully_acknowledged():
            groups = await real_redis.xinfo_groups(STREAM_KEY)
            return groups[0]["pending"] == 0

        async with asyncio.timeout(2):
            while not await fully_acknowledged():
                await asyncio.sleep(0.01)
        assert starts.index(("a", 1)) < starts.index(("a", 2))
        assert max_active == 2
    finally:
        release_a.set()
        await _cancel(consumer)
        await bus.close()


@pytest.mark.asyncio
async def test_real_redis_production_poison_head_does_not_starve_independent(real_redis):
    bus = EventBus()
    bus._redis = real_redis
    await real_redis.xgroup_create(STREAM_KEY, CONSUMER_GROUP, id="0-0", mkstream=True)
    poison_ids = []
    for sequence in range(14):
        poison_ids.append(
            await real_redis.xadd(
                STREAM_KEY,
                {"data": _event("real-poison", sequence).model_dump_json()},
            )
        )
    independent_started = asyncio.Event()
    starts = []

    async def handler(event):
        starts.append((event.trace_id, event.payload["sequence"]))
        if event.trace_id == "real-poison" and event.payload["sequence"] == 0:
            raise RuntimeError("permanent poison head")
        if event.trace_id == "real-independent":
            independent_started.set()

    consumer = asyncio.create_task(
        bus.consume(
            "worker-real-poison",
            handler,
            count=10,
            block_ms=20,
            max_concurrency=settings.event_handler_max_concurrency,
        )
    )
    try:
        async with asyncio.timeout(1):
            while (await real_redis.xinfo_groups(STREAM_KEY))[0]["pending"] != 14:
                await asyncio.sleep(0.005)
        independent_id = await real_redis.xadd(
            STREAM_KEY,
            {"data": _event("real-independent", 1, symbol="MSFT").model_dump_json()},
        )
        await asyncio.wait_for(independent_started.wait(), timeout=1)
        async with asyncio.timeout(1):
            while (await real_redis.xinfo_groups(STREAM_KEY))[0]["pending"] != 14:
                await asyncio.sleep(0.005)
        pending = await real_redis.xpending_range(
            STREAM_KEY, CONSUMER_GROUP, min="-", max="+", count=20
        )
        assert {entry["message_id"] for entry in pending} == set(poison_ids)
        assert independent_id not in {entry["message_id"] for entry in pending}
        assert not any(
            trace == "real-poison" and sequence > 0 for trace, sequence in starts
        )
    finally:
        await _cancel(consumer)
        await bus.close()


@pytest.mark.asyncio
async def test_real_redis_malformed_pending_burst_preserves_valid_progress(
    real_redis, monkeypatch
):
    retry_states = _capture_retry_after(monkeypatch)
    bus = EventBus()
    bus._redis = real_redis
    consumer_name = "worker-real-malformed"
    await real_redis.xgroup_create(STREAM_KEY, CONSUMER_GROUP, id="0-0", mkstream=True)
    malformed_ids = []
    for _index in range(25):
        malformed_ids.append(await real_redis.xadd(STREAM_KEY, {"data": "{malformed"}))
    delivered = await real_redis.xreadgroup(
        CONSUMER_GROUP,
        consumer_name,
        {STREAM_KEY: ">"},
        count=25,
        block=1,
    )
    assert len(delivered[0][1]) == 25

    malformed_seen = set()
    independent_started = asyncio.Event()
    retry_sizes_at_valid_start = []

    def observer(hook, details):
        if (
            hook == "end"
            and details.get("event") is None
            and details.get("success") is False
        ):
            malformed_seen.add(details["msg_id"])

    async def handler(event):
        retry_sizes_at_valid_start.append(len(retry_states[0]))
        if event.trace_id == "real-independent-malformed":
            independent_started.set()

    consumer = asyncio.create_task(
        bus.consume(
            consumer_name,
            handler,
            count=10,
            block_ms=20,
            max_concurrency=settings.event_handler_max_concurrency,
            observer=observer,
        )
    )
    try:
        await _until(lambda: len(malformed_seen) == 25, timeout=3)
        assert len(retry_states) == 1
        assert retry_states[0].high_watermark == 14

        independent_id = await real_redis.xadd(
            STREAM_KEY,
            {
                "data": _event(
                    "real-independent-malformed", 1, symbol="MSFT"
                ).model_dump_json()
            },
        )
        await asyncio.wait_for(independent_started.wait(), timeout=2)
        async with asyncio.timeout(2):
            while (await real_redis.xinfo_groups(STREAM_KEY))[0]["pending"] != 25:
                await asyncio.sleep(0.005)
        pending = await real_redis.xpending_range(
            STREAM_KEY, CONSUMER_GROUP, min="-", max="+", count=30
        )
        pending_ids = {entry["message_id"] for entry in pending}
        assert pending_ids == set(malformed_ids)
        assert independent_id not in pending_ids
        assert retry_states[0].high_watermark == 14
        assert retry_sizes_at_valid_start
        assert all(size <= 13 for size in retry_sizes_at_valid_start)
    finally:
        await _cancel(consumer)
        await bus.close()


@pytest.mark.asyncio
async def test_real_redis_latency_snapshot_roundtrip_is_bounded_and_expiring(real_redis):
    worker_bus = EventBus()
    api_bus = EventBus()
    worker_bus._redis = real_redis
    api_bus._redis = real_redis
    snapshot = {
        "stages": {"risk": {"service_seconds": {"count": 1}}},
        "dependencies": {},
        "schedulers": {},
        "backlog": {},
        "counters": {},
        "records": [{"prompt": "must-not-cross-the-transport-boundary"}],
    }
    try:
        await worker_bus.publish_latency_snapshot(snapshot)
        raw = await real_redis.get(LATENCY_SNAPSHOT_KEY)
        assert "must-not-cross-the-transport-boundary" not in raw
        assert (await api_bus.read_latency_snapshot())["records"] == []
        ttl = await real_redis.ttl(LATENCY_SNAPSHOT_KEY)
        assert 0 < ttl <= LATENCY_SNAPSHOT_TTL_SECONDS
        # Caller input is not mutated by the transport's defensive copy.
        assert snapshot["records"]
    finally:
        await real_redis.delete(LATENCY_SNAPSHOT_KEY)
