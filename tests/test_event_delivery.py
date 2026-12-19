import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.bus.events import (
    ACK_CONSUMER_EVENT_LUA,
    CONSUMER_GROUP,
    RELEASE_CONSUMER_LEASE_LUA,
    RENEW_CONSUMER_LEASE_LUA,
    STREAM_KEY,
    ConsumerLeaseLost,
    EventBus,
    EventBusClosed,
)
from src.main import Orchestrator
from src.models.schemas import EventType, MarketType, PipelineStage, TradeEvent


class _EndStream(Exception):
    pass


def _event() -> TradeEvent:
    return TradeEvent(
        trace_id="delivery-1",
        event_type=EventType.BACKTEST_PASSED,
        stage=PipelineStage.RISK,
        symbol="AAPL",
        market=MarketType.US_EQUITY,
    )


class _FakeWatchdog:
    """Async test equivalent; real blocking coverage uses the threaded watchdog."""

    def __init__(self, redis, key, token, consumer_name, on_lost):
        self.redis = redis
        self.key = key
        self.token = token
        self.consumer_name = consumer_name
        self.on_lost = on_lost
        self.error = None
        self.renew_task = None
        self.release_task = None

    def start(self):
        self.renew_task = asyncio.create_task(self._renew())

    async def _renew(self):
        try:
            while True:
                await asyncio.sleep(0.01)
                renewed = await self.redis.eval(
                    RENEW_CONSUMER_LEASE_LUA,
                    1,
                    self.key,
                    self.token,
                    1_000,
                )
                if renewed != 1:
                    raise ConsumerLeaseLost(self.consumer_name)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            self.error = exc
            self.on_lost(exc)

    def request_release(self):
        if self.renew_task is not None:
            self.renew_task.cancel()
        if self.release_task is None:
            self.release_task = asyncio.create_task(
                self.redis.eval(
                    RELEASE_CONSUMER_LEASE_LUA,
                    1,
                    self.key,
                    self.token,
                )
            )

    async def finish(self):
        self.request_release()
        tasks = [task for task in (self.renew_task, self.release_task) if task]
        await asyncio.wait(tasks, timeout=0.5)


def _bus(redis):
    def watchdog_factory(key, token, consumer_name, _ttl_ms, on_lost):
        return _FakeWatchdog(redis, key, token, consumer_name, on_lost)

    bus = EventBus(lease_watchdog_factory=watchdog_factory)
    bus._redis = redis
    return bus


def _allow_lease(redis):
    redis.set = AsyncMock(return_value=True)

    async def eval(script, numkeys, *args):
        if script == ACK_CONSUMER_EVENT_LUA:
            assert numkeys == 2
            _lease_key, stream, _token, group, msg_id = args
            return await redis.xack(stream, group, msg_id)
        return 1

    redis.eval = eval
    return redis


def _redis(entries):
    return _allow_lease(
        SimpleNamespace(
            xreadgroup=AsyncMock(side_effect=[[], entries, _EndStream()]),
            xack=AsyncMock(),
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("outage", [False, True])
async def test_only_successful_downstream_handling_is_acknowledged(outage):
    event = _event()
    messages = [(STREAM_KEY, [("1-0", {"data": event.model_dump_json()})])]
    redis = _redis(messages)
    bus = _bus(redis)
    risk = SimpleNamespace(
        handle=AsyncMock(side_effect=TimeoutError("publish failed") if outage else None)
    )
    worker = SimpleNamespace(risk=risk)

    with pytest.raises(_EndStream):
        await bus.consume("worker-1", lambda item: Orchestrator._route_event(worker, item))

    risk.handle.assert_awaited_once()
    assert redis.xack.await_count == int(not outage)


@pytest.mark.asyncio
async def test_malformed_event_remains_unacknowledged():
    redis = _redis([(STREAM_KEY, [("bad-1", {"data": "not-json"})])])
    bus = _bus(redis)
    handler = AsyncMock()

    with pytest.raises(_EndStream):
        await bus.consume("worker-1", handler)

    handler.assert_not_awaited()
    redis.xack.assert_not_awaited()


@pytest.mark.asyncio
async def test_failed_pending_event_does_not_starve_new_events():
    failed = _event()
    failed.trace_id = "pending-poison"
    incoming = _event()
    incoming.trace_id = "new-valid"
    pending_messages = [(STREAM_KEY, [("1-0", {"data": failed.model_dump_json()})])]
    new_messages = [(STREAM_KEY, [("2-0", {"data": incoming.model_dump_json()})])]
    redis = _allow_lease(
        SimpleNamespace(
            xreadgroup=AsyncMock(side_effect=[pending_messages, [], new_messages, _EndStream()]),
            xack=AsyncMock(),
        )
    )
    bus = _bus(redis)
    handled = []

    async def handler(event):
        handled.append(event.trace_id)
        if event.trace_id == failed.trace_id:
            raise TimeoutError("downstream still unavailable")

    with pytest.raises(_EndStream):
        await bus.consume("worker-1", handler, block_ms=1)

    assert handled == [failed.trace_id, incoming.trace_id]
    assert redis.xreadgroup.await_args_list[0].args[2] == {STREAM_KEY: "0"}
    assert redis.xreadgroup.await_args_list[1].args[2] == {STREAM_KEY: "1-0"}
    assert redis.xreadgroup.await_args_list[2].args[2] == {STREAM_KEY: ">"}
    redis.xack.assert_awaited_once_with(STREAM_KEY, "ai_trader_workers", "2-0")


@pytest.mark.asyncio
async def test_full_poison_pending_batch_does_not_hide_later_pending_events():
    valid = _event()
    poison = [
        (
            STREAM_KEY,
            [
                ("1-0", {"data": "not-json"}),
                ("2-0", {"data": "also-not-json"}),
            ],
        )
    ]
    later_pending = [(STREAM_KEY, [("3-0", {"data": valid.model_dump_json()})])]
    redis = _allow_lease(
        SimpleNamespace(
            xreadgroup=AsyncMock(side_effect=[poison, later_pending, [], _EndStream()]),
            xack=AsyncMock(),
        )
    )
    bus = _bus(redis)
    handler = AsyncMock()

    with pytest.raises(_EndStream):
        await bus.consume("worker-1", handler, count=2, block_ms=1)

    handler.assert_awaited_once()
    assert handler.await_args.args[0].trace_id == valid.trace_id
    requested_ids = [call.args[2][STREAM_KEY] for call in redis.xreadgroup.await_args_list]
    assert requested_ids == ["0", "2-0", "3-0", ">"]
    redis.xack.assert_awaited_once_with(STREAM_KEY, "ai_trader_workers", "3-0")


@pytest.mark.asyncio
async def test_public_operations_reject_a_detached_closed_bus():
    redis = SimpleNamespace(
        xadd=AsyncMock(),
        xrevrange=AsyncMock(),
        xreadgroup=AsyncMock(),
        set=AsyncMock(),
        eval=AsyncMock(),
        aclose=AsyncMock(),
    )
    bus = _bus(redis)

    await bus.close()
    await bus.close()
    assert bus._closed
    assert bus._redis is None
    assert redis.aclose.await_count == 1

    with pytest.raises(EventBusClosed, match="closed"):
        await bus.connect()
    with pytest.raises(EventBusClosed, match="closed"):
        await bus.publish(_event())
    with pytest.raises(EventBusClosed, match="closed"):
        await bus.read_recent()
    with pytest.raises(EventBusClosed, match="closed"):
        await bus.consume("worker-1", AsyncMock())

    redis.xadd.assert_not_awaited()
    redis.xrevrange.assert_not_awaited()
    redis.xreadgroup.assert_not_awaited()
    redis.set.assert_not_awaited()
    redis.eval.assert_not_awaited()


class _SharedRedis:
    """Same-name PEL and token-lease semantics for concurrent EventBus loops."""

    def __init__(self, event):
        self.fields = {"data": event.model_dump_json()}
        self.pel = {}
        self.new_delivered = False
        self.acks = []
        self.acknowledged = asyncio.Event()
        self.read_calls = 0
        self.lease_key = None
        self.lease_token = None
        self.renewals = 0
        self.on_ack = None

    async def set(self, key, value, *, nx=False, px=None):
        assert nx and px > 0
        if self.lease_token is not None:
            return None
        self.lease_key = key
        self.lease_token = value
        return True

    async def eval(self, script, numkeys, *args):
        if script == ACK_CONSUMER_EVENT_LUA:
            assert numkeys == 2
            key, stream, token, group, msg_id = args
            assert key == self.lease_key
            if self.on_ack is not None:
                self.on_ack()
            if self.lease_token != token:
                return -1
            return await self.xack(stream, group, msg_id)

        assert numkeys == 1
        key, token, *ttl = args
        assert key == self.lease_key
        if script == RENEW_CONSUMER_LEASE_LUA:
            assert len(ttl) == 1 and ttl[0] > 0
            if self.lease_token != token:
                return 0
            self.renewals += 1
            return 1
        assert script == RELEASE_CONSUMER_LEASE_LUA
        assert not ttl
        if self.lease_token != token:
            return 0
        self.lease_token = None
        return 1

    async def xreadgroup(self, group, consumer, streams, count, block):
        assert group == CONSUMER_GROUP and consumer == "worker-1"
        self.read_calls += 1
        cursor = streams[STREAM_KEY]
        if cursor == "0":
            entries = [(mid, fields) for mid, fields in sorted(self.pel.items())][:count]
            return [(STREAM_KEY, entries)]
        if cursor != ">":
            later = [(mid, fields) for mid, fields in sorted(self.pel.items()) if mid > cursor][
                :count
            ]
            return [(STREAM_KEY, later)]
        if not self.new_delivered:
            self.new_delivered = True
            self.pel["1-0"] = self.fields
            return [(STREAM_KEY, [("1-0", self.fields)])]
        await asyncio.Event().wait()

    async def xack(self, stream, group, msg_id):
        assert (stream, group) == (STREAM_KEY, CONSUMER_GROUP)
        self.acks.append(msg_id)
        removed = int(self.pel.pop(msg_id, None) is not None)
        self.acknowledged.set()
        return removed


@pytest.mark.asyncio
async def test_same_name_loops_are_serialized_and_recover_the_same_pending_work():
    redis = _SharedRedis(_event())
    first_bus = _bus(redis)
    second_bus = _bus(redis)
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

    first = asyncio.create_task(first_bus.consume("worker-1", handler, block_ms=1))
    second = None
    try:
        await asyncio.wait_for(first_started.wait(), timeout=1)
        reads_before_contender = redis.read_calls
        second = asyncio.create_task(second_bus.consume("worker-1", handler, block_ms=1))
        await asyncio.sleep(0.05)

        # The contender can only attempt SET NX. It cannot inspect the shared PEL,
        # enter the handler, or ACK while the first incarnation is in flight.
        assert calls == 1
        assert max_active == 1
        assert redis.read_calls == reads_before_contender
        assert redis.acks == []

        # Cancellation skips the first ACK but releases only its own lease. The
        # same stable consumer name then recovers, rather than stranding, its PEL.
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
        await asyncio.wait_for(second_handled.wait(), timeout=1)
        await asyncio.wait_for(redis.acknowledged.wait(), timeout=1)
        assert calls == 2
        assert max_active == 1
        assert redis.acks == ["1-0"]
    finally:
        first.cancel()
        tasks = [first]
        if second is not None:
            second.cancel()
            tasks.append(second)
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_lease_renewal_loss_cancels_loop_without_handler_ack(monkeypatch):
    monkeypatch.setattr("src.bus.events.CONSUMER_LEASE_RENEW_SECONDS", 0.01)
    redis = _SharedRedis(_event())
    bus = _bus(redis)
    started = asyncio.Event()

    async def handler(_event):
        started.set()
        await asyncio.Event().wait()

    task = asyncio.create_task(bus.consume("worker-1", handler, block_ms=1))
    try:
        await asyncio.wait_for(started.wait(), timeout=1)
        reads_before_loss = redis.read_calls
        # Simulate expiry and acquisition by a successor. The old token can no
        # longer renew or release this lease, and its in-flight handler is canceled.
        redis.lease_token = "replacement-owner"
        with pytest.raises(ConsumerLeaseLost):
            await asyncio.wait_for(task, timeout=1)
        await asyncio.sleep(0.03)

        assert redis.acks == []
        assert redis.read_calls == reads_before_loss
        assert redis.lease_token == "replacement-owner"
        assert "1-0" in redis.pel
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_ownership_loss_between_guard_and_ack_is_fenced_atomically():
    redis = _SharedRedis(_event())
    bus = _bus(redis)

    def replace_owner_before_xack():
        redis.lease_token = "successor-before-xack"

    redis.on_ack = replace_owner_before_xack
    with pytest.raises(ConsumerLeaseLost):
        await bus.consume("worker-1", AsyncMock(), block_ms=1)

    # The Lua token comparison fails before XACK; no stale owner can acknowledge
    # work that a successor may already be recovering.
    assert redis.acks == []
    assert "1-0" in redis.pel
    assert redis.lease_token == "successor-before-xack"


@pytest.mark.asyncio
async def test_cancellation_suppressing_handler_has_bounded_containment(monkeypatch):
    monkeypatch.setattr("src.bus.events.CONSUMER_CANCEL_GRACE_SECONDS", 0.05)
    monkeypatch.setattr("src.bus.events.CONSUMER_LEASE_RETRY_SECONDS", 0.01)
    redis = _SharedRedis(_event())
    first_bus = _bus(redis)
    second_bus = _bus(redis)
    started = asyncio.Event()
    suppressed = asyncio.Event()
    allow_exit = asyncio.Event()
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
                started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    suppressed.set()
                    await allow_exit.wait()
            else:
                second_handled.set()
        finally:
            active -= 1

    first = asyncio.create_task(first_bus.consume("worker-1", handler, block_ms=1))
    second = None
    try:
        await asyncio.wait_for(started.wait(), timeout=1)
        reads_before_contender = redis.read_calls
        second = asyncio.create_task(second_bus.consume("worker-1", handler, block_ms=1))
        first.cancel()
        await asyncio.wait_for(suppressed.wait(), timeout=1)

        # The supervisor has a bounded lifecycle even though the handler is alive.
        done, _pending = await asyncio.wait({first}, timeout=0.3)
        assert first in done and first.cancelled()
        await asyncio.sleep(0.05)
        assert calls == 1
        assert active == 1
        assert redis.read_calls == reads_before_contender
        assert redis.acks == []
        assert redis.lease_token is not None

        # Only actual worker exit releases the lease. The successor then recovers
        # the same pending ID without any avoidable handler overlap or stale ACK.
        allow_exit.set()
        await asyncio.wait_for(second_handled.wait(), timeout=1)
        await asyncio.wait_for(redis.acknowledged.wait(), timeout=1)
        assert calls == 2
        assert max_active == 1
        assert redis.acks == ["1-0"]
    finally:
        allow_exit.set()
        first.cancel()
        tasks = [first]
        if second is not None:
            second.cancel()
            tasks.append(second)
        await asyncio.gather(*tasks, return_exceptions=True)
