import json
from collections.abc import AsyncIterator, Callable
from typing import Any

import redis.asyncio as redis

from src.config import settings
from src.logging_config import logger
from src.models.schemas import EventType, TradeEvent

STREAM_KEY = "trade_events"
CONSUMER_GROUP = "ai_trader_workers"
# A maximum-size candidate scan plus its downstream events must not trim pending work.
EVENT_STREAM_MAXLEN = 2_000


class EventBus:
    def __init__(self) -> None:
        self._redis: redis.Redis | None = None

    async def connect(self) -> None:
        self._redis = redis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_timeout=10,
            socket_connect_timeout=5,
        )
        try:
            await self._redis.xgroup_create(STREAM_KEY, CONSUMER_GROUP, id="0", mkstream=True)
        except redis.ResponseError as e:
            if "BUSYGROUP" not in str(e):
                raise

    async def publish(self, event: TradeEvent) -> str:
        if not self._redis:
            await self.connect()
        assert self._redis
        data = event.model_dump(mode="json")
        msg_id = await self._redis.xadd(
            STREAM_KEY, {"data": json.dumps(data)}, maxlen=EVENT_STREAM_MAXLEN, approximate=True
        )
        logger.info(
            "event_published",
            trace_id=event.trace_id,
            event_type=event.event_type.value,
            symbol=event.symbol,
        )
        return msg_id

    async def consume(
        self,
        consumer_name: str,
        handler: Callable[[TradeEvent], Any],
        count: int = 10,
        block_ms: int = 5000,
    ) -> None:
        if not self._redis:
            await self.connect()
        assert self._redis

        recovered_pending = False
        while True:
            try:
                if not recovered_pending:
                    messages = await self._redis.xreadgroup(
                        CONSUMER_GROUP,
                        consumer_name,
                        {STREAM_KEY: "0"},
                        count=count,
                        block=1,
                    )
                    if not self._has_entries(messages):
                        recovered_pending = True
                        continue
                else:
                    messages = await self._redis.xreadgroup(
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
                await self.connect()
                continue

            if not self._has_entries(messages):
                continue
            for _stream, entries in messages:
                for msg_id, fields in entries:
                    try:
                        raw = json.loads(fields["data"])
                        event = TradeEvent.model_validate(raw)
                        await handler(event)
                    except Exception as e:
                        logger.error("event_handler_error", msg_id=msg_id, error=str(e))
                    try:
                        await self._redis.xack(STREAM_KEY, CONSUMER_GROUP, msg_id)
                    except Exception as e:
                        logger.error("event_ack_error", msg_id=msg_id, error=str(e))

    async def read_recent(self, count: int = 50) -> list[TradeEvent]:
        if not self._redis:
            await self.connect()
        assert self._redis
        entries = await self._redis.xrevrange(STREAM_KEY, count=count)
        events = []
        for _msg_id, fields in entries:
            events.append(TradeEvent.model_validate(json.loads(fields["data"])))
        return events

    async def close(self) -> None:
        if self._redis:
            await self._redis.aclose()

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
