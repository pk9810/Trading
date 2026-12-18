import pytest

from src.bus.events import EVENT_STREAM_MAXLEN, EventBus, publish_stage_event
from src.models.schemas import EventType, PipelineStage


@pytest.mark.asyncio
async def test_candidate_backlog_exceeds_one_maximum_scan_plus_downstream_events():
    class Redis:
        def __init__(self):
            self.maxlen = None

        async def xadd(self, _stream, _data, *, maxlen, approximate):
            self.maxlen = maxlen
            assert approximate is True
            return "1-0"

    redis = Redis()
    bus = EventBus()
    bus._redis = redis

    await publish_stage_event(
        bus,
        trace_id="capacity-test",
        event_type=EventType.CANDIDATE_FOUND,
        stage=PipelineStage.RESEARCH.value,
        symbol="TEST",
        market="us_equity",
        payload={},
    )

    assert redis.maxlen == EVENT_STREAM_MAXLEN
    assert redis.maxlen >= 400
