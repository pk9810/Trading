import asyncio

from sqlalchemy.exc import IntegrityError

from src.bus.events import EventBus, publish_stage_event
from src.config import settings
from src.logging_config import logger
from src.markets.registry import MarketRegistry
from src.models.db import AgentMemo, TradeSetupRecord, async_session
from src.models.schemas import EventType, PipelineStage, TradeEvent
from src.scoring.engine import ScoringEngine


class AnalyzeAgent:
    """Scores setups using 5-factor engine and defines entry/stop/target."""

    def __init__(self, registry: MarketRegistry, bus: EventBus) -> None:
        self.registry = registry
        self.bus = bus
        self.engine = ScoringEngine()
        self.setup_count = 0

    async def handle(self, event: TradeEvent) -> None:
        if event.event_type != EventType.CANDIDATE_FOUND:
            return

        adapter = self.registry.get(event.market)
        universe = await adapter.get_universe()
        sector_map = {m.symbol: m.sector for m in universe}
        sector = event.payload.get("sector") or sector_map.get(event.symbol)

        try:
            bars = await asyncio.wait_for(
                adapter.get_bars(event.symbol, timeframe="1H", limit=100),
                timeout=15,
            )
        except Exception as e:
            logger.warning("analyze_bars_timeout", symbol=event.symbol, error=str(e))
            bars = []
        setup = self.engine.score(event.symbol, bars, sector=sector)
        setup.market = event.market

        total = setup.scores.total
        if total < settings.flag_score_threshold:
            logger.info("setup_below_threshold", symbol=event.symbol, score=total)
            return

        self.setup_count += 1

        async with async_session() as session:
            record = TradeSetupRecord(
                trace_id=event.trace_id,
                symbol=event.symbol,
                market=event.market.value,
                direction=setup.direction.value,
                total_score=total,
                scores=setup.scores.model_dump(),
                entry=setup.levels.entry,
                stop=setup.levels.stop,
                target=setup.levels.target,
                timeframe=setup.levels.timeframe,
                status="scored",
            )
            session.add(record)
            memo = AgentMemo(
                trace_id=event.trace_id,
                stage=PipelineStage.ANALYZE.value,
                symbol=event.symbol,
                market=event.market.value,
                memo=setup.memo,
                payload={
                    "scores": setup.scores.model_dump(),
                    "levels": setup.levels.model_dump(),
                    "direction": setup.direction.value,
                    "total_score": total,
                    "context": setup.context,
                },
            )
            session.add(memo)
            try:
                await session.commit()
            except IntegrityError:
                await session.rollback()
                logger.info("setup_already_recorded", symbol=event.symbol, trace_id=event.trace_id)
                return

        await publish_stage_event(
            self.bus,
            trace_id=event.trace_id,
            event_type=EventType.SETUP_SCORED,
            stage=PipelineStage.ANALYZE.value,
            symbol=event.symbol,
            market=event.market.value,
            payload={
                "setup": setup.model_dump(mode="json"),
                "total_score": total,
            },
            memo=setup.memo,
        )
        logger.info("setup_scored", symbol=event.symbol, score=total, direction=setup.direction.value)
