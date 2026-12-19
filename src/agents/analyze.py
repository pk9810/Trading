import asyncio

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from src.bus.events import EventBus, publish_stage_event
from src.config import settings
from src.logging_config import logger
from src.markets.freshness import require_recent_bars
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
            bars = require_recent_bars(bars, timeframe="1H")
        except Exception as e:  # noqa: BLE001
            logger.warning("analyze_bars_unavailable", symbol=event.symbol, error=str(e))
            await self._record_data_rejection(event, str(e))
            return

        setup = self.engine.score(event.symbol, bars, sector=sector)
        setup.market = event.market
        total = setup.scores.total
        directional = bool(setup.context.get("directional", True))
        if not directional:
            rejection_reason = "No confirmed non-choppy directional structure with an eligible entry"
            status = "no_setup"
        elif total < settings.flag_score_threshold:
            rejection_reason = (
                f"Composite score {total:.2f} below required {settings.flag_score_threshold}"
            )
            status = "below_threshold"
        else:
            rejection_reason = None
            status = "scored"
        latest_bar_at = max(bar.timestamp for bar in bars).isoformat()
        payload = {
            "scores": setup.scores.model_dump(),
            "levels": setup.levels.model_dump(),
            "direction": setup.direction.value,
            "total_score": total,
            "context": setup.context,
            "status": status,
            "rejection_reason": rejection_reason,
            "timeframe": "1H",
            "latest_bar_at": latest_bar_at,
        }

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
                status=status,
            )
            session.add(record)
            memo = AgentMemo(
                trace_id=event.trace_id,
                stage=PipelineStage.ANALYZE.value,
                symbol=event.symbol,
                market=event.market.value,
                memo=(
                    f"REJECTED: {rejection_reason}. {setup.memo}"
                    if rejection_reason
                    else setup.memo
                ),
                payload=payload,
            )
            session.add(memo)
            try:
                await session.commit()
            except IntegrityError:
                await session.rollback()
                logger.info("setup_already_recorded", symbol=event.symbol, trace_id=event.trace_id)
                return

        if rejection_reason:
            logger.info(
                "setup_rejected",
                symbol=event.symbol,
                score=total,
                floor=settings.flag_score_threshold,
                status=status,
                reason=rejection_reason,
                latest_bar_at=latest_bar_at,
            )
            return

        self.setup_count += 1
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

    async def _record_data_rejection(self, event: TradeEvent, reason: str) -> None:
        """Persist data failures without inventing setup levels or publishing a setup."""
        reason = reason[:500]
        async with async_session() as session:
            existing = await session.scalar(
                select(AgentMemo.id).where(
                    AgentMemo.trace_id == event.trace_id,
                    AgentMemo.stage == PipelineStage.ANALYZE.value,
                )
            )
            if existing is not None:
                return
            session.add(
                AgentMemo(
                    trace_id=event.trace_id,
                    stage=PipelineStage.ANALYZE.value,
                    symbol=event.symbol,
                    market=event.market.value,
                    memo=f"REJECTED: current analysis data unavailable. {reason}",
                    payload={
                        "status": "data_rejected",
                        "rejection_reason": reason,
                        "timeframe": "1H",
                    },
                )
            )
            await session.commit()
