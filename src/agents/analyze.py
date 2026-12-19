import asyncio
import math

from sqlalchemy import select

from src.agents.stage_receipts import (
    commit_stage_receipt,
    load_stage_receipt,
    new_stage_receipt,
)
from src.bus.events import EventBus, publish_stage_event
from src.config import settings
from src.logging_config import logger
from src.markets.data_plane import (
    ANALYSIS_BAR_LIMIT,
    BACKTEST_BAR_LIMIT,
    MARKET_DATA_PAYLOAD_KEY,
    adapter_bar_metadata,
    build_market_data_bundle,
)
from src.markets.registry import MarketRegistry
from src.models.db import AgentMemo, StageReceipt, TradeSetupRecord, async_session
from src.models.schemas import EventType, PipelineStage, TradeEvent, TradeSetup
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

        receipt = await load_stage_receipt(
            event.trace_id, PipelineStage.ANALYZE, session_factory=async_session
        )
        if receipt is not None:
            if receipt.event_type is not None:
                await publish_stage_event(
                    self.bus,
                    trace_id=receipt.trace_id,
                    event_type=EventType(receipt.event_type),
                    stage=receipt.stage,
                    symbol=receipt.symbol,
                    market=receipt.market,
                    payload=receipt.payload or {},
                    memo=receipt.memo or "",
                )
            return

        legacy_receipt = await self._adopt_legacy_receipt(event)
        if legacy_receipt is not None:
            if legacy_receipt.event_type is not None:
                await publish_stage_event(
                    self.bus,
                    trace_id=legacy_receipt.trace_id,
                    event_type=EventType(legacy_receipt.event_type),
                    stage=legacy_receipt.stage,
                    symbol=legacy_receipt.symbol,
                    market=legacy_receipt.market,
                    payload=legacy_receipt.payload or {},
                    memo=legacy_receipt.memo or "",
                )
            return

        adapter = self.registry.get(event.market)
        universe = await adapter.get_universe()
        sector_map = {m.symbol: m.sector for m in universe}
        sector = event.payload.get("sector") or sector_map.get(event.symbol)

        try:
            raw_bars = await asyncio.wait_for(
                adapter.get_bars(event.symbol, timeframe="1H", limit=BACKTEST_BAR_LIMIT),
                timeout=15,
            )
            feed, adjustment = adapter_bar_metadata(adapter)
            bundle = build_market_data_bundle(
                raw_bars,
                trace_id=event.trace_id,
                symbol=event.symbol,
                timeframe="1H",
                feed=feed,
                adjustment=adjustment,
                requested_limit=BACKTEST_BAR_LIMIT,
            )
            # Calculate derived evidence once from the legacy scoring window.  It
            # travels with the raw 120-bar bundle for the technical and quant desks.
            bundle = bundle.with_analysis_tape()
            bars = bundle.newest_bars(ANALYSIS_BAR_LIMIT)
            shared_tape = bundle.tape.metrics if bundle.tape is not None else None
        except Exception as e:  # noqa: BLE001
            logger.warning("analyze_bars_unavailable", symbol=event.symbol, error=str(e))
            await self._record_data_rejection(event, str(e))
            return

        setup = self.engine.score(event.symbol, bars, sector=sector, tape=shared_tape)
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
        memo_text = (
            f"REJECTED: {rejection_reason}. {setup.memo}" if rejection_reason else setup.memo
        )
        memo = AgentMemo(
            trace_id=event.trace_id,
            stage=PipelineStage.ANALYZE.value,
            symbol=event.symbol,
            market=event.market.value,
            memo=memo_text,
            payload=payload,
        )
        handoff = {
            "setup": setup.model_dump(mode="json"),
            "total_score": total,
            MARKET_DATA_PAYLOAD_KEY: bundle.to_payload(),
        }
        receipt, created = await commit_stage_receipt(
            new_stage_receipt(
                event,
                stage=PipelineStage.ANALYZE,
                event_type=None if rejection_reason else EventType.SETUP_SCORED,
                payload=payload if rejection_reason else handoff,
                memo=memo_text,
            ),
            records=[record, memo],
            session_factory=async_session,
        )

        if receipt.event_type is None:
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

        if created:
            self.setup_count += 1
        await publish_stage_event(
            self.bus,
            trace_id=receipt.trace_id,
            event_type=EventType(receipt.event_type),
            stage=receipt.stage,
            symbol=receipt.symbol,
            market=receipt.market,
            payload=receipt.payload or {},
            memo=receipt.memo or "",
        )
        logger.info("setup_scored", symbol=event.symbol, score=total, direction=setup.direction.value)

    async def _adopt_legacy_receipt(self, event: TradeEvent) -> StageReceipt | None:
        """Turn complete pre-receipt evidence into its missing durable handoff.

        No legacy rows means this is a new candidate. Any incomplete or ambiguous
        legacy set is exceptional so the input remains pending instead of being
        acknowledged without a handoff or retried into the setup uniqueness key.
        """
        async with async_session() as session:
            records = await self._legacy_rows(
                session,
                select(TradeSetupRecord)
                .where(TradeSetupRecord.trace_id == event.trace_id)
                .limit(2),
            )
            memos = await self._legacy_rows(
                session,
                select(AgentMemo)
                .where(
                    AgentMemo.trace_id == event.trace_id,
                    AgentMemo.stage == PipelineStage.ANALYZE.value,
                )
                .limit(2),
            )

        if not records and not memos:
            return None
        if len(memos) != 1 or len(records) > 1:
            raise ValueError("Incomplete or ambiguous legacy Analyze evidence")

        memo = memos[0]
        try:
            if not isinstance(memo, AgentMemo):
                raise TypeError("Unexpected legacy Analyze memo")
            if (
                memo.trace_id != event.trace_id
                or memo.symbol != event.symbol
                or memo.market != event.market.value
            ):
                raise ValueError("Legacy Analyze identity mismatch")
            payload = memo.payload
            if not isinstance(payload, dict):
                raise TypeError("Legacy Analyze payload must be an object")
            sector = self._legacy_sector(event, payload)

            if not records:
                # Data failures never had a TradeSetupRecord. Their complete memo
                # is nevertheless sufficient for a terminal, non-publishing receipt.
                required = {"status", "rejection_reason", "timeframe"}
                if not required.issubset(payload):
                    raise ValueError("Legacy Analyze data rejection is incomplete")
                status = payload["status"]
                reason = payload["rejection_reason"]
                if (
                    status != "data_rejected"
                    or not isinstance(reason, str)
                    or not reason.strip()
                    or payload["timeframe"] != "1H"
                ):
                    raise ValueError("Invalid memo-only legacy Analyze evidence")
                event_type = None
                receipt_payload = dict(payload)
            else:
                record = records[0]
                if not isinstance(record, TradeSetupRecord):
                    raise TypeError("Unexpected legacy Analyze record")
                if (
                    record.trace_id != event.trace_id
                    or record.symbol != event.symbol
                    or record.market != event.market.value
                ):
                    raise ValueError("Legacy Analyze identity mismatch")
                required = {
                    "scores",
                    "levels",
                    "direction",
                    "total_score",
                    "context",
                    "status",
                    "rejection_reason",
                }
                if not required.issubset(payload):
                    raise ValueError("Legacy Analyze payload is incomplete")
                if record.status != payload["status"] or record.direction != payload["direction"]:
                    raise ValueError("Legacy Analyze decision mismatch")

                numeric = (
                    payload["total_score"],
                    record.total_score,
                    record.entry,
                    record.stop,
                    record.target,
                )
                if any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    for value in numeric
                ):
                    raise ValueError("Legacy Analyze numbers must be finite")
                if not math.isclose(
                    float(payload["total_score"]), record.total_score, rel_tol=0, abs_tol=1e-9
                ):
                    raise ValueError("Legacy Analyze total score mismatch")

                status = payload["status"]
                rejection_reason = payload["rejection_reason"]
                if status not in {"scored", "no_setup", "below_threshold"}:
                    raise ValueError("Unknown legacy Analyze status")
                if status == "scored" and sector is None:
                    raise ValueError("Legacy Analyze resolved sector is unavailable")
                confidence = (
                    "high" if record.total_score >= 80
                    else "medium" if record.total_score >= 60
                    else "low"
                )
                if "confidence" in payload and payload["confidence"] != confidence:
                    raise ValueError("Legacy Analyze confidence mismatch")
                setup = TradeSetup(
                    symbol=record.symbol,
                    market=record.market,
                    direction=payload["direction"],
                    scores=payload["scores"],
                    levels=payload["levels"],
                    sector=sector,
                    confidence=confidence,
                    memo=memo.memo,
                    context=payload["context"],
                )
                if setup.scores.model_dump() != record.scores:
                    raise ValueError("Legacy Analyze factor scores mismatch")
                if not math.isclose(
                    setup.scores.total, record.total_score, rel_tol=0, abs_tol=1e-9
                ):
                    raise ValueError("Legacy Analyze factor total mismatch")
                if any(not math.isfinite(value) for value in setup.scores.model_dump().values()):
                    raise ValueError("Legacy Analyze factor scores must be finite")
                levels = setup.levels
                if levels.timeframe != record.timeframe or any(
                    not math.isclose(stored, durable, rel_tol=0, abs_tol=1e-9)
                    for stored, durable in (
                        (levels.entry, record.entry),
                        (levels.stop, record.stop),
                        (levels.target, record.target),
                    )
                ):
                    raise ValueError("Legacy Analyze levels mismatch")

                if status == "scored":
                    if rejection_reason is not None:
                        raise ValueError("Accepted legacy Analyze evidence has a rejection")
                    handoff = {
                        "setup": setup.model_dump(mode="json"),
                        "total_score": record.total_score,
                    }
                    if event.payload.get(MARKET_DATA_PAYLOAD_KEY) is not None:
                        handoff[MARKET_DATA_PAYLOAD_KEY] = event.payload[MARKET_DATA_PAYLOAD_KEY]
                    event_type = EventType.SETUP_SCORED
                    receipt_payload = handoff
                else:
                    if not isinstance(rejection_reason, str) or not rejection_reason.strip():
                        raise ValueError("Rejected legacy Analyze evidence needs its reason")
                    event_type = None
                    receipt_payload = dict(payload)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid legacy Analyze evidence") from exc

        receipt, _created = await commit_stage_receipt(
            new_stage_receipt(
                event,
                stage=PipelineStage.ANALYZE,
                event_type=event_type,
                payload=receipt_payload,
                memo=memo.memo,
            ),
            session_factory=async_session,
        )
        logger.info("legacy_analyze_receipt_adopted", trace_id=event.trace_id, status=status)
        return receipt

    @staticmethod
    def _legacy_sector(event: TradeEvent, payload: dict) -> str | None:
        """Validate every present sector; absence alone produces no value."""
        incoming_present = "sector" in event.payload
        stored_present = "sector" in payload
        incoming = event.payload["sector"] if incoming_present else None
        stored = payload["sector"] if stored_present else None
        for present, sector in ((incoming_present, incoming), (stored_present, stored)):
            if present and (not isinstance(sector, str) or not sector.strip()):
                raise ValueError("Legacy Analyze sector must be a non-empty string")
        if incoming_present and stored_present and incoming != stored:
            raise ValueError("Legacy Analyze sector mismatch")
        return incoming if incoming_present else stored

    @staticmethod
    async def _legacy_rows(session, query) -> list:
        result = await session.execute(query)
        rows = result.scalars()
        all_rows = getattr(rows, "all", None)
        if callable(all_rows):
            return list(all_rows())
        # Small legacy session doubles sometimes expose only first().
        first = getattr(rows, "first", None)
        value = first() if callable(first) else None
        return [value] if value is not None else []

    async def _record_data_rejection(self, event: TradeEvent, reason: str) -> None:
        """Persist a terminal data failure without inventing setup levels."""
        reason = reason[:500]
        payload = {
            "status": "data_rejected",
            "rejection_reason": reason,
            "timeframe": "1H",
        }
        memo = AgentMemo(
            trace_id=event.trace_id,
            stage=PipelineStage.ANALYZE.value,
            symbol=event.symbol,
            market=event.market.value,
            memo=f"REJECTED: current analysis data unavailable. {reason}",
            payload=payload,
        )
        await commit_stage_receipt(
            new_stage_receipt(
                event,
                stage=PipelineStage.ANALYZE,
                event_type=None,
                payload=payload,
                memo=memo.memo,
            ),
            records=[memo],
            session_factory=async_session,
        )
