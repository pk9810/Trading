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
    BACKTEST_BAR_LIMIT,
    MARKET_DATA_PAYLOAD_KEY,
    MarketDataBundle,
    adapter_bar_metadata,
    build_market_data_bundle,
    load_market_data_bundle,
)
from src.markets.registry import MarketRegistry
from src.models.db import AgentMemo, StageReceipt, async_session
from src.models.schemas import BacktestResult, Bar, EventType, PipelineStage, TradeEvent

MIN_BACKTEST_SAMPLE_SIZE = 30


class BacktestAgent:
    """Validates setup on historical data before approval."""

    def __init__(self, registry: MarketRegistry, bus: EventBus) -> None:
        self.registry = registry
        self.bus = bus

    async def handle(self, event: TradeEvent) -> None:
        if event.event_type != EventType.ANALYSTS_READY:
            return

        receipt = await load_stage_receipt(
            event.trace_id, PipelineStage.BACKTEST, session_factory=async_session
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

        setup_data = event.payload.get("setup", {})
        levels = setup_data.get("levels", {})
        direction = setup_data.get("direction", "LONG")
        total_score = event.payload.get("total_score", 0)

        if total_score < settings.top_setup_score_threshold:
            reason = (
                f"Composite score {total_score} below required "
                f"{settings.top_setup_score_threshold}"
            )
            terminal_payload = {
                "status": "below_top_threshold",
                "rejection_reason": reason,
                "setup": setup_data,
                "total_score": total_score,
                "analysts": event.payload.get("analysts"),
            }
            if event.payload.get(MARKET_DATA_PAYLOAD_KEY) is not None:
                terminal_payload[MARKET_DATA_PAYLOAD_KEY] = event.payload[
                    MARKET_DATA_PAYLOAD_KEY
                ]
            receipt, _created = await commit_stage_receipt(
                new_stage_receipt(
                    event,
                    stage=PipelineStage.BACKTEST,
                    event_type=None,
                    payload=terminal_payload,
                    memo=f"Backtest skipped: {reason}",
                ),
                session_factory=async_session,
            )
            logger.info(
                "setup_below_top_threshold",
                symbol=event.symbol,
                score=total_score,
                floor=settings.top_setup_score_threshold,
            )
            # A competing writer may have completed a real backtest first. Publish
            # its winning handoff; this terminal decision itself never publishes.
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

        logger.info("backtest_started", symbol=event.symbol, score=total_score)
        adapter = self.registry.get(event.market)
        bars, bundle = await self._fetch_or_validate_bars(event, adapter)

        entry = levels.get("entry", 0)
        stop = levels.get("stop", 0)
        target = levels.get("target", 0)

        result = self._run_backtest(bars, entry, stop, target, direction)

        memo = AgentMemo(
            trace_id=event.trace_id,
            stage=PipelineStage.BACKTEST.value,
            symbol=event.symbol,
            market=event.market.value,
            memo=result.memo,
            payload=result.model_dump(),
        )

        event_type = EventType.BACKTEST_PASSED if result.passed else EventType.BACKTEST_FAILED
        event_payload = {
            "backtest": result.model_dump(),
            "setup": setup_data,
            "total_score": total_score,
            "analysts": event.payload.get("analysts"),
        }
        if bundle is not None:
            event_payload[MARKET_DATA_PAYLOAD_KEY] = bundle.to_payload()
        receipt, _created = await commit_stage_receipt(
            new_stage_receipt(
                event,
                stage=PipelineStage.BACKTEST,
                event_type=event_type,
                payload=event_payload,
                memo=result.memo,
            ),
            records=[memo],
            session_factory=async_session,
        )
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
        logger.info(
            "backtest_complete",
            symbol=event.symbol,
            passed=result.passed,
            win_rate=result.win_rate,
        )

    async def _adopt_legacy_receipt(self, event: TradeEvent) -> StageReceipt | None:
        """Restore a stored PASS/FAIL handoff without another historical run."""
        async with async_session() as session:
            memos = await self._legacy_rows(
                session,
                select(AgentMemo)
                .where(
                    AgentMemo.trace_id == event.trace_id,
                    AgentMemo.stage == PipelineStage.BACKTEST.value,
                )
                .limit(2),
            )
        if not memos:
            return None
        if len(memos) != 1:
            raise ValueError("Incomplete or ambiguous legacy Backtest evidence")

        memo = memos[0]
        try:
            if not isinstance(memo, AgentMemo):
                raise TypeError("Unexpected legacy Backtest row")
            if (
                memo.trace_id != event.trace_id
                or memo.symbol != event.symbol
                or memo.market != event.market.value
            ):
                raise ValueError("Legacy Backtest identity mismatch")
            payload = memo.payload
            required = set(BacktestResult.model_fields)
            if not isinstance(payload, dict) or not required.issubset(payload):
                raise ValueError("Legacy Backtest result is incomplete")
            if type(payload["passed"]) is not bool or type(payload["sample_size"]) is not int:
                raise TypeError("Legacy Backtest result types are invalid")
            if payload["sample_size"] < 0:
                raise ValueError("Legacy Backtest sample size is invalid")
            for field in ("win_rate", "expectancy", "max_drawdown", "avg_r"):
                value = payload[field]
                if value is not None and (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                ):
                    raise ValueError("Legacy Backtest metrics must be finite")
            result = BacktestResult.model_validate(payload)
            if result.memo != memo.memo:
                raise ValueError("Legacy Backtest memo mismatch")
            if result.passed and result.sample_size < MIN_BACKTEST_SAMPLE_SIZE:
                raise ValueError("Legacy Backtest PASS has insufficient history")
            # The production gate deliberately checks data integrity only. Any
            # measured performance field is therefore impossible legacy output,
            # not evidence that can be revived into a downstream handoff.
            performance_fields = ("win_rate", "expectancy", "max_drawdown", "avg_r")
            if any(payload[field] is not None for field in performance_fields):
                raise ValueError("Legacy Backtest contains invented performance metrics")
            outcome_memo = result.memo.upper()
            if (result.passed and "FAIL" in outcome_memo) or (
                not result.passed and "PASS" in outcome_memo
            ):
                raise ValueError("Legacy Backtest memo contradicts its outcome")

            event_payload = {
                "backtest": result.model_dump(),
                "setup": event.payload.get("setup", {}),
                "total_score": event.payload.get("total_score", 0),
                "analysts": event.payload.get("analysts"),
            }
            if event.payload.get(MARKET_DATA_PAYLOAD_KEY) is not None:
                event_payload[MARKET_DATA_PAYLOAD_KEY] = event.payload[MARKET_DATA_PAYLOAD_KEY]
            event_type = (
                EventType.BACKTEST_PASSED if result.passed else EventType.BACKTEST_FAILED
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid legacy Backtest evidence") from exc

        receipt, _created = await commit_stage_receipt(
            new_stage_receipt(
                event,
                stage=PipelineStage.BACKTEST,
                event_type=event_type,
                payload=event_payload,
                memo=memo.memo,
            ),
            session_factory=async_session,
        )
        logger.info(
            "legacy_backtest_receipt_adopted", trace_id=event.trace_id, passed=result.passed
        )
        return receipt

    @staticmethod
    async def _legacy_rows(session, query) -> list:
        result = await session.execute(query)
        rows = result.scalars()
        all_rows = getattr(rows, "all", None)
        if callable(all_rows):
            return list(all_rows())
        first = getattr(rows, "first", None)
        value = first() if callable(first) else None
        return [value] if value is not None else []

    async def _fetch_or_validate_bars(
        self, event: TradeEvent, adapter
    ) -> tuple[list[Bar], MarketDataBundle | None]:
        feed, adjustment = adapter_bar_metadata(adapter)
        try:
            bundle = load_market_data_bundle(
                event.payload.get(MARKET_DATA_PAYLOAD_KEY),
                trace_id=event.trace_id,
                symbol=event.symbol,
                timeframe="1H",
                feed=feed,
                adjustment=adjustment,
                # A Panel fallback deliberately contains only a newest-100 source
                # window.  Backtest must refetch rather than silently shorten its
                # historical gate; the normal Analyze bundle has limit=120.
                requested_limit=BACKTEST_BAR_LIMIT,
            )
            return bundle.bars, bundle
        except Exception as shared_error:
            logger.info(
                "backtest_market_data_refetch",
                symbol=event.symbol,
                error=str(shared_error),
            )

        try:
            raw_bars = await asyncio.wait_for(
                adapter.get_bars(event.symbol, timeframe="1H", limit=BACKTEST_BAR_LIMIT),
                timeout=20,
            )
            bundle = build_market_data_bundle(
                raw_bars,
                trace_id=event.trace_id,
                symbol=event.symbol,
                timeframe="1H",
                feed=feed,
                adjustment=adjustment,
                requested_limit=BACKTEST_BAR_LIMIT,
            )
            return bundle.bars, bundle
        except Exception as exc:  # noqa: BLE001
            logger.warning("backtest_bars_unavailable", symbol=event.symbol, error=str(exc))
            return [], None

    def _run_backtest(
        self, bars: list, entry: float, stop: float, target: float, direction: str
    ) -> BacktestResult:
        """Validate history only; this is deliberately not an expectancy test."""
        invalid_reason = None
        if len(bars) < MIN_BACKTEST_SAMPLE_SIZE:
            invalid_reason = "Insufficient real historical bars"
        else:
            previous = None
            for bar in bars:
                values = (bar.open, bar.high, bar.low, bar.close, bar.volume)
                if (
                    not all(math.isfinite(float(value)) for value in values)
                    or min(bar.open, bar.high, bar.low, bar.close) <= 0
                    or bar.volume < 0
                    or bar.high < max(bar.open, bar.close)
                    or bar.low > min(bar.open, bar.close)
                    or bar.high < bar.low
                    or bar.timestamp.tzinfo is None
                    or bar.timestamp.utcoffset() is None
                    or (previous is not None and bar.timestamp <= previous)
                ):
                    invalid_reason = "Malformed or non-chronological historical bars"
                    break
                previous = bar.timestamp

        passed = invalid_reason is None
        memo = (
            "Historical data integrity: PASS (not profitability or expectancy evidence). "
            "No win rate or expectancy is inferred; use the immutable offline "
            "event-driven replay for performance evidence."
            if passed
            else f"Historical data integrity: FAIL — {invalid_reason}"
        )
        return BacktestResult(
            passed=passed,
            sample_size=len(bars),
            memo=memo,
        )
