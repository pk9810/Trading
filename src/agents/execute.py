import math

from sqlalchemy import select

from src.bus.events import EventBus, publish_stage_event
from src.config import settings
from src.logging_config import logger
from src.markets.registry import MarketRegistry
from src.models.db import AgentMemo, TradeRecord, async_session
from src.models.schemas import (
    EventType,
    OrderRequest,
    PipelineStage,
    TradeDirection,
    TradeEvent,
)
from src.scoring.levels import levels_are_sane, rebase_levels


class ExecuteAgent:
    """Places paper trades through broker adapters."""

    def __init__(self, registry: MarketRegistry, bus: EventBus) -> None:
        self.registry = registry
        self.bus = bus

    async def handle(self, event: TradeEvent) -> None:
        if event.event_type != EventType.COMMITTEE_GO:
            return

        setup = event.payload.get("setup", {})
        risk = event.payload.get("risk", {})
        levels = setup.get("levels", {})
        direction = setup.get("direction", "LONG")
        allocation = event.payload.get("capital_allocation_pct", 1.0)

        if not self._validate_execution(risk, levels, allocation, direction):
            logger.warning("execute_blocked", symbol=event.symbol, reason="validation_failed")
            return

        position_size = risk.get("position_size", 0) * allocation
        if position_size <= 0:
            logger.warning("execute_zero_size", symbol=event.symbol)
            return

        adapter = self.registry.get(event.market)
        try:
            open_positions = await adapter.get_positions()
        except Exception:
            open_positions = []
        if any(getattr(p, "symbol", "").upper() == event.symbol.upper() for p in open_positions):
            logger.warning("execute_blocked", symbol=event.symbol, reason="already_holding")
            return

        async with async_session() as session:
            existing = await session.execute(
                select(TradeRecord).where(
                    TradeRecord.symbol == event.symbol,
                    TradeRecord.status == "open",
                )
            )
            if existing.scalars().first():
                logger.warning("execute_blocked", symbol=event.symbol, reason="open_trade_in_db")
                return

        # Stop only on the broker. Take-profit is software-side so a worse fill
        # cannot fire an inverted limit sell into the spread.
        order = OrderRequest(
            symbol=event.symbol,
            market=event.market,
            direction=TradeDirection(direction),
            quantity=position_size,
            stop_price=levels.get("stop"),
            limit_price=None,
            reference_price=levels.get("entry"),
        )

        result = await adapter.place_order(order)
        if result.status != "filled" or not result.filled_price or not result.filled_qty:
            logger.warning(
                "execute_not_filled",
                symbol=event.symbol,
                status=result.status,
                order_id=result.order_id,
            )
            if result.status == "failed" or result.filled_qty:
                # An unconfirmed cancellation can later fill even when the
                # latest broker response has filled_qty=0. Reconcile the symbol
                # rather than leaving a live order or untracked partial position.
                cleanup = await adapter.close_position(event.symbol)
                logger.error(
                    "execute_uncertain_entry_cleanup",
                    symbol=event.symbol,
                    filled_qty=result.filled_qty,
                    cleanup_status=cleanup.status,
                )
            return

        entry_price = result.filled_price
        filled_quantity = result.filled_qty
        stop, target = rebase_levels(
            direction,
            entry_price,
            levels.get("entry") or entry_price,
            levels.get("stop") or 0,
            levels.get("target") or 0,
            settings.min_risk_reward,
        )
        if not levels_are_sane(direction, entry_price, stop, target):
            logger.warning(
                "execute_levels_rebased_fallback",
                symbol=event.symbol,
                entry=entry_price,
                stop=stop,
                target=target,
            )

        async with async_session() as session:
            trade = TradeRecord(
                trace_id=event.trace_id,
                symbol=event.symbol,
                market=event.market.value,
                direction=direction,
                entry_price=entry_price,
                stop_loss=stop,
                target_price=target,
                quantity=filled_quantity,
                status="open",
            )
            session.add(trade)
            memo = AgentMemo(
                trace_id=event.trace_id,
                stage=PipelineStage.EXECUTE.value,
                symbol=event.symbol,
                market=event.market.value,
                memo=f"Paper trade opened: {direction} {filled_quantity:.2f} @ {entry_price:.4f}",
                payload={"order": result.model_dump(), "mode": settings.trading_mode},
            )
            session.add(memo)
            await session.commit()

        await publish_stage_event(
            self.bus,
            trace_id=event.trace_id,
            event_type=EventType.TRADE_OPENED,
            stage=PipelineStage.EXECUTE.value,
            symbol=event.symbol,
            market=event.market.value,
            payload={
                "trade": {
                    "entry": entry_price,
                    "stop": stop,
                    "target": target,
                    "quantity": filled_quantity,
                    "direction": direction,
                },
            },
            memo=f"Trade opened: {event.symbol} {direction} @ {entry_price}",
        )
        logger.info("trade_opened", symbol=event.symbol, entry=entry_price, size=filled_quantity)

    def _validate_execution(
        self, risk: dict, levels: dict, allocation: float, direction: str = "LONG"
    ) -> bool:
        if not risk.get("approved", False):
            return False
        if (
            isinstance(allocation, bool)
            or not isinstance(allocation, (int, float))
            or not math.isfinite(allocation)
            or allocation <= 0
            or allocation > 1.0
        ):
            return False
        stop = levels.get("stop")
        entry = levels.get("entry")
        target = levels.get("target")
        if not stop or not entry or not target:
            return False
        if abs(entry - stop) == 0:
            return False
        if not levels_are_sane(direction, entry, stop, target):
            return False
        reward = abs(target - entry)
        risk_dist = abs(entry - stop)
        if round(reward / risk_dist, 2) < round(settings.min_risk_reward, 2):
            return False
        position_size = risk.get("position_size", 0)
        if (
            isinstance(position_size, bool)
            or not isinstance(position_size, (int, float))
            or not math.isfinite(position_size)
            or position_size <= 0
        ):
            return False
        return True
