import asyncio
import hashlib
import json
import math
from datetime import UTC, datetime, timedelta

from sqlalchemy import select

from src.agents.risk import release_daily_risk, resize_daily_risk
from src.bus.events import EventBus, publish_stage_event
from src.config import settings
from src.logging_config import logger
from src.markets.alpaca.adapter import TERMINAL_ORDER_STATUSES, AlpacaAdapter
from src.markets.alpaca.sessions import MarketSession
from src.markets.registry import MarketRegistry
from src.models.db import AgentMemo, ExecutionIntent, TradeRecord, async_session
from src.models.schemas import (
    EventType,
    MarketType,
    OrderRequest,
    OrderResult,
    PipelineStage,
    TradeDirection,
    TradeEvent,
)
from src.scoring.levels import levels_are_sane, rebase_levels

RECOVERABLE_INTENT_STATUSES = (
    "approved",
    "submitting",
    "uncertain",
    "fill_received",
    "protection_failed",
)
PROTECTION_CONFIRMATION_ATTEMPTS = 3
PROTECTION_CONFIRMATION_INTERVAL_SECONDS = 0.5


class ExecuteAgent:
    """Idempotent paper execution with durable intents and broker recovery."""

    def __init__(self, registry: MarketRegistry, bus: EventBus) -> None:
        self.registry = registry
        self.bus = bus

    async def handle(self, event: TradeEvent) -> None:
        if event.event_type != EventType.COMMITTEE_GO:
            return

        # Duplicate delivery must not trigger broker reads or release an active
        # reservation before the durable intent has been inspected.
        async with async_session() as session:
            existing = await session.execute(
                select(ExecutionIntent).where(ExecutionIntent.trace_id == event.trace_id)
            )
            if existing.scalars().first():
                logger.info("execute_duplicate_intent", symbol=event.symbol)
                return

        setup = event.payload.get("setup", {})
        risk = event.payload.get("risk", {})
        levels = setup.get("levels", {})
        direction = setup.get("direction", "LONG")
        allocation = event.payload.get("capital_allocation_pct", 1.0)
        decision = event.payload.get("decision")

        # Defense-in-depth for malformed or pre-schema queued events. Recovery of
        # an already-submitted intent remains separate and is never blocked here.
        if (
            not isinstance(decision, dict)
            or decision.get("decision") != "GO"
            or decision.get("entry_confirmed") is not True
        ):
            logger.warning("execute_blocked", symbol=event.symbol, reason="entry_confirmation_missing")
            await self._reject_before_intent(event, "entry_confirmation_missing")
            return
        if not self._committee_approval_is_fresh(event):
            logger.warning("execute_blocked", symbol=event.symbol, reason="committee_approval_stale")
            await self._reject_before_intent(event, "committee_approval_stale")
            return

        if not self._validate_execution(risk, levels, allocation, direction):
            logger.warning("execute_blocked", symbol=event.symbol, reason="validation_failed")
            await release_daily_risk(event.trace_id, async_session)
            return

        approved_size = float(risk.get("position_size", 0))
        allocated_size = approved_size * allocation
        # The committee may reduce but never increase the approved whole-share
        # size. A fraction below one share is rejected, never rounded up.
        position_size = float(max(0, math.floor(allocated_size + 1e-9)))
        entry = float(levels["entry"])
        if position_size < 1 or position_size * entry + 1e-9 < settings.min_position_notional:
            logger.warning("execute_zero_or_dust_size", symbol=event.symbol, size=position_size)
            await release_daily_risk(event.trace_id, async_session)
            return

        adapter = self.registry.get(event.market)
        try:
            open_positions = await adapter.get_positions()
        except Exception as exc:  # noqa: BLE001
            logger.error("execute_positions_unavailable", symbol=event.symbol, error=str(exc))
            await release_daily_risk(event.trace_id, async_session)
            return
        if any(getattr(p, "symbol", "").upper() == event.symbol.upper() for p in open_positions):
            logger.warning("execute_blocked", symbol=event.symbol, reason="already_holding")
            await release_daily_risk(event.trace_id, async_session)
            return

        pre_submit_quote = None
        if settings.order_submission_enabled:
            try:
                quote = await adapter.get_quote(event.symbol)
                executable = self._validate_execution_quote(quote, event.symbol, direction)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "execute_blocked",
                    symbol=event.symbol,
                    reason="execution_quote_not_fresh",
                    error=str(exc)[:500],
                )
                await self._reject_before_intent(
                    event, "execution_quote_not_fresh", str(exc)[:500]
                )
                return
            if not levels_are_sane(
                direction,
                executable,
                float(levels.get("stop") or 0),
                float(levels.get("target") or 0),
            ):
                detail = "Fresh executable price has crossed the original stop or target"
                logger.warning(
                    "execute_blocked", symbol=event.symbol, reason="execution_setup_invalidated"
                )
                await self._reject_before_intent(event, "execution_setup_invalidated", detail)
                return
            pre_submit_quote = quote.model_dump(mode="json")

        client_order_id = self._client_order_id(event.trace_id)
        order = OrderRequest(
            symbol=event.symbol,
            market=event.market,
            direction=TradeDirection(direction),
            quantity=position_size,
            stop_price=levels.get("stop"),
            limit_price=None,
            reference_price=levels.get("entry"),
            client_order_id=client_order_id,
        )
        try:
            execution_session = await self._execution_session(adapter)
        except Exception as exc:  # noqa: BLE001
            logger.error("execute_session_unavailable", symbol=event.symbol, error=str(exc))
            await release_daily_risk(event.trace_id, async_session)
            return
        request = {
            "event": event.model_dump(mode="json"),
            "order": order.model_dump(mode="json"),
            "session": execution_session,
            "pre_submit_quote": pre_submit_quote,
        }

        blocked = False
        async with async_session() as session:
            existing = await session.execute(
                select(ExecutionIntent).where(ExecutionIntent.trace_id == event.trace_id)
            )
            intent = existing.scalars().first()
            if intent:
                logger.info("execute_duplicate_intent", symbol=event.symbol, status=intent.status)
                return
            blocking_trade = await session.execute(
                select(TradeRecord).where(
                    TradeRecord.symbol == event.symbol,
                    TradeRecord.status.in_(("open", "reconcile")),
                )
            )
            if blocking_trade.scalars().first():
                blocked = True
                logger.warning("execute_blocked", symbol=event.symbol, reason="open_trade_in_db")
            else:
                intent = ExecutionIntent(
                    trace_id=event.trace_id,
                    client_order_id=client_order_id,
                    symbol=event.symbol,
                    market=event.market.value,
                    direction=direction,
                    quantity=position_size,
                    request=request,
                    status="approved",
                )
                session.add(intent)
                await session.commit()

        if blocked:
            await release_daily_risk(event.trace_id, async_session)
            return

        if position_size < approved_size:
            allocation_ratio = position_size / approved_size
            resized = await resize_daily_risk(
                event.trace_id,
                float(risk.get("risk_pct", 0)) * allocation_ratio,
                float(risk.get("risk_amount", 0)) * allocation_ratio,
                async_session,
            )
            if not resized:
                await self._set_intent_status(
                    intent,
                    "rejected",
                    error="Daily risk reservation could not match the allocated size",
                )
                await release_daily_risk(event.trace_id, async_session)
                return

        if not settings.order_submission_enabled:
            await self._set_intent_status(intent, "shadow", result={"reason": "shadow_mode"})
            logger.info("execute_shadow_intent", symbol=event.symbol, client_order_id=client_order_id)
            return

        await self._set_intent_status(intent, "submitting", submitted=True)
        result = await adapter.place_order(order)
        result_status = (
            "fill_received"
            if (
                result.status == "filled"
                and result.filled_price
                and result.filled_qty
                and result.filled_at
            )
            else "uncertain"
            if result.status in {"failed", "filled"} or bool(result.filled_qty)
            else "rejected"
        )
        await self._set_intent_status(
            intent,
            result_status,
            result=result.model_dump(mode="json"),
            broker_order_id=result.order_id,
            error=None if result_status == "fill_received" else f"Broker status: {result.status}",
        )

        if result_status == "rejected":
            await release_daily_risk(event.trace_id, async_session)
            return

        if result_status != "fill_received":
            if result.status == "failed" or result.filled_qty:
                cleanup = await adapter.close_position(event.symbol)
                await self._set_intent_status(
                    intent,
                    "uncertain",
                    result={
                        "entry": result.model_dump(mode="json"),
                        "cleanup": cleanup.model_dump(mode="json"),
                    },
                    error="Ambiguous entry requires broker/fill reconciliation",
                )
                logger.error(
                    "execute_uncertain_entry_cleanup",
                    symbol=event.symbol,
                    filled_qty=result.filled_qty,
                    cleanup_status=cleanup.status,
                )
            return

        await self._record_fill(intent, result)

    async def _record_fill(self, intent: ExecutionIntent, result: OrderResult) -> bool:
        """Persist a real fill only after actual-fill levels and protection reconcile."""
        if not result.filled_price or not result.filled_qty or not result.filled_at:
            event = TradeEvent.model_validate(intent.request["event"])
            adapter = self.registry.get(event.market)
            cleanup = await adapter.close_position(event.symbol)
            await self._set_intent_status(
                intent,
                "uncertain",
                result={
                    "entry": result.model_dump(mode="json"),
                    "cleanup": cleanup.model_dump(mode="json"),
                },
                error="Terminal fill lacks price, quantity, or timestamp; cleanup requested",
            )
            return False
        event = TradeEvent.model_validate(intent.request["event"])
        setup = event.payload.get("setup", {})
        levels = setup.get("levels", {})
        direction = intent.direction
        entry_price = result.filled_price
        filled_quantity = result.filled_qty
        filled_at = result.filled_at
        if filled_at.tzinfo is not None:
            filled_at = filled_at.astimezone(UTC).replace(tzinfo=None)
        stop, target = rebase_levels(
            direction,
            entry_price,
            levels.get("entry") or entry_price,
            levels.get("stop") or 0,
            levels.get("target") or 0,
            settings.min_risk_reward,
        )
        session_name = intent.request.get("session") or MarketSession.REGULAR.value
        protection = "broker_stop" if session_name == MarketSession.REGULAR.value else "software"
        protection_ok = levels_are_sane(direction, entry_price, stop, target)
        adapter = self.registry.get(event.market)
        if protection_ok and protection == "broker_stop":
            # Alpaca can activate an attached stop just after the parent fill is
            # returned. Allow one second for that already-submitted leg to appear;
            # never retry the entry or leave an unconfirmed position open.
            for attempt in range(PROTECTION_CONFIRMATION_ATTEMPTS):
                protection_ok = await adapter.reconcile_protective_stop(
                    event.symbol, TradeDirection(direction), filled_quantity, stop
                )
                if protection_ok:
                    break
                if attempt + 1 < PROTECTION_CONFIRMATION_ATTEMPTS:
                    await asyncio.sleep(PROTECTION_CONFIRMATION_INTERVAL_SECONDS)

        async with async_session() as db:
            existing = await db.execute(select(TradeRecord).where(TradeRecord.trace_id == event.trace_id))
            trade = existing.scalars().first()
            if trade:
                await self._set_intent_status(
                    intent, "filled" if trade.status == "open" else trade.status,
                    broker_order_id=result.order_id,
                )
                return trade.status == "open"

            trade = TradeRecord(
                trace_id=event.trace_id,
                symbol=event.symbol,
                market=event.market.value,
                direction=direction,
                entry_price=entry_price,
                stop_loss=stop,
                target_price=target,
                quantity=filled_quantity,
                initial_quantity=filled_quantity,
                status="open" if protection_ok else "reconcile",
                opened_at=filled_at,
                broker_order_id=result.order_id,
                client_order_id=intent.client_order_id,
                sector=setup.get("sector"),
                protection=protection if protection_ok else "unresolved",
                reconciliation_status=None if protection_ok else "protection_or_levels_failed",
                close_reason=None if protection_ok else "protection_failed",
                strategy_version=settings.strategy_version,
                config_fingerprint=self._config_fingerprint(event),
                realized_pnl=0.0,
                fees=0.0,
            )
            db.add(trade)
            memo = AgentMemo(
                trace_id=event.trace_id,
                stage=PipelineStage.EXECUTE.value,
                symbol=event.symbol,
                market=event.market.value,
                memo=(
                    f"Paper fill recorded: {direction} {filled_quantity:.4f} @ {entry_price:.4f}; "
                    f"protection={trade.protection}"
                ),
                payload={
                    "order": result.model_dump(mode="json"),
                    "mode": settings.trading_mode,
                    "status": trade.status,
                    "strategy_version": settings.strategy_version,
                },
            )
            db.add(memo)
            intent_row = await db.execute(
                select(ExecutionIntent).where(ExecutionIntent.trace_id == intent.trace_id)
            )
            stored_intent = intent_row.scalars().first()
            if stored_intent:
                stored_intent.status = trade.status if protection_ok else "protection_failed"
                stored_intent.broker_order_id = result.order_id
                stored_intent.result = result.model_dump(mode="json")
                stored_intent.error = None if protection_ok else "Protection did not reconcile"
            await db.commit()

        if not protection_ok:
            logger.error("execute_protection_failed_flattening", symbol=event.symbol)
            cleanup = await adapter.close_position(event.symbol)
            async with async_session() as db:
                stored = await db.execute(select(TradeRecord).where(TradeRecord.trace_id == event.trace_id))
                trade = stored.scalars().first()
                if trade:
                    trade.reconciliation_status = f"protection_cleanup_{cleanup.status}"
                    stored_intent = (
                        await db.execute(
                            select(ExecutionIntent).where(ExecutionIntent.trace_id == intent.trace_id)
                        )
                    ).scalars().first()
                    if stored_intent:
                        stored_intent.result = {
                            "entry": result.model_dump(mode="json"),
                            "cleanup": cleanup.model_dump(mode="json"),
                        }
                    await db.commit()
            return False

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
                    "opened_at": filled_at.isoformat(),
                    "protection": protection,
                    "strategy_version": settings.strategy_version,
                },
            },
            memo=f"Trade opened: {event.symbol} {direction} @ {entry_price}",
        )
        logger.info("trade_opened", symbol=event.symbol, entry=entry_price, size=filled_quantity)
        return True

    async def recover(self) -> int:
        """Recover ambiguous intents without ever blindly resubmitting an order."""
        recovered = 0
        async with async_session() as db:
            rows = await db.execute(
                select(ExecutionIntent).where(
                    ExecutionIntent.status.in_(RECOVERABLE_INTENT_STATUSES)
                )
            )
            intents = rows.scalars().all()

        for intent in intents:
            adapter = self.registry.get(MarketType(intent.market))
            try:
                data = await adapter.get_order_by_client_order_id(intent.client_order_id)
                if data is None:
                    # No stale signal is resubmitted. Cancel/flatten anything that
                    # may exist and leave a durable rejected/recovery outcome.
                    cleanup = None
                    if intent.status != "approved":
                        cleanup = await adapter.close_position(intent.symbol)
                    recovery_status = "rejected" if intent.status == "approved" else "uncertain"
                    await self._set_intent_status(
                        intent,
                        recovery_status,
                        result={"cleanup": cleanup.model_dump(mode="json") if cleanup else None},
                        error="No broker order found for durable client ID",
                    )
                    if recovery_status == "rejected":
                        await release_daily_risk(intent.trace_id, async_session)
                    continue
                order = OrderRequest.model_validate(intent.request["order"])
                if data.get("status") not in TERMINAL_ORDER_STATUSES:
                    data = await adapter._cancel_and_fetch(data.get("id"), data)
                result = adapter._entry_result(order, data)
                await self._set_intent_status(
                    intent,
                    "fill_received" if result.status == "filled" else "uncertain",
                    result=result.model_dump(mode="json"),
                    broker_order_id=result.order_id,
                )
                if result.status == "filled":
                    if await self._record_fill(intent, result):
                        recovered += 1
                elif (
                    result.status == "failed"
                    or result.filled_qty
                    or data.get("status") not in TERMINAL_ORDER_STATUSES
                ):
                    cleanup = await adapter.close_position(intent.symbol)
                    await self._set_intent_status(
                        intent,
                        "uncertain",
                        result={"cleanup": cleanup.model_dump(mode="json")},
                        error="Recovery cleanup requires fill reconciliation",
                    )
                else:
                    await self._set_intent_status(intent, "rejected")
                    await release_daily_risk(intent.trace_id, async_session)
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "execution_recovery_failed",
                    symbol=intent.symbol,
                    client_order_id=intent.client_order_id,
                    error=str(exc),
                )
                await self._set_intent_status(intent, "uncertain", error=str(exc))
        return recovered

    async def _set_intent_status(
        self,
        intent: ExecutionIntent,
        status: str,
        result: dict | None = None,
        broker_order_id: str | None = None,
        error: str | None = None,
        submitted: bool = False,
    ) -> None:
        async with async_session() as db:
            row = await db.execute(select(ExecutionIntent).where(ExecutionIntent.trace_id == intent.trace_id))
            stored = row.scalars().first()
            if not stored:
                return
            stored.status = status
            if result is not None:
                stored.result = result
            if broker_order_id and not broker_order_id.startswith(("rejected-", "uncertain-")):
                stored.broker_order_id = broker_order_id
            stored.error = error
            now = datetime.now(UTC).replace(tzinfo=None)
            if submitted:
                stored.submitted_at = now
            stored.updated_at = now
            await db.commit()
        intent.status = status
        if result is not None:
            intent.result = result
        intent.error = error

    async def _reject_before_intent(
        self, event: TradeEvent, reason: str, detail: str | None = None
    ) -> None:
        """Leave one durable rejection without creating an order or intent."""
        async with async_session() as session:
            rows = await session.execute(
                select(AgentMemo).where(
                    AgentMemo.trace_id == event.trace_id,
                    AgentMemo.stage == PipelineStage.EXECUTE.value,
                )
            )
            memos = rows.scalars().all()
            if not any((memo.payload or {}).get("rejection_reason") == reason for memo in memos):
                session.add(
                    AgentMemo(
                        trace_id=event.trace_id,
                        stage=PipelineStage.EXECUTE.value,
                        symbol=event.symbol,
                        market=event.market.value,
                        memo=f"Execution rejected before intent: {reason}. No order was submitted.",
                        payload={
                            "status": "rejected",
                            "rejection_reason": reason,
                            "detail": detail,
                            "mode": settings.trading_mode,
                            "strategy_version": settings.strategy_version,
                        },
                    )
                )
                await session.commit()
        await release_daily_risk(event.trace_id, async_session)

    @staticmethod
    def _committee_approval_is_fresh(event: TradeEvent) -> bool:
        """Do not execute an approval that waited beyond the market-data envelope."""
        timestamp = event.timestamp
        if timestamp.tzinfo is None:
            # TradeEvent's legacy/default timestamp is UTC from datetime.utcnow().
            timestamp = timestamp.replace(tzinfo=UTC)
        else:
            timestamp = timestamp.astimezone(UTC)
        age = datetime.now(UTC) - timestamp
        return -timedelta(minutes=5) <= age <= timedelta(
            seconds=settings.quote_max_age_seconds
        )

    @staticmethod
    def _validate_execution_quote(quote, symbol: str, direction: str) -> float:
        """Independently verify and return the fresh executable-side entry price."""
        if getattr(quote, "symbol", "").upper() != symbol.upper():
            raise ValueError("Execution quote symbol mismatch")
        timestamp = getattr(quote, "timestamp", None)
        if timestamp is None or timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("Execution quote timestamp must include a timezone")
        timestamp = timestamp.astimezone(UTC)
        age = datetime.now(UTC) - timestamp
        if age > timedelta(seconds=settings.quote_max_age_seconds) or age < -timedelta(minutes=5):
            raise ValueError("Stale or future-dated execution quote")
        try:
            bid = float(quote.bid)
            ask = float(quote.ask)
        except (TypeError, ValueError) as exc:
            raise ValueError("Execution quote requires valid bid and ask") from exc
        if (
            not math.isfinite(bid)
            or not math.isfinite(ask)
            or bid <= 0
            or ask <= 0
            or ask < bid
        ):
            raise ValueError("Execution quote has invalid bid/ask geometry")
        executable = ask if direction.upper() != "SHORT" else bid
        if not math.isfinite(executable) or executable <= 0:
            raise ValueError("Executable entry price is unavailable")
        return executable

    @staticmethod
    async def _execution_session(adapter) -> str:
        if isinstance(adapter, AlpacaAdapter):
            session = await adapter.trading_session()
            if session is MarketSession.CLOSED:
                raise RuntimeError("Cannot create an execution intent while the market is closed")
            return session.value
        return MarketSession.REGULAR.value

    @staticmethod
    def _client_order_id(trace_id: str) -> str:
        return "ait-" + hashlib.sha256(trace_id.encode("utf-8")).hexdigest()[:32]

    @staticmethod
    def _config_fingerprint(event: TradeEvent) -> str:
        payload = {
            "strategy_version": settings.strategy_version,
            "setup": event.payload.get("setup"),
            "risk": event.payload.get("risk"),
            "risk_per_trade": settings.risk_per_trade,
            "daily_risk_limit": settings.daily_risk_limit,
            "max_exposure": settings.max_exposure,
            "max_position_exposure": settings.max_position_exposure,
            "min_risk_reward": settings.min_risk_reward,
            "target_min_hold_seconds": settings.target_min_hold_seconds,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()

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
        return not (isinstance(position_size, bool) or not isinstance(position_size, (int, float)) or not math.isfinite(position_size) or position_size <= 0)
