import asyncio
import hashlib
import json
import math
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select, text

from src.agents.risk import release_daily_risk, resize_daily_risk, sector_key
from src.agents.safety import (
    entry_halt_state,
    record_incident,
    resolve_incident,
    trade_date,
    unresolved_incidents,
)
from src.bus.events import EventBus, publish_stage_event
from src.config import settings
from src.logging_config import logger
from src.markets.alpaca.adapter import TERMINAL_ORDER_STATUSES, AlpacaAdapter
from src.markets.alpaca.sessions import MarketSession
from src.markets.registry import MarketRegistry
from src.models.db import (
    AgentMemo,
    ExecutionIntent,
    RecoveryIncident,
    RiskReservation,
    TradeRecord,
    async_session,
)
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
CLEANUP_RETRY_STATUSES = {"failed", "rejected", "canceled", "expired"}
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
        executable = entry
        entry_limit_price = None
        if settings.order_submission_enabled:
            try:
                quote = await adapter.get_quote(event.symbol)
                executable = self._validate_execution_quote(quote, event.symbol, direction)
                entry_limit_price = self._entry_limit_price(direction, entry)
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
            slippage_pct = self._adverse_slippage_pct(direction, entry, executable)
            if slippage_pct > settings.max_entry_slippage_pct + 1e-12:
                detail = (
                    f"Executable entry slippage {slippage_pct:.6f}% exceeds "
                    f"{settings.max_entry_slippage_pct:.6f}%"
                )
                logger.warning(
                    "execute_blocked", symbol=event.symbol, reason="execution_slippage_exceeded"
                )
                await self._reject_before_intent(event, "execution_slippage_exceeded", detail)
                return
            pre_submit_quote = quote.model_dump(mode="json")

        client_order_id = self._client_order_id(event.trace_id)
        order = OrderRequest(
            symbol=event.symbol,
            market=event.market,
            direction=TradeDirection(direction),
            quantity=position_size,
            stop_price=levels.get("stop"),
            entry_limit_price=entry_limit_price,
            limit_price=None,
            reference_price=entry,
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
            released = await release_daily_risk(event.trace_id, async_session)
            if not released:
                await self._set_intent_status(
                    intent,
                    "rejected",
                    error="Shadow intent could not release its live risk reservation",
                )
                await record_incident(
                    f"shadow:{event.trace_id}",
                    event.symbol,
                    event.market.value,
                    "shadow_accounting",
                    "Shadow reservation release failed; no broker order was submitted",
                    session_factory=async_session,
                )
                return
            await self._set_intent_status(intent, "shadow", result={"reason": "shadow_mode"})
            logger.info("execute_shadow_intent", symbol=event.symbol, client_order_id=client_order_id)
            return

        allowed, reason, detail = await self._final_submission_check(intent, adapter)
        if not allowed:
            logger.warning("execute_final_gate_blocked", symbol=event.symbol, reason=reason)
            await self._set_intent_status(
                intent,
                "rejected",
                result={"final_gate": {"reason": reason, "detail": detail}},
                error=detail,
            )
            await release_daily_risk(event.trace_id, async_session)
            return

        await self._set_intent_status(intent, "submitting", submitted=True)
        try:
            result = await adapter.place_order(order)
        except Exception as exc:  # noqa: BLE001
            await self._set_intent_status(intent, "uncertain", error=str(exc)[:500])
            await self._quarantine_intent(intent, "submission_exception", str(exc)[:500])
            return

        complete_fill = bool(
            result.status == "filled"
            and result.filled_price
            and result.filled_qty
            and result.filled_at
        )
        if complete_fill:
            await self._set_intent_status(
                intent,
                "fill_received",
                result=result.model_dump(mode="json"),
                broker_order_id=result.order_id,
            )
            await self._record_fill(intent, result)
            return

        clean_rejection = (
            result.status in {"rejected", "canceled", "expired"}
            and not result.filled_qty
            and not result.filled_price
        )
        result_status = "rejected" if clean_rejection else "uncertain"
        await self._set_intent_status(
            intent,
            result_status,
            result=result.model_dump(mode="json"),
            broker_order_id=result.order_id,
            error=None if clean_rejection else f"Broker status: {result.status}",
        )
        if clean_rejection:
            await release_daily_risk(event.trace_id, async_session)
            await resolve_incident(f"execution:{intent.trace_id}", session_factory=async_session)
            return

        # Never flatten a symbol after an ambiguous submission. The exact client
        # order is recovered continuously; any partial fill becomes an owned trade.
        await self._quarantine_intent(
            intent,
            "ambiguous_submission",
            f"Broker status {result.status}; exact order/fill recovery required",
        )

    async def _final_submission_check(self, intent: ExecutionIntent, adapter) -> tuple[bool, str, str]:
        """Serialize the last portfolio/risk decision with all other submissions."""
        try:
            async with async_session() as session, session.begin():
                bind = session.bind
                if bind is not None and bind.dialect.name == "postgresql":
                    await session.execute(text("SELECT pg_advisory_xact_lock(741852963)"))

                reservation = await session.scalar(
                    select(RiskReservation).where(RiskReservation.trace_id == intent.trace_id)
                )
                if (
                    reservation is None
                    or reservation.status != "reserved"
                    or reservation.trade_date != trade_date()
                    or not math.isfinite(reservation.risk_pct)
                    or not math.isfinite(reservation.risk_amount)
                    or reservation.risk_pct <= 0
                    or reservation.risk_amount <= 0
                ):
                    return False, "risk_reservation_inactive", "Active current-day risk budget is required"

                event = TradeEvent.model_validate(intent.request["event"])
                risk = event.payload.get("risk", {})
                for field in ("risk_pct", "risk_amount"):
                    supplied = risk.get(field)
                    if supplied is not None and (
                        isinstance(supplied, bool)
                        or not isinstance(supplied, (int, float))
                        or not math.isfinite(supplied)
                        or supplied <= 0
                        or abs(float(supplied) - float(getattr(reservation, field))) > 0.005
                    ):
                        return (
                            False,
                            "risk_reservation_mismatch",
                            f"Reserved {field} does not match approval",
                        )

                incidents = await unresolved_incidents(session)
                if incidents:
                    return False, "recovery_incident", f"{len(incidents)} unresolved recovery incident(s)"

                rows = await session.execute(
                    select(ExecutionIntent).where(
                        ExecutionIntent.status.in_(
                            ("approved", "submitting", "uncertain", "fill_received", "protection_failed")
                        )
                    )
                )
                pending = list(rows.scalars().all())
                if any(
                    row.trace_id != intent.trace_id and row.status in {"uncertain", "fill_received"}
                    for row in pending
                ):
                    return False, "pending_execution_recovery", "Another execution requires reconciliation"

                equity = await adapter.get_equity()
                positions = await adapter.get_positions()
                circuit = await entry_halt_state(equity, session)
                if circuit["halted"]:
                    return False, "entry_circuit_breaker", ",".join(circuit["reasons"])

                order = OrderRequest.model_validate(intent.request["order"])
                levels = event.payload.get("setup", {}).get("levels", {})
                required_risk = float(order.quantity) * abs(
                    float(levels.get("entry") or 0) - float(levels.get("stop") or 0)
                )
                if reservation.risk_amount + 0.005 < required_risk:
                    return False, "risk_reservation_too_small", "Reserved amount is below planned stop risk"

                used_risk = float(
                    await session.scalar(
                        select(func.coalesce(func.sum(RiskReservation.risk_pct), 0.0)).where(
                            RiskReservation.trade_date == trade_date(),
                            RiskReservation.status == "reserved",
                        )
                    )
                    or 0.0
                )
                if used_risk > settings.daily_risk_limit + 1e-12:
                    return False, "daily_risk_limit", "Persistent daily planned-risk budget is exhausted"

                actual_exposure = 0.0
                actual_symbols = set()
                sector_counts = {}
                for position in positions:
                    symbol = str(getattr(position, "symbol", "")).upper()
                    quantity = float(getattr(position, "quantity", 0))
                    price = float(getattr(position, "current_price", 0))
                    if (
                        not symbol
                        or not math.isfinite(quantity)
                        or not math.isfinite(price)
                        or quantity <= 0
                        or price <= 0
                    ):
                        return False, "broker_position_invalid", "Broker positions contain invalid values"
                    if symbol == intent.symbol.upper():
                        return False, "already_holding", f"Broker already holds {intent.symbol}"
                    actual_symbols.add(symbol)
                    actual_exposure += quantity * price
                    sector = sector_key(getattr(position, "sector", None))
                    if sector is None:
                        return False, "position_sector_unknown", f"Sector unavailable for {symbol}"
                    sector_counts[sector] = sector_counts.get(sector, 0) + 1

                planned_exposure = 0.0
                pending_symbols = set()
                for row in pending:
                    if row.trace_id == intent.trace_id:
                        continue
                    if row.symbol.upper() == intent.symbol.upper():
                        return False, "pending_symbol_conflict", f"Another intent owns {intent.symbol}"
                    try:
                        other_order = OrderRequest.model_validate(row.request["order"])
                        price = float(other_order.reference_price or 0)
                        quantity = float(other_order.quantity)
                        other_event = TradeEvent.model_validate(row.request["event"])
                        other_sector = sector_key(
                            other_event.payload.get("setup", {}).get("sector")
                        )
                    except (KeyError, TypeError, ValueError) as exc:
                        return False, "pending_intent_invalid", f"Unreadable pending intent: {exc}"
                    if (
                        not math.isfinite(price)
                        or not math.isfinite(quantity)
                        or price <= 0
                        or quantity <= 0
                        or other_sector is None
                    ):
                        return False, "pending_intent_invalid", "Pending intent has invalid exposure/sector"
                    pending_symbols.add(row.symbol.upper())
                    planned_exposure += price * quantity
                    sector_counts[other_sector] = sector_counts.get(other_sector, 0) + 1

                candidate_sector = sector_key(event.payload.get("setup", {}).get("sector"))
                if candidate_sector is None:
                    return False, "candidate_sector_unknown", "Candidate sector cannot be verified"
                if sector_counts.get(candidate_sector, 0) >= settings.max_sector_positions:
                    return False, "sector_capacity", f"Sector capacity reached for {candidate_sector}"

                occupied = actual_symbols | pending_symbols | {intent.symbol.upper()}
                if len(occupied) > settings.max_open_positions:
                    return False, "position_slots", "Broker and pending intents fill all position slots"

                pre_quote = intent.request.get("pre_submit_quote") or {}
                executable = float(
                    pre_quote.get("ask" if intent.direction != "SHORT" else "bid")
                    or order.reference_price
                    or 0
                )
                candidate_notional = float(order.quantity) * executable
                if not math.isfinite(candidate_notional) or candidate_notional <= 0:
                    return False, "candidate_exposure_invalid", "Candidate exposure is not finite"
                if candidate_notional > equity * settings.max_position_exposure + 1e-9:
                    return False, "position_exposure", "Candidate exceeds per-name exposure"
                if (
                    actual_exposure + planned_exposure + candidate_notional
                    > equity * settings.max_exposure + 1e-9
                ):
                    return False, "portfolio_exposure", "Broker plus pending exposure exceeds portfolio cap"

                intent_row = await session.scalar(
                    select(ExecutionIntent).where(ExecutionIntent.trace_id == intent.trace_id)
                )
                if intent_row is None or intent_row.status != "approved":
                    return False, "intent_state_changed", "Durable intent is no longer approved"
                return True, "approved", "Final portfolio and account checks passed"
        except Exception as exc:  # noqa: BLE001
            logger.error("execute_final_gate_failed", symbol=intent.symbol, error=str(exc))
            return False, "final_gate_unavailable", str(exc)[:500]

    async def _quarantine_intent(self, intent: ExecutionIntent, kind: str, detail: str) -> None:
        await record_incident(
            f"execution:{intent.trace_id}",
            intent.symbol,
            intent.market,
            kind,
            detail,
            session_factory=async_session,
        )
        logger.error("execution_quarantined", symbol=intent.symbol, kind=kind, detail=detail)

    @staticmethod
    def _adverse_slippage_pct(direction: str, reference: float, fill: float) -> float:
        if reference <= 0 or fill <= 0:
            return math.inf
        if direction.upper() == "SHORT":
            return (reference - fill) / reference * 100
        return (fill - reference) / reference * 100

    @classmethod
    def _entry_limit_price(cls, direction: str, reference: float) -> float:
        fraction = settings.max_entry_slippage_pct / 100
        if direction.upper() == "SHORT":
            # A sell limit is a floor: round upward without weakening it.
            return math.ceil(reference * (1 - fraction) * 100 - 1e-9) / 100
        # A buy limit is a ceiling: round downward without weakening it.
        return math.floor(reference * (1 + fraction) * 100 + 1e-9) / 100

    async def _record_fill(self, intent: ExecutionIntent, result: OrderResult) -> bool:
        """Persist an exact broker fill, bounded risk, and confirmed protection."""
        event = TradeEvent.model_validate(intent.request["event"])
        adapter = self.registry.get(event.market)
        valid_fill = bool(
            result.filled_price
            and result.filled_qty
            and result.filled_at
            and result.order_id
            and not result.order_id.startswith(("rejected-", "uncertain-"))
            and result.symbol.upper() == intent.symbol.upper()
            and (result.client_order_id is None or result.client_order_id == intent.client_order_id)
        )
        if valid_fill:
            valid_fill = all(
                math.isfinite(float(value)) and float(value) > 0
                for value in (result.filled_price, result.filled_qty)
            )
        if not valid_fill:
            await self._set_intent_status(
                intent,
                "uncertain",
                result=result.model_dump(mode="json"),
                error="Terminal fill lacks authoritative ownership, price, quantity, or timestamp",
            )
            await self._quarantine_intent(
                intent,
                "malformed_fill",
                "Exact broker order/fill reconciliation required; no symbol cleanup attempted",
            )
            return False

        setup = event.payload.get("setup", {})
        levels = setup.get("levels", {})
        direction = intent.direction
        entry_price = float(result.filled_price)
        filled_quantity = float(result.filled_qty)
        filled_at = result.filled_at
        if filled_at.tzinfo is not None:
            filled_at = filled_at.astimezone(UTC).replace(tzinfo=None)

        planned_entry = float(levels.get("entry") or entry_price)
        planned_stop = float(levels.get("stop") or 0)
        planned_target = float(levels.get("target") or 0)
        planned_distance = abs(planned_entry - planned_stop)
        planned_reward = abs(planned_target - planned_entry)
        reward_ratio = max(
            settings.min_risk_reward,
            planned_reward / planned_distance if planned_distance > 0 else settings.min_risk_reward,
        )
        stop, target = rebase_levels(
            direction,
            entry_price,
            planned_entry,
            planned_stop,
            planned_target,
            settings.min_risk_reward,
        )

        risk_cap = float(intent.quantity) * planned_distance
        approved_amount = event.payload.get("risk", {}).get("risk_amount")
        if (
            isinstance(approved_amount, (int, float))
            and not isinstance(approved_amount, bool)
            and math.isfinite(approved_amount)
            and approved_amount > 0
        ):
            risk_cap = min(risk_cap, float(approved_amount))
        async with async_session() as db:
            reservation = await db.scalar(
                select(RiskReservation).where(RiskReservation.trace_id == intent.trace_id)
            )
            if (
                reservation is not None
                and math.isfinite(reservation.risk_amount)
                and reservation.risk_amount > 0
            ):
                risk_cap = min(risk_cap, float(reservation.risk_amount))

        max_distance = risk_cap / filled_quantity if filled_quantity > 0 else 0.0
        if max_distance <= 0 or not math.isfinite(max_distance):
            await self._quarantine_intent(intent, "fill_risk_invalid", "No positive fill-risk budget")
            return False
        if abs(entry_price - stop) > max_distance:
            raw_stop = (
                entry_price + max_distance
                if direction.upper() == "SHORT"
                else entry_price - max_distance
            )
            # Native stops are submitted to cents. Round toward the fill so the
            # broker's rounded stop can never increase the reserved dollar risk.
            stop = (
                math.floor(raw_stop * 100 + 1e-9) / 100
                if direction.upper() == "SHORT"
                else math.ceil(raw_stop * 100 - 1e-9) / 100
            )
            actual_distance = abs(entry_price - stop)
            target = (
                entry_price - actual_distance * reward_ratio
                if direction.upper() == "SHORT"
                else entry_price + actual_distance * reward_ratio
            )
            target = round(target, 4)

        actual_risk = filled_quantity * abs(entry_price - stop)
        levels_ok = levels_are_sane(direction, entry_price, stop, target)
        risk_ok = actual_risk <= risk_cap + 0.005
        quantity_ok = filled_quantity <= float(intent.quantity) + 1e-9
        price_ok = (
            self._adverse_slippage_pct(direction, planned_entry, entry_price)
            <= settings.max_entry_slippage_pct + 1e-12
        )
        entry_limit = intent.request.get("order", {}).get("entry_limit_price")
        if entry_limit is not None:
            price_ok = price_ok and (
                entry_price >= float(entry_limit) - 1e-9
                if direction.upper() == "SHORT"
                else entry_price <= float(entry_limit) + 1e-9
            )
        execution_ok = quantity_ok and price_ok and risk_ok

        session_name = intent.request.get("session") or MarketSession.REGULAR.value
        protection = "broker_stop" if session_name == MarketSession.REGULAR.value else "software"
        protection_ok = levels_ok
        if protection_ok and protection == "broker_stop":
            for attempt in range(PROTECTION_CONFIRMATION_ATTEMPTS):
                protection_ok = await adapter.reconcile_protective_stop(
                    event.symbol, TradeDirection(direction), filled_quantity, stop
                )
                if protection_ok:
                    break
                if attempt + 1 < PROTECTION_CONFIRMATION_ATTEMPTS:
                    await asyncio.sleep(PROTECTION_CONFIRMATION_INTERVAL_SECONDS)

        recovery_rejected = intent.status == "protection_failed"
        all_ok = protection_ok and execution_ok and not recovery_rejected
        if not execution_ok:
            failure = "execution_price_limit_exceeded" if not price_ok else "fill_risk_limit_exceeded"
        elif not protection_ok:
            failure = "protection_or_levels_failed"
        elif recovery_rejected:
            failure = intent.error or "entry_recovery_rejected"
        else:
            failure = None
        now = datetime.now(UTC).replace(tzinfo=None)
        async with async_session() as db:
            existing = await db.execute(select(TradeRecord).where(TradeRecord.trace_id == event.trace_id))
            trade = existing.scalars().first()
            if trade:
                stored_intent = await db.scalar(
                    select(ExecutionIntent).where(ExecutionIntent.trace_id == intent.trace_id)
                )
                rejected_entry = trade.close_reason == "execution_risk_failed" or (
                    recovery_rejected and trade.status == "reconcile"
                )
                if stored_intent:
                    if rejected_entry:
                        stored_intent.status = (
                            "cleanup_complete" if trade.status == "closed" else "protection_failed"
                        )
                    else:
                        # Reprocessing an accepted trade is publication recovery,
                        # never a new entry-risk decision or a reason to liquidate it.
                        stored_intent.status = trade.status
                    stored_intent.broker_order_id = result.order_id
                await db.commit()
                await resolve_incident(
                    f"execution:{intent.trace_id}", session_factory=async_session
                )
                if rejected_entry and trade.status == "closed":
                    # Terminal cleanup must not recreate incidents on later cycles.
                    await resolve_incident(
                        f"entry_risk:{intent.trace_id}", session_factory=async_session
                    )
                    await resolve_incident(
                        f"protection:{intent.trace_id}", session_factory=async_session
                    )
                    return False
                if not rejected_entry:
                    if trade.status == "open":
                        # Exact broker ownership is already durable. Informational
                        # event delivery is independent of transient protection reads.
                        await self._publish_trade_opened(event, intent, trade)
                        return True
                    return False

                reconciliation = trade.reconciliation_status or ""
                cleanup_status = (
                    reconciliation.removeprefix("entry_cleanup_")
                    if reconciliation.startswith("entry_cleanup_")
                    else None
                )
                retry_cleanup = cleanup_status is None or cleanup_status in CLEANUP_RETRY_STATUSES
                known_failures = {
                    "execution_price_limit_exceeded",
                    "fill_risk_limit_exceeded",
                    "protection_or_levels_failed",
                }
                rejection_failure = (
                    intent.error
                    if intent.error in known_failures
                    else reconciliation if reconciliation in known_failures else failure
                ) or "entry_validation_failed"
                protection_rejected = rejection_failure == "protection_or_levels_failed" or (
                    rejection_failure == "entry_validation_failed"
                    and trade.protection == "unresolved"
                )
                await record_incident(
                    (
                        f"protection:{intent.trace_id}"
                        if protection_rejected
                        else f"entry_risk:{intent.trace_id}"
                    ),
                    intent.symbol,
                    intent.market,
                    "protection" if protection_rejected else "entry_risk",
                    rejection_failure,
                    session_factory=async_session,
                )
                if retry_cleanup:
                    await self._request_owned_close(
                        intent, adapter, result, rejection_failure
                    )
                else:
                    logger.info(
                        "owned_entry_cleanup_already_requested",
                        symbol=intent.symbol,
                        status=cleanup_status,
                    )
                return False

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
                initial_risk_amount=actual_risk,
                status="open" if all_ok else "reconcile",
                opened_at=filled_at,
                broker_order_id=result.order_id,
                client_order_id=intent.client_order_id,
                sector=setup.get("sector"),
                protection=protection if protection_ok else "unresolved",
                entry_session=session_name,
                protection_failed_at=None if protection_ok else now,
                reconciliation_status=None if all_ok else failure,
                close_reason=None if all_ok else "execution_risk_failed",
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
                    f"protection={trade.protection}; initial_risk=${actual_risk:.2f}"
                ),
                payload={
                    "order": result.model_dump(mode="json"),
                    "mode": settings.trading_mode,
                    "status": trade.status,
                    "initial_risk_amount": actual_risk,
                    "risk_cap": risk_cap,
                    "strategy_version": settings.strategy_version,
                },
            )
            db.add(memo)
            stored_intent = await db.scalar(
                select(ExecutionIntent).where(ExecutionIntent.trace_id == intent.trace_id)
            )
            if stored_intent:
                stored_intent.status = trade.status if all_ok else "protection_failed"
                stored_intent.broker_order_id = result.order_id
                stored_intent.result = result.model_dump(mode="json")
                stored_intent.error = None if all_ok else failure
            await db.commit()

        # The exact order has been resolved even if its new position now needs
        # protective cleanup. Protection/accounting incidents remain independent.
        await resolve_incident(f"execution:{intent.trace_id}", session_factory=async_session)
        if not all_ok:
            incident_key = f"protection:{intent.trace_id}" if not protection_ok else f"entry_risk:{intent.trace_id}"
            await record_incident(
                incident_key,
                intent.symbol,
                intent.market,
                "protection" if not protection_ok else "entry_risk",
                failure or "entry_validation_failed",
                session_factory=async_session,
            )
            await self._request_owned_close(intent, adapter, result, failure or "entry_failed")
            return False

        await self._publish_trade_opened(event, intent, trade)
        return True

    async def _publish_trade_opened(
        self,
        event: TradeEvent,
        intent: ExecutionIntent,
        trade: TradeRecord,
    ) -> bool:
        """Publish at least once without changing exact execution ownership."""
        try:
            await publish_stage_event(
                self.bus,
                trace_id=event.trace_id,
                event_type=EventType.TRADE_OPENED,
                stage=PipelineStage.EXECUTE.value,
                symbol=event.symbol,
                market=event.market.value,
                payload={
                    "trade": {
                        "entry": trade.entry_price,
                        "stop": trade.stop_loss,
                        "target": trade.target_price,
                        "quantity": trade.quantity,
                        "direction": trade.direction,
                        "opened_at": trade.opened_at.isoformat(),
                        "protection": trade.protection,
                        "initial_risk_amount": trade.initial_risk_amount,
                        "strategy_version": trade.strategy_version,
                    },
                },
                memo=f"Trade opened: {event.symbol} {trade.direction} @ {trade.entry_price}",
            )
        except Exception as exc:  # noqa: BLE001
            async with async_session() as db:
                stored_intent = await db.scalar(
                    select(ExecutionIntent).where(ExecutionIntent.trace_id == intent.trace_id)
                )
                if stored_intent:
                    stored_intent.status = "fill_received"
                    stored_intent.error = "TRADE_OPENED publication pending"
                    await db.commit()
            logger.error(
                "trade_opened_publication_pending",
                symbol=event.symbol,
                error=str(exc),
            )
            return False
        logger.info("trade_opened", symbol=event.symbol, entry=trade.entry_price, size=trade.quantity)
        return True

    async def _request_owned_close(
        self,
        intent: ExecutionIntent,
        adapter,
        result: OrderResult,
        reason: str,
    ) -> bool:
        """Close only a sole position proved to belong to this exact entry fill."""
        try:
            positions = await adapter.get_positions()
            owned = [p for p in positions if p.symbol.upper() == intent.symbol.upper()]
            if len(owned) != 1:
                raise ValueError("Owned broker position is absent or ambiguous")
            position = owned[0]
            if (
                float(result.filled_qty) > float(intent.quantity) + 1e-9
                or position.direction.value != intent.direction
                or abs(float(position.quantity) - float(result.filled_qty)) > 1e-7
            ):
                raise ValueError("Broker position/fill quantity is not exact and bounded")

            async with async_session() as db:
                rows = await db.execute(
                    select(TradeRecord).where(
                        TradeRecord.symbol == intent.symbol,
                        TradeRecord.status.in_(("open", "reconcile")),
                    )
                )
                owners = list(rows.scalars().all())
            if len(owners) != 1 or owners[0].trace_id != intent.trace_id:
                raise ValueError("Another durable trade may own the symbol")

            after = result.filled_at - timedelta(minutes=5)
            fills = await adapter.get_fills(after)
            matching = [
                row
                for row in fills
                if row.get("order_id") == result.order_id
                and str(row.get("symbol", "")).upper() == intent.symbol.upper()
            ]
            if not matching or len({row.get("id") for row in matching}) != len(matching):
                raise ValueError("Unique FILL activities must prove this entry owns the position")
            expected_side = "buy" if intent.direction == TradeDirection.LONG.value else "sell"
            quantities = [float(row["qty"]) for row in matching]
            prices = [float(row["price"]) for row in matching]
            if (
                any(row.get("side") != expected_side for row in matching)
                or any(
                    not math.isfinite(value) or value <= 0
                    for value in quantities + prices
                )
            ):
                raise ValueError("Entry FILL activities have invalid side, quantity, or price")
            fill_quantity = sum(quantities)
            fill_price = sum(
                quantity * price for quantity, price in zip(quantities, prices, strict=True)
            ) / fill_quantity
            if (
                abs(fill_quantity - float(result.filled_qty)) > 1e-7
                or abs(fill_price - float(result.filled_price)) > 1e-6
            ):
                raise ValueError("FILL activities do not match the terminal entry quantity/price")

            if isinstance(adapter, AlpacaAdapter):
                cleanup = await adapter.close_position(
                    intent.symbol,
                    expected_direction=TradeDirection(intent.direction),
                    expected_quantity=float(result.filled_qty),
                )
            else:
                cleanup = await adapter.close_position(intent.symbol)
        except Exception as exc:  # noqa: BLE001
            logger.error("owned_entry_cleanup_blocked", symbol=intent.symbol, error=str(exc))
            return False

        async with async_session() as db:
            trade = await db.scalar(select(TradeRecord).where(TradeRecord.trace_id == intent.trace_id))
            stored_intent = await db.scalar(
                select(ExecutionIntent).where(ExecutionIntent.trace_id == intent.trace_id)
            )
            if trade:
                trade.reconciliation_status = f"entry_cleanup_{cleanup.status}"
            if stored_intent:
                stored_intent.result = {
                    "entry": result.model_dump(mode="json"),
                    "cleanup": cleanup.model_dump(mode="json"),
                    "reason": reason,
                }
                if cleanup.status in {"filled", "closed"}:
                    # A confirmed terminal cleanup leaves recovery permanently;
                    # the monitor still reconciles actual exit fills and incidents.
                    stored_intent.status = "cleanup_complete"
            await db.commit()
        return cleanup.status in {"filled", "closed"}

    async def _resolve_closed_cleanup_incidents(self) -> None:
        """Finish DB-only cleanup reconciliation without another broker request."""
        async with async_session() as db:
            rows = await db.execute(
                select(TradeRecord.trace_id)
                .join(ExecutionIntent, ExecutionIntent.trace_id == TradeRecord.trace_id)
                .where(
                    ExecutionIntent.status == "cleanup_complete",
                    TradeRecord.status == "closed",
                    TradeRecord.close_reason == "execution_risk_failed",
                )
            )
            trace_ids = list(rows.scalars().all())
        for trace_id in trace_ids:
            # The closed trade is committed evidence that broker-fill reconciliation
            # finished. A crash before the following incident writes is recoverable.
            for prefix in ("execution", "entry_risk", "protection"):
                await resolve_incident(f"{prefix}:{trace_id}", session_factory=async_session)

    async def recover(self) -> int:
        """Recover exact client orders; never resubmit or flatten a whole symbol."""
        await self._resolve_closed_cleanup_incidents()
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
                    stamp = intent.submitted_at or intent.created_at or datetime.now(UTC)
                    if stamp.tzinfo is not None:
                        stamp = stamp.astimezone(UTC).replace(tzinfo=None)
                    age = datetime.now(UTC).replace(tzinfo=None) - stamp
                    if age < timedelta(seconds=settings.recovery_grace_seconds):
                        continue
                    if intent.status == "approved":
                        await self._set_intent_status(
                            intent,
                            "rejected",
                            error="No broker order exists for an unsubmitted durable intent",
                        )
                        await release_daily_risk(intent.trace_id, async_session)
                        await resolve_incident(f"execution:{intent.trace_id}", session_factory=async_session)
                    else:
                        await self._set_intent_status(
                            intent,
                            "uncertain",
                            error="No broker order found after submission; ownership remains unresolved",
                        )
                        await self._quarantine_intent(
                            intent,
                            "order_not_found",
                            "Submitted client order is absent after the recovery grace period",
                        )
                    continue

                order = OrderRequest.model_validate(intent.request["order"])
                if data.get("status") not in TERMINAL_ORDER_STATUSES:
                    data = await adapter._cancel_and_fetch(data.get("id"), data)
                result = adapter._entry_result(order, data)
                complete_fill = bool(
                    result.status == "filled"
                    and result.filled_price
                    and result.filled_qty
                    and result.filled_at
                )
                if complete_fill:
                    async with async_session() as db:
                        conflict = await db.execute(
                            select(TradeRecord).where(
                                TradeRecord.symbol == intent.symbol,
                                TradeRecord.trace_id != intent.trace_id,
                                TradeRecord.status.in_(("open", "reconcile")),
                            )
                        )
                        if conflict.scalars().first() is not None:
                            await self._set_intent_status(
                                intent,
                                "uncertain",
                                result=result.model_dump(mode="json"),
                                broker_order_id=result.order_id,
                                error="Another active trade may own the broker position",
                            )
                            await self._quarantine_intent(
                                intent,
                                "ownership_conflict",
                                "Exact entry filled, but another active trade owns the symbol",
                            )
                            continue
                    recovery_status = (
                        "protection_failed"
                        if intent.status == "protection_failed"
                        else "fill_received"
                    )
                    await self._set_intent_status(
                        intent,
                        recovery_status,
                        result=result.model_dump(mode="json"),
                        broker_order_id=result.order_id,
                        error=intent.error if recovery_status == "protection_failed" else None,
                    )
                    if await self._record_fill(intent, result):
                        recovered += 1
                    continue

                clean_rejection = (
                    result.status in {"rejected", "canceled", "expired"}
                    and not result.filled_qty
                    and not result.filled_price
                    and data.get("status") in TERMINAL_ORDER_STATUSES
                )
                if clean_rejection:
                    await self._set_intent_status(
                        intent,
                        "rejected",
                        result=result.model_dump(mode="json"),
                        broker_order_id=result.order_id,
                    )
                    await release_daily_risk(intent.trace_id, async_session)
                    await resolve_incident(f"execution:{intent.trace_id}", session_factory=async_session)
                else:
                    await self._set_intent_status(
                        intent,
                        "uncertain",
                        result=result.model_dump(mode="json"),
                        broker_order_id=result.order_id,
                        error="Broker order is not terminal or its fill is malformed",
                    )
                    await self._quarantine_intent(
                        intent,
                        "order_reconciliation",
                        "Exact order cancellation/fill state is not yet authoritative",
                    )
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "execution_recovery_failed",
                    symbol=intent.symbol,
                    client_order_id=intent.client_order_id,
                    error=str(exc),
                )
                await self._set_intent_status(intent, "uncertain", error=str(exc)[:500])
                await self._quarantine_intent(intent, "recovery_unavailable", str(exc)[:500])

        await self._detect_orphan_positions()
        return recovered

    async def _detect_orphan_positions(self) -> None:
        """Quarantine unowned broker exposure without sending any order."""
        for market in self.registry.enabled_markets():
            adapter = self.registry.get(market)
            try:
                positions = await adapter.get_positions()
            except Exception as exc:  # noqa: BLE001
                logger.error("orphan_position_inventory_failed", market=market.value, error=str(exc))
                continue
            async with async_session() as db:
                trade_rows = await db.execute(
                    select(TradeRecord).where(TradeRecord.status.in_(("open", "reconcile")))
                )
                trades = list(trade_rows.scalars().all())
                intent_rows = await db.execute(
                    select(ExecutionIntent).where(
                        ExecutionIntent.status.in_(RECOVERABLE_INTENT_STATUSES)
                    )
                )
                intents = list(intent_rows.scalars().all())
                incident_rows = await db.execute(
                    select(RecoveryIncident).where(
                        RecoveryIncident.market == market.value,
                        RecoveryIncident.kind.in_(("orphan_position", "ownership_conflict")),
                        RecoveryIncident.status == "open",
                    )
                )
                incidents = [
                    row
                    for row in incident_rows.scalars().all()
                    if row.market == market.value
                    and row.status == "open"
                    and row.kind in {"orphan_position", "ownership_conflict"}
                ]

            current_symbols = {p.symbol.upper() for p in positions}
            for incident in incidents:
                if incident.symbol.upper() not in current_symbols:
                    await resolve_incident(incident.incident_key, session_factory=async_session)

            for position in positions:
                symbol = position.symbol.upper()
                trade_owners = [
                    row
                    for row in trades
                    if row.market == market.value and row.symbol.upper() == symbol
                ]
                intent_owners = [
                    row
                    for row in intents
                    if row.market == market.value and row.symbol.upper() == symbol
                ]
                if (
                    len(trade_owners) == 1
                    and trade_owners[0].broker_order_id
                    and trade_owners[0].direction == position.direction.value
                    and abs(float(trade_owners[0].quantity) - float(position.quantity)) <= 1e-7
                ):
                    # The monitor must still match its exact fill cycle.
                    continue
                if (
                    not trade_owners
                    and len(intent_owners) == 1
                    and intent_owners[0].direction == position.direction.value
                    and abs(float(intent_owners[0].quantity) - float(position.quantity)) <= 1e-7
                ):
                    # Exact client-order recovery above owns this path.
                    continue
                kind = "ownership_conflict" if trade_owners or intent_owners else "orphan_position"
                await record_incident(
                    f"{kind}:{market.value}:{symbol}",
                    symbol,
                    market.value,
                    kind,
                    (
                        f"Broker {position.direction.value} quantity {position.quantity} has no "
                        "unambiguous durable owner; no liquidation was attempted"
                    ),
                    session_factory=async_session,
                )
                logger.error("broker_position_quarantined", symbol=symbol, kind=kind)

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
        midpoint = (bid + ask) / 2
        spread_pct = (ask - bid) / midpoint * 100
        if spread_pct > settings.scan_max_spread_pct:
            raise ValueError(
                f"Execution quote spread {spread_pct:.6f}% exceeds "
                f"{settings.scan_max_spread_pct:.6f}%"
            )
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
            if session is not MarketSession.REGULAR and not settings.extended_hours_entries_enabled:
                raise RuntimeError("Extended-hours entries are disabled pending protection validation")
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
