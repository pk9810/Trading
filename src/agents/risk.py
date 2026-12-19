import asyncio
import math
from collections import defaultdict
from datetime import UTC, datetime

from sqlalchemy import and_, func, or_, select, text, update

from src.agents.safety import entry_halt_state, refresh_entry_halt_state, unresolved_incidents
from src.agents.stage_receipts import (
    add_stage_receipt,
    load_stage_receipt,
    new_stage_receipt,
)
from src.bus.events import EventBus, publish_stage_event
from src.config import settings
from src.logging_config import logger
from src.markets.alpaca.sessions import NY_TZ
from src.markets.registry import MarketRegistry
from src.models.db import AgentMemo, ExecutionIntent, RiskReservation, StageReceipt, async_session
from src.models.schemas import EventType, PipelineStage, RiskAssessment, TradeEvent

_UNKNOWN_SECTORS = {"other", "unknown", "unavailable"}


def sector_key(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned or cleaned.casefold() in _UNKNOWN_SECTORS:
        return None
    return cleaned.casefold()


async def release_daily_risk(
    trace_id: str,
    session_factory,
    *,
    allow_unsubmitted_intent: bool | None = None,
) -> bool:
    """Release a reservation only when no durable execution still needs its risk.

    A clean rejection is proof that no fill is owned. Every other submitted,
    accepted, ambiguous, or unknown intent pins the reservation. ExecuteAgent's
    shadow path is the sole exception: its approved, unsubmitted intent must be
    released before it can be marked as shadow. Committee redelivery explicitly
    disables that exception so an approved-but-unsubmitted intent fails closed.

    The intent predicate is part of the reservation UPDATE, not a separate
    check. PostgreSQL also shares ExecuteAgent's final-submission advisory lock:
    if a concurrent intent insert is not visible, its final gate must observe the
    released reservation and reject before any broker submission.
    """
    if allow_unsubmitted_intent is None:
        allow_unsubmitted_intent = not settings.order_submission_enabled
    try:
        async with session_factory() as session:
            if session.bind and session.bind.dialect.name == "postgresql":
                await session.execute(text("SELECT pg_advisory_xact_lock(741852963)"))

            safe_intent = ExecutionIntent.status == "rejected"
            if allow_unsubmitted_intent:
                safe_intent = or_(
                    safe_intent,
                    and_(
                        ExecutionIntent.status == "approved",
                        ExecutionIntent.submitted_at.is_(None),
                    ),
                )
            blocking_intent = (
                select(ExecutionIntent.id)
                .where(ExecutionIntent.trace_id == trace_id)
                .where(~safe_intent)
            )
            result = await session.execute(
                update(RiskReservation)
                .where(
                    RiskReservation.trace_id == trace_id,
                    RiskReservation.status == "reserved",
                    ~blocking_intent.exists(),
                )
                .values(status="released")
            )
            if result.rowcount != 1:
                existing = await session.scalar(
                    select(RiskReservation).where(RiskReservation.trace_id == trace_id)
                )
                if existing is None or existing.status != "released":
                    await session.rollback()
                    return False
            await session.commit()
        return True
    except Exception as exc:  # noqa: BLE001
        # Failure leaves the reservation consuming risk, which is conservative.
        logger.error("daily_risk_release_failed", trace_id=trace_id, error=str(exc))
        return False


async def resize_daily_risk(
    trace_id: str,
    risk_pct: float,
    risk_amount: float,
    session_factory,
) -> bool:
    """Atomically reduce a reservation to the committee's quantized allocation."""
    if (
        not math.isfinite(risk_pct)
        or not math.isfinite(risk_amount)
        or risk_pct <= 0
        or risk_amount < 0
    ):
        return False
    try:
        async with session_factory() as session:
            result = await session.execute(
                update(RiskReservation)
                .where(
                    RiskReservation.trace_id == trace_id,
                    RiskReservation.status == "reserved",
                    RiskReservation.risk_pct + 1e-12 >= risk_pct,
                    RiskReservation.risk_amount + 1e-9 >= risk_amount,
                )
                .values(risk_pct=risk_pct, risk_amount=risk_amount)
            )
            await session.commit()
        return result.rowcount == 1
    except Exception as exc:  # noqa: BLE001
        logger.error("daily_risk_resize_failed", trace_id=trace_id, error=str(exc))
        return False


class RiskAgent:
    """Enforces hard risk gates — no exceptions."""

    def __init__(self, registry: MarketRegistry, bus: EventBus) -> None:
        self.registry = registry
        self.bus = bus
        self.daily_risk_used = 0.0

    async def handle(self, event: TradeEvent) -> None:
        if event.event_type != EventType.BACKTEST_PASSED:
            return

        receipt = await load_stage_receipt(
            event.trace_id, PipelineStage.RISK, session_factory=async_session
        )
        if receipt is not None:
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

        setup = event.payload.get("setup", {})
        levels = setup.get("levels", {})
        entry = levels.get("entry", 0)
        stop = levels.get("stop", 0)
        target = levels.get("target", 0)
        sector = setup.get("sector")

        adapter = self.registry.get(event.market)
        circuit = {"halted": True, "reasons": ["risk_state_unavailable"]}
        incidents = []
        try:
            equity, positions = await asyncio.gather(
                adapter.get_equity(),
                adapter.get_positions(),
            )
            self.daily_risk_used = await self._load_daily_risk_used()
            async with async_session() as session:
                circuit = await entry_halt_state(equity, session)
                incidents = await unresolved_incidents(session)
                await session.commit()
        except Exception as exc:  # noqa: BLE001
            logger.error("risk_state_unavailable", symbol=event.symbol, error=str(exc))
            memo_text = "Risk Engine: REJECTED. Authoritative broker/risk state unavailable."
            payload = {"violations": ["Authoritative broker/risk state unavailable"]}
            try:
                async with async_session() as session, session.begin():
                    # Broker-state failures race normal approvals too. Serialize on
                    # the reservation lock and recheck before adding either row so a
                    # winning approval/rejection is the only receipt ever published.
                    await self._lock_daily_risk(session)
                    result = await session.execute(
                        select(StageReceipt).where(
                            StageReceipt.trace_id == event.trace_id,
                            StageReceipt.stage == PipelineStage.RISK.value,
                        )
                    )
                    receipt = result.scalars().first()
                    if receipt is None:
                        memo = AgentMemo(
                            trace_id=event.trace_id,
                            stage=PipelineStage.RISK.value,
                            symbol=event.symbol,
                            market=event.market.value,
                            memo=memo_text,
                            payload=payload,
                        )
                        receipt, _created = await add_stage_receipt(
                            session,
                            new_stage_receipt(
                                event,
                                stage=PipelineStage.RISK,
                                event_type=EventType.RISK_REJECTED,
                                payload=payload,
                                memo=memo_text,
                            ),
                            records=[memo],
                        )
            except Exception:
                logger.exception("risk_rejection_commit_failed", symbol=event.symbol)
                raise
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

        assessment = await self._assess(
            equity=equity,
            entry=entry,
            stop=stop,
            target=target,
            positions=positions,
            sector=sector,
            market=event.market.value,
            symbol=event.symbol,
        )
        account_violations = [f"Entry circuit breaker: {reason}" for reason in circuit["reasons"]]
        account_violations.extend(
            f"Unresolved {incident.kind} recovery incident: {incident.symbol}"
            for incident in incidents
        )
        if account_violations:
            assessment.approved = False
            assessment.violations.extend(account_violations)
            assessment.memo = "Risk Engine: REJECTED. " + "; ".join(assessment.violations)
        try:
            async with async_session() as session, session.begin():
                await self._lock_daily_risk(session)
                # A competing worker may have committed a terminal rejection while
                # this delivery was calculating. Recheck under the reservation lock
                # before creating any new durable risk consumption.
                result = await session.execute(
                    select(StageReceipt).where(
                        StageReceipt.trace_id == event.trace_id,
                        StageReceipt.stage == PipelineStage.RISK.value,
                    )
                )
                receipt = result.scalars().first()
                if receipt is None:
                    if assessment.approved:
                        reserved = await self._reserve_daily_risk_in_session(
                            session, event, assessment
                        )
                        if not reserved:
                            assessment.approved = False
                            assessment.violations.append(
                                "Daily risk reservation could not be committed"
                            )
                            assessment.memo = (
                                "Risk Engine: REJECTED. Daily risk reservation could not be committed."
                            )

                    event_type = (
                        EventType.RISK_APPROVED if assessment.approved else EventType.RISK_REJECTED
                    )
                    payload = (
                        {
                            "risk": assessment.model_dump(),
                            "setup": setup,
                            "equity": equity,
                            "total_score": event.payload.get("total_score", 0),
                            "analysts": event.payload.get("analysts"),
                            "backtest": event.payload.get("backtest"),
                        }
                        if assessment.approved
                        else {"risk": assessment.model_dump(), "violations": assessment.violations}
                    )
                    memo = AgentMemo(
                        trace_id=event.trace_id,
                        stage=PipelineStage.RISK.value,
                        symbol=event.symbol,
                        market=event.market.value,
                        memo=assessment.memo,
                        payload=assessment.model_dump(),
                    )
                    receipt, _created = await add_stage_receipt(
                        session,
                        new_stage_receipt(
                            event,
                            stage=PipelineStage.RISK,
                            event_type=event_type,
                            payload=payload,
                            memo=assessment.memo,
                        ),
                        records=[memo],
                    )
                # The surrounding transaction commits the reservation, memo, and
                # exact handoff together. No publication occurs before that commit.
        except Exception:
            logger.exception("risk_receipt_commit_failed", symbol=event.symbol)
            raise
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
        persisted = (receipt.payload or {}).get("risk") or assessment.model_dump()
        logger.info(
            "risk_assessment",
            symbol=event.symbol,
            approved=persisted.get("approved", False),
            violations=persisted.get("violations", []),
        )

    @staticmethod
    def _trade_date(now: datetime | None = None) -> str:
        stamp = now or datetime.now(UTC)
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=UTC)
        return stamp.astimezone(NY_TZ).date().isoformat()

    async def _load_daily_risk_used(self) -> float:
        async with async_session() as session:
            value = await session.scalar(
                select(func.coalesce(func.sum(RiskReservation.risk_pct), 0.0)).where(
                    RiskReservation.trade_date == self._trade_date(),
                    RiskReservation.status == "reserved",
                )
            )
            return float(value or 0.0)

    @staticmethod
    async def _lock_daily_risk(session) -> None:
        if session.bind and session.bind.dialect.name == "postgresql":
            # Serializes reservations across processes without exposing the
            # database or relying on an in-memory worker singleton.
            await session.execute(text("SELECT pg_advisory_xact_lock(741852963)"))
        elif session.bind and session.bind.dialect.name == "sqlite":
            # Concurrent handlers require a write transaction before reading the
            # daily total. SQLAlchemy's SQLite dialect accepts this explicit BEGIN
            # as the transaction's first statement.
            await session.execute(text("BEGIN IMMEDIATE"))

    async def _reserve_daily_risk(self, event: TradeEvent, assessment: RiskAssessment) -> bool:
        """Compatibility wrapper owning a standalone reservation transaction."""
        try:
            async with async_session() as session, session.begin():
                await self._lock_daily_risk(session)
                return await self._reserve_daily_risk_in_session(session, event, assessment)
        except Exception as exc:  # noqa: BLE001
            logger.error("daily_risk_reservation_failed", symbol=event.symbol, error=str(exc))
            return False

    async def _reserve_daily_risk_in_session(
        self, session, event: TradeEvent, assessment: RiskAssessment
    ) -> bool:
        """Reserve inside a caller-owned locked transaction without committing."""
        existing = await session.scalar(
            select(RiskReservation).where(RiskReservation.trace_id == event.trace_id)
        )
        if existing:
            self.daily_risk_used = float(
                await session.scalar(
                    select(func.coalesce(func.sum(RiskReservation.risk_pct), 0.0)).where(
                        RiskReservation.trade_date == self._trade_date(),
                        RiskReservation.status == "reserved",
                    )
                )
                or 0.0
            )
            persisted = (existing.risk_pct, existing.risk_amount, existing.position_size)
            if (
                existing.status != "reserved"
                or existing.trade_date != self._trade_date()
                or existing.symbol.upper() != event.symbol.upper()
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value <= 0
                    for value in persisted
                )
            ):
                # Legacy rows without an exact quantity cannot authorize a retry
                # whose newly calculated size might be larger.
                return False
            assessment.position_size = float(existing.position_size)
            assessment.risk_pct = float(existing.risk_pct)
            assessment.risk_amount = float(existing.risk_amount)
            assessment.memo = (
                "Risk Engine: APPROVED_FOR_SIMULATION. Reused persisted reservation: "
                f"Size={assessment.position_size:.2f}, "
                f"Risk={assessment.risk_pct:.2%}, "
                f"Amount=${assessment.risk_amount:.2f}."
            )
            return True
        used = float(
            await session.scalar(
                select(func.coalesce(func.sum(RiskReservation.risk_pct), 0.0)).where(
                    RiskReservation.trade_date == self._trade_date(),
                    RiskReservation.status == "reserved",
                )
            )
            or 0.0
        )
        if used + assessment.risk_pct > settings.daily_risk_limit + 1e-12:
            self.daily_risk_used = used
            return False
        session.add(
            RiskReservation(
                trace_id=event.trace_id,
                symbol=event.symbol,
                trade_date=self._trade_date(),
                risk_pct=assessment.risk_pct,
                risk_amount=assessment.risk_amount,
                position_size=assessment.position_size,
            )
        )
        self.daily_risk_used = used + assessment.risk_pct
        return True

    async def _assess(
        self,
        equity: float,
        entry: float,
        stop: float,
        target: float,
        positions: list,
        sector: str | None,
        market: str,
        symbol: str = "",
    ) -> RiskAssessment:
        violations: list[str] = []
        numeric = (equity, entry, stop, target)
        if (
            any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in numeric)
            or not all(math.isfinite(float(value)) for value in numeric)
            or equity <= 0
            or entry <= 0
        ):
            violations.append("Equity and price levels must be positive and finite")
            equity = equity if isinstance(equity, (int, float)) and math.isfinite(equity) else 0.0
            entry = entry if isinstance(entry, (int, float)) and math.isfinite(entry) else 0.0
            stop = stop if isinstance(stop, (int, float)) and math.isfinite(stop) else 0.0
            target = target if isinstance(target, (int, float)) and math.isfinite(target) else 0.0
        risk_distance = abs(entry - stop)
        reward_distance = abs(target - entry)
        rr = reward_distance / risk_distance if risk_distance > 0 else 0

        if risk_distance == 0:
            violations.append("Stop loss distance is zero")
        if stop == 0:
            violations.append("Stop loss is required — no exceptions")

        if round(rr, 2) < round(settings.min_risk_reward, 2):
            violations.append(f"R:R {rr:.2f} below minimum {settings.min_risk_reward}")

        risk_amount = equity * settings.risk_per_trade
        position_size = risk_amount / risk_distance if risk_distance > 0 else 0

        exposure_value = sum(p.quantity * p.current_price for p in positions)
        remaining_book = max(0.0, equity * settings.max_exposure - exposure_value)
        per_name_cap = max(0.0, equity * settings.max_position_exposure)
        cap_notional = min(remaining_book, per_name_cap)
        if entry > 0:
            position_size = min(position_size, cap_notional / entry)
        # Alpaca protective/extended orders are whole-share only in this release.
        # Quantize before approval and never round a sub-one-share intent up.
        position_size = float(max(0, math.floor(position_size + 1e-9)))
        risk_amount = position_size * risk_distance
        risk_pct = risk_amount / equity if equity > 0 else 0.0

        new_exposure = position_size * entry
        total_exposure_pct = (exposure_value + new_exposure) / equity if equity > 0 else 0

        if remaining_book <= 0 or position_size <= 0:
            violations.append(
                f"Total exposure {total_exposure_pct:.2%} exceeds max {settings.max_exposure:.2%}"
            )
        elif entry > 0 and new_exposure + 1e-9 < settings.min_position_notional:
            violations.append(
                f"Sized notional ${new_exposure:.0f} below minimum "
                f"${settings.min_position_notional:.0f} — leftover dust, skip"
            )

        if len(positions) >= settings.max_open_positions:
            violations.append(f"Max open positions ({settings.max_open_positions}) reached")

        if symbol and any(getattr(p, "symbol", "").upper() == symbol.upper() for p in positions):
            violations.append(f"Already holding {symbol}")

        if self.daily_risk_used + risk_pct > settings.daily_risk_limit:
            violations.append(
                f"Daily risk budget exhausted ({self.daily_risk_used:.2%} + {risk_pct:.2%})"
            )

        candidate_sector = sector_key(sector)
        if candidate_sector is None:
            violations.append("Candidate sector unavailable; concentration cannot be evaluated")

        sector_counts: dict[str, int] = defaultdict(int)
        unknown_sectors: list[str] = []
        for p in positions:
            position_sector = sector_key(getattr(p, "sector", None))
            if position_sector:
                sector_counts[position_sector] += 1
            else:
                unknown_sectors.append(getattr(p, "symbol", "unknown"))
        if unknown_sectors:
            violations.append(
                "Sector unavailable for open positions: " + ", ".join(sorted(unknown_sectors))
            )
        if candidate_sector and sector_counts.get(candidate_sector, 0) >= settings.max_sector_positions:
            violations.append(f"Max sector positions ({settings.max_sector_positions}) in {sector}")

        approved = len(violations) == 0
        status = "APPROVED_FOR_SIMULATION" if approved else "REJECTED"
        memo = (
            f"Risk Engine: {status}. Size={position_size:.2f}, Risk={risk_pct:.2%}, "
            f"R:R={rr:.2f}, Exposure={total_exposure_pct:.2%}. "
            + (f"Violations: {', '.join(violations)}" if violations else "All rules passed.")
        )

        return RiskAssessment(
            approved=approved,
            position_size=round(position_size, 4),
            risk_amount=round(risk_amount, 2),
            risk_pct=risk_pct,
            exposure_pct=round(total_exposure_pct, 4),
            violations=violations,
            memo=memo,
        )

    async def refresh_entry_circuit_breakers(self) -> None:
        """Refresh the persistent daily baseline even when no candidates arrive."""
        for adapter in self.registry.all():
            try:
                equity = await adapter.get_equity()
                await refresh_entry_halt_state(equity, session_factory=async_session)
            except Exception as exc:  # noqa: BLE001
                # Initial and final entry checks independently fail closed.
                logger.error("entry_circuit_refresh_failed", error=str(exc))

    async def get_risk_overview(self) -> dict:
        self.daily_risk_used = await self._load_daily_risk_used()
        total_equity = 0.0
        total_exposure = 0.0
        open_count = 0
        circuits = []
        for adapter in self.registry.all():
            equity = await adapter.get_equity()
            positions = await adapter.get_positions()
            total_equity += equity
            total_exposure += sum(p.quantity * p.current_price for p in positions)
            open_count += len(positions)
            circuits.append(
                await refresh_entry_halt_state(equity, session_factory=async_session)
            )
        async with async_session() as session:
            incidents = await unresolved_incidents(session)

        exposure_pct = total_exposure / total_equity if total_equity > 0 else 0
        status = "SAFE"
        if exposure_pct > settings.max_exposure * 0.8:
            status = "WARNING"
        if (
            self.daily_risk_used >= settings.daily_risk_limit
            or any(circuit["halted"] for circuit in circuits)
            or incidents
        ):
            status = "HALTED"

        return {
            "account_risk_pct": settings.risk_per_trade * 100,
            "daily_risk_limit_pct": settings.daily_risk_limit * 100,
            "daily_risk_used_pct": self.daily_risk_used * 100,
            "open_positions": open_count,
            "total_exposure_pct": round(exposure_pct * 100, 2),
            "daily_realized_pnl": sum(circuit["realized_pnl"] for circuit in circuits),
            "daily_realized_loss_pct": max(
                (circuit["realized_loss_pct"] * 100 for circuit in circuits),
                default=0.0,
            ),
            "daily_equity_drawdown_pct": max(
                (circuit["equity_drawdown_pct"] * 100 for circuit in circuits),
                default=0.0,
            ),
            "circuit_breaker_reasons": sorted(
                {reason for circuit in circuits for reason in circuit["reasons"]}
            ),
            "recovery_incidents": len(incidents),
            "status": status,
        }
