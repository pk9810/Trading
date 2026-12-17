from collections import defaultdict

from sqlalchemy import func, select

from src.bus.events import EventBus, publish_stage_event
from src.config import settings
from src.logging_config import logger
from src.markets.registry import MarketRegistry
from src.models.db import AgentMemo, TradeRecord, async_session
from src.models.schemas import EventType, PipelineStage, RiskAssessment, TradeEvent


class RiskAgent:
    """Enforces hard risk gates — no exceptions."""

    def __init__(self, registry: MarketRegistry, bus: EventBus) -> None:
        self.registry = registry
        self.bus = bus
        self.daily_risk_used = 0.0

    async def handle(self, event: TradeEvent) -> None:
        if event.event_type != EventType.BACKTEST_PASSED:
            return

        setup = event.payload.get("setup", {})
        levels = setup.get("levels", {})
        entry = levels.get("entry", 0)
        stop = levels.get("stop", 0)
        target = levels.get("target", 0)
        sector = setup.get("sector")

        adapter = self.registry.get(event.market)
        equity = await adapter.get_equity()
        positions = await adapter.get_positions()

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

        async with async_session() as session:
            memo = AgentMemo(
                trace_id=event.trace_id,
                stage=PipelineStage.RISK.value,
                symbol=event.symbol,
                market=event.market.value,
                memo=assessment.memo,
                payload=assessment.model_dump(),
            )
            session.add(memo)
            await session.commit()

        if assessment.approved:
            await publish_stage_event(
                self.bus,
                trace_id=event.trace_id,
                event_type=EventType.RISK_APPROVED,
                stage=PipelineStage.RISK.value,
                symbol=event.symbol,
                market=event.market.value,
                payload={
                    "risk": assessment.model_dump(),
                    "setup": setup,
                    "equity": equity,
                    "total_score": event.payload.get("total_score", 0),
                    "analysts": event.payload.get("analysts"),
                    "backtest": event.payload.get("backtest"),
                },
                memo=assessment.memo,
            )
        else:
            await publish_stage_event(
                self.bus,
                trace_id=event.trace_id,
                event_type=EventType.RISK_REJECTED,
                stage=PipelineStage.RISK.value,
                symbol=event.symbol,
                market=event.market.value,
                payload={"risk": assessment.model_dump(), "violations": assessment.violations},
                memo=assessment.memo,
            )

        logger.info(
            "risk_assessment",
            symbol=event.symbol,
            approved=assessment.approved,
            violations=assessment.violations,
        )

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
        risk_pct = settings.risk_per_trade

        exposure_value = sum(p.quantity * p.current_price for p in positions)
        remaining_book = max(0.0, equity * settings.max_exposure - exposure_value)
        per_name_cap = max(0.0, equity * settings.max_position_exposure)
        cap_notional = min(remaining_book, per_name_cap)
        if entry > 0 and position_size * entry > cap_notional:
            position_size = cap_notional / entry
            risk_amount = position_size * risk_distance
            risk_pct = risk_amount / equity if equity else 0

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

        sector_counts: dict[str, int] = defaultdict(int)
        for p in positions:
            sector_counts[getattr(p, "sector", "unknown")] += 1
        if sector and sector_counts.get(sector, 0) >= settings.max_sector_positions:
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

    async def get_risk_overview(self) -> dict:
        total_equity = 0.0
        total_exposure = 0.0
        open_count = 0
        for adapter in self.registry.all():
            equity = await adapter.get_equity()
            positions = await adapter.get_positions()
            total_equity += equity
            total_exposure += sum(p.quantity * p.current_price for p in positions)
            open_count += len(positions)

        exposure_pct = total_exposure / total_equity if total_equity > 0 else 0
        status = "SAFE"
        if exposure_pct > settings.max_exposure * 0.8:
            status = "WARNING"
        if self.daily_risk_used >= settings.daily_risk_limit:
            status = "HALTED"

        return {
            "account_risk_pct": settings.risk_per_trade * 100,
            "daily_risk_limit_pct": settings.daily_risk_limit * 100,
            "daily_risk_used_pct": self.daily_risk_used * 100,
            "open_positions": open_count,
            "total_exposure_pct": round(exposure_pct * 100, 2),
            "status": status,
        }
