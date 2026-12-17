import json

from src.bus.events import EventBus, publish_stage_event
from src.config import settings
from src.logging_config import logger
from src.models.db import AgentMemo, async_session
from src.models.schemas import CommitteeDecision, EventType, PipelineStage, TradeEvent
from src.scoring.levels import levels_are_sane


class InvestmentCommittee:
    """Synthesizes all agent memos into a GO/NO-GO decision."""

    def __init__(self, bus: EventBus) -> None:
        self.bus = bus

    async def handle(self, event: TradeEvent) -> None:
        if event.event_type != EventType.RISK_APPROVED:
            return

        setup = event.payload.get("setup", {})
        risk = event.payload.get("risk", {})
        memos = await self._gather_memos(event.trace_id)

        decision = await self._deliberate(event, setup, risk, memos)
        decision = self._sanitize_decision(decision, risk)

        async with async_session() as session:
            memo = AgentMemo(
                trace_id=event.trace_id,
                stage=PipelineStage.COMMITTEE.value,
                symbol=event.symbol,
                market=event.market.value,
                memo=f"Committee: {decision.decision} — {decision.thesis}",
                payload=decision.model_dump(),
            )
            session.add(memo)
            await session.commit()

        if decision.decision == "GO":
            await publish_stage_event(
                self.bus,
                trace_id=event.trace_id,
                event_type=EventType.COMMITTEE_GO,
                stage=PipelineStage.COMMITTEE.value,
                symbol=event.symbol,
                market=event.market.value,
                payload={
                    "setup": setup,
                    "risk": risk,
                    "decision": decision.model_dump(),
                    "capital_allocation_pct": decision.capital_allocation_pct,
                },
                memo=decision.thesis,
            )
        else:
            await publish_stage_event(
                self.bus,
                trace_id=event.trace_id,
                event_type=EventType.COMMITTEE_NO_GO,
                stage=PipelineStage.COMMITTEE.value,
                symbol=event.symbol,
                market=event.market.value,
                payload={"decision": decision.model_dump()},
                memo=decision.thesis,
            )

        logger.info(
            "committee_decision",
            symbol=event.symbol,
            decision=decision.decision,
            allocation=decision.capital_allocation_pct,
        )

    async def _gather_memos(self, trace_id: str) -> list[dict]:
        from sqlalchemy import select

        async with async_session() as session:
            result = await session.execute(
                select(AgentMemo).where(AgentMemo.trace_id == trace_id)
            )
            memos = result.scalars().all()
            return [
                {"stage": m.stage, "memo": m.memo, "payload": m.payload or {}}
                for m in memos
            ]

    async def _deliberate(
        self, event: TradeEvent, setup: dict, risk: dict, memos: list[dict]
    ) -> CommitteeDecision:
        scores = setup.get("scores", {})
        if isinstance(scores, dict) and scores:
            score_total = float(scores.get("total") or sum(
                v for v in scores.values() if isinstance(v, (int, float))
            ))
        else:
            score_total = float(event.payload.get("total_score") or 0)

        if not settings.is_paper and settings.anthropic_api_key:
            decision = await self._llm_deliberate(event, setup, risk, memos, score_total)
            if decision:
                return decision
        return self._rule_deliberate(event, setup, risk, score_total, memos)

    def _sanitize_decision(self, decision: CommitteeDecision, risk: dict) -> CommitteeDecision:
        """Defense-in-depth: committee cannot override risk engine rejections."""
        if not risk.get("approved", False):
            return CommitteeDecision(
                decision="NO_GO",
                thesis="Risk engine veto: trade cannot proceed without risk approval.",
                bull_case=decision.bull_case,
                bear_case=decision.bear_case + ["Risk engine did not approve"],
                risk_summary="Blocked by risk veto",
                capital_allocation_pct=0.0,
                dissent=decision.thesis,
            )

        allocation = min(max(decision.capital_allocation_pct, 0.0), 1.0)
        if decision.decision == "GO" and allocation <= 0:
            return CommitteeDecision(
                decision="NO_GO",
                thesis="Zero capital allocation — trade blocked.",
                bull_case=decision.bull_case,
                bear_case=decision.bear_case,
                risk_summary=decision.risk_summary,
                capital_allocation_pct=0.0,
            )

        if allocation != decision.capital_allocation_pct:
            return decision.model_copy(update={"capital_allocation_pct": allocation})
        return decision

    def _rule_deliberate(
        self, event: TradeEvent, setup: dict, risk: dict, score_total: float,
        memos: list[dict] | None = None,
    ) -> CommitteeDecision:
        direction = setup.get("direction", "LONG")
        levels = setup.get("levels", {})
        scores = setup.get("scores") or {}
        rr = 0
        entry = levels.get("entry", 0)
        stop = levels.get("stop", 0)
        target = levels.get("target", 0)
        if entry and stop:
            risk_dist = abs(entry - stop)
            reward_dist = abs(target - entry)
            rr = reward_dist / risk_dist if risk_dist > 0 else 0
        stop_pct = (abs(entry - stop) / entry * 100) if entry else 0.0

        if not levels_are_sane(direction, entry, stop, target):
            return CommitteeDecision(
                decision="NO_GO",
                thesis=f"{event.symbol} levels are inverted vs {direction} (entry {entry}, stop {stop}, target {target}).",
                bull_case=[],
                bear_case=["Take-profit is on the wrong side of entry"],
                risk_summary="Trade rejected: invalid geometry",
                capital_allocation_pct=0.0,
            )

        conflict = self._desk_conflict(direction, memos or [])

        desks = self._desk_brief(memos or [])
        bull_pts = desks["bull"] or [
            f"Composite score {score_total:.0f}/100",
            f"R:R {rr:.1f} with defined stop",
            "Risk engine approved",
        ]
        bear_pts = desks["bear"] or [
            "Tape can reverse through a tight stop",
            "Single-name gap risk",
        ]
        if isinstance(scores, dict) and scores:
            factors = ", ".join(
                f"{k} {v:.0f}" for k, v in scores.items() if isinstance(v, (int, float))
            )
            if factors:
                bull_pts.insert(0, f"Factors: {factors}")

        from src.learning.adaptive import rules
        from src.learning.judgment import judge_trade

        judged = judge_trade(
            event.symbol,
            direction,
            score_total,
            bool(risk.get("approved", False)),
            setup,
            rules,
        )
        bull_pts = (judged.supports[:3] + bull_pts)[:8]
        bear_pts = (judged.objections[:4] + bear_pts)[:8]
        if rules.require_candle:
            bear_pts.append("Learning rule: last bar must confirm (hammer/engulfing), not a doji or chase")

        if conflict:
            return CommitteeDecision(
                decision="NO_GO",
                thesis=f"{event.symbol} {direction} blocked: {conflict}. {desks['line']}",
                bull_case=bull_pts[:4],
                bear_case=bear_pts[:6] + [conflict],
                risk_summary="Trade rejected: desks disagree with direction",
                capital_allocation_pct=0.0,
            )

        if judged.go:
            thesis = (
                f"{event.symbol} {direction} {score_total:.0f}/100, R:R {rr:.1f}. "
                f"Plan ${float(entry):.2f} / stop ${float(stop):.2f} ({stop_pct:.1f}%) / "
                f"target ${float(target):.2f}. {judged.thesis_tail} {desks['line']}"
            )
            return CommitteeDecision(
                decision="GO",
                thesis=thesis,
                bull_case=bull_pts[:6],
                bear_case=bear_pts[:6],
                risk_summary=(
                    f"Risk {risk.get('risk_pct', 0.01):.1%} of equity; "
                    f"stop {stop_pct:.1f}% away; size {risk.get('position_size', 0):.2f} sh"
                ),
                capital_allocation_pct=judged.allocation,
            )

        return CommitteeDecision(
            decision="NO_GO",
            thesis=(
                f"{event.symbol} {judged.veto or judged.thesis_tail}. {desks['line']}"
            ),
            bull_case=bull_pts[:4],
            bear_case=bear_pts[:6] + ([judged.veto] if judged.veto else []),
            risk_summary="Trade rejected by blended history+live judgment",
            capital_allocation_pct=0.0,
        )

    def _desk_brief(self, memos: list[dict]) -> dict:
        roles = ("news", "fundamental", "technical", "quant", "bull", "bear")
        stances = []
        bull: list[str] = []
        bear: list[str] = []
        for m in memos:
            if not isinstance(m, dict):
                continue
            stage = m.get("stage")
            if stage not in roles:
                continue
            payload = m.get("payload") or {}
            stance = payload.get("stance") or "neutral"
            stances.append(f"{stage}={stance}")
            pts = list(payload.get("points") or [])
            bucket = bull if stance == "bullish" else bear if stance == "bearish" else None
            if bucket is not None:
                if payload.get("summary"):
                    bucket.append(f"{stage}: {payload['summary']}")
                for pt in pts[:2]:
                    bucket.append(f"{stage}: {pt}")
        line = "Desks: " + ", ".join(stances) if stances else "No specialist notes yet."
        return {"line": line, "bull": bull, "bear": bear}

    def _desk_conflict(self, direction: str, memos: list[dict]) -> str | None:
        tech = None
        bullish = 0
        bearish = 0
        for m in memos:
            if not isinstance(m, dict):
                continue
            stage = m.get("stage")
            if stage not in ("news", "fundamental", "technical", "quant"):
                continue
            stance = (m.get("payload") or {}).get("stance") or "neutral"
            if stage == "technical":
                tech = stance
            if stance == "bullish":
                bullish += 1
            elif stance == "bearish":
                bearish += 1
        if direction == "LONG" and tech == "bearish":
            return "Technical desk is bearish against a LONG"
        if direction == "SHORT" and tech == "bullish":
            return "Technical desk is bullish against a SHORT"
        if direction == "LONG" and bearish > bullish:
            return f"Specialist desks net bearish ({bearish} vs {bullish})"
        if direction == "SHORT" and bullish > bearish:
            return f"Specialist desks net bullish ({bullish} vs {bearish})"
        return None

    async def _llm_deliberate(
        self, event: TradeEvent, setup: dict, risk: dict, memos: list[dict], score_total: float
    ) -> CommitteeDecision | None:
        from src.llm.client import SONNET, complete

        memo_lines = []
        for m in memos:
            payload = m.get("payload") or {}
            pts = payload.get("points") or []
            block = f"[{m.get('stage')}] {m.get('memo')}"
            if pts:
                block += "\n  - " + "\n  - ".join(str(p) for p in pts[:6])
            memo_lines.append(block)

        prompt = f"""You are an investment committee reviewing a trade proposal.
Treat this like a real IC meeting: skeptical, data-driven, risk-first.
Write a specific thesis (symbol, levels, what must happen, what kills the trade).
Bull and bear cases must be concrete bullets from the desks, not generic risk language.

Symbol: {event.symbol}
Market: {event.market.value}
Setup: {json.dumps(setup, indent=2)}
Risk Assessment: {json.dumps(risk, indent=2)}
Agent Memos:
{chr(10).join(memo_lines)}

Respond ONLY with valid JSON matching this schema:
{{
  "decision": "GO" or "NO_GO" or "DEFER",
  "thesis": "one paragraph with levels and desk split",
  "bull_case": ["specific point", "specific point", "specific point"],
  "bear_case": ["specific point", "specific point", "specific point"],
  "risk_summary": "stop distance, size, what invalidates",
  "capital_allocation_pct": 0.0 to 1.0,
  "dissent": null or "string"
}}

Rules: Never approve if risk.approved is false. Can reduce allocation but never increase beyond 1.0."""
        result = await complete(
            prompt,
            purpose="committee",
            model=settings.llm_committee_model or SONNET,
            max_tokens=800,
        )
        if not result or result.capped or not result.text:
            if result and result.capped:
                logger.info("committee_cap_fallback", symbol=event.symbol)
            return None
        from src.llm.client import parse_json_object

        data = parse_json_object(result.text)
        if not data:
            logger.warning("llm_committee_failed", preview=result.text[:240])
            return None
        try:
            return CommitteeDecision.model_validate(data)
        except Exception as e:
            logger.warning("llm_committee_failed", error=str(e))
            return None
