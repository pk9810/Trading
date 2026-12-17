import asyncio
import json

from src.agents.analysts.bear import BearAnalyst
from src.agents.analysts.bull import BullAnalyst
from src.agents.analysts.fundamental import FundamentalAnalyst
from src.agents.analysts.news import NewsAnalyst
from src.agents.analysts.quant import QuantAnalyst
from src.agents.analysts.technical import TechnicalAnalyst
from src.bus.events import EventBus, publish_stage_event
from src.config import settings
from src.logging_config import logger
from src.markets.registry import MarketRegistry
from src.models.db import AgentMemo, async_session
from src.models.schemas import AnalystReport, EventType, PipelineStage, TradeEvent


class AnalystPanel:
    """News → fundamental / technical / quant → bull vs bear, then hand off to backtest."""

    def __init__(self, registry: MarketRegistry, bus: EventBus) -> None:
        self.registry = registry
        self.bus = bus
        self.news = NewsAnalyst()
        self.fundamental = FundamentalAnalyst()
        self.technical = TechnicalAnalyst()
        self.quant = QuantAnalyst()
        self.bull = BullAnalyst()
        self.bear = BearAnalyst()

    async def handle(self, event: TradeEvent) -> None:
        if event.event_type != EventType.SETUP_SCORED:
            return

        setup = event.payload.get("setup") or {}
        total_score = float(event.payload.get("total_score") or 0)
        adapter = self.registry.get(event.market)
        try:
            articles = await asyncio.wait_for(self.news.fetch(adapter, event.symbol), timeout=10)
        except Exception as e:
            logger.warning("news_fetch_timeout", symbol=event.symbol, error=str(e))
            articles = []
        try:
            bars = await asyncio.wait_for(
                adapter.get_bars(event.symbol, timeframe="1H", limit=100),
                timeout=15,
            )
        except Exception as e:
            logger.warning("analyst_bars_timeout", symbol=event.symbol, error=str(e))
            bars = []
        sector = setup.get("sector") or event.payload.get("sector")

        news_r = self.news.analyze(event.symbol, articles)
        if settings.local_news_enabled and settings.is_paper:
            from src.llm.local_news import analyze_news

            news_r = await analyze_news(event.symbol, articles, news_r)
        fund_r = self.fundamental.analyze(event.symbol, articles, sector)
        tech_r = self.technical.analyze(event.symbol, bars, setup)
        quant_r = self.quant.analyze(event.symbol, bars, setup)
        base = [news_r, fund_r, tech_r, quant_r]

        if total_score >= 80 and not settings.is_paper:
            enriched = await self._llm_enrich(event.symbol, setup, base, articles)
            if enriched:
                base = enriched

        bull_r = self.bull.analyze(event.symbol, base, setup)
        bear_r = self.bear.analyze(event.symbol, base, setup)
        reports = base + [bull_r, bear_r]

        async with async_session() as session:
            for r in reports:
                session.add(
                    AgentMemo(
                        trace_id=event.trace_id,
                        stage=r.role,
                        symbol=event.symbol,
                        market=event.market.value,
                        memo=f"{r.role}: {r.stance} — {r.summary}",
                        payload=r.model_dump(),
                    )
                )
            await session.commit()

        await publish_stage_event(
            self.bus,
            trace_id=event.trace_id,
            event_type=EventType.ANALYSTS_READY,
            stage=PipelineStage.ANALYSTS.value,
            symbol=event.symbol,
            market=event.market.value,
            payload={
                "setup": setup,
                "total_score": total_score,
                "analysts": {r.role: r.model_dump() for r in reports},
            },
            memo=f"Panel: news={news_r.stance} fund={fund_r.stance} tech={tech_r.stance} "
            f"quant={quant_r.stance} bull={bull_r.stance} bear={bear_r.stance}",
        )
        logger.info(
            "analyst_panel_complete",
            symbol=event.symbol,
            news=news_r.stance,
            fundamental=fund_r.stance,
            technical=tech_r.stance,
            quant=quant_r.stance,
        )

    async def _llm_enrich(
        self,
        symbol: str,
        setup: dict,
        reports: list[AnalystReport],
        articles: list[dict],
    ) -> list[AnalystReport] | None:
        from src.llm.client import HAIKU, complete

        headlines = [a.get("headline") for a in articles[:6] if a.get("headline")]
        prompt = f"""You are a six-desk equity research panel for {symbol}.
Given facts, rewrite news, fundamental, technical, and quant notes. Stay grounded; no invented numbers.

Setup JSON:
{json.dumps(setup)[:1800]}

Desk drafts:
{json.dumps([r.model_dump() for r in reports])[:2500]}

Headlines:
{json.dumps(headlines)}

Return ONLY JSON. Each desk needs a 1-sentence summary and 4-6 specific bullet points (numbers, levels, headlines — no filler):
{{
  "news": {{"stance":"bullish|bearish|neutral","confidence":0-1,"summary":"...","points":["..."]}},
  "fundamental": {{"stance":"...","confidence":0-1,"summary":"...","points":["..."]}},
  "technical": {{"stance":"...","confidence":0-1,"summary":"...","points":["..."]}},
  "quant": {{"stance":"...","confidence":0-1,"summary":"...","points":["..."]}}
}}
"""
        result = await complete(
            prompt,
            purpose="analysts",
            model=settings.llm_analyst_model or HAIKU,
            max_tokens=700,
        )
        if not result or result.capped or not result.text:
            return None
        from src.llm.client import parse_json_object

        data = parse_json_object(result.text)
        if not data:
            logger.warning("analyst_llm_parse_failed", preview=result.text[:240], symbol=symbol)
            return None

        by_role = {r.role: r for r in reports}
        for role in ("news", "fundamental", "technical", "quant"):
            chunk = data.get(role) or {}
            if role not in by_role or not isinstance(chunk, dict):
                continue
            current = by_role[role]
            by_role[role] = AnalystReport(
                role=role,
                stance=chunk.get("stance") or current.stance,
                confidence=float(chunk.get("confidence") or current.confidence),
                summary=chunk.get("summary") or current.summary,
                points=list(chunk.get("points") or current.points)[:8],
                headlines=current.headlines,
            )
        return [by_role[r.role] for r in reports]
