from time import time
from uuid import uuid4

from src.bus.events import EventBus, publish_stage_event
from src.config import settings
from src.logging_config import logger
from src.markets.alpaca.adapter import AlpacaAdapter
from src.markets.alpaca.sessions import MarketSession
from src.markets.registry import MarketRegistry
from src.models.db import AgentMemo, ScanResult, async_session
from src.models.schemas import EventType, MarketType, PipelineStage


class ResearchAgent:
    """Scans US equities via batch snapshots, deep-dives only on flagged names."""

    def __init__(self, registry: MarketRegistry, bus: EventBus) -> None:
        self.registry = registry
        self.bus = bus
        self.scanned_count = 0
        self.flagged_count = 0
        self._cycle_scanned = 0
        self._recent_flags: dict[str, float] = {}

    async def run_scan(self) -> int:
        flagged = 0
        self._cycle_scanned = 0

        async with async_session() as session:
            for adapter in self.registry.all():
                if isinstance(adapter, AlpacaAdapter):
                    trading_session = await adapter.trading_session()
                    if trading_session is MarketSession.CLOSED:
                        logger.info("market_closed", market=adapter.market_type.value)
                        continue
                    logger.info("trading_session", session=trading_session.value)
                    candidates = await self._scan_alpaca_batch(
                        adapter, session, trading_session=trading_session
                    )
                else:
                    if not adapter.is_market_open() and adapter.market_type == MarketType.US_EQUITY:
                        logger.info("market_closed", market=adapter.market_type.value)
                        continue
                    candidates = await self._scan_legacy(adapter, session)

                flagged += candidates

            await session.commit()

        self.scanned_count += self._cycle_scanned
        logger.info(
            "scan_complete",
            scanned=self._cycle_scanned,
            total_scanned=self.scanned_count,
            flagged=flagged,
        )
        return flagged

    async def _scan_alpaca_batch(
        self,
        adapter: AlpacaAdapter,
        session,
        trading_session: MarketSession | None = None,
    ) -> int:
        flagged = 0
        batch = await adapter.scan_market_batch(trading_session=trading_session)
        self._cycle_scanned += len(batch)

        movers = [
            r for r in batch
            if abs(r["momentum_pct"]) >= settings.scan_momentum_threshold
            or abs(r["volume_change_pct"]) >= settings.scan_volume_threshold
        ]
        movers.sort(
            key=lambda r: max(abs(r["momentum_pct"]), abs(r["volume_change_pct"]) / 10),
            reverse=True,
        )
        movers = movers[: settings.scan_max_flagged]
        mover_symbols = {m["symbol"] for m in movers}

        for item in batch:
            scan = ScanResult(
                symbol=item["symbol"],
                market=item["market"].value,
                price=item["price"],
                volume_change_pct=item["volume_change_pct"],
                momentum_pct=item["momentum_pct"],
                volatility_pct=item["volatility_pct"],
                status="flagged" if item["symbol"] in mover_symbols else "scanned",
            )
            session.add(scan)

        for item in movers:
            flagged += 1
            self.flagged_count += 1
            await self._publish_candidate(session, item)

        return flagged

    async def _scan_legacy(self, adapter, session) -> int:
        flagged = 0
        quotes = await adapter.scan_market()
        self._cycle_scanned += len(quotes)

        for quote in quotes:
            bars = await adapter.get_bars(quote.symbol, limit=20)
            if len(bars) < 5:
                continue

            vol_change = 0.0
            if len(bars) >= 2:
                vol_change = (bars[-1].volume - bars[-2].volume) / max(bars[-2].volume, 1) * 100
            mom_change = (bars[-1].close - bars[0].close) / bars[0].close * 100
            volatility = (bars[-1].high - bars[-1].low) / bars[-1].close * 100

            item = {
                "symbol": quote.symbol,
                "market": adapter.market_type,
                "sector": None,
                "price": quote.price,
                "momentum_pct": round(mom_change, 2),
                "volume_change_pct": round(vol_change, 2),
                "volatility_pct": round(volatility, 2),
            }
            session.add(
                ScanResult(
                    symbol=quote.symbol,
                    market=adapter.market_type.value,
                    price=quote.price,
                    volume_change_pct=item["volume_change_pct"],
                    momentum_pct=item["momentum_pct"],
                    volatility_pct=item["volatility_pct"],
                    status="scanned",
                )
            )

            if abs(mom_change) >= settings.scan_momentum_threshold or abs(vol_change) >= settings.scan_volume_threshold:
                flagged += 1
                self.flagged_count += 1
                await self._publish_candidate(session, item)

        return flagged

    async def _publish_candidate(self, session, item: dict) -> None:
        symbol = item["symbol"]
        now = time()
        last = self._recent_flags.get(symbol, 0)
        if now - last < 600:
            return
        self._recent_flags[symbol] = now
        trace_id = str(uuid4())
        market = item["market"]
        market_val = market.value if hasattr(market, "value") else market

        memo = AgentMemo(
            trace_id=trace_id,
            stage=PipelineStage.RESEARCH.value,
            symbol=item["symbol"],
            market=market_val,
            memo=(
                f"Flagged: momentum={item['momentum_pct']:.1f}%, "
                f"vol_change={item['volume_change_pct']:.1f}%"
            ),
            payload={
                "price": item["price"],
                "momentum": item["momentum_pct"],
                "volume_change": item["volume_change_pct"],
                "sector": item.get("sector"),
            },
        )
        session.add(memo)

        await publish_stage_event(
            self.bus,
            trace_id=trace_id,
            event_type=EventType.CANDIDATE_FOUND,
            stage=PipelineStage.RESEARCH.value,
            symbol=item["symbol"],
            market=market_val,
            payload={
                "price": item["price"],
                "momentum_pct": item["momentum_pct"],
                "volume_change_pct": item["volume_change_pct"],
                "volatility_pct": item["volatility_pct"],
                "sector": item.get("sector"),
            },
            memo=memo.memo,
        )
