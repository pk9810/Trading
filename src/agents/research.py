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

CANDIDATE_COOLDOWN_SECONDS = 10 * 60
EXPLORATION_SLOTS = 5


class ResearchAgent:
    """Scans US equities via batch snapshots and fairly schedules bounded deep dives."""

    def __init__(self, registry: MarketRegistry, bus: EventBus) -> None:
        self.registry = registry
        self.bus = bus
        self.scanned_count = 0
        self.flagged_count = 0
        self._cycle_scanned = 0
        self._cycle_candidate_cap = 0
        self._cycle_raw_movers = 0
        self._cycle_eligible_movers = 0
        self._cycle_cooldown_skipped = 0
        self._cycle_activity_deferred = 0
        self._cycle_exploration_eligible = 0
        self._cycle_exploration_selected = 0
        self._recent_flags: dict[str, float] = {}

    async def run_scan(self) -> int:
        flagged = 0
        self._cycle_scanned = 0
        self._cycle_candidate_cap = 0
        self._cycle_raw_movers = 0
        self._cycle_eligible_movers = 0
        self._cycle_cooldown_skipped = 0
        self._cycle_activity_deferred = 0
        self._cycle_exploration_eligible = 0
        self._cycle_exploration_selected = 0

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
            candidate_cap=self._cycle_candidate_cap,
            flagged=flagged,
            raw_movers=self._cycle_raw_movers,
            eligible_movers=self._cycle_eligible_movers,
            cooldown_skipped=self._cycle_cooldown_skipped,
            activity_deferred=self._cycle_activity_deferred,
            exploration_eligible=self._cycle_exploration_eligible,
            exploration_selected=self._cycle_exploration_selected,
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

        candidates, selection = self._select_candidates(
            batch, now=time(), limit=adapter.analysis_request_budget()
        )
        self._cycle_candidate_cap = selection["candidate_cap"]
        self._cycle_raw_movers += selection["raw_movers"]
        self._cycle_eligible_movers += selection["eligible_movers"]
        self._cycle_cooldown_skipped += selection["cooldown_skipped"]
        self._cycle_activity_deferred += selection["activity_deferred"]
        self._cycle_exploration_eligible += selection["exploration_eligible"]
        self._cycle_exploration_selected += selection["exploration_selected"]
        mover_symbols = {
            item["symbol"] for item, reason in candidates if reason == "mover"
        }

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

        for item, reason in candidates:
            flagged += 1
            self.flagged_count += 1
            await self._publish_candidate(session, item, selection_reason=reason)

        return flagged

    @staticmethod
    def _mover_strength(item: dict) -> float:
        return max(abs(item["momentum_pct"]), abs(item["volume_change_pct"]) / 10)

    @staticmethod
    def _is_mover(item: dict) -> bool:
        return (
            abs(item["momentum_pct"]) >= settings.scan_momentum_threshold
            or abs(item["volume_change_pct"]) >= settings.scan_volume_threshold
        )

    def _select_movers(
        self, batch: list[dict], now: float, limit: int | None = None
    ) -> tuple[list[dict], dict[str, int]]:
        """Fill deep-analysis slots with eligible movers, least recently published first."""
        raw = [item for item in batch if self._is_mover(item)]
        # A current quote does not imply current bars. Defer only explicit stale
        # snapshot activity; AnalyzeAgent still performs the authoritative check.
        ranked = [item for item in raw if not item.get("snapshot_activity_stale", False)]
        ranked.sort(key=self._mover_strength, reverse=True)

        # Apply cooldown before the cap: recently published leaders must not consume
        # slots that could analyze fresh names. Never-published names go first, then
        # the longest-waiting names, preserving mover strength as the tie-breaker.
        eligible = [
            item for item in ranked
            if now - self._recent_flags.get(item["symbol"], 0) >= CANDIDATE_COOLDOWN_SECONDS
        ]
        eligible.sort(
            key=lambda item: (
                self._recent_flags.get(item["symbol"], 0),
                -self._mover_strength(item),
            )
        )
        cap = settings.scan_max_flagged if limit is None else max(0, limit)
        selected = eligible[:cap]
        return selected, {
            "raw_movers": len(raw),
            "eligible_movers": len(eligible),
            "cooldown_skipped": len(ranked) - len(eligible),
            "activity_deferred": len(raw) - len(ranked),
        }

    def _select_candidates(
        self, batch: list[dict], now: float, limit: int | None = None
    ) -> tuple[list[tuple[dict, str]], dict[str, int]]:
        """Combine mover discovery with bounded full-universe exploration."""
        cap = (
            settings.scan_max_flagged
            if limit is None
            else min(settings.scan_max_flagged, max(0, limit))
        )
        reserved_exploration = max(0, min(EXPLORATION_SLOTS, cap))
        mover_limit = max(0, cap - reserved_exploration)
        movers, stats = self._select_movers(batch, now, limit=mover_limit)
        # Do not waste slots when too few movers are usable. Reserved exploration
        # capacity remains intact, while unused mover capacity joins the rotation.
        exploration_limit = max(0, cap - len(movers))

        exploration_pool = [
            item for item in batch
            if not self._is_mover(item)
            and now - self._recent_flags.get(item["symbol"], 0) >= CANDIDATE_COOLDOWN_SECONDS
        ]
        exploration = [
            item for item in exploration_pool
            if not item.get("snapshot_activity_stale", False)
        ]
        # Never-published and longest-waiting names retain priority. Within those
        # groups, analyze near-movers before arbitrary flat snapshot order.
        exploration.sort(
            key=lambda item: (
                self._recent_flags.get(item["symbol"], 0),
                -self._mover_strength(item),
            )
        )
        selected_exploration = exploration[:exploration_limit]
        candidates = [(item, "mover") for item in movers]
        candidates.extend((item, "universe_rotation") for item in selected_exploration)
        stats.update(
            {
                "activity_deferred": (
                    stats["activity_deferred"] + len(exploration_pool) - len(exploration)
                ),
                "candidate_cap": cap,
                "exploration_eligible": len(exploration),
                "exploration_selected": len(selected_exploration),
            }
        )
        return candidates, stats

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

    async def _publish_candidate(
        self, session, item: dict, selection_reason: str = "mover"
    ) -> None:
        symbol = item["symbol"]
        now = time()
        last = self._recent_flags.get(symbol, 0)
        if now - last < CANDIDATE_COOLDOWN_SECONDS:
            return
        self._recent_flags[symbol] = now
        trace_id = str(uuid4())
        market = item["market"]
        market_val = market.value if hasattr(market, "value") else market
        selection_label = "Flagged mover" if selection_reason == "mover" else "Universe rotation"

        memo = AgentMemo(
            trace_id=trace_id,
            stage=PipelineStage.RESEARCH.value,
            symbol=item["symbol"],
            market=market_val,
            memo=(
                f"{selection_label}: momentum={item['momentum_pct']:.1f}%, "
                f"vol_change={item['volume_change_pct']:.1f}%"
            ),
            payload={
                "price": item["price"],
                "momentum": item["momentum_pct"],
                "volume_change": item["volume_change_pct"],
                "sector": item.get("sector"),
                "selection_reason": selection_reason,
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
                "selection_reason": selection_reason,
            },
            memo=memo.memo,
        )
