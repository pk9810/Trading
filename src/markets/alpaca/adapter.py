import asyncio
import hashlib
import math
import uuid
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import httpx

from src.config import settings
from src.logging_config import logger
from src.markets.alpaca.coordinator import EntryCoordinator
from src.markets.alpaca.sessions import (
    NY_TZ,
    MarketSession,
    TradingDay,
    intraday_deadlines,
    parse_calendar,
    session_at,
    trade_date_at,
)
from src.markets.alpaca.universe import UniverseManager
from src.markets.base import MarketAdapter
from src.markets.errors import BrokerDataUnavailable, MarketDataUnavailable
from src.markets.freshness import MAX_ANALYSIS_BAR_AGE
from src.models.db import async_session as default_session_factory
from src.models.schemas import (
    Bar,
    MarketType,
    OrderRequest,
    OrderResult,
    Position,
    Quote,
    SymbolMeta,
    TradeDirection,
)

EXTENDED_QUOTE_MAX_AGE = timedelta(minutes=15)
DOWNSTREAM_DATA_REQUEST_RESERVE = 20
TERMINAL_ORDER_STATUSES = {"filled", "canceled", "rejected", "expired"}
FEE_ACTIVITY_TYPES = {"FEE", "TAF", "CAT", "REG", "DIVFEE", "CFEE"}


class AlpacaAdapter(MarketAdapter):
    market_type = MarketType.US_EQUITY

    def __init__(self, *, entry_coordinator: EntryCoordinator | None = None) -> None:
        base = "https://paper-api.alpaca.markets" if settings.alpaca_paper else "https://api.alpaca.markets"
        data_base = "https://data.alpaca.markets"
        self._headers = {
            "APCA-API-KEY-ID": settings.alpaca_api_key,
            "APCA-API-SECRET-KEY": settings.alpaca_secret_key,
        }
        self._base = base
        self._data_base = data_base
        self._client = httpx.AsyncClient(headers=self._headers, timeout=15.0)
        self._universe = UniverseManager(self._client, base)
        self._calendar_days: dict[date, TradingDay] = {}
        self._calendar_start: date | None = None
        self._calendar_end: date | None = None
        self._calendar_fetched_at: datetime | None = None
        self._data_rate_limit = 200
        self._data_rate_remaining = 200
        self._data_rate_reset = 0
        self._last_snapshot_request_count = 0
        # Actual coordinated entry results are the only normal ownership source.
        # Agents supply their DB session factory for durable/cross-process fencing.
        account_key = hashlib.sha256(f"{base}|{settings.alpaca_api_key}".encode()).hexdigest()
        self._entry_coordinator = entry_coordinator or EntryCoordinator(account_key)

    @staticmethod
    def _coordination_factory(session_factory):
        # Default construction is durable too: separate adapter instances and
        # workers must never silently fall back to opposing in-memory fences.
        return session_factory if session_factory is not None else default_session_factory

    def _observe_data_rate_limit(self, headers) -> None:
        """Track the conservative remaining budget reported by Alpaca data responses."""
        try:
            limit = int(headers.get("x-ratelimit-limit", self._data_rate_limit))
            remaining = int(headers["x-ratelimit-remaining"])
            reset = int(headers["x-ratelimit-reset"])
        except (KeyError, TypeError, ValueError):
            return
        now = int(datetime.now(UTC).timestamp())
        self._data_rate_limit = max(1, limit)
        if reset > self._data_rate_reset or self._data_rate_reset <= now:
            self._data_rate_reset = reset
            self._data_rate_remaining = max(0, remaining)
        elif reset == self._data_rate_reset:
            self._data_rate_remaining = min(
                self._data_rate_remaining, max(0, remaining)
            )

    def analysis_request_budget(self, now: datetime | None = None) -> int:
        """Candidate bar budget after reserving the next scan and downstream requests."""
        current = now or datetime.now(UTC)
        remaining = (
            self._data_rate_limit
            if current.timestamp() >= self._data_rate_reset
            else self._data_rate_remaining
        )
        reserved = self._last_snapshot_request_count + DOWNSTREAM_DATA_REQUEST_RESERVE
        return max(0, remaining - reserved)

    def is_market_open(self) -> bool:
        return self._routing_session() is not MarketSession.CLOSED

    async def trading_session(
        self, now: datetime | None = None, *, require_known: bool = False
    ) -> MarketSession:
        now = now or datetime.now(UTC)
        if not self._calendar_covers(now) or self._calendar_stale():
            await self._refresh_calendar(now)
        if not self._calendar_covers(now):
            logger.warning("alpaca_calendar_unavailable")
            if require_known:
                raise MarketDataUnavailable("Alpaca calendar is unavailable")
            # Order routing remains fail-closed, while protection monitoring can
            # distinguish this outage from a confirmed closed market.
            return MarketSession.CLOSED
        return session_at(now, self._calendar_days)

    def _intraday_deadlines(self, now: datetime | None = None) -> tuple[datetime, datetime] | None:
        # Callers first require a known REGULAR session. A missing calendar is
        # therefore rejected by trading_session rather than treated as an entry
        # or liquidation window here.
        now = now or datetime.now(UTC)
        days = self._calendar_days if self._calendar_covers(now) else {}
        return intraday_deadlines(
            now,
            days,
            entry_minutes_before_close=settings.intraday_entry_cutoff_before_close_minutes,
            liquidation_minutes_before_close=(
                settings.intraday_liquidation_before_close_minutes
            ),
        )

    def intraday_entry_cutoff_passed(self, now: datetime | None = None) -> bool:
        now = now or datetime.now(UTC)
        deadlines = self._intraday_deadlines(now)
        return bool(deadlines and now.astimezone(NY_TZ) >= deadlines[0])

    def intraday_liquidation_due(self, now: datetime | None = None) -> bool:
        now = now or datetime.now(UTC)
        deadlines = self._intraday_deadlines(now)
        return bool(deadlines and now.astimezone(NY_TZ) >= deadlines[1])

    def _routing_session(self, now: datetime | None = None) -> MarketSession:
        """Synchronous reads use only the cached Alpaca calendar; never invent holidays."""
        now = now or datetime.now(UTC)
        days = self._calendar_days if self._calendar_covers(now) else {}
        return session_at(now, days)

    def _calendar_covers(self, now: datetime) -> bool:
        if not self._calendar_days or not self._calendar_start or not self._calendar_end:
            return False
        local_date = now.astimezone(NY_TZ).date()
        return self._calendar_start <= local_date <= self._calendar_end

    def _calendar_stale(self) -> bool:
        if not self._calendar_fetched_at:
            return True
        return datetime.now(UTC) - self._calendar_fetched_at > timedelta(hours=6)

    async def _refresh_calendar(self, now: datetime) -> None:
        local_date = now.astimezone(NY_TZ).date()
        start = local_date - timedelta(days=10)
        end = local_date + timedelta(days=21)
        try:
            resp = await self._client.get(
                f"{self._base}/v2/calendar",
                params={"start": start.isoformat(), "end": end.isoformat()},
            )
            if resp.status_code != 200:
                logger.warning("alpaca_calendar_http", status=resp.status_code)
                return
            days = parse_calendar(resp.json() or [])
            if not days:
                logger.warning("alpaca_calendar_empty")
                return
            self._calendar_days = days
            self._calendar_start = start
            self._calendar_end = end
            self._calendar_fetched_at = datetime.now(UTC)
        except Exception as exc:  # noqa: BLE001
            logger.warning("alpaca_calendar_failed", error=str(exc))

    async def get_universe(self) -> list[SymbolMeta]:
        return await self._universe.get_symbols()

    async def get_quote(self, symbol: str) -> Quote:
        """Return only a timestamped, valid broker quote; never invent a price."""
        session = await self.trading_session()
        if session is MarketSession.CLOSED:
            raise MarketDataUnavailable(f"Market is closed for {symbol}")
        feed = session.data_feed
        try:
            resp = await self._client.get(
                f"{self._data_base}/v2/stocks/{symbol}/quotes/latest",
                params={"feed": feed},
            )
        except Exception as exc:
            raise MarketDataUnavailable(f"Quote request failed for {symbol}: {exc}") from exc
        self._observe_data_rate_limit(getattr(resp, "headers", {}))
        if resp.status_code != 200:
            raise MarketDataUnavailable(f"{feed} quote returned HTTP {resp.status_code}")
        data = (resp.json() or {}).get("quote") or {}
        bid, ask, timestamp = self._validated_bid_ask(symbol, data, feed)
        return Quote(
            symbol=symbol,
            price=round((bid + ask) / 2, 4),
            bid=bid,
            ask=ask,
            timestamp=timestamp,
            feed=feed,
        )

    async def get_quotes(self, symbols: list[str]) -> dict[str, Quote]:
        """Fetch one authoritative latest-quote batch for a bounded watchlist.

        Each symbol is validated independently. Missing, stale, future-dated, or
        malformed entries are absent from the result so callers retain their
        existing fail-closed quote-unavailable path for that symbol.
        """
        ordered = list(dict.fromkeys(str(symbol).upper() for symbol in symbols if symbol))
        if not ordered:
            return {}
        session = await self.trading_session()
        if session is MarketSession.CLOSED:
            raise MarketDataUnavailable("Market is closed for the quote watchlist")
        feed = session.data_feed
        try:
            resp = await self._client.get(
                f"{self._data_base}/v2/stocks/quotes/latest",
                params={"symbols": ",".join(ordered), "feed": feed},
            )
        except Exception as exc:
            raise MarketDataUnavailable(f"Batch quote request failed: {exc}") from exc
        self._observe_data_rate_limit(getattr(resp, "headers", {}))
        if resp.status_code != 200:
            raise MarketDataUnavailable(f"{feed} batch quotes returned HTTP {resp.status_code}")
        payload = resp.json() or {}
        raw_quotes = payload.get("quotes") or {}
        if not isinstance(raw_quotes, dict):
            raise MarketDataUnavailable("Batch quote response is not a symbol mapping")
        quotes: dict[str, Quote] = {}
        for symbol in ordered:
            raw = raw_quotes.get(symbol)
            if not isinstance(raw, dict):
                logger.warning("alpaca_batch_quote_missing", symbol=symbol)
                continue
            try:
                bid, ask, timestamp = self._validated_bid_ask(symbol, raw, feed)
            except MarketDataUnavailable as exc:
                logger.warning("alpaca_batch_quote_invalid", symbol=symbol, error=str(exc))
                continue
            quotes[symbol] = Quote(
                symbol=symbol,
                price=round((bid + ask) / 2, 4),
                bid=bid,
                ask=ask,
                timestamp=timestamp,
                feed=feed,
            )
        return quotes

    async def _latest_bid_ask(self, symbol: str, session: MarketSession) -> tuple[float, float]:
        """Return a fresh extended-hours quote; never use a stale daily close."""
        if not session.extended:
            raise ValueError("Fresh extended-hours quotes require an extended session")
        resp = await self._client.get(
            f"{self._data_base}/v2/stocks/{symbol}/quotes/latest",
            params={"feed": session.data_feed},
        )
        self._observe_data_rate_limit(getattr(resp, "headers", {}))
        if resp.status_code != 200:
            raise RuntimeError(f"{session.data_feed} quote returned HTTP {resp.status_code}")
        data = resp.json().get("quote") or {}
        bid, ask, _timestamp = self._validated_bid_ask(symbol, data, session.data_feed)
        return bid, ask

    def _validated_bid_ask(self, symbol: str, data: dict, feed: str) -> tuple[float, float, datetime]:
        try:
            bid = float(data.get("bp") or 0)
            ask = float(data.get("ap") or 0)
            raw_timestamp = data.get("t")
            if not raw_timestamp:
                raise ValueError("missing quote timestamp")
            timestamp = datetime.fromisoformat(str(raw_timestamp))
            if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                raise ValueError("quote timestamp must include a timezone")
            timestamp = timestamp.astimezone(UTC)
        except (TypeError, ValueError) as exc:
            raise MarketDataUnavailable(f"No usable {feed} bid/ask for {symbol}: {exc}") from exc
        age = datetime.now(UTC) - timestamp
        max_age = min(EXTENDED_QUOTE_MAX_AGE, timedelta(seconds=settings.quote_max_age_seconds))
        if not math.isfinite(bid) or not math.isfinite(ask) or bid <= 0 or ask < bid:
            raise MarketDataUnavailable(f"No usable {feed} bid/ask for {symbol}")
        if age > max_age or age < -timedelta(minutes=5):
            raise MarketDataUnavailable(f"Stale {feed} quote for {symbol}")
        return bid, ask, timestamp

    async def get_news(self, symbol: str, limit: int = 8) -> list[dict]:
        """Latest headlines from Alpaca News API."""
        try:
            resp = await self._client.get(
                f"{self._data_base}/v1beta1/news",
                params={"symbols": symbol, "limit": limit, "include_content": False},
                timeout=8.0,
            )
            self._observe_data_rate_limit(getattr(resp, "headers", {}))
            if resp.status_code != 200:
                logger.warning("alpaca_news_http", symbol=symbol, status=resp.status_code)
                return []
            items = resp.json().get("news") or []
            headlines = []
            for item in items:
                headlines.append(
                    {
                        "headline": item.get("headline") or item.get("title") or "",
                        "summary": (item.get("summary") or "")[:400],
                        "source": item.get("source") or "",
                        "created_at": item.get("created_at") or "",
                        "url": item.get("url") or "",
                    }
                )
            return [h for h in headlines if h["headline"]]
        except Exception as e:  # noqa: BLE001
            logger.warning("alpaca_news_failed", symbol=symbol, error=str(e))
            return []

    async def get_bars(self, symbol: str, timeframe: str = "1H", limit: int = 200) -> list[Bar]:
        tf_map = {"1H": "1Hour", "4H": "4Hour", "1D": "1Day", "15Min": "15Min"}
        alpaca_tf = tf_map.get(timeframe, "1Hour")
        days = 45 if timeframe in {"1H", "15Min"} else 400
        start = (datetime.now(UTC) - timedelta(days=days)).strftime("%Y-%m-%dT00:00:00Z")
        # Use only authentic timestamped bars returned by the provider. The IEX
        # endpoint can include the active extended session; callers independently
        # require a current final bar instead of assuming session coverage.
        bars = await self._fetch_bars(symbol, alpaca_tf, start, limit, newest_first=True)
        if len(bars) < 20:
            raise MarketDataUnavailable(
                f"Insufficient real bars for {symbol}: received {len(bars)}, require 20"
            )
        return bars

    async def get_bars_history(
        self, symbol: str, timeframe: str = "1H", days: int = 365, limit: int = 5000
    ) -> list[Bar]:
        tf_map = {"1H": "1Hour", "4H": "4Hour", "1D": "1Day", "15Min": "15Min"}
        alpaca_tf = tf_map.get(timeframe, "1Hour")
        start = (datetime.now(UTC) - timedelta(days=days)).strftime("%Y-%m-%dT00:00:00Z")
        bars = await self._fetch_bars(symbol, alpaca_tf, start, limit)
        return bars

    async def _fetch_bars(
        self,
        symbol: str,
        alpaca_tf: str,
        start: str,
        limit: int,
        *,
        newest_first: bool = False,
    ) -> list[Bar]:
        out: list[Bar] = []
        seen: set[datetime] = set()
        page = None
        while len(out) < limit:
            params = {
                "timeframe": alpaca_tf,
                "limit": min(10000, limit - len(out)),
                "start": start,
                "adjustment": "split",
                "feed": "iex",
            }
            if newest_first:
                # Live indicators need the newest window. Offline history retains
                # its original earliest-first pagination from the requested start.
                params["sort"] = "desc"
            if page:
                params["page_token"] = page
            try:
                resp = await self._client.get(
                    f"{self._data_base}/v2/stocks/{symbol}/bars",
                    params=params,
                )
            except Exception as exc:
                raise MarketDataUnavailable(f"Bar request failed for {symbol}: {exc}") from exc
            self._observe_data_rate_limit(getattr(resp, "headers", {}))
            if resp.status_code != 200:
                raise MarketDataUnavailable(
                    f"Bars for {symbol} returned HTTP {resp.status_code}"
                )
            try:
                payload = resp.json() or {}
                raw = payload.get("bars") or []
                for b in raw:
                    bar = Bar(
                        timestamp=datetime.fromisoformat(b["t"]),
                        open=float(b["o"]),
                        high=float(b["h"]),
                        low=float(b["l"]),
                        close=float(b["c"]),
                        volume=float(b["v"]),
                    )
                    if bar.timestamp.tzinfo is None or bar.timestamp.utcoffset() is None:
                        raise ValueError("bar timestamp must include a timezone")
                    values = (bar.open, bar.high, bar.low, bar.close, bar.volume)
                    if (
                        not all(math.isfinite(value) for value in values)
                        or min(bar.open, bar.high, bar.low, bar.close) <= 0
                        or bar.volume < 0
                        or bar.high < max(bar.open, bar.close)
                        or bar.low > min(bar.open, bar.close)
                        or bar.high < bar.low
                    ):
                        raise ValueError("invalid OHLCV values")
                    if bar.timestamp not in seen:
                        out.append(bar)
                        seen.add(bar.timestamp)
            except (KeyError, TypeError, ValueError) as exc:
                raise MarketDataUnavailable(f"Malformed bars for {symbol}: {exc}") from exc
            page = payload.get("next_page_token")
            if not page or not raw:
                break
        return sorted(out, key=lambda bar: bar.timestamp)[:limit]

    async def scan_market_batch(
        self, trading_session: MarketSession | None = None
    ) -> list[dict]:
        """Fast batch scan via Alpaca snapshots — full listed universe when uncapped."""
        session = trading_session or await self.trading_session()
        if session is MarketSession.CLOSED:
            return []
        overnight = session is MarketSession.OVERNIGHT
        batch = await self._universe.next_scan_batch(overnight=overnight)
        if not batch:
            return []

        results: list[dict] = []
        chunk_size = 100
        symbols = [m.symbol for m in batch]
        meta_map = {m.symbol: m for m in batch}
        dropped_price = 0
        missing = 0
        chunks = [symbols[i : i + chunk_size] for i in range(0, len(symbols), chunk_size)]
        self._last_snapshot_request_count = len(chunks)
        sem = asyncio.Semaphore(8)

        async def fetch_chunk(chunk: list[str]) -> tuple[list[dict], int, int]:
            async with sem:
                parsed: list[dict] = []
                dropped = 0
                miss = 0
                try:
                    resp = await self._client.get(
                        f"{self._data_base}/v2/stocks/snapshots",
                        params={"symbols": ",".join(chunk), "feed": session.data_feed},
                    )
                    self._observe_data_rate_limit(getattr(resp, "headers", {}))
                    if resp.status_code != 200:
                        logger.warning("snapshot_http", status=resp.status_code, body=resp.text[:200])
                        return parsed, dropped, len(chunk)
                    payload = resp.json() or {}
                    snapshots = payload.get("snapshots") if isinstance(payload.get("snapshots"), dict) else payload
                    returned: set[str] = set()
                    for sym, snap in (snapshots or {}).items():
                        if not isinstance(snap, dict):
                            continue
                        returned.add(sym)
                        row = self._parse_snapshot(
                            sym, snap, meta_map.get(sym), require_fresh_quote=session.extended
                        )
                        if row:
                            parsed.append(row)
                        else:
                            dropped += 1
                    miss = len(set(chunk) - returned)
                except Exception as e:  # noqa: BLE001
                    logger.warning("snapshot_batch_failed", error=str(e), chunk=len(chunk))
                    miss = len(chunk)
                return parsed, dropped, miss

        parts = await asyncio.gather(*[fetch_chunk(c) for c in chunks])
        for parsed, dropped, miss in parts:
            results.extend(parsed)
            dropped_price += dropped
            missing += miss

        logger.info(
            "batch_scan_complete",
            batch_size=len(batch),
            parsed=len(results),
            dropped_price=dropped_price,
            missing_snapshot=missing,
            universe_total=len(await self._universe.get_symbols(overnight=overnight)),
            session=session.value,
            trade_date=trade_date_at(datetime.now(UTC), self._calendar_days),
            feed=session.data_feed,
        )
        return results

    @staticmethod
    def _snapshot_activity_stale(minute: dict) -> bool:
        """Identify only explicit stale activity; bar freshness remains authoritative."""
        raw_timestamp = minute.get("t")
        if not raw_timestamp:
            return False
        try:
            timestamp = datetime.fromisoformat(str(raw_timestamp))
            if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                return False
            age = datetime.now(UTC) - timestamp.astimezone(UTC)
        except (TypeError, ValueError):
            return False
        return age > MAX_ANALYSIS_BAR_AGE["1H"]

    def _parse_snapshot(
        self,
        symbol: str,
        snap: dict,
        meta: SymbolMeta | None,
        require_fresh_quote: bool = False,
    ) -> dict | None:
        daily = snap.get("dailyBar") or {}
        prev = snap.get("prevDailyBar") or {}
        trade = snap.get("latestTrade") or {}
        minute = snap.get("minuteBar") or {}
        quote = snap.get("latestQuote") or {}
        bid = float(quote.get("bp") or 0)
        ask = float(quote.get("ap") or 0)

        if require_fresh_quote:
            raw_timestamp = quote.get("t")
            if bid <= 0 or ask < bid or not raw_timestamp:
                return None
            try:
                timestamp = datetime.fromisoformat(str(raw_timestamp))
                if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                    return None
                age = datetime.now(UTC) - timestamp.astimezone(UTC)
            except (TypeError, ValueError):
                return None
            if age > EXTENDED_QUOTE_MAX_AGE or age < -timedelta(minutes=5):
                return None
            price = (bid + ask) / 2
        else:
            price = float(
                trade.get("p") or daily.get("c") or minute.get("c") or prev.get("c") or 0
            )
        if (
            not all(math.isfinite(value) for value in (price, bid, ask))
            or price < settings.scan_min_price
        ):
            return None

        vol = float(daily.get("v") or 0)
        prev_vol = float(prev.get("v") or 0)
        if not all(math.isfinite(value) and value >= 0 for value in (vol, prev_vol)):
            return None
        liq_vol = max(vol, prev_vol)
        if settings.scan_min_daily_volume and liq_vol < settings.scan_min_daily_volume:
            return None
        if settings.scan_min_dollar_volume and liq_vol * price < settings.scan_min_dollar_volume:
            return None

        if bid > 0 and ask > bid and settings.scan_max_spread_pct > 0:
            spread_pct = (ask - bid) / price * 100
            if spread_pct > settings.scan_max_spread_pct:
                return None

        prev_vol_den = prev_vol if prev_vol else 1.0
        volume_change_pct = ((vol - prev_vol_den) / prev_vol_den * 100) if prev_vol_den else 0.0
        if require_fresh_quote:
            # A new extended/trade-date bar starts near zero. Comparing it with
            # a complete prior day would flag a routine -100% "surge" every
            # evening; retain only genuine positive volume acceleration.
            volume_change_pct = max(0.0, volume_change_pct)

        prev_close = float(prev.get("c") or daily.get("o") or price)
        high = float(daily.get("h") or price)
        low = float(daily.get("l") or price)
        if (
            not all(math.isfinite(value) for value in (prev_close, high, low))
            or prev_close <= 0
            or high <= 0
            or low <= 0
            or high < low
        ):
            return None
        momentum_pct = (price - prev_close) / prev_close * 100
        volatility_pct = (high - low) / price * 100

        return {
            "symbol": symbol,
            "market": MarketType.US_EQUITY,
            "sector": meta.sector if meta else None,
            "price": price,
            "momentum_pct": round(momentum_pct, 2),
            "volume_change_pct": round(volume_change_pct, 2),
            "volatility_pct": round(volatility_pct, 2),
            "snapshot_activity_stale": self._snapshot_activity_stale(minute),
        }

    async def scan_market(self) -> list[Quote]:
        batch = await self.scan_market_batch()
        return [Quote(symbol=r["symbol"], price=r["price"]) for r in batch]

    async def get_equity(self) -> float:
        try:
            resp = await self._client.get(f"{self._base}/v2/account")
        except Exception as exc:
            raise BrokerDataUnavailable(f"Account read failed: {exc}") from exc
        if resp.status_code != 200:
            raise BrokerDataUnavailable(f"Account read returned HTTP {resp.status_code}")
        try:
            equity = float((resp.json() or {})["equity"])
        except (KeyError, TypeError, ValueError) as exc:
            raise BrokerDataUnavailable("Account response has no valid equity") from exc
        if not math.isfinite(equity) or equity <= 0:
            raise BrokerDataUnavailable("Account equity is not positive and finite")
        return equity

    async def place_order(
        self, order: OrderRequest, *, session_factory=None
    ) -> OrderResult:
        symbol = order.symbol.upper()
        session_factory = self._coordination_factory(session_factory)
        if session_factory is None:
            return self._rejected_order(order, "durable_entry_coordination_required")
        if not order.client_order_id:
            # Execute supplies deterministic durable IDs. Direct adapter callers
            # still get a unique broker identity for exact response reconciliation.
            order = order.model_copy(
                update={"client_order_id": f"ait-{uuid.uuid4().hex}"}
            )
        async with self._entry_coordinator.operation(
            self.market_type.value, symbol, session_factory=session_factory
        ) as operation:
            if not await operation.begin_entry(order):
                return self._rejected_order(order, "entry_operation_already_pending")
            result = await self._place_order_locked(order)
            resolved = await operation.finish_entry(order, result)
            if result.status == "filled" and not resolved:
                raise RuntimeError("Filled entry could not commit its exact ownership fence")
            return result

    async def recover_owned_entry(
        self,
        order: OrderRequest,
        result: OrderResult,
        *,
        session_factory=None,
    ) -> bool:
        session_factory = self._coordination_factory(session_factory)
        if session_factory is None:
            return False
        return await self._entry_coordinator.recover_entry(
            self.market_type.value,
            order.symbol,
            order,
            result,
            session_factory=session_factory,
        )

    async def owned_entry_state(
        self, symbol: str, expected_entry_order_id: str, *, session_factory=None
    ) -> str | None:
        """Read the current fence without bootstrapping or replacing ownership."""
        session_factory = self._coordination_factory(session_factory)
        if session_factory is None:
            return None
        state = await self._entry_coordinator.current(
            self.market_type.value, symbol, session_factory=session_factory
        )
        if expected_entry_order_id and state.order_id == expected_entry_order_id:
            return "close_pending" if state.state == "legacy_close_pending" else state.state
        return None

    async def owned_entry_matches(
        self, symbol: str, expected_entry_order_id: str, *, session_factory=None
    ) -> bool:
        return await self.owned_entry_state(
            symbol, expected_entry_order_id, session_factory=session_factory
        ) == "active"

    async def confirm_owned_close(
        self,
        symbol: str,
        expected_entry_order_id: str,
        residual: float,
        *,
        session_factory=None,
    ) -> None:
        session_factory = self._coordination_factory(session_factory)
        if session_factory is None:
            return
        async with self._entry_coordinator.operation(
            self.market_type.value, symbol, session_factory=session_factory
        ) as operation:
            await operation.confirm_close(expected_entry_order_id, residual)

    async def confirm_owned_flat_close(
        self, symbol: str, expected_entry_order_id: str, *, session_factory=None
    ) -> bool:
        """Resolve a completed close only after a fresh locked flatness read."""
        session_factory = self._coordination_factory(session_factory)
        if session_factory is None or not expected_entry_order_id:
            return False
        symbol = symbol.upper()
        try:
            async with self._entry_coordinator.operation(
                self.market_type.value, symbol, session_factory=session_factory
            ) as operation:
                state = await operation._read()
                if state.state == "empty" and state.order_id is None:
                    return True
                if state.order_id != expected_entry_order_id or state.state not in {
                    "active",
                    "close_pending",
                    "legacy_close_pending",
                }:
                    # Flatness proves nothing about an interrupted stop POST/PATCH.
                    # Resolve that exact order first; otherwise its delayed effect
                    # could arrive after this fence authorizes a replacement entry.
                    return False
                response = await self._client.get(f"{self._base}/v2/positions/{symbol}")
                if response.status_code == 404:
                    residual = 0.0
                elif response.status_code == 200:
                    signed = float((response.json() or {}).get("qty") or 0)
                    if not math.isfinite(signed) or signed != 0:
                        return False
                    residual = 0.0
                else:
                    return False
                await operation.confirm_close(expected_entry_order_id, residual)
                return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("alpaca_flat_close_confirmation_failed", symbol=symbol, error=str(exc))
            return False

    async def _place_order_locked(self, order: OrderRequest) -> OrderResult:
        session = await self.trading_session()
        if session is MarketSession.CLOSED:
            logger.warning("alpaca_order_closed_market", symbol=order.symbol)
            return self._rejected_order(order)
        if session is MarketSession.REGULAR:
            # Recheck at the final broker boundary so an intent approved before
            # 15:00 cannot cross the entry cutoff while waiting for execution.
            if self.intraday_entry_cutoff_passed():
                return self._rejected_order(order, "intraday_entry_cutoff")
            return await self._place_regular_order(order)
        if not settings.extended_hours_entries_enabled:
            return self._rejected_order(order, "extended_hours_entries_disabled")
        return await self._place_extended_order(order, session)

    def _rejected_order(self, order: OrderRequest, reason: str | None = None) -> OrderResult:
        if reason:
            logger.warning("alpaca_order_rejected", symbol=order.symbol, reason=reason)
        return OrderResult(
            order_id=f"rejected-{order.symbol}",
            symbol=order.symbol,
            status="rejected",
            filled_price=None,
            filled_qty=None,
            client_order_id=order.client_order_id,
        )

    def _submission_http_result(self, order: OrderRequest, status_code: int) -> OrderResult:
        """Only a definitive broker rejection proves that no order was accepted."""
        if 400 <= status_code < 500 and status_code not in {408, 409, 425, 429}:
            return self._rejected_order(order)
        return OrderResult(
            order_id=f"uncertain-{order.symbol}",
            symbol=order.symbol,
            status="failed",
            client_order_id=order.client_order_id,
        )

    @staticmethod
    def _submission_quantity(order: OrderRequest) -> str | None:
        """Protective and extended orders use whole shares; never force 0.x to 1."""
        quantity = float(order.quantity)
        if not math.isfinite(quantity) or quantity < 1 or abs(quantity - round(quantity)) > 1e-9:
            return None
        return str(round(quantity))

    async def _place_regular_order(self, order: OrderRequest) -> OrderResult:
        submission_attempted = False
        side = "buy" if order.direction == TradeDirection.LONG else "sell"
        qty = self._submission_quantity(order)
        if qty is None:
            return self._rejected_order(order, "whole_share_quantity_required")
        payload = {
            "symbol": order.symbol,
            "qty": qty,
            "side": side,
            "type": order.order_type,
            "time_in_force": "day",
        }
        if order.client_order_id:
            payload["client_order_id"] = order.client_order_id
        if order.entry_limit_price is not None:
            entry_limit = float(order.entry_limit_price)
            if not math.isfinite(entry_limit) or entry_limit <= 0:
                return self._rejected_order(order, "invalid_entry_limit")
            # A marketable limit preserves the entry price ceiling/floor. It is
            # distinct from the optional bracket take-profit below.
            payload["type"] = "limit"
            payload["limit_price"] = str(round(entry_limit, 2))
        if order.stop_price and order.limit_price:
            payload["order_class"] = "bracket"
            payload["stop_loss"] = {"stop_price": str(round(float(order.stop_price), 2))}
            payload["take_profit"] = {"limit_price": str(round(float(order.limit_price), 2))}
        elif order.stop_price:
            payload["order_class"] = "oto"
            payload["stop_loss"] = {"stop_price": str(round(float(order.stop_price), 2))}
        try:
            submission_attempted = True
            resp = await self._client.post(f"{self._base}/v2/orders", json=payload)
            # Never retry a rejected protective order as an unprotected order.
            if resp.status_code in (200, 201):
                data = resp.json()
                data = await self._wait_for_fill(data.get("id"), data)
                if data.get("status") not in TERMINAL_ORDER_STATUSES:
                    data = await self._cancel_and_fetch(data.get("id"), data)
                return self._entry_result(order, data)
            logger.warning(
                "alpaca_order_http",
                symbol=order.symbol,
                status=resp.status_code,
                body=resp.text[:200],
            )
            return self._submission_http_result(order, resp.status_code)
        except Exception as e:  # noqa: BLE001
            logger.warning("alpaca_order_failed", symbol=order.symbol, error=str(e))
            if submission_attempted:
                return OrderResult(
                    order_id=f"uncertain-{order.symbol}",
                    symbol=order.symbol,
                    status="failed",
                    client_order_id=order.client_order_id,
                )
        return self._rejected_order(order)

    def _entry_result(self, order: OrderRequest, data: dict) -> OrderResult:
        """Track only terminal fills; a partial fill must have no live remainder."""
        status = str(data.get("status") or "failed")
        raw_order_id = str(data.get("id") or "").strip()
        # A 2xx response without its exact broker identity/status is ambiguous,
        # never proof of rejection and never eligible to activate a fence.
        order_id = raw_order_id or f"uncertain-{order.symbol}"
        try:
            filled_price = float(data.get("filled_avg_price") or 0)
            filled_qty = float(data.get("filled_qty") or 0)
        except (TypeError, ValueError):
            return OrderResult(
                order_id=order_id,
                symbol=order.symbol,
                status="failed",
                client_order_id=order.client_order_id,
            )
        if (
            not math.isfinite(filled_price)
            or not math.isfinite(filled_qty)
            or filled_price < 0
            or filled_qty < 0
            or (filled_price > 0) != (filled_qty > 0)
        ):
            return OrderResult(
                order_id=order_id,
                symbol=order.symbol,
                status="failed",
                filled_price=filled_price if math.isfinite(filled_price) else None,
                filled_qty=filled_qty if math.isfinite(filled_qty) else None,
                client_order_id=order.client_order_id,
            )
        raw_filled_at = data.get("filled_at")
        filled_at = None
        if raw_filled_at:
            try:
                filled_at = datetime.fromisoformat(str(raw_filled_at))
                if filled_at.tzinfo is None or filled_at.utcoffset() is None:
                    raise ValueError("fill timestamp must include a timezone")
                filled_at = filled_at.astimezone(UTC).replace(tzinfo=None)
            except ValueError:
                return OrderResult(
                    order_id=order_id,
                    symbol=order.symbol,
                    status="failed",
                    filled_price=filled_price or None,
                    filled_qty=filled_qty or None,
                    client_order_id=order.client_order_id,
                )
        if not raw_order_id:
            return OrderResult(
                order_id=order_id,
                symbol=order.symbol,
                status="failed",
                filled_price=filled_price or None,
                filled_qty=filled_qty or None,
                filled_at=filled_at,
                client_order_id=order.client_order_id,
            )
        if status not in TERMINAL_ORDER_STATUSES:
            logger.error(
                "entry_cancel_unconfirmed",
                symbol=order.symbol,
                order_id=order_id,
                status=status,
            )
            return OrderResult(
                order_id=order_id,
                symbol=order.symbol,
                status="failed",
                filled_price=filled_price or None,
                filled_qty=filled_qty or None,
                filled_at=filled_at,
                client_order_id=order.client_order_id,
            )
        if filled_price > 0 and filled_qty > 0:
            return OrderResult(
                order_id=order_id,
                symbol=order.symbol,
                # A priced fill without an authoritative fill timestamp is an
                # ambiguous execution, not a recordable successful entry.
                status="filled" if filled_at is not None else "failed",
                filled_price=filled_price,
                filled_qty=filled_qty,
                filled_at=filled_at,
                client_order_id=order.client_order_id,
            )
        return OrderResult(
            order_id=order_id,
            symbol=order.symbol,
            status=status,
            client_order_id=order.client_order_id,
        )

    async def _place_extended_order(
        self, order: OrderRequest, session: MarketSession
    ) -> OrderResult:
        submission_attempted = False
        try:
            if session is MarketSession.OVERNIGHT and not await self._universe.is_overnight_tradable(
                order.symbol
            ):
                logger.warning("overnight_asset_blocked", symbol=order.symbol)
                return self._rejected_order(order)

            bid, ask = await self._latest_bid_ask(order.symbol, session)
            is_long = order.direction == TradeDirection.LONG
            executable = ask if is_long else bid
            limit_price = executable
            if order.entry_limit_price is not None:
                limit_price = float(order.entry_limit_price)
                if not math.isfinite(limit_price) or limit_price <= 0:
                    return self._rejected_order(order, "invalid_entry_limit")
                if (is_long and executable > limit_price + 1e-9) or (
                    not is_long and executable < limit_price - 1e-9
                ):
                    return self._rejected_order(order, "entry_limit_crossed")
            reference = float(order.reference_price or 0)
            if reference > 0:
                slippage_pct = (
                    (executable - reference) / reference * 100
                    if is_long
                    else (reference - executable) / reference * 100
                )
                max_slippage = min(
                    settings.max_entry_slippage_pct,
                    settings.extended_max_entry_slippage_pct,
                )
                if slippage_pct > max_slippage:
                    logger.warning(
                        "extended_entry_slippage_blocked",
                        symbol=order.symbol,
                        slippage_pct=round(slippage_pct, 3),
                    )
                    return self._rejected_order(order)

            qty = self._submission_quantity(order)
            if qty is None:
                return self._rejected_order(order, "whole_share_quantity_required")
            payload = {
                "symbol": order.symbol,
                "qty": qty,
                "side": "buy" if is_long else "sell",
                "type": "limit",
                "limit_price": str(round(limit_price, 2)),
                "time_in_force": "day",
                "extended_hours": True,
            }
            if order.client_order_id:
                payload["client_order_id"] = order.client_order_id
            submission_attempted = True
            resp = await self._client.post(f"{self._base}/v2/orders", json=payload)
            if resp.status_code not in (200, 201):
                logger.warning(
                    "alpaca_order_http",
                    symbol=order.symbol,
                    status=resp.status_code,
                    body=resp.text[:200],
                )
                return self._submission_http_result(order, resp.status_code)

            data = resp.json()
            order_id = data.get("id")
            data = await self._wait_for_fill(order_id, data)
            if data.get("status") not in TERMINAL_ORDER_STATUSES:
                # DAY orders can otherwise carry into later sessions and fill
                # without a TradeRecord or active protective monitoring.
                data = await self._cancel_and_fetch(order_id, data)

            result = self._entry_result(order, data)
            if result.status == "filled":
                logger.info(
                    "extended_entry_filled",
                    symbol=order.symbol,
                    session=session.value,
                    protection="software_monitor",
                )
            return result
        except Exception as e:  # noqa: BLE001
            logger.warning("alpaca_order_failed", symbol=order.symbol, error=str(e))
            if submission_attempted:
                return OrderResult(
                    order_id=f"uncertain-{order.symbol}",
                    symbol=order.symbol,
                    status="failed",
                    client_order_id=order.client_order_id,
                )
            return self._rejected_order(order)

    async def _cancel_and_fetch(self, order_id: str | None, data: dict) -> dict:
        if not order_id:
            return data
        latest = data
        try:
            resp = await self._client.delete(f"{self._base}/v2/orders/{order_id}")
            if resp.status_code not in (200, 204):
                logger.warning("alpaca_cancel_http", order_id=order_id, status=resp.status_code)
        except Exception as exc:  # noqa: BLE001
            logger.warning("alpaca_cancel_failed", order_id=order_id, error=str(exc))
        for _attempt in range(10):
            try:
                resp = await self._client.get(f"{self._base}/v2/orders/{order_id}")
                if resp.status_code == 200:
                    latest = resp.json()
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "alpaca_cancel_status_read_failed", order_id=order_id, error=str(exc)
                )
            if latest.get("status") in TERMINAL_ORDER_STATUSES:
                break
            await asyncio.sleep(0.2)
        return latest

    async def _wait_for_fill(self, order_id: str | None, data: dict, timeout: float = 12) -> dict:
        if not order_id:
            return data
        deadline = asyncio.get_event_loop().time() + timeout
        latest = data
        while asyncio.get_event_loop().time() < deadline:
            if (latest.get("status") == "filled" and latest.get("filled_avg_price")) or latest.get(
                "status"
            ) in ("canceled", "rejected", "expired"):
                return latest
            await asyncio.sleep(0.4)
            try:
                resp = await self._client.get(f"{self._base}/v2/orders/{order_id}")
                if resp.status_code == 200:
                    latest = resp.json()
            except Exception:  # noqa: BLE001
                break
        return latest

    async def get_fills(self, after: datetime, until: datetime | None = None) -> list[dict]:
        after_s = self._activity_timestamp(after)
        params: dict = {"after": after_s, "direction": "asc", "page_size": 100}
        if until is not None:
            params["until"] = self._activity_timestamp(until)
        rows = await self._get_activity_pages("/v2/account/activities/FILL", params)
        fills: list[dict] = []
        for item in rows:
            try:
                activity_id = str(item["id"])
                symbol = str(item["symbol"]).upper()
                side = str(item["side"]).lower()
                qty = float(item["qty"])
                price = float(item["price"])
                ts = self._parse_activity_time(item["transaction_time"])
                if (
                    not activity_id
                    or not symbol
                    or side not in {"buy", "sell"}
                    or not math.isfinite(qty)
                    or not math.isfinite(price)
                    or qty <= 0
                    or price <= 0
                ):
                    raise ValueError("invalid fill fields")
            except (KeyError, TypeError, ValueError) as exc:
                raise BrokerDataUnavailable(f"Malformed broker fill: {exc}") from exc
            fills.append(
                {
                    "id": activity_id,
                    "order_id": str(item.get("order_id") or ""),
                    "symbol": symbol,
                    "side": side,
                    "qty": qty,
                    "price": price,
                    "time": ts,
                }
            )
        return fills

    async def get_fee_activities(
        self, after: datetime, until: datetime | None = None
    ) -> list[dict]:
        """Return actual fee ledger entries; never assume paper trading is free."""
        params: dict = {
            "after": self._activity_timestamp(after),
            "direction": "asc",
            "page_size": 100,
        }
        if until is not None:
            params["until"] = self._activity_timestamp(until)
        rows = await self._get_activity_pages("/v2/account/activities", params)
        fees = []
        for row in rows:
            if str(row.get("activity_type") or "").upper() not in FEE_ACTIVITY_TYPES:
                continue
            if not row.get("id") or "net_amount" not in row:
                raise BrokerDataUnavailable("Fee activity lacks an ID or net_amount")
            # A date-only fee cannot be assigned an invented time of day. Alpaca
            # must supply an actual transaction/creation timestamp.
            timestamp = self._parse_activity_time(
                row.get("transaction_time") or row.get("created_at")
            )
            normalized = dict(row)
            normalized["timestamp"] = timestamp.isoformat()
            fees.append(normalized)
        return fees

    @staticmethod
    def _activity_timestamp(value: datetime) -> str:
        stamp = value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
        return stamp.isoformat().replace("+00:00", "Z")

    @staticmethod
    def _parse_activity_time(raw: object) -> datetime:
        if not raw:
            raise ValueError("missing activity timestamp")
        stamp = datetime.fromisoformat(str(raw))
        if stamp.tzinfo is None or stamp.utcoffset() is None:
            raise ValueError("activity timestamp must include a timezone")
        return stamp.astimezone(UTC)

    async def _get_activity_pages(self, path: str, params: dict) -> list[dict]:
        rows: list[dict] = []
        token = None
        for _ in range(50):
            page_params = dict(params)
            if token:
                page_params["page_token"] = token
            try:
                resp = await self._client.get(f"{self._base}{path}", params=page_params)
            except Exception as exc:
                raise BrokerDataUnavailable(f"Activity read failed: {exc}") from exc
            if resp.status_code != 200:
                raise BrokerDataUnavailable(f"Activity read returned HTTP {resp.status_code}")
            page = resp.json() or []
            if not isinstance(page, list):
                raise BrokerDataUnavailable("Activity response is not a list")
            rows.extend(page)
            if len(page) < 100:
                return rows
            next_token = page[-1].get("id")
            if not next_token or next_token == token:
                raise BrokerDataUnavailable("Activity pagination did not advance")
            token = next_token
        raise BrokerDataUnavailable("Activity history exceeded the pagination safety limit")

    async def get_pnl_snapshot(self) -> dict:
        from src.accounting import reconstruct
        from src.api.pnl import ny_period_starts, summarize_ledger_pnls

        try:
            resp = await self._client.get(f"{self._base}/v2/account")
        except Exception as exc:
            raise BrokerDataUnavailable(f"Account PnL read failed: {exc}") from exc
        if resp.status_code != 200:
            raise BrokerDataUnavailable(f"Account PnL read returned HTTP {resp.status_code}")
        acct = resp.json() or {}
        try:
            equity = float(acct["equity"])
            last = float(acct["last_equity"])
            history_start = self._parse_activity_time(acct["created_at"])
        except (KeyError, TypeError, ValueError) as exc:
            raise BrokerDataUnavailable("Account PnL fields are missing or invalid") from exc
        if not all(math.isfinite(value) for value in (equity, last)) or equity <= 0:
            raise BrokerDataUnavailable("Account PnL values are not finite and valid")

        # Start at account creation so a position opened before this month never
        # becomes an exit-only ledger with a fabricated opening basis.
        fills, fees, positions = await asyncio.gather(
            self.get_fills(history_start),
            self.get_fee_activities(history_start),
            self.get_positions(),
        )
        ledger = reconstruct(fills, fees)
        self._validate_ledger_positions(ledger, positions)
        unrealized = 0.0
        for position in positions:
            if position.direction == TradeDirection.SHORT:
                unrealized += (position.entry_price - position.current_price) * position.quantity
            else:
                unrealized += (position.current_price - position.entry_price) * position.quantity
        day_start, month_start = ny_period_starts()
        snapshot = summarize_ledger_pnls(ledger, day_start, month_start, unrealized)
        broker_change = round(equity - last, 2) if last > 0 else None
        snapshot["broker_daily_change"] = broker_change
        snapshot["broker_change_less_daily_realized"] = (
            round(broker_change - float(snapshot["daily"]["net"]), 2)
            if broker_change is not None
            else None
        )
        snapshot["reconciliation_note"] = (
            "Broker equity change also contains unrealized movement and cash activities; "
            "it is not forced into trade PnL."
        )
        snapshot["source"] = "alpaca"
        return snapshot

    @staticmethod
    def _validate_ledger_positions(ledger, positions: list[Position]) -> None:
        """Fail closed when fills and broker residuals describe different accounts."""
        expected: dict[str, Decimal] = {}
        for position in ledger.open_positions:
            quantity = position.remaining_quantity
            expected[position.symbol] = quantity if position.side.value == "long" else -quantity

        actual: dict[str, Decimal] = {}
        for position in positions:
            symbol = position.symbol.strip().upper()
            if not symbol or symbol in actual:
                raise BrokerDataUnavailable("Broker positions contain a blank or duplicate symbol")
            quantity = Decimal(str(position.quantity))
            actual[symbol] = (
                quantity if position.direction == TradeDirection.LONG else -quantity
            )

        tolerance = Decimal("0.0000001")
        mismatches = [
            symbol
            for symbol in sorted(expected.keys() | actual.keys())
            if abs(expected.get(symbol, Decimal(0)) - actual.get(symbol, Decimal(0)))
            > tolerance
        ]
        if mismatches:
            raise BrokerDataUnavailable(
                "Broker positions do not match reconstructed fill residuals: "
                + ", ".join(mismatches)
            )

    async def get_order_by_client_order_id(self, client_order_id: str) -> dict | None:
        try:
            resp = await self._client.get(
                f"{self._base}/v2/orders:by_client_order_id",
                params={"client_order_id": client_order_id},
            )
        except Exception as exc:
            raise BrokerDataUnavailable(f"Order recovery read failed: {exc}") from exc
        if resp.status_code == 404:
            return None
        if resp.status_code != 200:
            raise BrokerDataUnavailable(f"Order recovery returned HTTP {resp.status_code}")
        data = resp.json() or {}
        if not data.get("id"):
            raise BrokerDataUnavailable("Order recovery response has no broker order ID")
        return data

    async def reconcile_protective_stop(
        self,
        symbol: str,
        direction: TradeDirection,
        quantity: float,
        stop_price: float,
        *,
        expected_entry_order_id: str | None = None,
        session_factory=None,
    ) -> bool:
        """Reconcile only the current exact entry's attached stop."""
        return await self._owned_protective_stop(
            symbol,
            direction,
            quantity,
            stop_price,
            create_missing=False,
            expected_entry_order_id=expected_entry_order_id,
            session_factory=session_factory,
        )

    async def restore_protective_stop(
        self,
        symbol: str,
        direction: TradeDirection,
        quantity: float,
        stop_price: float,
        *,
        expected_entry_order_id: str | None = None,
        session_factory=None,
    ) -> bool:
        """Restore protection under the same exact-entry lock used by closes."""
        return await self._owned_protective_stop(
            symbol,
            direction,
            quantity,
            stop_price,
            create_missing=True,
            expected_entry_order_id=expected_entry_order_id,
            session_factory=session_factory,
        )

    async def _owned_protective_stop(
        self,
        symbol: str,
        direction: TradeDirection,
        quantity: float,
        stop_price: float,
        *,
        create_missing: bool,
        expected_entry_order_id: str | None,
        session_factory=None,
    ) -> bool:
        session_factory = self._coordination_factory(session_factory)
        if session_factory is None or not expected_entry_order_id:
            return False
        symbol = symbol.upper()
        try:
            async with self._entry_coordinator.operation(
                self.market_type.value, symbol, session_factory=session_factory
            ) as operation:
                state = await operation._read()
                if (
                    state.state not in {"active", "protection_pending"}
                    or state.order_id != expected_entry_order_id
                    or state.direction != direction.value
                ):
                    return False
                if state.state == "protection_pending":
                    return await self._recover_pending_protection(
                        symbol,
                        direction,
                        quantity,
                        stop_price,
                        expected_entry_order_id,
                        operation,
                        state,
                    )
                return await self._reconcile_protective_stop(
                    symbol,
                    direction,
                    quantity,
                    stop_price,
                    create_missing=create_missing,
                    operation=operation,
                    expected_entry_order_id=expected_entry_order_id,
                )
        except Exception as exc:  # noqa: BLE001
            logger.error("broker_stop_fence_unavailable", symbol=symbol, error=str(exc))
            return False

    async def _recover_pending_protection(
        self,
        symbol: str,
        direction: TradeDirection,
        quantity: float,
        stop_price: float,
        expected_entry_order_id: str,
        operation,
        state,
    ) -> bool:
        """Resolve a durable stop mutation without assuming a silent request died."""
        request = state.protection_request
        if not isinstance(request, dict) or not isinstance(request.get("expected"), dict):
            return False
        if state.protection_order_id:
            response = await self._client.get(
                f"{self._base}/v2/orders/{state.protection_order_id}"
            )
            if response.status_code != 200:
                return False
            row = response.json() or {}
            if row.get("status") == "replaced":
                # Alpaca PATCH replaces the order ID instead of mutating it in
                # place. Follow only the broker's exact one-step lineage; an
                # unrelated or repeatedly replaced order remains unresolved.
                replacement_id = row.get("replaced_by")
                if row.get("id") != state.protection_order_id or not replacement_id:
                    return False
                response = await self._client.get(
                    f"{self._base}/v2/orders/{replacement_id}"
                )
                if response.status_code != 200:
                    return False
                row = response.json() or {}
        elif state.protection_client_order_id:
            row = await self.get_order_by_client_order_id(state.protection_client_order_id)
            if row is None:
                return False
        else:
            return False
        outcome = self._protection_order_outcome(row, state)
        if outcome == "unresolved":
            return False
        if not await operation.finish_protection(
            expected_entry_order_id, state.protection_attempt
        ):
            return False
        if outcome == "terminal":
            # Accounting/flat confirmation owns any executed protection. Never
            # create another stop from a stale position quantity in this pass.
            return False
        return self._stop_row_protects(row, direction, quantity, stop_price)

    @staticmethod
    def _protection_order_outcome(row, state) -> str:
        if not isinstance(row, dict):
            return "unresolved"
        if state.protection_order_id:
            # A PATCH response identifies the new order and names the replaced
            # order in `replaces`; recovery follows the inverse `replaced_by`.
            if not row.get("id") or (
                row.get("id") != state.protection_order_id
                and row.get("replaces") != state.protection_order_id
            ):
                return "unresolved"
        elif (
            not row.get("id")
            or row.get("client_order_id") != state.protection_client_order_id
        ):
            return "unresolved"
        status = str(row.get("status") or "")
        if status in TERMINAL_ORDER_STATUSES:
            # Terminal orders cannot be mutated later by the lost request.
            return "terminal"
        if status not in {"new", "partially_filled"}:
            return "unresolved"
        expected = state.protection_request.get("expected")
        try:
            actual_qty = float(row.get("qty"))
            expected_qty = float(expected["qty"])
            actual_stop = float(row.get("stop_price"))
            expected_stop = float(expected["stop_price"])
            values_match = (
                math.isfinite(actual_qty)
                and math.isfinite(actual_stop)
                and abs(actual_qty - expected_qty) <= 1e-9
                and abs(actual_stop - expected_stop) <= 1e-9
                and str(row.get("symbol") or "").upper() == expected["symbol"]
                and row.get("side") == expected["side"]
                and row.get("type") == expected["type"]
            )
            if expected.get("time_in_force") is not None:
                values_match = values_match and (
                    row.get("time_in_force") == expected["time_in_force"]
                )
            if expected.get("limit_price") is not None:
                actual_limit = float(row.get("limit_price"))
                values_match = values_match and (
                    math.isfinite(actual_limit)
                    and abs(actual_limit - float(expected["limit_price"])) <= 1e-9
                )
            return "applied" if values_match else "unresolved"
        except (KeyError, TypeError, ValueError):
            return "unresolved"

    @staticmethod
    def _stop_row_protects(
        row: dict,
        direction: TradeDirection,
        quantity: float,
        stop_price: float,
    ) -> bool:
        try:
            expected_side = "sell" if direction == TradeDirection.LONG else "buy"
            actual_qty = float(row.get("qty"))
            actual_filled = float(row.get("filled_qty") or 0)
            actual_stop = float(row.get("stop_price"))
            return bool(
                row.get("id")
                and row.get("status") in {"new", "partially_filled"}
                and row.get("side") == expected_side
                and row.get("type") in {"stop", "stop_limit"}
                and math.isfinite(actual_qty)
                and math.isfinite(actual_filled)
                and math.isfinite(actual_stop)
                and actual_filled >= 0
                and abs(actual_qty - actual_filled - quantity) <= 1e-9
                and abs(actual_stop - round(float(stop_price), 2)) <= 1e-9
            )
        except (TypeError, ValueError):
            return False

    async def _reconcile_protective_stop(
        self,
        symbol: str,
        direction: TradeDirection,
        quantity: float,
        stop_price: float,
        *,
        create_missing: bool,
        order_type: str = "stop",
        limit_price: float | None = None,
        time_in_force: str = "day",
        operation=None,
        expected_entry_order_id: str | None = None,
    ) -> bool:
        if (
            not math.isfinite(quantity)
            or quantity < 1
            or abs(quantity - round(quantity)) > 1e-9
            or not math.isfinite(stop_price)
            or stop_price <= 0
            or order_type not in {"stop", "stop_limit"}
            or time_in_force not in {"day", "gtc"}
            or (
                order_type == "stop_limit"
                and (
                    limit_price is None
                    or not math.isfinite(limit_price)
                    or limit_price <= 0
                )
            )
        ):
            return False
        expected_side = "sell" if direction == TradeDirection.LONG else "buy"
        rounded_quantity = str(round(quantity))
        rounded_stop = str(round(float(stop_price), 2))
        try:
            resp = await self._client.get(
                f"{self._base}/v2/orders",
                params={"status": "open", "symbols": symbol, "limit": 500},
            )
            if resp.status_code != 200:
                return False
            rows = resp.json() or []
            if not isinstance(rows, list):
                return False
            candidates = [
                row
                for row in rows
                if row.get("side") == expected_side
                and row.get("type") in {"stop", "stop_limit"}
                and row.get("status") not in TERMINAL_ORDER_STATUSES
            ]
            active_statuses = {"new", "partially_filled"}
            if any(row.get("status") not in active_statuses for row in candidates):
                logger.error("broker_stop_transition_unresolved", symbol=symbol)
                return False
            stops = candidates
            if len(stops) > 1:
                logger.error("broker_stop_requires_reconciliation", symbol=symbol, count=len(stops))
                return False

            existing_filled = 0.0
            create = False
            mutation_order_id = None
            if stops:
                order_id = stops[0].get("id")
                if not order_id:
                    return False
                existing_qty = float(stops[0].get("qty") or 0)
                existing_filled = float(stops[0].get("filled_qty") or 0)
                existing_stop = float(stops[0].get("stop_price") or 0)
                existing_remaining = existing_qty - existing_filled
                if (
                    existing_filled >= 0
                    and existing_remaining >= 0
                    and abs(existing_remaining - quantity) <= 1e-9
                    and abs(existing_stop - round(float(stop_price), 2)) <= 1e-9
                ):
                    return True
                # Preserve already-filled quantity when resizing a partial stop;
                # the requested position quantity is the remaining protection.
                payload = {
                    "qty": str(round(quantity + existing_filled)),
                    "stop_price": rounded_stop,
                }
                mutation_order_id = order_id
                expected = {
                    "symbol": symbol,
                    "side": expected_side,
                    "type": stops[0].get("type"),
                    "qty": payload["qty"],
                    "stop_price": rounded_stop,
                    "limit_price": stops[0].get("limit_price"),
                    "time_in_force": stops[0].get("time_in_force"),
                }
            elif create_missing:
                create = True
                payload = {
                    "symbol": symbol,
                    "qty": rounded_quantity,
                    "side": expected_side,
                    "type": order_type,
                    "stop_price": rounded_stop,
                    "time_in_force": time_in_force,
                }
                if order_type == "stop_limit":
                    payload["limit_price"] = str(round(float(limit_price), 2))
                expected = dict(payload)
            else:
                logger.error("broker_stop_requires_reconciliation", symbol=symbol, count=0)
                return False

            pending = None
            if operation is not None:
                if not expected_entry_order_id:
                    return False
                pending = await operation.begin_protection(
                    expected_entry_order_id,
                    direction.value,
                    {"payload": payload, "expected": expected},
                    broker_order_id=mutation_order_id,
                    create=create,
                )
                if pending is None:
                    return False
                payload = pending.protection_request["payload"]

            if mutation_order_id:
                response = await self._client.patch(
                    f"{self._base}/v2/orders/{mutation_order_id}", json=payload
                )
            else:
                response = await self._client.post(f"{self._base}/v2/orders", json=payload)

            if pending is not None:
                definitive_rejection = (
                    400 <= response.status_code < 500
                    and response.status_code not in {408, 409, 425, 429}
                )
                if definitive_rejection:
                    await operation.finish_protection(
                        expected_entry_order_id, pending.protection_attempt
                    )
                    return False
                if response.status_code not in (200, 201):
                    logger.warning(
                        "broker_stop_reconcile_http",
                        symbol=symbol,
                        status=response.status_code,
                    )
                    return False
                latest = response.json() or {}
                outcome = self._protection_order_outcome(latest, pending)
                if outcome == "unresolved":
                    return False
                if not await operation.finish_protection(
                    expected_entry_order_id, pending.protection_attempt
                ):
                    return False
                if outcome == "terminal":
                    return False
                return self._stop_row_protects(latest, direction, quantity, stop_price)

            if response.status_code not in (200, 201):
                logger.warning(
                    "broker_stop_reconcile_http", symbol=symbol, status=response.status_code
                )
                return False
            latest = response.json() or {}
            return self._stop_row_protects(latest, direction, quantity, stop_price)
        except Exception as exc:  # noqa: BLE001
            logger.error("broker_stop_reconcile_failed", symbol=symbol, error=str(exc))
            return False

    async def get_positions(self) -> list[Position]:
        try:
            resp = await self._client.get(f"{self._base}/v2/positions")
        except Exception as exc:
            raise BrokerDataUnavailable(f"Position read failed: {exc}") from exc
        if resp.status_code != 200:
            raise BrokerDataUnavailable(f"Position read returned HTTP {resp.status_code}")
        try:
            rows = resp.json() or []
            if not isinstance(rows, list):
                raise TypeError("positions payload is not a list")
            positions = []
            for p in rows:
                signed_qty = float(p["qty"])
                entry = float(p["avg_entry_price"])
                current = float(p["current_price"])
                if (
                    not all(math.isfinite(value) for value in (signed_qty, entry, current))
                    or signed_qty == 0
                    or entry <= 0
                    or current <= 0
                ):
                    raise ValueError("invalid broker position values")
                positions.append(
                    Position(
                        symbol=p["symbol"],
                        market=MarketType.US_EQUITY,
                        direction=TradeDirection.LONG if signed_qty > 0 else TradeDirection.SHORT,
                        quantity=abs(signed_qty),
                        entry_price=entry,
                        current_price=current,
                        sector=None,
                    )
                )
        except (KeyError, TypeError, ValueError) as exc:
            raise BrokerDataUnavailable(f"Malformed broker positions: {exc}") from exc

        # Sector metadata is supplementary: unknown stays unknown and the risk
        # gate rejects when it cannot enforce concentration, rather than guessing.
        try:
            metadata = {meta.symbol: meta for meta in await self._universe.get_symbols()}
            for position in positions:
                meta = metadata.get(position.symbol)
                position.sector = meta.sector if meta else None
        except Exception as exc:  # noqa: BLE001
            logger.warning("alpaca_position_sectors_unavailable", error=str(exc))
        return positions

    @staticmethod
    def _order_timestamp(value) -> datetime:
        if isinstance(value, str):
            value = datetime.fromisoformat(value)
        if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("order timestamp must be timezone-aware")
        return value.astimezone(UTC)

    async def _entry_order_owns_open_position(
        self,
        symbol: str,
        order_id: str,
        opened_at: datetime,
        expected_direction: TradeDirection,
        expected_quantity: float,
        *,
        position_data: dict | None = None,
    ) -> bool:
        """Prove the current residual belongs to one exact broker entry order.

        Activities can lag order/position state. Require all three to agree and
        treat equal-timestamp fills as an unordered batch, never as a sequence
        chosen by response order or activity ID.
        """
        from src.accounting import Fill

        try:
            symbol = symbol.upper()
            if not order_id or not math.isfinite(expected_quantity) or expected_quantity <= 0:
                return False
            if position_data is None:
                response = await self._client.get(f"{self._base}/v2/positions/{symbol}")
                if response.status_code != 200:
                    return False
                position_data = response.json() or {}
            signed = float(position_data.get("qty") or 0)
            average_entry = float(position_data.get("avg_entry_price") or 0)
            direction = TradeDirection.LONG if signed > 0 else TradeDirection.SHORT
            if (
                not math.isfinite(signed)
                or signed == 0
                or direction != expected_direction
                or abs(abs(signed) - expected_quantity) > 1e-7
                or not math.isfinite(average_entry)
                or average_entry <= 0
            ):
                return False

            opened = (
                opened_at.replace(tzinfo=UTC)
                if opened_at.tzinfo is None
                else opened_at.astimezone(UTC)
            )
            after = opened - timedelta(days=1)
            response = await self._client.get(
                f"{self._base}/v2/orders",
                params={
                    "status": "all",
                    "symbols": symbol,
                    "limit": 500,
                    "after": after.isoformat(),
                    "direction": "desc",
                },
            )
            if response.status_code != 200:
                return False
            orders = [
                row
                for row in (response.json() or [])
                if str(row.get("symbol") or "").upper() == symbol
            ]
            matching_orders = [row for row in orders if str(row.get("id") or "") == order_id]
            if len(matching_orders) != 1:
                return False
            expected_order = matching_orders[0]
            expected_side = "buy" if expected_direction == TradeDirection.LONG else "sell"
            order_quantity = float(expected_order.get("filled_qty") or 0)
            order_average = float(expected_order.get("filled_avg_price") or 0)
            if (
                expected_order.get("status") not in TERMINAL_ORDER_STATUSES
                or expected_order.get("side") != expected_side
                or not math.isfinite(order_quantity)
                or order_quantity <= 0
                or not math.isfinite(order_average)
                or order_average <= 0
                or abs(order_average - average_entry) > 1e-6
            ):
                return False
            expected_submitted = self._order_timestamp(expected_order.get("submitted_at"))
            order_submitted = {
                str(row.get("id") or ""): self._order_timestamp(row.get("submitted_at"))
                for row in orders
            }

            rows = await self.get_fills(after)
            fills = [
                Fill.from_activity(row)
                for row in rows
                if str(row.get("symbol") or "").upper() == symbol
            ]
            if not fills or len({row.activity_id for row in fills}) != len(fills):
                return False
            entries = [row for row in fills if row.order_id == order_id]
            if not entries or any(row.side.value != expected_side for row in entries):
                return False
            entry_quantity = sum((row.quantity for row in entries), Decimal(0))
            if abs(float(entry_quantity) - order_quantity) > 1e-7:
                return False
            entry_start = min(row.timestamp for row in entries)

            # A later/additional same-direction order is authoritative evidence
            # of an addition or replacement even when its FILL activity is late.
            for row in orders:
                other_id = str(row.get("id") or "")
                if other_id == order_id or row.get("side") != expected_side:
                    continue
                status = str(row.get("status") or "")
                filled_quantity = float(row.get("filled_qty") or 0)
                if (
                    not math.isfinite(filled_quantity)
                    or filled_quantity < 0
                    or (status in {"filled", "partially_filled"} and filled_quantity <= 0)
                ):
                    return False
                active = status not in TERMINAL_ORDER_STATUSES
                if not active and filled_quantity <= 0:
                    continue
                submitted = self._order_timestamp(row.get("submitted_at"))
                filled_at = (
                    self._order_timestamp(row.get("filled_at"))
                    if filled_quantity > 0
                    else None
                )
                if (
                    active
                    or submitted >= expected_submitted
                    or (filled_at is not None and filled_at >= entry_start)
                ):
                    return False

            batches = {}
            for fill in fills:
                if fill.timestamp < entry_start:
                    continue
                if fill.order_id != order_id and fill.order_id not in order_submitted:
                    return False
                if fill.timestamp == entry_start and fill.side.value != expected_side:
                    submitted = order_submitted[fill.order_id]
                    if submitted < expected_submitted:
                        # An exit from the preceding cycle is not this entry's
                        # partial exit, even in the same timestamp batch.
                        continue
                    if submitted == expected_submitted:
                        return False
                batches.setdefault(fill.timestamp, []).append(fill)

            tolerance = Decimal("0.0000001")
            signed_quantity = Decimal(0)
            residual = Decimal(0)
            for stamp in sorted(batches):
                batch = batches[stamp]
                if any(
                    row.order_id != order_id and row.side.value == expected_side
                    for row in batch
                ):
                    return False
                signed_quantity += sum(
                    (
                        row.quantity
                        if row.side.value == "buy"
                        else -row.quantity
                        for row in batch
                    ),
                    Decimal(0),
                )
                residual = (
                    signed_quantity
                    if expected_direction == TradeDirection.LONG
                    else -signed_quantity
                )
                if residual < -tolerance or residual > entry_quantity + tolerance:
                    return False
            return abs(float(residual) - expected_quantity) <= 1e-7
        except Exception as exc:  # noqa: BLE001
            logger.warning("alpaca_close_fill_cycle_unavailable", symbol=symbol, error=str(exc))
            return False

    async def close_position(
        self,
        symbol: str,
        *,
        expected_direction: TradeDirection | None = None,
        expected_quantity: float | None = None,
        expected_entry_order_id: str | None = None,
        expected_entry_opened_at: datetime | None = None,
        client_order_id: str | None = None,
        allow_legacy_empty: bool = False,
        session_factory=None,
    ) -> OrderResult:
        symbol = symbol.upper()
        session_factory = self._coordination_factory(session_factory)
        if session_factory is None:
            return OrderResult(order_id=f"close-{symbol}", symbol=symbol, status="failed")
        if expected_entry_order_id is None:
            async with self._entry_coordinator.operation(
                self.market_type.value, symbol, session_factory=session_factory
            ):
                return await self._close_position_guarded(
                    symbol,
                    expected_direction=expected_direction,
                    expected_quantity=expected_quantity,
                    expected_entry_order_id=None,
                    expected_entry_opened_at=expected_entry_opened_at,
                    client_order_id=client_order_id,
                )
        if (
            expected_direction is None
            or expected_quantity is None
            or expected_entry_opened_at is None
        ):
            return OrderResult(order_id=f"close-{symbol}", symbol=symbol, status="failed")
        async with self._entry_coordinator.operation(
            self.market_type.value, symbol, session_factory=session_factory
        ) as operation:
            if not await operation.begin_close(
                expected_entry_order_id, allow_legacy_empty=allow_legacy_empty
            ):
                # Recovery and reconciliation can read this fence but cannot
                # bootstrap or replace it from a durable trade/activity ledger.
                logger.error("alpaca_close_entry_fence_mismatch", symbol=symbol)
                return OrderResult(order_id=f"close-{symbol}", symbol=symbol, status="failed")
            return await self._close_position_guarded(
                symbol,
                expected_direction=expected_direction,
                expected_quantity=expected_quantity,
                expected_entry_order_id=expected_entry_order_id,
                expected_entry_opened_at=expected_entry_opened_at,
                client_order_id=client_order_id,
                operation=operation,
            )

    async def _close_position_guarded(
        self,
        symbol: str,
        *,
        expected_direction: TradeDirection | None,
        expected_quantity: float | None,
        expected_entry_order_id: str | None,
        expected_entry_opened_at: datetime | None,
        client_order_id: str | None,
        operation=None,
    ) -> OrderResult:
        async def fail_before_submission() -> OrderResult:
            if operation is not None and not operation.close_was_pending:
                await operation.abort_close(expected_entry_order_id)
            # A recovered pending close belongs to an earlier ambiguous request.
            # This retry's closed market/read failure says nothing about that
            # request, so restoring ACTIVE here could authorize a replacement.
            return OrderResult(order_id=f"close-{symbol}", symbol=symbol, status="failed")

        session = await self.trading_session()
        if session is MarketSession.CLOSED:
            return await fail_before_submission()
        if expected_direction is not None or expected_quantity is not None:
            # Revalidate immediately before cancelling any native stop. Recovery
            # and software exits must never close an unrelated/resized position.
            if expected_direction is None or expected_quantity is None:
                return await fail_before_submission()
            try:
                response = await self._client.get(f"{self._base}/v2/positions/{symbol}")
                if response.status_code != 200:
                    return await fail_before_submission()
                position_data = response.json() or {}
                signed = float(position_data.get("qty") or 0)
                if not math.isfinite(signed) or signed == 0:
                    logger.error("alpaca_close_ownership_mismatch", symbol=symbol)
                    return await fail_before_submission()
                direction = TradeDirection.LONG if signed > 0 else TradeDirection.SHORT
                if (
                    direction != expected_direction
                    or not math.isfinite(expected_quantity)
                    or abs(abs(signed) - expected_quantity) > 1e-7
                ):
                    logger.error("alpaca_close_ownership_mismatch", symbol=symbol)
                    return await fail_before_submission()
                if expected_entry_order_id is not None and (
                    expected_entry_opened_at is None
                    or not await self._entry_order_owns_open_position(
                        symbol,
                        expected_entry_order_id,
                        expected_entry_opened_at,
                        expected_direction,
                        expected_quantity,
                        position_data=position_data,
                    )
                ):
                    logger.error("alpaca_close_fill_cycle_mismatch", symbol=symbol)
                    return await fail_before_submission()
            except Exception as exc:  # noqa: BLE001
                logger.error("alpaca_close_ownership_unavailable", symbol=symbol, error=str(exc))
                return await fail_before_submission()
        if session is MarketSession.REGULAR:
            result = await self._close_regular_position(symbol)
        else:
            result = await self._close_extended_position(
                symbol, session, client_order_id=client_order_id
            )
        if operation is not None:
            if (
                result.status in {"rejected", "canceled", "expired"}
                and not result.filled_qty
                and not result.filled_price
            ):
                if not operation.close_was_pending:
                    await operation.abort_close(expected_entry_order_id)
            else:
                residual = await self._owned_close_residual(
                    symbol,
                    expected_entry_order_id,
                    expected_entry_opened_at,
                    expected_direction,
                    expected_quantity,
                )
                if result.status in {"filled", "closed"} or (
                    residual is not None
                    and residual < expected_quantity - 1e-7
                ):
                    await operation.confirm_close(expected_entry_order_id, residual)
            # An unchanged/unknown residual remains CLOSE_PENDING. Only this same
            # entry may retry; a replacement entry remains blocked.
        return result

    async def _owned_close_residual(
        self,
        symbol: str,
        order_id: str,
        opened_at: datetime,
        expected_direction: TradeDirection,
        previous_quantity: float,
    ) -> float | None:
        try:
            response = await self._client.get(f"{self._base}/v2/positions/{symbol}")
            if response.status_code == 404:
                return 0.0
            if response.status_code != 200:
                return None
            position_data = response.json() or {}
            signed = float(position_data.get("qty") or 0)
            if not math.isfinite(signed):
                return None
            if signed == 0:
                return 0.0
            direction = TradeDirection.LONG if signed > 0 else TradeDirection.SHORT
            residual = abs(signed)
            if (
                direction != expected_direction
                or residual > previous_quantity + 1e-7
                or not await self._entry_order_owns_open_position(
                    symbol,
                    order_id,
                    opened_at,
                    expected_direction,
                    residual,
                    position_data=position_data,
                )
            ):
                return None
            return residual
        except Exception as exc:  # noqa: BLE001
            logger.warning("alpaca_close_residual_unavailable", symbol=symbol, error=str(exc))
            return None

    async def _close_regular_position(self, symbol: str) -> OrderResult:
        orders = await self._open_symbol_orders(symbol)
        if orders is None:
            return OrderResult(order_id=f"close-{symbol}", symbol=symbol, status="failed")
        stops = [
            row
            for row in orders
            if row.get("type") in {"stop", "stop_limit"}
            and row.get("status") not in TERMINAL_ORDER_STATUSES
        ]
        if not await self._cancel_symbol_orders(symbol, orders=orders):
            await self._restore_regular_stops(symbol, stops)
            return OrderResult(order_id=f"close-{symbol}", symbol=symbol, status="failed")

        result = OrderResult(order_id=f"close-{symbol}", symbol=symbol, status="failed")
        try:
            resp = await self._client.delete(
                f"{self._base}/v2/positions/{symbol}",
                params={"cancel_orders": "true"},
            )
            if resp.status_code in (200, 204):
                data = resp.json() if resp.status_code == 200 and resp.content else {}
                order_id = data.get("id") or f"close-{symbol}"
                if order_id and not str(order_id).startswith("close-"):
                    data = await self._wait_for_fill(order_id, data)
                result = OrderResult(
                    order_id=order_id,
                    symbol=symbol,
                    status=data.get("status", "closed"),
                    filled_price=float(data.get("filled_avg_price") or 0) or None,
                    filled_qty=float(data.get("filled_qty") or 0) or None,
                )
            elif resp.status_code == 404:
                return OrderResult(order_id=f"close-{symbol}", symbol=symbol, status="filled")
            else:
                logger.warning(
                    "alpaca_close_failed",
                    symbol=symbol,
                    status=resp.status_code,
                    body=resp.text[:300],
                )
        except Exception as e:  # noqa: BLE001
            logger.warning("alpaca_close_failed", symbol=symbol, error=str(e))

        # A close may fail, remain ambiguous, or fill only part of the position.
        # Restore the captured stop for whatever quantity actually remains.
        if not await self._restore_regular_stops(symbol, stops) and result.status in {
            "filled",
            "closed",
        }:
            result = OrderResult(
                order_id=result.order_id,
                symbol=symbol,
                status="failed",
                filled_price=result.filled_price,
                filled_qty=result.filled_qty,
                filled_at=result.filled_at,
                client_order_id=result.client_order_id,
            )
        return result

    async def _restore_regular_stops(self, symbol: str, stops: list[dict]) -> bool:
        if not stops:
            return True
        if len(stops) != 1:
            logger.error("broker_stop_restore_ambiguous", symbol=symbol, count=len(stops))
            return False
        stop = stops[0]
        try:
            resp = await self._client.get(f"{self._base}/v2/positions/{symbol}")
            if resp.status_code == 404:
                return True
            if resp.status_code != 200:
                logger.error("broker_stop_restore_position_http", symbol=symbol, status=resp.status_code)
                return False
            signed_qty = float((resp.json() or {}).get("qty") or 0)
            if not math.isfinite(signed_qty):
                return False
            if signed_qty == 0:
                return True
            direction = TradeDirection.LONG if signed_qty > 0 else TradeDirection.SHORT
            expected_side = "sell" if direction == TradeDirection.LONG else "buy"
            if stop.get("side") != expected_side:
                logger.error("broker_stop_restore_side_mismatch", symbol=symbol)
                return False
            restored = await self._reconcile_protective_stop(
                symbol,
                direction,
                abs(signed_qty),
                float(stop.get("stop_price") or 0),
                create_missing=True,
                order_type=str(stop.get("type") or "stop"),
                limit_price=(
                    float(stop["limit_price"])
                    if stop.get("type") == "stop_limit" and stop.get("limit_price") is not None
                    else None
                ),
                time_in_force=(
                    stop.get("time_in_force")
                    if stop.get("time_in_force") in {"day", "gtc"}
                    else "day"
                ),
            )
            if not restored:
                logger.error("broker_stop_restore_failed", symbol=symbol)
            return restored
        except Exception as exc:  # noqa: BLE001
            logger.error("broker_stop_restore_failed", symbol=symbol, error=str(exc))
            return False

    @staticmethod
    def _extended_close_result(
        symbol: str,
        data: dict,
        client_order_id: str | None,
        expected_quantity: float | None,
    ) -> OrderResult:
        order_id = data.get("id") or f"close-{symbol}"
        if client_order_id and data.get("client_order_id") != client_order_id:
            logger.error("alpaca_close_ownership_mismatch", symbol=symbol)
            return OrderResult(
                order_id=order_id,
                symbol=symbol,
                status="failed",
                client_order_id=client_order_id,
            )
        try:
            filled_price = float(data.get("filled_avg_price") or 0)
            filled_qty = float(data.get("filled_qty") or 0)
        except (TypeError, ValueError):
            filled_price, filled_qty = 0.0, 0.0
        if not all(math.isfinite(value) and value >= 0 for value in (filled_price, filled_qty)):
            filled_price, filled_qty = 0.0, 0.0
        complete = bool(
            data.get("status") == "filled"
            and filled_price > 0
            and filled_qty > 0
            and (
                expected_quantity is None
                or filled_qty + 1e-9 >= expected_quantity
            )
        )
        broker_status = str(data.get("status") or "failed")
        clean_terminal = (
            broker_status in {"canceled", "rejected", "expired"}
            and filled_qty == 0
            and filled_price == 0
        )
        status = (
            "filled"
            if complete
            else broker_status
            if clean_terminal
            or (
                expected_quantity is None
                and broker_status in {"canceled", "rejected", "expired"}
            )
            else "failed"
        )
        return OrderResult(
            order_id=order_id,
            symbol=symbol,
            status=status,
            filled_price=filled_price or None,
            filled_qty=filled_qty or None,
            client_order_id=client_order_id,
        )

    async def _close_extended_position(
        self,
        symbol: str,
        session: MarketSession,
        *,
        client_order_id: str | None = None,
    ) -> OrderResult:
        submission_attempted = False
        try:
            # A durable ID makes an interrupted close exactly recoverable. Never
            # submit a second order merely because its first response was lost.
            if client_order_id:
                recovered = await self.get_order_by_client_order_id(client_order_id)
                if recovered is not None:
                    if recovered.get("status") not in TERMINAL_ORDER_STATUSES:
                        recovered = await self._cancel_and_fetch(recovered.get("id"), recovered)
                    return self._extended_close_result(
                        symbol, recovered, client_order_id, expected_quantity=None
                    )

            # Cancel first even when no position exists yet. An uncertain entry
            # with filled_qty=0 can otherwise remain live and fill after cleanup.
            if not await self._cancel_symbol_orders(symbol):
                return OrderResult(order_id=f"close-{symbol}", symbol=symbol, status="failed")
            position_resp = await self._client.get(f"{self._base}/v2/positions/{symbol}")
            if position_resp.status_code == 404:
                return OrderResult(order_id=f"close-{symbol}", symbol=symbol, status="filled")
            if position_resp.status_code != 200:
                logger.warning("alpaca_close_position_http", status=position_resp.status_code)
                return OrderResult(order_id=f"close-{symbol}", symbol=symbol, status="failed")
            position = position_resp.json()
            signed_qty = float(position.get("qty") or 0)
            if not math.isfinite(signed_qty):
                logger.error("alpaca_close_position_invalid_quantity", symbol=symbol)
                return OrderResult(order_id=f"close-{symbol}", symbol=symbol, status="failed")
            if signed_qty == 0:
                return OrderResult(order_id=f"close-{symbol}", symbol=symbol, status="filled")

            bid, ask = await self._latest_bid_ask(symbol, session)
            is_long = signed_qty > 0
            payload = {
                "symbol": symbol,
                "qty": str(abs(signed_qty)),
                "side": "sell" if is_long else "buy",
                "type": "limit",
                "limit_price": str(round(bid if is_long else ask, 2)),
                "time_in_force": "day",
                "extended_hours": True,
            }
            if client_order_id:
                payload["client_order_id"] = client_order_id
            submission_attempted = True
            resp = await self._client.post(f"{self._base}/v2/orders", json=payload)
            if resp.status_code not in (200, 201):
                logger.warning(
                    "alpaca_close_failed",
                    symbol=symbol,
                    status=resp.status_code,
                    body=resp.text[:300],
                )
                if client_order_id:
                    recovered = await self.get_order_by_client_order_id(client_order_id)
                    if recovered is not None:
                        return self._extended_close_result(
                            symbol, recovered, client_order_id, expected_quantity=None
                        )
                return OrderResult(order_id=f"close-{symbol}", symbol=symbol, status="failed")
            data = resp.json()
            order_id = data.get("id")
            data = await self._wait_for_fill(order_id, data)
            if data.get("status") not in TERMINAL_ORDER_STATUSES:
                data = await self._cancel_and_fetch(order_id, data)
            result = self._extended_close_result(
                symbol, data, client_order_id, expected_quantity=abs(signed_qty)
            )
            if result.status != "filled":
                logger.warning(
                    "extended_close_not_filled",
                    symbol=symbol,
                    status=data.get("status"),
                    filled_qty=result.filled_qty,
                )
            return result
        except Exception as e:  # noqa: BLE001
            logger.warning("alpaca_close_failed", symbol=symbol, error=str(e))
            if submission_attempted and client_order_id:
                try:
                    recovered = await self.get_order_by_client_order_id(client_order_id)
                    if recovered is not None:
                        if recovered.get("status") not in TERMINAL_ORDER_STATUSES:
                            recovered = await self._cancel_and_fetch(
                                recovered.get("id"), recovered
                            )
                        return self._extended_close_result(
                            symbol, recovered, client_order_id, expected_quantity=None
                        )
                except Exception as recovery_error:  # noqa: BLE001
                    logger.warning(
                        "alpaca_close_recovery_failed",
                        symbol=symbol,
                        error=str(recovery_error),
                    )
        return OrderResult(
            order_id=f"close-{symbol}",
            symbol=symbol,
            status="failed",
            client_order_id=client_order_id,
        )

    async def _open_symbol_orders(self, symbol: str) -> list[dict] | None:
        try:
            resp = await self._client.get(
                f"{self._base}/v2/orders",
                params={"status": "open", "symbols": symbol, "limit": 500},
            )
            if resp.status_code != 200:
                logger.warning("alpaca_open_orders_http", symbol=symbol, status=resp.status_code)
                return None
            rows = resp.json() or []
            if not isinstance(rows, list):
                logger.warning("alpaca_open_orders_malformed", symbol=symbol)
                return None
            return rows
        except Exception as exc:  # noqa: BLE001
            logger.warning("alpaca_open_orders_failed", symbol=symbol, error=str(exc))
            return None

    async def _cancel_symbol_orders(
        self, symbol: str, orders: list[dict] | None = None
    ) -> bool:
        if orders is None:
            orders = await self._open_symbol_orders(symbol)
        if orders is None:
            return False
        try:
            for order in orders:
                order_id = order.get("id")
                if not order_id:
                    continue
                latest = await self._cancel_and_fetch(order_id, order)
                if latest.get("status") not in TERMINAL_ORDER_STATUSES:
                    logger.warning(
                        "alpaca_cancel_unconfirmed",
                        symbol=symbol,
                        order_id=order_id,
                        status=latest.get("status"),
                    )
                    return False
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("alpaca_open_orders_failed", symbol=symbol, error=str(exc))
            return False

    async def close(self) -> None:
        await self._client.aclose()
