from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import asyncio
import httpx

from src.config import settings
from src.logging_config import logger
from src.markets.alpaca.universe import UniverseManager
from src.markets.base import MarketAdapter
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

NY_TZ = ZoneInfo("America/New_York")


class AlpacaAdapter(MarketAdapter):
    market_type = MarketType.US_EQUITY

    def __init__(self) -> None:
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

    def is_market_open(self) -> bool:
        now = datetime.now(NY_TZ)
        if now.weekday() >= 5:
            return False
        return time(9, 30) <= now.time() <= time(16, 0)

    async def get_universe(self) -> list[SymbolMeta]:
        return await self._universe.get_symbols()

    async def get_quote(self, symbol: str) -> Quote:
        """Mark price from last IEX trade, not the ask (ask made losers look like winners)."""
        try:
            resp = await self._client.get(
                f"{self._data_base}/v2/stocks/{symbol}/trades/latest",
                params={"feed": "iex"},
            )
            if resp.status_code == 200:
                price = float((resp.json().get("trade") or {}).get("p") or 0)
                if price > 0:
                    return Quote(symbol=symbol, price=price)
        except Exception as e:
            logger.warning("alpaca_trade_failed", symbol=symbol, error=str(e))
        try:
            resp = await self._client.get(
                f"{self._data_base}/v2/stocks/{symbol}/quotes/latest",
                params={"feed": "iex"},
            )
            if resp.status_code == 200:
                data = resp.json().get("quote", {})
                ask = float(data.get("ap") or 0)
                bid = float(data.get("bp") or 0)
                if bid and ask:
                    return Quote(symbol=symbol, price=round((bid + ask) / 2, 4))
                if bid or ask:
                    return Quote(symbol=symbol, price=bid or ask)
        except Exception as e:
            logger.warning("alpaca_quote_failed", symbol=symbol, error=str(e))
        bars = await self.get_bars(symbol, limit=1)
        price = bars[-1].close if bars else 100.0
        return Quote(symbol=symbol, price=price)

    async def get_news(self, symbol: str, limit: int = 8) -> list[dict]:
        """Latest headlines from Alpaca News API."""
        try:
            resp = await self._client.get(
                f"{self._data_base}/v1beta1/news",
                params={"symbols": symbol, "limit": limit, "include_content": False},
                timeout=8.0,
            )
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
        except Exception as e:
            logger.warning("alpaca_news_failed", symbol=symbol, error=str(e))
            return []

    async def get_bars(self, symbol: str, timeframe: str = "1H", limit: int = 200) -> list[Bar]:
        tf_map = {"1H": "1Hour", "4H": "4Hour", "1D": "1Day", "15Min": "15Min"}
        alpaca_tf = tf_map.get(timeframe, "1Hour")
        days = 45 if timeframe in {"1H", "15Min"} else 400
        start = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT00:00:00Z")
        bars = await self._fetch_bars(symbol, alpaca_tf, start, limit)
        if len(bars) >= 20:
            return bars
        logger.warning("alpaca_bars_short", symbol=symbol, count=len(bars))
        return self._synthetic_bars(symbol, limit)

    async def get_bars_history(
        self, symbol: str, timeframe: str = "1H", days: int = 365, limit: int = 5000
    ) -> list[Bar]:
        tf_map = {"1H": "1Hour", "4H": "4Hour", "1D": "1Day", "15Min": "15Min"}
        alpaca_tf = tf_map.get(timeframe, "1Hour")
        start = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT00:00:00Z")
        bars = await self._fetch_bars(symbol, alpaca_tf, start, limit)
        return bars

    async def _fetch_bars(self, symbol: str, alpaca_tf: str, start: str, limit: int) -> list[Bar]:
        out: list[Bar] = []
        page = None
        try:
            while len(out) < limit:
                params = {
                    "timeframe": alpaca_tf,
                    "limit": min(10000, limit - len(out)),
                    "start": start,
                    "adjustment": "split",
                    "feed": "iex",
                }
                if page:
                    params["page_token"] = page
                resp = await self._client.get(
                    f"{self._data_base}/v2/stocks/{symbol}/bars",
                    params=params,
                )
                if resp.status_code != 200:
                    logger.warning("alpaca_bars_http", symbol=symbol, status=resp.status_code, body=resp.text[:200])
                    break
                payload = resp.json() or {}
                raw = payload.get("bars") or []
                for b in raw:
                    out.append(
                        Bar(
                            timestamp=datetime.fromisoformat(b["t"].replace("Z", "+00:00")),
                            open=float(b["o"]),
                            high=float(b["h"]),
                            low=float(b["l"]),
                            close=float(b["c"]),
                            volume=float(b["v"]),
                        )
                    )
                page = payload.get("next_page_token")
                if not page or not raw:
                    break
        except Exception as e:
            logger.warning("alpaca_bars_failed", symbol=symbol, error=str(e))
        return out

    def _synthetic_bars(self, symbol: str, limit: int) -> list[Bar]:
        seed = sum(ord(c) for c in symbol)
        prices = [100 + seed % 50]
        for _ in range(1, limit):
            prices.append(prices[-1] * (1 + (seed % 7 - 3) * 0.002))
        return [
            Bar(
                timestamp=datetime.now(timezone.utc),
                open=p * 0.999,
                high=p * 1.005,
                low=p * 0.995,
                close=p,
                volume=1_000_000,
            )
            for p in prices
        ]

    async def scan_market_batch(self) -> list[dict]:
        """Fast batch scan via Alpaca snapshots — full listed universe when uncapped."""
        batch = await self._universe.next_scan_batch()
        if not batch:
            return []

        results: list[dict] = []
        chunk_size = 100
        symbols = [m.symbol for m in batch]
        meta_map = {m.symbol: m for m in batch}
        dropped_price = 0
        missing = 0
        chunks = [symbols[i : i + chunk_size] for i in range(0, len(symbols), chunk_size)]
        sem = asyncio.Semaphore(8)

        async def fetch_chunk(chunk: list[str]) -> tuple[list[dict], int, int]:
            async with sem:
                parsed: list[dict] = []
                dropped = 0
                miss = 0
                try:
                    resp = await self._client.get(
                        f"{self._data_base}/v2/stocks/snapshots",
                        params={"symbols": ",".join(chunk), "feed": "iex"},
                    )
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
                        row = self._parse_snapshot(sym, snap, meta_map.get(sym))
                        if row:
                            parsed.append(row)
                        else:
                            dropped += 1
                    miss = len(set(chunk) - returned)
                except Exception as e:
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
            universe_total=len(await self._universe.get_symbols()),
        )
        return results

    def _parse_snapshot(self, symbol: str, snap: dict, meta: SymbolMeta | None) -> dict | None:
        daily = snap.get("dailyBar") or {}
        prev = snap.get("prevDailyBar") or {}
        trade = snap.get("latestTrade") or {}
        minute = snap.get("minuteBar") or {}

        price = float(trade.get("p") or daily.get("c") or minute.get("c") or prev.get("c") or 0)
        if price < settings.scan_min_price:
            return None

        vol = float(daily.get("v") or 0)
        prev_vol = float(prev.get("v") or 0)
        liq_vol = max(vol, prev_vol)
        if settings.scan_min_daily_volume and liq_vol < settings.scan_min_daily_volume:
            return None
        if settings.scan_min_dollar_volume and liq_vol * price < settings.scan_min_dollar_volume:
            return None

        quote = snap.get("latestQuote") or {}
        bid = float(quote.get("bp") or 0)
        ask = float(quote.get("ap") or 0)
        if bid > 0 and ask > bid and settings.scan_max_spread_pct > 0:
            spread_pct = (ask - bid) / price * 100
            if spread_pct > settings.scan_max_spread_pct:
                return None

        prev_vol_den = prev_vol if prev_vol else 1.0
        volume_change_pct = ((vol - prev_vol_den) / prev_vol_den * 100) if prev_vol_den else 0.0

        prev_close = float(prev.get("c") or daily.get("o") or price)
        momentum_pct = ((price - prev_close) / prev_close * 100) if prev_close else 0.0

        high = float(daily.get("h") or price)
        low = float(daily.get("l") or price)
        volatility_pct = ((high - low) / price * 100) if price else 0.0

        return {
            "symbol": symbol,
            "market": MarketType.US_EQUITY,
            "sector": meta.sector if meta else "Other",
            "price": price,
            "momentum_pct": round(momentum_pct, 2),
            "volume_change_pct": round(volume_change_pct, 2),
            "volatility_pct": round(volatility_pct, 2),
        }

    async def scan_market(self) -> list[Quote]:
        batch = await self.scan_market_batch()
        return [Quote(symbol=r["symbol"], price=r["price"]) for r in batch]

    async def get_equity(self) -> float:
        try:
            resp = await self._client.get(f"{self._base}/v2/account")
            if resp.status_code == 200:
                return float(resp.json().get("equity", 100_000))
        except Exception as e:
            logger.warning("alpaca_equity_failed", error=str(e))
        return 100_000.0

    async def place_order(self, order: OrderRequest) -> OrderResult:
        side = "buy" if order.direction == TradeDirection.LONG else "sell"
        qty = str(max(int(order.quantity), 1))
        payload = {
            "symbol": order.symbol,
            "qty": qty,
            "side": side,
            "type": order.order_type,
            "time_in_force": "day",
        }
        if order.stop_price and order.limit_price:
            payload["order_class"] = "bracket"
            payload["stop_loss"] = {"stop_price": str(round(float(order.stop_price), 2))}
            payload["take_profit"] = {"limit_price": str(round(float(order.limit_price), 2))}
        elif order.stop_price:
            payload["order_class"] = "oto"
            payload["stop_loss"] = {"stop_price": str(round(float(order.stop_price), 2))}
        try:
            resp = await self._client.post(f"{self._base}/v2/orders", json=payload)
            # Never retry a rejected protective order as an unprotected order.
            if resp.status_code in (200, 201):
                data = resp.json()
                data = await self._wait_for_fill(data.get("id"), data)
                return OrderResult(
                    order_id=data.get("id", "paper"),
                    symbol=order.symbol,
                    status=data.get("status", "filled"),
                    filled_price=float(data.get("filled_avg_price") or 0) or None,
                    filled_qty=float(data.get("filled_qty") or 0) or None,
                )
            logger.warning("alpaca_order_http", symbol=order.symbol, status=resp.status_code, body=resp.text[:200])
        except Exception as e:
            logger.warning("alpaca_order_failed", symbol=order.symbol, error=str(e))
        return OrderResult(
            order_id=f"rejected-{order.symbol}",
            symbol=order.symbol,
            status="rejected",
            filled_price=None,
            filled_qty=None,
        )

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
            except Exception:
                break
        return latest

    async def get_fills(self, after: datetime) -> list[dict]:
        try:
            after_s = after.replace(tzinfo=timezone.utc).isoformat().replace("+00:00", "Z")
            fills: list[dict] = []
            token = None
            for _ in range(50):
                params: dict = {"after": after_s, "direction": "asc", "page_size": 100}
                if token:
                    params["page_token"] = token
                resp = await self._client.get(
                    f"{self._base}/v2/account/activities/FILL",
                    params=params,
                )
                if resp.status_code != 200:
                    logger.warning("alpaca_fills_http", status=resp.status_code)
                    break
                rows = resp.json() or []
                if not rows:
                    break
                for item in rows:
                    raw_ts = item.get("transaction_time") or item.get("date")
                    try:
                        ts = datetime.fromisoformat(str(raw_ts).replace("Z", "+00:00"))
                    except Exception:
                        ts = datetime.now(timezone.utc)
                    if ts.tzinfo is not None:
                        ts = ts.astimezone(timezone.utc).replace(tzinfo=None)
                    fills.append(
                        {
                            "symbol": item.get("symbol") or "",
                            "side": (item.get("side") or "buy").lower(),
                            "qty": float(item.get("qty") or 0),
                            "price": float(item.get("price") or 0),
                            "time": ts,
                        }
                    )
                if len(rows) < 100:
                    break
                next_token = rows[-1].get("id")
                if not next_token or next_token == token:
                    break
                token = next_token
            return fills
        except Exception as e:
            logger.warning("alpaca_fills_failed", error=str(e))
            return []

    async def get_pnl_snapshot(self) -> dict | None:
        from src.api.pnl import align_net, ny_period_starts, round_trip_pnls, summarize_fill_pnls

        day_start, month_start = ny_period_starts()
        fills = await self.get_fills(month_start)
        trips = round_trip_pnls(fills)
        unrealized = 0.0
        try:
            positions = await self.get_positions()
            for p in positions:
                if p.direction == TradeDirection.SHORT:
                    unrealized += (p.entry_price - p.current_price) * p.quantity
                else:
                    unrealized += (p.current_price - p.entry_price) * p.quantity
        except Exception:
            positions = []
        snapshot = summarize_fill_pnls(trips, day_start, month_start, unrealized)
        try:
            resp = await self._client.get(f"{self._base}/v2/account")
            if resp.status_code == 200:
                acct = resp.json()
                equity = float(acct.get("equity") or 0)
                last = float(acct.get("last_equity") or 0)
                if last:
                    snapshot["daily"] = align_net(snapshot["daily"], round(equity - last, 2))
        except Exception as e:
            logger.warning("alpaca_account_pnl_failed", error=str(e))
        snapshot["source"] = "alpaca"
        return snapshot

    async def get_positions(self) -> list[Position]:
        try:
            resp = await self._client.get(f"{self._base}/v2/positions")
            if resp.status_code == 200:
                positions = []
                for p in resp.json():
                    positions.append(
                        Position(
                            symbol=p["symbol"],
                            market=MarketType.US_EQUITY,
                            direction=TradeDirection.LONG
                            if float(p["qty"]) > 0
                            else TradeDirection.SHORT,
                            quantity=abs(float(p["qty"])),
                            entry_price=float(p["avg_entry_price"]),
                            current_price=float(p["current_price"]),
                            stop_loss=float(p["avg_entry_price"]) * 0.97,
                            target_price=float(p["avg_entry_price"]) * 1.06,
                        )
                    )
                return positions
        except Exception as e:
            logger.warning("alpaca_positions_failed", error=str(e))
        return []

    async def close_position(self, symbol: str) -> OrderResult:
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
                return OrderResult(
                    order_id=order_id,
                    symbol=symbol,
                    status=data.get("status", "closed"),
                    filled_price=float(data.get("filled_avg_price") or 0) or None,
                    filled_qty=float(data.get("filled_qty") or 0) or None,
                )
        except Exception as e:
            logger.warning("alpaca_close_failed", symbol=symbol, error=str(e))
            return OrderResult(order_id=f"close-{symbol}", symbol=symbol, status="failed")
        logger.warning(
            "alpaca_close_failed",
            symbol=symbol,
            status=resp.status_code,
            body=resp.text[:300],
        )
        return OrderResult(order_id=f"close-{symbol}", symbol=symbol, status="failed")

    async def close(self) -> None:
        await self._client.aclose()
