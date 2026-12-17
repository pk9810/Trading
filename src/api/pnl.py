from datetime import datetime, timezone
from zoneinfo import ZoneInfo

NY_TZ = ZoneInfo("America/New_York")


def dollar_pnl(
    entry: float,
    exit_price: float | None,
    quantity: float,
    direction: str,
    pnl_pct: float | None = None,
) -> float:
    """Dollar P&L for a fill. Falls back to entry * qty * pnl_pct when exit is missing."""
    if not entry or not quantity:
        return 0.0
    if exit_price is not None and exit_price > 0:
        move = (entry - exit_price) if direction == "SHORT" else (exit_price - entry)
        return round(move * quantity, 2)
    if pnl_pct is not None:
        return round(entry * quantity * pnl_pct / 100.0, 2)
    return 0.0


def split_profit_loss(amounts: list[float]) -> dict:
    profit = round(sum(a for a in amounts if a > 0), 2)
    loss = round(sum(a for a in amounts if a < 0), 2)
    return {
        "profit": profit,
        "loss": round(abs(loss), 2),
        "net": round(profit + loss, 2),
        "wins": sum(1 for a in amounts if a > 0),
        "losses": sum(1 for a in amounts if a < 0),
        "trades": len(amounts),
    }


def ny_period_starts(now: datetime | None = None) -> tuple[datetime, datetime]:
    """Naive UTC datetimes for the start of the NY trading day and calendar month."""
    stamp = now or datetime.now(timezone.utc)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    ny = stamp.astimezone(NY_TZ)
    day_start = ny.replace(hour=0, minute=0, second=0, microsecond=0)
    month_start = ny.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    return (
        day_start.astimezone(timezone.utc).replace(tzinfo=None),
        month_start.astimezone(timezone.utc).replace(tzinfo=None),
    )


def _as_naive_utc(ts: datetime | None) -> datetime | None:
    if ts is None:
        return None
    if ts.tzinfo is not None:
        return ts.astimezone(timezone.utc).replace(tzinfo=None)
    return ts


def round_trip_pnls(fills: list[dict]) -> list[tuple[datetime, float, str]]:
    """FIFO round-trips from broker fills. Each fill is symbol/side/qty/price/time."""
    from collections import defaultdict, deque

    books: dict[str, deque] = defaultdict(deque)
    results: list[tuple[datetime, float, str]] = []
    for f in sorted(fills, key=lambda x: x.get("time") or datetime.min):
        symbol = f.get("symbol") or ""
        side = (f.get("side") or "buy").lower()
        qty = float(f.get("qty") or 0)
        price = float(f.get("price") or 0)
        ts = f.get("time") or datetime.utcnow()
        if qty <= 0 or price <= 0 or not symbol:
            continue
        opening = "buy" if side == "buy" else "sell"
        closing = "sell" if side == "buy" else "buy"
        while qty > 1e-9 and books[symbol] and books[symbol][0][0] == closing:
            pos_side, pos_qty, pos_price = books[symbol][0]
            match = min(qty, pos_qty)
            if pos_side == "buy":
                pnl = (price - pos_price) * match
            else:
                pnl = (pos_price - price) * match
            results.append((ts, round(pnl, 2), symbol))
            pos_qty -= match
            qty -= match
            if pos_qty <= 1e-9:
                books[symbol].popleft()
            else:
                books[symbol][0] = (pos_side, pos_qty, pos_price)
        if qty > 1e-9:
            books[symbol].append((opening, qty, price))
    return results


def coalesce_symbol_pnls(trips: list[tuple]) -> list[tuple[datetime, float]]:
    """Merge partial fills of the same symbol in the same minute. Separate round-trips stay separate."""
    from collections import defaultdict

    grouped: dict[tuple, list] = defaultdict(lambda: [None, 0.0])
    for item in trips:
        ts, pnl = item[0], item[1]
        symbol = item[2] if len(item) > 2 else "_"
        naive = _as_naive_utc(ts) or datetime.min
        key = (symbol, naive.replace(second=0, microsecond=0))
        grouped[key][0] = ts
        grouped[key][1] = round(grouped[key][1] + pnl, 2)
    return [(ts, pnl) for ts, pnl in grouped.values() if ts is not None]


def apply_unrealized(bucket: dict, unrealized: float) -> dict:
    """Fold open mark-to-market into profit/loss so daily and monthly nets stay comparable."""
    u = round(float(unrealized or 0), 2)
    profit = float(bucket.get("profit") or 0)
    loss = float(bucket.get("loss") or 0)
    if u > 0:
        profit = round(profit + u, 2)
    elif u < 0:
        loss = round(loss + abs(u), 2)
    return {
        **bucket,
        "profit": profit,
        "loss": loss,
        "net": round(profit - loss, 2),
    }


def align_net(bucket: dict, broker_net: float) -> dict:
    """Force net to match the broker; residual goes to profit or loss."""
    residual = round(float(broker_net) - float(bucket.get("net") or 0), 2)
    profit = float(bucket.get("profit") or 0)
    loss = float(bucket.get("loss") or 0)
    wins = int(bucket.get("wins") or 0)
    losses = int(bucket.get("losses") or 0)
    trades = int(bucket.get("trades") or 0)
    if residual > 0:
        profit = round(profit + residual, 2)
        if trades == 0:
            wins, trades = 1, 1
    elif residual < 0:
        loss = round(loss - residual, 2)
        if trades == 0:
            losses, trades = 1, 1
    return {
        **bucket,
        "profit": profit,
        "loss": loss,
        "net": round(float(broker_net), 2),
        "wins": wins,
        "losses": losses,
        "trades": trades,
    }


def summarize_fill_pnls(
    trips: list[tuple],
    day_start: datetime,
    month_start: datetime,
    unrealized: float = 0.0,
) -> dict:
    coalesced = coalesce_symbol_pnls(trips)
    daily: list[float] = []
    monthly: list[float] = []
    for ts, pnl in coalesced:
        naive = _as_naive_utc(ts)
        if naive and naive >= month_start:
            monthly.append(pnl)
        if naive and naive >= day_start:
            daily.append(pnl)
    return {
        "timezone": "America/New_York",
        "daily": apply_unrealized(split_profit_loss(daily), unrealized),
        "monthly": apply_unrealized(split_profit_loss(monthly), unrealized),
        "unrealized": round(unrealized, 2),
        "source": "alpaca",
    }


def summarize_pnl(
    trades: list,
    quotes: dict[str, float],
    now: datetime | None = None,
) -> dict:
    """Build daily/monthly profit, loss, and net from trade records.

    Closed trades count on closed_at. Open trades contribute mark-to-market
    unrealized P&L to both today and the month.
    """
    day_start, month_start = ny_period_starts(now)
    daily: list[float] = []
    monthly: list[float] = []
    unrealized = 0.0

    for t in trades:
        direction = getattr(t, "direction", "LONG")
        entry = float(getattr(t, "entry_price", 0) or 0)
        qty = float(getattr(t, "quantity", 0) or 0)
        status = getattr(t, "status", "open")
        if status == "closed":
            amount = dollar_pnl(
                entry,
                getattr(t, "exit_price", None),
                qty,
                direction,
                getattr(t, "pnl_pct", None),
            )
            closed_at = _as_naive_utc(getattr(t, "closed_at", None))
            if closed_at and closed_at >= month_start:
                monthly.append(amount)
            if closed_at and closed_at >= day_start:
                daily.append(amount)
            continue

        current = quotes.get(getattr(t, "symbol", ""), entry)
        amount = dollar_pnl(entry, current, qty, direction)
        unrealized += amount
        daily.append(amount)
        monthly.append(amount)

    return {
        "timezone": "America/New_York",
        "daily": split_profit_loss(daily),
        "monthly": split_profit_loss(monthly),
        "unrealized": round(unrealized, 2),
    }
