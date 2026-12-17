"""Learn which chart setups (structure, candle, ADX, pullback) actually paid."""

from __future__ import annotations

import re

CANDLES = (
    "bullish_engulfing",
    "bearish_engulfing",
    "hammer",
    "shooting_star",
    "doji",
    "inside_bar",
)


def chart_tags(ctx: dict | None) -> list[str]:
    ctx = ctx or {}
    tags: list[str] = []
    if ctx.get("chasing"):
        tags.append("chase")
    if ctx.get("chopping"):
        tags.append("chop")
    if ctx.get("pullback_long"):
        tags.append("pullback")
    structure = str(ctx.get("structure") or "")
    if structure in {"uptrend", "downtrend", "range"}:
        tags.append(f"structure_{structure}")
    candle = str(ctx.get("candle") or "")
    if candle in CANDLES:
        tags.append(f"candle_{candle}")
    bias = str(ctx.get("candle_bias") or "")
    if bias in {"bull", "bear"}:
        tags.append(f"bias_{bias}")
    adx = float(ctx.get("adx") or 0)
    if adx >= 25:
        tags.append("adx_strong")
    elif adx and adx < 20:
        tags.append("adx_weak")
    rsi_div = str(ctx.get("rsi_div") or "none")
    if rsi_div in {"bear", "bull"}:
        tags.append(f"rsi_{rsi_div}_div")
    if ctx.get("bb_squeeze"):
        tags.append("bb_squeeze")
    zone = str(ctx.get("fib_zone") or "")
    if zone and zone not in {"none", ""}:
        tags.append(f"fib_{zone}")
    return tags


def record_chart_close(book: dict, ctx: dict | None, pnl: float) -> dict:
    """Mutate and return chart_book stats for this close."""
    for tag in chart_tags(ctx):
        row = book.setdefault(tag, {"n": 0, "wins": 0, "pnl": 0.0})
        row["n"] = int(row.get("n") or 0) + 1
        row["wins"] = int(row.get("wins") or 0) + (1 if pnl > 0 else 0)
        row["pnl"] = round(float(row.get("pnl") or 0) + float(pnl), 3)
    return book


def chart_row_stats(row: dict) -> dict:
    n = int(row.get("n") or 0)
    if n <= 0:
        return {"n": 0, "win_rate": 0.0, "avg_pnl": 0.0}
    return {
        "n": n,
        "win_rate": round(100.0 * int(row.get("wins") or 0) / n, 1),
        "avg_pnl": round(float(row.get("pnl") or 0) / n, 3),
    }


def lesson_from_chart(symbol: str, pnl: float, direction: str, ctx: dict | None) -> str | None:
    ctx = ctx or {}
    if not ctx:
        return None
    tags = chart_tags(ctx)
    if not tags:
        return None
    candle = str(ctx.get("candle") or "bar").replace("_", " ")
    structure = str(ctx.get("structure") or "tape")
    adx = ctx.get("adx")
    adx_bit = f", ADX {float(adx):.0f}" if adx else ""
    shape = f"{structure}"
    if ctx.get("pullback_long"):
        shape += " pullback"
    if ctx.get("chasing"):
        shape += " chase"
    if ctx.get("chopping"):
        shape += " chop"
    if candle not in {"bar", "none", ""}:
        shape += f" {candle}"
    outcome = "gain" if pnl >= 0 else "loss"
    return f"Chart: {symbol} {direction} recorded a {pnl:.2f}% {outcome} on {shape}{adx_bit}."


def parse_chart_context(payload: dict | None, memo: str = "") -> dict:
    """Recover the entry chart from an analyze memo (payload.context or scored memo text)."""
    payload = payload or {}
    ctx = payload.get("context")
    if isinstance(ctx, dict) and (ctx.get("structure") or ctx.get("candle") or ctx.get("adx")):
        return dict(ctx)
    scores = payload.get("scores") or {}
    if isinstance(scores, dict) and isinstance(scores.get("_chart"), dict):
        return dict(scores["_chart"])
    text = f"{memo} {payload.get('memo') or ''}"
    out: dict = {}
    if "structure=uptrend" in text or "structure uptrend" in text.lower() or "uptrend" in text.lower():
        out["structure"] = "uptrend"
    elif "structure=downtrend" in text or "downtrend" in text.lower():
        out["structure"] = "downtrend"
    elif "structure=range" in text or re.search(r":\s*range\b", text.lower()) or "range," in text.lower():
        out["structure"] = "range"
    if "pullback" in text.lower():
        out["pullback_long"] = True
    if "extended" in text.lower() or "chase" in text.lower():
        out["chasing"] = True
    if re.search(r"\bchop\b", text.lower()):
        out["chopping"] = True
    for name in CANDLES:
        if name.replace("_", " ") in text.lower() or name in text.lower():
            out["candle"] = name
            out["candle_bias"] = (
                "bull" if name in {"hammer", "bullish_engulfing"} else
                "bear" if name in {"shooting_star", "bearish_engulfing"} else
                "none"
            )
            break
    adx_m = re.search(r"ADX\s+(\d+(?:\.\d+)?)", text, re.I)
    if adx_m:
        out["adx"] = float(adx_m.group(1))
    if "rsi bear" in text.lower():
        out["rsi_div"] = "bear"
    elif "rsi bull" in text.lower():
        out["rsi_div"] = "bull"
    if "bb squeeze" in text.lower() or "squeeze" in text.lower():
        out["bb_squeeze"] = True
    fib_m = re.search(r"fib\s+(38|50|618|0\.\d+|extension|breakdown)", text, re.I)
    if fib_m:
        out["fib_zone"] = fib_m.group(1)
    return out


def playbook_from_chart(book: dict, train: dict | None = None) -> tuple[list[str], list[str], list[str]]:
    """Return supporting, adverse, and neutral chart-history observations."""
    supports: list[str] = []
    objections: list[str] = []
    observations: list[str] = []
    train = train or {}
    adx = train.get("adx_strong") or {}
    if adx.get("n"):
        supports.append(f"Chart history: ADX≥25 n={adx['n']}, EV {adx.get('expectancy')}R")
    candle_on = train.get("candle_on") or {}
    candle_off = train.get("candle_off") or {}
    if candle_on and candle_off:
        observations.append(
            f"Chart study candle EV: with {candle_on.get('expectancy')}R, "
            f"without {candle_off.get('expectancy')}R"
        )
    hist_chart = train.get("chart") or {}
    pull = hist_chart.get("pullback") or {}
    if pull.get("n"):
        line = (
            f"Chart history: pullback n={pull['n']}, WR {pull.get('win_rate')}%, "
            f"EV {pull.get('expectancy')}R"
        )
        (supports if float(pull.get("expectancy") or 0) >= 0 else objections).append(line)

    ranked = []
    for tag, row in (book or {}).items():
        st = chart_row_stats(row)
        if st["n"] < 2:
            continue
        ranked.append((tag, st))
    ranked.sort(key=lambda x: (-x[1]["n"], x[1]["avg_pnl"]))
    for tag, st in ranked[:6]:
        line = f"Chart live {tag}: n={st['n']}, WR {st['win_rate']}%, avg {st['avg_pnl']:+.2f}%"
        (objections if st["avg_pnl"] < 0 else supports).append(line)
        observations.append(line)
    return supports, objections, observations
