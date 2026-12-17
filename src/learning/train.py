"""Walk-forward train on Alpaca hourly bars using the live score + exit rules."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone

from src.agents.monitor import decide_exit, update_peak
from src.logging_config import logger
from src.models.schemas import Bar, TradeDirection
from src.scoring.engine import ScoringEngine
from src.scoring.tape import read_tape

TRAIN_UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "JPM", "UNH",
    "XOM", "LLY", "V", "MA", "COST", "NFLX", "AMD", "BAC", "WMT", "PG",
    "JNJ", "ORCL", "HD", "KO", "CSCO", "ABBV", "CRM", "DIS", "MCD", "QCOM",
    "CAT", "GE", "BA", "GS", "MS", "IBM", "PEP", "INTC", "AMAT", "NOW",
]

WARMUP = 50
ENTRY_SCORE = 60
COOLDOWN_BARS = 4


@dataclass
class SimTrade:
    symbol: str
    score: float
    direction: str
    pnl_pct: float
    r_multiple: float
    reason: str
    candle_bias: str
    adx: float
    chasing: bool
    chopping: bool
    candle: str = "bar"
    structure: str = "range"
    pullback: bool = False
    rsi_div: str = "none"


def _pnl(direction: str, entry: float, exit_px: float, stop: float) -> tuple[float, float]:
    if direction == TradeDirection.SHORT.value:
        pnl = (entry - exit_px) / entry * 100 if entry else 0.0
        risk = abs(entry - stop)
        r = (entry - exit_px) / risk if risk else 0.0
    else:
        pnl = (exit_px - entry) / entry * 100 if entry else 0.0
        risk = abs(entry - stop)
        r = (exit_px - entry) / risk if risk else 0.0
    return pnl, r


def simulate_open(
    bars: list[Bar],
    start: int,
    direction: str,
    entry: float,
    stop: float,
    target: float,
) -> tuple[float, float, str, int]:
    """Replay one trade from start+1. Returns pnl, r, reason, exit_index."""
    opened = bars[start].timestamp
    peak = entry
    is_long = direction != TradeDirection.SHORT.value
    for j in range(start + 1, len(bars)):
        bar = bars[j]
        if is_long:
            if bar.low <= stop:
                pnl, r = _pnl(direction, entry, stop, stop)
                return pnl, r, "stop_hit", j
            if bar.high >= target:
                pnl, r = _pnl(direction, entry, target, stop)
                return pnl, r, "target_hit", j
        else:
            if bar.high >= stop:
                pnl, r = _pnl(direction, entry, stop, stop)
                return pnl, r, "stop_hit", j
            if bar.low <= target:
                pnl, r = _pnl(direction, entry, target, stop)
                return pnl, r, "target_hit", j
        current = bar.close
        peak = update_peak(direction, entry, current, peak)
        reason = decide_exit(
            direction,
            entry,
            stop,
            target,
            current,
            peak,
            opened,
            bar.timestamp,
            min_hold_seconds=600,
            profit_min_hold=3600,
            stall_seconds=7200,
            time_book_seconds=14400,
        )
        if reason:
            pnl, r = _pnl(direction, entry, current, stop)
            return pnl, r, reason, j
    last = bars[-1].close
    pnl, r = _pnl(direction, entry, last, stop)
    return pnl, r, "eod", len(bars) - 1


def replay_symbol(symbol: str, bars: list[Bar], engine: ScoringEngine) -> list[SimTrade]:
    trades: list[SimTrade] = []
    i = WARMUP
    while i < len(bars) - 3:
        window = bars[: i + 1]
        setup = engine.score(symbol, window)
        tape = read_tape(window)
        score = setup.scores.total
        if (
            score >= ENTRY_SCORE
            and not tape.get("chopping")
            and not tape.get("chasing")
            and setup.direction == TradeDirection.LONG
        ):
            pnl, r, reason, exit_i = simulate_open(
                bars,
                i,
                setup.direction.value,
                setup.levels.entry,
                setup.levels.stop,
                setup.levels.target,
            )
            trades.append(
                SimTrade(
                    symbol=symbol,
                    score=score,
                    direction=setup.direction.value,
                    pnl_pct=pnl,
                    r_multiple=r,
                    reason=reason,
                    candle_bias=str(tape.get("candle_bias") or "none"),
                    adx=float(tape.get("adx") or 0),
                    chasing=bool(tape.get("chasing")),
                    chopping=bool(tape.get("chopping")),
                    candle=str((setup.context or {}).get("candle") or tape.get("candle") or "bar"),
                    structure=str((setup.context or {}).get("structure") or tape.get("structure") or "range"),
                    pullback=bool((setup.context or {}).get("pullback_long") or tape.get("pullback_long")),
                    rsi_div=str((setup.context or {}).get("rsi_div") or tape.get("rsi_div") or "none"),
                )
            )
            i = exit_i + COOLDOWN_BARS
            continue
        i += 1
    return trades


def _stats(rows: list[SimTrade]) -> dict:
    if not rows:
        return {"n": 0, "win_rate": 0.0, "expectancy": 0.0, "avg_pnl": 0.0}
    wins = [t for t in rows if t.pnl_pct > 0]
    return {
        "n": len(rows),
        "win_rate": round(len(wins) / len(rows) * 100, 2),
        "expectancy": round(sum(t.r_multiple for t in rows) / len(rows), 3),
        "avg_pnl": round(sum(t.pnl_pct for t in rows) / len(rows), 3),
    }


def fit_report(trades: list[SimTrade], symbols_ok: int, symbols_tried: int) -> dict:
    overall = _stats(trades)
    with_candle = _stats([t for t in trades if t.candle_bias == "bull"])
    no_candle = _stats([t for t in trades if t.candle_bias != "bull"])
    strong_adx = _stats([t for t in trades if t.adx >= 25])
    buckets = {}
    best_floor = 70
    best_ev = -999.0
    for floor in (60, 65, 70, 75, 80):
        subset = [t for t in trades if t.score >= floor]
        st = _stats(subset)
        buckets[str(floor)] = st
        if st["n"] >= 20 and st["expectancy"] >= best_ev:
            best_ev = st["expectancy"]
            best_floor = floor
    require_candle = with_candle["n"] >= 15 and with_candle["expectancy"] > no_candle["expectancy"]
    reasons: dict[str, int] = defaultdict(int)
    for t in trades:
        reasons[t.reason] += 1
    from src.learning.chart import chart_tags

    by_tag: dict[str, list[SimTrade]] = defaultdict(list)
    for t in trades:
        ctx = {
            "candle": t.candle,
            "candle_bias": t.candle_bias,
            "structure": t.structure,
            "pullback_long": t.pullback,
            "adx": t.adx,
            "chasing": t.chasing,
            "chopping": t.chopping,
            "rsi_div": t.rsi_div,
        }
        for tag in chart_tags(ctx):
            by_tag[tag].append(t)
    chart = {k: _stats(v) for k, v in by_tag.items()}
    pull = chart.get("pullback") or {}
    lesson = (
        f"Alpaca {symbols_ok}/{symbols_tried} names, {overall['n']} simulated trades, "
        f"WR {overall['win_rate']:.1f}%, EV {overall['expectancy']:.2f}R. "
        f"Score floor {best_floor}. Candle confirm {'ON' if require_candle else 'off'}."
        + (
            f" Pullback EV {pull.get('expectancy')}R."
            if pull.get("n")
            else " Chart: skip chase/chop."
        )
    )
    return {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "symbols": symbols_ok,
        "symbols_tried": symbols_tried,
        "trades": overall["n"],
        "win_rate": overall["win_rate"],
        "expectancy": overall["expectancy"],
        "avg_pnl": overall["avg_pnl"],
        "min_score": best_floor,
        "require_candle": require_candle,
        "min_stop_pct": 0.02,
        "candle_on": with_candle,
        "candle_off": no_candle,
        "adx_strong": strong_adx,
        "score_buckets": buckets,
        "reasons": dict(reasons),
        "chart": chart,
        "lesson": lesson,
    }


async def fetch_and_train(days: int = 365, timeframe: str = "1H") -> dict:
    from src.learning.adaptive import persist_rules, rules
    from src.markets.alpaca.adapter import AlpacaAdapter

    adapter = AlpacaAdapter()
    engine = ScoringEngine()
    saved_candle = rules.require_candle
    rules.require_candle = False
    all_trades: list[SimTrade] = []
    ok = 0
    try:
        for symbol in TRAIN_UNIVERSE:
            bars = await adapter.get_bars_history(symbol, timeframe=timeframe, days=days, limit=5000)
            if len(bars) < WARMUP + 10:
                logger.info("train_skip_short", symbol=symbol, bars=len(bars))
                continue
            ok += 1
            got = replay_symbol(symbol, bars, engine)
            all_trades.extend(got)
            logger.info("train_symbol", symbol=symbol, bars=len(bars), trades=len(got))
    finally:
        rules.require_candle = saved_candle
        await adapter.close()

    report = fit_report(all_trades, ok, len(TRAIN_UNIVERSE))
    rules.apply_train_fit(report)
    await persist_rules()
    logger.info("train_complete", **{k: report[k] for k in ("trades", "win_rate", "expectancy", "min_score", "require_candle")})
    return report


async def main() -> None:
    from src.models.db import init_db

    await init_db()
    report = await fetch_and_train()
    print(report["lesson"])
    print(
        f"buckets={report['score_buckets']} candle_on={report['candle_on']} "
        f"candle_off={report['candle_off']} reasons={report['reasons']}"
    )


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
