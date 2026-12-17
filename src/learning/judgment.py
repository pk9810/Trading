"""Blend 365d Alpaca walk-forward with live close lessons into a GO/NO-GO."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.learning.playbook import build_playbook


def _bucket_key(score: float) -> str:
    if score >= 80:
        return "80"
    if score >= 75:
        return "75"
    if score >= 70:
        return "70"
    if score >= 65:
        return "65"
    return "60"


@dataclass
class Judgment:
    go: bool
    floor: int
    allocation: float
    supports: list[str] = field(default_factory=list)
    objections: list[str] = field(default_factory=list)
    veto: str | None = None
    thesis_tail: str = ""


def _hist_floor(train: dict) -> int | None:
    if int(train.get("trades") or 0) < 20:
        return None
    if train.get("min_score") is None:
        return None
    return int(train["min_score"])


def _live_bleeding(recent_pnls: list[float], consecutive_losses: int) -> bool:
    tail = [float(x) for x in (recent_pnls or [])][-5:]
    avg = sum(tail) / len(tail) if tail else 0.0
    return consecutive_losses >= 3 or (len(tail) >= 3 and avg < 0)


def judge_trade(
    symbol: str,
    direction: str,
    score: float,
    risk_approved: bool,
    setup: dict,
    rules,
) -> Judgment:
    train = getattr(rules, "train_report", None) or {}
    ctx = setup.get("context") or {}
    hist_floor = _hist_floor(train)
    live_floor = int(getattr(rules, "min_score", 75) or 75)
    floor = live_floor
    bleeding = _live_bleeding(getattr(rules, "recent_pnls", []) or [], int(getattr(rules, "consecutive_losses", 0) or 0))
    if bleeding:
        floor = min(80, max(floor, live_floor))

    playbook = build_playbook(rules, symbol=symbol)
    supports = list(playbook["supports"])
    objections = list(playbook["objections"])
    veto: str | None = None

    buckets = train.get("score_buckets") or {}
    band = buckets.get(_bucket_key(score)) or {}
    if band.get("n"):
        line = (
            f"History at score {int(score)} band: n={band['n']}, "
            f"WR {band.get('win_rate')}%, EV {band.get('expectancy')}R"
        )
        if float(band.get("expectancy") or 0) >= 0:
            supports.append(line)
        else:
            objections.append(line + " — this band lost money in the 365d study")

    from src.learning.chart import chart_row_stats, chart_tags

    chart_losing: list[str] = []
    book = getattr(rules, "chart_book", None) or {}
    for tag in chart_tags(ctx):
        st = chart_row_stats(book.get(tag) or {})
        if st["n"] >= 3 and st["avg_pnl"] < 0:
            objections.append(
                f"This chart is {tag.replace('_', ' ')} — live avg {st['avg_pnl']:+.2f}% over {st['n']} closes"
            )
            chart_losing.append(tag)
    hist_chart = train.get("chart") or {}
    if ctx.get("pullback_long"):
        pull = hist_chart.get("pullback") or {}
        if pull.get("n") and float(pull.get("expectancy") or 0) > 0:
            supports.append(
                f"Chart history: pullbacks made {pull.get('expectancy')}R (n={pull['n']})"
            )
        elif ctx.get("structure") == "uptrend":
            supports.append("Chart: uptrend pullback — the structure the 365d study kept")

    if not risk_approved:
        veto = "Risk engine did not approve"
    elif ctx.get("chasing"):
        veto = "Chase/extension — historical study skipped these"
    elif ctx.get("chopping"):
        veto = "Chop — no edge in the 365d tape"
    elif direction == "LONG" and ctx.get("rsi_div") == "bear":
        veto = "RSI bearish divergence against a LONG"
    elif direction == "LONG" and ctx.get("candle_bias") == "bear" and ctx.get("candle") in {
        "bearish_engulfing",
        "shooting_star",
    }:
        veto = "Bearish reversal candle against a LONG"
    elif getattr(rules, "symbol_blocked", lambda s: False)(symbol):
        veto = f"{symbol} is in the live 4h loser cooldown"
    elif score < floor:
        veto = (
            f"Score {score:.0f} below live floor {floor} "
            f"(history preferred {hist_floor or 'n/a'}, live {live_floor})"
        )

    go = veto is None
    allocation = 0.0
    if go:
        if score >= 90:
            allocation = 1.0
        elif score >= 80:
            allocation = 0.75
        else:
            allocation = 0.5
            supports.append("Half size: below the 80-band that made +0.11R, but 75-band is still green historically")
        if int(getattr(rules, "consecutive_losses", 0) or 0) >= 2:
            allocation = round(allocation * 0.75, 2)
        if bleeding:
            allocation = min(allocation, 0.5)
        if chart_losing:
            allocation = round(allocation * 0.75, 2)
            objections.append("Sized down: this chart shape has been losing in the live book")

    rules_line = "; ".join(playbook.get("rules") or [])
    tail = (
        f"{playbook.get('summary') or ''}. Blended floor {floor} "
        f"(history {hist_floor or '-'}, live {live_floor}). "
        f"{'GO' if go else 'NO_GO'}"
        + (f" — {veto}" if veto else "")
        + (f" Rules: {rules_line}" if rules_line else "")
    )
    return Judgment(
        go=go,
        floor=floor,
        allocation=allocation,
        supports=supports[:6],
        objections=objections[:6],
        veto=veto,
        thesis_tail=tail,
    )
