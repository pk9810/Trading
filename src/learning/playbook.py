"""Distill 365d Alpaca study + live closes into one playbook."""

from __future__ import annotations


def _is_win_lesson(text: str) -> bool:
    t = (text or "").lower()
    return t.startswith("win on") or "keep the same structure" in t


def _is_train_lesson(text: str) -> bool:
    t = (text or "").lower()
    return "alpaca" in t and "simulated" in t


def _dedupe(rows: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for row in rows:
        key = row[:90]
        if not row or key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def build_playbook(rules, symbol: str | None = None) -> dict:
    """History, live patterns, recent PnL, last win, and last loss — not just the latest close."""
    train = getattr(rules, "train_report", None) or {}
    patterns = getattr(rules, "patterns", None) or {}
    lessons = [str(x) for x in (getattr(rules, "lessons", None) or []) if x]
    pnls = [float(x) for x in (getattr(rules, "recent_pnls", None) or [])]
    supports: list[str] = []
    objections: list[str] = []
    durable: list[str] = []

    if train.get("trades"):
        train_lesson = str(train.get("lesson") or "").strip()
        if train_lesson:
            supports.append("History: " + train_lesson)
        else:
            supports.append(
                f"History: Alpaca {train.get('trades')} trades, WR {train.get('win_rate')}%, "
                f"EV {train.get('expectancy')}R, floor {train.get('min_score')}"
            )
        durable.append(f"Score floor {train.get('min_score')} from the 365d study")
        b80 = (train.get("score_buckets") or {}).get("80") or {}
        if b80.get("n"):
            durable.append(
                f"Prefer score 80+ (n={b80['n']}, WR {b80.get('win_rate')}%, EV {b80.get('expectancy')}R)"
            )
        candle_on = train.get("candle_on") or {}
        candle_off = train.get("candle_off") or {}
        if candle_on and candle_off:
            if float(candle_off.get("expectancy") or 0) >= float(candle_on.get("expectancy") or 0):
                supports.append(
                    f"History: candle confirm OFF was better "
                    f"(EV {candle_off.get('expectancy')}R vs {candle_on.get('expectancy')}R)"
                )
                durable.append("Do not block a missing hammer")
            else:
                objections.append("History: bullish last bar helped expectancy")
                durable.append("Prefer a bullish last bar")
        elif train.get("require_candle") is False:
            durable.append("Candle confirm OFF (hurt expectancy on the hourly tape)")
        reasons = train.get("reasons") or {}
        if reasons:
            top = sorted(reasons.items(), key=lambda kv: -int(kv[1]))[:3]
            durable.append("History exits: " + ", ".join(f"{k} {v}" for k, v in top))
        adx = train.get("adx_strong") or {}
        if adx.get("n"):
            supports.append(f"History: ADX≥25 subset n={adx['n']}, EV {adx.get('expectancy')}R")

    from src.learning.chart import playbook_from_chart

    chart_s, chart_o, chart_r = playbook_from_chart(getattr(rules, "chart_book", None) or {}, train)
    supports.extend(chart_s)
    objections.extend(chart_o)
    durable.extend(chart_r)

    if pnls:
        wins = [p for p in pnls if p > 0]
        wr = round(100.0 * len(wins) / len(pnls), 1)
        avg = round(sum(pnls) / len(pnls), 3)
        line = f"Live last {len(pnls)} closes: WR {wr}%, avg {avg:+.2f}%"
        (supports if avg >= 0 else objections).append(line)
        durable.append(line)

    fake_target = int(patterns.get("fake_target") or 0)
    spread_chop = int(patterns.get("spread_chop") or 0)
    inverted = int(patterns.get("inverted_target") or 0)
    if fake_target:
        objections.append(
            f"Live: {fake_target} fake targets — only book a green fill, never a red target"
        )
        durable.append("Never mark a target that is red vs fill")
    if inverted:
        objections.append(
            f"Live: {inverted} inverted targets — rebase stop/target from the fill"
        )
        durable.append("After fill, stop < entry < target")
    if spread_chop:
        objections.append(
            f"Live: {spread_chop} spread-chop losses — skip thin names, stop past ATR"
        )
        durable.append("Skip thin/spread-chop names")

    last_chart = next((x for x in reversed(lessons) if str(x).lower().startswith("chart:")), None)
    if last_chart:
        (supports if _is_win_lesson(last_chart) or "worked on" in last_chart.lower() else objections).append(last_chart[:180])
    last_win = next((x for x in reversed(lessons) if _is_win_lesson(x)), None)
    last_loss = next(
        (
            x
            for x in reversed(lessons)
            if not _is_win_lesson(x) and not _is_train_lesson(x) and not str(x).lower().startswith("chart:")
        ),
        None,
    )
    if last_win:
        supports.append("Live win: " + last_win[:160])
    if last_loss:
        objections.append("Live loss: " + last_loss[:180])

    if symbol:
        hits = [x for x in lessons if symbol.upper() in x.upper() and not _is_train_lesson(x)]
        if hits:
            if _is_win_lesson(hits[-1]):
                supports.append(f"Live win on {symbol}: {hits[-1][:160]}")
            else:
                objections.append(f"This name: {hits[-1][:160]}")

    streak = int(getattr(rules, "consecutive_losses", 0) or 0)
    if streak >= 2:
        objections.append(f"Live streak: {streak} losses — size down and keep the high floor")

    parts: list[str] = []
    if train.get("trades"):
        parts.append(
            f"365d: {train.get('trades')}t WR {train.get('win_rate')}% floor {train.get('min_score')} "
            f"candle {'on' if train.get('require_candle') else 'off'}"
        )
    if fake_target or spread_chop or inverted:
        parts.append(
            f"Live patterns: fake_target {fake_target}, spread_chop {spread_chop}, inverted {inverted}"
        )
    if pnls:
        wr_i = round(100.0 * len([p for p in pnls if p > 0]) / len(pnls))
        parts.append(f"Live {len(pnls)} closes WR {wr_i:.0f}%")
    if last_win:
        parts.append(last_win.split(".")[0])
    if last_loss:
        parts.append(last_loss.split(".")[0][:90])
    book = getattr(rules, "chart_book", None) or {}
    if book:
        parts.append("Chart tags: " + ", ".join(list(book.keys())[:5]))
    summary = " · ".join(parts) if parts else str(getattr(rules, "last_lesson", "") or "No learning yet.")

    return {
        "summary": summary[:500],
        "supports": _dedupe(supports)[:6],
        "objections": _dedupe(objections)[:8],
        "rules": _dedupe(durable)[:10],
    }
