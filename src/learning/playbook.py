"""Summarize historical training and live closes as non-binding evidence."""

from __future__ import annotations


def _is_win_lesson(text: str) -> bool:
    t = (text or "").lower()
    return t.startswith("win on") or " gain" in t or "keep the same structure" in t


def _is_loss_lesson(text: str) -> bool:
    t = (text or "").lower()
    return t.startswith("loss on") or " loss" in t or " lost " in f" {t} "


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
    """Build display evidence; none of these values are executable trading rules."""
    train = getattr(rules, "train_report", None) or {}
    patterns = getattr(rules, "patterns", None) or {}
    lessons = [str(x) for x in (getattr(rules, "lessons", None) or []) if x]
    pnls = [float(x) for x in (getattr(rules, "recent_pnls", None) or [])]
    supports: list[str] = []
    objections: list[str] = []
    observations: list[str] = []

    if train.get("trades"):
        train_lesson = str(train.get("lesson") or "").strip()
        if train_lesson:
            supports.append("History: " + train_lesson)
        else:
            supports.append(
                f"History: Alpaca {train.get('trades')} trades, WR {train.get('win_rate')}%, "
                f"EV {train.get('expectancy')}R"
            )
        if train.get("min_score") is not None:
            observations.append(
                f"Study selected score threshold {train.get('min_score')}; not applied to live scoring"
            )
        b80 = (train.get("score_buckets") or {}).get("80") or {}
        if b80.get("n"):
            observations.append(
                f"Study score 80+ subset: n={b80['n']}, WR {b80.get('win_rate')}%, "
                f"EV {b80.get('expectancy')}R"
            )
        candle_on = train.get("candle_on") or {}
        candle_off = train.get("candle_off") or {}
        if candle_on and candle_off:
            observations.append(
                f"Study candle comparison: with confirmation EV {candle_on.get('expectancy')}R, "
                f"without EV {candle_off.get('expectancy')}R"
            )
        reasons = train.get("reasons") or {}
        if reasons:
            top = sorted(reasons.items(), key=lambda kv: -int(kv[1]))[:3]
            observations.append("Study exits: " + ", ".join(f"{k} {v}" for k, v in top))
        adx = train.get("adx_strong") or {}
        if adx.get("n"):
            supports.append(f"History: ADX≥25 subset n={adx['n']}, EV {adx.get('expectancy')}R")

    from src.learning.chart import playbook_from_chart

    chart_s, chart_o, chart_observations = playbook_from_chart(
        getattr(rules, "chart_book", None) or {}, train
    )
    supports.extend(chart_s)
    objections.extend(chart_o)
    observations.extend(chart_observations)

    if pnls:
        wins = [p for p in pnls if p > 0]
        wr = round(100.0 * len(wins) / len(pnls), 1)
        avg = round(sum(pnls) / len(pnls), 3)
        line = f"Live last {len(pnls)} closes: WR {wr}%, avg {avg:+.2f}%"
        (supports if avg >= 0 else objections).append(line)
        observations.append(line)

    fake_target = int(patterns.get("fake_target") or 0)
    spread_chop = int(patterns.get("spread_chop") or 0)
    inverted = int(patterns.get("inverted_target") or 0)
    if fake_target:
        objections.append(f"Live: {fake_target} closes had a target reason but negative PnL")
        observations.append("Close-reason/fill classification anomalies were recorded")
    if inverted:
        objections.append(f"Live: {inverted} closes had inverted target geometry")
        observations.append("Historical level-geometry anomalies were recorded")
    if spread_chop:
        objections.append(f"Live: {spread_chop} losses were smaller than 1%")
        observations.append("Small-loss closes retained as spread/noise observations")

    last_chart = next((x for x in reversed(lessons) if str(x).lower().startswith("chart:")), None)
    if last_chart:
        (supports if _is_win_lesson(last_chart) or "worked on" in last_chart.lower() else objections).append(
            last_chart[:180]
        )
    last_win = next((x for x in reversed(lessons) if _is_win_lesson(x)), None)
    last_loss = next(
        (
            x
            for x in reversed(lessons)
            if _is_loss_lesson(x)
            and not _is_train_lesson(x)
            and not str(x).lower().startswith("chart:")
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
        objections.append(f"Live streak: {streak} consecutive losses (historical evidence only)")

    parts: list[str] = []
    if train.get("trades"):
        parts.append(
            f"365d: {train.get('trades')}t WR {train.get('win_rate')}% "
            f"EV {train.get('expectancy')}R"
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
        "observations": _dedupe(observations)[:10],
    }
