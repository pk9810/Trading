"""Build bounded, non-binding historical evidence for Kimi decisions."""

from __future__ import annotations

from src.learning.chart import chart_row_stats, chart_tags


def _bucket_key(score: float) -> str:
    for floor in (80, 75, 70, 65):
        if score >= floor:
            return str(floor)
    return "60"


def historical_evidence(rules, *, symbol: str, score: float, setup: dict) -> dict:
    train = getattr(rules, "train_report", None) or {}
    study = {
        key: train.get(key)
        for key in (
            "trained_at",
            "trades",
            "win_rate",
            "expectancy",
            "avg_pnl",
            "min_score",
            "require_candle",
        )
        if train.get(key) is not None
    }
    band = (train.get("score_buckets") or {}).get(_bucket_key(score)) or {}
    if band:
        study["current_score_band"] = {"band": _bucket_key(score), **band}

    pnls = [float(x) for x in (getattr(rules, "recent_pnls", None) or [])][-20:]
    wins = len([p for p in pnls if p > 0])
    lessons = [str(x)[:500] for x in (getattr(rules, "lessons", None) or []) if str(x).strip()]
    symbol_lessons = [x for x in lessons if symbol.upper() in x.upper()][-3:]

    chart = []
    book = getattr(rules, "chart_book", None) or {}
    for tag in chart_tags(setup.get("context") or {}):
        stats = chart_row_stats(book.get(tag) or {})
        if stats["n"]:
            chart.append({"tag": tag, **stats})

    study.update(
        {
            "validation": "in_sample_only",
            "costs": "not_modeled",
            "direction": "long_only",
            "entry_score": 60,
            "limitations": (
                "Score floor and candle comparisons are selected and reported on the same simulated trades. "
                "No chronological holdout, spread, fees, slippage, quoted liquidity, or gap-aware exits. "
                "This is not walk-forward validation or proof of profitability."
            ),
        }
    )
    return {
        "authority": "Historical observations only; not rules, vetoes, score floors, or sizing instructions.",
        "in_sample_gross_study": study,
        "recent_live_history": {
            "trades": len(pnls),
            "win_rate_pct": round(wins / len(pnls) * 100, 2) if pnls else None,
            "average_pnl_pct": round(sum(pnls) / len(pnls), 3) if pnls else None,
            "consecutive_losses": int(getattr(rules, "consecutive_losses", 0) or 0),
            "close_anomaly_counts": dict(getattr(rules, "patterns", None) or {}),
        },
        "recent_journal_observations": lessons[-6:],
        "symbol_journal_observations": symbol_lessons,
        "matching_chart_history": chart[:6],
    }
