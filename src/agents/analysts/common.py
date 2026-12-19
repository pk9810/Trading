from collections.abc import Mapping
from typing import Any

from src.models.schemas import AnalystReport, Bar
from src.scoring.tape import read_tape

BULLISH_WORDS = (
    "beat", "beats", "surge", "upgrade", "record", "growth", "buy", "profit",
    "rally", "strong", "outperform", "raised", "guidance", "bullish", "expand",
)
BEARISH_WORDS = (
    "miss", "misses", "cut", "downgrade", "lawsuit", "fraud", "decline", "warning",
    "layoff", "weak", "underperform", "lowered", "bearish", "probe", "delay",
)


def stance_from_score(score: float) -> str:
    if score >= 0.15:
        return "bullish"
    if score <= -0.15:
        return "bearish"
    return "neutral"


def headline_sentiment(texts: list[str]) -> float:
    if not texts:
        return 0.0
    score = 0
    n = 0
    for text in texts:
        lower = text.lower()
        n += 1
        score += sum(1 for w in BULLISH_WORDS if w in lower)
        score -= sum(1 for w in BEARISH_WORDS if w in lower)
    return max(-1.0, min(1.0, score / max(n, 1)))


def bar_metrics(
    bars: list[Bar], tape: Mapping[str, Any] | None = None
) -> Mapping[str, Any]:
    """Return legacy tape or a precomputed snapshot for the identical window."""
    return read_tape(bars) if tape is None else tape


def report(role: str, stance: str, confidence: float, summary: str, points: list[str], headlines: list[str] | None = None) -> AnalystReport:
    seen: set[str] = set()
    cleaned: list[str] = []
    for p in points:
        text = " ".join(str(p).split())
        if not text or text in seen:
            continue
        seen.add(text)
        cleaned.append(text)
        if len(cleaned) >= 16:
            break
    return AnalystReport(
        role=role,
        stance=stance,
        confidence=round(max(0.0, min(1.0, confidence)), 2),
        summary=summary,
        points=cleaned,
        headlines=headlines or [],
    )
