from src.agents.analysts.common import report
from src.models.schemas import AnalystReport


class BearAnalyst:
    """Argues the short/no-go case from the other desks."""

    role = "bear"

    def analyze(self, symbol: str, reports: list[AnalystReport], setup: dict) -> AnalystReport:
        bearish = [r for r in reports if r.stance == "bearish"]
        bullish = [r for r in reports if r.stance == "bullish"]
        points = []
        for r in bearish:
            points.append(f"{r.role} bearish ({r.confidence:.0%}): {r.summary}")
            points.extend(r.points[:2])
        if not bearish:
            points.append("No specialist desk is outright bearish — dissent is process risk, not tape")
        points.append("Single-name event risk: a headline can gap through the stop")
        levels = setup.get("levels") or {}
        entry = float(levels.get("entry") or 0)
        stop = float(levels.get("stop") or 0)
        if entry and stop:
            stop_pct = abs(entry - stop) / entry * 100
            points.append(f"Hard stop is only {stop_pct:.1f}% away — size for a full stop-out, not a hope")
        if len(bullish) >= 3:
            points.append("Crowd is one-sided; fade risk if the first push fails")
        n = len(bearish)
        stance = "bearish" if n >= 2 else "neutral"
        summary = (
            f"Bear desk on {symbol}: {n} dissenting desks vs {len(bullish)} bulls. "
            f"Primary objection: {points[0]}"
        )
        return report(self.role, stance, min(0.9, 0.4 + 0.15 * max(n, 1)), summary, points)
