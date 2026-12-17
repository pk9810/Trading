from src.agents.analysts.common import report
from src.models.schemas import AnalystReport


class BullAnalyst:
    """Argues the long/go case from the other desks."""

    role = "bull"

    def analyze(self, symbol: str, reports: list[AnalystReport], setup: dict) -> AnalystReport:
        bullish = [r for r in reports if r.stance == "bullish"]
        neutral = [r for r in reports if r.stance == "neutral"]
        points = []
        for r in bullish:
            points.append(f"{r.role} bullish ({r.confidence:.0%}): {r.summary}")
            points.extend(r.points[:2])
        if not points:
            points = ["Limited confirmation — bull case is the raw setup score only"]
            for r in reports:
                if r.summary:
                    points.append(f"{r.role} {r.stance}: {r.summary}")
        score = setup.get("scores") or {}
        levels = setup.get("levels") or {}
        total = sum(v for v in score.values() if isinstance(v, (int, float))) if isinstance(score, dict) else 0
        if isinstance(score, dict) and score:
            parts = ", ".join(f"{k} {v:.0f}" for k, v in score.items() if isinstance(v, (int, float)))
            points.append(f"Factor scores: {parts} (sum {total:.0f})")
        entry, stop, target = levels.get("entry"), levels.get("stop"), levels.get("target")
        if entry and stop and target:
            points.append(f"Defined risk: ${float(entry):.2f} → stop ${float(stop):.2f} / target ${float(target):.2f}")
        if neutral:
            points.append(f"Neutral desks ({', '.join(r.role for r in neutral)}) are not blocking, just uncommitted")
        n = len(bullish)
        stance = "bullish" if n >= 2 else "neutral"
        summary = (
            f"Bull desk on {symbol}: {n}/4 specialist desks support. "
            f"Composite {total:.0f}. Lead: {points[0]}"
        )
        return report(self.role, stance, min(0.9, 0.4 + 0.15 * n), summary, points)
