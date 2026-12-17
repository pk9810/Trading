from src.agents.analysts.common import headline_sentiment, report, stance_from_score
from src.models.schemas import AnalystReport

FUND_BULL = ("earnings", "revenue", "guidance", "margin", "buyback", "dividend", "beat", "raised")
FUND_BEAR = ("impairment", "dilution", "debt", "restatement", "going concern", "downgrade", "cut", "miss")


class FundamentalAnalyst:
    """Infers fundamental tone from news language and sector context."""

    role = "fundamental"

    def analyze(self, symbol: str, articles: list[dict], sector: str | None) -> AnalystReport:
        texts = [f"{a.get('headline','')} {a.get('summary','')}" for a in articles]
        blob = " ".join(texts).lower()
        hits_up = [w for w in FUND_BULL if w in blob]
        hits_down = [w for w in FUND_BEAR if w in blob]
        sent = headline_sentiment(texts)
        if hits_up and not hits_down:
            stance = "bullish"
        elif hits_down and not hits_up:
            stance = "bearish"
        else:
            stance = stance_from_score(sent)

        points = []
        points.append(f"{len(articles)} news items scanned for fundamental language")
        if hits_up:
            points.append(f"Constructive terms in tape: {', '.join(hits_up)}")
        if hits_down:
            points.append(f"Risk terms in tape: {', '.join(hits_down)}")
        if hits_up and hits_down:
            points.append("Mixed fundamental language — catalyst is not clean")
        if sector:
            points.append(f"Sector: {sector} — correlate with peers before sizing up")
        if not articles:
            points.append("No filings/news — fundamentals unconfirmed; this is a tape trade only")
        elif not hits_up and not hits_down:
            points.append("No earnings/guidance/capital-structure keywords — no fundamental edge")
        if stance == "bearish":
            points.append("Fundamental desk leans against a long unless technicals are exceptional")
        elif stance == "bullish":
            points.append("Fundamental desk supports the long if price holds the stop")

        extra = []
        if hits_up:
            extra.append("pos=" + ",".join(hits_up[:3]))
        if hits_down:
            extra.append("risk=" + ",".join(hits_down[:3]))
        summary = (
            f"{symbol} fundamental read is {stance} from {len(articles)} items"
            + (f" in {sector}" if sector else "")
            + (f" ({'; '.join(extra)})" if extra else "")
            + "."
        )
        conf = 0.4 + 0.15 * bool(articles) + 0.1 * bool(hits_up or hits_down)
        return report(self.role, stance, conf, summary, points)
