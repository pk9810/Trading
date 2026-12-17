from src.agents.analysts.common import headline_sentiment, report, stance_from_score
from src.models.schemas import AnalystReport


class NewsAnalyst:
    """Fetches headlines and scores tape sentiment."""

    role = "news"

    async def fetch(self, adapter, symbol: str) -> list[dict]:
        getter = getattr(adapter, "get_news", None)
        if not getter:
            return []
        return await getter(symbol)

    def analyze(self, symbol: str, articles: list[dict]) -> AnalystReport:
        if not articles:
            return report(
                self.role,
                "neutral",
                0.35,
                f"No recent news found for {symbol}.",
                [
                    "Empty news tape — no catalyst confirmation",
                    "Trade would be technical/quant only; event risk is unknown",
                ],
            )
        texts = [f"{a.get('headline','')} {a.get('summary','')}" for a in articles]
        sent = headline_sentiment(texts)
        headlines = [a["headline"] for a in articles[:6] if a.get("headline")]
        stance = stance_from_score(sent)
        points = [
            f"Sentiment {sent:+.2f} across {len(articles)} stories ({stance})",
        ]
        sources = sorted({a.get("source") for a in articles if a.get("source")})
        if sources:
            points.append(f"Sources: {', '.join(sources[:4])}")
        for a in articles[:4]:
            headline = a.get("headline") or ""
            if not headline:
                continue
            src = a.get("source") or "wire"
            when = (a.get("created_at") or "")[:16].replace("T", " ")
            stamp = f" ({when})" if when else ""
            snippet = (a.get("summary") or "").strip()
            line = f"{src}{stamp}: {headline}"
            if snippet:
                line += f" — {snippet[:140]}"
            points.append(line)
        if abs(sent) < 0.15:
            points.append("Tape is mixed/neutral — do not treat headlines as a catalyst")
        summary = (
            f"{symbol} news tape is {stance} ({sent:+.2f}) across {len(articles)} stories. "
            f"Lead: {headlines[0]}"
            if headlines
            else f"{symbol} news sentiment {stance}."
        )
        return report(self.role, stance, min(0.85, 0.45 + abs(sent)), summary, points, headlines)
