"""Exercise actual local inference and saved ML without starting a trading worker."""
import asyncio
import json
import time
from pathlib import Path

from src.agents.analysts.news import NewsAnalyst
from src.llm.local_news import analyze_news


async def main():
    # Fictional fixture: no claim about current company news.
    articles = [{"headline": "Example Corp raises annual revenue guidance",
                 "summary": "Example Corp raised its annual revenue forecast following stronger sales.",
                 "source": "synthetic smoke-test fixture", "created_at": "2026-11-11T10:00:00Z"}]
    fallback = NewsAnalyst().analyze("EXAMPLE", articles)
    started = time.monotonic()
    result = await analyze_news("EXAMPLE", articles, fallback)
    if result is fallback:
        raise RuntimeError("Local model failed: fallback was used")
    output = {"model": "qwen3:4b", "elapsed_seconds": round(time.monotonic()-started, 2),
              "fixture_only": True, "result": result.model_dump()}
    Path("work/qwen-smoke.json").write_text(json.dumps(output, indent=2))
    print(json.dumps(output, indent=2))


asyncio.run(main())
