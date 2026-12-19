"""Loop-local bounded admission for external model calls."""

import asyncio
import weakref
from contextlib import asynccontextmanager

from src.config import settings

_limiters: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, tuple[int, asyncio.Semaphore]
] = weakref.WeakKeyDictionary()


def _configured_limit() -> int:
    # getattr keeps isolated tests and older embeddings source-compatible while
    # the production default remains explicitly configured in Settings.
    return max(1, min(12, int(getattr(settings, "llm_max_concurrent_calls", 2))))


@asynccontextmanager
async def llm_provider_slot():
    """Bound in-flight model work without sharing primitives across test loops."""
    loop = asyncio.get_running_loop()
    limit = _configured_limit()
    entry = _limiters.get(loop)
    if entry is None or entry[0] != limit:
        entry = (limit, asyncio.Semaphore(limit))
        _limiters[loop] = entry
    async with entry[1]:
        yield
