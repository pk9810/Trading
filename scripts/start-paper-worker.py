"""Start one worker only after verifying paper settings and no active consumer."""
import asyncio
import os
import sys

import redis.asyncio as redis

from src.config import settings


async def check():
    if not settings.is_paper or not settings.alpaca_paper:
        raise SystemExit("Refusing startup: require paper mode and Alpaca paper")
    client = redis.from_url(settings.redis_url, decode_responses=True)
    try:
        clients = await client.client_list()
        if any(c.get("cmd") == "xreadgroup" for c in clients):
            raise SystemExit("An existing stream worker is active. Stop it before restarting.")
    finally:
        await client.aclose()


asyncio.run(check())
os.execv(sys.executable, [sys.executable, "-m", "src.main"])
