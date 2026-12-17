"""Start one worker only after verifying paper settings and no active consumer."""
import asyncio
import os

import redis.asyncio as redis

from src.config import settings


async def check():
    if not settings.is_paper or not settings.alpaca_paper or settings.enable_crypto:
        raise SystemExit("Refusing startup: require paper mode, Alpaca paper, and crypto disabled")
    client = redis.from_url(settings.redis_url, decode_responses=True)
    try:
        clients = await client.client_list()
        if any(c.get("cmd") == "xreadgroup" for c in clients):
            raise SystemExit("An existing stream worker is active. Stop it before restarting.")
    finally:
        await client.aclose()


asyncio.run(check())
os.execv("scripts/local-python", ["scripts/local-python", "-m", "src.main"])
