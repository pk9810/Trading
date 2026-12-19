"""Isolated, read-only ResearchAgent scan benchmark.

Only synthetic market data, an in-memory recording bus, and a fresh in-memory
SQLite database are used. No real registry, Redis connection, broker/model HTTP,
or execution path is constructed. Runtime provider latency is not simulated.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import platform
import random
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

try:
    import resource
except ImportError:  # pragma: no cover - Unix is used for the benchmark runs.
    resource = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CREDENTIAL_ENV_VARS = (
    "ALPACA_API_KEY",
    "ALPACA_SECRET_KEY",
    "CALLOSUM_API_KEY",
    "MOONSHOT_API_KEY",
    "ANTHROPIC_API_KEY",
)
SAFE_MEMORY_DATABASE_URLS = {
    "sqlite+aiosqlite:///:memory:",
    "sqlite:///:memory:",
}
BLOCKED_ENV = {
    "CALLOSUM_BASE_URL": "http://127.0.0.1:1",
    "MOONSHOT_BASE_URL": "http://127.0.0.1:1",
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:1",
    "ALPACA_BASE_URL": "http://127.0.0.1:1",
    "ALPACA_DATA_URL": "http://127.0.0.1:1",
    "ALPACA_STREAM_URL": "ws://127.0.0.1:1",
    "REDIS_URL": "redis://127.0.0.1:1/15",
}
FLAG_RATIO = 0.057
SECTORS = ("Technology", "Healthcare", "Financial", "Energy", "Consumer", "Industrial")


def configure_safe_environment() -> None:
    """Reject credentials and force process-local configuration to dead endpoints."""
    nonempty = [name for name in CREDENTIAL_ENV_VARS if os.environ.get(name)]
    if nonempty:
        names = ", ".join(nonempty)
        raise RuntimeError(f"Refusing isolated benchmark with nonempty credentials: {names}")

    # Empty values also override credentials that might otherwise come from .env.
    for name in CREDENTIAL_ENV_VARS:
        os.environ[name] = ""
    for name, value in BLOCKED_ENV.items():
        os.environ[name] = value
    if os.environ.get("DATABASE_URL") not in SAFE_MEMORY_DATABASE_URLS:
        os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///:memory:"
    os.environ["TRADING_MODE"] = "paper"
    os.environ["ALPACA_PAPER"] = "true"
    os.environ["ORDER_SUBMISSION_ENABLED"] = "false"
    os.environ["ALPACA_STREAM_ENABLED"] = "false"


def max_rss_bytes() -> int | None:
    """Return process-high-water RSS in bytes on supported Unix platforms."""
    try:
        if resource is None:
            return None
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except (AttributeError, OSError, ValueError):
        return None
    # macOS reports bytes; Linux and the other supported Unix targets report KiB.
    return int(usage if sys.platform == "darwin" else usage * 1024)


def synthetic_mover_count(symbol_count: int) -> int:
    if symbol_count < 1:
        raise ValueError("symbol_count must be positive")
    return max(1, int(symbol_count * FLAG_RATIO + 0.5))


def make_snapshots(symbol_count: int, seed: int) -> list[tuple[str, dict, SimpleNamespace]]:
    """Build deterministic liquid snapshots with evenly distributed mover names."""
    if symbol_count < 1:
        raise ValueError("symbol_count must be positive")
    mover_count = synthetic_mover_count(symbol_count)
    mover_indexes = {index * symbol_count // mover_count for index in range(mover_count)}
    rng = random.Random(seed)
    timestamp = datetime.now(UTC).isoformat()
    snapshots = []

    for index in range(symbol_count):
        symbol = f"SYN{index:05d}"
        price = round(10.0 + (index % 200) * 0.37 + rng.random() * 0.05, 4)
        mover = index in mover_indexes
        momentum = 4.0 + (index % 4) * 0.25 if mover else 0.35 + (index % 5) * 0.1
        previous_close = price / (1.0 + momentum / 100.0)
        volume = 1_000_000 + (index % 50) * 25_000
        previous_volume = int(volume / (1.8 if mover else 1.1))
        bid = round(price * 0.9995, 4)
        ask = round(price * 1.0005, 4)
        snapshot = {
            "dailyBar": {
                "c": price,
                "v": volume,
                "h": price * 1.01,
                "l": price * 0.99,
                "o": previous_close,
            },
            "prevDailyBar": {"c": previous_close, "v": previous_volume},
            "latestTrade": {"p": price, "t": timestamp},
            "latestQuote": {"bp": bid, "ap": ask, "t": timestamp},
            "minuteBar": {"c": price, "v": 10_000 + index % 500, "t": timestamp},
        }
        metadata = SimpleNamespace(sector=SECTORS[index % len(SECTORS)])
        snapshots.append((symbol, snapshot, metadata))

    return snapshots


class RecordingBus:
    """The only publication target available to the benchmark."""

    def __init__(self) -> None:
        self.events = []

    async def publish(self, event, *, stream_key="trade_events") -> str:
        self.events.append((stream_key, event))
        return f"memory-{len(self.events)}"


class FakeRegistry:
    """A registry that cannot construct or return a real market adapter."""

    def __init__(self, adapter) -> None:
        self._adapter = adapter

    def all(self):
        return [self._adapter]


def _runtime():
    """Import application modules only after the environment has been made safe."""
    configure_safe_environment()
    from sqlalchemy import func, select
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
    from sqlalchemy.pool import StaticPool

    from src.agents import research as research_module
    from src.agents.research import ResearchAgent
    from src.config import settings
    from src.markets.alpaca.adapter import AlpacaAdapter
    from src.markets.alpaca.sessions import MarketSession
    from src.models.db import AgentMemo, ScanResult

    # Defend against a previously imported settings object in embedded/test runs.
    settings.callosum_api_key = ""
    settings.alpaca_api_key = ""
    settings.alpaca_secret_key = ""
    settings.trading_mode = "paper"
    settings.alpaca_paper = True
    settings.order_submission_enabled = False
    settings.alpaca_stream_enabled = False

    return SimpleNamespace(
        AgentMemo=AgentMemo,
        AlpacaAdapter=AlpacaAdapter,
        AsyncSession=AsyncSession,
        MarketSession=MarketSession,
        ResearchAgent=ResearchAgent,
        ScanResult=ScanResult,
        async_sessionmaker=async_sessionmaker,
        create_async_engine=create_async_engine,
        func=func,
        research_module=research_module,
        select=select,
        StaticPool=StaticPool,
    )


def _fake_adapter(runtime, snapshots):
    class FakeAlpacaAdapter(runtime.AlpacaAdapter):
        """Bypass AlpacaAdapter.__init__; expose only the three scan inputs."""

        def __init__(self) -> None:
            self.scan_calls = 0
            self._snapshots = snapshots

        async def trading_session(self):
            return runtime.MarketSession.REGULAR

        async def scan_market_batch(self, trading_session=None):
            self.scan_calls += 1
            if trading_session is not runtime.MarketSession.REGULAR:
                raise AssertionError("benchmark requires a regular synthetic session")
            parsed = []
            for symbol, snapshot, metadata in self._snapshots:
                item = self._parse_snapshot(symbol, snapshot, metadata)
                if item is not None:
                    parsed.append(item)
            return parsed

        def analysis_request_budget(self):
            return 200

    return FakeAlpacaAdapter()


async def run_iteration(symbol_count: int, seed: int = 20261219) -> dict:
    """Run one cold scan against fresh synthetic, bus, agent, and SQLite state."""
    runtime = _runtime()
    snapshots = make_snapshots(symbol_count, seed)
    adapter = _fake_adapter(runtime, snapshots)
    bus = RecordingBus()
    agent = runtime.ResearchAgent(FakeRegistry(adapter), bus)

    engine = runtime.create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        poolclass=runtime.StaticPool,
    )
    session_factory = runtime.async_sessionmaker(
        engine,
        class_=runtime.AsyncSession,
        expire_on_commit=False,
    )
    original_session_factory = runtime.research_module.async_session
    try:
        async with engine.begin() as connection:
            await connection.run_sync(runtime.ScanResult.__table__.create)
            await connection.run_sync(runtime.AgentMemo.__table__.create)
        runtime.research_module.async_session = session_factory

        started = perf_counter()
        # ResearchAgent's structlog output belongs on stderr, not in the JSON stream.
        with contextlib.redirect_stdout(sys.stderr):
            candidate_count = await agent.run_scan()
        elapsed = perf_counter() - started

        async with session_factory() as session:
            persisted = await session.scalar(
                runtime.select(runtime.func.count(runtime.ScanResult.id))
            )
            flagged = await session.scalar(
                runtime.select(runtime.func.count(runtime.ScanResult.id)).where(
                    runtime.ScanResult.status == "flagged"
                )
            )
            memos = await session.scalar(
                runtime.select(runtime.func.count(runtime.AgentMemo.id))
            )
    finally:
        runtime.research_module.async_session = original_session_factory
        await engine.dispose()

    parsed = agent._cycle_scanned
    published = len(bus.events)
    if adapter.scan_calls != 1:
        raise RuntimeError(f"expected one fake scan call, got {adapter.scan_calls}")
    if parsed != persisted:
        raise RuntimeError(f"parsed/persisted mismatch: {parsed} != {persisted}")
    if not (candidate_count == published == memos):
        raise RuntimeError(
            "candidate/publication/memo mismatch: "
            f"{candidate_count}/{published}/{memos}"
        )
    if any(event.event_type.value != "candidate_found" for _stream, event in bus.events):
        raise RuntimeError("benchmark published an unexpected event type")

    return {
        "symbol_count": symbol_count,
        "elapsed_seconds": round(elapsed, 6),
        "symbols_per_second": round(symbol_count / elapsed, 3),
        "parsed": parsed,
        "persisted": persisted,
        "flagged": flagged,
        "synthetic_movers": agent._cycle_raw_movers,
        "candidate_count": candidate_count,
        "published_event_count": published,
        "persisted_agent_memos": memos,
        "database_state": "fresh_in_memory_sqlite",
    }


async def run_benchmark(
    symbol_counts: list[int],
    repeat: int,
    warmup: int,
    seed: int,
) -> dict:
    configure_safe_environment()
    warmups = []
    iterations = []
    for symbol_count in symbol_counts:
        for _ in range(warmup):
            warmups.append(await run_iteration(symbol_count, seed))
        for _ in range(repeat):
            iterations.append(await run_iteration(symbol_count, seed))

    total_elapsed = sum(item["elapsed_seconds"] for item in iterations)
    total_symbols = sum(item["symbol_count"] for item in iterations)
    return {
        "benchmark": "isolated_readonly_research_scan",
        "configuration": {
            "symbol_counts": symbol_counts,
            "repeat": repeat,
            "warmup": warmup,
            "seed": seed,
            "synthetic_mover_ratio": FLAG_RATIO,
            "database": "fresh in-memory SQLite per iteration",
            "market_data": "deterministic synthetic snapshots; no provider I/O",
            "publication": "in-memory RecordingBus; no EventBus or Redis",
        },
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.system(),
            "sqlite": sqlite3.sqlite_version,
        },
        "warmups": warmups,
        "iterations": iterations,
        "summary": {
            "measured_iterations": len(iterations),
            "total_symbols": total_symbols,
            "total_elapsed_seconds": round(total_elapsed, 6),
            "aggregate_symbols_per_second": round(total_symbols / total_elapsed, 3),
        },
        "max_rss_bytes": max_rss_bytes(),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--symbols",
        type=int,
        nargs="+",
        default=[500, 1000, 2000],
        help="symbol counts to benchmark (default: 500 1000 2000)",
    )
    parser.add_argument("--repeat", type=int, default=3, help="measured runs per size")
    parser.add_argument("--warmup", type=int, default=1, help="warmups per size")
    parser.add_argument("--seed", type=int, default=20261219)
    args = parser.parse_args(argv)
    if any(count < 1 for count in args.symbols):
        parser.error("--symbols values must be positive")
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    if args.warmup < 0:
        parser.error("--warmup cannot be negative")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        report = asyncio.run(
            run_benchmark(args.symbols, args.repeat, args.warmup, args.seed)
        )
    except RuntimeError as exc:
        print(f"benchmark refused: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
