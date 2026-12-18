"""Resumable, immutable Alpaca SIP history for the isolated SPY research replay.

This module is an offline ingestion utility.  It never creates an AlpacaAdapter,
imports an order endpoint, connects to the application database, or persists
trading rules.  Raw response envelopes and normalized records contain no API keys.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import re
import time
from dataclasses import fields, is_dataclass
from datetime import UTC, date, datetime, timedelta
from datetime import time as wall_time
from decimal import Decimal
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from src.research.data import load_market_data
from src.research.models import (
    Bar,
    CorporateAction,
    Quote,
    TradingSession,
    UniverseRecord,
    canonical_record_bytes,
)

ET = ZoneInfo("America/New_York")
DATA_BASE = "https://data.alpaca.markets"
TRADING_BASE = "https://paper-api.alpaca.markets"
DEFAULT_START = date(2016, 12, 18)
DEFAULT_END = date(2026, 12, 18)  # exclusive: the current session is never sampled
CLOSE_PRIMARY_WINDOW = timedelta(seconds=10)
CLOSE_FALLBACK_WINDOW = timedelta(minutes=5)
_SAFE_KEY = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


def _iso(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2) + "\n").encode("utf-8")


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _atomic_write(path: Path, payload: bytes, *, immutable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not immutable or path.read_bytes() != payload:
            raise FileExistsError(f"refusing to overwrite changed research artifact: {path}")
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _request_digest(url: str, params: dict[str, Any]) -> str:
    canonical = json.dumps({"url": url, "params": params}, sort_keys=True, separators=(",", ":"))
    return _sha(canonical.encode("utf-8"))


class _RateLimiter:
    def __init__(self, requests_per_minute: int) -> None:
        if requests_per_minute < 1:
            raise ValueError("requests_per_minute must be positive")
        self._interval = 60.0 / requests_per_minute
        self._next_slot = 0.0
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        async with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self._interval
        delay = slot - now
        if delay > 0:
            await asyncio.sleep(delay)


class AlpacaHistoryClient:
    """Small retrying GET client with a conservative account-wide rate limit."""

    def __init__(
        self,
        api_key: str,
        secret_key: str,
        *,
        requests_per_minute: int = 190,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key or not secret_key:
            raise ValueError("Alpaca research credentials are required")
        self._client = httpx.AsyncClient(
            headers={"APCA-API-KEY-ID": api_key, "APCA-API-SECRET-KEY": secret_key},
            timeout=httpx.Timeout(45.0),
            transport=transport,
            follow_redirects=False,
        )
        self._limiter = _RateLimiter(requests_per_minute)

    async def close(self) -> None:
        await self._client.aclose()

    @staticmethod
    def _retry_delay(response: httpx.Response, attempt: int) -> float:
        retry_after = response.headers.get("retry-after")
        if retry_after:
            try:
                return max(0.0, float(retry_after))
            except ValueError:
                try:
                    target = parsedate_to_datetime(retry_after)
                    return max(0.0, (target - datetime.now(UTC)).total_seconds())
                except (TypeError, ValueError):
                    pass
        reset = response.headers.get("x-ratelimit-reset")
        if reset and response.status_code == 429:
            try:
                return max(0.0, float(reset) - time.time()) + 0.1
            except ValueError:
                pass
        return min(30.0, 0.5 * (2**attempt))

    async def get(self, url: str, params: dict[str, Any]) -> tuple[bytes, dict[str, str], str]:
        for attempt in range(6):
            await self._limiter.wait()
            response = await self._client.get(url, params=params)
            if response.status_code == 200:
                headers = {
                    key: value
                    for key, value in response.headers.items()
                    if key.lower().startswith("x-ratelimit-") or key.lower() == "content-type"
                }
                return response.content, headers, datetime.now(UTC).isoformat()
            if response.status_code != 429 and response.status_code < 500:
                raise RuntimeError(f"Alpaca research GET returned HTTP {response.status_code}: {url}")
            if attempt == 5:
                raise RuntimeError(f"Alpaca research GET failed after retries: HTTP {response.status_code}")
            await asyncio.sleep(self._retry_delay(response, attempt))
        raise AssertionError("unreachable")


class RawResponseStore:
    """One immutable, self-authenticating envelope per successful API request."""

    def __init__(self, root: Path, client: AlpacaHistoryClient) -> None:
        self.root = root
        self.client = client
        self.envelopes: dict[Path, dict[str, Any]] = {}

    @staticmethod
    def decode(envelope: dict[str, Any]) -> dict[str, Any]:
        body = base64.b64decode(envelope["response"]["body_base64"], validate=True)
        if _sha(body) != envelope["response"]["body_sha256"]:
            raise ValueError("raw Alpaca response checksum mismatch")
        payload = json.loads(body)
        if not isinstance(payload, (dict, list)):
            raise TypeError("raw Alpaca response must be a JSON object or list")
        return payload

    def _verify(self, path: Path, envelope: dict[str, Any], url: str, params: dict[str, Any]) -> None:
        if envelope.get("format") != "alpaca-raw-response-v1" or envelope.get("synthetic"):
            raise ValueError(f"invalid raw response envelope: {path}")
        request = envelope.get("request") or {}
        if request.get("url") != url or request.get("params") != params:
            raise ValueError(f"raw response request does not match its filename: {path}")
        if _request_digest(url, params) != request.get("request_sha256"):
            raise ValueError(f"raw response request checksum mismatch: {path}")
        self.decode(envelope)

    async def get(self, key: str, url: str, params: dict[str, Any]) -> dict[str, Any]:
        if not all(_SAFE_KEY.fullmatch(part) for part in key.split("/")):
            raise ValueError(f"unsafe raw response key: {key}")
        digest = _request_digest(url, params)
        path = self.root / f"{key}-{digest[:16]}.json"
        if path.exists():
            envelope = json.loads(path.read_text(encoding="utf-8"))
            self._verify(path, envelope, url, params)
            self.envelopes[path] = envelope
            return self.decode(envelope)

        body, headers, retrieved_at = await self.client.get(url, params)
        payload = json.loads(body)
        if not isinstance(payload, (dict, list)):
            raise TypeError("Alpaca response was not a JSON object or list")
        envelope = {
            "format": "alpaca-raw-response-v1",
            "synthetic": False,
            "request": {
                "method": "GET",
                "url": url,
                "params": params,
                "request_sha256": digest,
            },
            "retrieved_at": retrieved_at,
            "response": {
                "http_status": 200,
                "headers": headers,
                "body_sha256": _sha(body),
                "body_base64": base64.b64encode(body).decode("ascii"),
            },
        }
        _atomic_write(path, _json_bytes(envelope), immutable=True)
        self.envelopes[path] = envelope
        return payload


def _datetime(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("Alpaca timestamp must be timezone-aware")
    return parsed


def _decimal(value: Any) -> Decimal:
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError("non-finite Alpaca decimal")
    return result


def _session(raw: dict[str, Any]) -> TradingSession:
    day = date.fromisoformat(raw["date"])
    open_at = datetime.combine(day, wall_time.fromisoformat(raw["open"]), tzinfo=ET)
    close_at = datetime.combine(day, wall_time.fromisoformat(raw["close"]), tzinfo=ET)
    # Alpaca's calendar has no publication timestamp.  This explicit visibility
    # convention is recorded in the manifest; it is not claimed as vendor lineage.
    known_at = open_at - timedelta(days=365)
    return TradingSession("SPY", day, open_at, close_at, known_at)


def _bar(raw: dict[str, Any], timeframe: str, sessions: dict[date, TradingSession]) -> Bar | None:
    start = _datetime(raw["t"])
    session = sessions.get(start.astimezone(ET).date())
    if session is None:
        if timeframe == "30m":
            return None
        raise ValueError(f"bar has no regular-session calendar: {raw['t']}")
    if timeframe == "1d":
        start, end = session.open_at, session.close_at
    else:
        end = start + timedelta(minutes=30)
        if start < session.open_at or end > session.close_at:
            return None
    return Bar(
        symbol="SPY",
        start=start,
        end=end,
        open=_decimal(raw["o"]),
        high=_decimal(raw["h"]),
        low=_decimal(raw["l"]),
        close=_decimal(raw["c"]),
        volume=_decimal(raw["v"]),
        timeframe=timeframe,
    )


def _usable_quote(raw: dict[str, Any], session: TradingSession) -> Quote | None:
    try:
        quote = Quote(
            symbol="SPY",
            timestamp=_datetime(raw["t"]),
            bid=_decimal(raw["bp"]),
            ask=_decimal(raw["ap"]),
            bid_size=_decimal(raw["bs"]),
            ask_size=_decimal(raw["as"]),
        )
    except (KeyError, TypeError, ValueError):
        return None
    if quote.bid_size <= 0 or quote.ask_size <= 0:
        return None
    if not session.open_at <= quote.timestamp <= session.close_at:
        return None
    return quote


def _valid_quotes(payload: dict[str, Any], session: TradingSession) -> list[Quote]:
    raw = payload.get("quotes") or []
    return [quote for item in raw if (quote := _usable_quote(item, session)) is not None]


def _close_quotes(
    payload: dict[str, Any], session: TradingSession, window: timedelta
) -> list[Quote]:
    return [
        quote
        for quote in _valid_quotes(payload, session)
        if session.close_at - window <= quote.timestamp <= session.close_at
    ]


def _positive_entry_session(
    session: TradingSession,
    sessions: list[TradingSession],
    daily: dict[date, Bar],
    first_half: dict[date, Bar],
) -> bool:
    if session.close_at - session.open_at != timedelta(hours=6, minutes=30):
        return False
    index = next((i for i, item in enumerate(sessions) if item.session_date == session.session_date), -1)
    if index <= 0:
        return False
    previous = daily.get(sessions[index - 1].session_date)
    current = first_half.get(session.session_date)
    return previous is not None and current is not None and current.close > previous.close


def _quote_request(session: TradingSession, kind: str) -> tuple[str, str, dict[str, Any]]:
    if kind == "entry":
        start = datetime.combine(session.session_date, wall_time(15, 30, 1), tzinfo=ET)
        end = datetime.combine(session.session_date, wall_time(15, 31), tzinfo=ET)
        sort = "asc"
    elif kind in {"close", "close_fallback"}:
        window = CLOSE_PRIMARY_WINDOW if kind == "close" else CLOSE_FALLBACK_WINDOW
        start = session.close_at - window
        end = session.close_at
        sort = "desc"
    else:
        raise ValueError(f"unknown quote kind: {kind}")
    params = {
        "start": _iso(start),
        "end": _iso(end),
        "limit": 100,
        "feed": "sip",
        "sort": sort,
    }
    key = f"quotes/{session.session_date.isoformat()}-{kind}"
    return key, f"{DATA_BASE}/v2/stocks/SPY/quotes", params


async def _paged_bars(
    store: RawResponseStore,
    timeframe: str,
    start: date,
    end: date,
) -> list[dict[str, Any]]:
    output = []
    token = None
    page = 0
    while True:
        params: dict[str, Any] = {
            "timeframe": timeframe,
            "start": f"{start.isoformat()}T00:00:00Z",
            "end": f"{end.isoformat()}T00:00:00Z",
            "limit": 10000,
            "adjustment": "raw",
            "feed": "sip",
            "sort": "asc",
        }
        if token:
            params["page_token"] = token
        payload = await store.get(
            f"bars/{timeframe.lower()}-{page:04d}", f"{DATA_BASE}/v2/stocks/SPY/bars", params
        )
        rows = payload.get("bars") or []
        output.extend(rows)
        token = payload.get("next_page_token")
        if not token:
            return output
        if not rows:
            raise ValueError("Alpaca returned a page token without bars")
        page += 1


async def _corporate_actions(store: RawResponseStore, start: date, end: date) -> dict[str, Any]:
    combined: dict[str, Any] = {}
    token = None
    page = 0
    while True:
        params: dict[str, Any] = {
            "symbols": "SPY",
            "types": "cash_dividend,forward_split,reverse_split",
            "start": start.isoformat(),
            "end": (end - timedelta(days=1)).isoformat(),
            "limit": 1000,
            "sort": "asc",
            "data_quality": "complete",
        }
        if token:
            params["page_token"] = token
        payload = await store.get(
            f"corporate-actions/{page:04d}", f"{DATA_BASE}/v1/corporate-actions", params
        )
        actions = payload.get("corporate_actions") or {}
        for kind, rows in actions.items():
            combined.setdefault(kind, []).extend(rows or [])
        token = payload.get("next_page_token")
        if not token:
            return combined
        page += 1


def _actions(raw: dict[str, Any], sessions: dict[date, TradingSession]) -> list[CorporateAction]:
    output = []
    for kind, rows in raw.items():
        for item in rows:
            ex_date = date.fromisoformat(item["ex_date"])
            session = sessions.get(ex_date)
            if session is None:
                # Actions outside the exact research interval are intentionally unused.
                continue
            if kind == "cash_dividends":
                action_kind, value = "CASH_DIVIDEND", _decimal(item["rate"])
            elif kind in {"forward_splits", "reverse_splits"}:
                action_kind = "SPLIT"
                value = _decimal(item["new_factor"]) / _decimal(item["old_factor"])
            else:
                raise ValueError(f"unsupported SPY corporate action collection: {kind}")
            # Corporate actions are accounting events, never entry features.  The
            # ex-date open convention avoids crediting this intraday strategy with
            # dividends merely because it holds shares later on the payable date.
            output.append(
                CorporateAction(
                    symbol="SPY",
                    kind=action_kind,
                    effective_at=session.open_at,
                    known_at=session.open_at,
                    value=value,
                )
            )
    return sorted(output, key=lambda item: (item.effective_at, item.kind))


def _record_payload(records: list[Any] | tuple[Any, ...]) -> list[Any]:
    if not all(is_dataclass(item) for item in records):
        raise TypeError("research records must be dataclasses")
    # Round-tripping the canonical representation also rejects unsupported values.
    result = json.loads(canonical_record_bytes(list(records)))
    expected = {field.name for item in records[:1] for field in fields(item)}
    if result and set(result[0]) != expected:
        raise ValueError("normalized record fields are inconsistent")
    return result


def _finalize(
    output: Path,
    store: RawResponseStore,
    calendar_raw: list[dict[str, Any]],
    daily_raw: list[dict[str, Any]],
    half_raw: list[dict[str, Any]],
    actions_raw: dict[str, Any],
    quote_payloads: dict[tuple[date, str], dict[str, Any]],
    start: date,
    end: date,
) -> Path:
    sessions_list = sorted(
        (_session(item) for item in calendar_raw if start <= date.fromisoformat(item["date"]) < end),
        key=lambda item: item.session_date,
    )
    sessions = {item.session_date: item for item in sessions_list}
    if not sessions_list:
        raise ValueError("no regular sessions in requested interval")
    daily_bars = [bar for item in daily_raw if (bar := _bar(item, "1d", sessions)) is not None]
    half_bars = [bar for item in half_raw if (bar := _bar(item, "30m", sessions)) is not None]
    daily = {item.start.astimezone(ET).date(): item for item in daily_bars}
    first_half = {
        item.start.astimezone(ET).date(): item
        for item in half_bars
        if item.start.astimezone(ET).time() == wall_time(9, 30)
    }
    missing_daily = sorted(set(sessions) - set(daily))
    missing_first = sorted(set(sessions) - set(first_half))
    if missing_daily or missing_first:
        raise ValueError(
            f"incomplete SPY bars: missing daily={missing_daily[:5]}, first-half={missing_first[:5]}"
        )

    quotes: list[Quote] = []
    close_fallback_sessions = []
    missing_close_sessions = []
    for (day, kind), payload in sorted(quote_payloads.items()):
        if kind == "close_fallback":
            continue
        session = sessions[day]
        if kind == "entry":
            not_before = datetime.combine(day, wall_time(15, 30, 1), tzinfo=ET)
            valid = [
                quote
                for quote in _valid_quotes(payload, session)
                if not_before <= quote.timestamp < not_before + timedelta(minutes=1)
            ]
        else:
            valid = _close_quotes(payload, session, CLOSE_PRIMARY_WINDOW)
            if not valid and (day, "close_fallback") in quote_payloads:
                valid = _close_quotes(
                    quote_payloads[(day, "close_fallback")], session, CLOSE_FALLBACK_WINDOW
                )
                if valid:
                    close_fallback_sessions.append(day.isoformat())
        if not valid:
            if kind == "close" and (day, "entry") not in quote_payloads:
                # A flat strategy does not require this mark. Preserve the gap and
                # let any replay with an actual position/benchmark mark fail loudly.
                missing_close_sessions.append(day.isoformat())
                continue
            raise ValueError(f"no usable {kind} SIP quote for SPY {day}")
        selected = valid[0] if kind == "entry" else max(valid, key=lambda item: item.timestamp)
        quotes.append(selected)

    universe = [
        UniverseRecord(
            symbol="SPY",
            effective_from=datetime.combine(start, wall_time(), tzinfo=UTC),
            known_at=datetime.combine(start, wall_time(), tzinfo=UTC),
            active=True,
        )
    ]
    records = {
        "quotes": sorted(quotes, key=lambda item: (item.timestamp, item.symbol)),
        "bars": sorted(daily_bars + half_bars, key=lambda item: (item.end, item.start, item.timeframe)),
        "sessions": sessions_list,
        "corporate_actions": _actions(actions_raw, sessions),
        "universe": universe,
    }
    created_at = max(item["retrieved_at"] for item in store.envelopes.values())
    raw_entries = []
    for path, envelope in sorted(store.envelopes.items(), key=lambda item: str(item[0])):
        raw_entries.append(
            {
                "path": str(path.relative_to(output)),
                "sha256": _sha(path.read_bytes()),
                "response_body_sha256": envelope["response"]["body_sha256"],
                "request": envelope["request"],
                "retrieved_at": envelope["retrieved_at"],
            }
        )
    raw_index = {"format": "alpaca-raw-index-v1", "requests": raw_entries}
    raw_index_bytes = _json_bytes(raw_index)
    _atomic_write(output / "raw-index.json", raw_index_bytes, immutable=True)

    files = {}
    for kind, items in records.items():
        relative = Path("records") / f"{kind}.json"
        payload = _json_bytes(_record_payload(items))
        _atomic_write(output / relative, payload, immutable=True)
        files[kind] = {
            "path": str(relative),
            "format": "json",
            "sha256": _sha(payload),
            "record_count": len(items),
        }
    dataset_id = f"alpaca-spy-{start:%Y%m%d}-{end:%Y%m%d}-sip-v1"
    manifest = {
        "format": "alpaca-spy-research-manifest-v1",
        "dataset_id": dataset_id,
        "created_at": created_at,
        "synthetic": False,
        "symbol": "SPY",
        "interval": {"start": start.isoformat(), "end_exclusive": end.isoformat()},
        "source": {
            "provider": "Alpaca",
            "bar_and_quote_feed": "SIP",
            "bar_adjustment": "raw",
            "bar_endpoints": ["/v2/stocks/SPY/bars"],
            "quote_endpoint": "/v2/stocks/SPY/quotes",
            "calendar_endpoint": "/v2/calendar",
            "corporate_actions_endpoint": "/v1/corporate-actions",
        },
        "selection": {
            "universe": "fixed single-asset SPY; no historical index constituents or delisting universe",
            "entry_quotes": "first usable quote in the one-minute window after 15:30:01 ET, only for positive-signal full sessions",
            "close_quotes": "last usable quote in the final ten seconds; a five-minute lookback is used only when the primary window is empty",
            "close_fallback_sessions": close_fallback_sessions,
            "missing_close_sessions": missing_close_sessions,
            "missing_close_policy": "allowed only without a positive entry signal; required position exits/marks remain invalid_data",
            "early_close_sessions": "no 15:30 entry signal; close quotes retained for accounting and benchmark",
        },
        "visibility_conventions": {
            "calendar_known_at": "365 days before regular open; Alpaca supplies no publication timestamp",
            "corporate_action_known_at": "ex-date regular open; accounting only, never a model feature",
            "universe_known_at": "fixed research universe declared at dataset start",
        },
        "limitations": [
            "Checksums prove local integrity, not vendor completeness or correctness.",
            "Alpaca corporate-action creation times are not guaranteed; historical actions are accounting conventions.",
            "Only positive-signal full sessions need late-entry quotes; this dataset is not a general quote archive.",
            "Quote timestamps are normalized to Python microsecond precision; raw nanosecond strings remain preserved.",
            "The dataset and any study using it are research-only and do not establish live execution parity.",
        ],
        "raw_archive": {
            "path": "raw-index.json",
            "sha256": _sha(raw_index_bytes),
            "request_count": len(raw_entries),
        },
        "files": files,
    }
    manifest_path = output / "manifest.json"
    _atomic_write(manifest_path, _json_bytes(manifest), immutable=True)
    # Re-read every normalized file and canonical record checksum before reporting success.
    loaded = load_market_data(manifest_path)
    print(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "dataset_id": loaded.manifest.dataset_id,
                "sessions": len(loaded.sessions),
                "bars": len(loaded.bars),
                "quotes": len(loaded.quotes),
                "corporate_actions": len(loaded.corporate_actions),
                "close_fallback_sessions": len(close_fallback_sessions),
                "missing_close_sessions": len(missing_close_sessions),
                "raw_requests": len(raw_entries),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return manifest_path


async def download_dataset(
    output: Path,
    start: date,
    end: date,
    client: AlpacaHistoryClient,
    *,
    concurrency: int = 8,
) -> Path:
    if end <= start:
        raise ValueError("dataset end must follow start")
    if end > date.today():
        raise ValueError("the exclusive dataset end cannot be in the future")
    output.mkdir(parents=True, exist_ok=True)
    store = RawResponseStore(output / "raw", client)
    calendar_payload = await store.get(
        "calendar", f"{TRADING_BASE}/v2/calendar", {"start": start.isoformat(), "end": (end - timedelta(days=1)).isoformat()}
    )
    if not isinstance(calendar_payload, list):
        raise TypeError("Alpaca calendar response was not a list")
    daily_raw = await _paged_bars(store, "1Day", start, end)
    half_raw = await _paged_bars(store, "30Min", start, end)
    actions_raw = await _corporate_actions(store, start, end)

    sessions_list = sorted(
        (_session(item) for item in calendar_payload if start <= date.fromisoformat(item["date"]) < end),
        key=lambda item: item.session_date,
    )
    sessions = {item.session_date: item for item in sessions_list}
    daily_bars = [bar for item in daily_raw if (bar := _bar(item, "1d", sessions)) is not None]
    half_bars = [bar for item in half_raw if (bar := _bar(item, "30m", sessions)) is not None]
    daily = {item.start.astimezone(ET).date(): item for item in daily_bars}
    first_half = {
        item.start.astimezone(ET).date(): item
        for item in half_bars
        if item.start.astimezone(ET).time() == wall_time(9, 30)
    }
    tasks: list[tuple[date, str, str, str, dict[str, Any]]] = []
    for session in sessions_list:
        tasks.append((session.session_date, "close", *_quote_request(session, "close")))
        if _positive_entry_session(session, sessions_list, daily, first_half):
            tasks.append((session.session_date, "entry", *_quote_request(session, "entry")))

    semaphore = asyncio.Semaphore(concurrency)
    completed = 0
    progress_lock = asyncio.Lock()

    async def fetch(task: tuple[date, str, str, str, dict[str, Any]]) -> tuple[tuple[date, str], dict[str, Any]]:
        nonlocal completed
        day, kind, key, url, params = task
        async with semaphore:
            payload = await store.get(key, url, params)
        async with progress_lock:
            completed += 1
            if completed % 100 == 0 or completed == len(tasks):
                print(f"quote_requests={completed}/{len(tasks)}", flush=True)
        return (day, kind), payload

    quote_payloads = dict(await asyncio.gather(*(fetch(task) for task in tasks)))

    fallback_tasks = []
    for session in sessions_list:
        primary = quote_payloads[(session.session_date, "close")]
        if not _close_quotes(primary, session, CLOSE_PRIMARY_WINDOW):
            fallback_tasks.append(
                (session.session_date, "close_fallback", *_quote_request(session, "close_fallback"))
            )

    async def fetch_fallback(
        task: tuple[date, str, str, str, dict[str, Any]]
    ) -> tuple[tuple[date, str], dict[str, Any]]:
        day, kind, key, url, params = task
        async with semaphore:
            payload = await store.get(key, url, params)
        return (day, kind), payload

    if fallback_tasks:
        print(f"close_fallback_requests={len(fallback_tasks)}", flush=True)
        quote_payloads.update(
            await asyncio.gather(*(fetch_fallback(task) for task in fallback_tasks))
        )
    return _finalize(
        output,
        store,
        calendar_payload,
        daily_raw,
        half_raw,
        actions_raw,
        quote_payloads,
        start,
        end,
    )


async def _main(args: argparse.Namespace) -> None:
    from src.config import settings

    output = args.output or Path(
        f".local/research/alpaca-spy-{args.start:%Y%m%d}-{args.end:%Y%m%d}-sip-v1"
    )
    client = AlpacaHistoryClient(
        settings.alpaca_api_key,
        settings.alpaca_secret_key,
        requests_per_minute=args.requests_per_minute,
    )
    try:
        await download_dataset(output, args.start, args.end, client, concurrency=args.concurrency)
    finally:
        await client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default=DEFAULT_START)
    parser.add_argument("--end", type=date.fromisoformat, default=DEFAULT_END, help="exclusive end date")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--requests-per-minute", type=int, default=190)
    args = parser.parse_args()
    if not 1 <= args.concurrency <= 32:
        parser.error("concurrency must be between 1 and 32")
    if not 1 <= args.requests_per_minute <= 200:
        parser.error("requests-per-minute must respect Alpaca's 200/minute limit")
    asyncio.run(_main(args))


if __name__ == "__main__":
    main()
