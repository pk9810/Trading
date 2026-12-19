"""Immutable, freshness-validated market data shared across pipeline events.

The event representation contains JSON-safe *raw* bars only.  The derived tape is
versioned and bound to the exact newest-100 analysis window, so consumers do not
need to recalculate it and cannot accidentally calculate it from all 120 bars.
There is deliberately no process-local cache of active market data in this module.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Any

from src.markets.freshness import require_recent_bars
from src.models.schemas import Bar
from src.scoring.tape import read_tape

MARKET_DATA_PAYLOAD_KEY = "market_data"
MARKET_DATA_VERSION = 1
TAPE_VERSION = 1
ANALYSIS_BAR_LIMIT = 100
BACKTEST_BAR_LIMIT = 120

_JSON_SCALAR = str | int | float | bool | None


class MarketDataValidationError(ValueError):
    """A shared bundle is malformed, unrelated, or fails its integrity checks."""


def _iso(timestamp: datetime) -> str:
    return timestamp.isoformat()


def _raw_bar(bar: Bar) -> dict[str, _JSON_SCALAR]:
    # datetime.isoformat is stable across Bar -> JSON -> Bar and avoids Pydantic's
    # alternate UTC "Z" representation changing the checksum on a round trip.
    return {
        "timestamp": _iso(bar.timestamp),
        "open": bar.open,
        "high": bar.high,
        "low": bar.low,
        "close": bar.close,
        "volume": bar.volume,
    }


def bars_checksum(bars: Sequence[Bar]) -> str:
    """Checksum raw OHLCV and timestamps without rounding or normalization."""
    canonical = json.dumps(
        [_raw_bar(bar) for bar in bars],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(canonical).hexdigest()}"


def _copy_validate_bars(bars: Sequence[Bar]) -> tuple[Bar, ...]:
    copied: list[Bar] = []
    previous: datetime | None = None
    for value in bars:
        try:
            bar = (
                value.model_copy(deep=True)
                if isinstance(value, Bar)
                else Bar.model_validate(value)
            )
        except Exception as exc:  # pydantic exposes several validation error shapes
            raise MarketDataValidationError(f"Invalid raw bar: {exc}") from exc
        values = (bar.open, bar.high, bar.low, bar.close, bar.volume)
        if (
            not all(math.isfinite(float(number)) for number in values)
            or min(bar.open, bar.high, bar.low, bar.close) <= 0
            or bar.volume < 0
            or bar.high < max(bar.open, bar.close)
            or bar.low > min(bar.open, bar.close)
            or bar.high < bar.low
        ):
            raise MarketDataValidationError("Malformed raw OHLCV values")
        timestamp = bar.timestamp
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise MarketDataValidationError("Raw bar timestamp must include a timezone")
        if previous is not None and timestamp <= previous:
            raise MarketDataValidationError("Raw bars must be strictly chronological")
        copied.append(bar)
        previous = timestamp
    return tuple(copied)


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze_json(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item) for item in value)
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise MarketDataValidationError("Tape contains a non-finite number")
        return value
    raise MarketDataValidationError(f"Tape value is not JSON-safe: {type(value).__name__}")


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def _tape_checksum(metrics: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        _thaw_json(metrics),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(canonical).hexdigest()}"


# Fields consumed by ScoringEngine, TechnicalAnalyst, or QuantAnalyst.  Requiring
# these prevents a truncated derived snapshot from causing a partially evaluated
# report.  Additional read_tape fields remain forward-compatible within v1.
_REQUIRED_TAPE_FIELDS = frozenset(
    {
        "adx",
        "adx_ready",
        "ann_vol",
        "atr",
        "atr_pct",
        "bar_vol",
        "bars",
        "bb_lower",
        "bb_squeeze",
        "bb_upper",
        "bb_width",
        "candle",
        "candle_bias",
        "candle_note",
        "chasing",
        "chopping",
        "cmf",
        "di_bear",
        "di_bull",
        "dist_ma20_pct",
        "donchian_pos",
        "ema21",
        "ema9",
        "er",
        "ext_ma_atr",
        "ext_vwap_atr",
        "fib_50",
        "fib_value",
        "fib_zone",
        "hi20",
        "last",
        "lo20",
        "ma20",
        "ma50",
        "macd",
        "macd_rising",
        "mfi",
        "minus_di",
        "obv_change",
        "pct_b",
        "pct_from_high",
        "pct_from_low",
        "plus_di",
        "pullback_long",
        "pullback_short",
        "rel_vol",
        "roc",
        "rsi",
        "rsi_div",
        "stoch_d",
        "stoch_k",
        "structure",
        "swing_high",
        "swing_low",
        "vol_rising",
        "vwap",
    }
)


@dataclass(frozen=True, slots=True)
class TapeSnapshot:
    """Immutable derived tape bound to one exact raw-bar window."""

    window_checksum: str
    window_size: int
    first_bar: datetime
    latest_completed_bar: datetime
    metrics: Mapping[str, Any]
    checksum: str
    version: int = TAPE_VERSION

    @classmethod
    def compute(cls, bars: Sequence[Bar]) -> TapeSnapshot:
        window = _copy_validate_bars(bars)
        if not window:
            raise MarketDataValidationError("Cannot compute tape for an empty bar window")
        metrics = _freeze_json(read_tape(list(window)))
        _validate_tape_metrics(metrics, window)
        return cls(
            window_checksum=bars_checksum(window),
            window_size=len(window),
            first_bar=window[0].timestamp,
            latest_completed_bar=window[-1].timestamp,
            metrics=metrics,
            checksum=_tape_checksum(metrics),
        )

    @classmethod
    def from_payload(
        cls, payload: Any, window: Sequence[Bar]
    ) -> TapeSnapshot:
        if not isinstance(payload, dict) or set(payload) != {
            "version",
            "window_checksum",
            "window_size",
            "first_bar",
            "latest_completed_bar",
            "metrics",
            "checksum",
        }:
            raise MarketDataValidationError("Malformed tape snapshot")
        if payload["version"] != TAPE_VERSION or isinstance(payload["version"], bool):
            raise MarketDataValidationError("Unsupported tape snapshot version")
        if not isinstance(payload["metrics"], dict):
            raise MarketDataValidationError("Tape metrics must be an object")
        try:
            first_bar = datetime.fromisoformat(str(payload["first_bar"]))
            latest = datetime.fromisoformat(str(payload["latest_completed_bar"]))
        except (TypeError, ValueError) as exc:
            raise MarketDataValidationError("Invalid tape window timestamps") from exc
        metrics = _freeze_json(payload["metrics"])
        _validate_tape_metrics(metrics, window)
        snapshot = cls(
            window_checksum=str(payload["window_checksum"]),
            window_size=payload["window_size"],
            first_bar=first_bar,
            latest_completed_bar=latest,
            metrics=metrics,
            checksum=str(payload["checksum"]),
            version=payload["version"],
        )
        if snapshot.checksum != _tape_checksum(metrics):
            raise MarketDataValidationError("Tape metrics checksum mismatch")
        expected = cls.compute_identity(window)
        for field in (
            "window_checksum",
            "window_size",
            "first_bar",
            "latest_completed_bar",
        ):
            if getattr(snapshot, field) != getattr(expected, field):
                raise MarketDataValidationError(f"Tape {field} does not match its raw bars")
        return snapshot

    @classmethod
    def compute_identity(cls, bars: Sequence[Bar]) -> TapeSnapshot:
        """Return only the identity fields; metrics are intentionally empty."""
        window = tuple(bars)
        if not window:
            raise MarketDataValidationError("Tape window cannot be empty")
        return cls(
            window_checksum=bars_checksum(window),
            window_size=len(window),
            first_bar=window[0].timestamp,
            latest_completed_bar=window[-1].timestamp,
            metrics=MappingProxyType({}),
            checksum="",
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "window_checksum": self.window_checksum,
            "window_size": self.window_size,
            "first_bar": _iso(self.first_bar),
            "latest_completed_bar": _iso(self.latest_completed_bar),
            "metrics": _thaw_json(self.metrics),
            "checksum": self.checksum,
        }


def _validate_tape_metrics(metrics: Mapping[str, Any], window: Sequence[Bar]) -> None:
    missing = _REQUIRED_TAPE_FIELDS.difference(metrics)
    if missing:
        raise MarketDataValidationError(f"Tape is missing fields: {sorted(missing)}")
    # Round-trip validation rejects non-JSON values and NaN/Infinity recursively.
    try:
        json.dumps(_thaw_json(metrics), allow_nan=False, sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise MarketDataValidationError("Tape metrics are not JSON-safe") from exc
    size = metrics.get("bars")
    if isinstance(size, bool) or not isinstance(size, int) or size != len(window):
        raise MarketDataValidationError("Tape bar count does not match its raw window")
    last = metrics.get("last")
    if isinstance(last, bool) or not isinstance(last, (int, float)):
        raise MarketDataValidationError("Tape last price is invalid")
    if not math.isfinite(float(last)) or float(last) != window[-1].close:
        raise MarketDataValidationError("Tape last price does not match its raw window")


@dataclass(frozen=True, slots=True)
class MarketDataKey:
    trace_id: str
    symbol: str
    timeframe: str
    feed: str | None
    adjustment: str | None
    latest_completed_bar: datetime
    checksum: str
    requested_limit: int

    def to_payload(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "feed": self.feed,
            "adjustment": self.adjustment,
            "latest_completed_bar": _iso(self.latest_completed_bar),
            "checksum": self.checksum,
            "requested_limit": self.requested_limit,
        }


@dataclass(frozen=True, slots=True)
class MarketDataBundle:
    """A per-trace immutable bar window with a JSON-safe event codec.

    Bars are defensively copied on ingress and egress.  Even though the legacy
    ``Bar`` schema is mutable, mutating a consumer's list cannot mutate this bundle
    or invalidate the tape shared with another consumer.
    """

    key: MarketDataKey
    _bars: tuple[Bar, ...]
    tape: TapeSnapshot | None = None
    version: int = MARKET_DATA_VERSION

    @property
    def bars(self) -> list[Bar]:
        return [bar.model_copy(deep=True) for bar in self._bars]

    def newest_bars(self, limit: int = ANALYSIS_BAR_LIMIT) -> list[Bar]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("Bar window limit must be a positive integer")
        return [bar.model_copy(deep=True) for bar in self._bars[-limit:]]

    def with_analysis_tape(self) -> MarketDataBundle:
        snapshot = TapeSnapshot.compute(self._bars[-ANALYSIS_BAR_LIMIT:])
        return MarketDataBundle(key=self.key, _bars=self._bars, tape=snapshot, version=self.version)

    def to_payload(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "key": self.key.to_payload(),
            "bars": [_raw_bar(bar) for bar in self._bars],
            "tape": self.tape.to_payload() if self.tape is not None else None,
        }


def build_market_data_bundle(
    bars: Sequence[Bar],
    *,
    trace_id: str,
    symbol: str,
    timeframe: str = "1H",
    feed: str | None = None,
    adjustment: str | None = None,
    requested_limit: int = BACKTEST_BAR_LIMIT,
    now: datetime | None = None,
) -> MarketDataBundle:
    """Freshness-filter and validate an adapter response, then freeze its identity."""
    if not isinstance(trace_id, str) or not trace_id:
        raise MarketDataValidationError("Bundle trace_id is required")
    if not isinstance(symbol, str) or not symbol:
        raise MarketDataValidationError("Bundle symbol is required")
    if not isinstance(timeframe, str) or not timeframe:
        raise MarketDataValidationError("Bundle timeframe is required")
    if (
        isinstance(requested_limit, bool)
        or not isinstance(requested_limit, int)
        or requested_limit <= 0
    ):
        raise MarketDataValidationError("Bundle requested_limit must be positive")
    for name, value in (("feed", feed), ("adjustment", adjustment)):
        if value is not None and not isinstance(value, str):
            raise MarketDataValidationError(f"Bundle {name} must be a string or null")

    # This is the producer's independent freshness gate.  Incomplete bars are
    # excluded exactly as they were at the legacy call sites.
    completed = require_recent_bars(list(bars), timeframe=timeframe, now=now)
    raw = _copy_validate_bars(completed)
    if not raw:
        raise MarketDataValidationError("Bundle contains no completed bars")
    key = MarketDataKey(
        trace_id=trace_id,
        symbol=symbol,
        timeframe=timeframe,
        feed=feed,
        adjustment=adjustment,
        latest_completed_bar=raw[-1].timestamp,
        checksum=bars_checksum(raw),
        requested_limit=requested_limit,
    )
    return MarketDataBundle(key=key, _bars=raw)


def load_market_data_bundle(
    payload: Any,
    *,
    trace_id: str,
    symbol: str,
    timeframe: str = "1H",
    feed: str | None = None,
    adjustment: str | None = None,
    requested_limit: int | None = None,
    now: datetime | None = None,
) -> MarketDataBundle:
    """Independently validate an event bundle and its freshness before use."""
    if not isinstance(payload, dict) or set(payload) != {"version", "key", "bars", "tape"}:
        raise MarketDataValidationError("Missing or malformed market data bundle")
    version = payload["version"]
    if isinstance(version, bool) or version != MARKET_DATA_VERSION:
        raise MarketDataValidationError("Unsupported market data bundle version")
    key_data = payload["key"]
    if not isinstance(key_data, dict) or set(key_data) != {
        "trace_id",
        "symbol",
        "timeframe",
        "feed",
        "adjustment",
        "latest_completed_bar",
        "checksum",
        "requested_limit",
    }:
        raise MarketDataValidationError("Malformed market data key")
    raw_payload = payload["bars"]
    if not isinstance(raw_payload, list) or not raw_payload:
        raise MarketDataValidationError("Market data bundle has no raw bars")

    expected_identity = {
        "trace_id": trace_id,
        "symbol": symbol,
        "timeframe": timeframe,
    }
    for field, expected in expected_identity.items():
        if key_data[field] != expected:
            raise MarketDataValidationError(f"Market data {field} does not match this event")
    # Null means the adapter does not expose this metadata.  When it does, bind
    # the bundle to that exact source rather than silently crossing feeds.
    for field, expected in (("feed", feed), ("adjustment", adjustment)):
        if expected is not None and key_data[field] != expected:
            raise MarketDataValidationError(f"Market data {field} does not match the adapter")
    key_limit = key_data["requested_limit"]
    if isinstance(key_limit, bool) or not isinstance(key_limit, int) or key_limit <= 0:
        raise MarketDataValidationError("Invalid market data requested_limit")
    if requested_limit is not None and key_limit != requested_limit:
        raise MarketDataValidationError(
            f"Market data window was requested with limit {key_limit}, not {requested_limit}"
        )

    raw = _copy_validate_bars(raw_payload)
    # Every consumer calls the production freshness function independently.  A
    # serialized bundle must contain only completed bars, not an active bar that
    # happened to be present in an adapter response.
    completed = require_recent_bars(list(raw), timeframe=timeframe, now=now)
    if len(completed) != len(raw) or any(
        left.timestamp != right.timestamp for left, right in zip(completed, raw, strict=True)
    ):
        raise MarketDataValidationError("Market data bundle contains an incomplete bar")
    checksum = bars_checksum(raw)
    if key_data["checksum"] != checksum:
        raise MarketDataValidationError("Market data raw-bar checksum mismatch")
    if _iso(raw[-1].timestamp) != key_data["latest_completed_bar"]:
        raise MarketDataValidationError("Market data latest completed bar does not match raw bars")
    try:
        latest = datetime.fromisoformat(str(key_data["latest_completed_bar"]))
        feed_value = key_data["feed"]
        adjustment_value = key_data["adjustment"]
        if feed_value is not None and not isinstance(feed_value, str):
            raise TypeError("feed")
        if adjustment_value is not None and not isinstance(adjustment_value, str):
            raise TypeError("adjustment")
    except (TypeError, ValueError) as exc:
        raise MarketDataValidationError("Malformed market data source metadata") from exc

    key = MarketDataKey(
        trace_id=trace_id,
        symbol=symbol,
        timeframe=timeframe,
        feed=feed_value,
        adjustment=adjustment_value,
        latest_completed_bar=latest,
        checksum=checksum,
        requested_limit=key_limit,
    )
    analysis_window = raw[-ANALYSIS_BAR_LIMIT:]
    tape_payload = payload["tape"]
    tape = (
        TapeSnapshot.from_payload(tape_payload, analysis_window)
        if tape_payload is not None
        else None
    )
    return MarketDataBundle(key=key, _bars=raw, tape=tape, version=version)


def adapter_bar_metadata(adapter: Any) -> tuple[str | None, str | None]:
    """Read optional provider metadata without requiring an adapter API change."""
    feed = getattr(adapter, "bar_feed", None)
    if feed is None:
        feed = getattr(adapter, "feed", None)
    adjustment = getattr(adapter, "bar_adjustment", None)
    if adjustment is None:
        adjustment = getattr(adapter, "adjustment", None)
    adapter_type = type(adapter)
    if (
        adapter_type.__name__ == "AlpacaAdapter"
        and adapter_type.__module__ == "src.markets.alpaca.adapter"
    ):
        # AlpacaAdapter._fetch_bars currently fixes these request parameters but
        # does not expose them as attributes.  Bind the known source explicitly;
        # custom providers remain null unless they publish their own metadata.
        feed = feed or "iex"
        adjustment = adjustment or "split"
    return (
        feed if isinstance(feed, str) else None,
        adjustment if isinstance(adjustment, str) else None,
    )
