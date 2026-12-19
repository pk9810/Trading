import json
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime, timedelta

import pytest

from src.agents.analysts.quant import QuantAnalyst
from src.agents.analysts.technical import TechnicalAnalyst
from src.markets import data_plane
from src.markets.data_plane import (
    MarketDataValidationError,
    TapeSnapshot,
    bars_checksum,
    build_market_data_bundle,
    load_market_data_bundle,
)
from src.markets.errors import MarketDataUnavailable
from src.models.schemas import Bar
from src.scoring.engine import ScoringEngine
from src.scoring.tape import read_tape

NOW = datetime(2026, 12, 19, 15, 0, tzinfo=UTC)
TRACE = "data-plane-trace"
SYMBOL = "TEST"


def make_bars(count: int = 120, *, now: datetime = NOW) -> list[Bar]:
    latest = now - timedelta(hours=1)
    return [
        Bar(
            timestamp=latest - timedelta(hours=count - index - 1),
            open=100 + index * 0.25,
            high=101 + index * 0.25,
            low=99 + index * 0.25,
            close=100.5 + index * 0.25,
            volume=1_000_000 + index * 100,
        )
        for index in range(count)
    ]


def make_bundle(bars: list[Bar] | None = None, *, now: datetime = NOW):
    return build_market_data_bundle(
        bars if bars is not None else make_bars(),
        trace_id=TRACE,
        symbol=SYMBOL,
        timeframe="1H",
        feed="iex",
        adjustment="split",
        requested_limit=120,
        now=now,
    ).with_analysis_tape()


def load(payload, **overrides):
    arguments = {
        "trace_id": TRACE,
        "symbol": SYMBOL,
        "timeframe": "1H",
        "feed": "iex",
        "adjustment": "split",
        "now": NOW,
    }
    arguments.update(overrides)
    return load_market_data_bundle(payload, **arguments)


def test_bundle_json_round_trip_binds_identity_raw_bars_and_newest_100_tape():
    raw = make_bars()
    bundle = make_bundle(raw)
    payload = bundle.to_payload()

    # The event representation is JSON-safe raw OHLCV, not Bar objects or a cache key.
    encoded = json.dumps(payload, allow_nan=False)
    assert len(payload["bars"]) == 120
    raw_fields = {"timestamp", "open", "high", "low", "close", "volume"}
    assert all(set(bar) == raw_fields for bar in payload["bars"])
    assert payload["key"] == {
        "trace_id": TRACE,
        "symbol": SYMBOL,
        "timeframe": "1H",
        "feed": "iex",
        "adjustment": "split",
        "latest_completed_bar": raw[-1].timestamp.isoformat(),
        "checksum": bars_checksum(raw),
        "requested_limit": 120,
    }
    assert payload["tape"]["version"] == 1
    assert payload["tape"]["window_size"] == 100
    assert payload["tape"]["window_checksum"] == bars_checksum(raw[-100:])

    restored = load(json.loads(encoded))
    assert restored.bars == raw
    assert restored.newest_bars() == raw[-100:]
    assert restored.tape is not None
    assert restored.tape.metrics == read_tape(raw[-100:])
    assert restored.tape.metrics != read_tape(raw)


def test_bundle_is_immutable_and_defensively_copies_mutable_legacy_bars():
    raw = make_bars()
    bundle = make_bundle(raw)
    original_checksum = bundle.key.checksum

    raw[0].close = 1
    consumer_bars = bundle.bars
    consumer_bars[0].close = 2
    consumer_bars.reverse()
    analysis_bars = bundle.newest_bars()
    analysis_bars[-1].close = 3

    assert bundle.key.checksum == original_checksum
    assert bundle.to_payload()["key"]["checksum"] == original_checksum
    assert bundle.bars[0].close != 1
    assert bundle.bars[0].close != 2
    assert bundle.newest_bars()[-1].close != 3
    with pytest.raises(FrozenInstanceError):
        bundle.key.symbol = "OTHER"
    with pytest.raises(TypeError):
        bundle.tape.metrics["last"] = 0


@pytest.mark.parametrize("field,value", [
    ("trace_id", "another-trace"),
    ("symbol", "OTHER"),
    ("timeframe", "4H"),
])
def test_bundle_rejects_unrelated_identity(field, value):
    payload = make_bundle().to_payload()
    payload["key"][field] = value
    with pytest.raises(MarketDataValidationError, match=field):
        load(payload)


def test_bundle_rejects_wrong_version_source_window_and_source_metadata():
    payload = make_bundle().to_payload()
    payload["version"] = 2
    with pytest.raises(MarketDataValidationError, match="version"):
        load(payload)

    payload = make_bundle().to_payload()
    with pytest.raises(MarketDataValidationError, match="requested with limit 120"):
        load(payload, requested_limit=100)
    with pytest.raises(MarketDataValidationError, match="feed"):
        load(payload, feed="sip")
    with pytest.raises(MarketDataValidationError, match="adjustment"):
        load(payload, adjustment="raw")


def test_bundle_rejects_raw_tampering_malformed_ohlc_and_non_chronological_bars():
    payload = make_bundle().to_payload()
    payload["bars"][10]["volume"] += 1
    with pytest.raises(MarketDataValidationError, match="checksum"):
        load(payload)

    payload = make_bundle().to_payload()
    payload["bars"][10]["high"] = payload["bars"][10]["low"] - 1
    with pytest.raises(MarketDataValidationError, match="OHLCV|chronological"):
        load(payload)

    payload = make_bundle().to_payload()
    payload["bars"][10], payload["bars"][11] = payload["bars"][11], payload["bars"][10]
    with pytest.raises(MarketDataValidationError, match="chronological"):
        load(payload)

    payload = make_bundle().to_payload()
    payload["bars"][0]["timestamp"] = payload["bars"][0]["timestamp"].replace("+00:00", "")
    with pytest.raises(MarketDataValidationError, match="timezone"):
        load(payload)


def test_bundle_rejects_stale_incomplete_and_missing_data_independently_at_load():
    payload = make_bundle().to_payload()
    with pytest.raises(MarketDataUnavailable, match="Stale 1H"):
        load(payload, now=NOW + timedelta(hours=3))
    with pytest.raises(MarketDataValidationError, match="Missing or malformed"):
        load(None)

    active = Bar(
        timestamp=NOW,
        open=200,
        high=201,
        low=199,
        close=200.5,
        volume=1_000_000,
    )
    payload = make_bundle().to_payload()
    payload["bars"].append({
        "timestamp": active.timestamp.isoformat(),
        "open": active.open,
        "high": active.high,
        "low": active.low,
        "close": active.close,
        "volume": active.volume,
    })
    bars = [Bar.model_validate(raw) for raw in payload["bars"]]
    payload["key"]["checksum"] = bars_checksum(bars)
    payload["key"]["latest_completed_bar"] = active.timestamp.isoformat()
    payload["tape"] = None
    with pytest.raises(MarketDataValidationError, match="incomplete"):
        load(payload)


def test_bundle_rejects_tape_from_another_window_or_with_invalid_metrics():
    payload = make_bundle().to_payload()
    payload["tape"]["window_checksum"] = "sha256:" + "0" * 64
    with pytest.raises(MarketDataValidationError, match="window_checksum"):
        load(payload)

    payload = make_bundle().to_payload()
    payload["tape"]["metrics"]["last"] += 1
    with pytest.raises(MarketDataValidationError, match="last price"):
        load(payload)

    payload = make_bundle().to_payload()
    payload["tape"]["metrics"]["rsi"] += 1
    with pytest.raises(MarketDataValidationError, match="checksum"):
        load(payload)

    payload = make_bundle().to_payload()
    del payload["tape"]["metrics"]["rsi"]
    with pytest.raises(MarketDataValidationError, match="missing fields"):
        load(payload)

    payload = make_bundle().to_payload()
    payload["tape"]["metrics"]["rsi"] = float("nan")
    with pytest.raises(MarketDataValidationError, match="non-finite|JSON-safe"):
        load(payload)


def test_shared_tape_has_exact_scoring_and_analyst_parity_with_legacy_calls():
    raw = make_bars()
    analysis = raw[-100:]
    bundle = make_bundle(raw)
    tape = bundle.tape.metrics
    setup = {
        "direction": "LONG",
        "scores": {"trend": 20, "momentum": 18},
        "levels": {"entry": 130, "stop": 125, "target": 140},
    }

    assert ScoringEngine().score(SYMBOL, analysis, sector="Technology", tape=tape).model_dump() == (
        ScoringEngine().score(SYMBOL, analysis, sector="Technology").model_dump()
    )
    assert TechnicalAnalyst().analyze(SYMBOL, analysis, setup, tape=tape).model_dump() == (
        TechnicalAnalyst().analyze(SYMBOL, analysis, setup).model_dump()
    )
    assert QuantAnalyst().analyze(SYMBOL, analysis, setup, tape=tape).model_dump() == (
        QuantAnalyst().analyze(SYMBOL, analysis, setup).model_dump()
    )


def test_tape_is_computed_once_and_shared_without_recalculation_on_json_load(monkeypatch):
    calls = []
    original = data_plane.read_tape

    def counted(bars):
        calls.append(len(bars))
        return original(bars)

    monkeypatch.setattr(data_plane, "read_tape", counted)
    bundle = make_bundle()
    restored = load(json.loads(json.dumps(bundle.to_payload())))
    tape = restored.tape.metrics
    bars = restored.newest_bars()
    setup = {"direction": "LONG", "levels": {"entry": 130, "stop": 125, "target": 140}}

    ScoringEngine().score(SYMBOL, bars, tape=tape)
    TechnicalAnalyst().analyze(SYMBOL, bars, setup, tape=tape)
    QuantAnalyst().analyze(SYMBOL, bars, setup, tape=tape)

    assert calls == [100]
    assert tape["bars"] == 100


def test_incomplete_adapter_bar_is_filtered_before_identity_and_analysis_window():
    raw = make_bars(120)
    raw.append(Bar(
        timestamp=NOW,
        open=300,
        high=301,
        low=299,
        close=300,
        volume=1_000_000,
    ))
    bundle = build_market_data_bundle(
        raw,
        trace_id=TRACE,
        symbol=SYMBOL,
        requested_limit=120,
        now=NOW,
    ).with_analysis_tape()

    assert len(bundle.bars) == 120
    assert bundle.bars[-1].timestamp == NOW - timedelta(hours=1)
    assert bundle.tape.window_size == 100
    assert bundle.tape == TapeSnapshot.compute(bundle.newest_bars())
