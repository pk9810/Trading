from datetime import datetime, timedelta, timezone

from src.markets.alpaca.adapter import AlpacaAdapter
from src.models.schemas import SymbolMeta, MarketType


def _snap(price=50.0, vol=1_000_000, prev_vol=800_000, bid=49.98, ask=50.02) -> dict:
    return {
        "dailyBar": {"c": price, "v": vol, "h": price * 1.01, "l": price * 0.99, "o": price},
        "prevDailyBar": {"c": price * 0.99, "v": prev_vol},
        "latestTrade": {"p": price},
        "latestQuote": {"bp": bid, "ap": ask},
        "minuteBar": {"c": price},
    }


def test_thin_volume_is_dropped(monkeypatch):
    monkeypatch.setattr("src.markets.alpaca.adapter.settings.scan_min_daily_volume", 250_000)
    monkeypatch.setattr("src.markets.alpaca.adapter.settings.scan_min_dollar_volume", 0)
    monkeypatch.setattr("src.markets.alpaca.adapter.settings.scan_max_spread_pct", 5.0)
    adapter = AlpacaAdapter()
    meta = SymbolMeta(symbol="TY", market=MarketType.US_EQUITY, sector="Other")
    assert adapter._parse_snapshot("TY", _snap(vol=12_000, prev_vol=20_000), meta) is None


def test_wide_spread_is_dropped(monkeypatch):
    monkeypatch.setattr("src.markets.alpaca.adapter.settings.scan_min_daily_volume", 0)
    monkeypatch.setattr("src.markets.alpaca.adapter.settings.scan_min_dollar_volume", 0)
    monkeypatch.setattr("src.markets.alpaca.adapter.settings.scan_max_spread_pct", 0.5)
    adapter = AlpacaAdapter()
    meta = SymbolMeta(symbol="AVK", market=MarketType.US_EQUITY, sector="Other")
    assert adapter._parse_snapshot("AVK", _snap(price=12.8, bid=12.60, ask=12.90), meta) is None


def test_liquid_name_passes(monkeypatch):
    monkeypatch.setattr("src.markets.alpaca.adapter.settings.scan_min_daily_volume", 250_000)
    monkeypatch.setattr("src.markets.alpaca.adapter.settings.scan_min_dollar_volume", 2_000_000)
    monkeypatch.setattr("src.markets.alpaca.adapter.settings.scan_max_spread_pct", 0.5)
    adapter = AlpacaAdapter()
    meta = SymbolMeta(symbol="AAPL", market=MarketType.US_EQUITY, sector="Technology")
    parsed = adapter._parse_snapshot("AAPL", _snap(price=180, vol=20_000_000, prev_vol=18_000_000), meta)
    assert parsed is not None
    assert parsed["symbol"] == "AAPL"


def test_extended_snapshot_rejects_stale_quote(monkeypatch):
    monkeypatch.setattr("src.markets.alpaca.adapter.settings.scan_min_daily_volume", 0)
    monkeypatch.setattr("src.markets.alpaca.adapter.settings.scan_min_dollar_volume", 0)
    monkeypatch.setattr("src.markets.alpaca.adapter.settings.scan_max_spread_pct", 5.0)
    adapter = AlpacaAdapter()
    meta = SymbolMeta(symbol="AAPL", market=MarketType.US_EQUITY, sector="Technology")
    snap = _snap()
    snap["latestQuote"]["t"] = (
        datetime.now(timezone.utc) - timedelta(minutes=30)
    ).isoformat()

    assert adapter._parse_snapshot("AAPL", snap, meta, require_fresh_quote=True) is None


def test_extended_snapshot_uses_midpoint_and_ignores_session_reset_volume_drop(monkeypatch):
    monkeypatch.setattr("src.markets.alpaca.adapter.settings.scan_min_daily_volume", 250_000)
    monkeypatch.setattr("src.markets.alpaca.adapter.settings.scan_min_dollar_volume", 0)
    monkeypatch.setattr("src.markets.alpaca.adapter.settings.scan_max_spread_pct", 5.0)
    adapter = AlpacaAdapter()
    meta = SymbolMeta(symbol="AAPL", market=MarketType.US_EQUITY, sector="Technology")
    snap = _snap(price=70, vol=1_000, prev_vol=1_000_000, bid=50, ask=52)
    snap["latestQuote"]["t"] = datetime.now(timezone.utc).isoformat()

    parsed = adapter._parse_snapshot("AAPL", snap, meta, require_fresh_quote=True)

    assert parsed is not None
    assert parsed["price"] == 51
    assert parsed["volume_change_pct"] == 0


def test_snapshot_marks_only_explicitly_stale_minute_activity(monkeypatch):
    monkeypatch.setattr("src.markets.alpaca.adapter.settings.scan_min_daily_volume", 0)
    monkeypatch.setattr("src.markets.alpaca.adapter.settings.scan_min_dollar_volume", 0)
    monkeypatch.setattr("src.markets.alpaca.adapter.settings.scan_max_spread_pct", 5.0)
    adapter = AlpacaAdapter()
    meta = SymbolMeta(symbol="AAPL", market=MarketType.US_EQUITY, sector="Technology")
    snap = _snap()

    snap["minuteBar"]["t"] = (
        datetime.now(timezone.utc) - timedelta(hours=3)
    ).isoformat()
    stale = adapter._parse_snapshot("AAPL", snap, meta)
    snap["minuteBar"]["t"] = datetime.now(timezone.utc).isoformat()
    fresh = adapter._parse_snapshot("AAPL", snap, meta)
    snap["minuteBar"].pop("t")
    unknown = adapter._parse_snapshot("AAPL", snap, meta)

    assert stale is not None and stale["snapshot_activity_stale"] is True
    assert fresh is not None and fresh["snapshot_activity_stale"] is False
    assert unknown is not None and unknown["snapshot_activity_stale"] is False
