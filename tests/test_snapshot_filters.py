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
