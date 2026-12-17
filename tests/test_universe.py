from src.markets.alpaca.universe import _is_liquid_common


def _asset(symbol: str, name: str, **kwargs) -> dict:
    base = {
        "tradable": True,
        "exchange": "NYSE",
        "fractionable": True,
        "symbol": symbol,
        "name": name,
    }
    base.update(kwargs)
    return base


def test_common_stock_passes():
    assert _is_liquid_common(_asset("AAPL", "Apple Inc.")) is True


def test_etf_name_is_rejected():
    assert _is_liquid_common(_asset("AFK", "VanEck Africa Index ETF", exchange="ARCA")) is False


def test_closed_end_fund_is_rejected():
    assert _is_liquid_common(_asset("TY", "Tri-Continental Closed-End Fund")) is False


def test_zero_limit_returns_full_list():
    from src.markets.alpaca.universe import apply_scan_limit

    names = ["AAPL", "MSFT", "NVDA"]
    assert apply_scan_limit(names, 0) == names
    assert apply_scan_limit(names, 2) == ["AAPL", "MSFT"]
