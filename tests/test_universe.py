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


async def test_overnight_eligibility_uses_attributes_and_halt_flag(monkeypatch):
    from src.markets.alpaca.universe import UniverseManager

    class Response:
        status_code = 200

        def json(self):
            return [
                _asset("AAPL", "Apple Inc.", attributes=["overnight_tradable"]),
                _asset(
                    "MSFT",
                    "Microsoft Corp.",
                    attributes=["overnight_tradable", "overnight_halted"],
                ),
                _asset("NVDA", "NVIDIA Corp.", overnight_tradable=True),
            ]

    class Client:
        async def get(self, *_args, **_kwargs):
            return Response()

    monkeypatch.setattr("src.markets.alpaca.universe.settings.scan_universe_size", 0)
    manager = UniverseManager(Client(), "https://paper-api.alpaca.markets")
    eligible = await manager.get_symbols(overnight=True)

    assert {meta.symbol for meta in eligible} == {"AAPL", "NVDA"}
    assert await manager.is_overnight_tradable("AAPL") is True
    assert await manager.is_overnight_tradable("MSFT") is False
    metadata = {meta.symbol: meta for meta in await manager.get_symbols()}
    assert metadata["AAPL"].name == "Apple Inc."
    assert metadata["NVDA"].name == "NVIDIA Corp."
    sectors = {symbol: meta.sector for symbol, meta in metadata.items()}
    assert sectors["AAPL"] == "Technology"
    assert sectors["MSFT"] == "Technology"
    assert sectors["NVDA"] == "Technology"
