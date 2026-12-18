class MarketDataUnavailable(RuntimeError):
    """Real market data could not be read or validated; never substitute values."""


class BrokerDataUnavailable(RuntimeError):
    """Authoritative broker state is unavailable; trading must fail closed."""
