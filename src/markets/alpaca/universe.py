"""US equity universe — liquid common stocks only."""

import re
from datetime import UTC, datetime, timedelta

import httpx

from src.config import settings
from src.logging_config import logger
from src.markets.errors import MarketDataUnavailable
from src.models.schemas import MarketType, SymbolMeta

MAJOR_EXCHANGES = {"NYSE", "NASDAQ", "ARCA", "AMEX", "BATS"}
JUNK_NAME = ("warrant", "right", "unit", "preferred", "note", "bond", "depositary")
FUND_NAME_RE = re.compile(r"\b(etf|etn|closed-end|closed end|index fund)\b", re.IGNORECASE)
COMMON_SYMBOL_RE = re.compile(r"^[A-Z]{1,4}(\.[A-Z])?$")

# Display/scan priority only; these symbols are never injected when broker data fails.
LIQUID_PRIORITY_UNIVERSE: list[tuple[str, str]] = [
    ("AAPL", "Technology"), ("MSFT", "Technology"), ("NVDA", "Technology"), ("GOOGL", "Technology"),
    ("GOOG", "Technology"), ("META", "Technology"), ("AMZN", "Consumer"), ("TSLA", "Automotive"),
    ("BRK.B", "Financial"), ("UNH", "Healthcare"), ("JNJ", "Healthcare"), ("V", "Financial"),
    ("XOM", "Energy"), ("JPM", "Financial"), ("WMT", "Consumer"), ("MA", "Financial"),
    ("PG", "Consumer"), ("HD", "Consumer"), ("CVX", "Energy"), ("MRK", "Healthcare"),
    ("ABBV", "Healthcare"), ("KO", "Consumer"), ("PEP", "Consumer"), ("COST", "Consumer"),
    ("AVGO", "Technology"), ("LLY", "Healthcare"), ("TMO", "Healthcare"), ("MCD", "Consumer"),
    ("CSCO", "Technology"), ("ACN", "Technology"), ("ABT", "Healthcare"), ("DHR", "Healthcare"),
    ("WFC", "Financial"), ("ADBE", "Technology"), ("CRM", "Technology"), ("NKE", "Consumer"),
    ("TXN", "Technology"), ("NEE", "Utilities"), ("PM", "Consumer"), ("ORCL", "Technology"),
    ("AMD", "Technology"), ("INTC", "Technology"), ("QCOM", "Technology"), ("IBM", "Technology"),
    ("GS", "Financial"), ("MS", "Financial"), ("BA", "Industrial"), ("CAT", "Industrial"),
    ("GE", "Industrial"), ("HON", "Industrial"), ("UPS", "Industrial"), ("RTX", "Industrial"),
    ("LMT", "Industrial"), ("DE", "Industrial"), ("SBUX", "Consumer"), ("TGT", "Consumer"),
    ("LOW", "Consumer"), ("BKNG", "Consumer"), ("MAR", "Consumer"), ("GM", "Automotive"),
    ("F", "Automotive"), ("RIVN", "Automotive"), ("LCID", "Automotive"), ("NIO", "Automotive"),
    ("COIN", "Financial"), ("SQ", "Financial"), ("PYPL", "Financial"), ("SHOP", "Technology"),
    ("SNOW", "Technology"), ("PLTR", "Technology"), ("UBER", "Technology"), ("ABNB", "Consumer"),
    ("NFLX", "Consumer"), ("DIS", "Consumer"), ("CMCSA", "Consumer"), ("T", "Communication"),
    ("VZ", "Communication"), ("TMUS", "Communication"), ("SPOT", "Communication"),
    ("PFE", "Healthcare"), ("BMY", "Healthcare"), ("GILD", "Healthcare"), ("AMGN", "Healthcare"),
    ("REGN", "Healthcare"), ("VRTX", "Healthcare"), ("ISRG", "Healthcare"), ("MDT", "Healthcare"),
    ("SLB", "Energy"), ("EOG", "Energy"), ("COP", "Energy"), ("OXY", "Energy"), ("MPC", "Energy"),
    ("VLO", "Energy"), ("PSX", "Energy"), ("HAL", "Energy"), ("DVN", "Energy"),
    ("BAC", "Financial"), ("C", "Financial"), ("AXP", "Financial"), ("BLK", "Financial"),
    ("SCHW", "Financial"), ("CME", "Financial"), ("ICE", "Financial"), ("SPGI", "Financial"),
    ("NOW", "Technology"), ("INTU", "Technology"), ("PANW", "Technology"), ("CRWD", "Technology"),
    ("ZS", "Technology"), ("DDOG", "Technology"), ("NET", "Technology"), ("MDB", "Technology"),
    ("ROKU", "Technology"), ("ZM", "Technology"), ("DOCU", "Technology"), ("OKTA", "Technology"),
    ("SOFI", "Financial"), ("HOOD", "Financial"), ("AFRM", "Financial"), ("UPST", "Financial"),
    ("SMCI", "Technology"), ("ARM", "Technology"), ("MU", "Technology"), ("LRCX", "Technology"),
    ("KLAC", "Technology"), ("AMAT", "Technology"), ("ON", "Technology"), ("MRVL", "Technology"),
    ("ENPH", "Technology"), ("FSLR", "Technology"), ("SEDG", "Technology"), ("RUN", "Technology"),
]

# Hand-maintained supplementary metadata for the display-priority names. This is
# not a broker fallback: all other names require explicit name evidence or stay
# unknown, which makes the risk concentration gate fail closed.
_PRIORITY_SECTORS = dict(LIQUID_PRIORITY_UNIVERSE)

SECTOR_KEYWORDS = {
    "Technology": ("tech", "software", "semiconductor", "computer", "internet", "cloud"),
    "Healthcare": ("health", "pharma", "biotech", "medical", "drug"),
    "Financial": ("bank", "financial", "insurance", "capital", "credit"),
    "Energy": ("energy", "oil", "gas", "petroleum", "exploration"),
    "Consumer": ("retail", "consumer", "restaurant", "apparel", "food"),
    "Industrial": ("industrial", "aerospace", "defense", "machinery", "transport"),
}


def _guess_sector(name: str) -> str | None:
    """Classify only explicit name evidence; an unknown sector stays unknown."""
    lower = name.lower()
    for sector, keywords in SECTOR_KEYWORDS.items():
        if any(k in lower for k in keywords):
            return sector
    return None


def _is_liquid_common(asset: dict) -> bool:
    if not asset.get("tradable"):
        return False
    if asset.get("exchange") not in MAJOR_EXCHANGES:
        return False
    if not asset.get("fractionable", False):
        return False
    symbol = (asset.get("symbol") or "").upper()
    if not COMMON_SYMBOL_RE.match(symbol):
        return False
    name = (asset.get("name") or "").lower()
    if any(token in name for token in JUNK_NAME):
        return False
    return not FUND_NAME_RE.search(name)


def apply_scan_limit(symbols: list, limit: int) -> list:
    """0 or negative means the full list — no artificial cap."""
    if limit <= 0:
        return list(symbols)
    return list(symbols)[:limit]


class UniverseManager:
    def __init__(self, client: httpx.AsyncClient, base_url: str) -> None:
        self._client = client
        self._base_url = base_url
        self._symbols: list[SymbolMeta] = []
        self._fetched_at: datetime | None = None
        self._overnight_fetched_at: datetime | None = None
        self._batch_offset = 0

    async def get_symbols(self, overnight: bool = False) -> list[SymbolMeta]:
        if not self._symbols or self._is_stale() or (overnight and self._overnight_stale()):
            await self._refresh()
        symbols = self._symbols
        if overnight:
            symbols = [
                meta for meta in symbols if meta.overnight_tradable and not meta.overnight_halted
            ]
        return apply_scan_limit(symbols, settings.scan_universe_size)

    async def next_scan_batch(self, overnight: bool = False) -> list[SymbolMeta]:
        """Return the next batch. batch_size <= 0 scans the full universe every cycle."""
        all_symbols = await self.get_symbols(overnight=overnight)
        batch_size = settings.scan_batch_size
        if batch_size <= 0 or len(all_symbols) <= batch_size:
            return all_symbols

        start = self._batch_offset
        end = start + batch_size
        batch = all_symbols[start:end]
        self._batch_offset = end if end < len(all_symbols) else 0
        return batch

    def _is_stale(self) -> bool:
        if not self._fetched_at:
            return True
        return datetime.now(UTC).replace(tzinfo=None) - self._fetched_at > timedelta(hours=24)

    def _overnight_stale(self) -> bool:
        if not self._overnight_fetched_at:
            return True
        return datetime.now(UTC).replace(tzinfo=None) - self._overnight_fetched_at > timedelta(minutes=10)

    async def is_overnight_tradable(self, symbol: str) -> bool:
        if not self._symbols or self._is_stale() or self._overnight_stale():
            await self._refresh()
        return any(
            meta.symbol == symbol.upper() and meta.overnight_tradable and not meta.overnight_halted
            for meta in self._symbols
        )

    async def _refresh(self) -> None:
        try:
            resp = await self._client.get(
                f"{self._base_url}/v2/assets",
                params={"status": "active", "asset_class": "us_equity"},
            )
        except Exception as exc:
            raise MarketDataUnavailable(f"Universe request failed: {exc}") from exc
        if resp.status_code != 200:
            raise MarketDataUnavailable(f"Universe returned HTTP {resp.status_code}")
        assets = resp.json() or []
        if not isinstance(assets, list):
            raise MarketDataUnavailable("Universe response is not a list")
        by_symbol: dict[str, SymbolMeta] = {}
        for asset in assets:
            if not _is_liquid_common(asset):
                continue
            symbol = asset["symbol"].upper()
            attributes = set(asset.get("attributes") or [])
            overnight_tradable = (
                asset.get("overnight_tradable") is True or "overnight_tradable" in attributes
            )
            overnight_halted = (
                asset.get("overnight_halted") is True or "overnight_halted" in attributes
            )
            by_symbol[symbol] = SymbolMeta(
                symbol=symbol,
                market=MarketType.US_EQUITY,
                name=(asset.get("name") or "").strip() or None,
                sector=_PRIORITY_SECTORS.get(symbol) or _guess_sector(asset.get("name", "")),
                overnight_tradable=overnight_tradable,
                overnight_halted=overnight_halted,
            )
        if not by_symbol:
            raise MarketDataUnavailable("Universe contains no eligible broker assets")
        priority = {sym: i for i, (sym, _) in enumerate(LIQUID_PRIORITY_UNIVERSE)}
        self._symbols = sorted(
            by_symbol.values(),
            key=lambda item: (priority.get(item.symbol, 10_000), len(item.symbol), item.symbol),
        )
        self._fetched_at = datetime.now(UTC).replace(tzinfo=None)
        self._overnight_fetched_at = self._fetched_at
        logger.info(
            "universe_loaded",
            count=len(self._symbols),
            source="alpaca",
            liquid_first=len(priority),
            overnight_tradable=sum(
                meta.overnight_tradable and not meta.overnight_halted for meta in self._symbols
            ),
        )
