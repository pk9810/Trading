"""Checksummed local data loading and point-in-time access."""

from __future__ import annotations

import csv
import hashlib
import json
from bisect import bisect_right
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from decimal import Decimal
from operator import attrgetter
from pathlib import Path
from typing import Any

from .models import (
    Bar,
    ChecksumError,
    CorporateAction,
    DataManifest,
    DataSource,
    LookaheadError,
    MissingDataError,
    Quote,
    ResearchDataError,
    SyntheticDataError,
    TradingSession,
    UniverseRecord,
    canonical_record_bytes,
    require_aware,
)

_RECORD_TYPES = {
    "quotes": Quote,
    "bars": Bar,
    "sessions": TradingSession,
    "corporate_actions": CorporateAction,
    "universe": UniverseRecord,
}
_REQUIRED_SOURCES = tuple(_RECORD_TYPES)
_QUOTE_TIMESTAMP = attrgetter("timestamp")
_BAR_END = attrgetter("end")


def record_digest(records: Iterable[Any]) -> str:
    return hashlib.sha256(canonical_record_bytes(list(records))).hexdigest()


def in_memory_manifest(
    dataset_id: str,
    created_at: datetime,
    **collections: Iterable[Any],
) -> DataManifest:
    """Create a manifest for immutable local records, never for generated prices.

    Callers must provide a meaningful local ``origin`` by prefixing the dataset id;
    the checksum protects integrity, not provenance.  The replay still requires
    explicit non-synthetic source metadata.
    """
    unknown = set(collections) - set(_RECORD_TYPES)
    if unknown:
        raise ResearchDataError(f"unknown record collections: {sorted(unknown)}")
    sources = []
    for kind in _RECORD_TYPES:
        records = tuple(collections.get(kind, ()))
        sources.append(
            DataSource(
                kind=kind,
                origin=f"memory://{dataset_id}/{kind}",
                sha256=record_digest(records),
                record_count=len(records),
            )
        )
    return DataManifest(dataset_id=dataset_id, created_at=created_at, sources=tuple(sources))


@dataclass(frozen=True, slots=True)
class MarketData:
    quotes: tuple[Quote, ...]
    bars: tuple[Bar, ...]
    sessions: tuple[TradingSession, ...]
    corporate_actions: tuple[CorporateAction, ...]
    universe: tuple[UniverseRecord, ...]
    manifest: DataManifest

    def __post_init__(self) -> None:
        collections = {
            "quotes": self.quotes,
            "bars": self.bars,
            "sessions": self.sessions,
            "corporate_actions": self.corporate_actions,
            "universe": self.universe,
        }
        for kind in _REQUIRED_SOURCES:
            source = self.manifest.source(kind)
            records = collections[kind]
            if source.record_count != len(records) or source.sha256 != record_digest(records):
                raise ChecksumError(f"{kind} records do not match their immutable manifest")
        if not self.quotes or not self.bars or not self.sessions or not self.universe:
            raise MissingDataError("quotes, bars, sessions, and universe records are required")

        quote_keys = [(item.symbol, item.timestamp) for item in self.quotes]
        bar_keys = [(item.symbol, item.timeframe, item.start, item.end) for item in self.bars]
        session_keys = [(item.symbol, item.session_date) for item in self.sessions]
        action_keys = [
            (item.symbol, item.kind, item.effective_at) for item in self.corporate_actions
        ]
        universe_keys = [
            (item.symbol, item.effective_from, item.known_at) for item in self.universe
        ]
        for name, keys in (
            ("quote", quote_keys),
            ("bar", bar_keys),
            ("session", session_keys),
            ("corporate action", action_keys),
            ("universe", universe_keys),
        ):
            if len(keys) != len(set(keys)):
                raise ResearchDataError(f"duplicate {name} records are not deterministic")

        calendar: dict[date, tuple[datetime, datetime]] = {}
        for session in self.sessions:
            hours = (session.open_at, session.close_at)
            if calendar.setdefault(session.session_date, hours) != hours:
                raise ResearchDataError("US-equity symbols must share regular-session hours")

        universe_symbols = {item.symbol for item in self.universe}
        session_symbols = {item.symbol for item in self.sessions}
        for symbol in {item.symbol for item in self.quotes + self.bars}:
            if symbol not in universe_symbols or symbol not in session_symbols:
                raise MissingDataError(f"missing point-in-time universe/session data for {symbol}")

        object.__setattr__(
            self, "quotes", tuple(sorted(self.quotes, key=lambda x: (x.timestamp, x.symbol)))
        )
        object.__setattr__(
            self, "bars", tuple(sorted(self.bars, key=lambda x: (x.end, x.symbol, x.start)))
        )
        object.__setattr__(
            self, "sessions", tuple(sorted(self.sessions, key=lambda x: (x.open_at, x.symbol)))
        )
        object.__setattr__(
            self,
            "corporate_actions",
            tuple(sorted(self.corporate_actions, key=lambda x: (x.effective_at, x.symbol))),
        )
        object.__setattr__(
            self,
            "universe",
            tuple(sorted(self.universe, key=lambda x: (x.effective_from, x.symbol, x.known_at))),
        )

    def visible_at(self, timestamp: datetime) -> PointInTimeMarketData:
        """Return an O(1)-construction bounded view of information known by then."""
        return PointInTimeMarketData(self, timestamp)

    def bars_until(
        self, symbol: str, timestamp: datetime, timeframe: str | None = None
    ) -> tuple[Bar, ...]:
        """Return completed bars only; a bar ending in the future is invisible."""
        return tuple(
            bar
            for bar in self.bars
            if bar.symbol == symbol
            and bar.end <= timestamp
            and (timeframe is None or bar.timeframe == timeframe)
        )

    def session_for(self, symbol: str, timestamp: datetime) -> TradingSession | None:
        for session in self.sessions:
            if (
                session.symbol == symbol
                and session.known_at <= timestamp
                and session.open_at <= timestamp <= session.close_at
            ):
                return session
        return None

    def session_on(self, symbol: str, session_date: date) -> TradingSession | None:
        for session in self.sessions:
            if session.symbol == symbol and session.session_date == session_date:
                return session
        return None

    def previous_session(self, symbol: str, session_date: date) -> TradingSession | None:
        previous = [
            session
            for session in self.sessions
            if session.symbol == symbol and session.session_date < session_date
        ]
        return max(previous, key=lambda item: item.session_date) if previous else None

    def is_universe_member(self, symbol: str, timestamp: datetime) -> bool:
        eligible = [
            record
            for record in self.universe
            if record.symbol == symbol
            and record.known_at <= timestamp
            and record.effective_from <= timestamp
            and (record.effective_to is None or timestamp < record.effective_to)
        ]
        if not eligible:
            return False
        return max(eligible, key=lambda item: (item.effective_from, item.known_at)).active


@dataclass(frozen=True, slots=True)
class PointInTimeMarketData:
    """A bounded strategy-facing view over an immutable source.

    Construction is O(1). Public record access applies the ``as_of`` bound on
    demand, and the private source is never exposed through a public attribute.
    Bars and quotes use the source's existing ordering for binary-search prefix
    bounds; no callback re-filters or re-sorts the complete dataset.
    """

    _source: MarketData = field(repr=False)
    as_of: datetime
    _manifest: DataManifest | None = field(init=False, default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        require_aware(self.as_of, "as_of")

    @property
    def quotes(self) -> tuple[Quote, ...]:
        end = bisect_right(self._source.quotes, self.as_of, key=_QUOTE_TIMESTAMP)
        return self._source.quotes[:end]

    @property
    def bars(self) -> tuple[Bar, ...]:
        end = bisect_right(self._source.bars, self.as_of, key=_BAR_END)
        return self._source.bars[:end]

    @property
    def sessions(self) -> tuple[TradingSession, ...]:
        return tuple(
            session for session in self._source.sessions if session.known_at <= self.as_of
        )

    @property
    def corporate_actions(self) -> tuple[CorporateAction, ...]:
        return tuple(
            action
            for action in self._source.corporate_actions
            if action.known_at <= self.as_of
        )

    @property
    def universe(self) -> tuple[UniverseRecord, ...]:
        return tuple(record for record in self._source.universe if record.known_at <= self.as_of)

    @property
    def manifest(self) -> DataManifest:
        """Describe visible records, not unavailable source-wide records."""
        manifest = self._manifest
        if manifest is None:
            collections = {
                "quotes": self.quotes,
                "bars": self.bars,
                "sessions": self.sessions,
                "corporate_actions": self.corporate_actions,
                "universe": self.universe,
            }
            sources = tuple(
                replace(
                    source,
                    sha256=record_digest(collections[source.kind]),
                    record_count=len(collections[source.kind]),
                )
                for source in self._source.manifest.sources
            )
            manifest = replace(
                self._source.manifest,
                sources=sources,
                source_manifest_sha256=None,
            )
            object.__setattr__(self, "_manifest", manifest)
        return manifest

    def visible_at(self, timestamp: datetime) -> PointInTimeMarketData:
        """Restrict this view further; bounded views cannot be extended."""
        if timestamp > self.as_of:
            raise LookaheadError("a point-in-time snapshot cannot be extended into the future")
        return PointInTimeMarketData(self._source, timestamp)

    def bars_until(
        self, symbol: str, timestamp: datetime, timeframe: str | None = None
    ) -> tuple[Bar, ...]:
        visible_end = bisect_right(self._source.bars, self.as_of, key=_BAR_END)
        end = bisect_right(self._source.bars, timestamp, hi=visible_end, key=_BAR_END)
        return tuple(
            bar
            for bar in self._source.bars[:end]
            if bar.symbol == symbol and (timeframe is None or bar.timeframe == timeframe)
        )

    def session_for(self, symbol: str, timestamp: datetime) -> TradingSession | None:
        for session in self.sessions:
            if (
                session.symbol == symbol
                and session.known_at <= timestamp
                and session.open_at <= timestamp <= session.close_at
            ):
                return session
        return None

    def session_on(self, symbol: str, session_date: date) -> TradingSession | None:
        for session in self.sessions:
            if session.symbol == symbol and session.session_date == session_date:
                return session
        return None

    def previous_session(self, symbol: str, session_date: date) -> TradingSession | None:
        previous = [
            session
            for session in self.sessions
            if session.symbol == symbol and session.session_date < session_date
        ]
        return max(previous, key=lambda item: item.session_date) if previous else None

    def is_universe_member(self, symbol: str, timestamp: datetime) -> bool:
        eligible = [
            record
            for record in self.universe
            if record.symbol == symbol
            and record.known_at <= timestamp
            and record.effective_from <= timestamp
            and (record.effective_to is None or timestamp < record.effective_to)
        ]
        if not eligible:
            return False
        return max(eligible, key=lambda item: (item.effective_from, item.known_at)).active


def _datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value))


def _date(value: Any) -> date:
    return value if isinstance(value, date) else date.fromisoformat(str(value))


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if str(value).strip().lower() in {"true", "1", "yes"}:
        return True
    if str(value).strip().lower() in {"false", "0", "no", ""}:
        return False
    raise ResearchDataError(f"invalid boolean value: {value}")


def _reject_synthetic_record(record: Mapping[str, Any]) -> None:
    if "synthetic" in record and _bool(record["synthetic"]):
        raise SyntheticDataError("individual records cannot declare synthetic data")


def _parse_record(kind: str, record: Mapping[str, Any]) -> Any:
    _reject_synthetic_record(record)
    values = {
        key: (None if value == "" else value) for key, value in record.items() if key != "synthetic"
    }
    try:
        if kind == "quotes":
            return Quote(
                symbol=str(values["symbol"]).upper(),
                timestamp=_datetime(values["timestamp"]),
                bid=Decimal(str(values["bid"])),
                ask=Decimal(str(values["ask"])),
                bid_size=Decimal(str(values["bid_size"])),
                ask_size=Decimal(str(values["ask_size"])),
            )
        if kind == "bars":
            return Bar(
                symbol=str(values["symbol"]).upper(),
                start=_datetime(values["start"]),
                end=_datetime(values["end"]),
                open=Decimal(str(values["open"])),
                high=Decimal(str(values["high"])),
                low=Decimal(str(values["low"])),
                close=Decimal(str(values["close"])),
                volume=Decimal(str(values["volume"])),
                timeframe=str(values.get("timeframe") or "1m"),
            )
        if kind == "sessions":
            return TradingSession(
                symbol=str(values["symbol"]).upper(),
                session_date=_date(values["session_date"]),
                open_at=_datetime(values["open_at"]),
                close_at=_datetime(values["close_at"]),
                known_at=_datetime(values["known_at"]),
            )
        if kind == "corporate_actions":
            return CorporateAction(
                symbol=str(values["symbol"]).upper(),
                kind=str(values["kind"]).upper(),
                effective_at=_datetime(values["effective_at"]),
                known_at=_datetime(values["known_at"]),
                value=Decimal(str(values["value"])),
            )
        if kind == "universe":
            return UniverseRecord(
                symbol=str(values["symbol"]).upper(),
                effective_from=_datetime(values["effective_from"]),
                effective_to=(
                    _datetime(values["effective_to"])
                    if values.get("effective_to") is not None
                    else None
                ),
                known_at=_datetime(values["known_at"]),
                active=_bool(values.get("active", True)),
            )
    except KeyError as exc:
        raise MissingDataError(f"{kind} record is missing {exc.args[0]}") from exc
    raise ResearchDataError(f"unsupported record kind: {kind}")


def _read_records(path: Path, file_format: str) -> list[dict[str, Any]]:
    if file_format == "json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
            raise ResearchDataError(f"{path} must contain a JSON list of objects")
        return payload
    if file_format == "csv":
        with path.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))
    raise ResearchDataError("only local JSON and CSV records are supported")


def load_market_data(manifest_path: str | Path) -> MarketData:
    """Load local JSON/CSV records after validating every file's SHA-256."""
    path = Path(manifest_path).resolve()
    raw = path.read_bytes()
    document = json.loads(raw)
    if not isinstance(document, dict):
        raise ResearchDataError("manifest must be a JSON object")
    if _bool(document.get("synthetic", False)):
        raise SyntheticDataError("synthetic research manifests are forbidden")
    files = document.get("files")
    if not isinstance(files, dict):
        raise MissingDataError("manifest files mapping is required")
    missing = set(_REQUIRED_SOURCES) - set(files)
    if missing:
        raise MissingDataError(f"manifest is missing sources: {sorted(missing)}")

    collections: dict[str, tuple[Any, ...]] = {}
    sources = []
    for kind in _REQUIRED_SOURCES:
        entry = files[kind]
        relative = entry.get("path", "")
        if str(relative).startswith(("http://", "https://")):
            raise ResearchDataError("network data sources are forbidden")
        record_path = (path.parent / relative).resolve()
        if path.parent not in record_path.parents and record_path != path.parent:
            raise ResearchDataError("record files must remain inside the manifest directory")
        expected = str(entry.get("sha256", "")).lower()
        actual = hashlib.sha256(record_path.read_bytes()).hexdigest()
        if actual != expected:
            raise ChecksumError(f"file checksum mismatch for {kind}")
        file_format = str(entry.get("format") or record_path.suffix.lstrip(".")).lower()
        raw_records = _read_records(record_path, file_format)
        if "record_count" in entry and int(entry["record_count"]) != len(raw_records):
            raise ChecksumError(f"record count mismatch for {kind}")
        records = tuple(_parse_record(kind, record) for record in raw_records)
        collections[kind] = records
        sources.append(
            DataSource(
                kind=kind,
                origin=f"file://{record_path}",
                sha256=record_digest(records),
                record_count=len(records),
            )
        )

    manifest = DataManifest(
        dataset_id=str(document["dataset_id"]),
        created_at=_datetime(document["created_at"]),
        sources=tuple(sources),
        source_manifest_sha256=hashlib.sha256(raw).hexdigest(),
    )
    return MarketData(manifest=manifest, **collections)


def with_source_checksum(manifest: DataManifest, kind: str, sha256: str) -> DataManifest:
    """Return a changed manifest for integrity tests or explicit version lineage."""
    return replace(
        manifest,
        sources=tuple(
            replace(source, sha256=sha256) if source.kind == kind else source
            for source in manifest.sources
        ),
    )


__all__ = [
    "MarketData",
    "PointInTimeMarketData",
    "in_memory_manifest",
    "load_market_data",
    "record_digest",
    "with_source_checksum",
]
