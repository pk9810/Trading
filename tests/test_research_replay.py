import ast
import csv
import hashlib
import json
from dataclasses import FrozenInstanceError, replace
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from src.research.data import (
    MarketData,
    in_memory_manifest,
    load_market_data,
    record_digest,
    with_source_checksum,
)
from src.research.engine import replay
from src.research.metrics import summarize
from src.research.models import (
    Bar,
    ChecksumError,
    ClosedTrade,
    CorporateAction,
    DailyEquity,
    Direction,
    EntryDecision,
    EntrySignal,
    ExitSignal,
    FillSide,
    LookaheadError,
    MissingDataError,
    Quote,
    ReplayConfig,
    ResearchDataError,
    SyntheticDataError,
    TradingSession,
    UniverseRecord,
    mark_price,
)
from src.research.strategies import SPYIntradayMomentumStrategy, TechnicalCoreStrategy
from src.research.walkforward import (
    add_months,
    create_experiment_lineage,
    generate_walk_forward_folds,
    seal_holdout,
)

ET = ZoneInfo("America/New_York")
DAY = date(2024, 1, 2)
PREVIOUS_DAY = date(2023, 12, 29)
MANIFEST_TIME = datetime(2020, 1, 1, tzinfo=UTC)


def at(day, hour, minute=0, second=0):
    return datetime.combine(day, time(hour, minute, second), tzinfo=ET)


def session(day=DAY, symbol="AAA"):
    open_at = at(day, 9, 30)
    return TradingSession(
        symbol=symbol,
        session_date=day,
        open_at=open_at,
        close_at=at(day, 16),
        known_at=open_at - timedelta(days=7),
    )


def quote(
    timestamp,
    bid="99",
    ask="100",
    bid_size="1000",
    ask_size="1000",
    symbol="AAA",
):
    return Quote(
        symbol=symbol,
        timestamp=timestamp,
        bid=Decimal(bid),
        ask=Decimal(ask),
        bid_size=Decimal(bid_size),
        ask_size=Decimal(ask_size),
    )


def completed_bar(end, close="100", symbol="AAA", start=None, timeframe="1m"):
    start = start or (end - timedelta(minutes=30))
    close = Decimal(close)
    return Bar(
        symbol=symbol,
        start=start,
        end=end,
        open=close,
        high=close + Decimal(1),
        low=close - Decimal(1),
        close=close,
        volume=Decimal(10000),
        timeframe=timeframe,
    )


def make_data(
    quotes,
    bars,
    *,
    sessions=None,
    actions=(),
    universe=None,
    dataset_id="offline-fixture",
):
    quotes = tuple(quotes)
    bars = tuple(bars)
    symbols = sorted({item.symbol for item in quotes + bars})
    sessions = (
        tuple(sessions)
        if sessions is not None
        else tuple(session(symbol=symbol) for symbol in symbols)
    )
    universe = (
        tuple(universe)
        if universe is not None
        else tuple(
            UniverseRecord(
                symbol=symbol,
                effective_from=datetime(2020, 1, 1, tzinfo=UTC),
                known_at=datetime(2020, 1, 1, tzinfo=UTC),
            )
            for symbol in symbols
        )
    )
    actions = tuple(actions)
    manifest = in_memory_manifest(
        dataset_id,
        MANIFEST_TIME,
        quotes=quotes,
        bars=bars,
        sessions=sessions,
        corporate_actions=actions,
        universe=universe,
    )
    return MarketData(
        quotes=quotes,
        bars=bars,
        sessions=sessions,
        corporate_actions=actions,
        universe=universe,
        manifest=manifest,
    )


def config(
    *,
    start=None,
    end=None,
    initial="10000",
    fee="0",
    slippage="0",
    benchmark="CASH",
    max_quote_age=60,
):
    start = start or at(DAY, 9)
    end = end or at(DAY, 16)
    return ReplayConfig(
        start=start,
        end=end,
        as_of=end,
        initial_cash=Decimal(initial),
        fee_per_fill=Decimal(fee),
        slippage_bps=Decimal(slippage),
        max_quote_age_seconds=max_quote_age,
        benchmark=benchmark,
    )


def technical(decision=None, decide_exit=None, entry=None):
    decision = decision or EntryDecision(Decimal(1), Decimal(95), Decimal(110))
    return TechnicalCoreStrategy(
        entry=entry or (lambda bar, history: decision),
        decide_exit=decide_exit or target_exit,
    )


def target_exit(**kwargs):
    if kwargs["direction"] == Direction.SHORT.value:
        if kwargs["current"] <= kwargs["target"]:
            return "target_hit"
        if kwargs["current"] >= kwargs["stop"]:
            return "stop_hit"
    else:
        if kwargs["current"] >= kwargs["target"]:
            return "target_hit"
        if kwargs["current"] <= kwargs["stop"]:
            return "stop_hit"
    return None


class NoEntryStrategy:
    name = "no-entry"
    version = "1"

    def on_bar(self, current, context):
        return None

    def on_quote(self, quote, position, context):
        return None


class FutureReadingStrategy:
    name = "future-reader"
    version = "1"

    def __init__(self):
        self.snapshot = None

    def on_bar(self, current, context):
        if current.end == at(DAY, 10):
            self.snapshot = context.data
            future = [item for item in context.data.bars if item.end > context.now]
            if future and future[0].close == Decimal(500):
                return EntrySignal(
                    symbol="AAA",
                    signal_at=current.end,
                    quantity=Decimal(1),
                    stop=Decimal(90),
                    target=Decimal(1000),
                    not_before=current.end,
                    expires_at=at(DAY, 16),
                    direction=Direction.LONG,
                )
        return None

    def on_quote(self, quote, position, context):
        if quote.timestamp == at(DAY, 10, 2):
            return ExitSignal(symbol="AAA", signal_at=quote.timestamp, reason="take_profit")
        return None


class ExpiringEntryStrategy:
    name = "expiring-entry"
    version = "1"

    def on_bar(self, current, context):
        expiry = at(DAY, 10, 5) if current.end == at(DAY, 10) else at(DAY, 16)
        return EntrySignal(
            symbol="AAA",
            signal_at=current.end,
            quantity=Decimal(1),
            stop=Decimal(90),
            target=Decimal(200),
            not_before=current.end,
            expires_at=expiry,
            direction=Direction.LONG,
        )

    def on_quote(self, quote, position, context):
        return None


def test_production_style_technical_strategy_requires_full_exit_evaluator():
    def entry(bar, history):
        return None

    with pytest.raises(TypeError):
        TechnicalCoreStrategy(entry=entry)
    with pytest.raises(TypeError, match="full production decide_exit"):
        TechnicalCoreStrategy(entry=entry, decide_exit=None)


def test_explicit_production_exit_evaluator_can_signal_active_exit():
    calls = []

    def active_exit(**kwargs):
        calls.append(kwargs)
        if kwargs["current"] == 101:
            return "trail_exit"
        return None

    data = make_data(
        [
            quote(at(DAY, 10, 1), bid="99", ask="100"),
            quote(at(DAY, 10, 2), bid="101", ask="102"),
            quote(at(DAY, 10, 3), bid="100", ask="101"),
        ],
        [completed_bar(at(DAY, 10))],
    )
    strategy = technical(
        EntryDecision(Decimal(1), Decimal(90), Decimal(200)),
        decide_exit=active_exit,
    )
    result = replay(data, strategy, config())

    assert [fill.side for fill in result.fills] == [FillSide.BUY, FillSide.SELL]
    assert result.fills[-1].reason == "trail_exit"
    assert result.fills[-1].signal_at == at(DAY, 10, 2)
    assert result.fills[-1].timestamp == at(DAY, 10, 3)
    assert calls[-1]["peak"] == 101
    assert result.closed_trades[0].exit_reason == "trail_exit"


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity"])
def test_research_records_reject_non_finite_decimals(value):
    with pytest.raises(ResearchDataError, match="finite Decimal"):
        quote(at(DAY, 10), bid=value)


def test_next_quote_entry_never_signal_close_and_completed_bars_only():
    first_bar = completed_bar(at(DAY, 10), close="98")
    later_bar = completed_bar(at(DAY, 11), close="200")
    history_sizes = []

    def entry(bar, history):
        history_sizes.append(len(history))
        assert all(item.end <= bar.end for item in history)
        if len(history) == 1:
            return EntryDecision(Decimal(1), Decimal(90), Decimal(300))
        return None

    data = make_data(
        [
            quote(at(DAY, 10), bid="99", ask="101"),
            quote(at(DAY, 10, 1), bid="100.9", ask="102"),
            quote(at(DAY, 16), bid="103", ask="104"),
        ],
        [first_bar, later_bar],
    )
    result = replay(data, technical(entry=entry), config())

    assert history_sizes == [1, 2]
    assert len(result.fills) == 1
    fill = result.fills[0]
    assert fill.timestamp == at(DAY, 10, 1)
    assert fill.price == Decimal(102)
    assert fill.price != first_bar.close
    assert fill.signal_at == at(DAY, 10)
    # The open long is valued at the final bid, not its ask or mid.
    assert result.daily_equity[-1].equity == Decimal(10000) - Decimal(102) + Decimal(103)


def test_public_strategy_context_is_detached_and_point_in_time():
    tomorrow = DAY + timedelta(days=1)
    previous = session(PREVIOUS_DAY)
    current = session()
    not_yet_known = replace(session(tomorrow), known_at=at(DAY, 11))
    announced = CorporateAction(
        symbol="AAA",
        kind="CASH_DIVIDEND",
        effective_at=at(tomorrow, 11),
        known_at=at(DAY, 8),
        value=Decimal(1),
    )
    unknown = CorporateAction(
        symbol="AAA",
        kind="CASH_DIVIDEND",
        effective_at=at(tomorrow, 12),
        known_at=at(DAY, 11),
        value=Decimal(2),
    )
    data = make_data(
        [
            quote(at(DAY, 10, 1)),
            quote(at(DAY, 10, 2), bid="400", ask="401"),
            quote(at(DAY, 10, 3), bid="400", ask="401"),
            quote(at(DAY, 15, 59, 30)),
        ],
        [completed_bar(at(DAY, 10)), completed_bar(at(DAY, 11), close="500")],
        sessions=[previous, current, not_yet_known],
        actions=[announced, unknown],
    )
    data = replace(
        data,
        manifest=replace(data.manifest, source_manifest_sha256="f" * 64),
    )
    strategy = FutureReadingStrategy()

    result = replay(data, strategy, config(benchmark="NONE"))

    assert result.fills == ()
    assert result.closed_trades == ()
    snapshot = strategy.snapshot
    assert snapshot is not None
    assert snapshot.as_of == at(DAY, 10)
    assert snapshot.bars == (data.bars[0],)
    assert snapshot.quotes == ()
    assert snapshot.sessions == (previous, current)
    # A genuinely announced future action is legitimate public information;
    # an action that is not known until 11:00 remains invisible at 10:00.
    assert snapshot.corporate_actions == (announced,)
    visible_manifest = snapshot.manifest
    assert visible_manifest is snapshot.manifest
    assert visible_manifest.source("bars").record_count == 1
    assert data.manifest.source("bars").record_count == 2
    assert visible_manifest.source("quotes").record_count == 0
    assert visible_manifest.source("sessions").record_count == 2
    assert visible_manifest.source("corporate_actions").record_count == 1
    assert visible_manifest.source_manifest_sha256 is None
    for kind in ("quotes", "bars", "sessions", "corporate_actions", "universe"):
        records = getattr(snapshot, kind)
        source = visible_manifest.source(kind)
        assert source.record_count == len(records)
        assert source.sha256 == record_digest(records)
    # The replay result retains source lineage even though strategy-facing view
    # metadata describes only the bounded records.
    assert result.dataset_id == data.manifest.dataset_id
    with pytest.raises(LookaheadError, match="cannot be extended"):
        snapshot.visible_at(at(DAY, 11))


def test_future_dated_quote_cannot_execute():
    data = make_data(
        [quote(at(DAY, 10), ask="101"), quote(at(DAY, 10, 1), ask="102")],
        [completed_bar(at(DAY, 10))],
    )
    cutoff = at(DAY, 10)
    result = replay(
        data,
        technical(),
        config(start=at(DAY, 9), end=cutoff),
    )
    assert result.fills == ()
    assert result.closed_trades == ()
    assert result.summary.status == "insufficient_sample"


def test_gap_stop_triggers_on_quote_but_fills_next_bid_not_stop():
    data = make_data(
        [
            quote(at(DAY, 10, 1), bid="99.5", ask="100"),
            quote(at(DAY, 10, 2), bid="96", ask="96.2"),
            quote(at(DAY, 10, 3), bid="90", ask="90.2"),
        ],
        [completed_bar(at(DAY, 10))],
    )
    strategy = technical(
        EntryDecision(Decimal(10), Decimal(97), Decimal(110)),
        decide_exit=target_exit,
    )
    result = replay(data, strategy, config())

    assert [fill.side for fill in result.fills] == [FillSide.BUY, FillSide.SELL]
    entry, exit_fill = result.fills
    assert entry.price == Decimal(100)
    assert exit_fill.timestamp == at(DAY, 10, 3)
    assert exit_fill.signal_at == at(DAY, 10, 2)
    assert exit_fill.price == Decimal(90)
    assert exit_fill.price not in {Decimal(96), Decimal(97)}
    assert result.closed_trades[0].gross_pnl == Decimal("-100.0")


def test_short_gap_stop_triggers_on_ask_and_covers_on_next_ask():
    data = make_data(
        [
            quote(at(DAY, 10, 1), bid="100", ask="100.2"),
            quote(at(DAY, 10, 2), bid="105.8", ask="106"),
            quote(at(DAY, 10, 3), bid="106.8", ask="107"),
        ],
        [completed_bar(at(DAY, 10))],
    )
    strategy = technical(
        EntryDecision(Decimal(10), Decimal(105), Decimal(90), Direction.SHORT),
    )
    result = replay(data, strategy, config())

    assert [fill.side for fill in result.fills] == [FillSide.SELL, FillSide.BUY]
    entry, exit_fill = result.fills
    assert entry.price == Decimal(100)
    assert exit_fill.timestamp == at(DAY, 10, 3)
    assert exit_fill.signal_at == at(DAY, 10, 2)
    assert exit_fill.price == Decimal(107)
    assert exit_fill.price not in {Decimal(105), Decimal(106)}
    trade = result.closed_trades[0]
    assert trade.direction is Direction.SHORT
    assert trade.gross_pnl == Decimal(-70)
    assert trade.net_pnl == Decimal(-70)
    assert result.daily_equity[-1].cash == Decimal(9930)
    assert result.daily_equity[-1].equity == Decimal(9930)


def short_target_exit(**kwargs):
    if kwargs["current"] <= kwargs["target"]:
        return "target_hit"
    if kwargs["current"] >= kwargs["stop"]:
        return "stop_hit"
    return None


def test_short_partial_fills_cover_at_ask_and_charge_every_fill():
    data = make_data(
        [
            quote(at(DAY, 10, 1), bid="100", ask="100.2", bid_size="5"),
            quote(at(DAY, 10, 2), bid="100", ask="100.2", bid_size="5"),
            quote(at(DAY, 10, 3), bid="93.8", ask="94"),
            quote(at(DAY, 10, 4), bid="93.8", ask="94", ask_size="4"),
            quote(at(DAY, 10, 5), bid="93.8", ask="94", ask_size="6"),
        ],
        [completed_bar(at(DAY, 10))],
    )
    strategy = technical(
        EntryDecision(Decimal(10), Decimal(105), Decimal(95), Direction.SHORT),
        decide_exit=short_target_exit,
    )
    result = replay(data, strategy, config(fee="1"))

    assert [fill.side for fill in result.fills] == [
        FillSide.SELL,
        FillSide.SELL,
        FillSide.BUY,
        FillSide.BUY,
    ]
    assert [fill.quantity for fill in result.fills] == [
        Decimal(5),
        Decimal(5),
        Decimal(4),
        Decimal(6),
    ]
    assert result.fills[-2].signal_at == at(DAY, 10, 3)
    assert result.fills[-2].timestamp == at(DAY, 10, 4)
    assert all(fill.price == Decimal(94) for fill in result.fills[-2:])
    trade = result.closed_trades[0]
    assert trade.gross_pnl == Decimal(60)
    assert trade.fees == Decimal(4)
    assert trade.net_pnl == Decimal(56)
    assert trade.exit_reason == "target_hit"
    assert result.daily_equity[-1].cash == Decimal(10056)
    assert result.daily_equity[-1].equity == Decimal(10056)


def test_open_short_is_marked_at_ask_and_proceeds_cannot_be_reused():
    data = make_data(
        [
            quote(at(DAY, 10, 1), bid="100", ask="100.2"),
            quote(at(DAY, 10, 2), bid="99", ask="101"),
            quote(at(DAY, 16), bid="99", ask="101"),
        ],
        [completed_bar(at(DAY, 10))],
    )
    strategy = technical(
        EntryDecision(Decimal(10), Decimal(105), Decimal(90), Direction.SHORT),
    )
    result = replay(data, strategy, config())

    assert len(result.fills) == 1
    assert result.fills[0].side is FillSide.SELL
    assert result.open_positions[0].direction is Direction.SHORT
    assert result.daily_equity[-1].cash == Decimal(11000)
    assert result.daily_equity[-1].equity == Decimal(9990)

    two_symbols = make_data(
        [
            quote(at(DAY, 10, 1), bid="100", ask="100.2", symbol="AAA"),
            quote(at(DAY, 10, 1), bid="100", ask="100.2", symbol="BBB"),
            quote(at(DAY, 16), bid="100", ask="100.2", symbol="AAA"),
            quote(at(DAY, 16), bid="100", ask="100.2", symbol="BBB"),
        ],
        [
            completed_bar(at(DAY, 10), symbol="AAA"),
            completed_bar(at(DAY, 10), symbol="BBB"),
        ],
    )
    decision = EntryDecision(Decimal(100), Decimal(105), Decimal(90), Direction.SHORT)
    capped = replay(two_symbols, technical(decision), config())
    assert len(capped.fills) == 1
    assert capped.fills[0].symbol == "AAA"


def test_partial_fills_carry_remainder_and_charge_every_fill():
    data = make_data(
        [
            quote(at(DAY, 10, 1), bid="99", ask="100", ask_size="5"),
            quote(at(DAY, 10, 2), bid="99", ask="100", ask_size="5"),
            quote(at(DAY, 10, 3), bid="110", ask="111"),
            quote(at(DAY, 10, 4), bid="110", ask="111", bid_size="4"),
            quote(at(DAY, 10, 5), bid="110", ask="111", bid_size="6"),
        ],
        [completed_bar(at(DAY, 10))],
    )
    strategy = technical(
        EntryDecision(Decimal(10), Decimal(95), Decimal(105)),
        decide_exit=target_exit,
    )
    result = replay(data, strategy, config(initial="1002", fee="1"))

    assert [fill.quantity for fill in result.fills] == [
        Decimal(5),
        Decimal(5),
        Decimal(4),
        Decimal(6),
    ]
    assert len(result.fills) == 4
    assert sum((fill.fee for fill in result.fills), Decimal(0)) == Decimal(4)
    trade = result.closed_trades[0]
    assert trade.gross_pnl == Decimal(1000) - Decimal(1000) + Decimal(100)
    assert trade.fees == Decimal(4)
    assert trade.net_pnl == Decimal(96)
    assert result.daily_equity[-1].cash == Decimal(1098)
    assert result.daily_equity[-1].equity == Decimal(1098)


def test_cash_capacity_prevents_leverage_and_open_fill_fees_are_counted():
    data = make_data(
        [
            quote(at(DAY, 10, 1), bid="99", ask="100"),
            quote(at(DAY, 10, 2), bid="99", ask="100"),
        ],
        [completed_bar(at(DAY, 10))],
    )
    result = replay(
        data,
        technical(EntryDecision(Decimal(10), Decimal(95), Decimal(110))),
        config(initial="501", fee="1"),
    )
    assert len(result.fills) == 1
    assert result.fills[0].quantity == Decimal(5)
    assert result.open_positions[0].quantity == Decimal(5)
    assert result.daily_equity[-1].cash == Decimal(0)
    assert result.daily_equity[-1].cash >= 0
    assert result.summary.total_fees == Decimal(1)


def test_bid_ask_and_adverse_slippage_are_used():
    data = make_data(
        [
            quote(at(DAY, 10, 1), bid="99", ask="100"),
            quote(at(DAY, 10, 2), bid="110", ask="112"),
            quote(at(DAY, 10, 3), bid="110", ask="112"),
        ],
        [completed_bar(at(DAY, 10))],
    )
    result = replay(
        data,
        technical(EntryDecision(Decimal(1), Decimal(90), Decimal(105)), target_exit),
        config(slippage="100"),
    )
    assert result.fills[0].price == Decimal("101.00")
    assert result.fills[1].price == Decimal("108.900")
    assert result.closed_trades[0].net_pnl == Decimal("7.900")


def test_missing_executable_quote_means_no_fill():
    data = make_data(
        [quote(at(DAY, 10), bid="99", ask="101", ask_size="0")],
        [completed_bar(at(DAY, 10))],
    )
    result = replay(data, technical(), config())
    assert result.fills == ()
    assert result.open_positions == ()
    assert any("without a fabricated fill" in issue for issue in result.issues)


def test_expired_pending_entry_does_not_suppress_later_valid_entry():
    data = make_data(
        [quote(at(DAY, 10, 7)), quote(at(DAY, 15, 59, 30))],
        [completed_bar(at(DAY, 10)), completed_bar(at(DAY, 10, 6))],
    )

    result = replay(data, ExpiringEntryStrategy(), config(benchmark="NONE"))

    assert len(result.fills) == 1
    fill = result.fills[0]
    assert fill.signal_at == at(DAY, 10, 6)
    assert fill.timestamp == at(DAY, 10, 7)
    assert fill.quantity == Decimal(1)
    assert any("expired unfilled entry E000001" in issue for issue in result.issues)
    assert not any("ignored duplicate entry" in issue for issue in result.issues)


def test_inactive_point_in_time_universe_blocks_entry():
    inactive = UniverseRecord(
        symbol="AAA",
        effective_from=datetime(2020, 1, 1, tzinfo=UTC),
        known_at=datetime(2020, 1, 1, tzinfo=UTC),
        active=False,
    )
    data = make_data(
        [quote(at(DAY, 10, 1))],
        [completed_bar(at(DAY, 10))],
        universe=[inactive],
    )
    result = replay(data, technical(), config())
    assert result.fills == ()
    assert any("outside point-in-time universe" in issue for issue in result.issues)


def test_marks_use_bid_for_longs_and_ask_for_shorts():
    sample = quote(at(DAY, 10), bid="99", ask="101")
    assert mark_price(Direction.LONG, sample) == Decimal(99)
    assert mark_price(Direction.SHORT, sample) == Decimal(101)


def test_stale_same_session_mark_invalidates_daily_equity():
    data = make_data(
        [
            quote(at(DAY, 10, 1), bid="99", ask="100"),
            quote(at(DAY, 10, 2), bid="98", ask="100"),
        ],
        [completed_bar(at(DAY, 10))],
    )
    result = replay(data, technical(), config(max_quote_age=60))

    assert len(result.fills) == 1
    point = result.daily_equity[-1]
    assert point.equity is None
    assert point.marked_symbols == ()
    assert point.missing_symbols == ("AAA",)
    assert result.summary.status == "invalid_data"
    assert any("stale quote" in error and "marks" in error for error in result.data_errors)


def test_benchmark_uses_only_post_start_quotes():
    data = make_data(
        [
            quote(at(DAY, 10), "49", "50", symbol="SPY"),
            quote(at(DAY, 13), "99", "100", symbol="SPY"),
            quote(at(DAY, 16), "100", "101", symbol="SPY"),
        ],
        [completed_bar(at(DAY, 16), symbol="SPY")],
    )

    result = replay(data, technical(), config(start=at(DAY, 12), benchmark="SPY"))

    assert result.benchmarks[0].daily[-1].equity == Decimal(10000)


def test_benchmark_split_preserves_value():
    tomorrow = DAY + timedelta(days=1)
    action = CorporateAction(
        symbol="SPY",
        kind="SPLIT",
        effective_at=at(tomorrow, 9),
        known_at=at(DAY, 8),
        value=Decimal(2),
    )
    data = make_data(
        [
            quote(at(DAY, 10), "99", "100", symbol="SPY"),
            quote(at(DAY, 16), "100", "101", symbol="SPY"),
            quote(at(tomorrow, 16), "50", "51", symbol="SPY"),
        ],
        [completed_bar(at(DAY, 16), symbol="SPY")],
        sessions=[session(DAY, "SPY"), session(tomorrow, "SPY")],
        actions=[action],
    )

    result = replay(data, technical(), config(end=at(tomorrow, 16), benchmark="SPY"))

    assert result.benchmarks[0].daily[-1].equity == Decimal(10000)


def intraday_benchmark_data(terminal="fresh"):
    day2 = DAY + timedelta(days=1)
    day3 = DAY + timedelta(days=2)
    cutoff = at(day3, 12)
    quotes = [
        quote(at(DAY, 10), "9.9", "10", symbol="SPY"),
        quote(at(DAY, 15, 59, 30), "10", "10.1", symbol="SPY"),
        quote(at(day2, 15, 59, 30), "10", "10.1", symbol="SPY"),
    ]
    if terminal == "fresh":
        quotes.append(quote(at(day3, 11, 59, 30), "20", "20.1", symbol="SPY"))
    elif terminal == "stale":
        quotes.append(quote(at(day3, 11, 58), "20", "20.1", symbol="SPY"))
    # A post-cutoff quote must never become the terminal mark.
    quotes.append(quote(at(day3, 12, 0, 1), "1000", "1001", symbol="SPY"))
    data = make_data(
        quotes,
        [completed_bar(at(DAY, 10), close="10", symbol="SPY")],
        sessions=[session(DAY, "SPY"), session(day2, "SPY"), session(day3, "SPY")],
    )
    return data, cutoff, at(day2, 16)


def test_benchmark_intraday_cutoff_uses_fresh_bid_without_adding_daily_point():
    data, cutoff, last_close = intraday_benchmark_data()

    result = replay(
        data,
        NoEntryStrategy(),
        config(start=at(DAY, 9), end=cutoff, initial="1000", benchmark="SPY"),
    )

    benchmark = result.benchmarks[0]
    assert benchmark.daily[-1].timestamp == last_close
    assert benchmark.daily[-1].equity == Decimal(1000)
    assert benchmark.total_return == pytest.approx(1.0)
    assert benchmark.status == "ok"


@pytest.mark.parametrize("terminal", ["stale", "missing"])
def test_benchmark_intraday_cutoff_is_unavailable_without_fresh_bid(terminal):
    data, cutoff, last_close = intraday_benchmark_data(terminal)

    result = replay(
        data,
        NoEntryStrategy(),
        config(start=at(DAY, 9), end=cutoff, initial="1000", benchmark="SPY"),
    )

    benchmark = result.benchmarks[0]
    assert benchmark.daily[-1].timestamp == last_close
    assert benchmark.daily[-1].equity == Decimal(1000)
    assert benchmark.total_return is None
    assert benchmark.status == "unavailable"


def test_benchmark_initial_day_dividend_follows_initial_purchase():
    dividend = CorporateAction(
        symbol="SPY",
        kind="CASH_DIVIDEND",
        effective_at=at(DAY, 11),
        known_at=at(DAY, 8),
        value=Decimal(1),
    )
    data = make_data(
        [
            quote(at(DAY, 10), "9.9", "10", symbol="SPY"),
            quote(at(DAY, 15, 59, 30), "10", "10.1", symbol="SPY"),
        ],
        [completed_bar(at(DAY, 10), close="10", symbol="SPY")],
        actions=[dividend],
    )

    result = replay(
        data,
        NoEntryStrategy(),
        config(initial="1000", benchmark="SPY"),
    )

    point = result.benchmarks[0].daily[-1]
    assert point.cash == Decimal(100)
    assert point.equity == Decimal(1100)
    assert result.benchmarks[0].total_return == pytest.approx(0.1)


def test_benchmark_partial_initial_fills_accumulate_on_later_quotes():
    data = make_data(
        [
            quote(at(DAY, 10), "9.9", "10", ask_size="1", symbol="SPY"),
            quote(at(DAY, 10, 1), "9.9", "10", ask_size="1000", symbol="SPY"),
            quote(at(DAY, 15, 59, 30), "20", "20.1", symbol="SPY"),
        ],
        [completed_bar(at(DAY, 10), close="10", symbol="SPY")],
    )

    result = replay(
        data,
        NoEntryStrategy(),
        config(initial="1000", benchmark="SPY"),
    )

    point = result.benchmarks[0].daily[-1]
    assert point.cash == Decimal(0)
    assert point.equity == Decimal(2000)
    assert result.benchmarks[0].total_return == pytest.approx(1.0)

    costed = replay(
        data,
        NoEntryStrategy(),
        config(initial="1000", fee="1", slippage="100", benchmark="SPY"),
    )
    costed_point = costed.benchmarks[0].daily[-1]
    expected_shares = Decimal(1) + Decimal("987.90") / Decimal("10.10")
    assert costed_point.cash == Decimal(0)
    assert costed_point.cash >= 0
    assert costed_point.equity == expected_shares * Decimal(20)


def test_flat_terminal_equity_includes_last_intraday_realized_loss():
    tomorrow = DAY + timedelta(days=1)
    data = make_data(
        [
            quote(at(DAY, 16), "100", "101"),
            quote(at(tomorrow, 10, 1), "99", "100"),
            quote(at(tomorrow, 10, 2), "90", "91"),
            quote(at(tomorrow, 10, 3), "89", "90"),
        ],
        [completed_bar(at(tomorrow, 10))],
        sessions=[session(), session(tomorrow)],
    )

    result = replay(data, technical(), config(end=at(tomorrow, 12)))

    assert result.summary.net_pnl == Decimal(-11)
    assert result.summary.final_equity == Decimal(9989)


def test_manifest_checksum_immutability_and_synthetic_rejection():
    original = quote(at(DAY, 10))
    data = make_data([original], [completed_bar(at(DAY, 10))])
    bad_manifest = with_source_checksum(data.manifest, "quotes", "0" * 64)
    with pytest.raises(ChecksumError):
        replace(data, manifest=bad_manifest)
    with pytest.raises(FrozenInstanceError):
        original.bid = Decimal(1)
    with pytest.raises(SyntheticDataError):
        replace(data.manifest, synthetic=True)


def spy_data(current_close="101"):
    previous_session = session(PREVIOUS_DAY, "SPY")
    current_session = session(DAY, "SPY")
    daily = completed_bar(
        previous_session.close_at,
        close="100",
        symbol="SPY",
        start=previous_session.open_at,
        timeframe="1d",
    )
    first_half = completed_bar(
        at(DAY, 10),
        close=current_close,
        symbol="SPY",
        start=at(DAY, 9, 30),
        timeframe="30m",
    )
    quotes = [
        quote(at(DAY, 15, 30), bid="199", ask="200", symbol="SPY"),
        quote(at(DAY, 15, 30, 1), bid="200.5", ask="201", symbol="SPY"),
        quote(at(DAY, 15, 59), bid="202", ask="203", symbol="SPY"),
        quote(at(DAY, 16), bid="204", ask="205", symbol="SPY"),
    ]
    return make_data(
        quotes,
        [daily, first_half],
        sessions=[previous_session, current_session],
    )


def test_spy_signal_entry_delay_close_exit_and_benchmark():
    result = replay(
        spy_data("101"),
        SPYIntradayMomentumStrategy(),
        config(benchmark="SPY"),
    )
    assert [fill.side for fill in result.fills] == [FillSide.BUY, FillSide.SELL]
    entry, exit_fill = result.fills
    assert entry.signal_at == at(DAY, 10)
    assert entry.timestamp == at(DAY, 15, 30, 1)
    assert entry.price == Decimal(201)
    assert entry.price != Decimal(200)
    assert exit_fill.reason == "regular_session_close"
    assert exit_fill.timestamp == at(DAY, 16)
    assert exit_fill.price == Decimal(204)
    assert result.closed_trades[0].net_pnl == Decimal(3)
    assert result.summary.status == "insufficient_sample"
    assert any("insufficient closed trades" in reason for reason in result.summary.reasons)
    assert not hasattr(result.summary, "passed")
    assert result.benchmarks[0].name == "SPY"
    assert result.benchmarks[0].daily[-1].equity > result.benchmarks[0].daily[0].cash
    repeated = replay(spy_data("101"), SPYIntradayMomentumStrategy(), config(benchmark="SPY"))
    assert repeated == result


def test_spy_non_positive_signal_does_not_enter():
    result = replay(spy_data("100"), SPYIntradayMomentumStrategy(), config())
    assert result.fills == ()
    assert result.closed_trades == ()


def test_spy_early_close_skips_impossible_frozen_entry_time():
    original = spy_data("101")
    sessions = (
        original.sessions[0],
        replace(original.sessions[1], close_at=at(DAY, 13)),
    )
    manifest = in_memory_manifest(
        "early-close",
        MANIFEST_TIME,
        quotes=original.quotes,
        bars=original.bars,
        sessions=sessions,
        corporate_actions=(),
        universe=original.universe,
    )
    data = MarketData(
        quotes=original.quotes,
        bars=original.bars,
        sessions=sessions,
        corporate_actions=(),
        universe=original.universe,
        manifest=manifest,
    )
    result = replay(data, SPYIntradayMomentumStrategy(), config())
    assert result.fills == ()
    assert result.closed_trades == ()


def test_spy_missing_post_entry_close_quote_is_invalid_not_fabricated():
    data = spy_data("101")
    quotes = tuple(item for item in data.quotes if item.timestamp <= at(DAY, 15, 30, 1))
    manifest = in_memory_manifest(
        "missing-close-quote",
        MANIFEST_TIME,
        quotes=quotes,
        bars=data.bars,
        sessions=data.sessions,
        corporate_actions=(),
        universe=data.universe,
    )
    broken = MarketData(
        quotes=quotes,
        bars=data.bars,
        sessions=data.sessions,
        corporate_actions=(),
        universe=data.universe,
        manifest=manifest,
    )
    result = replay(broken, SPYIntradayMomentumStrategy(), config())
    assert [fill.side for fill in result.fills] == [FillSide.BUY]
    assert result.closed_trades == ()
    assert result.summary.status == "invalid_data"
    assert result.daily_equity[-1].equity is None
    assert result.daily_equity[-1].missing_symbols == ("SPY",)
    assert any("no eligible post-entry bid/ask" in error for error in result.data_errors)
    assert any("stale quote" in error for error in result.data_errors)


def test_spy_close_exit_uses_fresh_quote_with_costs():
    data = spy_data("101")
    fresh_quotes = data.quotes[:-2] + (
        quote(at(DAY, 15, 59, 30), bid="202", ask="203", symbol="SPY"),
    )
    fresh = make_data(
        fresh_quotes,
        data.bars,
        sessions=data.sessions,
        universe=data.universe,
        dataset_id="fresh-close-quote",
    )
    result = replay(
        fresh,
        SPYIntradayMomentumStrategy(),
        config(max_quote_age=60, fee="1", slippage="100"),
    )

    assert [fill.side for fill in result.fills] == [FillSide.BUY, FillSide.SELL]
    assert result.fills[-1].timestamp == at(DAY, 15, 59, 30)
    assert result.fills[-1].price == Decimal("199.98")
    assert result.closed_trades[0].fees == Decimal(2)
    assert result.closed_trades[0].net_pnl == Decimal("-5.03")
    assert result.data_errors == ()


def test_spy_post_close_quote_cannot_fabricate_close_exit():
    data = spy_data("101")
    quotes = data.quotes[:-2] + (
        quote(at(DAY, 16, 0, 1), bid="999", ask="1000", symbol="SPY"),
    )
    post_close = make_data(
        quotes,
        data.bars,
        sessions=data.sessions,
        universe=data.universe,
        dataset_id="post-close-quote",
    )
    result = replay(
        post_close,
        SPYIntradayMomentumStrategy(),
        config(end=at(DAY, 16, 0, 1)),
    )

    assert [fill.side for fill in result.fills] == [FillSide.BUY]
    assert result.closed_trades == ()
    assert result.daily_equity[-1].equity is None
    assert result.summary.status == "invalid_data"
    assert result.data_errors


def test_spy_requires_actual_previous_regular_close():
    data = spy_data("101")
    previous_daily = data.bars[0]
    wrong_daily = replace(previous_daily, end=previous_daily.end - timedelta(minutes=1))
    bars = (wrong_daily, data.bars[1])
    sessions = data.sessions
    manifest = in_memory_manifest(
        "missing-previous-close",
        MANIFEST_TIME,
        quotes=data.quotes,
        bars=bars,
        sessions=sessions,
        corporate_actions=(),
        universe=data.universe,
    )
    broken = MarketData(
        quotes=data.quotes,
        bars=bars,
        sessions=sessions,
        corporate_actions=(),
        universe=data.universe,
        manifest=manifest,
    )
    with pytest.raises(MissingDataError, match="previous regular session"):
        replay(broken, SPYIntradayMomentumStrategy(), config())


def test_corporate_actions_adjust_position_and_credit_dividend():
    next_day = date(2024, 1, 3)
    actions = [
        CorporateAction(
            symbol="AAA",
            kind="SPLIT",
            effective_at=at(next_day, 9),
            known_at=at(DAY, 8),
            value=Decimal(2),
        ),
        CorporateAction(
            symbol="AAA",
            kind="CASH_DIVIDEND",
            effective_at=at(next_day, 9, 1),
            known_at=at(DAY, 8),
            value=Decimal("0.5"),
        ),
    ]
    data = make_data(
        [
            quote(at(DAY, 10, 1), bid="99.5", ask="100"),
            quote(at(DAY, 16), bid="100", ask="101"),
            quote(at(next_day, 16), bid="50", ask="51"),
        ],
        [completed_bar(at(DAY, 10))],
        sessions=[session(DAY), session(next_day)],
        actions=actions,
    )
    result = replay(
        data,
        technical(EntryDecision(Decimal(10), Decimal(95), Decimal(110))),
        config(end=at(next_day, 16)),
    )
    position = result.open_positions[0]
    assert position.quantity == Decimal(20)
    assert position.entry_price == Decimal(50)
    assert position.stop == Decimal("47.5")
    assert result.daily_equity[-1].cash == Decimal(9010)
    assert result.daily_equity[-1].equity == Decimal(10010)


def test_short_corporate_actions_adjust_position_and_charge_dividend():
    next_day = date(2024, 1, 3)
    actions = [
        CorporateAction(
            symbol="AAA",
            kind="SPLIT",
            effective_at=at(next_day, 9),
            known_at=at(DAY, 8),
            value=Decimal(2),
        ),
        CorporateAction(
            symbol="AAA",
            kind="CASH_DIVIDEND",
            effective_at=at(next_day, 9, 1),
            known_at=at(DAY, 8),
            value=Decimal("0.5"),
        ),
    ]
    data = make_data(
        [
            quote(at(DAY, 10, 1), bid="100", ask="100.5"),
            quote(at(DAY, 16), bid="99", ask="101"),
            quote(at(next_day, 16), bid="49", ask="51"),
        ],
        [completed_bar(at(DAY, 10))],
        sessions=[session(DAY), session(next_day)],
        actions=actions,
    )
    result = replay(
        data,
        technical(EntryDecision(Decimal(10), Decimal(105), Decimal(90), Direction.SHORT)),
        config(end=at(next_day, 16)),
    )
    position = result.open_positions[0]
    assert position.direction is Direction.SHORT
    assert position.quantity == Decimal(20)
    assert position.entry_price == Decimal(50)
    assert position.stop == Decimal("52.5")
    assert result.daily_equity[-1].cash == Decimal(10990)
    assert result.daily_equity[-1].equity == Decimal(9970)


def test_spy_benchmark_carries_partial_initial_allocation_to_later_quotes():
    next_day = date(2024, 1, 3)
    data = make_data(
        [
            quote(at(DAY, 16), bid="9.9", ask="10", ask_size="40", symbol="SPY"),
            quote(at(next_day, 16), bid="10", ask="10", ask_size="100", symbol="SPY"),
        ],
        [completed_bar(at(DAY, 10), symbol="SPY")],
        sessions=[session(DAY, "SPY"), session(next_day, "SPY")],
    )
    result = replay(
        data,
        technical(entry=lambda _bar, _history: None),
        config(initial="1000", end=at(next_day, 16), benchmark="SPY"),
    )
    benchmark = result.benchmarks[0]
    assert benchmark.daily[0].cash == Decimal(600)
    assert benchmark.daily[0].equity == Decimal(996)
    assert benchmark.daily[-1].cash == Decimal(0)
    assert benchmark.daily[-1].equity == Decimal(1000)


def test_spy_buy_and_hold_benchmark_receives_cash_dividend():
    next_day = date(2024, 1, 3)
    quotes = [
        quote(at(DAY, 16), bid="100", ask="101", symbol="SPY"),
        quote(at(next_day, 16), bid="100", ask="101", symbol="SPY"),
    ]
    dividend = CorporateAction(
        symbol="SPY",
        kind="CASH_DIVIDEND",
        effective_at=at(next_day, 9, 30),
        known_at=at(DAY, 12),
        value=Decimal("0.5"),
    )
    data = make_data(
        quotes,
        [completed_bar(at(DAY, 10), symbol="SPY")],
        sessions=[session(DAY, "SPY"), session(next_day, "SPY")],
        actions=[dividend],
    )
    result = replay(
        data,
        technical(entry=lambda _bar, _history: None),
        config(end=at(next_day, 16), benchmark="SPY"),
    )
    benchmark = result.benchmarks[0]
    # Buying at 101 and marking at 100 loses 99.0099...; the 0.50/share
    # dividend adds 49.50495... independently of that bid/ask cost.
    assert benchmark.daily[-1].equity == Decimal("9950.495049504950495049504950")
    assert benchmark.daily[-1].cash == Decimal("49.50495049504950495049504950")


def test_walk_forward_purge_embargo_sealed_holdout_and_lineage():
    data = make_data([quote(at(DAY, 10))], [completed_bar(at(DAY, 10))])
    holdout = seal_holdout(
        date(2022, 1, 1),
        date(2023, 1, 1),
        datetime(2021, 12, 1, tzinfo=UTC),
        data.manifest,
    )
    folds = generate_walk_forward_folds(
        date(2020, 1, 1),
        date(2022, 1, 1),
        holdout,
        purge_days=2,
        embargo_days=3,
    )
    assert folds
    first = folds[0]
    assert first.train_end == add_months(first.train_start, 12)
    assert first.validation_end == add_months(first.validation_start, 3)
    assert first.test_end == add_months(first.test_start, 3)
    assert (first.validation_start - first.train_end).days == 2
    assert (first.test_start - first.validation_end).days == 3
    assert all(fold.test_end <= holdout.start for fold in folds)
    assert holdout.verify()

    lineage = create_experiment_lineage(
        strategy_name="technical-core",
        strategy_version="1.0.0",
        created_at=datetime(2021, 12, 2, tzinfo=UTC),
        code_revision="deadbeef",
        manifest=data.manifest,
        config={"slippage_bps": "5", "fee_per_fill": "1"},
        folds=folds,
        holdout=holdout,
    )
    assert lineage.parent_experiment_id is None
    assert lineage.holdout_seal_sha256 == holdout.seal_sha256
    assert len(lineage.experiment_id) == 64

    contaminated = replace(holdout, start=first.test_end - timedelta(days=1))
    with pytest.raises(ResearchDataError):
        generate_walk_forward_folds(date(2020, 1, 1), date(2022, 1, 1), contaminated)


def test_summary_reports_metrics_and_meaningful_cagr():
    cfg = ReplayConfig(
        start=datetime(2023, 1, 1, tzinfo=UTC),
        end=datetime(2024, 1, 2, tzinfo=UTC),
        as_of=datetime(2024, 1, 2, tzinfo=UTC),
        minimum_trades=2,
        minimum_days=2,
    )

    def equity(day, value):
        return DailyEquity(
            session_date=day,
            timestamp=datetime.combine(day, time(16), tzinfo=UTC),
            cash=Decimal(value),
            equity=Decimal(value),
            marked_symbols=(),
            missing_symbols=(),
        )

    def trade(trade_id, net, gross=None, fees=0):
        gross = Decimal(net if gross is None else gross)
        fees = Decimal(fees)
        net = gross - fees
        return ClosedTrade(
            trade_id=trade_id,
            symbol="AAA",
            direction=Direction.LONG,
            quantity=Decimal(1),
            entry_price=Decimal(100),
            exit_price=Decimal(100) + gross,
            opened_at=datetime(2023, 1, 2, tzinfo=UTC),
            closed_at=datetime(2023, 1, 3, tzinfo=UTC),
            gross_pnl=gross,
            fees=fees,
            dividends=Decimal(0),
            net_pnl=net,
            exit_reason="test",
        )

    daily = (
        equity(date(2023, 1, 1), "100000"),
        equity(date(2023, 6, 1), "101000"),
        equity(date(2024, 1, 2), "99000"),
    )
    summary = summarize(cfg, daily, (trade("T1", "100"), trade("T2", "-50")))
    assert summary.status == "ok"
    assert summary.total_return == pytest.approx(-0.01)
    assert summary.cagr is not None
    assert summary.sharpe is not None
    assert summary.sortino is not None
    assert summary.profit_factor == 2.0
    assert summary.max_drawdown == pytest.approx(2000 / 101000)
    assert summary.trade_count == 2
    assert summary.net_expectancy == Decimal(25)
    assert summary.win_rate == 0.5
    assert summary.average_win == Decimal(100)
    assert summary.average_loss == Decimal(50)
    assert summary.payoff_ratio == 2.0
    assert summary.gross_pnl == Decimal(50)
    assert summary.net_pnl == Decimal(50)
    assert summary.fees_to_gross_profit == 0.0

    costed = summarize(
        cfg,
        daily,
        (
            trade("T3", "100", gross="110", fees="10"),
            trade("T4", "-50", gross="-40", fees="10"),
        ),
    )
    assert costed.total_fees == Decimal(20)
    assert costed.fees_to_gross_profit == pytest.approx(20 / 110)
    assert costed.gross_pnl == Decimal(70)
    assert costed.net_pnl == Decimal(50)
    assert costed.net_expectancy == Decimal(25)


def test_open_position_terminal_equity_rejects_stale_prior_close_mark():
    cutoff = datetime(2024, 1, 2, 12, tzinfo=UTC)
    cfg = ReplayConfig(
        start=datetime(2024, 1, 1, tzinfo=UTC),
        end=cutoff,
        as_of=cutoff,
        minimum_trades=1,
        minimum_days=2,
    )
    daily = (
        DailyEquity(
            session_date=date(2024, 1, 1),
            timestamp=datetime(2024, 1, 1, 21, tzinfo=UTC),
            cash=Decimal(10000),
            equity=Decimal(9999),
            marked_symbols=("AAA",),
            missing_symbols=(),
        ),
    )

    summary = summarize(
        cfg,
        daily,
        (),
        fills=(),
        terminal_cash=Decimal(9950),
        terminal_open_positions=True,
    )

    assert summary.final_equity is None
    assert summary.total_return is None
    assert "terminal equity requires fresh marks for open positions" in summary.reasons


def _json_value(value):
    if isinstance(value, (Decimal, datetime, date)):
        return value.isoformat() if hasattr(value, "isoformat") else str(value)
    raise TypeError(type(value))


def test_local_json_csv_manifest_loader_and_tamper_detection(tmp_path):
    data = make_data([quote(at(DAY, 10, 1))], [completed_bar(at(DAY, 10))])
    collections = {
        "quotes": data.quotes,
        "bars": data.bars,
        "sessions": data.sessions,
        "corporate_actions": data.corporate_actions,
        "universe": data.universe,
    }
    files = {}
    for kind, records in collections.items():
        if kind == "quotes":
            path = tmp_path / "quotes.csv"
            names = ["symbol", "timestamp", "bid", "ask", "bid_size", "ask_size"]
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=names)
                writer.writeheader()
                for record in records:
                    writer.writerow({name: getattr(record, name) for name in names})
        else:
            path = tmp_path / f"{kind}.json"
            rows = []
            for record in records:
                rows.append(
                    {field: getattr(record, field) for field in record.__dataclass_fields__}
                )
            path.write_text(json.dumps(rows, default=_json_value), encoding="utf-8")
        files[kind] = {
            "path": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "record_count": len(records),
        }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "dataset_id": "local-loader-fixture",
                "created_at": MANIFEST_TIME,
                "synthetic": False,
                "files": files,
            },
            default=_json_value,
        ),
        encoding="utf-8",
    )
    loaded = load_market_data(manifest_path)
    assert loaded.quotes == data.quotes
    assert loaded.bars == data.bars
    assert (
        loaded.manifest.source_manifest_sha256
        == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    )

    (tmp_path / "quotes.csv").write_text("tampered", encoding="utf-8")
    with pytest.raises(ChecksumError):
        load_market_data(manifest_path)


def test_research_package_has_no_live_order_or_network_imports():
    banned_roots = {
        "alpaca",
        "httpx",
        "requests",
        "socket",
        "urllib",
        "src.agents",
        "src.markets",
    }
    for path in Path("src/research").rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert "ExecuteAgent" not in source
        assert "AlpacaAdapter" not in source
        assert "submit_order" not in source
        tree = ast.parse(source)
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported.append(node.module)
        for module in imported:
            assert not any(
                module == root or module.startswith(root + ".") for root in banned_roots
            ), (
                path,
                module,
            )


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_replay_requires_strict_positive_integer_quote_age(value):
    with pytest.raises(ResearchDataError, match="max_quote_age_seconds"):
        replace(config(), max_quote_age_seconds=value)


def test_replay_rejects_end_after_as_of():
    with pytest.raises(LookaheadError):
        ReplayConfig(
            start=at(DAY, 9),
            end=at(DAY, 16),
            as_of=at(DAY, 15),
        )
