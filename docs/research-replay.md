# Offline research replay

`src/research/` is an isolated, deterministic US-equity event replay. It is not
connected to the application runtime. It has no network client, broker adapter,
order endpoint, database access, or live `ExecuteAgent`/`AlpacaAdapter` import.
Calling `replay()` only reads immutable local records and returns immutable
results; it never submits an order.

See `docs/research-spy-10y.md` for the separate resumable Alpaca SIP ingestion,
chronological logistic-filter training, and one-shot terminal-holdout workflow.

The package does **not** include a market dataset or performance claim. Small
price fixtures in `tests/test_research_replay.py` test execution mechanics only
and are not research evidence. Experiments require authentic local data with
explicit non-synthetic source metadata. A checksum establishes integrity, not
the truth or completeness of a source.

## Local data and manifests

The immutable record types are:

- `Quote`: timestamped bid, ask, bid size, and ask size;
- `Bar`: start/end timestamps, OHLCV, and timeframe (a bar is visible only at
  its end);
- `TradingSession`: regular open/close and `known_at`;
- `CorporateAction`: point-in-time `SPLIT` or `CASH_DIVIDEND` records;
- `UniverseRecord`: effective membership intervals and `known_at`.

All timestamps must be timezone-aware. Prices and quantities are `Decimal`.
Duplicate quotes, bars, or sessions are rejected. Quotes, bars, sessions, and
universe records are required; corporate actions may be an explicitly
checksummed empty collection. Quote/bar symbols must have session and universe
records.

`load_market_data()` accepts a JSON manifest whose record files are local JSON
or CSV. Every listed file is hashed before parsing. Paths cannot leave the
manifest directory or use HTTP(S).

```json
{
  "dataset_id": "us-equities-2024-v1",
  "created_at": "2025-01-02T00:00:00+00:00",
  "synthetic": false,
  "files": {
    "quotes": {"path": "quotes.csv", "sha256": "<64 hex chars>", "record_count": 123},
    "bars": {"path": "bars.json", "sha256": "<64 hex chars>", "record_count": 20},
    "sessions": {"path": "sessions.json", "sha256": "<64 hex chars>", "record_count": 2},
    "corporate_actions": {"path": "actions.json", "sha256": "<64 hex chars>", "record_count": 0},
    "universe": {"path": "universe.json", "sha256": "<64 hex chars>", "record_count": 2}
  }
}
```

After file verification, the loader also creates a canonical record checksum.
`in_memory_manifest()` provides the same canonical integrity checks for local
record tuples. Any manifest or record declaring `synthetic: true` is rejected.
Missing manifest collections, malformed records, checksum changes, and missing
required collections fail loudly. A merely absent later executable quote does
not invent a fill: the intent remains open or expires and the result records an
issue.

## Event and execution semantics

Events are ordered deterministically by timestamp, then corporate action,
completed bar, quote, and session close. `ReplayConfig` requires explicit
`start`, `end`, and `as_of` timestamps; `end > as_of` is rejected and records
after the cutoff cannot execute.

1. A strategy sees only bars with `end <= event timestamp`.
2. Ordinary entry and exit intents fill on a quote strictly later than the
   signal, and at/after the intent's `not_before`. A signal bar's close and a
   quote at the signal timestamp are never entry fills.
3. Buys execute from the quoted ask; sells execute from the quoted bid. A LONG
   entry buys and its exit sells; a SHORT entry sells and its exit buys. Optional
   adverse slippage is `ask * (1 + bps/10000)` for buys and
   `bid * (1 - bps/10000)` for sells. Every fill retains the original quote bid
   and ask for audit.
4. Fill size is capped by the executable-side quoted size. Entries are also
   capped by available cash after their per-fill fee. Short-sale proceeds and an
   equal amount of collateral remain reserved, so proceeds cannot be recycled
   into leveraged exposure. Unfilled quantity carries to later eligible quotes.
   Entry remainders expire at the signal session close; stop remainders can carry
   into the next regular session. Fees apply to every actual partial fill.
5. The portfolio supports LONG and SHORT round trips and cannot leverage.
   Entries outside the point-in-time universe do not execute. There is no
   same-bar forced liquidation or fabricated end-of-test price.
6. A LONG stop triggers from the current quote's **bid** and fills at the next
   executable bid. A SHORT stop triggers from the **ask** and covers at the next
   executable ask. Neither fills at the stop or trigger price, preserving gap
   losses in both directions.
7. Only regular-session quotes are executable. Longs are marked at bid and shorts
   at ask; short market value is a liability in daily equity.

Splits adjust open quantity and per-share levels. Cash dividends accrue to a LONG
round trip and are charged to a SHORT round trip. Closed-trade net PnL includes
entry/exit fees and dividends. Daily equity uses same-session executable-side
marks, not stale marks. Missing position marks or required close quotes produce
`invalid_data`, not a fabricated equity value.

### Scheduled regular-close exits

A strategy can request `exit_at_session_close` when it enters. This is a
pre-scheduled market-on-close-style intention, not a decision made after seeing
the closing price. At the known session close the engine uses the last eligible
regular quote at/before 16:00 ET and sells a LONG at its bid or covers a SHORT at
its ask. If there is no eligible quote after entry, or executable-side quoted size
cannot complete the exit, the residual is not filled and the result is marked
`invalid_data`. A stop exit supersedes this scheduled close and follows the normal
next-quote rule.

## Frozen strategies

### A. Completed-bar technical core

`TechnicalCoreStrategy` requires two fixed callables:

- `entry(current_completed_bar, completed_history) -> EntryDecision | None`;
- the full production monitor-compatible `decide_exit(**kwargs)`.

The entry callback receives no quotes and no incomplete/future bars. Direction,
stop, and target levels are fixed in `EntryDecision`; actual fills validate their
side-aware ordering against the execution price. The exit callback receives the
current LONG bid or SHORT ask, actual volume-weighted entry, running favorable
peak, actual open time, and current timestamp.

The application's actual `src.agents.monitor.decide_exit` is pure, but its module
also imports the live Alpaca adapter. Consequently the isolated research package
does not import it. Production-style replays must use
`src.replay_composition.production_technical_strategy(entry)` at the application
boundary. That factory explicitly injects the actual production function,
`TARGET_MIN_HOLD_SECONDS`, and `STRATEGY_VERSION`; a stops/targets-only substitute
or omitted exit evaluator is rejected. The replay engine still receives only
immutable local records and has no broker or network capability. There is no
parameter search.

### B. SPY first/last-half-hour momentum

`SPYIntradayMomentumStrategy` is a frozen long-only implementation of the
published first/last-half-hour intraday-momentum family (see Gao, Han, Li, and
Zhou, *Market Intraday Momentum*, 2018), using the exact signal variant required
for this replay:

- require an exact completed daily bar for the previous regular session and a
  completed 09:30-10:00 ET 30-minute bar;
- compute the return from previous regular close to the 10:00 bar close;
- if and only if that return is positive, create a one-share-long intent;
- enter at the first executable SPY ask at/after **15:30:01 ET**, never the
  10:00 signal close or a 15:30:00 quote;
- skip early-close sessions where that frozen entry time does not exist rather
  than moving the entry to a different time;
- schedule the regular-close exit at entry and use the last eligible bid at or
  before 16:00 ET.

Negative and zero signals do not become shorts. Quantity controls sizing only;
there is no optimized lookback, threshold, entry offset, or parameter sweep.

## Results and benchmarks

`ReplayResult` includes every fill, closed round trip, daily equity point, open
position, issue, data error, benchmark, and dataset/strategy identifiers.

Summary fields are:

- total return, and CAGR only when at least 365 elapsed days and positive equity make it meaningful;
- annualized Sharpe and zero-target Sortino from daily returns (`sqrt(252)`), otherwise `None`;
- profit factor from net closed-trade PnL, `None` when there are no losses;
- maximum drawdown from complete daily equity observations;
- net expectancy per closed trade, win rate, average net win/loss, and payoff ratio;
- gross and net closed-trade PnL, closed-trade count, total fill fees, and closed-trade fees as a fraction of positive gross trade PnL.

Expectancy and PnL are after modeled entry/exit fees and include dividends where applicable. Bid/ask spread and configured adverse slippage are embedded in execution prices. These statistics describe only the supplied replay; they are not calibrated probabilities or evidence of future profitability.

The default minimum sample is 30 closed trades and 252 complete daily
observations. Small samples return `status: "insufficient_sample"` with reasons;
there is no automatic pass flag. Missing marks/required exits return
`invalid_data`. `"ok"` means only that minimum data/sample checks were met, not
that a strategy is profitable or deployable.

`benchmark="CASH"` reports unchanged initial cash. `benchmark="SPY"` models an
offline buy-and-hold allocation using actual SPY asks, quoted capacity, costs,
cash residual, daily bids, splits, and cash dividends. Missing SPY marks make the
benchmark sample insufficient. `benchmark="NONE"` disables benchmarks.

## Walk-forward and lineage

`generate_walk_forward_folds()` creates rolling half-open windows:

- 12 months train;
- a configurable calendar-day purge gap (default one day);
- 3 months validation;
- a configurable calendar-day embargo gap (default one day);
- 3 months test;
- roll forward by 3 months and repeat within the development interval.

Each fold is chronological and carries its purge/embargo values. The separately
sealed terminal holdout can never appear in any generated fold. `seal_holdout()`
binds holdout dates, seal time, and the data-manifest fingerprint into immutable
metadata. This is a tamper-evident research convention, not an access-control
boundary.

`create_experiment_lineage()` records deterministic experiment ID, optional
parent ID, strategy name/version, explicit creation time, code revision, data
manifest fingerprint, frozen config digest, fold digest, and holdout seal. No
wall-clock defaults or random IDs are used.

## Focused verification

Run only the isolated tests:

```bash
python -m pytest tests/test_research_replay.py -q
```

The tests cover completed-bar visibility, future-cutoff rejection, next-quote
entries, bid/ask and adverse slippage, LONG/SHORT gap stops and marks, short
collateral limits, partial remainders and costs, missing quotes, universe
membership, corporate actions, immutable checksums,
JSON/CSV tampering, SPY timing and signal rules, benchmarks, insufficient-sample
status, summary statistics, fold purge/embargo and sealed holdouts, and static
absence of live order/network imports.
