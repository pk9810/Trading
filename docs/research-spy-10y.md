# Ten-year SPY offline study

This is a separate offline research workflow, not LLM weight training and not a
production strategy update. It never imports the live broker adapter, submits an
order, writes the runtime database, or calls `persist_rules()`. Alpaca credentials
are used only for historical GET requests. Callosum is not used.

## Scope and immutable data

The default interval is **2016-12-18 through 2026-12-18, end-exclusive**, so the
current incomplete session is excluded. The fixed single-asset SPY universe avoids
constructing a historical stock universe from today's index constituents. It is
not a full-market or constituent-level study.

The ingestion utility downloads:

- raw (not backward-adjusted) SIP daily and 30-minute SPY bars;
- the Alpaca regular-session calendar;
- SPY cash-dividend and split records;
- the first usable SIP quote in the one-minute window after 15:30:01 ET on each
  positive-signal, full-length session;
- the last usable SIP quote in the final ten seconds of every regular session,
  with a five-minute lookback only when that primary window has no usable quote.

Early-close sessions have no 15:30 entry and are skipped by the frozen entry
rule. Their close quotes remain available for marks and the benchmark. Every
five-minute close fallback date is listed in the manifest. If both windows are
empty on a non-entry session, the date is listed as `missing_close_sessions`
instead of receiving a fabricated mark. A missing close on a positive-entry
session still fails finalization. Any position exit or benchmark mark that later
requires a missing quote remains invalid/insufficient. This is a purpose-built
execution dataset, not a complete historical quote archive.

Every successful HTTP response is stored in an immutable envelope with its URL,
non-secret query parameters, retrieval timestamp, response headers, exact response
bytes, and SHA-256 digest. Existing envelopes are verified and reused on resume;
nothing is silently overwritten. `raw-index.json` binds all envelopes to the
normalized dataset. `manifest.json` binds every normalized record file and is then
verified again through `load_market_data()`. Data and experiment outputs remain
under ignored `.local/research/` storage.

```bash
python -m src.learning.alpaca_research_data \
  --start 2016-12-18 --end 2026-12-18 \
  --concurrency 8 --requests-per-minute 190
```

The client retries rate-limit and server responses and stays below Alpaca's
200-request/minute limit. A rerun resumes completed requests without network
access for those envelopes. Missing bars or required quotes fail finalization
rather than being replaced with synthetic prices.

### Visibility conventions and limitations

Alpaca does not provide calendar publication timestamps or guaranteed corporate-
action creation timestamps. The manifest therefore records explicit conventions:

- session `known_at` is 365 days before the regular open;
- corporate actions become visible at their ex-date regular open and are used for
  accounting, never as model features;
- the fixed SPY universe is declared at dataset start.

These are research visibility conventions, not claims about vendor publication
lineage. Quote timestamps are normalized to Python microsecond precision while
raw nanosecond strings remain in the envelopes. Checksums establish local
integrity, not vendor correctness or completeness.

## Model and walk-forward protocol

The baseline is the existing frozen long-only SPY first/last-half-hour momentum
rule. A positive previous-close-to-10:00 return enters at the first executable ask
at/after 15:30:01 ET and exits at the closing bid. One adverse basis point of
slippage is applied to each side. No stop-price, close-price, or mid-price fills
are invented.

The learned variant adds only a dependency-free, L2-regularized logistic filter.
Its features are all visible by 10:00 ET:

1. previous close to 10:00 return;
2. overnight gap return;
3. first-half-hour body return;
4. first-half-hour range fraction;
5. previous daily return;
6. previous daily range fraction;
7. previous five-session root-mean-square daily-return volatility;
8. current first-half-hour volume log-ratio to the prior 20 sessions.

The binary label is whether the actual ask-to-bid return after slippage is
positive. At least 20 prior first-half-hour bars and six prior daily bars are
required, so warmup sessions are not training examples.

Development uses the existing rolling 12-month train, one-day purge, three-month
validation, one-day embargo, and three-month test folds. For each fold, L2 values
`(0.1, 1, 10)` and probability thresholds `(0, .45, .50, .55, .60, .65)` are
considered. A candidate needs at least ten validation trades. Selection maximizes
validation mean cost-adjusted return minus one standard error. Test data plays no
role in fitting or selection. Fold reports retain fills, trades, daily equity,
data errors, and the selected model.

The terminal **2024-12-18 through 2026-12-18, end-exclusive** holdout is sealed
before development training. Its final model uses only a pre-holdout 12-month
train and three-month validation interval. Development and evaluation are
separate commands:

```bash
python -m src.learning.spy_walkforward prepare \
  --manifest .local/research/alpaca-spy-20161218-20261218-sip-v1/manifest.json

python -m src.learning.spy_walkforward evaluate-holdout \
  --experiment .local/research/experiments/EXPERIMENT_ID
```

A persistent holdout seal and evaluation ledger prevent a changed experiment from
silently reusing the same terminal holdout. Source and dataset digests are checked
again before evaluation. The SPY buy-and-hold benchmark uses actual quoted asks
and bids, quoted capacity, slippage, and cash dividends.

## Interpretation

`insufficient_sample` and `insufficient_evidence` are explicit outcomes. A summary
status of `ok` means only that minimum trade/day counts were met. Development
trade aggregation is not a compounded portfolio return. One sealed study cannot
prove durable profitability, production parity, or deployment suitability.

All experiment reports set `deployment_eligible=false`. No learned coefficient,
threshold, or report is automatically loaded by the worker. The existing
`src/learning/train.py` hourly study is not used here: its 5,000-bar cap and
bar-extreme stop/target assumptions are not adequate evidence for this purpose.
