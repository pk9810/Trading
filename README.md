# AI Trader

Multi-agent US-equity trading system with Kimi analysis, an investment committee, deterministic risk controls, and evidence-only post-trade learning.

> **Safe execution default:** `ORDER_SUBMISSION_ENABLED=false`. The worker persists
> shadow execution intents but submits no new entry orders. `TRADING_MODE=paper` and
> `ALPACA_PAPER=true` remain mandatory; this release never enables live trading.
> Reconciliation and risk-reducing exits for pre-existing paper positions remain active.
> Order submission requires a separately reviewed paper-parity release.

## Architecture

See [docs/architecture.md](docs/architecture.md) for component, sequence, model-boundary, budget, and learning diagrams.

Agents communicate through a Redis event bus:

```text
SCAN → ANALYZE → ANALYSTS → BACKTEST → RISK → COMMITTEE → EXECUTE → MONITOR → LEARN
```

| Agent | Role |
|-------|------|
| **Research** | Scans eligible US equities through Alpaca's holiday-aware 24/5 sessions |
| **Analyze** | Fixed five-factor scoring and stop/target construction |
| **Analyst panel** | Deterministic desk drafts with optional Kimi enrichment |
| **Backtest** | Real historical OHLCV/chronology integrity only; no performance estimate |
| **Risk** | Persistent daily-risk reservations plus hard exposure, sizing, and position-count gates |
| **Committee** | Immediate-only Kimi GO / NO-GO with explicit entry confirmation inside the approved risk envelope |
| **Execute** | Fresh-quote enforcement and durable shadow intents by default; recoverable paper execution only when separately enabled |
| **Monitor** | Actual-fill reconciliation plus deterministic exits using fresh executable-side quotes |
| **Learn** | Kimi trade journals, KPI updates, and non-binding history |

## Quick Start

### Prerequisites

- Python 3.12+
- Docker and Docker Compose
- Alpaca credentials
- A Callosum tenant key with access to the configured Kimi model

### Configure

```bash
cp .env.example .env
# Add ALPACA_API_KEY, ALPACA_SECRET_KEY, and CALLOSUM_API_KEY to .env.
```

Never commit `.env`. The committee requires working Kimi access; missing credentials, provider failures, empty or invalid responses, spend-cap stops, and unconfirmed conditional approvals all produce `NO_GO`.

### Run with Docker Compose

```bash
docker compose up --build
```

This starts the trading worker, dashboard, PostgreSQL, and Redis. The dashboard is available at <http://localhost:8000/dashboard>. With the default shadow configuration, the worker submits no new entries; `/health` reports `"execution_mode":"shadow"` and `"order_submission_enabled":false`. Existing-position reconciliation and protective exits remain active.

### Local development

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Start PostgreSQL and Redis locally, then run:
python scripts/start-paper-worker.py
uvicorn src.api.app:app --reload
```

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `CALLOSUM_API_KEY` | — | Callosum tenant key for analysts, committee, and journals |
| `CALLOSUM_BASE_URL` | `https://api.callosum.ai/v1` | OpenAI-compatible Callosum API base URL |
| `KIMI_TIMEOUT_SECONDS` | `75` | Per-call timeout; calls are not automatically retried |
| `KIMI_REASONING_EFFORT` | `low` | K3 reasoning effort; reasoning and final JSON share the completion budget |
| `LLM_ANALYST_MODEL` | `kimi-k3.1:nvidia-b300` | Model ID for analyst enrichment |
| `LLM_COMMITTEE_MODEL` | `kimi-k3.1:nvidia-b300` | Model ID for committee decisions |
| `LLM_LEARN_MODEL` | `kimi-k3.1:nvidia-b300` | Model ID for post-trade journals |
| `LLM_MONTHLY_CAP_USD` | `0` | Application-side monthly estimate cap; `0` disables the cap, while a positive value enables it. Usage tracking remains enabled |
| `ALPACA_API_KEY` | — | Alpaca market data and trading key |
| `ALPACA_SECRET_KEY` | — | Alpaca secret key |
| `ALPACA_PAPER` | `true` | Use Alpaca paper trading |
| `DATABASE_URL` | local PostgreSQL | Async SQLAlchemy database URL |
| `REDIS_URL` | local Redis | Redis event-bus URL |
| `TRADING_MODE` | `paper` | Documented deployments are paper-only; the worker launcher refuses live mode |
| `ORDER_SUBMISSION_ENABLED` | `false` | Persist shadow intents without new entries; separate review required before paper submission |
| `STRATEGY_VERSION` | `score-55-65-paper-v1` | Lineage recorded with execution/trade configuration |
| `FLAG_SCORE_THRESHOLD` | `55` | Minimum composite score for analyst review in the paper experiment |
| `TOP_SETUP_SCORE_THRESHOLD` | `65` | Minimum composite score for historical validation in the paper experiment |
| `QUOTE_MAX_AGE_SECONDS` | `900` | Maximum quote age, additionally capped at 15 minutes |
| `MONITOR_MAX_SPREAD_PCT` | `1.0` | Maximum bid/ask spread for quote-driven software exits; wider quotes cannot cancel protection or trigger exits |
| `SCAN_INTERVAL` | `30` | Delay between full-universe snapshot scans; snapshots use 100-symbol batches |
| `RISK_PER_TRADE` | `0.01` | Maximum risk per trade |
| `DAILY_RISK_LIMIT` | `0.03` | Daily risk budget |
| `DAILY_REALIZED_LOSS_LIMIT` | `0.03` | Persistent daily realized-loss entry circuit breaker |
| `DAILY_EQUITY_DRAWDOWN_LIMIT` | `0.03` | Persistent daily equity-drawdown entry circuit breaker |
| `MAX_EXPOSURE` | `0.05` | Maximum total exposure |
| `MIN_RISK_REWARD` | `1.5` | Minimum reward-to-risk ratio |
| `MIN_STOP_PCT` | `0.015` | Fixed minimum stop distance |
| `TARGET_MIN_HOLD_SECONDS` | `600` | Fixed minimum hold before a profitable target exit |
| `MAX_ENTRY_SLIPPAGE_PCT` | `0.5` | Maximum adverse entry-versus-setup difference in every session |
| `EXTENDED_HOURS_ENTRIES_ENABLED` | `false` | Extended-hours entries require a separately reviewed protection release |
| `EXTENDED_MAX_ENTRY_SLIPPAGE_PCT` | `0.5` | Additional legacy extended-hours slippage ceiling |

See `.env.example` for all scan, risk, execution, and scheduler settings. The source defaults remain conservative; the explicitly reviewed production paper deployment sets `RISK_PER_TRADE=0.0125`, `DAILY_RISK_LIMIT=0.03`, `MAX_EXPOSURE=0.075`, and `MAX_POSITION_EXPOSURE=0.03`. These limits affect new risk assessments only and never resize an existing position or rewrite its stop/target retroactively.

### Candidate coverage

Each full-universe snapshot scan publishes at most `SCAN_MAX_FLAGGED` candidates, with a default and enforced maximum of 200. Cooldown filtering and explicitly stale snapshot-activity deferral happen before that cap, so recently analyzed leaders and names with previous-session minute bars cannot consume useful slots. Up to 195 slots prioritize eligible movers and 5 are reserved for other snapshot-eligible symbols; unused mover capacity backfills the rotation without exceeding 200 total. Never-published symbols are prioritized over repeats, then the longest-waiting symbols, with mover strength as the tie-breaker so near-movers precede arbitrary flat names. Each published symbol keeps its 10-minute cooldown, and AnalyzeAgent still performs the authoritative hourly-bar freshness check. Alpaca data-response rate headers can lower the actual candidate count to preserve capacity for the next snapshot scan and 20 downstream data requests; the live budget can never raise the 200-candidate hard cap. The paper experiment uses 55/65 score gates under the distinct `score-55-65-paper-v1` lineage; freshness, risk, committee, and execution rules are unchanged. Lower scores increase downstream evaluation coverage but do not guarantee order submission.

Trend, momentum, and volume scoring use mirrored LONG/SHORT rules, including bearish EMA/MA alignment, pullbacks, MACD direction, candle/divergence penalties, and money-flow interpretation. Only a confirmed non-choppy directional structure with an eligible entry can advance. Range, choppy, or excessively extended structures remain visible as `no_setup` even when their numerical component total exceeds 55; they are not relabeled as contrarian SHORTs. This structure requirement does not change the 55/65 thresholds or any downstream risk, committee, or execution control.

`/api/analysis-feed` reports the latest timestamped score and data-rejection records, including whether each candidate came from mover selection or universe rotation. `/api/decision-feed` exposes durable historical-integrity, risk, committee, and execution decisions with their reasons; it supports `limit` and optional `symbol` filters for read-only diagnosis without inferring outcomes from score alone. The dashboard's **Research Analysis** tab uses `/api/research-analysis` to show actual open and closed paper fills with long/short direction, entry and exit prices, original and remaining quantities, status, and UTC entry and exit times; company names are best-effort broker metadata and committee proposals are never presented as fills. Open trades leave exit fields unavailable until an actual exit is recorded. Closed trades also show aggregate net realized P/L after fees and that net result per original executed unit; open or unrecorded P/L is shown as unavailable rather than estimated or replaced with zero.

## 24/5 sessions and execution

The Alpaca adapter uses Alpaca's actual trading calendar rather than a weekday-only clock. It refreshes the cached calendar every six hours when available and fails closed when no usable calendar covers the current date.

- **Overnight:** 20:00–04:00 ET on the evening before an Alpaca trade date. This normally means Sunday through Thursday evenings. The session before a full market holiday is suppressed; trading can resume on the holiday evening when the next day trades.
- **Pre-market:** 04:00 ET until the calendar's regular open, normally 09:30.
- **Regular:** the calendar's actual open and close, including early closes.
- **After-hours:** regular close until 20:00 ET on full trading days only. Half-days have no after-hours session. Alpaca's documented half-day exception still runs the full overnight session, including the Friday after US Thanksgiving; an ordinary Friday night and the rest of the weekend remain closed.
- **Market data:** latest quotes and snapshots use `feed=overnight` overnight and `feed=iex` otherwise. Historical bars remain on IEX. The free overnight feed provides real-time indicative quotes and delayed trades, so extended-session decisions use bid/ask rather than the delayed last trade. Quotes older than 15 minutes, materially future-dated quotes, crossed markets, and invalid prices are rejected. The monitor independently rejects bid/ask spreads wider than `MONITOR_MAX_SPREAD_PCT` (default 1%) before any software exit decision, uses the bid for LONG exits and ask for SHORT exits, and leaves broker-native protection untouched when a quote is rejected.

When paper submission is separately enabled, regular-session entries use a marketable limit derived from the current ask for longs or bid for shorts, with an Alpaca-attached protective stop. `MAX_ENTRY_SLIPPAGE_PCT` bounds adverse entry-versus-setup slippage in every session. Extended-hours entries are disabled by default and remain disabled in the reviewed deployment. Any separate future extended-hours release must retain limit-only orders, the stricter legacy slippage ceiling, and current overnight asset eligibility/halt checks.

Entries are polled briefly and unfilled remainders are explicitly canceled because Alpaca `day` orders otherwise carry into later sessions. A terminal partial fill creates a trade only for its actual filled quantity and average price. Ambiguous submission or cancellation outcomes quarantine the affected symbol and block new entries; cleanup requires exact client-order and fill evidence and never liquidates an unrelated or ambiguous whole-symbol position. Post-submission timeouts, server errors, conflicts, and rate limits are ambiguous rather than clean rejections: their risk remains reserved until client-order-ID recovery establishes the outcome.

**Extended-hours positions do not have broker-attached stops.** Existing extended-hours positions retain software-side protection using fresh quotes and limit exits even though new extended-hours entries are disabled. Regular-session positions keep their broker-attached stop. After a fill, execution makes up to three protection reads over one second because Alpaca can activate the already-submitted stop leg just after returning the parent fill. If exact owned protection cannot be confirmed, execution attempts an owned-position cleanup and records an unresolved incident rather than retrying the entry or flattening an ambiguous symbol. Reconciliation verifies stop quantity and price after partial/external exits, and a failed or partial regular close restores the captured stop for the remaining broker quantity; unresolved protection remains visibly in `reconcile`. Wide, invalid, or stale quotes never trigger software exits or cancel broker-native protection. A 60-second monitoring loop, halt, gap, closed session, stale feed, or unfilled limit can delay or prevent an exit, so software and broker protection are not guarantees against loss.

Protection-cleanup PnL remains in the authoritative trade ledger, but `protection_failed` is operational evidence rather than a setup win/loss and is excluded from adaptive chart/setup aggregates. Trade journals are updated idempotently by trace ID so monitor catch-up and the queued close event cannot create duplicate journals; operational incidents use deterministic journals rather than Kimi strategy interpretations.

## Integrity, accounting, and research evidence

- The production backtest stage is a historical-data integrity gate, not a strategy backtest. Its memo says `PASS (not profitability or expectancy evidence)` explicitly. Unsupported win rate, expectancy, drawdown, and R-multiple fields are `null`; there is no win-rate approval threshold.
- `src/accounting/` reconstructs weighted-average realized PnL from immutable broker `FILL` and dated fee activities using `Decimal`. Partial and external exits are reconciled from actual fills, not latest quotes. See [docs/fill-accounting.md](docs/fill-accounting.md).
- `/api/pnl` requires the Alpaca ledger since account creation and current broker positions. Reconstructed residual quantities and sides must match those positions; mismatches fail closed. The endpoint returns HTTP 503 when authoritative data is unavailable, and the dashboard reports **PnL unavailable** instead of substituting database estimates or zeroes.
- Dashboard learning statistics require actual nonzero samples. Empty or malformed history displays **Insufficient evidence**, not a 0% win rate or 0R expectancy.
- `src/research/` is an offline, point-in-time, next-quote bid/ask replay with LONG/SHORT accounting, costs, side-aware gap stops, immutable dataset checksums, benchmarks, walk-forward controls, and explicit insufficient-evidence outcomes. It has no broker/network/order path. See [docs/research-replay.md](docs/research-replay.md).
- The legacy `src/learning/train.py` report is an **in-sample, gross-PnL, long-only study**, not walk-forward or after-cost validation. Its score floor and candle comparison are fitted and reported on the same simulated trades; the dashboard and committee evidence label these limitations explicitly.
- Passing tests or replay data-integrity checks is not evidence of profitability. A credible strategy decision still requires authentic immutable datasets, adequate out-of-sample samples, and controlled paper parity.

## Callosum and Kimi

The trading client sends non-streaming requests to `POST {CALLOSUM_BASE_URL}/chat/completions` with the tenant key in `Authorization: Bearer <key>`. Keys are never placed in query strings. Deployment validation sends minimal streaming and non-streaming structured requests per distinct configured model because Callosum's `GET /v1/models` catalogue can omit models that the completion endpoint accepts. The structured request must return complete JSON before the existing worker is replaced.

The shared client uses JSON response mode, one HTTP attempt, and a configured timeout. Usage is recorded in PostgreSQL. A positive `LLM_MONTHLY_CAP_USD` enables application-side budget checks before and after calls; the production value of zero disables that application cap without disabling Callosum billing or provider limits. Token prices in `src/llm/kimi.py` are conservative internal budget estimates, not a statement of Callosum's actual gateway charges.

K3 requests use `reasoning_effort=low` by default because reasoning tokens and final JSON share `max_tokens`; the provider default of `max` was observed exhausting that budget before complete JSON was emitted. The analyst panel and committee each have a 2,400-token completion allowance. Empty content and truncated completions are logged with the provider `finish_reason`; reasoning text is never substituted for structured output, and requests are not automatically retried. Analyst enrichment retains its deterministic fallback, while any remaining empty or invalid committee response stays fail-closed as `NO_GO`. The dashboard reports committee decisions and execution events separately so reaching the committee is not presented as an executed paper trade.

- **Analyst panel:** Kimi may rewrite all four specialist reports for sector-eligible setups above the fixed enrichment threshold. If the shared risk classification says the candidate sector is unavailable, enrichment is skipped because the unchanged concentration gate must reject it; deterministic drafts and historical validation still run, and the news memo records `analyst_llm_skipped=candidate_sector_unavailable`. Factual deterministic drafts also remain if enrichment fails.
- **Committee:** Kimi chooses GO/NO-GO and a fraction of the already risk-approved size. `GO` authorizes immediate entry only and requires `entry_confirmed=true`; any future reclaim, hold, breakout, continuation, or other outstanding confirmation requires `NO_GO`/`DEFER`. The sanitizer converts an unconfirmed GO to `NO_GO`, and the executor independently rejects missing/false confirmation, including legacy queued events. Every model failure produces `NO_GO`; there is no deterministic approval fallback.
- **Learn agent:** Kimi writes structured post-trade journals. A factual journal is stored if analysis is unavailable or invalid.
- **History:** Journals, training reports, chart statistics, and loss streaks are evidence only. They cannot create vetoes, cooldowns, score floors, candle requirements, adaptive stops or holds, or sizing changes.

Monitor accounting on the dashboard or through `GET /api/llm-usage`.

### One-pass Kimi shadow comparison

The analyst panel stores deterministic desk drafts and the Kimi-only enrichment duration as `shadow_*` fields in durable memo payloads after successful enrichment. These fields are excluded from the live event and committee prompt, so the production decision path remains two-pass while evidence is collected.

`scripts/shadow-kimi-paths.py` compares the current two-pass committee against a one-pass committee using deterministic desks, the same risk assessment, and the same non-binding historical context. It never publishes a trade event or imports an execution agent. Paper mode is required and order submission is disabled inside the shadow process. Dry-run is the default:

```bash
python scripts/shadow-kimi-paths.py --limit 6
```

Only an explicitly reviewed `--execute` run makes provider calls, with at most 12 cases and exactly one attempt per path per case (24 calls maximum). Usage remains in the shared ledger under `shadow_two_pass` and `shadow_one_pass`; there are no automatic retries. The report includes per-path token totals and internal estimated costs, and its latency/savings medians use valid responses only. History replay is loaded without being persisted, leaving normal model-usage records as the shadow process's only database writes. Decision agreement and latency are evaluation evidence, not proof of profitability or permission to change production behavior.

## Deterministic Risk Rules

Every trade must pass the configured hard gates; Kimi cannot override them:

- Risk per trade, daily risk, total exposure, and per-name exposure limits
- Minimum reward-to-risk ratio and minimum stop distance
- Valid entry/stop/target geometry and a protective stop
- Minimum position notional, open-position, duplicate-symbol, and sector limits
- Execution-time size, allocation, level, finite-number, and explicit entry-confirmation validation
- Immediately before a live paper intent, the committee approval must remain inside the existing freshness envelope and a fresh timestamped bid/ask must pass executable-side and original stop/target validation; expired approvals, invalidated setups, stale/future-dated quotes, unavailable quotes, and malformed quotes reject without an intent or order

Daily-risk reservations survive restarts. `NO_GO` and clean pre-fill rejections release unused reservations, while a reduced committee allocation atomically downsizes its reservation. Confirmation and pre-submit quote rejections leave one durable execution memo by trace ID and reason. Shadow entries, actual fills, and ambiguous executions retain their daily allocation; closing a trade does not refund same-day risk.

Rejected broker orders retain their failure status. The adapter never removes protective stop/target attachments and retries an unprotected order.

## Deployment

The production deployment uses a DigitalOcean droplet, Terraform, Docker Compose, Tailscale Serve/SSH, Backblaze B2 backups, and GitHub Actions. Follow [docs/deployment-digitalocean.md](docs/deployment-digitalocean.md) for setup, private dashboard access, validation, backups, restart recovery, and rollback.

- One continuous worker runs 24/5 with `TRADING_MODE=paper`, `ALPACA_PAPER=true`, and `ORDER_SUBMISSION_ENABLED=false`. It persists shadow intents without new entries while reconciliation and risk-reducing exits remain active. New paper submissions require a separately reviewed release; live trading remains prohibited.
- The web container binds only to `127.0.0.1:8000`; Tailscale Serve provides tailnet-only HTTPS. Funnel is not used.
- PostgreSQL and Redis have no host port mappings and use persistent volumes.
- DigitalOcean, Backblaze, Tailscale, Alpaca, Callosum, SSH, and database credentials remain outside Git and container images.
- Callosum charges are separate from DigitalOcean/B2 charges. Any positive application cap is an internal accounting estimate, not a provider billing guarantee; the reviewed paper deployment currently sets `LLM_MONTHLY_CAP_USD=0` while retaining usage accounting and provider limits.

## Testing

```bash
DATABASE_URL=postgresql+asyncpg://postgres:postgres@127.0.0.1:5432/ai_trader_test pytest tests/ -v
```

The suite covers risk gates and reservations, fail-closed committee behavior, analyst/journal schemas, durable execution and restart recovery, broker-stop reconciliation, partial/external exits, immutable fill accounting, unavailable PnL, model spend caps, calendar/holiday boundaries, overnight eligibility, stale quotes, session-specific order payloads, cancellation reconciliation, and offline replay. Model and broker HTTP access are mocked; tests do not require live provider calls or place orders.

## License

Private — for personal use only.
