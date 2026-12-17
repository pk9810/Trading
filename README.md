# AI Trader

Multi-agent US-equity trading system with Kimi analysis, an investment committee, deterministic risk controls, and evidence-only post-trade learning.

## Architecture

See [docs/architecture.md](docs/architecture.md) for component, sequence, model-boundary, budget, and learning diagrams.

Agents communicate through a Redis event bus:

```text
SCAN → ANALYZE → ANALYSTS → BACKTEST → RISK → COMMITTEE → EXECUTE → MONITOR → LEARN
```

| Agent | Role |
|-------|------|
| **Research** | Scans US equities through Alpaca during market hours |
| **Analyze** | Fixed five-factor scoring and stop/target construction |
| **Analyst panel** | Deterministic desk drafts with optional Kimi enrichment |
| **Backtest** | Deterministic historical validation gate |
| **Risk** | Hard risk, exposure, sizing, and position-count gates |
| **Committee** | Kimi GO / NO-GO decision within the approved risk envelope |
| **Execute** | Validated paper orders through Alpaca |
| **Monitor** | Deterministic stop, target, trailing, and time-based exits |
| **Learn** | Kimi trade journals, KPI updates, and non-binding history |

## Quick Start

### Prerequisites

- Python 3.12+
- Docker and Docker Compose
- Alpaca credentials
- A Callosum tenant key with access to the configured Kimi catalogue entry

### Configure

```bash
cp .env.example .env
# Add ALPACA_API_KEY, ALPACA_SECRET_KEY, and CALLOSUM_API_KEY to .env.
```

Never commit `.env`. The committee requires working Kimi access; missing credentials, provider failures, invalid responses, and spend-cap stops all produce `NO_GO`.

### Run with Docker Compose

```bash
docker compose up --build
```

This starts the trading worker, dashboard, PostgreSQL, and Redis. The dashboard is available at <http://localhost:8000/dashboard>.

### Local development

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Start PostgreSQL and Redis locally, then run:
python -m src.main
uvicorn src.api.app:app --reload
```

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `CALLOSUM_API_KEY` | — | Callosum tenant key for analysts, committee, and journals |
| `CALLOSUM_BASE_URL` | `https://api.callosum.ai/v1` | OpenAI-compatible Callosum API base URL |
| `KIMI_TIMEOUT_SECONDS` | `75` | Per-call timeout; calls are not automatically retried |
| `LLM_ANALYST_MODEL` | `kimi-k3.1:nvidia-b300` | Catalogue entry for analyst enrichment |
| `LLM_COMMITTEE_MODEL` | `kimi-k3.1:nvidia-b300` | Catalogue entry for committee decisions |
| `LLM_LEARN_MODEL` | `kimi-k3.1:nvidia-b300` | Catalogue entry for post-trade journals |
| `LLM_MONTHLY_CAP_USD` | `5.0` | Shared monthly accounting cap, limited to $5 |
| `ALPACA_API_KEY` | — | Alpaca market data and trading key |
| `ALPACA_SECRET_KEY` | — | Alpaca secret key |
| `ALPACA_PAPER` | `true` | Use Alpaca paper trading |
| `DATABASE_URL` | local PostgreSQL | Async SQLAlchemy database URL |
| `REDIS_URL` | local Redis | Redis event-bus URL |
| `TRADING_MODE` | `paper` | `paper` or `live` |
| `RISK_PER_TRADE` | `0.01` | Maximum risk per trade |
| `DAILY_RISK_LIMIT` | `0.03` | Daily risk budget |
| `MAX_EXPOSURE` | `0.05` | Maximum total exposure |
| `MIN_RISK_REWARD` | `1.5` | Minimum reward-to-risk ratio |
| `MIN_STOP_PCT` | `0.015` | Fixed minimum stop distance |
| `TARGET_MIN_HOLD_SECONDS` | `600` | Fixed minimum hold before a profitable target exit |

See `.env.example` for all scan, risk, and scheduler settings.

## Callosum and Kimi

The client sends non-streaming requests to `POST {CALLOSUM_BASE_URL}/chat/completions` with the tenant key in `Authorization: Bearer <key>`. Keys are never placed in query strings. The `model` value must match an entry published by Callosum's `GET /v1/models` catalogue.

The shared client uses JSON response mode, one HTTP attempt, and a configured timeout. Usage is recorded in PostgreSQL and checked against the monthly accounting cap before and after every call. Token prices in `src/llm/kimi.py` are conservative internal budget estimates, not a statement of Callosum's actual gateway charges.

- **Analyst panel:** Kimi may rewrite all four specialist reports for setups above the fixed enrichment threshold. Factual deterministic drafts remain if enrichment fails.
- **Committee:** Kimi chooses GO/NO-GO and a fraction of the already risk-approved size. Every model failure produces `NO_GO`; there is no deterministic approval fallback.
- **Learn agent:** Kimi writes structured post-trade journals. A factual journal is stored if analysis is unavailable or invalid.
- **History:** Journals, training reports, chart statistics, and loss streaks are evidence only. They cannot create vetoes, cooldowns, score floors, candle requirements, adaptive stops or holds, or sizing changes.

Monitor accounting on the dashboard or through `GET /api/llm-usage`.

## Deterministic Risk Rules

Every trade must pass the configured hard gates; Kimi cannot override them:

- Risk per trade, daily risk, total exposure, and per-name exposure limits
- Minimum reward-to-risk ratio and minimum stop distance
- Valid entry/stop/target geometry and a protective stop
- Minimum position notional, open-position, duplicate-symbol, and sector limits
- Execution-time size, allocation, level, and finite-number validation

Rejected broker orders retain their failure status. The adapter never removes protective stop/target attachments and retries an unprotected order.

## Deployment

For Railway, create a project from this repository, add PostgreSQL and Redis, and configure two services from the Dockerfile:

- **Worker:** `python -m src.main`
- **Web:** `uvicorn src.api.app:app --host 0.0.0.0 --port $PORT`

Set the variables from `.env.example` in each service. Keep paper mode enabled until the complete deployment has been verified independently.

## Testing

```bash
pytest tests/ -v
```

The suite covers risk gates, fail-closed committee behavior, analyst/journal schemas, execution validation, monitoring, model spend caps, and pipeline event gating. Model HTTP access is mocked; tests do not require a live Callosum call.

## License

Private — for personal use only.
