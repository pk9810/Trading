# AI Trader

Multi-agent AI trading system that watches markets, finds setups, manages risk, and learns from every trade — built like an investment committee would operate.

## Architecture

Seven agents communicate via a Redis event bus:

```
SCAN → ANALYZE → BACKTEST → RISK → COMMITTEE → EXECUTE → MONITOR → LEARN
```

| Agent | Role |
|-------|------|
| **Research** | Scans US equities (Alpaca) during market hours |
| **Analyze** | 5-factor scoring engine (Trend, Momentum, Volume, Catalyst, Risk) |
| **Backtest** | Validates setups on historical data |
| **Risk** | Hard gates: 1% risk/trade, 3% daily limit, 1.5 R:R min, 5% max exposure |
| **Committee** | Claude-powered IC deliberation → GO / NO-GO |
| **Execute** | Paper trades via broker adapters |
| **Monitor** | Tracks positions, auto-closes on stop/target |
| **Learn** | Trade journal, KPI updates, rule proposals |

## Quick Start (Local)

### Prerequisites

- Python 3.12+
- Docker & Docker Compose

### 1. Clone and configure

```bash
cp .env.example .env
# Add your API keys (optional — system works with synthetic fallback data)
```

### 2. Start with Docker Compose

```bash
docker compose up --build
```

This starts:
- **Worker** — always-on agent orchestrator
- **Web** — dashboard at http://localhost:8000/dashboard
- **PostgreSQL** + **Redis**

### 3. Local development (without Docker)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Start Postgres and Redis locally, then:
python -m src.main          # worker
uvicorn src.api.app:app --reload  # dashboard
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `ANTHROPIC_API_KEY` | — | Claude API for committee + learning |
| `LLM_MONTHLY_CAP_USD` | `5.0` | Max LLM spend per month (USD) |
| `LLM_LEARN_MODEL` | `claude-3-5-haiku-20241022` | Cheap model for trade journal |
| `LLM_COMMITTEE_MODEL` | `claude-sonnet-4-20250514` | Model for investment committee |
| `ALPACA_API_KEY` | — | US equities data + paper trading |
| `ALPACA_SECRET_KEY` | — | Alpaca secret |
| `ALPACA_PAPER` | `true` | Use Alpaca paper trading |
| `ENABLE_CRYPTO` | `false` | Enable Binance crypto adapter (off by default) |
| `DATABASE_URL` | local postgres | PostgreSQL connection |
| `REDIS_URL` | local redis | Redis connection |
| `TRADING_MODE` | `paper` | `paper` or `live` |
| `RISK_PER_TRADE` | `0.01` | 1% risk per trade |
| `DAILY_RISK_LIMIT` | `0.03` | 3% daily risk budget |
| `MAX_EXPOSURE` | `0.05` | 5% max total exposure |

## Deploy to Railway

1. Create a Railway project and connect this GitHub repo
2. Add **PostgreSQL** and **Redis** plugins
3. Create two services from the same Dockerfile:
   - **worker**: `python -m src.main`
   - **web**: `uvicorn src.api.app:app --host 0.0.0.0 --port $PORT`
4. Set environment variables from `.env.example`
5. Push to `main` — Railway auto-deploys

## Dashboard

Visit `/dashboard` for the live UI showing:
- Market scan feed
- Funnel stats (scanned → flagged → setups)
- Top setups with scores
- Active paper trades
- Risk overview
- Learning engine KPIs

API endpoints: `/health`, `/api/scan-feed`, `/api/funnel`, `/api/top-setups`, `/api/active-trades`, `/api/risk`, `/api/learning`, `/api/llm-usage`

## LLM Cost Controls

LLM usage is tracked in Postgres and capped at **$5/month** by default (`LLM_MONTHLY_CAP_USD`).

- **Learn agent** uses Claude Haiku (cheap) for trade journals
- **Investment Committee** uses Claude Sonnet (quality deliberation)
- When the cap is reached, both agents fall back to rule-based logic — trading continues uninterrupted
- Monitor spend on the dashboard or via `GET /api/llm-usage`

## Risk Rules

Every trade must pass these gates — no exceptions:

- Risk per trade ≤ 1%
- Daily risk budget ≤ 3%
- Minimum R:R ≥ 1.5
- Max total exposure ≤ 5%
- Stop loss required on every trade
- Max 5 open positions, max 2 per sector

## Testing

```bash
pytest tests/ -v
```

**68 tests** cover risk gate enforcement, committee bypass protection, execute validation, stop/target monitoring, LLM spend caps, and pipeline event gating. Run before every deploy.

## License

Private — for personal use only.

## Local news analysis on an 8 GB Apple Silicon Mac

Install Ollama, then run `ollama pull qwen3:4b` and keep Ollama running.
Set `LOCAL_NEWS_ENABLED=true`, `TRADING_MODE=paper`, and `ALPACA_PAPER=true`
in your local `.env`. Local news analysis is only used in paper mode.
For a native worker use `OLLAMA_BASE_URL=http://127.0.0.1:11434`;
for Docker Desktop use `OLLAMA_BASE_URL=http://host.docker.internal:11434`
and ensure the host Ollama service is reachable from the container.

News requests are serialized per worker process, limited to four stories and a
4096-token context, and cached for five minutes (128 entries). Run one worker
on an 8 GB Mac. A 45-second deadline includes queue time; unavailable models,
invalid output, and timeouts fall back to existing headline rules. No model is
automatically downloaded and no cloud LLM is called by this news path.
Existing Claude committee/journal behavior is unchanged. Generated sentiment
is an interpretation, not a calibrated probability of profit.

The existing training module tunes rule thresholds using historical replay;
it is not a LightGBM predictor. Predictive ML still requires a separate,
time-split evaluation against the existing baseline before integration.

Rejected broker orders retain their failure status; the adapter never removes
protective stop/target attachments and retries as an unprotected order.

## Installed local runtime and predictive signals

This Mac has an isolated `.venv-local` environment and project-local Ollama,
Qwen weights, and OpenMP library. Use `scripts/local-python` for Python commands
so LightGBM can find that library; `scripts/serve-ollama` starts the local model
server (one request/model at a time, cloud disabled). No trading worker is
started by either inference tests or training commands.

Train with real Alpaca hourly history (existing credentials in `.env`):

```sh
scripts/local-python -m src.learning.signals --symbols AAPL,MSFT,NVDA,AMZN,GOOGL
scripts/local-python -m pytest -q
```

Training saves `models/lightgbm/model.txt` and `metadata.json`. It uses price and
volume features available at each completed bar, targets next-open to four-bars-
ahead-close returns after 10 bps assumed costs, and reserves the final 20% of
unique timestamps for testing. Training labels crossing the test boundary are
purged. News is not a training feature yet: historical point-in-time news would
be required to evaluate it without leakage. Metrics compare against a constant
class-prior forecast and a simple momentum selection baseline. Overlapping
hypothetical returns are not an executable portfolio backtest.

With `ML_SIGNALS_ENABLED=true` and `TRADING_MODE=paper`, predictions appear in
setup context as `ml_signal` and are saved in analysis memos. They are advisory:
existing scoring, committee, sizing, and risk rules remain in control. Symbols
outside the training universe are explicitly marked unsupported. Missing model
artifacts fall back to an unavailable status. Use one worker and train separately
from normal operation on the 8 GB Mac.

This local `.env` enables local news and advisory signals in paper mode. The
news timeout is 120 seconds to allow cold loading on this machine. Re-enable
neither live trading nor any automatic ML order control without separate testing.

### Verification on this Mac (11 November 2026)

Qwen3 4B Q4_K_M is downloaded. `scripts/local-python scripts/smoke-local.py`
completed an actual structured news request in 18.56 seconds using a fictional
news fixture. Metal initialization failed in the agent session, so
`scripts/serve-ollama` defaults to the verified CPU path. This is a functional
smoke test, not a benchmark of financial analysis accuracy.

The saved LightGBM model trained on 7,914 real Alpaca hourly rows across five
symbols and evaluated on 2,008 later rows. Brier score was 0.2513 versus 0.2477
for the constant baseline (lower is better), with AUC 0.5004. It did not establish
predictive value. `validation_passed=false` forces its signal to `abstain` even
when a raw probability exceeds 0.60. The validation gate requires improved
Brier score, at least 30 held-out selected examples, and positive mean return
after assumed costs; passing this limited gate still does not authorize live
trading. Raw probabilities remain visible for research. A real AAPL inference
successfully loaded the saved model and returned an advisory abstention.

No trading worker was started and no orders were submitted during setup.
The full test suite had 177 passes and one existing missing-Binance-adapter
failure; focused news/ML/risk/execution checks passed. Binance support is not
implemented in this change.
