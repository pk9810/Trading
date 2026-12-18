# Kimi-Based Trading Architecture

This document describes the analysis, decision, execution, and learning architecture. The central boundary is deliberate: **Kimi supplies analysis and judgment; deterministic code retains authority over risk, sizing limits, level geometry, execution, and monitoring.**

## Design invariants

- Kimi enriches specialist analyst reports, makes the investment-committee decision, and writes post-trade journals.
- A committee `GO` is possible only after the fixed setup, historical-integrity, and risk gates have passed.
- The production historical gate validates real OHLCV data and chronology only. It does not infer win rate, expectancy, drawdown, or R-multiples; performance research belongs in the isolated offline replay.
- Execution defaults to shadow mode. Durable intents and deterministic client order IDs are created without new entry submission unless a separately reviewed paper-parity release explicitly enables submission. Recovery may cancel stale entries, and monitoring may still reconcile or protectively exit pre-existing paper positions.
- Committee approval requires valid Kimi output. Missing credentials, spend-cap stops, transport failures, exceptions, malformed JSON, and schema violations produce `NO_GO`.
- Analyst and journal failures retain factual deterministic drafts or journals; they do not block unrelated pipeline operation.
- Kimi returns an allocation **fraction of the already risk-approved size**, never a new dollar amount, leverage limit, stop, or target.
- Closed-trade history, training reports, chart statistics, and loss streaks are non-binding evidence. They do not mutate score floors, cooldowns, candle requirements, stop distances, hold times, or position size.
- The per-candidate historical-integrity gate is deterministic and separate from post-trade learning. Strategy expectancy is evaluated only through versioned offline experiments, never inferred from overlapping returns in the worker.
- Model calls are non-streaming, are not automatically retried, and share the monthly usage ledger and spend cap.

## Component architecture

All pipeline stage transitions shown below are published as `TradeEvent` objects through the Redis event bus. Direct arrows express logical flow; the sequence diagram below shows the exact event names.

```mermaid
flowchart LR
    subgraph External[External systems]
        Market[(Market data<br/>bars, quotes, news)]
        Broker[(Broker adapter<br/>equity, positions, orders)]
        Callosum[(Callosum API<br/>OpenAI-compatible chat completions)]
    end

    subgraph Worker[Trading worker]
        Research[Research<br/>universe and candidate scan]
        Analyze[Analyze<br/>fixed five-factor scoring<br/>fixed stop/target construction]
        Panel[Analyst panel<br/>deterministic desk drafts<br/>optional Kimi enrichment]
        Backtest[Backtest<br/>fixed score threshold<br/>fixed validation metrics]
        Risk[Risk engine<br/>hard risk and sizing gates]
        Committee{Investment committee<br/>valid Kimi decision?}
        Execute[Execute<br/>defense-in-depth validation<br/>fraction of approved size]
        Monitor[Monitor<br/>deterministic exits<br/>fixed target hold time]
        Learn[Learn<br/>Kimi or factual journal<br/>KPI and evidence updates]
        Reject[Terminal path<br/>no order]
    end

    subgraph ModelAccess[Shared Kimi access]
        KimiClient[Kimi client<br/>JSON mode, one HTTP attempt<br/>timeout and schema handoff]
        Budget[Monthly budget guard<br/>pre-call estimate<br/>post-call recheck and usage write]
    end

    subgraph Persistence[Persistence and transport]
        Redis[(Redis stream<br/>trade_events)]
        DB[(SQL database<br/>memos, trades, journals<br/>KPIs, monthly LLM usage)]
        Evidence[(Evidence-only store<br/>recent outcomes and observations)]
    end

    Config[Environment configuration<br/>fixed risk and execution settings<br/>Kimi endpoint, models, timeout, cap]

    Research -->|candidate| Analyze
    Analyze -->|scored setup| Panel
    Panel -->|analysts ready| Backtest
    Backtest -->|passed| Risk
    Backtest -->|failed| Reject
    Risk -->|approved| Committee
    Risk -->|rejected| Reject
    Committee -->|GO and positive allocation| Execute
    Committee -->|NO_GO or DEFER| Reject
    Execute -->|filled trade| Monitor
    Monitor -->|closed trade| Learn

    Panel -->|enrichment request| KimiClient
    Committee -->|decision request| KimiClient
    Learn -->|journal request| KimiClient
    KimiClient --> Budget
    Budget -->|one bounded request| Callosum
    Budget <-->|shared spend ledger| DB

    Research <-->|bars, quotes, news| Market
    Analyze <-->|hourly bars| Market
    Panel <-->|bars and headlines| Market
    Backtest <-->|historical bars| Market
    Risk <-->|equity and positions| Broker
    Execute <-->|positions and order fill| Broker
    Monitor <-->|current prices| Market

    Panel -->|analyst memos| DB
    Backtest -->|backtest memo| DB
    Risk -->|risk assessment| DB
    Committee -->|decision memo| DB
    Execute -->|open trade and memo| DB
    Monitor -->|closed trade| DB
    Learn -->|journal, advisory observation, KPI| DB
    Learn --> Evidence
    Evidence -.->|bounded, non-binding context only| Committee

    Config -.-> Analyze
    Config -.-> Backtest
    Config -.-> Risk
    Config -.-> Execute
    Config -.-> Monitor
    Config -.-> KimiClient

    Redis -.->|event transport| Worker

    classDef model fill:#eee4ff,stroke:#6d3bc2,color:#211633;
    classDef deterministic fill:#e5f2ff,stroke:#27648f,color:#102838;
    classDef evidence fill:#fff4d8,stroke:#9b6a00,color:#362700;
    classDef infrastructure fill:#edf1f3,stroke:#63717a,color:#1e292e;
    classDef terminal fill:#fde8e8,stroke:#a43b3b,color:#3d1414;

    Callosum,KimiClient,Budget model;
    Research,Analyze,Panel,Backtest,Risk,Committee,Execute,Monitor,Learn deterministic;
    Evidence evidence;
    Market,Broker,Redis,DB,Config infrastructure;
    Reject terminal;
```

## Pre-trade event and decision sequence

```mermaid
sequenceDiagram
    autonumber
    participant Bus as Redis event bus
    participant Research as Research / Analyze
    participant Panel as Analyst panel
    participant Backtest as Backtest
    participant Risk as Risk engine
    participant Committee as Committee
    participant Kimi as Kimi client / Callosum
    participant Execute as Execute
    participant Broker as Broker adapter

    Research->>Bus: CANDIDATE_FOUND
    Bus-->>Research: Analyze candidate with fixed scoring and levels
    Research->>Bus: SETUP_SCORED
    Bus-->>Panel: Consume scored setup
    Panel->>Panel: Build factual news, fundamental, technical, and quant drafts

    alt Score meets fixed threshold and Callosum key exists
        Panel->>Kimi: Request all four desk reports as strict JSON
        alt Complete, valid, within schema
            Kimi-->>Panel: Four enriched reports
        else Missing key, cap, timeout, exception, or invalid output
            Kimi-->>Panel: No usable enrichment
            Panel->>Panel: Retain all factual drafts
        end
    else Below threshold or not configured
        Panel->>Panel: Retain all factual drafts
    end

    Panel->>Bus: ANALYSTS_READY
    Bus-->>Backtest: Consume analyst reports and setup
    Backtest->>Backtest: Apply fixed threshold and deterministic replay

    alt Backtest fails or fixed threshold is not met
        Backtest->>Bus: BACKTEST_FAILED or terminal drop
    else Backtest passes
        Backtest->>Bus: BACKTEST_PASSED
        Bus-->>Risk: Consume candidate
        Risk->>Broker: Read equity and open positions
        Risk->>Risk: Compute size and enforce every hard gate

        alt Any risk violation
            Risk->>Bus: RISK_REJECTED
        else All risk gates pass
            Risk->>Bus: RISK_APPROVED with approved position_size
            Bus-->>Committee: Consume risk-approved proposal
            Committee->>Committee: Recheck level geometry and risk.approved

            alt Invalid geometry, risk rejection, or no Callosum key
                Committee->>Bus: COMMITTEE_NO_GO
            else Deterministic prerequisites pass
                Committee->>Kimi: Setup + risk + memos + non-binding history
                Kimi-->>Committee: Decision, error, cap response, or no response

                alt Missing, capped, failed, malformed, or schema-invalid result
                    Committee->>Bus: COMMITTEE_NO_GO
                else Valid committee JSON
                    Committee->>Committee: Normalize DEFER to NO_GO; sanitize allocation
                    alt GO with finite allocation in (0, 1]
                        Committee->>Bus: COMMITTEE_GO with approved size and allocation fraction
                        Bus-->>Execute: Consume committee approval
                        Execute->>Execute: Revalidate risk, levels, R:R, allocation, and finite size
                        Execute->>Broker: Recheck duplicate position
                        Execute->>Execute: Reject duplicate open trade in database
                        Execute->>Broker: Submit approved_size × allocation with protective stop
                        Broker-->>Execute: Fill or rejection
                        alt Filled
                            Execute->>Execute: Rebase stop/target from actual fill
                        else Rejected, canceled, expired, or no fill price
                            Execute->>Execute: Stop without opening a trade record
                        end
                    else NO_GO, DEFER, or invalid allocation
                        Committee->>Bus: COMMITTEE_NO_GO
                    end
                end
            end
        end
    end
```

## Decision-authority boundary

### Kimi may

- Rewrite all four analyst desks from supplied setup facts, drafts, and headlines.
- Choose `GO`, `NO_GO`, or `DEFER` for a risk-approved proposal.
- Select an allocation fraction from `0.0` to `1.0` of the risk-approved position size.
- Explain the thesis, bull case, bear case, risk summary, and dissent.
- Produce structured post-trade observations for future model context.

### Kimi may not

- Convert a failed backtest or rejected risk assessment into an order.
- Change entry, stop, target, direction, account equity, approved dollar risk, or exposure limits.
- Authorize leverage or a position larger than the risk-approved size.
- Restore historical cooldowns, dynamic score floors, candle mandates, adaptive stops, adaptive hold times, or loss-based sizing.
- Place, retry, or cancel a broker order.
- Override monitoring or choose an adaptive exit schedule.

### Deterministic controls own

- Fixed score thresholds and historical-data integrity requirements.
- Minimum stop distance and valid LONG/SHORT entry-stop-target geometry.
- Minimum reward-to-risk ratio.
- Risk-per-trade, daily risk, total exposure, per-name exposure, minimum notional, open-position, duplicate-symbol, and sector limits.
- Initial position-size calculation and finite-number checks.
- Execution validation, duplicate-position/database checks, durable pre-submission intents, deterministic client order IDs, restart recovery without blind resubmission, and actual-fill level rebasing. Post-submission timeouts, server errors, conflicts, and rate limits remain ambiguous; only definitive broker rejections release unused risk.
- Persistent daily-risk reservations and fail-closed handling when broker state, sector concentration, or reservation persistence cannot be evaluated. Missing and catch-all `Other`/`unknown` sectors are not treated as real concentration buckets. `NO_GO` and clean pre-fill rejection release unused risk; reduced allocations downsize it, while shadow entries, fills, and ambiguous recovery retain it for the day.
- Stop, target, profit-booking, trailing, stall, and time-based exits with fixed configured hold behavior.
- Broker-fill/fee reconstruction for partial, external, and broker-initiated exits; unavailable accounting data remains unavailable. Account PnL also requires signed reconstructed residuals to match current broker positions.

## Shared Kimi call and budget path

```mermaid
flowchart TD
    Start[Agent requests JSON analysis] --> Key{Callosum key present?}
    Key -->|No| Unavailable[Return no model result<br/>agent applies failure policy]
    Key -->|Yes| Billing{Process billing block set?}
    Billing -->|Yes| Capped[Return capped result<br/>no HTTP request]
    Billing -->|No| Preflight{Read shared monthly ledger}
    Preflight -->|Failure| Unavailable
    Preflight -->|Success| Cap{Remaining budget?}
    Cap -->|No| Capped
    Cap -->|Yes| Estimate[Estimate uncached input + requested output cost<br/>clamp max_tokens if necessary]
    Estimate -->|No affordable output tokens| Capped
    Estimate -->|Affordable| HTTP[One OpenAI-compatible POST<br/>JSON response mode and configured timeout]
    HTTP -->|402| Block[Set process billing block<br/>return capped result]
    HTTP -->|Timeout, HTTP error, or invalid response| Unavailable
    HTTP -->|Valid provider response| Usage[Extract text and token usage<br/>reject malformed or non-finite accounting]
    Usage --> Recheck{Recheck ledger and actual cost}
    Recheck -->|Ledger failure| Unavailable
    Recheck -->|Would exceed cap| Capped
    Recheck -->|Within cap| Record{Write shared usage ledger}
    Record -->|Write failure| Unavailable
    Record -->|Success| Return[Return model text and accounting<br/>agent performs strict schema validation]

    classDef stop fill:#fde8e8,stroke:#a43b3b,color:#3d1414;
    classDef ok fill:#e5f4e8,stroke:#39723e,color:#153018;
    Unavailable,Capped,Block stop;
    Return ok;
```

There is no automatic retry after a timeout or provider error. Callers do not receive unaccounted model analysis when the usage ledger cannot be read or written. The committee converts every unsuccessful path above to `NO_GO`; analysts and journals use their factual fallbacks.

## Structured-output contracts

- **Analyst enrichment:** exactly `news`, `fundamental`, `technical`, and `quant`. Each desk requires exactly `stance`, numeric `confidence` in `[0, 1]`, a non-empty `summary`, and four to six string `points`. One invalid desk invalidates the enrichment as a whole.
- **Committee:** exactly `decision`, `thesis`, `bull_case`, `bear_case`, `risk_summary`, numeric `capital_allocation_pct`, and `dissent`. Only `GO`, `NO_GO`, and `DEFER` are accepted. Non-finite allocation is invalid; `DEFER` becomes `NO_GO`.
- **Journal:** exactly `what_worked`, `what_failed`, `setup_valid`, `risk_rules_worked`, and `insights`. The two flags must be JSON booleans, textual fields must be strings, and empty or canned insights fall back to a factual journal.

Prompt content from headlines, memos, chart labels, and historical observations is explicitly treated as untrusted evidence rather than instructions. Schema validation and deterministic controls remain necessary even with those prompt boundaries.

## Shadow evaluation boundary

The live analyst panel retains its two-pass behavior while deterministic desk drafts, the exact setup, and Kimi-only enrichment timing are captured in `shadow_*` memo payload fields after successful enrichment. The committee's evidence builder ignores those fields, and the live `ANALYSTS_READY` payload does not contain them.

`scripts/shadow-kimi-paths.py` is a separate paper-only evaluation process. It reconstructs the pre-committee memos, compares enriched-desk and deterministic-desk inputs through the same strict committee parser and allocation sanitizer, and loads one shared snapshot of non-binding historical evidence for both paths. It does not connect to Redis, publish decisions, import an execution agent, or enable order submission. Provider use requires explicit `--execute`; each selected case receives one `shadow_two_pass` and one `shadow_one_pass` attempt with shared usage accounting and no retry.

The report separates invalid outputs, decision agreement, allocation differences, measured committee latency, per-path token/estimated-cost totals, and estimated model-time savings from the captured analyst call. Latency and savings medians use valid responses only. Historical replay is not persisted by this process; its only database writes are normal model-usage records. Agreement is not evidence of positive expectancy, and disagreement is not automatic evidence of regression. Production changes require a separately reviewed result.

## Monitoring and post-trade learning

```mermaid
flowchart LR
    Open[(Open trade and actual fill)] --> Reconcile[Reconcile broker fills,<br/>partial exits, residuals, and fees]
    Reconcile --> Poll[Monitor polls fresh executable-side quote]
    Poll --> Evaluate[Evaluate fixed stop, target,<br/>R-multiple, trailing, stall, and time rules]
    Evaluate -->|No exit condition| Reconcile
    Evaluate -->|Exit condition and fixed hold policy satisfied| Close[Request close through adapter<br/>then reconcile actual fills and reason]
    Close --> Factual[Build factual structured journal]
    Factual --> Configured{Callosum key present?}
    Configured -->|No| Store
    Configured -->|Yes| Journal[Request Kimi journal]
    Journal -->|Valid strict JSON| Store
    Journal -->|Cap, timeout, exception, invalid schema, or canned insight| Factual
    Factual --> Store[(Persist TradeJournal, KPI,<br/>and advisory observation)]
    Store --> Evidence[Update bounded recent PnL,<br/>journal observations, close anomalies,<br/>and chart aggregates]
    Evidence --> Persist[(Persist evidence payload)]
    Persist -.->|Next committee receives<br/>non-binding historical context| Future[Future committee prompt]

    classDef model fill:#eee4ff,stroke:#6d3bc2,color:#211633;
    classDef evidence fill:#fff4d8,stroke:#9b6a00,color:#362700;
    Journal model;
    Evidence,Persist,Future evidence;
```

The evidence path has no implementation edge back into research blocking, scoring thresholds, stop construction, backtest thresholds, risk sizing, execution blocking, or monitor timing. Historical observations can inform Kimi's reasoning only because the committee prompt explicitly labels them non-binding.

## Configuration boundaries

Model access is configured with:

- `CALLOSUM_API_KEY`, sent only as an `Authorization: Bearer` header
- `CALLOSUM_BASE_URL`, defaulting to `https://api.callosum.ai/v1`
- `LLM_ANALYST_MODEL`, `LLM_COMMITTEE_MODEL`, and `LLM_LEARN_MODEL`
- `KIMI_TIMEOUT_SECONDS`
- `KIMI_REASONING_EFFORT`, defaulting to `low` so default-max K3 reasoning does not consume the entire structured-response budget
- `LLM_MONTHLY_CAP_USD`, an optional application-side estimate cap shared by all model calls; `0` disables the cap and a positive value enables it, while usage accounting remains enabled

Callosum catalogue discovery is available at `GET {CALLOSUM_BASE_URL}/models`, but a tenant catalogue can omit models accepted by the completion endpoint. Trading calls use non-streaming `POST {CALLOSUM_BASE_URL}/chat/completions`; deployment validation makes minimal streaming and non-streaming structured requests per distinct configured model, and the structured request must return complete JSON before worker replacement. Responses, Files, and Batch APIs are not used. The key is sent only in the `Authorization: Bearer` header, never in the URL or query string.

Fixed safeguards are configured independently, including `ORDER_SUBMISSION_ENABLED=false`, `STRATEGY_VERSION`, `TOP_SETUP_SCORE_THRESHOLD`, `MIN_STOP_PCT`, `MIN_RISK_REWARD`, `TARGET_MIN_HOLD_SECONDS`, risk budgets, exposure limits, and position-count limits. Changing a Kimi model does not change these safeguards. The historical gate has no win-rate threshold.

## Source map

- `src/llm/kimi.py` — Callosum transport, JSON response mode, conservative accounting rates, timeout, single-attempt behavior, and budget checks.
- `src/llm/common.py` — shared `LLMResponse` and strict JSON-object parsing.
- `src/llm/usage.py` — shared monthly usage ledger and spend accounting.
- `src/agents/analysts/panel.py` — factual desk drafts, optional Kimi enrichment, complete-response validation, and fallback.
- `src/committee/deliberate.py` — prerequisite checks, bounded evidence prompts, strict decision parsing, fail-closed behavior, and allocation sanitization.
- `src/agents/learn.py` — post-trade Kimi journals, factual fallback, KPI persistence, and advisory observations.
- `src/learning/evidence.py` — bounded historical context supplied to the committee.
- `src/learning/adaptive.py` — backward-compatible persistence name for the evidence-only store; legacy gate fields are ignored on restore.
- `src/learning/playbook.py` and `src/learning/chart.py` — factual historical display and chart aggregates without executable rules.
- `src/config.py` — Kimi settings and fixed safeguard defaults.
- `src/agents/risk.py`, `src/agents/execute.py`, and `src/agents/monitor.py` — deterministic risk, durable execution, recovery, and exit controls.
- `src/accounting/` — immutable broker-fill/fee reconstruction and realized exit accounting.
- `src/research/` — isolated point-in-time offline replay, benchmarks, metrics, and walk-forward lineage; no live order or network path.
- `src/agents/research.py`, `src/agents/backtest.py`, and `src/scoring/engine.py` — fixed candidate, historical-integrity, scoring, and stop-distance behavior without learned gates.
- `src/bus/events.py` and `src/main.py` — Redis transport and event routing.
- `scripts/shadow-kimi-paths.py` — bounded, no-order offline comparison of two-pass and one-pass Kimi committee inputs.

## Test architecture

Model transport and agent behavior are tested without live Callosum access:

- `tests/test_kimi.py` mocks HTTP and verifies request format, accounting, cap stops, billing blocks, single-attempt timeouts, and ledger failures.
- `tests/test_kimi_agents.py` verifies complete analyst and journal schemas plus factual fallback behavior.
- `tests/test_committee_protection.py` verifies fail-closed decisions, deterministic vetoes, allocation bounds, immunity from learned history, and exclusion of shadow snapshots from live prompts.
- `tests/test_shadow_kimi_paths.py` verifies deterministic evidence reconstruction, shadow usage labels, invalid-output accounting, and paper-only submission isolation.
- `tests/test_evidence.py` and `tests/test_adaptive_learning.py` verify that persisted history cannot restore adaptive controls.
- Existing risk, execution, monitor, pipeline, and spend-protection suites continue to test the deterministic boundaries.
- Fill-accounting, restart-recovery, risk-reservation, partial-exit, unavailable-PnL, and offline-replay suites use local fixtures and test doubles; they submit no orders and require no live provider calls.
- The test fixture clears inherited cloud-model credentials. Development and CI do not require a live model call.
