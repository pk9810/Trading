from datetime import UTC, datetime, timedelta

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from sqlalchemy import desc, func, select

from src.agents.learn import LearnAgent
from src.agents.risk import RiskAgent
from src.agents.safety import trade_date, trade_day_start_utc
from src.bus.events import EventBus
from src.config import settings
from src.logging_config import logger
from src.markets.registry import MarketRegistry
from src.models.db import (
    AgentMemo,
    ScanResult,
    TradeRecord,
    TradeSetupRecord,
    async_session,
    init_db,
)
from src.observability import latency_metrics

app = FastAPI(title="AI Trader", version="1.0.0")
registry = MarketRegistry()
bus = EventBus()
risk_agent = RiskAgent(registry, bus)
learn_agent = LearnAgent(bus)


@app.on_event("startup")
async def startup():
    await init_db()
    from src.learning.adaptive import restore_rules

    try:
        await restore_rules(persist_replay=False)
    except Exception as exc:  # noqa: BLE001
        # Learning evidence is nonessential to serving the read-only dashboard.
        logger.error("startup_learning_failed", error=str(exc))
    await bus.connect()


@app.on_event("shutdown")
async def shutdown():
    await bus.close()
    await registry.close_all()


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "mode": settings.trading_mode,
        "execution_mode": "paper" if settings.order_submission_enabled else "shadow",
        "order_submission_enabled": settings.order_submission_enabled,
        "timestamp": datetime.now(UTC).isoformat(),
    }


@app.get("/api/latency")
async def latency():
    """Prefer worker-shared aggregate metrics; never expose per-record data."""
    try:
        shared = await bus.read_latency_snapshot()
    except Exception as exc:  # noqa: BLE001
        # Metrics transport is nonessential. Local telemetry remains useful when
        # Redis is unavailable, and a closed API bus must not reconnect for reads.
        shared = None
        logger.warning("latency_snapshot_unavailable", error=type(exc).__name__)
    if shared is not None:
        return shared
    return latency_metrics.snapshot(include_records=False)


@app.get("/api/scan-feed")
async def scan_feed(limit: int = 20):
    limit = max(1, min(limit, 200))
    async with async_session() as session:
        result = await session.execute(
            select(ScanResult).order_by(desc(ScanResult.scanned_at)).limit(limit)
        )
        rows = result.scalars().all()
        return [
            {
                "symbol": r.symbol,
                "market": r.market,
                "price": r.price,
                "volume_change_pct": r.volume_change_pct,
                "momentum_pct": r.momentum_pct,
                "volatility_pct": r.volatility_pct,
                "status": r.status,
            }
            for r in rows
        ]


@app.get("/api/funnel")
async def funnel():
    async with async_session() as session:
        scanned = await session.scalar(select(func.count(ScanResult.id))) or 0
        flagged = await session.scalar(
            select(func.count(ScanResult.id)).where(ScanResult.status == "flagged")
        ) or 0
        setups = await session.scalar(
            select(func.count(TradeSetupRecord.id)).where(TradeSetupRecord.status == "scored")
        ) or 0
        return {
            "scanned": scanned,
            "flagged": flagged,
            "setups": setups,
            "scan_batch_size": settings.scan_batch_size,
            "scan_universe_size": settings.scan_universe_size,
            "scan_interval_sec": settings.scan_interval,
            "scan_max_flagged": settings.scan_max_flagged,
            "flag_score_threshold": settings.flag_score_threshold,
            "top_setup_score_threshold": settings.top_setup_score_threshold,
            "strategy_version": settings.strategy_version,
            "full_market": settings.scan_universe_size <= 0,
        }


def _dashboard_day_bounds(now: datetime | None = None) -> tuple[datetime, datetime]:
    """Naive UTC bounds for the current New York calendar/trading date."""
    day = datetime.strptime(trade_date(now), "%Y-%m-%d").date()
    return (
        trade_day_start_utc(day.isoformat()),
        trade_day_start_utc((day + timedelta(days=1)).isoformat()),
    )


@app.get("/api/top-setups")
async def top_setups(limit: int = 12):
    limit = max(1, min(limit, 200))
    day_start, day_end = _dashboard_day_bounds()
    async with async_session() as session:
        result = await session.execute(
            select(TradeSetupRecord)
            .where(
                TradeSetupRecord.created_at >= day_start,
                TradeSetupRecord.created_at < day_end,
            )
            .order_by(desc(TradeSetupRecord.total_score))
            .limit(limit)
        )
        rows = result.scalars().all()
        return [
            {
                "symbol": r.symbol,
                "market": r.market,
                "direction": r.direction,
                "total_score": r.total_score,
                "scores": r.scores,
                "entry": r.entry,
                "stop": r.stop,
                "target": r.target,
                "timeframe": r.timeframe,
                "status": r.status,
                "rejection_reason": (
                    f"Composite score {r.total_score:.2f} below required {settings.flag_score_threshold}"
                    if r.status == "below_threshold"
                    else (
                        "No confirmed non-choppy directional structure with an eligible entry"
                        if r.status == "no_setup"
                        else None
                    )
                ),
            }
            for r in rows
        ]


@app.get("/api/analysis-feed")
async def analysis_feed(limit: int = 40):
    """Latest durable score/data decisions, including each candidate's selection path."""
    limit = max(1, min(limit, 200))
    async with async_session() as session:
        rows = (
            await session.execute(
                select(AgentMemo)
                .where(AgentMemo.stage == "analyze")
                .order_by(desc(AgentMemo.created_at), desc(AgentMemo.id))
                .limit(limit)
            )
        ).scalars().all()
        trace_ids = [row.trace_id for row in rows]
        research_rows = []
        if trace_ids:
            research_rows = (
                await session.execute(
                    select(AgentMemo).where(
                        AgentMemo.stage == "research",
                        AgentMemo.trace_id.in_(trace_ids),
                    )
                )
            ).scalars().all()

    selection_by_trace = {
        row.trace_id: (row.payload or {}).get("selection_reason", "mover")
        for row in research_rows
    }
    return [
        {
            "symbol": row.symbol,
            "market": row.market,
            "created_at": row.created_at.isoformat() if row.created_at else "",
            "status": (row.payload or {}).get("status", "unknown"),
            "total_score": (row.payload or {}).get("total_score"),
            "scores": (row.payload or {}).get("scores") or {},
            "direction": (row.payload or {}).get("direction"),
            "rejection_reason": (row.payload or {}).get("rejection_reason"),
            "latest_bar_at": (row.payload or {}).get("latest_bar_at"),
            "selection_reason": selection_by_trace.get(row.trace_id, "unknown"),
            "memo": row.memo,
        }
        for row in rows
    ]


@app.get("/api/analysts")
async def analyst_desk(limit: int = 36):
    limit = max(1, min(limit, 200))
    day_start, day_end = _dashboard_day_bounds()
    roles = ("news", "fundamental", "technical", "quant", "bull", "bear")
    async with async_session() as session:
        result = await session.execute(
            select(AgentMemo)
            .where(
                AgentMemo.stage.in_(roles),
                AgentMemo.created_at >= day_start,
                AgentMemo.created_at < day_end,
            )
            .order_by(desc(AgentMemo.created_at))
            .limit(limit)
        )
        rows = result.scalars().all()
        return [
            {
                "symbol": r.symbol,
                "role": r.stage,
                "memo": r.memo,
                "stance": (r.payload or {}).get("stance", ""),
                "confidence": (r.payload or {}).get("confidence", 0),
                "points": (r.payload or {}).get("points", []),
                "headlines": (r.payload or {}).get("headlines", []),
                "created_at": r.created_at.isoformat() if r.created_at else "",
            }
            for r in rows
        ]


@app.get("/api/decision-feed")
async def decision_feed(limit: int = 40, symbol: str | None = None):
    """Latest durable downstream decisions with explicit acceptance/rejection evidence."""
    limit = max(1, min(limit, 200))
    query = select(AgentMemo).where(
        AgentMemo.stage.in_(("backtest", "risk", "committee", "execute"))
    )
    if symbol and symbol.strip():
        query = query.where(AgentMemo.symbol == symbol.strip().upper())
    query = query.order_by(desc(AgentMemo.created_at), desc(AgentMemo.id)).limit(limit)
    async with async_session() as session:
        rows = (await session.execute(query)).scalars().all()

    detail_fields = (
        "passed",
        "sample_size",
        "approved",
        "violations",
        "position_size",
        "risk_amount",
        "risk_pct",
        "exposure_pct",
        "decision",
        "thesis",
        "bull_case",
        "bear_case",
        "risk_summary",
        "entry_confirmed",
        "capital_allocation_pct",
        "dissent",
        "mode",
        "status",
        "rejection_reason",
        "strategy_version",
    )
    return [
        {
            "trace_id": row.trace_id,
            "stage": row.stage,
            "symbol": row.symbol,
            "market": row.market,
            "created_at": row.created_at.isoformat() if row.created_at else "",
            "memo": row.memo,
            "details": {
                key: (row.payload or {})[key]
                for key in detail_fields
                if key in (row.payload or {})
            },
        }
        for row in rows
    ]


@app.get("/api/pnl")
async def pnl_summary():
    from src.markets.alpaca.adapter import AlpacaAdapter
    from src.models.schemas import MarketType

    adapter = registry.get(MarketType.US_EQUITY)
    if not isinstance(adapter, AlpacaAdapter):
        raise HTTPException(status_code=503, detail="No authoritative broker ledger is enabled")
    try:
        return await adapter.get_pnl_snapshot()
    except Exception as exc:
        logger.error("broker_pnl_unavailable", error=str(exc))
        raise HTTPException(
            status_code=503,
            detail="Authoritative broker PnL is unavailable; no database estimate was substituted",
        ) from exc


@app.get("/api/active-trades")
async def active_trades():
    async with async_session() as session:
        result = await session.execute(
            select(TradeRecord).where(TradeRecord.status.in_(("open", "reconcile")))
        )
        rows = result.scalars().all()
        trades = []
        for r in rows:
            from src.models.schemas import MarketType

            adapter = registry.get(MarketType(r.market))
            quote = None
            pnl = None
            try:
                quote = await adapter.get_quote(r.symbol)
                pnl = (quote.price - r.entry_price) / r.entry_price * 100
                if r.direction == "SHORT":
                    pnl = -pnl
            except Exception as exc:  # noqa: BLE001
                logger.warning("active_trade_quote_unavailable", symbol=r.symbol, error=str(exc))
            risk = abs(r.entry_price - r.stop_loss)
            reward = abs(r.target_price - r.entry_price)
            rr = reward / risk if risk > 0 else 0
            committee = (
                await session.execute(
                    select(AgentMemo)
                    .where(
                        AgentMemo.trace_id == r.trace_id,
                        AgentMemo.stage == "committee",
                    )
                    .order_by(desc(AgentMemo.created_at))
                    .limit(1)
                )
            ).scalar_one_or_none()
            payload = (committee.payload if committee else None) or {}
            desk_rows = (
                await session.execute(
                    select(AgentMemo)
                    .where(
                        AgentMemo.trace_id == r.trace_id,
                        AgentMemo.stage.in_(
                            ("news", "fundamental", "technical", "quant", "bull", "bear")
                        ),
                    )
                    .order_by(AgentMemo.created_at)
                )
            ).scalars().all()
            desks = []
            for d in desk_rows:
                p = d.payload or {}
                desks.append(
                    {
                        "role": d.stage,
                        "stance": p.get("stance") or "",
                        "summary": p.get("summary") or d.memo,
                        "points": (p.get("points") or [])[:6],
                    }
                )
            trades.append(
                {
                    "symbol": r.symbol,
                    "market": r.market,
                    "direction": r.direction,
                    "status": r.status,
                    "entry": r.entry_price,
                    "current": quote.price if quote else None,
                    "stop": r.stop_loss,
                    "target": r.target_price,
                    "pnl_pct": round(pnl, 2) if pnl is not None else None,
                    "risk_reward": round(rr, 1),
                    "timeframe": "1H",
                    "thesis": payload.get("thesis") or (committee.memo if committee else ""),
                    "bull_case": payload.get("bull_case") or [],
                    "bear_case": payload.get("bear_case") or [],
                    "risk_summary": payload.get("risk_summary") or "",
                    "desks": desks,
                }
            )
        return trades


def _utc_iso(value: datetime | None) -> str:
    if value is None:
        return ""
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    else:
        value = value.astimezone(UTC)
    return value.isoformat()


def _research_analysis_bounds(
    period: str, selected_date: str | None, now: datetime | None = None
) -> tuple[datetime, datetime, str]:
    """Return naive UTC entry-time bounds and a label for a New York date range."""
    period = period.strip().lower()
    today = datetime.strptime(trade_date(now), "%Y-%m-%d").date()
    if period == "date":
        try:
            start_day = datetime.strptime(selected_date or "", "%Y-%m-%d").date()
        except ValueError as exc:
            raise HTTPException(
                status_code=400, detail="date must use YYYY-MM-DD when period=date"
            ) from exc
        if start_day.isoformat() != selected_date:
            raise HTTPException(
                status_code=400, detail="date must use YYYY-MM-DD when period=date"
            )
        end_day = start_day + timedelta(days=1)
        label = f"Selected date (NY) · {start_day.isoformat()}"
    elif period == "day":
        start_day = today
        end_day = start_day + timedelta(days=1)
        label = f"Today (NY) · {start_day.isoformat()}"
    elif period == "week":
        start_day = today - timedelta(days=today.weekday())
        end_day = start_day + timedelta(days=7)
        label = (
            f"This week (NY) · {start_day.isoformat()} to "
            f"{(end_day - timedelta(days=1)).isoformat()}"
        )
    elif period == "month":
        start_day = today.replace(day=1)
        end_day = (start_day + timedelta(days=32)).replace(day=1)
        label = f"This month (NY) · {start_day:%Y-%m}"
    else:
        raise HTTPException(
            status_code=400, detail="period must be one of: day, week, month, date"
        )
    return (
        trade_day_start_utc(start_day.isoformat()),
        trade_day_start_utc(end_day.isoformat()),
        label,
    )


@app.get("/api/research-analysis")
async def research_analysis(
    limit: int = 100, period: str = "day", date: str | None = None
):
    """Actual paper fills for research; never substitute proposals or planned orders."""
    limit = max(1, min(limit, 200))
    period = period.strip().lower()
    range_start, range_end, range_label = _research_analysis_bounds(period, date)
    async with async_session() as session:
        rows = (
            await session.execute(
                select(TradeRecord)
                .where(
                    TradeRecord.opened_at >= range_start,
                    TradeRecord.opened_at < range_end,
                )
                .order_by(desc(TradeRecord.opened_at), desc(TradeRecord.id))
                .limit(limit)
            )
        ).scalars().all()

    metadata = {}
    if rows:
        from src.models.schemas import MarketType

        try:
            adapter = registry.get(MarketType.US_EQUITY)
            metadata = {item.symbol: item for item in await adapter.get_universe()}
        except Exception as exc:  # noqa: BLE001
            # Names are supplementary. A broker metadata outage must not hide fills.
            logger.warning("research_analysis_names_unavailable", error=str(exc)[:500])

    trades = []
    for row in rows:
        symbol_metadata = metadata.get(row.symbol)
        quantity = row.initial_quantity if row.initial_quantity is not None else row.quantity
        aggregate_net_pnl = row.realized_pnl if row.status == "closed" else None
        net_pnl_per_unit = (
            aggregate_net_pnl / quantity
            if aggregate_net_pnl is not None and quantity and quantity > 0
            else None
        )
        trades.append(
            {
                "trace_id": row.trace_id,
                "symbol": row.symbol,
                "equity_name": symbol_metadata.name if symbol_metadata else None,
                "market": row.market,
                "direction": row.direction,
                "entry_price": row.entry_price,
                "exit_price": row.exit_price,
                "net_pnl_per_unit": net_pnl_per_unit,
                "aggregate_net_pnl": aggregate_net_pnl,
                "quantity": quantity,
                "remaining_quantity": row.quantity,
                "status": row.status,
                "executed_at": _utc_iso(row.opened_at),
                "exited_at": _utc_iso(row.closed_at),
            }
        )
    return {
        "as_of": datetime.now(UTC).isoformat(),
        "period": period,
        "range_label": range_label,
        "trades": trades,
    }


@app.get("/api/risk")
async def risk_overview():
    return await risk_agent.get_risk_overview()


@app.get("/api/learning")
async def learning_snapshot():
    return await learn_agent.get_snapshot()


@app.get("/api/llm-usage")
async def llm_usage():
    from src.llm.usage import get_usage_snapshot

    return await get_usage_snapshot()


@app.get("/api/pipeline")
async def pipeline_status():
    ui_stages = ["scan", "analyze", "analysts", "setup", "risk", "paper_trade", "monitor", "learn"]
    stage_map = {
        "scan": "scan",
        "research": "scan",
        "analyze": "analyze",
        "analysts": "analysts",
        "news": "analysts",
        "fundamental": "analysts",
        "technical": "analysts",
        "quant": "analysts",
        "bull": "analysts",
        "bear": "analysts",
        "backtest": "setup",
        "risk": "risk",
        "committee": "paper_trade",
        "execute": "paper_trade",
        "monitor": "monitor",
        "learn": "learn",
    }
    cutoff = datetime.now(UTC).replace(tzinfo=None) - timedelta(minutes=3)
    counts = {s: 0 for s in ui_stages}

    async with async_session() as session:
        counts["scan"] = await session.scalar(
            select(func.count(ScanResult.id)).where(ScanResult.scanned_at >= cutoff)
        ) or 0
        memo_rows = (
            await session.execute(
                select(AgentMemo.stage, func.count(AgentMemo.id))
                .where(AgentMemo.created_at >= cutoff)
                .group_by(AgentMemo.stage)
            )
        ).all()
        committee_decisions = 0
        execution_events = 0
        for stage, n in memo_rows:
            mapped = stage_map.get(stage)
            if mapped:
                counts[mapped] += n
            if stage == "committee":
                committee_decisions += n
            elif stage == "execute":
                execution_events += n
        open_trades = await session.scalar(
            select(func.count(TradeRecord.id)).where(
                TradeRecord.status.in_(("open", "reconcile"))
            )
        ) or 0
        if open_trades:
            counts["monitor"] += open_trades
        qualified_setups = await session.scalar(
            select(func.count(TradeSetupRecord.id)).where(
                TradeSetupRecord.created_at >= cutoff,
                TradeSetupRecord.status == "scored",
            )
        ) or 0
        best = await session.scalar(
            select(func.max(TradeSetupRecord.total_score)).where(
                TradeSetupRecord.created_at >= cutoff
            )
        )

    lit = [s for s in ui_stages if counts[s] > 0]
    active = lit[-1] if lit else "scan"
    if counts["analyze"] and counts["analysts"] == 0:
        if qualified_setups:
            blocked = "Analyze qualified names; waiting on specialist desks."
        elif best is not None:
            blocked = (
                f"Recent candidates rejected below {settings.flag_score_threshold}; "
                f"best last 3m: {best:.0f}."
            )
        else:
            blocked = "Recent candidates lacked current valid hourly bars; no setup qualified."
    elif counts["analysts"] and counts["setup"] == 0:
        blocked = f"Analysts reporting; need ≥{settings.top_setup_score_threshold} to reach backtest. Best last 3m: {best:.0f}" if best else f"Analysts reporting; need ≥{settings.top_setup_score_threshold} to reach backtest."
    elif counts["setup"] and counts["risk"] == 0:
        blocked = "Historical integrity checks are running; no setup has passed yet."
    elif open_trades:
        blocked = None
    elif counts["paper_trade"]:
        blocked = (
            "Committee decisions are not order executions; "
            "no paper position is currently active."
        )
    else:
        blocked = "No paper trades yet — later stages wait on a passing setup."

    return {
        "stages": ui_stages,
        "counts": counts,
        "committee_decisions": committee_decisions,
        "execution_events": execution_events,
        "lit": lit,
        "active": active,
        "blocked": blocked,
        "mode": settings.trading_mode,
        "execution_mode": "paper" if settings.order_submission_enabled else "shadow",
        "order_submission_enabled": settings.order_submission_enabled,
    }


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard():
    return DASHBOARD_HTML


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AI TRADER v1.0</title>
<style>
  :root { --bg: #f5f0e8; --accent: #e85d04; --dark: #1a1a1a; --green: #2d6a4f; --red: #d00000; --muted: #555; }
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { font-family: 'Courier New', monospace; background: var(--bg); color: var(--dark); padding: 20px; }
  .header { border: 2px solid var(--dark); padding: 16px; margin-bottom: 20px; display: flex; justify-content: space-between; align-items: center; gap: 16px; }
  .header h1 { color: var(--accent); font-size: 28px; letter-spacing: 2px; }
  .header .meta { font-size: 12px; text-align: right; overflow-wrap: anywhere; }
  .tabs { display: flex; gap: 10px; margin-bottom: 20px; }
  .tab-button { border: 2px solid var(--dark); background: white; color: var(--dark); padding: 10px 18px; font: bold 13px 'Courier New', monospace; text-transform: uppercase; cursor: pointer; }
  .tab-button:hover, .tab-button:focus-visible { border-color: var(--accent); outline: 2px solid transparent; }
  .tab-button.active { background: var(--accent); border-color: var(--accent); color: white; }
  .view[hidden] { display: none !important; }
  .research-meta { color: var(--muted); font-size: 12px; line-height: 1.6; margin-bottom: 12px; }
  .research-controls { display: flex; align-items: center; flex-wrap: wrap; gap: 8px 12px; margin-bottom: 12px; font-size: 12px; }
  .research-controls label { font-weight: bold; }
  .research-controls select, .research-controls input { border: 2px solid var(--dark); background: white; color: var(--dark); padding: 7px 9px; font: 12px 'Courier New', monospace; }
  .research-controls select:focus-visible, .research-controls input:focus-visible { border-color: var(--accent); outline: 2px solid transparent; }
  .research-controls [hidden] { display: none; }
  #research-table { min-width: 1480px; }
  .grid { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 16px; margin-bottom: 16px; }
  .panel { border: 2px solid var(--dark); padding: 16px; background: white; min-width: 0; overflow-wrap: break-word; }
  .panel h2 { color: var(--accent); font-size: 14px; margin-bottom: 12px; text-transform: uppercase; letter-spacing: 1px; }
  .table-wrap { width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th { text-align: left; border-bottom: 2px solid var(--dark); padding: 6px 8px; font-size: 11px; text-transform: uppercase; }
  td { padding: 6px 8px; border-bottom: 1px solid #ddd; }
  .up { color: var(--green); }
  .down { color: var(--red); }
  .funnel { display: flex; align-items: center; gap: 12px; padding: 12px 0; }
  .funnel-step { text-align: center; padding: 12px 20px; border: 2px solid var(--dark); font-weight: bold; }
  .funnel-arrow { font-size: 20px; color: var(--accent); }
  .funnel-meta { font-size: 12px; color: var(--muted); margin-left: 12px; }
  .pipeline { display: flex; gap: 8px; margin-top: 16px; flex-wrap: wrap; }
  .pipe-step { padding: 8px 16px; border: 2px solid var(--dark); font-size: 12px; text-transform: uppercase; }
  .pipe-step.lit { background: #f4d6c4; border-color: var(--accent); }
  .pipe-step.active { background: var(--accent); color: white; border-color: var(--accent); }
  .pipe-note { font-size: 12px; margin-top: 10px; color: #555; }
  .risk-safe { color: var(--green); font-weight: bold; }
  .risk-warn { color: var(--accent); font-weight: bold; }
  .score-bar { height: 8px; background: #ddd; margin-top: 4px; }
  .score-fill { height: 100%; background: var(--accent); }
  .status-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: var(--green); margin-right: 6px; animation: pulse 2s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.4; } }
  .full-width { grid-column: 1 / -1; }
  .pnl-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  .pnl-block { border: 1px solid #ddd; padding: 12px; }
  .pnl-block h3 { font-size: 12px; letter-spacing: 1px; margin-bottom: 8px; }
  .pnl-row { display: flex; justify-content: space-between; font-size: 14px; line-height: 1.9; }
  .pnl-net { font-size: 18px; font-weight: bold; border-top: 2px solid var(--dark); margin-top: 8px; padding-top: 8px; }
  .desk-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .desk-card { border: 1px solid #ddd; padding: 10px; }
  .desk-card h3 { font-size: 14px; margin-bottom: 6px; }
  .desk-role { margin-top: 8px; padding-top: 8px; border-top: 1px solid #eee; }
  .desk-points { margin: 4px 0 0 16px; font-size: 12px; line-height: 1.45; }
  .thesis { font-size: 13px; margin: 8px 0; line-height: 1.5; }
  .trade-card { border: 1px solid #ddd; padding: 10px; margin-bottom: 10px; min-width: 0; }
  .case-grid { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 10px; margin-top: 8px; }
  @media (max-width: 800px) {
    body { padding: 14px; }
    .header h1 { font-size: 24px; }
    .grid, .desk-grid { grid-template-columns: minmax(0, 1fr); }
  }
  @media (max-width: 640px) {
    body { padding: 10px; }
    .header { padding: 12px; margin-bottom: 12px; flex-direction: column; align-items: stretch; gap: 10px; }
    .header h1 { font-size: 23px; letter-spacing: 1px; }
    .header .meta { font-size: 11px; text-align: left; }
    .tabs { margin-bottom: 12px; }
    .tab-button { flex: 1; padding: 10px 8px; font-size: 11px; }
    .panel { padding: 12px; }
    .panel h2 { font-size: 13px; letter-spacing: 0.5px; line-height: 1.4; }
    .pipeline { gap: 6px; margin-top: 12px; }
    .pipe-step { padding: 8px 10px; font-size: 11px; }
    .funnel { flex-direction: column; align-items: stretch; gap: 8px; }
    .funnel-step { padding: 10px 12px; }
    .funnel-arrow { line-height: 1; text-align: center; transform: rotate(90deg); }
    .funnel-meta { margin: 4px 0 0; text-align: center; line-height: 1.5; }
    .pnl-grid, .case-grid { grid-template-columns: minmax(0, 1fr); gap: 10px; }
    .pnl-block { padding: 10px; }
    .pnl-row { flex-wrap: wrap; gap: 4px 12px; font-size: 13px; line-height: 1.6; }
    .pnl-net { font-size: 16px; }
    .table-wrap { margin: 0 -4px; padding: 0 4px 4px; width: calc(100% + 8px); }
    table { min-width: 460px; font-size: 12px; }
    th, td { padding: 6px; }
    #risk-panel, #learning-panel, #llm-panel { line-height: 1.7 !important; overflow-wrap: anywhere; }
  }
  @media (max-width: 380px) {
    .pipe-step { flex: 1 1 calc(50% - 6px); padding: 8px 6px; text-align: center; }
  }
  @media (prefers-reduced-motion: reduce) {
    .status-dot { animation: none; }
  }
</style>
</head>
<body>
<div class="header">
  <div>
    <h1>AI TRADER</h1>
    <div style="font-size:12px;margin-top:4px;">BUILT WITH CLAUDE CODE · v1.0</div>
  </div>
  <div class="meta">
    <div><span class="status-dot"></span><span id="refresh-status">STARTING</span></div>
    <div id="mode">MODE: PAPER</div>
    <div id="timestamp">LAST FULL UPDATE: NONE</div>
  </div>
</div>

<nav class="tabs" role="tablist" aria-label="Dashboard views">
  <button type="button" id="overview-tab" class="tab-button active" role="tab" aria-selected="true" aria-controls="overview-view">Overview</button>
  <button type="button" id="research-tab" class="tab-button" role="tab" aria-selected="false" aria-controls="research-view">Research Analysis</button>
</nav>

<main id="overview-view" class="view" role="tabpanel" aria-labelledby="overview-tab">
<div class="panel full-width">
  <h2>P&amp;L · Profit &amp; Loss <span style="font-weight:normal;font-size:11px;color:#555;">(Alpaca paper fills)</span></h2>
  <div class="pnl-grid" id="pnl-panel"></div>
</div>

<div class="panel full-width">
  <h2>Pipeline</h2>
  <div class="pipeline" id="pipeline"></div>
  <div class="pipe-note" id="pipeline-note"></div>
</div>

<div class="panel full-width">
  <h2>Funnel · Quality Over Quantity</h2>
  <div class="funnel" id="funnel"></div>
</div>

<div class="grid">
  <div class="panel">
    <h2>Live Scan Feed</h2>
    <div class="table-wrap" role="region" aria-label="Live scan feed" tabindex="0">
      <table>
        <thead><tr><th>Ticker</th><th>Price</th><th>Volume</th><th>Momentum</th><th>Status</th></tr></thead>
        <tbody id="scan-feed"></tbody>
      </table>
    </div>
  </div>
  <div class="panel">
    <h2>Analysis &amp; Qualified Setups</h2>
    <div class="table-wrap" role="region" aria-label="Analysis and qualified setups" tabindex="0">
      <table>
        <thead><tr><th>Symbol</th><th>Dir</th><th>Score</th><th>Entry</th><th>Target</th><th>Status</th></tr></thead>
        <tbody id="top-setups"></tbody>
      </table>
    </div>
  </div>
</div>

<div class="panel full-width">
  <h2>Analyst Desk · News · Fundamental · Technical · Quant · Bull · Bear</h2>
  <div id="analyst-desk" class="desk-grid"></div>
</div>

<div class="panel full-width">
  <h2>Active Paper Trades · Thesis</h2>
  <div id="active-trades"></div>
</div>

<div class="grid">
  <div class="panel">
    <h2>Risk Overview</h2>
    <div id="risk-panel" style="font-size:14px;line-height:2;"></div>
    <h2 style="margin-top:16px;">Learning Engine</h2>
    <div id="learning-panel" style="font-size:14px;line-height:2;"></div>
    <h2 style="margin-top:16px;">LLM Spend</h2>
    <div id="llm-panel" style="font-size:14px;line-height:2;"></div>
  </div>
</div>
</main>

<main id="research-view" class="view" role="tabpanel" aria-labelledby="research-tab" hidden>
  <div class="panel full-width">
    <h2>Research Analysis · Executed Paper Positions</h2>
    <div class="research-controls" role="group" aria-label="Executed position date range">
      <label for="research-period">Date range</label>
      <select id="research-period">
        <option value="day" selected>Today</option>
        <option value="week">This Week</option>
        <option value="month">This Month</option>
        <option value="date">Specific Date</option>
      </select>
      <label for="research-date" id="research-date-label" hidden>Trading date (NY)</label>
      <input type="date" id="research-date" aria-label="Specific New York trading date" hidden>
    </div>
    <div id="research-meta" class="research-meta">Actual Alpaca paper fills; loading execution history...</div>
    <div class="table-wrap" role="region" aria-label="Executed paper position research" tabindex="0">
      <table id="research-table">
        <thead><tr><th>Symbol</th><th>Company Name</th><th>Type</th><th>Side</th><th>Entry Price</th><th>Exit Price</th><th>Net P/L / Unit</th><th>Aggregate Net P/L</th><th>Executed Qty</th><th>Remaining</th><th>Status</th><th>Executed At (UTC)</th><th>Exited At (UTC)</th></tr></thead>
        <tbody id="research-executions"><tr><td colspan="13">Loading executed positions...</td></tr></tbody>
      </table>
    </div>
  </div>
</main>

<script>
const STAGES = [
  {id: 'scan', label: 'SCAN'},
  {id: 'analyze', label: 'ANALYZE'},
  {id: 'analysts', label: 'ANALYSTS'},
  {id: 'setup', label: 'SETUP'},
  {id: 'risk', label: 'RISK'},
  {id: 'paper_trade', label: 'COMMITTEE / EXECUTE'},
  {id: 'monitor', label: 'MONITOR'},
  {id: 'learn', label: 'LEARN'},
];

const FETCH_TIMEOUT_MS = 8000;
async function fetchJSON(url) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);
  try {
    const r = await fetch(url, {signal: controller.signal});
    if (!r.ok) throw new Error(`${url} returned HTTP ${r.status}`);
    return await r.json();
  } finally {
    clearTimeout(timeout);
  }
}

async function loadSection(url, render, renderUnavailable = false) {
  try {
    render(await fetchJSON(url));
    return true;
  } catch (error) {
    console.error(`Dashboard section failed: ${url}`, error);
    if (renderUnavailable) {
      try {
        render(null);
      } catch (renderError) {
        console.error(`Dashboard unavailable-state rendering failed: ${url}`, renderError);
      }
    }
    return false;
  }
}

function fmtPct(v) {
  const cls = v >= 0 ? 'up' : 'down';
  const arrow = v >= 0 ? '▲' : '▼';
  return `<span class="${cls}">${arrow} ${Math.abs(v).toFixed(1)}%</span>`;
}

function finiteNumber(value) {
  return value !== null && value !== undefined && value !== '' && Number.isFinite(Number(value));
}

function fmtPrice(value) {
  if (!finiteNumber(value)) return 'unavailable';
  return '$' + Number(value).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 4});
}

function fmtQuantity(value) {
  if (!finiteNumber(value)) return 'unavailable';
  return Number(value).toLocaleString(undefined, {maximumFractionDigits: 4});
}

function fmtUtc(value) {
  const date = new Date(value);
  if (!value || Number.isNaN(date.getTime())) return 'unavailable';
  return date.toISOString().replace('T', ' ').slice(0, 19) + ' UTC';
}

function fmtUsd(v, forceSign, digits = 2) {
  if (!finiteNumber(v)) return '<span>unavailable</span>';
  const n = Number(v);
  const abs = Math.abs(n).toLocaleString(undefined, {minimumFractionDigits: digits, maximumFractionDigits: digits});
  if (forceSign) {
    const cls = n >= 0 ? 'up' : 'down';
    return `<span class="${cls}">${n >= 0 ? '+' : '-'}$${abs}</span>`;
  }
  return '$' + abs;
}

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function stanceCls(s) {
  s = (s || '').toLowerCase();
  return s === 'bullish' ? 'up' : s === 'bearish' ? 'down' : '';
}

function bullets(items) {
  return (items || []).map(p => `<li>${esc(p)}</li>`).join('');
}

function validPnlBucket(bucket) {
  return bucket && ['profit', 'loss', 'net', 'wins', 'losses', 'trades']
    .every(field => finiteNumber(bucket[field]));
}

function validPnlSnapshot(value) {
  return value && validPnlBucket(value.daily) && validPnlBucket(value.monthly) &&
    finiteNumber(value.unrealized);
}

function pnlBlock(title, bucket) {
  if (!validPnlBucket(bucket)) {
    return `<div class="pnl-block"><h3>${title}</h3><div>unavailable</div></div>`;
  }
  return `
    <div class="pnl-block">
      <h3>${title}</h3>
      <div class="pnl-row"><span>Profit earned</span><strong class="up">${fmtUsd(bucket.profit)}</strong></div>
      <div class="pnl-row"><span>Total loss</span><strong class="down">${fmtUsd(bucket.loss)}</strong></div>
      <div class="pnl-row"><span>Wins / losses</span><span>${bucket.wins} / ${bucket.losses}</span></div>
      <div class="pnl-row pnl-net"><span>Net</span>${fmtUsd(bucket.net, true)}</div>
    </div>`;
}

function selectView(view) {
  const showResearch = view === 'research';
  document.getElementById('overview-view').hidden = showResearch;
  document.getElementById('research-view').hidden = !showResearch;
  document.getElementById('overview-tab').classList.toggle('active', !showResearch);
  document.getElementById('research-tab').classList.toggle('active', showResearch);
  document.getElementById('overview-tab').setAttribute('aria-selected', String(!showResearch));
  document.getElementById('research-tab').setAttribute('aria-selected', String(showResearch));
}

document.getElementById('overview-tab').addEventListener('click', () => selectView('overview'));
document.getElementById('research-tab').addEventListener('click', () => selectView('research'));

let lastSuccessfulRefresh = null;
function updateRefreshHealth(results) {
  const succeeded = results.filter(Boolean).length;
  const fullSuccess = succeeded === results.length;
  if (fullSuccess) lastSuccessfulRefresh = new Date();
  document.getElementById('refresh-status').textContent = fullSuccess
    ? 'ACTIVE'
    : (succeeded > 0 ? `DEGRADED · ${succeeded}/${results.length} SECTIONS` : 'STALE');
  const stamp = lastSuccessfulRefresh
    ? lastSuccessfulRefresh.toISOString().slice(0,19) + 'Z'
    : 'NONE';
  document.getElementById('timestamp').textContent =
    (fullSuccess ? 'UPDATED: ' : 'LAST FULL UPDATE: ') + stamp;
}

async function refreshDashboard() {
  const sections = [
    loadSection('/api/pipeline', pipeline => {
      const shadow = pipeline.execution_mode === 'shadow';
      document.getElementById('mode').textContent =
        'MODE: ' + pipeline.mode.toUpperCase() + (shadow ? ' · SHADOW' : '');
      const lit = new Set(pipeline.lit || [pipeline.active]);
      document.getElementById('pipeline').innerHTML = STAGES.map(stage => {
        const id = stage.id;
        const cls = id === pipeline.active ? 'active' : (lit.has(id) ? 'lit' : '');
        const n = (pipeline.counts && pipeline.counts[id]) || 0;
        const detail = id === 'paper_trade'
          ? `COMMITTEE ${pipeline.committee_decisions || 0} · EXECUTE ${pipeline.execution_events || 0}`
          : `${stage.label}${n ? ' · ' + n : ''}`;
        return `<div class="pipe-step ${cls}">${detail}</div>`;
      }).join('');
      document.getElementById('pipeline-note').textContent = pipeline.blocked || '';
    }),
    loadSection('/api/pnl', pnl => {
      // Never replace an unavailable authoritative ledger with zeroes.
      const pnlSnapshot = validPnlSnapshot(pnl) ? pnl : null;
      document.getElementById('pnl-panel').innerHTML = pnlSnapshot ? (
        pnlBlock('Today (NY)', pnlSnapshot.daily) + pnlBlock('This month (NY)', pnlSnapshot.monthly) +
        `<div class="pnl-block" style="grid-column:1/-1;">
          <div class="pnl-row"><span>Open positions (unrealized)</span>${fmtUsd(pnlSnapshot.unrealized, true)}</div>
          <div class="pnl-row"><span>Closed round-trips this month</span><span>${pnlSnapshot.monthly.trades}</span></div>
        </div>`
      ) : `<div class="pnl-block" style="grid-column:1/-1;">
          <h3>PnL unavailable</h3>
          <div class="pnl-row"><span>The authoritative broker ledger could not be loaded or validated. No estimate or zero-value substitute is shown.</span></div>
        </div>`;
    }, true),
    loadSection('/api/funnel', funnel => {
      const universe = funnel.scan_universe_size || 0;
      const batch = funnel.scan_batch_size || 0;
      const interval = funnel.scan_interval_sec || 30;
      const universeLabel = funnel.full_market || universe <= 0 ? 'full NYSE/Nasdaq' : universe;
      const batchLabel = batch <= 0 ? 'all names/cycle' : (batch + '/cycle');
      document.getElementById('funnel').innerHTML = `
        <div class="funnel-step">${funnel.scanned.toLocaleString()} SCANNED</div>
        <div class="funnel-arrow">→</div>
        <div class="funnel-step">${funnel.flagged} FLAGGED</div>
        <div class="funnel-arrow">→</div>
        <div class="funnel-step">${funnel.setups} SETUPS</div>
        <div class="funnel-meta">${batchLabel} · ${universeLabel} · every ${interval}s</div>
      `;
    }),
    loadSection('/api/scan-feed', scans => {
      document.getElementById('scan-feed').innerHTML = scans.map(s => `
        <tr>
          <td><strong>${s.symbol}</strong></td>
          <td>$${s.price.toFixed(2)}</td>
          <td>${fmtPct(s.volume_change_pct)}</td>
          <td>${fmtPct(s.momentum_pct)}</td>
          <td>${s.status.toUpperCase()}</td>
        </tr>
      `).join('') || '<tr><td colspan="5">Scanning markets...</td></tr>';
    }),
    loadSection('/api/top-setups', setups => {
      document.getElementById('top-setups').innerHTML = setups.map(s => `
        <tr>
          <td><strong>${esc(s.symbol)}</strong></td>
          <td>${esc(s.direction)}</td>
          <td>${s.total_score.toFixed(0)}/100<div class="score-bar"><div class="score-fill" style="width:${s.total_score}%"></div></div></td>
          <td>${s.entry.toFixed(2)}</td>
          <td>${s.target.toFixed(2)}</td>
          <td class="${s.status === 'below_threshold' ? 'down' : ''}">${esc(s.status.toUpperCase())}</td>
        </tr>
      `).join('') || '<tr><td colspan="6">No analyzed setups yet</td></tr>';
    }),
    loadSection('/api/analysts', analysts => {
      const bySymbol = {};
      for (const a of analysts) (bySymbol[a.symbol] ||= []).push(a);
      const symbols = Object.keys(bySymbol);
      document.getElementById('analyst-desk').innerHTML = symbols.map(sym => {
        const cards = bySymbol[sym].map(a => `
          <div class="desk-role">
            <strong class="${stanceCls(a.stance)}">${esc((a.role || '').toUpperCase())} · ${esc((a.stance || '').toUpperCase())}</strong>
            <span style="font-size:11px;color:#555;"> · ${Math.round((Number(a.confidence) || 0) * 100)}%</span>
            <div style="font-size:12px;margin-top:4px;">${esc(a.memo || '')}</div>
            ${a.points && a.points.length ? `<ul class="desk-points">${bullets(a.points)}</ul>` : ''}
          </div>`).join('');
        return `<div class="desk-card"><h3>${esc(sym)}</h3>${cards}</div>`;
      }).join('') || 'Waiting on specialist desks...';
    }),
    loadSection('/api/active-trades', trades => {
      document.getElementById('active-trades').innerHTML = trades.map(t => `
        <div class="trade-card">
          <div><strong>${esc(t.symbol)}</strong> ${esc(t.direction)} · ${esc((t.status || 'unknown').toUpperCase())} · ${finiteNumber(t.pnl_pct) ? fmtPct(Number(t.pnl_pct)) : 'unavailable'} · 1:${Number(t.risk_reward).toFixed(1)}</div>
          <div style="font-size:12px;">Entry ${Number(t.entry).toFixed(2)} · Now ${finiteNumber(t.current) ? Number(t.current).toFixed(2) : 'unavailable'} · Stop ${Number(t.stop).toFixed(2)} · Target ${Number(t.target).toFixed(2)}</div>
          ${t.thesis ? `<div class="thesis">${esc(t.thesis)}</div>` : ''}
          ${t.risk_summary ? `<div style="font-size:12px;color:#555;">${esc(t.risk_summary)}</div>` : ''}
          <div class="case-grid">
            <div><div class="up">Bull case</div><ul class="desk-points">${bullets(t.bull_case) || '<li>No bull notes</li>'}</ul></div>
            <div><div class="down">Bear case</div><ul class="desk-points">${bullets(t.bear_case) || '<li>No bear notes</li>'}</ul></div>
          </div>
        </div>
      `).join('') || 'No active trades';
    }),
    refreshResearchAnalysis(),
    loadSection('/api/risk', risk => {
      const riskCls = risk.status === 'SAFE' ? 'risk-safe' : 'risk-warn';
      document.getElementById('risk-panel').innerHTML = `
        <div>Account Risk: <strong>${risk.account_risk_pct}%</strong></div>
        <div>Daily Limit: <strong>${risk.daily_risk_limit_pct}%</strong></div>
        <div>Open Positions: <strong>${risk.open_positions}</strong></div>
        <div>Total Exposure: <strong>${risk.total_exposure_pct}%</strong></div>
        <div>Status: <span class="${riskCls}">${risk.status}</span></div>
      `;
    }),
    loadSection('/api/learning', learning => {
      const tradesAnalyzed = Number(learning.trades_analyzed);
      const hasTradeEvidence = Number.isSafeInteger(tradesAnalyzed) && tradesAnalyzed > 0 &&
        finiteNumber(learning.win_rate) && finiteNumber(learning.expectancy);
      const recentTrades = Number(learning.recent_trades);
      const hasRecentEvidence = Number.isSafeInteger(recentTrades) && recentTrades > 0 &&
        finiteNumber(learning.recent_win_rate);
      document.getElementById('learning-panel').innerHTML = `
        <div>Trades Analyzed: <strong>${Number.isSafeInteger(tradesAnalyzed) && tradesAnalyzed >= 0 ? tradesAnalyzed : 'unavailable'}</strong></div>
        <div>Win Rate: <strong>${hasTradeEvidence ? `${Number(learning.win_rate).toFixed(2)}%` : 'Insufficient evidence'}</strong></div>
        <div>Avg Risk/Trade: <strong>${finiteNumber(learning.avg_risk_per_trade) ? `${Number(learning.avg_risk_per_trade).toFixed(2)}%` : 'unavailable'}</strong></div>
        <div>Expectancy: <strong>${hasTradeEvidence ? `${Number(learning.expectancy).toFixed(3)}R` : 'Insufficient evidence'}</strong></div>
        <div>History mode: <strong>Evidence only — Kimi decides; fixed risk gates enforce</strong></div>
        <div>Recent history: <strong>${hasRecentEvidence ? `${recentTrades} trades · ${Number(learning.recent_win_rate).toFixed(2)}% win rate` : 'Insufficient evidence'}</strong></div>
        ${learning.train && Number(learning.train.trades) > 0 && finiteNumber(learning.train.win_rate) && finiteNumber(learning.train.expectancy) ? `<div style="margin-top:8px;font-size:12px;">Legacy in-sample gross study: ${learning.train.trades} trades, WR ${Number(learning.train.win_rate).toFixed(2)}%, gross EV ${Number(learning.train.expectancy).toFixed(3)}R · fitted threshold ${learning.train.min_score ?? '-'} (not applied; no holdout, costs, or proof of profitability)</div>` : ''}
        ${Object.entries(learning.chart_book || {}).map(([tag, row]) => {
          const n = row.n || 0;
          if (!n) return '';
          const wr = n ? ((row.wins || 0) / n * 100).toFixed(0) : '0';
          const avg = n ? ((row.pnl || 0) / n).toFixed(2) : '0';
          return `<div style="margin-top:4px;font-size:12px;">Chart ${esc(tag)}: n=${n}, WR ${wr}%, avg ${avg}%</div>`;
        }).join('')}
        ${(learning.playbook_observations || []).map(r => `<div style="margin-top:4px;font-size:12px;">• ${esc(r)}</div>`).join('')}
        ${(learning.playbook_objections || []).map(r => `<div style="margin-top:4px;font-size:12px;color:#8a1f1f;">• ${esc(r)}</div>`).join('')}
        ${(learning.playbook_supports || []).map(r => `<div style="margin-top:4px;font-size:12px;color:#1f6a3a;">• ${esc(r)}</div>`).join('')}
        <div style="margin-top:8px;font-size:12px;">${esc(learning.last_lesson || '')}</div>
        ${(learning.journals || []).map(j => `<div style="margin-top:8px;font-size:12px;border-top:1px solid #ddd;padding-top:6px;"><strong>${esc(j.symbol)}</strong> — ${esc(j.insights || '')}</div>`).join('')}
      `;
    }),
    loadSection('/api/llm-usage', llm => {
      const llmUncapped = !llm.hard_cap_enforced;
      const llmCls = !llmUncapped && llm.cap_reached ? 'risk-warn' : 'risk-safe';
      document.getElementById('llm-panel').innerHTML = `
        <div>Month: <strong>${llm.month}</strong></div>
        <div>Estimated spend: <strong>$${llm.spent_usd.toFixed(4)}</strong>${llmUncapped ? ' (no application cap)' : ' / $' + llm.cap_usd.toFixed(2) + ' cap'}</div>
        <div>Remaining: <strong>${llmUncapped ? 'Unlimited by application' : '$' + llm.remaining_usd.toFixed(4)}</strong></div>
        <div>Calls: <strong>${llm.call_count}</strong></div>
        <div>Usage: <strong>${llmUncapped ? 'Uncapped' : llm.usage_pct + '%'}</strong></div>
        <div>Status: <span class="${llmCls}">${llmUncapped ? 'ACTIVE · NO APP CAP' : (llm.cap_reached ? 'CAP REACHED' : 'ACTIVE')}</span></div>
        <div class="score-bar" style="margin-top:8px;"><div class="score-fill" style="width:${llmUncapped ? 0 : llm.usage_pct}%"></div></div>
      `;
    }),
  ];
  updateRefreshHealth(await Promise.all(sections));
}

function currentNewYorkDate() {
  const parts = Object.fromEntries(
    new Intl.DateTimeFormat('en-US', {
      timeZone: 'America/New_York', year: 'numeric', month: '2-digit', day: '2-digit',
    }).formatToParts(new Date()).map(part => [part.type, part.value])
  );
  return `${parts.year}-${parts.month}-${parts.day}`;
}

const researchPeriod = document.getElementById('research-period');
const researchDate = document.getElementById('research-date');
const researchDateLabel = document.getElementById('research-date-label');
researchDate.value = currentNewYorkDate();
researchDate.max = researchDate.value;

function researchAnalysisUrl() {
  const params = new URLSearchParams({period: researchPeriod.value});
  if (researchPeriod.value === 'date') params.set('date', researchDate.value);
  return `/api/research-analysis?${params.toString()}`;
}

researchPeriod.addEventListener('change', () => {
  const specificDate = researchPeriod.value === 'date';
  researchDate.hidden = !specificDate;
  researchDateLabel.hidden = !specificDate;
  if (!specificDate || researchDate.value) void refreshResearchAnalysis();
});
researchDate.addEventListener('change', () => {
  if (researchDate.value) void refreshResearchAnalysis();
});

async function refreshResearchAnalysis() {
  return loadSection(researchAnalysisUrl(), research => {
    const researchValid = research && Array.isArray(research.trades) &&
      typeof research.as_of === 'string' && typeof research.range_label === 'string';
    const researchRows = researchValid ? research.trades : [];
    document.getElementById('research-meta').textContent = researchValid
      ? `${research.range_label} · ${researchRows.length} executed paper trade${researchRows.length === 1 ? '' : 's'} · Original fill quantities and UTC execution times · As of ${fmtUtc(research.as_of)}`
      : 'Research analysis is temporarily unavailable; no execution data has been substituted.';
    document.getElementById('research-executions').innerHTML = researchRows.map(t => {
      const side = String(t.direction || '').toUpperCase();
      const sideCls = side === 'SHORT' ? 'down' : 'up';
      return `
        <tr>
          <td><strong>${esc(t.symbol)}</strong></td>
          <td>${esc(t.equity_name || 'Name unavailable')}</td>
          <td>${esc(String(t.market || '').replaceAll('_', ' ').toUpperCase())}</td>
          <td><strong class="${sideCls}">${esc(side)}</strong></td>
          <td>${fmtPrice(t.entry_price)}</td>
          <td>${fmtPrice(t.exit_price)}</td>
          <td>${fmtUsd(t.net_pnl_per_unit, true, 4)}</td>
          <td>${fmtUsd(t.aggregate_net_pnl, true)}</td>
          <td>${fmtQuantity(t.quantity)}</td>
          <td>${fmtQuantity(t.remaining_quantity)}</td>
          <td>${esc(String(t.status || '').toUpperCase())}</td>
          <td>${fmtUtc(t.executed_at)}</td>
          <td>${fmtUtc(t.exited_at)}</td>
        </tr>`;
    }).join('') || `<tr><td colspan="13">${researchValid ? 'No executed paper trades in selected range' : 'Research analysis unavailable'}</td></tr>`;
  }, true);
}

let refreshInFlight = false;
async function refresh() {
  if (refreshInFlight) return;
  refreshInFlight = true;
  try {
    await refreshDashboard();
  } catch (error) {
    console.error('Dashboard refresh failed', error);
  } finally {
    refreshInFlight = false;
  }
}

refresh();
setInterval(refresh, 10000);
</script>
</body>
</html>"""
