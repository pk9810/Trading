"""Compare two-pass and one-pass Kimi decisions without publishing trade events.

Dry-run is the default. --execute makes one provider attempt per path per case,
records usage under shadow-specific purposes, and never imports an execution agent.
"""

import argparse
import asyncio
import copy
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

from sqlalchemy import select

from src.committee.deliberate import InvestmentCommittee
from src.config import settings
from src.models.db import AgentMemo, async_session, engine
from src.models.schemas import (
    AnalystReport,
    EventType,
    MarketType,
    PipelineStage,
    TradeEvent,
)

DESK_STAGES = ("news", "fundamental", "technical", "quant", "bull", "bear")
INPUT_STAGES = ("research", "analyze", *DESK_STAGES, "backtest", "risk")
MAX_CASES = 12


def configure_shadow_safety() -> None:
    """Require paper configuration and disable submission in this process only."""
    if not settings.is_paper or not settings.alpaca_paper:
        raise RuntimeError("Shadow comparison requires TRADING_MODE=paper and ALPACA_PAPER=true")
    settings.order_submission_enabled = False


def _memo_dict(row: AgentMemo) -> dict:
    return {
        "id": row.id,
        "stage": row.stage,
        "memo": row.memo,
        "payload": copy.deepcopy(row.payload or {}),
        "created_at": row.created_at,
    }


def _live_memos(memos: list[dict]) -> list[dict]:
    """Remove research-only fields from the exact live committee evidence."""
    cleaned = []
    for memo in memos:
        item = copy.deepcopy(memo)
        if item["stage"] in DESK_STAGES:
            item["payload"] = {
                key: value
                for key, value in (item.get("payload") or {}).items()
                if not key.startswith("shadow_")
            }
        cleaned.append(item)
    return cleaned


def deterministic_memos(memos: list[dict]) -> list[dict]:
    """Replace enriched desks with their captured deterministic drafts."""
    replaced = []
    found = set()
    for original in memos:
        memo = copy.deepcopy(original)
        stage = memo["stage"]
        if stage in DESK_STAGES:
            draft = (memo.get("payload") or {}).get("shadow_deterministic")
            report = AnalystReport.model_validate(draft)
            if report.role != stage:
                raise ValueError(f"Shadow desk role mismatch for {stage}")
            memo["payload"] = report.model_dump()
            memo["memo"] = f"{report.role}: {report.stance} — {report.summary}"
            found.add(stage)
        else:
            memo["payload"] = {
                key: value
                for key, value in (memo.get("payload") or {}).items()
                if not key.startswith("shadow_")
            }
        replaced.append(memo)
    if found != set(DESK_STAGES):
        raise ValueError("Shadow case does not contain all six deterministic desks")
    return replaced


def _seconds(later, earlier) -> float | None:
    if later is None or earlier is None:
        return None
    return round(max(0.0, (later - earlier).total_seconds()), 3)


async def load_cases(limit: int, trace_id: str | None = None) -> list[dict]:
    """Load real paper decisions that contain the additive deterministic snapshot."""
    cases = []
    async with async_session() as session:
        query = select(AgentMemo).where(AgentMemo.stage == "committee")
        if trace_id:
            query = query.where(AgentMemo.trace_id == trace_id)
        else:
            query = query.order_by(AgentMemo.created_at.desc()).limit(max(50, limit * 10))
        baselines = (await session.execute(query)).scalars().all()

        for baseline in baselines:
            rows = (
                (
                    await session.execute(
                        select(AgentMemo)
                        .where(
                            AgentMemo.trace_id == baseline.trace_id,
                            AgentMemo.stage.in_(INPUT_STAGES),
                        )
                        .order_by(AgentMemo.id)
                    )
                )
                .scalars()
                .all()
            )
            memos = [_memo_dict(row) for row in rows]
            by_stage = {memo["stage"]: memo for memo in memos}
            if not set(DESK_STAGES).issubset(by_stage) or not {"analyze", "risk"}.issubset(by_stage):
                continue
            news_payload = by_stage["news"]["payload"]
            setup = news_payload.get("shadow_setup")
            analyst_llm_seconds = news_payload.get("shadow_analyst_llm_seconds")
            risk = by_stage["risk"]["payload"]
            if (
                not isinstance(setup, dict)
                or isinstance(analyst_llm_seconds, bool)
                or not isinstance(analyst_llm_seconds, (int, float))
                or not math.isfinite(analyst_llm_seconds)
                or analyst_llm_seconds < 0
                or not risk.get("approved")
            ):
                continue
            try:
                one_pass_memos = deterministic_memos(memos)
            except (TypeError, ValueError):
                continue
            analyze = by_stage["analyze"]
            scores = setup.get("scores") or {}
            total_score = float(
                analyze["payload"].get("total_score")
                or sum(value for value in scores.values() if isinstance(value, (int, float)))
                or 0
            )
            cases.append(
                {
                    "trace_id": baseline.trace_id,
                    "symbol": baseline.symbol,
                    "market": baseline.market,
                    "setup": copy.deepcopy(setup),
                    "total_score": total_score,
                    "risk": copy.deepcopy(risk),
                    "memos": memos,
                    "one_pass_memos": one_pass_memos,
                    "baseline_decision": copy.deepcopy(baseline.payload or {}),
                    "analyst_llm_seconds": float(analyst_llm_seconds),
                    "analyst_stage_seconds": _seconds(
                        max(by_stage[stage]["created_at"] for stage in DESK_STAGES),
                        analyze["created_at"],
                    ),
                    "committee_stage_seconds": _seconds(
                        baseline.created_at, by_stage["risk"]["created_at"]
                    ),
                    "baseline_created_at": baseline.created_at.isoformat(),
                }
            )
            if not trace_id and len(cases) >= limit:
                break
            if trace_id:
                break
    return cases


async def compare_case(committee: InvestmentCommittee, case: dict) -> dict:
    """Run each path once; no result is published or passed to an order adapter."""
    event = TradeEvent(
        trace_id=case["trace_id"],
        event_type=EventType.RISK_APPROVED,
        stage=PipelineStage.RISK,
        symbol=case["symbol"],
        market=MarketType(case["market"]),
        payload={"total_score": case["total_score"]},
    )
    paths = (
        ("two_pass", _live_memos(case["memos"])),
        ("one_pass", case["one_pass_memos"]),
    )
    result = {
        "trace_id": case["trace_id"],
        "symbol": case["symbol"],
        "baseline_created_at": case["baseline_created_at"],
        "baseline_decision": case["baseline_decision"],
        "analyst_llm_seconds": case["analyst_llm_seconds"],
        "analyst_stage_seconds": case["analyst_stage_seconds"],
        "committee_stage_seconds": case["committee_stage_seconds"],
    }
    for mode, memos in paths:
        started = perf_counter()
        error = None
        responses = []
        try:
            decision = await committee._llm_deliberate(
                event,
                case["setup"],
                case["risk"],
                memos,
                score_total=case["total_score"],
                usage_purpose=f"shadow_{mode}",
                response_observer=responses.append,
            )
            if decision is not None:
                decision = committee._sanitize_decision(decision, case["risk"])
        except Exception as exc:  # One failed attempt is evidence, never a retry.
            decision = None
            error = str(exc)[:300]
        result[mode] = {
            "valid": decision is not None,
            "latency_seconds": round(perf_counter() - started, 3),
            "decision": decision.model_dump() if decision is not None else None,
            "error": error,
            "model_usage": {
                "accounted_response_count": len(responses),
                "input_tokens": sum(response.input_tokens for response in responses),
                "output_tokens": sum(response.output_tokens for response in responses),
                "estimated_cost_usd": round(
                    sum(response.cost_usd for response in responses), 6
                ),
                "models": sorted({response.model for response in responses}),
            },
        }

    two = result["two_pass"]["decision"]
    one = result["one_pass"]["decision"]
    result["decision_match"] = bool(two and one and two["decision"] == one["decision"])
    result["allocation_delta"] = (
        round(one["capital_allocation_pct"] - two["capital_allocation_pct"], 6)
        if two and one
        else None
    )
    result["estimated_model_savings_seconds"] = round(
        case["analyst_llm_seconds"]
        + result["two_pass"]["latency_seconds"]
        - result["one_pass"]["latency_seconds"],
        3,
    )
    return result


def _usage_totals(paths: list[dict]) -> dict:
    return {
        "accounted_response_count": sum(
            path["model_usage"]["accounted_response_count"] for path in paths
        ),
        "input_tokens": sum(path["model_usage"]["input_tokens"] for path in paths),
        "output_tokens": sum(path["model_usage"]["output_tokens"] for path in paths),
        "estimated_cost_usd": round(
            sum(path["model_usage"]["estimated_cost_usd"] for path in paths), 6
        ),
    }


def _median(values: list[float]) -> float | None:
    return round(median(values), 3) if values else None


def summarize(results: list[dict]) -> dict:
    valid_pairs = [r for r in results if r["two_pass"]["valid"] and r["one_pass"]["valid"]]
    one_pass = [r["one_pass"] for r in results]
    two_pass = [r["two_pass"] for r in results]
    allocation_deltas = [r["allocation_delta"] for r in valid_pairs]
    return {
        "sample_count": len(results),
        "valid_pair_count": len(valid_pairs),
        "decision_agreement_count": sum(r["decision_match"] for r in valid_pairs),
        "decision_agreement_pct": round(
            100 * sum(r["decision_match"] for r in valid_pairs) / len(valid_pairs), 2
        )
        if valid_pairs
        else None,
        "invalid_one_pass_count": sum(not r["valid"] for r in one_pass),
        "invalid_two_pass_count": sum(not r["valid"] for r in two_pass),
        "median_allocation_delta": _median(allocation_deltas),
        "max_absolute_allocation_delta": max(
            (abs(delta) for delta in allocation_deltas), default=None
        ),
        "median_analyst_llm_seconds": _median(
            [r["analyst_llm_seconds"] for r in results]
        ),
        "median_two_pass_committee_seconds": _median(
            [r["latency_seconds"] for r in two_pass if r["valid"]]
        ),
        "median_one_pass_committee_seconds": _median(
            [r["latency_seconds"] for r in one_pass if r["valid"]]
        ),
        "median_estimated_model_savings_seconds": _median(
            [r["estimated_model_savings_seconds"] for r in valid_pairs]
        ),
        "two_pass_model_usage": _usage_totals(two_pass),
        "one_pass_model_usage": _usage_totals(one_pass),
    }


async def run(args: argparse.Namespace) -> dict:
    configure_shadow_safety()
    if not 1 <= args.limit <= MAX_CASES:
        raise RuntimeError(f"--limit must be between 1 and {MAX_CASES}")
    cases = await load_cases(args.limit, args.trace_id)
    if not args.execute:
        return {
            "mode": "dry_run",
            "eligible_case_count": len(cases),
            "cases": [
                {
                    "trace_id": case["trace_id"],
                    "symbol": case["symbol"],
                    "baseline_decision": case["baseline_decision"].get("decision"),
                    "analyst_llm_seconds": case["analyst_llm_seconds"],
                    "baseline_created_at": case["baseline_created_at"],
                }
                for case in cases
            ],
            "order_submission_enabled": settings.order_submission_enabled,
        }
    if not cases:
        raise RuntimeError("No eligible captured paper decisions; collect shadow snapshots first")

    # Load the same non-binding evidence store once for both compared paths.
    from src.learning.adaptive import restore_rules

    await restore_rules(persist_replay=False)
    committee = InvestmentCommittee(None)
    results = [await compare_case(committee, case) for case in cases]
    return {
        "mode": "executed_shadow",
        "paper_only": True,
        "order_submission_enabled": settings.order_submission_enabled,
        "trade_events_published": 0,
        "decision_attempts": len(cases) * 2,
        "usage_purposes": ["shadow_two_pass", "shadow_one_pass"],
        "model_usage_basis": "Accounted model responses; costs are internal estimates",
        "summary": summarize(results),
        "cases": results,
        "interpretation": (
            "Offline paper shadow only. Decision disagreement is not proof of better or worse "
            "trading; review validity, agreement, allocations, latency, and later outcomes."
        ),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Make bounded Kimi shadow calls")
    parser.add_argument("--limit", type=int, default=6, help=f"Cases, maximum {MAX_CASES}")
    parser.add_argument("--trace-id", help="Compare one captured committee trace")
    parser.add_argument("--output", help="Also write the JSON report to this path")
    return parser.parse_args(argv)


async def _amain(args: argparse.Namespace) -> dict:
    try:
        return await run(args)
    finally:
        await engine.dispose()


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    report = asyncio.run(_amain(args))
    rendered = json.dumps(report, indent=2, default=str)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return report


if __name__ == "__main__":
    main()
