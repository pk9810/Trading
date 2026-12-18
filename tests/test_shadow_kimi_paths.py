import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.committee.deliberate import InvestmentCommittee
from src.llm.common import LLMResponse
from src.models.schemas import AnalystReport, CommitteeDecision


def load_shadow_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "shadow-kimi-paths.py"
    return runpy.run_path(str(path))


def _memos():
    roles = ("news", "fundamental", "technical", "quant", "bull", "bear")
    memos = []
    for index, role in enumerate(roles, start=1):
        draft = AnalystReport(
            role=role,
            stance="neutral",
            confidence=0.5,
            summary=f"Deterministic {role} evidence",
            points=[f"Deterministic {role} point"],
        )
        memos.append(
            {
                "id": index,
                "stage": role,
                "memo": f"{role}: bullish — Enriched {role} evidence",
                "payload": {
                    **draft.model_dump(),
                    "stance": "bullish",
                    "summary": f"Enriched {role} evidence",
                    "shadow_deterministic": draft.model_dump(),
                    "shadow_setup": {"symbol": "AAPL"} if role == "news" else None,
                },
            }
        )
    memos.append(
        {
            "id": 7,
            "stage": "risk",
            "memo": "Risk approved",
            "payload": {"approved": True, "shadow_internal": "not evidence"},
        }
    )
    return memos


def test_deterministic_memos_restore_all_desks_without_mutating_live_evidence():
    shadow = load_shadow_module()
    memos = _memos()

    replaced = shadow["deterministic_memos"](memos)

    assert [m["stage"] for m in replaced[:6]] == list(shadow["DESK_STAGES"])
    assert all(m["payload"]["summary"].startswith("Deterministic") for m in replaced[:6])
    assert all(m["memo"].split(" — ")[1].startswith("Deterministic") for m in replaced[:6])
    assert all("shadow_deterministic" not in m["payload"] for m in replaced)
    assert "shadow_internal" not in replaced[-1]["payload"]
    assert memos[0]["payload"]["summary"] == "Enriched news evidence"


def test_live_memos_remove_all_research_only_fields():
    shadow = load_shadow_module()

    live = shadow["_live_memos"](_memos())

    assert live[0]["payload"]["summary"] == "Enriched news evidence"
    assert all(not key.startswith("shadow_") for key in live[0]["payload"])


@pytest.mark.asyncio
async def test_compare_case_runs_each_path_once_with_shadow_usage_labels(monkeypatch):
    shadow = load_shadow_module()
    memos = _memos()
    case = {
        "trace_id": "shadow-trace",
        "symbol": "AAPL",
        "market": "us_equity",
        "setup": {
            "symbol": "AAPL",
            "direction": "LONG",
            "scores": {"total": 66},
            "levels": {"entry": 100, "stop": 98, "target": 103},
        },
        "total_score": 66,
        "risk": {"approved": True},
        "memos": memos,
        "one_pass_memos": shadow["deterministic_memos"](memos),
        "baseline_decision": {"decision": "GO"},
        "analyst_llm_seconds": 12.0,
        "analyst_stage_seconds": 15.0,
        "committee_stage_seconds": 8.0,
        "baseline_created_at": "2026-12-18T16:00:00",
    }
    committee = InvestmentCommittee(None)
    calls = []

    async def fake_deliberate(
        event, setup, risk, memos, score_total, usage_purpose, response_observer
    ):
        calls.append((usage_purpose, memos[0]["payload"]["summary"]))
        response_observer(
            LLMResponse(
                text="{}",
                input_tokens=100 if usage_purpose == "shadow_two_pass" else 80,
                output_tokens=200 if usage_purpose == "shadow_two_pass" else 150,
                cost_usd=0.002 if usage_purpose == "shadow_two_pass" else 0.0015,
                model="kimi-test",
            )
        )
        return CommitteeDecision(
            decision="GO" if usage_purpose == "shadow_two_pass" else "NO_GO",
            entry_confirmed=usage_purpose == "shadow_two_pass",
            thesis="A sufficiently detailed shadow decision for AAPL",
            bull_case=["Two-pass evidence"],
            bear_case=["One-pass evidence"],
            risk_summary="Defined stop and approved size",
            capital_allocation_pct=0.4 if usage_purpose == "shadow_two_pass" else 0.0,
        )

    monkeypatch.setattr(committee, "_llm_deliberate", fake_deliberate)

    result = await shadow["compare_case"](committee, case)

    assert calls == [
        ("shadow_two_pass", "Enriched news evidence"),
        ("shadow_one_pass", "Deterministic news evidence"),
    ]
    assert result["decision_match"] is False
    assert result["one_pass"]["decision"]["capital_allocation_pct"] == 0.0
    assert result["estimated_model_savings_seconds"] > 0
    assert result["two_pass"]["model_usage"] == {
        "accounted_response_count": 1,
        "input_tokens": 100,
        "output_tokens": 200,
        "estimated_cost_usd": 0.002,
        "models": ["kimi-test"],
    }
    assert result["one_pass"]["model_usage"]["input_tokens"] == 80
    assert committee.bus is None


def test_summary_separates_agreement_from_invalid_outputs():
    shadow = load_shadow_module()
    results = [
        {
            "decision_match": True,
            "allocation_delta": -0.1,
            "analyst_llm_seconds": 10,
            "estimated_model_savings_seconds": 9,
            "two_pass": {
                "valid": True,
                "latency_seconds": 8,
                "model_usage": {
                    "accounted_response_count": 1,
                    "input_tokens": 100,
                    "output_tokens": 200,
                    "estimated_cost_usd": 0.002,
                },
            },
            "one_pass": {
                "valid": True,
                "latency_seconds": 7,
                "model_usage": {
                    "accounted_response_count": 1,
                    "input_tokens": 80,
                    "output_tokens": 150,
                    "estimated_cost_usd": 0.0015,
                },
            },
        },
        {
            "decision_match": False,
            "allocation_delta": None,
            "analyst_llm_seconds": 12,
            "estimated_model_savings_seconds": 5,
            "two_pass": {
                "valid": True,
                "latency_seconds": 10,
                "model_usage": {
                    "accounted_response_count": 1,
                    "input_tokens": 110,
                    "output_tokens": 210,
                    "estimated_cost_usd": 0.0022,
                },
            },
            "one_pass": {
                "valid": False,
                "latency_seconds": 6,
                "model_usage": {
                    "accounted_response_count": 1,
                    "input_tokens": 90,
                    "output_tokens": 2400,
                    "estimated_cost_usd": 0.01,
                },
            },
        },
    ]

    summary = shadow["summarize"](results)

    assert summary["sample_count"] == 2
    assert summary["valid_pair_count"] == 1
    assert summary["decision_agreement_count"] == 1
    assert summary["decision_agreement_pct"] == 100.0
    assert summary["invalid_one_pass_count"] == 1
    assert summary["median_estimated_model_savings_seconds"] == 9.0
    assert summary["median_allocation_delta"] == -0.1
    assert summary["max_absolute_allocation_delta"] == 0.1
    assert summary["median_one_pass_committee_seconds"] == 7.0
    assert summary["two_pass_model_usage"]["input_tokens"] == 210
    assert summary["one_pass_model_usage"]["output_tokens"] == 2550
    assert summary["one_pass_model_usage"]["estimated_cost_usd"] == 0.0115


def test_shadow_safety_requires_paper_and_disables_submission(monkeypatch):
    shadow = load_shadow_module()
    settings = shadow["settings"]
    monkeypatch.setattr(settings, "trading_mode", "live")
    with pytest.raises(RuntimeError, match="requires TRADING_MODE=paper"):
        shadow["configure_shadow_safety"]()

    monkeypatch.setattr(settings, "trading_mode", "paper")
    monkeypatch.setattr(settings, "alpaca_paper", True)
    monkeypatch.setattr(settings, "order_submission_enabled", True)
    shadow["configure_shadow_safety"]()
    assert settings.order_submission_enabled is False


@pytest.mark.asyncio
async def test_executed_shadow_does_not_persist_replayed_history(monkeypatch):
    shadow = load_shadow_module()
    settings = shadow["settings"]
    monkeypatch.setattr(settings, "trading_mode", "paper")
    monkeypatch.setattr(settings, "alpaca_paper", True)
    monkeypatch.setattr(settings, "order_submission_enabled", True)

    async def one_case(*_args):
        return [{"trace_id": "shadow-trace"}]

    async def compare(_committee, case):
        return {"trace_id": case["trace_id"]}

    restore_kwargs = []

    async def restore(*, persist_replay):
        restore_kwargs.append(persist_replay)

    function_globals = shadow["run"].__globals__
    monkeypatch.setitem(function_globals, "load_cases", one_case)
    monkeypatch.setitem(function_globals, "compare_case", compare)
    monkeypatch.setitem(
        function_globals, "summarize", lambda results: {"sample_count": len(results)}
    )
    monkeypatch.setattr("src.learning.adaptive.restore_rules", restore)

    report = await shadow["run"](
        SimpleNamespace(execute=True, limit=1, trace_id=None)
    )

    assert restore_kwargs == [False]
    assert report["order_submission_enabled"] is False
    assert report["trade_events_published"] == 0
    assert report["summary"] == {"sample_count": 1}
