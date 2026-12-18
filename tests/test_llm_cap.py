from src.llm.common import parse_json_object
from src.llm.kimi import (
    KIMI,
    MODEL_PRICING,
    _affordable_max_tokens,
    _calc_cost,
    _estimate_max_cost,
)
from src.llm.usage import _bump_usage


def test_bump_usage_tolerates_null_counters():
    class Rec:
        call_count = None
        input_tokens = None
        output_tokens = None
        total_spend_usd = None
        updated_at = None

    rec = Rec()
    _bump_usage(rec, 10, 5, 0.01)
    assert rec.call_count == 1
    assert rec.input_tokens == 10
    assert rec.output_tokens == 5
    assert rec.total_spend_usd == 0.01
    assert rec.updated_at is not None


def test_uncapped_usage_snapshot_never_reports_cap_reached(monkeypatch):
    import asyncio

    from src.llm import usage

    class Result:
        def scalar_one_or_none(self):
            return None

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def execute(self, _query):
            return Result()

    monkeypatch.setattr(usage.settings, "llm_monthly_cap_usd", 0.0)
    monkeypatch.setattr(usage, "async_session", Session)
    snapshot = asyncio.run(usage.get_usage_snapshot())

    assert snapshot["cap_usd"] == 0.0
    assert snapshot["cap_reached"] is False
    assert snapshot["hard_cap_enforced"] is False
    assert snapshot["remaining_usd"] == 0.0
    assert snapshot["usage_pct"] == 0.0


def test_callosum_model_has_conservative_budget_rate():
    assert KIMI == "kimi-k3.1:nvidia-b300"
    assert KIMI in MODEL_PRICING
    # 1M input at $4 plus 500k output at $20 = $14 for internal cap accounting.
    assert _calc_cost(KIMI, 1_000_000, 500_000) == 14.0


def test_affordable_max_tokens_zero_when_budget_exhausted():
    assert _affordable_max_tokens(KIMI, "test prompt", remaining_usd=0, requested=500) == 0


def test_estimate_max_cost_positive():
    assert _estimate_max_cost(KIMI, "x" * 1000, max_tokens=500) > 0


def test_parse_json_object_plain():
    assert parse_json_object('{"insights": "ok"}') == {"insights": "ok"}


def test_parse_json_object_fenced_and_preamble():
    fenced = '```json\n{"what_failed": "late entry"}\n```'
    assert parse_json_object(fenced)["what_failed"] == "late entry"
    preamble = 'Here is the journal:\n{"insights": "specific observation"}\nThanks.'
    assert parse_json_object(preamble)["insights"] == "specific observation"
    assert parse_json_object("") is None
    assert parse_json_object("not json at all") is None
