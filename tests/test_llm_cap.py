from src.llm.client import (
    MODEL_PRICING,
    HAIKU,
    SONNET,
    _affordable_max_tokens,
    _bump_usage,
    _calc_cost,
    _estimate_max_cost,
)


def test_haiku_cheaper_than_sonnet():
    haiku_cost = _calc_cost(HAIKU, 1000, 500)
    sonnet_cost = _calc_cost(SONNET, 1000, 500)
    assert haiku_cost < sonnet_cost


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


def test_calc_cost_haiku():
    # 1M input @ $1 + 500k output @ $5 = $1 + $2.50 = $3.50
    cost = _calc_cost(HAIKU, 1_000_000, 500_000)
    assert abs(cost - 3.50) < 0.01


def test_calc_cost_sonnet():
    cost = _calc_cost(SONNET, 1_000_000, 500_000)
    assert abs(cost - 10.50) < 0.01  # $3 + $7.50


def test_model_pricing_defined():
    assert HAIKU in MODEL_PRICING
    assert SONNET in MODEL_PRICING


def test_affordable_max_tokens_zero_when_budget_exhausted():
    assert _affordable_max_tokens(HAIKU, "test prompt", remaining_usd=0, requested=500) == 0


def test_estimate_max_cost_positive():
    assert _estimate_max_cost(HAIKU, "x" * 1000, max_tokens=500) > 0


def test_parse_json_object_plain():
    from src.llm.client import parse_json_object

    assert parse_json_object('{"insights": "ok"}') == {"insights": "ok"}


def test_parse_json_object_fenced_and_preamble():
    from src.llm.client import parse_json_object

    fenced = '```json\n{"what_failed": "late entry"}\n```'
    assert parse_json_object(fenced)["what_failed"] == "late entry"
    preamble = 'Here is the journal:\n{"insights": "widen stop"}\nThanks.'
    assert parse_json_object(preamble)["insights"] == "widen stop"
    assert parse_json_object("") is None
    assert parse_json_object("not json at all") is None


def test_message_text_skips_thinking_blocks():
    from types import SimpleNamespace

    from src.llm.client import message_text

    msg = SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", text="hidden chain of thought"),
            SimpleNamespace(type="text", text='{"insights": "keep risk tight"}'),
        ]
    )
    assert message_text(msg) == '{"insights": "keep risk tight"}'
