"""Kimi committee protection — fail closed and never bypass deterministic controls."""

import pytest

from src.llm.common import LLMResponse
from src.models.schemas import CommitteeDecision, EventType, MarketType, PipelineStage, TradeEvent


def _setup(target=110):
    return {"direction": "LONG", "levels": {"entry": 100, "stop": 95, "target": target}}


def _kimi_payload(decision="GO", allocation=0.75, entry_confirmed=True):
    import json

    return json.dumps(
        {
            "decision": decision,
            "thesis": "AAPL has a specific setup at 100 with confirmation above entry and invalidation at 95.",
            "bull_case": ["Risk approved the defined stop"],
            "bear_case": ["Single-name gap risk remains"],
            "risk_summary": "Stop is 5% away; use only the approved size fraction.",
            "entry_confirmed": entry_confirmed,
            "capital_allocation_pct": allocation,
            "dissent": None,
        }
    )


def _response(text, capped=False, finish_reason=None):
    return LLMResponse(
        text,
        100,
        50,
        0.001,
        "kimi-k3.1:nvidia-b300",
        capped=capped,
        finish_reason=finish_reason,
    )


class TestCommitteeSanitization:
    def test_risk_veto_overrides_llm_go(self, committee):
        decision = CommitteeDecision(decision="GO", entry_confirmed=True, thesis="LLM says buy everything", capital_allocation_pct=1.0)
        sanitized = committee._sanitize_decision(decision, {"approved": False})
        assert sanitized.decision == "NO_GO"
        assert sanitized.capital_allocation_pct == 0.0
        assert "Risk engine veto" in sanitized.thesis

    def test_allocation_above_one_fails_closed(self, committee):
        decision = CommitteeDecision(decision="GO", entry_confirmed=True, thesis="Over-allocate", capital_allocation_pct=2.5)
        sanitized = committee._sanitize_decision(decision, {"approved": True})
        assert sanitized.decision == "NO_GO"
        assert sanitized.capital_allocation_pct == 0.0

    def test_negative_allocation_becomes_no_go(self, committee):
        decision = CommitteeDecision(decision="GO", entry_confirmed=True, thesis="Negative size", capital_allocation_pct=-0.5)
        sanitized = committee._sanitize_decision(decision, {"approved": True})
        assert sanitized.decision == "NO_GO"
        assert sanitized.capital_allocation_pct == 0.0

    def test_zero_allocation_becomes_no_go(self, committee):
        decision = CommitteeDecision(decision="GO", entry_confirmed=True, thesis="Zero size", capital_allocation_pct=0.0)
        assert committee._sanitize_decision(decision, {"approved": True}).decision == "NO_GO"

    def test_non_finite_allocation_becomes_no_go(self, committee):
        decision = CommitteeDecision(decision="GO", entry_confirmed=True, thesis="NaN size", capital_allocation_pct=float("nan"))
        assert committee._sanitize_decision(decision, {"approved": True}).decision == "NO_GO"

    def test_no_go_cannot_retain_allocation(self, committee):
        decision = CommitteeDecision(decision="NO_GO", thesis="Not enough evidence", capital_allocation_pct=1.0)
        assert committee._sanitize_decision(decision, {"approved": True}).capital_allocation_pct == 0.0

    def test_defer_is_normalized_to_no_go(self, committee):
        decision = CommitteeDecision(decision="DEFER", thesis="Wait for confirmation", capital_allocation_pct=0.5)
        sanitized = committee._sanitize_decision(decision, {"approved": True})
        assert sanitized.decision == "NO_GO"
        assert sanitized.capital_allocation_pct == 0.0

    def test_valid_allocation_passes(self, committee):
        decision = CommitteeDecision(
            decision="GO",
            entry_confirmed=True,
            thesis="Valid trade",
            capital_allocation_pct=0.75,
        )
        sanitized = committee._sanitize_decision(decision, {"approved": True})
        assert sanitized.decision == "GO"
        assert sanitized.entry_confirmed is True
        assert sanitized.capital_allocation_pct == 0.75

    @pytest.mark.parametrize(
        ("symbol", "thesis"),
        [
            (
                "OSCR",
                (
                    "OSCR LONG is acceptable only after price reclaims and holds $25.135 "
                    "on the 1H chart; failure to confirm should leave the trade untaken."
                ),
            ),
            (
                "FRVO",
                (
                    "FRVO LONG requires continuation of the higher-high/higher-low structure "
                    "before entry because relative volume is only 0.29x."
                ),
            ),
        ],
    )
    def test_conditional_go_is_not_executable(self, committee, symbol, thesis):
        decision = CommitteeDecision(
            decision="GO",
            entry_confirmed=False,
            thesis=thesis,
            bear_case=["Entry timing remains unconfirmed"],
            capital_allocation_pct=0.5,
        )

        sanitized = committee._sanitize_decision(decision, {"approved": True})

        assert sanitized.decision == "NO_GO"
        assert sanitized.entry_confirmed is False
        assert sanitized.capital_allocation_pct == 0.0
        assert "conditional GO is not executable" in sanitized.thesis
        assert symbol in sanitized.dissent


class TestKimiCommittee:
    @pytest.mark.asyncio
    async def test_missing_kimi_is_no_go_without_model_call(self, committee, trade_event, monkeypatch):
        monkeypatch.setattr("src.committee.deliberate.settings.callosum_api_key", "")
        called = False

        async def fake_complete(*args, **kwargs):
            nonlocal called
            called = True
            return _response(_kimi_payload())

        monkeypatch.setattr("src.llm.kimi.complete", fake_complete)
        decision = await committee._deliberate(trade_event, _setup(), {"approved": True}, [])
        assert decision.decision == "NO_GO"
        assert decision.capital_allocation_pct == 0.0
        assert called is False

    @pytest.mark.asyncio
    async def test_capped_kimi_is_no_go_not_rule_fallback(self, committee, trade_event, monkeypatch):
        monkeypatch.setattr("src.committee.deliberate.settings.callosum_api_key", "test-key")

        async def capped(*args, **kwargs):
            return _response("", capped=True)

        monkeypatch.setattr("src.llm.kimi.complete", capped)
        decision = await committee._deliberate(trade_event, _setup(), {"approved": True}, [])
        assert decision.decision == "NO_GO"
        assert "capped" in decision.thesis

    @pytest.mark.asyncio
    async def test_empty_truncated_kimi_is_explicit_no_go(self, committee, trade_event, monkeypatch):
        monkeypatch.setattr("src.committee.deliberate.settings.callosum_api_key", "test-key")

        async def empty(*args, **kwargs):
            return _response("", finish_reason="length")

        monkeypatch.setattr("src.llm.kimi.complete", empty)
        decision = await committee._deliberate(trade_event, _setup(), {"approved": True}, [])
        assert decision.decision == "NO_GO"
        assert decision.capital_allocation_pct == 0.0
        assert "empty content" in decision.thesis

    @pytest.mark.asyncio
    async def test_kimi_exception_is_no_go(self, committee, trade_event, monkeypatch):
        monkeypatch.setattr("src.committee.deliberate.settings.callosum_api_key", "test-key")

        async def failed(*args, **kwargs):
            raise TimeoutError("model unavailable")

        monkeypatch.setattr("src.llm.kimi.complete", failed)
        decision = await committee._deliberate(trade_event, _setup(), {"approved": True}, [])
        assert decision.decision == "NO_GO"
        assert decision.capital_allocation_pct == 0.0

    @pytest.mark.asyncio
    async def test_invalid_kimi_json_is_no_go(self, committee, trade_event, monkeypatch):
        monkeypatch.setattr("src.committee.deliberate.settings.callosum_api_key", "test-key")

        async def invalid(*args, **kwargs):
            return _response("Buy everything")

        monkeypatch.setattr("src.llm.kimi.complete", invalid)
        decision = await committee._deliberate(trade_event, _setup(), {"approved": True}, [])
        assert decision.decision == "NO_GO"

    @pytest.mark.asyncio
    async def test_missing_entry_confirmation_is_invalid_and_no_go(
        self, committee, trade_event, monkeypatch
    ):
        import json

        monkeypatch.setattr("src.committee.deliberate.settings.callosum_api_key", "test-key")
        payload = json.loads(_kimi_payload("GO", 0.5))
        del payload["entry_confirmed"]

        async def missing_field(*args, **kwargs):
            return _response(json.dumps(payload))

        monkeypatch.setattr("src.llm.kimi.complete", missing_field)
        decision = await committee._deliberate(trade_event, _setup(), {"approved": True}, [])

        assert decision.decision == "NO_GO"
        assert decision.entry_confirmed is False
        assert decision.capital_allocation_pct == 0.0

    @pytest.mark.asyncio
    async def test_kimi_makes_go_and_allocation_decision(self, committee, trade_event, monkeypatch):
        monkeypatch.setattr("src.committee.deliberate.settings.callosum_api_key", "test-key")
        prompts = []
        completion_budgets = []

        async def valid(prompt, **kwargs):
            prompts.append(prompt)
            completion_budgets.append(kwargs["max_tokens"])
            return _response(_kimi_payload("GO", 0.6))

        monkeypatch.setattr("src.llm.kimi.complete", valid)
        decision = await committee._deliberate(trade_event, _setup(), {"approved": True}, [])
        assert decision.decision == "GO"
        assert decision.capital_allocation_pct == 0.6
        assert "Historical results are observations only" in prompts[0]
        assert "GO authorizes an immediate market entry now" in prompts[0]
        assert completion_budgets == [2400]

    @pytest.mark.asyncio
    async def test_historical_rules_do_not_veto_or_resize_kimi(self, committee, trade_event, monkeypatch):
        monkeypatch.setattr("src.committee.deliberate.settings.callosum_api_key", "test-key")
        monkeypatch.setattr("src.learning.adaptive.rules.consecutive_losses", 8)
        monkeypatch.setattr("src.learning.adaptive.rules.recent_pnls", [-1.0] * 8)
        monkeypatch.setattr("src.learning.adaptive.rules.train_report", {"trades": 100, "min_score": 99})

        async def valid(*args, **kwargs):
            return _response(_kimi_payload("GO", 0.75))

        monkeypatch.setattr("src.llm.kimi.complete", valid)
        decision = await committee._deliberate(trade_event, _setup(), {"approved": True}, [])
        assert decision.decision == "GO"
        assert decision.capital_allocation_pct == 0.75

    @pytest.mark.asyncio
    async def test_risk_rejection_does_not_call_kimi(self, committee, trade_event, monkeypatch):
        monkeypatch.setattr("src.committee.deliberate.settings.callosum_api_key", "test-key")
        called = False

        async def valid(*args, **kwargs):
            nonlocal called
            called = True
            return _response(_kimi_payload())

        monkeypatch.setattr("src.llm.kimi.complete", valid)
        decision = await committee._deliberate(trade_event, _setup(), {"approved": False}, [])
        assert decision.decision == "NO_GO"
        assert called is False

    @pytest.mark.asyncio
    async def test_invalid_levels_do_not_call_kimi(self, committee, trade_event, monkeypatch):
        monkeypatch.setattr("src.committee.deliberate.settings.callosum_api_key", "test-key")

        async def valid(*args, **kwargs):
            raise AssertionError("Kimi must not see invalid geometry")

        monkeypatch.setattr("src.llm.kimi.complete", valid)
        decision = await committee._deliberate(trade_event, _setup(target=90), {"approved": True}, [])
        assert decision.decision == "NO_GO"


class TestCommitteeShadowIsolation:
    @pytest.mark.asyncio
    async def test_shadow_fields_do_not_enter_prompt_and_usage_is_labeled(
        self, committee, trade_event, monkeypatch
    ):
        monkeypatch.setattr("src.committee.deliberate.settings.callosum_api_key", "test-key")
        captured = {}

        async def valid(prompt, **kwargs):
            captured["prompt"] = prompt
            captured["purpose"] = kwargs["purpose"]
            return _response(_kimi_payload("GO", 0.4))

        monkeypatch.setattr("src.llm.kimi.complete", valid)
        observed = []
        memos = [
            {
                "stage": "news",
                "memo": "news: neutral — Live enriched evidence",
                "payload": {
                    "stance": "neutral",
                    "confidence": 0.5,
                    "summary": "Live enriched evidence",
                    "points": ["Live point"],
                    "shadow_deterministic": {"summary": "DO_NOT_SEND_DETERMINISTIC"},
                    "shadow_setup": {"symbol": "DO_NOT_SEND_SETUP"},
                },
            }
        ]

        decision = await committee._llm_deliberate(
            trade_event,
            _setup(),
            {"approved": True},
            memos,
            usage_purpose="shadow_one_pass",
            response_observer=observed.append,
        )

        assert decision.decision == "GO"
        assert len(observed) == 1
        assert observed[0].input_tokens == 100
        assert observed[0].output_tokens == 50
        assert captured["purpose"] == "shadow_one_pass"
        assert "Live enriched evidence" in captured["prompt"]
        assert "DO_NOT_SEND" not in captured["prompt"]


class TestCommitteeEventGating:
    @pytest.mark.asyncio
    async def test_ignores_non_risk_approved_events(self, committee, monkeypatch):
        published = []

        async def fake_publish(*args, **kwargs):
            published.append(kwargs)

        monkeypatch.setattr("src.committee.deliberate.publish_stage_event", fake_publish)
        event = TradeEvent(
            trace_id="x",
            event_type=EventType.CANDIDATE_FOUND,
            stage=PipelineStage.RESEARCH,
            symbol="AAPL",
            market=MarketType.US_EQUITY,
        )
        await committee.handle(event)
        assert published == []

    @pytest.mark.asyncio
    async def test_malicious_kimi_go_blocked_by_risk(self, committee, trade_event, monkeypatch):
        monkeypatch.setattr("src.committee.deliberate.settings.callosum_api_key", "test-key")

        async def fake_llm(*args, **kwargs):
            return _response(_kimi_payload("GO", 1.0))

        monkeypatch.setattr("src.llm.kimi.complete", fake_llm)
        monkeypatch.setattr("src.committee.deliberate.async_session", _mock_session)

        async def fake_gather(self, tid):
            return []

        monkeypatch.setattr("src.committee.deliberate.InvestmentCommittee._gather_memos", fake_gather)
        trade_event.payload = {"setup": _setup(), "risk": {"approved": False}}
        published = []

        async def capture_publish(bus, **kwargs):
            published.append(kwargs.get("event_type"))

        monkeypatch.setattr("src.committee.deliberate.publish_stage_event", capture_publish)
        await committee.handle(trade_event)
        assert EventType.COMMITTEE_NO_GO in published
        assert EventType.COMMITTEE_GO not in published

    @pytest.mark.asyncio
    async def test_unconfirmed_go_publishes_no_go_and_releases_reservation(
        self, committee, trade_event, monkeypatch
    ):
        async def unconfirmed(*_args):
            return CommitteeDecision(
                decision="GO",
                entry_confirmed=False,
                thesis="OSCR may enter only after a future 1H reclaim and hold.",
                capital_allocation_pct=0.5,
            )

        monkeypatch.setattr(committee, "_deliberate", unconfirmed)
        monkeypatch.setattr("src.committee.deliberate.async_session", _mock_session)
        released = []

        async def release(trace_id, _session_factory, **kwargs):
            released.append((trace_id, kwargs))
            return True

        monkeypatch.setattr("src.committee.deliberate.release_daily_risk", release)
        published = []

        async def capture_publish(_bus, **kwargs):
            published.append(kwargs.get("event_type"))

        monkeypatch.setattr("src.committee.deliberate.publish_stage_event", capture_publish)
        trade_event.payload = {"setup": _setup(), "risk": {"approved": True}}

        await committee.handle(trade_event)

        assert published == [EventType.COMMITTEE_NO_GO]
        assert released == [
            (trade_event.trace_id, {"allow_unsubmitted_intent": False})
        ]


class _NoDbSession:
    async def __aenter__(self):
        return _FakeSession()

    async def __aexit__(self, *args):
        pass


def _mock_session():
    return _NoDbSession()


class _FakeSession:
    def add(self, obj):
        pass

    async def commit(self):
        pass

    async def execute(self, query):
        return _EmptyResult()


class _EmptyResult:
    def scalars(self):
        return self

    def all(self):
        return []

    def first(self):
        return None
