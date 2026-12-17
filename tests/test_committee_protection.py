"""Committee protection — cannot bypass risk engine or inflate allocation."""

import pytest

from src.models.schemas import CommitteeDecision, EventType, MarketType, PipelineStage, TradeEvent


class TestCommitteeSanitization:
    def test_risk_veto_overrides_llm_go(self, committee):
        decision = CommitteeDecision(
            decision="GO",
            thesis="LLM says buy everything",
            bull_case=["YOLO"],
            bear_case=[],
            capital_allocation_pct=1.0,
        )
        sanitized = committee._sanitize_decision(decision, {"approved": False})
        assert sanitized.decision == "NO_GO"
        assert sanitized.capital_allocation_pct == 0.0
        assert "Risk engine veto" in sanitized.thesis

    def test_allocation_clamped_to_one(self, committee):
        decision = CommitteeDecision(
            decision="GO",
            thesis="Over-allocate",
            capital_allocation_pct=2.5,
        )
        sanitized = committee._sanitize_decision(decision, {"approved": True})
        assert sanitized.capital_allocation_pct == 1.0

    def test_negative_allocation_becomes_no_go(self, committee):
        decision = CommitteeDecision(
            decision="GO",
            thesis="Negative size",
            capital_allocation_pct=-0.5,
        )
        sanitized = committee._sanitize_decision(decision, {"approved": True})
        assert sanitized.decision == "NO_GO"
        assert sanitized.capital_allocation_pct == 0.0

    def test_zero_allocation_becomes_no_go(self, committee):
        decision = CommitteeDecision(
            decision="GO",
            thesis="Zero size",
            capital_allocation_pct=0.0,
        )
        sanitized = committee._sanitize_decision(decision, {"approved": True})
        assert sanitized.decision == "NO_GO"

    def test_approved_risk_with_valid_allocation_passes(self, committee):
        decision = CommitteeDecision(
            decision="GO",
            thesis="Valid trade",
            capital_allocation_pct=0.75,
        )
        sanitized = committee._sanitize_decision(decision, {"approved": True})
        assert sanitized.decision == "GO"
        assert sanitized.capital_allocation_pct == 0.75


class TestCommitteeRuleDeliberation:
    def test_no_go_when_score_below_threshold(self, committee, trade_event):
        setup = {
            "direction": "LONG",
            "levels": {"entry": 100, "stop": 95, "target": 110},
            "scores": {"trend": 10, "momentum": 10, "volume": 10, "catalyst": 5, "risk": 5},
        }
        decision = committee._rule_deliberate(
            trade_event, setup, {"approved": True}, score_total=40
        )
        assert decision.decision == "NO_GO"

    def test_no_go_even_with_high_score_if_risk_not_approved(self, committee, trade_event):
        setup = {
            "direction": "LONG",
            "levels": {"entry": 100, "stop": 95, "target": 110},
        }
        decision = committee._rule_deliberate(
            trade_event, setup, {"approved": False}, score_total=95
        )
        assert decision.decision == "NO_GO"

    def test_go_requires_score_80_and_risk_approval(self, committee, trade_event):
        setup = {
            "direction": "LONG",
            "levels": {"entry": 100, "stop": 95, "target": 110},
        }
        decision = committee._rule_deliberate(
            trade_event, setup, {"approved": True, "risk_pct": 0.01}, score_total=85
        )
        assert decision.decision == "GO"
        assert decision.capital_allocation_pct == 0.75

    def test_full_allocation_at_score_90_plus(self, committee, trade_event):
        setup = {
            "direction": "LONG",
            "levels": {"entry": 100, "stop": 95, "target": 110},
        }
        decision = committee._rule_deliberate(
            trade_event, setup, {"approved": True}, score_total=92
        )
        assert decision.capital_allocation_pct == 1.0

    def test_go_thesis_uses_desk_points(self, committee, trade_event):
        setup = {
            "direction": "LONG",
            "levels": {"entry": 100, "stop": 97, "target": 104.5},
        }
        memos = [
            {
                "stage": "technical",
                "memo": "tech",
                "payload": {
                    "stance": "bullish",
                    "summary": "Uptrend stack",
                    "points": ["Last $100 is 1.2% above MA20"],
                },
            },
            {
                "stage": "quant",
                "memo": "quant",
                "payload": {
                    "stance": "bearish",
                    "summary": "Stop inside noise",
                    "points": ["Stop is 0.8% vs ATR 1.5%"],
                },
            },
        ]
        decision = committee._rule_deliberate(
            trade_event, setup, {"approved": True, "risk_pct": 0.01, "position_size": 10},
            score_total=82, memos=memos,
        )
        assert decision.decision == "GO"
        assert "Plan $100.00" in decision.thesis
        assert "technical=bullish" in decision.thesis
        assert any("Uptrend" in p or "MA20" in p for p in decision.bull_case)
        assert any("ATR" in p or "noise" in p for p in decision.bear_case)

    def test_no_go_when_technical_disagrees_with_long(self, committee, trade_event):
        setup = {
            "direction": "LONG",
            "levels": {"entry": 100, "stop": 95, "target": 110},
        }
        memos = [
            {
                "stage": "technical",
                "memo": "tech",
                "payload": {"stance": "bearish", "summary": "Below MA20", "points": ["Downtrend"]},
            }
        ]
        decision = committee._rule_deliberate(
            trade_event, setup, {"approved": True}, score_total=88, memos=memos
        )
        assert decision.decision == "NO_GO"
        assert "bearish" in decision.thesis.lower()

    def test_no_go_when_target_is_below_entry_on_long(self, committee, trade_event):
        setup = {
            "direction": "LONG",
            "levels": {"entry": 36.25, "stop": 35.90, "target": 36.19},
        }
        decision = committee._rule_deliberate(
            trade_event, setup, {"approved": True}, score_total=90
        )
        assert decision.decision == "NO_GO"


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
    async def test_malicious_llm_go_blocked_by_sanitize(self, committee, trade_event, monkeypatch):
        monkeypatch.setattr("src.committee.deliberate.settings.anthropic_api_key", "test-key")

        async def fake_llm(*args, **kwargs):
            from src.llm.client import LLMResponse

            return LLMResponse(
                text='{"decision":"GO","thesis":"hack","bull_case":[],"bear_case":[],"risk_summary":"","capital_allocation_pct":1.0,"dissent":null}',
                input_tokens=100,
                output_tokens=50,
                cost_usd=0.001,
                model="test",
            )

        monkeypatch.setattr("src.llm.client.complete", fake_llm)
        monkeypatch.setattr("src.committee.deliberate.async_session", _mock_session)

        async def fake_gather(self, tid):
            return []

        monkeypatch.setattr("src.committee.deliberate.InvestmentCommittee._gather_memos", fake_gather)

        trade_event.payload = {
            "setup": {"direction": "LONG", "levels": {"entry": 100, "stop": 95, "target": 110}},
            "risk": {"approved": False},
        }

        published = []

        async def capture_publish(bus, **kwargs):
            published.append(kwargs.get("event_type"))

        monkeypatch.setattr("src.committee.deliberate.publish_stage_event", capture_publish)

        await committee.handle(trade_event)
        assert EventType.COMMITTEE_NO_GO in published
        assert EventType.COMMITTEE_GO not in published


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
