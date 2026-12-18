from types import SimpleNamespace

import pytest

from src.agents.learn import LearnAgent, performance_health
from src.learning.adaptive import (
    AdaptiveRules,
    classify_close,
    is_canned_insight,
    lesson_from_close,
)
from src.models.db import SystemKPI


def test_performance_health_requires_samples_and_positive_expectancy():
    assert performance_health(0, 0.0) == "INSUFFICIENT_EVIDENCE"
    assert performance_health(29, 1.0) == "INSUFFICIENT_EVIDENCE"
    assert performance_health(30, float("nan")) == "INSUFFICIENT_EVIDENCE"
    assert performance_health(30, 0.0) == "NEEDS_REVIEW"
    assert performance_health(30, -0.1) == "NEEDS_REVIEW"
    assert performance_health(30, 0.1) == "OBSERVING"


def test_performance_health_values_fit_database_column():
    max_length = SystemKPI.__table__.c.system_health.type.length
    for count, expectancy in ((0, 0.0), (30, float("nan")), (30, -0.1), (30, 0.1)):
        assert len(performance_health(count, expectancy)) <= max_length


def test_existing_kpi_health_column_is_widened_without_trade_changes(monkeypatch):
    from src.models import db

    class Inspector:
        health_length = 16

        def get_table_names(self):
            return ["trades", "system_kpis"]

        def get_columns(self, table):
            if table == "trades":
                return [{"name": name} for name in db._TRADE_ADDITIONS]
            return [
                {"name": "system_health", "type": SimpleNamespace(length=self.health_length)}
            ]

    class Connection:
        def __init__(self):
            self.statements = []

        def execute(self, statement):
            self.statements.append(str(statement))

    connection = Connection()
    monkeypatch.setattr(db, "inspect", lambda _connection: Inspector())

    db._migrate_columns(connection)

    assert connection.statements == [
        "ALTER TABLE system_kpis ALTER COLUMN system_health TYPE VARCHAR(32)"
    ]

    Inspector.health_length = 32
    repeated = Connection()
    db._migrate_columns(repeated)
    assert repeated.statements == []


def test_loss_is_recorded_as_evidence_without_adaptive_controls():
    r = AdaptiveRules()
    r.record_outcome("TY", -0.9, "stop_hit")
    assert r.recent_pnls == [-0.9]
    assert r.consecutive_losses == 1
    assert "TY" in r.last_lesson
    assert not hasattr(r, "min_score")
    assert not hasattr(r, "min_stop_pct")
    assert not hasattr(r, "min_hold_seconds")
    assert not hasattr(r, "require_candle")
    assert not hasattr(r, "symbol_blocked")
    assert r.snapshot()["evidence_only"] is True


def test_close_anomalies_are_observations_not_candle_rules():
    r = AdaptiveRules()
    assert "fake_target" in classify_close("TG", -0.87, "target_hit", 8.06, 7.4, 7.68)
    r.record_outcome("TG", -0.87, "target_hit", 8.06, 7.4, 7.68)
    r.record_outcome("FC", -0.43, "target_hit", 19.55, 19.0, 19.4)
    assert r.patterns["fake_target"] == 2
    assert not hasattr(r, "require_candle")
    assert any("classification" in x for x in r.lessons)


def test_structured_fallback_journal_is_factual():
    agent = LearnAgent(None)
    out = agent._structured_journal("TG", -0.87, -0.2, "target_hit", 8.06, 7.4, 7.68, "LONG")
    assert not is_canned_insight(out["insights"])
    assert "TG" in out["insights"]
    assert out["what_failed"]
    assert "next entry needs" not in out["insights"].lower()


def test_catch_up_journal_uses_recorded_reason_and_only_matches_legacy_fallback():
    agent = LearnAgent(None)
    trade = SimpleNamespace(
        symbol="INTC",
        pnl_pct=0.4202,
        r_multiple=0.2801,
        entry_price=57.12,
        stop_loss=56.2632,
        target_price=59.0212,
        direction="LONG",
        close_reason="stall_exit",
    )

    text, legacy_text = agent._catch_up_journal(trade)

    assert "stall_exit" in text["what_worked"]
    assert "stall_exit" in text["insights"]
    assert "target_hit" in legacy_text["insights"]
    existing = SimpleNamespace(**legacy_text)
    assert agent._matches_structured_journal(existing, legacy_text)
    existing.insights = "Kimi observed a specific loss of momentum after entry."
    assert not agent._matches_structured_journal(existing, legacy_text)


def test_protection_cleanup_is_operational_not_strategy_performance():
    r = AdaptiveRules()
    r.record_outcome(
        "FLNC",
        -0.1572,
        "protection_failed",
        6.36,
        6.11,
        6.74,
        context={"structure": "uptrend", "candle": "hammer", "adx": 48},
    )

    assert r.recent_pnls == []
    assert r.consecutive_losses == 0
    assert r.patterns == {}
    assert r.chart_book == {}
    assert "execution-protection evidence" in r.lessons[-1]

    journal = LearnAgent(None)._structured_journal(
        "FLNC",
        -0.1572,
        -0.0393,
        "protection_failed",
        6.36,
        6.11,
        6.74,
        "LONG",
        {"structure": "uptrend", "candle": "hammer", "adx": 48},
    )
    assert "protection_failed" in journal["what_failed"]
    assert "execution-protection evidence" in journal["insights"]
    assert "hammer" not in journal["insights"]


def test_history_replay_excludes_operational_cleanup_from_setup_aggregates():
    trade = SimpleNamespace(
        symbol="FLNC",
        pnl_pct=-0.1572,
        entry_price=6.36,
        stop_loss=6.11,
        target_price=6.74,
        direction="LONG",
        close_reason="protection_failed",
    )
    previous = lesson_from_close("FLNC", -0.1572, "broker_exit", 6.36, 6.11, 6.74, "LONG")
    r = AdaptiveRules()
    r.recent_pnls = [-0.1572]
    r.consecutive_losses = 1
    r.patterns = {"spread_chop": 1}
    r.lessons = [previous]

    r.absorb_history([trade])

    assert r.recent_pnls == []
    assert r.consecutive_losses == 0
    assert r.patterns == {}
    assert previous not in r.lessons
    assert any("protection_failed" in lesson for lesson in r.lessons)


def test_history_replay_prefers_recorded_close_reason():
    trade = SimpleNamespace(
        symbol="INTC",
        pnl_pct=0.4202,
        entry_price=57.12,
        stop_loss=56.2632,
        target_price=59.0212,
        direction="LONG",
        close_reason="stall_exit",
    )
    kimi_insight = "Kimi observed a specific loss of momentum after entry."

    for previous_reason in ("target_hit", "replay"):
        r = AdaptiveRules()
        previous = (
            lesson_from_close(
                "INTC", 0.4202, previous_reason, 57.12, 56.2632, 59.0212, "LONG"
            )
            if previous_reason == "target_hit"
            else lesson_from_close("INTC", 0.4202, "replay")
        )
        r.lessons = [previous, kimi_insight]

        r.absorb_history([trade])

        assert any("on stall_exit" in lesson for lesson in r.lessons)
        assert not any("target_hit" in lesson for lesson in r.lessons)
        assert not any("on replay" in lesson for lesson in r.lessons)
        assert kimi_insight in r.lessons


class _CatchUpResult:
    def __init__(self, rows):
        self.rows = rows

    def scalars(self):
        return self

    def all(self):
        return self.rows


class _CatchUpSession:
    def __init__(self, trades, journals):
        self.trades = trades
        self.journals = journals

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    async def execute(self, query):
        entity = query.column_descriptions[0]["entity"].__name__
        rows = {
            "TradeRecord": self.trades,
            "TradeJournal": self.journals,
        }.get(entity, [])
        return _CatchUpResult(rows)

    def add(self, row):
        self.journals.append(row)

    async def delete(self, row):
        self.journals.remove(row)

    async def commit(self):
        return None


@pytest.mark.asyncio
async def test_catch_up_replaces_operational_journals_and_removes_duplicates(monkeypatch):
    trade = SimpleNamespace(
        trace_id="flnc-trace",
        symbol="FLNC",
        pnl_pct=-0.1572,
        r_multiple=-0.0393,
        entry_price=6.36,
        stop_loss=6.11,
        target_price=6.74,
        direction="LONG",
        close_reason="broker_exit",
        protection="unresolved",
    )
    journals = [
        SimpleNamespace(
            trace_id="flnc-trace",
            what_worked="Old broker exit interpretation",
            what_failed="Old broker exit interpretation",
            setup_valid=False,
            risk_rules_worked=True,
            insights=lesson_from_close("FLNC", -0.1572, "broker_exit"),
        ),
        SimpleNamespace(
            trace_id="flnc-trace",
            what_worked="Duplicate fallback",
            what_failed="Duplicate fallback",
            setup_valid=True,
            risk_rules_worked=True,
            insights="Duplicate fallback with enough detail to avoid canned classification.",
        ),
    ]
    session = _CatchUpSession([trade], journals)
    monkeypatch.setattr("src.agents.learn.async_session", lambda: session)
    monkeypatch.setattr("src.agents.learn.rules.absorb_history", lambda _trades: None)
    monkeypatch.setattr("src.agents.learn.rules.rebuild_chart_book", lambda _rows: None)

    async def no_kpis(_self, _session):
        return None

    async def no_persist():
        return None

    monkeypatch.setattr("src.agents.learn.LearnAgent._update_kpis", no_kpis)
    monkeypatch.setattr("src.agents.learn.persist_rules", no_persist)

    updated = await LearnAgent(None).catch_up()

    assert updated == 1
    assert trade.close_reason == "protection_failed"
    assert len(journals) == 1
    assert "protection_failed" in journals[0].what_failed
    assert "execution-protection evidence" in journals[0].insights
    assert "spread/noise" not in journals[0].insights
    assert await LearnAgent(None).catch_up() == 0


def test_legacy_payload_cannot_restore_adaptive_gates():
    r = AdaptiveRules()
    r.load_payload(
        {
            "min_score": 88,
            "min_stop_pct": 0.9,
            "min_hold_seconds": 99999,
            "require_candle": True,
            "symbol_cooldown_until": {"A": 9e12},
            "recent_pnls": [-1.0],
            "consecutive_losses": 1,
        }
    )
    assert not hasattr(r, "min_score")
    assert not hasattr(r, "min_stop_pct")
    assert not hasattr(r, "symbol_cooldown_until")
    assert r.recent_pnls == [-1.0]


def test_kimi_insight_is_retained_when_history_is_rebuilt():
    r = AdaptiveRules()
    insight = "AAPL entry followed a breakout, but the hourly close lacked follow-through volume."
    r.record_outcome("AAPL", -0.8, "stop_hit", insight=insight)
    trade = SimpleNamespace(
        symbol="AAPL",
        pnl_pct=-0.8,
        entry_price=100.0,
        stop_loss=98.0,
        target_price=103.0,
        direction="LONG",
    )
    r.absorb_history([trade])
    assert insight in r.lessons


def test_playbook_keeps_training_and_live_history_for_display():
    r = AdaptiveRules()
    r.apply_train_fit(
        {
            "trades": 100,
            "win_rate": 53.0,
            "min_score": 80,
            "expectancy": 0.04,
            "require_candle": False,
            "lesson": "Alpaca 40 names, 100 simulated trades, WR 53%, EV 0.04R.",
            "score_buckets": {"80": {"n": 35, "win_rate": 60.0, "expectancy": 0.105}},
            "candle_on": {"n": 30, "expectancy": 0.01},
            "candle_off": {"n": 70, "expectancy": 0.05},
            "reasons": {"target_hit": 60, "stop_hit": 40},
        }
    )
    r.patterns = {"fake_target": 2}
    r.recent_pnls = [-0.9, 1.3]
    r.refresh_playbook()
    assert "365d" in r.last_lesson
    assert any("History" in x for x in r.playbook_cache["supports"])
    assert any("negative pnl" in x.lower() for x in r.playbook_cache["objections"])
    assert r.playbook_cache["observations"]
    assert "rules" not in r.playbook_cache
    display_text = str(r.playbook_cache).lower()
    assert "size down" not in display_text
    assert "skip thin" not in display_text


def test_chart_history_is_aggregated_without_sizing_output():
    r = AdaptiveRules()
    ctx = {"structure": "uptrend", "pullback_long": True, "candle": "hammer", "adx": 28}
    r.record_outcome("AAPL", -0.8, "stop_hit", 100, 98, 103, "LONG", context=ctx)
    r.record_outcome("MSFT", 1.2, "target_hit", 100, 98, 103, "LONG", context=ctx)
    assert r.chart_book["pullback"]["n"] == 2
    snapshot = r.snapshot()
    assert "allocation" not in snapshot
    assert "veto" not in snapshot


def test_scored_stop_uses_fixed_minimum():
    from datetime import datetime, timezone

    from src.models.schemas import Bar
    from src.scoring.engine import ScoringEngine

    bars = [
        Bar(
            timestamp=datetime.now(timezone.utc),
            open=36.25,
            high=36.25 * 1.002,
            low=36.25 * 0.998,
            close=36.25,
            volume=1_000_000,
        )
        for _ in range(60)
    ]
    setup = ScoringEngine().score("TY", bars)
    stop_pct = abs(setup.levels.entry - setup.levels.stop) / setup.levels.entry
    assert stop_pct >= 0.014
    assert setup.levels.risk_reward >= 1.49
