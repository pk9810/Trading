from src.agents.learn import LearnAgent
from src.learning.adaptive import AdaptiveRules, classify_close, is_canned_insight, lesson_from_close


def test_loss_raises_score_and_stop_and_cools_symbol():
    r = AdaptiveRules()
    start_score = r.min_score
    start_stop = r.min_stop_pct
    r.record_outcome("TY", -0.9, "stop_hit")
    assert r.min_score == start_score + 1
    assert r.min_stop_pct > start_stop
    assert r.symbol_blocked("TY")
    assert not r.symbol_blocked("AAPL")
    assert "TY" in r.last_lesson


def test_fake_target_loss_requires_candle():
    from src.learning.adaptive import classify_close

    r = AdaptiveRules()
    assert "fake_target" in classify_close("TG", -0.87, "target_hit", 8.06, 7.4, 7.68)
    r.record_outcome("TG", -0.87, "target_hit", 8.06, 7.4, 7.68)
    r.record_outcome("FC", -0.43, "target_hit", 19.55, 19.0, 19.4)
    assert r.require_candle is True
    assert any("green" in x.lower() or "target" in x.lower() for x in r.lessons)


def test_structured_journal_is_not_canned():
    agent = LearnAgent(None)
    out = agent._structured_journal("TG", -0.87, -0.2, "target_hit", 8.06, 7.4, 7.68, "LONG")
    assert not is_canned_insight(out["insights"])
    assert "TG" in out["insights"]
    assert out["what_failed"]


def test_three_losses_keep_trading():
    r = AdaptiveRules()
    r.record_outcome("A", -1, "stop_hit")
    r.record_outcome("B", -1, "stop_hit")
    r.record_outcome("C", -1, "stop_hit")
    assert r.halted is False
    assert r.consecutive_losses == 3
    assert r.symbol_blocked("A")
    assert r.min_score <= 80


def test_payload_roundtrip_does_not_restore_halt():
    r = AdaptiveRules()
    r.record_outcome("A", -1, "stop_hit")
    r.record_outcome("B", -1, "stop_hit")
    r.record_outcome("C", -1, "stop_hit")
    payload = r.to_payload()
    payload["halted_until"] = 9e12
    payload["min_score"] = 88
    other = AdaptiveRules()
    other.load_payload(payload)
    assert other.halted is False
    assert other.min_score == 80
    assert other.consecutive_losses == 3
    assert other.symbol_blocked("A")


def test_playbook_keeps_history_patterns_and_last_win():
    from src.learning.playbook import build_playbook

    r = AdaptiveRules()
    r.apply_train_fit({
        "trades": 863,
        "win_rate": 63.62,
        "min_score": 80,
        "expectancy": -0.044,
        "require_candle": False,
        "lesson": "Alpaca 40/40 names, 863 simulated trades, WR 63.6%, EV -0.04R. Score floor 80. Candle confirm off.",
        "score_buckets": {"80": {"n": 35, "win_rate": 74.29, "expectancy": 0.105}},
        "candle_on": {"n": 304, "expectancy": -0.068},
        "candle_off": {"n": 559, "expectancy": -0.032},
        "reasons": {"time_book": 400, "stop_hit": 300, "book_1r": 100},
    })
    r.patterns = {"fake_target": 15, "spread_chop": 15, "inverted_target": 7}
    r.recent_pnls = [-0.9, -0.4, 1.3]
    r.lessons = [
        "TY tagged target_hit but lost -0.91%. Do not exit a target unless the fill is actually green.",
        "Win on CBRS (1.30%, target_hit). Keep the same structure/pullback filter.",
    ]
    r.refresh_playbook()
    pb = build_playbook(r)
    assert "365d" in r.last_lesson
    assert "fake_target 15" in r.last_lesson
    assert "CBRS" in r.last_lesson
    assert any("fake target" in x.lower() for x in pb["objections"])
    assert any("History" in x for x in pb["supports"])
    assert any("CBRS" in x for x in pb["supports"])
    assert any("Never mark a target" in x for x in pb["rules"])


def test_win_does_not_erase_loss_patterns_from_judgment():
    from src.learning.judgment import judge_trade

    r = AdaptiveRules()
    r.min_score = 80
    r.train_report = {
        "trades": 863,
        "win_rate": 63.62,
        "min_score": 80,
        "expectancy": -0.044,
        "require_candle": False,
        "lesson": "Alpaca 40/40 names, 863 simulated trades, WR 63.6%. Score floor 80. Candle confirm off.",
        "score_buckets": {
            "80": {"n": 35, "win_rate": 74.29, "expectancy": 0.105},
            "75": {"n": 117, "win_rate": 70.09, "expectancy": 0.043},
        },
        "candle_on": {"n": 1, "expectancy": -0.06},
        "candle_off": {"n": 1, "expectancy": -0.03},
    }
    r.patterns = {"fake_target": 15, "spread_chop": 15, "inverted_target": 7}
    r.lessons = ["Win on CBRS (1.30%, target_hit). Keep the same structure/pullback filter."]
    r.recent_pnls = [1.3]
    j = judge_trade("AAPL", "LONG", 82, True, {"context": {"adx": 28, "pullback_long": True}}, r)
    assert j.go is True
    assert any("fake target" in o.lower() for o in j.objections)
    assert any("History" in s or "365d" in s or "Alpaca" in s for s in j.supports)
    assert "CBRS" in j.thesis_tail or any("CBRS" in s for s in j.supports)


def test_chart_parse_and_live_book():
    from src.learning.chart import parse_chart_context

    ctx = parse_chart_context(
        {},
        "Scored 82/100. Trend=18. structure=uptrend, pullback, hammer, ADX 28",
    )
    assert ctx["structure"] == "uptrend"
    assert ctx["pullback_long"] is True
    assert ctx["candle"] == "hammer"
    assert ctx["adx"] == 28
    r = AdaptiveRules()
    r.record_outcome("AAPL", -0.8, "stop_hit", 100, 98, 103, "LONG", context=ctx)
    r.record_outcome("MSFT", 1.2, "target_hit", 100, 98, 103, "LONG", context=ctx)
    assert "pullback" in r.chart_book
    assert r.chart_book["pullback"]["n"] == 2
    assert "Chart:" in r.last_lesson or any("Chart" in x for x in r.lessons)
    pb = r.playbook_cache
    assert any("skip chase" in x.lower() or "Chart" in x for x in pb.get("rules") or [])


def test_losing_chart_shape_cuts_size():
    from src.learning.judgment import judge_trade

    r = AdaptiveRules()
    r.min_score = 80
    r.chart_book = {"adx_weak": {"n": 5, "wins": 1, "pnl": -4.0}}
    j = judge_trade(
        "AAPL",
        "LONG",
        85,
        True,
        {"context": {"adx": 16, "pullback_long": True, "structure": "uptrend"}},
        r,
    )
    assert j.go is True
    assert j.allocation < 0.75
    assert any("adx weak" in o.lower() or "chart shape" in o.lower() for o in j.objections)


def test_scored_stop_covers_spread():
    from datetime import datetime, timezone

    from src.models.schemas import Bar
    from src.scoring.engine import ScoringEngine

    bars = []
    price = 36.25
    for i in range(60):
        bars.append(
            Bar(
                timestamp=datetime.now(timezone.utc),
                open=price,
                high=price * 1.002,
                low=price * 0.998,
                close=price,
                volume=1_000_000,
            )
        )
    setup = ScoringEngine().score("TY", bars)
    stop_pct = abs(setup.levels.entry - setup.levels.stop) / setup.levels.entry
    assert stop_pct >= 0.014
    assert setup.levels.risk_reward >= 1.49
