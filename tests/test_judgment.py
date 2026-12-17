from types import SimpleNamespace

from src.learning.judgment import judge_trade


def _rules(**kwargs):
    base = dict(
        min_score=75,
        consecutive_losses=0,
        recent_pnls=[],
        patterns={"fake_target": 15, "spread_chop": 15, "inverted_target": 7},
        lessons=["TY tagged target_hit but lost -0.91%."],
        train_report={
            "trades": 863,
            "win_rate": 63.62,
            "min_score": 80,
            "expectancy": -0.044,
            "require_candle": False,
            "score_buckets": {
                "80": {"n": 35, "win_rate": 74.29, "expectancy": 0.105},
                "75": {"n": 117, "win_rate": 70.09, "expectancy": 0.043},
                "70": {"n": 221, "win_rate": 66.06, "expectancy": -0.012},
            },
            "candle_on": {"n": 304, "expectancy": -0.068},
            "candle_off": {"n": 559, "expectancy": -0.032},
        },
        symbol_blocked=lambda s: False,
    )
    base.update(kwargs)
    return SimpleNamespace(**base)


def test_history_and_live_go_at_score_80():
    j = judge_trade("AAPL", "LONG", 82, True, {"context": {"adx": 28, "pullback_long": True}}, _rules())
    assert j.go is True
    assert j.allocation == 0.75
    assert any("History" in s for s in j.supports)
    assert any("fake target" in o.lower() or "Live" in o for o in j.objections)


def test_chase_is_vetoed_even_at_high_score():
    j = judge_trade(
        "TSLA",
        "LONG",
        88,
        True,
        {"context": {"chasing": True, "adx": 40}},
        _rules(),
    )
    assert j.go is False
    assert "Chase" in (j.veto or "")


def test_score_70_band_is_no_go_from_365d_study():
    j = judge_trade("MSFT", "LONG", 71, True, {"context": {}}, _rules())
    assert j.go is False
    assert "floor" in (j.veto or "").lower() or "band" in (j.veto or "").lower()


def test_marginal_75_half_size_when_tape_is_clean():
    j = judge_trade(
        "JPM",
        "LONG",
        76,
        True,
        {"context": {"adx": 30, "pullback_long": True, "chasing": False, "chopping": False}},
        _rules(),
    )
    assert j.go is True
    assert j.allocation == 0.5


def test_live_loss_streak_cuts_size():
    j = judge_trade(
        "AAPL",
        "LONG",
        85,
        True,
        {"context": {}},
        _rules(consecutive_losses=3, recent_pnls=[-1, -0.5, -0.4]),
    )
    assert j.go is True
    assert j.allocation <= 0.5
