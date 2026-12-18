from types import SimpleNamespace

from src.learning.evidence import historical_evidence


def _rules(**kwargs):
    base = dict(
        consecutive_losses=3,
        recent_pnls=[-1.0, -0.5, 0.75],
        patterns={"fake_target": 2},
        lessons=["AAPL closed after a stop; entry timing evidence was recorded.", "Other close observation."],
        train_report={
            "trades": 100,
            "win_rate": 52.0,
            "expectancy": 0.03,
            "min_score": 80,
            "score_buckets": {"80": {"n": 25, "win_rate": 56.0, "expectancy": 0.08}},
        },
        chart_book={"pullback": {"n": 4, "wins": 1, "pnl": -2.0}},
    )
    base.update(kwargs)
    return SimpleNamespace(**base)


def test_history_is_non_binding_evidence_not_a_decision():
    evidence = historical_evidence(
        _rules(),
        symbol="AAPL",
        score=82,
        setup={"context": {"pullback_long": True}},
    )
    assert "not rules" in evidence["authority"]
    assert evidence["in_sample_gross_study"]["min_score"] == 80
    assert evidence["in_sample_gross_study"]["current_score_band"]["n"] == 25
    assert evidence["in_sample_gross_study"]["validation"] == "in_sample_only"
    assert evidence["in_sample_gross_study"]["costs"] == "not_modeled"
    assert "walk_forward_study" not in evidence
    assert evidence["recent_live_history"]["consecutive_losses"] == 3
    assert evidence["matching_chart_history"][0]["avg_pnl"] == -0.5
    assert "go" not in evidence
    assert "allocation" not in evidence
    assert "veto" not in evidence


def test_low_score_does_not_create_floor_or_veto():
    evidence = historical_evidence(_rules(), symbol="MSFT", score=61, setup={"context": {}})
    assert evidence["in_sample_gross_study"]["min_score"] == 80
    assert "veto" not in evidence
    assert "floor" not in evidence


def test_symbol_observations_are_bounded_and_relevant():
    evidence = historical_evidence(_rules(), symbol="AAPL", score=82, setup={"context": {}})
    assert len(evidence["symbol_journal_observations"]) == 1
    assert "AAPL" in evidence["symbol_journal_observations"][0]
