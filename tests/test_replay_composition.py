from src.agents import monitor
from src.replay_composition import production_technical_strategy


def test_production_replay_injects_actual_exit_policy_and_hold(monkeypatch):
    monkeypatch.setattr("src.replay_composition.settings.target_min_hold_seconds", 733)
    monkeypatch.setattr("src.replay_composition.settings.strategy_version", "frozen-test-v1")

    strategy = production_technical_strategy(lambda _bar, _history: None)

    assert strategy.decide_exit is monitor.decide_exit
    assert strategy.min_hold_seconds == 733
    assert strategy.version == "frozen-test-v1"
    assert strategy.name == "technical-core-production"
