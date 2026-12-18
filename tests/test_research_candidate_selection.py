from src.agents.research import CANDIDATE_COOLDOWN_SECONDS, EXPLORATION_SLOTS, ResearchAgent
from src.config import settings


def _agent() -> ResearchAgent:
    return ResearchAgent(registry=object(), bus=object())


def _item(symbol: str, momentum: float, volume_change: float = 0.0) -> dict:
    return {
        "symbol": symbol,
        "momentum_pct": momentum,
        "volume_change_pct": volume_change,
    }


def _scan_settings(monkeypatch, max_flagged: int = 15) -> None:
    monkeypatch.setattr(settings, "scan_momentum_threshold", 2.5)
    monkeypatch.setattr(settings, "scan_volume_threshold", 50.0)
    monkeypatch.setattr(settings, "scan_max_flagged", max_flagged)


def test_cooldown_is_applied_before_deep_analysis_cap(monkeypatch):
    _scan_settings(monkeypatch, max_flagged=2)
    agent = _agent()
    now = 1_000_000.0
    agent._recent_flags["A"] = now - CANDIDATE_COOLDOWN_SECONDS + 1

    selected, stats = agent._select_movers(
        [_item("A", 20), _item("B", 10), _item("C", 8), _item("D", 6)],
        now,
    )

    assert [item["symbol"] for item in selected] == ["B", "C"]
    assert stats == {
        "raw_movers": 4,
        "eligible_movers": 3,
        "cooldown_skipped": 1,
        "activity_deferred": 0,
    }


def test_never_published_movers_prevent_repeat_leaders_from_starving_coverage(monkeypatch):
    _scan_settings(monkeypatch, max_flagged=2)
    agent = _agent()
    now = 1_000_000.0
    agent._recent_flags.update({"A": now - 601, "B": now - 601})

    selected, _ = agent._select_movers(
        [_item("A", 20), _item("B", 10), _item("C", 8), _item("D", 6)],
        now,
    )

    assert [item["symbol"] for item in selected] == ["C", "D"]


def test_oldest_published_mover_gets_priority_when_all_are_repeats(monkeypatch):
    _scan_settings(monkeypatch, max_flagged=1)
    agent = _agent()
    now = 1_000_000.0
    agent._recent_flags.update({"A": now - 700, "B": now - 1_200})

    selected, _ = agent._select_movers([_item("A", 20), _item("B", 10)], now)

    assert [item["symbol"] for item in selected] == ["B"]


def test_cooldown_boundary_is_eligible_and_selection_remains_capped(monkeypatch):
    _scan_settings(monkeypatch, max_flagged=2)
    agent = _agent()
    now = 1_000_000.0
    agent._recent_flags.update({
        symbol: now - CANDIDATE_COOLDOWN_SECONDS for symbol in ("A", "B", "C")
    })

    selected, stats = agent._select_movers(
        [_item("A", 20), _item("B", 10), _item("C", 8), _item("QUIET", 1)],
        now,
    )

    assert [item["symbol"] for item in selected] == ["A", "B"]
    assert stats == {
        "raw_movers": 3,
        "eligible_movers": 3,
        "cooldown_skipped": 0,
        "activity_deferred": 0,
    }


def test_mover_strength_ranking_is_preserved_for_new_candidates(monkeypatch):
    _scan_settings(monkeypatch, max_flagged=2)
    agent = _agent()

    selected, _ = agent._select_movers(
        [_item("MOMENTUM", 9), _item("VOLUME", 0, 120), _item("OTHER", 4)],
        1_000_000.0,
    )

    assert [item["symbol"] for item in selected] == ["VOLUME", "MOMENTUM"]


def test_combined_selection_reserves_rotation_slots_without_raising_cap(monkeypatch):
    _scan_settings(monkeypatch, max_flagged=15)
    agent = _agent()
    batch = [_item(f"M{index:02d}", 20 - index * 0.1) for index in range(20)]
    batch.extend(_item(f"Q{index:02d}", 0) for index in range(20))

    candidates, stats = agent._select_candidates(batch, 1_000_000.0)
    movers = [item["symbol"] for item, reason in candidates if reason == "mover"]
    exploration = [
        item["symbol"] for item, reason in candidates if reason == "universe_rotation"
    ]

    assert len(candidates) == settings.scan_max_flagged
    assert len(movers) == settings.scan_max_flagged - EXPLORATION_SLOTS
    assert exploration == [f"Q{index:02d}" for index in range(EXPLORATION_SLOTS)]
    assert stats["exploration_selected"] == EXPLORATION_SLOTS


def test_rotation_covers_quiet_symbols_before_repeating_any(monkeypatch):
    _scan_settings(monkeypatch, max_flagged=15)
    agent = _agent()
    batch = [_item(f"Q{index:02d}", 0) for index in range(32)]
    now = 1_000_000.0
    covered = []

    for _ in range(3):
        candidates, _ = agent._select_candidates(batch, now)
        symbols = [item["symbol"] for item, reason in candidates]
        assert all(reason == "universe_rotation" for _, reason in candidates)
        assert not set(covered).intersection(symbols)
        covered.extend(symbols)
        for symbol in symbols:
            agent._recent_flags[symbol] = now
        now += 30

    assert covered == [item["symbol"] for item in batch]


def test_rotation_cannot_bypass_a_movers_cooldown(monkeypatch):
    _scan_settings(monkeypatch, max_flagged=15)
    agent = _agent()
    now = 1_000_000.0
    agent._recent_flags["HOT"] = now - 30
    batch = [_item("HOT", 20)] + [_item(f"Q{index}", 0) for index in range(8)]

    candidates, stats = agent._select_candidates(batch, now)

    assert "HOT" not in {item["symbol"] for item, _ in candidates}
    assert stats["cooldown_skipped"] == 1
    assert stats["exploration_selected"] == 8


def test_unused_mover_slots_backfill_rotation_up_to_two_hundred_total(monkeypatch):
    _scan_settings(monkeypatch, max_flagged=200)
    agent = _agent()
    batch = [_item(f"M{index:02d}", 10 + index) for index in range(3)]
    batch.extend(_item(f"Q{index:03d}", 0) for index in range(220))

    candidates, stats = agent._select_candidates(batch, 1_000_000.0)
    movers = [item for item, reason in candidates if reason == "mover"]
    exploration = [
        item for item, reason in candidates if reason == "universe_rotation"
    ]

    assert len(candidates) == 200
    assert len(movers) == 3
    assert len(exploration) == 197
    assert stats["exploration_selected"] == 197
    assert stats["candidate_cap"] == 200


def test_stale_snapshot_activity_cannot_consume_analysis_slots(monkeypatch):
    _scan_settings(monkeypatch, max_flagged=15)
    agent = _agent()
    stale_mover = _item("STALE_MOVER", 20)
    stale_mover["snapshot_activity_stale"] = True
    stale_quiet = _item("STALE_QUIET", 1)
    stale_quiet["snapshot_activity_stale"] = True
    batch = [stale_mover, stale_quiet, _item("FRESH_MOVER", 10), _item("FRESH_QUIET", 1)]

    candidates, stats = agent._select_candidates(batch, 1_000_000.0)
    selected = {item["symbol"] for item, _reason in candidates}

    assert selected == {"FRESH_MOVER", "FRESH_QUIET"}
    assert stats["activity_deferred"] == 2


def test_near_movers_precede_flat_symbols_within_new_rotation(monkeypatch):
    _scan_settings(monkeypatch, max_flagged=2)
    agent = _agent()
    batch = [
        _item("FLAT", 0.1),
        _item("NEAR_MOMENTUM", 2.4),
        _item("NEAR_VOLUME", 0, 49),
        _item("OTHER", 1),
    ]

    candidates, _ = agent._select_candidates(batch, 1_000_000.0)

    assert [item["symbol"] for item, _reason in candidates] == [
        "NEAR_VOLUME",
        "NEAR_MOMENTUM",
    ]


def test_live_request_budget_can_lower_but_never_raise_the_hard_cap(monkeypatch):
    _scan_settings(monkeypatch, max_flagged=200)
    agent = _agent()
    batch = [_item(f"M{index:02d}", 20 - index * 0.01) for index in range(20)]
    batch.extend(_item(f"Q{index:02d}", 0) for index in range(20))

    candidates, stats = agent._select_candidates(batch, 1_000_000.0, limit=7)

    assert len(candidates) == 7
    assert stats["candidate_cap"] == 7
