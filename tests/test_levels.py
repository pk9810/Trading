import pytest

from src.scoring.levels import levels_are_sane, rebase_levels


def test_long_levels_must_be_stop_entry_target():
    assert levels_are_sane("LONG", 36.25, 35.90, 38.00) is True
    assert levels_are_sane("LONG", 36.25, 35.90, 36.19) is False


def test_short_levels_must_be_target_entry_stop():
    assert levels_are_sane("SHORT", 100, 105, 90) is True
    assert levels_are_sane("SHORT", 100, 105, 102) is False


def test_rebase_puts_target_above_a_worse_long_fill():
    stop, target = rebase_levels("LONG", 36.25, 36.19, 35.85, 36.70, min_rr=1.5)
    assert stop < 36.25 < target
    assert (target - 36.25) / (36.25 - stop) == pytest.approx(1.5, rel=0.02)
