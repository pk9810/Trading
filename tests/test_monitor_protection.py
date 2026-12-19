"""Monitor agent protection — stops and targets must trigger exits."""

from datetime import UTC, datetime

import pytest

from src.agents.monitor import evaluate_exit, should_software_exit
from src.models.schemas import TradeDirection


class TestStopLossProtection:
    def test_long_stop_hit_closes_at_loss(self):
        hit_stop, hit_target, pnl, r = evaluate_exit(
            entry=100, stop=95, target=110, current=94, direction=TradeDirection.LONG.value
        )
        assert hit_stop is True
        assert hit_target is False
        assert pnl < 0
        assert r < 0

    def test_long_target_hit_closes_at_profit(self):
        hit_stop, hit_target, pnl, r = evaluate_exit(
            entry=100, stop=95, target=110, current=111, direction=TradeDirection.LONG.value
        )
        assert hit_stop is False
        assert hit_target is True
        assert pnl > 0
        assert r > 0

    def test_short_stop_hit_when_price_rises(self):
        hit_stop, hit_target, pnl, _r = evaluate_exit(
            entry=100, stop=105, target=90, current=106, direction=TradeDirection.SHORT.value
        )
        assert hit_stop is True
        assert hit_target is False
        assert pnl < 0

    def test_short_target_hit_when_price_falls(self):
        hit_stop, hit_target, pnl, _r = evaluate_exit(
            entry=100, stop=105, target=90, current=89, direction=TradeDirection.SHORT.value
        )
        assert hit_stop is False
        assert hit_target is True
        assert pnl > 0

    def test_price_between_levels_no_exit(self):
        hit_stop, hit_target, _, _ = evaluate_exit(
            entry=100, stop=95, target=110, current=102, direction=TradeDirection.LONG.value
        )
        assert hit_stop is False
        assert hit_target is False

    def test_stop_takes_priority_at_exact_stop_price(self):
        hit_stop, _hit_target, _, _ = evaluate_exit(
            entry=100, stop=95, target=110, current=95, direction=TradeDirection.LONG.value
        )
        assert hit_stop is True

    def test_r_multiple_at_target_equals_planned_rr(self):
        _, hit_target, _, r = evaluate_exit(
            entry=100, stop=95, target=110, current=110, direction=TradeDirection.LONG.value
        )
        assert hit_target is True
        assert r == pytest.approx(2.0)  # 10/5

    def test_r_multiple_at_stop_is_negative_one(self):
        hit_stop, _, _, r = evaluate_exit(
            entry=100, stop=95, target=110, current=95, direction=TradeDirection.LONG.value
        )
        assert hit_stop is True
        assert r == pytest.approx(-1.0)

    def test_target_waits_for_min_hold(self):
        opened = datetime(2026, 8, 17, 15, 0, 0)
        now = datetime(2026, 8, 17, 15, 2, 0)
        assert should_software_exit(opened, now, hit_stop=False, hit_target=True, min_hold_seconds=600) is False

    def test_stop_exits_immediately(self):
        opened = datetime(2026, 8, 17, 15, 0, 0)
        now = datetime(2026, 8, 17, 15, 0, 10)
        assert should_software_exit(opened, now, hit_stop=True, hit_target=False, min_hold_seconds=600) is True

    def test_target_below_entry_is_not_a_hit_on_long(self):
        _hit_stop, hit_target, pnl, _ = evaluate_exit(
            entry=36.25, stop=35.90, target=36.19, current=36.22, direction=TradeDirection.LONG.value
        )
        assert hit_target is False
        assert pnl < 0.25

    def test_unprofitable_target_does_not_software_exit(self):
        opened = datetime(2026, 8, 17, 15, 0, 0)
        now = datetime(2026, 8, 17, 15, 20, 0)
        assert (
            should_software_exit(
                opened, now, hit_stop=False, hit_target=True, min_hold_seconds=600, pnl_pct=-0.4
            )
            is False
        )

    def test_profitable_target_after_hold_exits(self):
        opened = datetime(2026, 8, 17, 15, 0, 0)
        now = datetime(2026, 8, 17, 15, 20, 0)
        assert (
            should_software_exit(
                opened, now, hit_stop=False, hit_target=True, min_hold_seconds=600, pnl_pct=0.8
            )
            is True
        )


def _now(minutes: float = 10) -> tuple[datetime, datetime]:
    opened = datetime(2026, 8, 17, 15, 0, 0)
    now = datetime(2026, 8, 17, 15, int(minutes), int((minutes % 1) * 60))
    return opened, now


class TestActiveProfitBooking:
    def test_does_not_book_small_green_before_min_hold(self):
        from src.agents.monitor import decide_exit

        opened, now = _now(3)
        assert (
            decide_exit("LONG", 100, 97, 104.5, 100.5, 100.5, opened, now, 600)
            is None
        )

    def test_books_at_one_r_after_hold(self):
        from src.agents.monitor import decide_exit

        opened, now = _now(10)
        # 3% stop → 1R is $3. Current 103.2
        assert (
            decide_exit("LONG", 100, 97, 104.5, 103.2, 103.2, opened, now, 600)
            == "book_1r"
        )

    def test_trails_out_after_giveback_from_peak(self):
        from src.agents.monitor import decide_exit

        opened, now = _now(10)
        # Peak 103 (1R), now 101.7 = 43% giveback of $3 gain
        assert (
            decide_exit("LONG", 100, 97, 104.5, 101.7, 103.0, opened, now, 600)
            == "trail_exit"
        )

    def test_stall_books_green_off_the_highs(self):
        from src.agents.monitor import decide_exit

        opened, now = _now(16)
        assert (
            decide_exit("LONG", 100, 97, 104.5, 100.5, 100.7, opened, now, 600)
            == "stall_exit"
        )

    def test_time_book_after_half_hour_green(self):
        from src.agents.monitor import decide_exit

        opened, now = _now(31)
        assert (
            decide_exit("LONG", 100, 97, 104.5, 100.4, 100.4, opened, now, 600)
            == "time_book"
        )

    def test_full_target_still_wins_when_hit(self):
        from src.agents.monitor import decide_exit

        opened, now = _now(12)
        assert (
            decide_exit("LONG", 100, 97, 104.5, 104.6, 104.6, opened, now, 600)
            == "target_hit"
        )

    def test_red_trade_is_not_booked_as_profit(self):
        from src.agents.monitor import decide_exit

        opened, now = _now(20)
        assert decide_exit("LONG", 100, 97, 104.5, 99.8, 100.2, opened, now, 600) is None

    def test_missing_opened_at_does_not_invent_target_hold_time(self):
        from src.agents.monitor import decide_exit

        now = datetime(2026, 8, 17, 15, 20)
        assert should_software_exit(None, now, False, True, 600, pnl_pct=1.0) is False
        assert decide_exit("LONG", 100, 97, 104.5, 103.2, 103.2, None, now, 600) is None


class TestExecutableQuotes:
    def test_exit_uses_bid_for_long_and_ask_for_short(self):
        from src.agents.monitor import executable_quote_price
        from src.models.schemas import Quote

        quote = Quote(
            symbol="AAPL", price=100.05, bid=100, ask=100.10, timestamp=datetime.now(UTC)
        )
        assert executable_quote_price(quote, "LONG") == 100
        assert executable_quote_price(quote, "SHORT") == 100.10

    @pytest.mark.parametrize("direction", ["LONG", "SHORT"])
    def test_missing_executable_side_fails_closed(self, direction):
        from src.agents.monitor import executable_quote_price
        from src.models.schemas import Quote

        quote = Quote(symbol="AAPL", price=100.05, timestamp=datetime.now(UTC))
        with pytest.raises(ValueError, match="unavailable"):
            executable_quote_price(quote, direction)

    def test_frvo_wide_quote_cannot_trigger_a_software_stop(self):
        from src.agents.monitor import executable_quote_price
        from src.models.schemas import Quote

        # Actual 2026-12-18 quote: its $16.83 bid and $17.245 midpoint were both
        # below the $17.2931 stop while contemporaneous trades remained near $17.55.
        quote = Quote(
            symbol="FRVO", price=17.245, bid=16.83, ask=17.66, timestamp=datetime.now(UTC)
        )
        with pytest.raises(ValueError, match="spread"):
            executable_quote_price(quote, TradeDirection.LONG.value)

    @pytest.mark.parametrize("direction", ["LONG", "SHORT"])
    def test_wide_spread_is_rejected_for_either_direction(self, direction):
        from src.agents.monitor import executable_quote_price
        from src.models.schemas import Quote

        quote = Quote(
            symbol="AAPL", price=100, bid=99, ask=101, timestamp=datetime.now(UTC)
        )
        with pytest.raises(ValueError, match="spread"):
            executable_quote_price(quote, direction)

    def test_narrow_executable_stop_still_triggers(self):
        from src.agents.monitor import executable_quote_price
        from src.models.schemas import Quote

        quote = Quote(
            symbol="FRVO", price=17.29, bid=17.28, ask=17.30, timestamp=datetime.now(UTC)
        )
        current = executable_quote_price(quote, TradeDirection.LONG.value)
        hit_stop, _, _, _ = evaluate_exit(
            entry=17.80,
            stop=17.2931,
            target=18.5604,
            current=current,
            direction=TradeDirection.LONG.value,
        )
        assert current == 17.28
        assert hit_stop is True

    def test_narrow_quote_above_frvo_stop_does_not_trigger(self):
        from src.agents.monitor import executable_quote_price
        from src.models.schemas import Quote

        quote = Quote(
            symbol="FRVO", price=17.555, bid=17.54, ask=17.57, timestamp=datetime.now(UTC)
        )
        current = executable_quote_price(quote, TradeDirection.LONG.value)
        hit_stop, _, _, _ = evaluate_exit(
            entry=17.80,
            stop=17.2931,
            target=18.5604,
            current=current,
            direction=TradeDirection.LONG.value,
        )
        assert current == 17.54
        assert hit_stop is False
