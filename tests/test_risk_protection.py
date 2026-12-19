"""Risk engine protection tests — every gate must hold under adversarial inputs."""

import pytest

from tests.conftest import MockPosition


class TestRiskGateEnforcement:
    """Each rule is tested in isolation and in combination."""

    @pytest.mark.asyncio
    async def test_valid_trade_passes_all_gates(self, risk_agent):
        # Wider stop keeps notional within 5% exposure cap ($5k on $100k)
        result = await risk_agent._assess(
            equity=100_000,
            entry=100.0,
            stop=80.0,
            target=130.0,
            positions=[],
            sector="Technology",
            market="us_equity",
        )
        assert result.approved is True
        assert result.violations == []
        # 1% risk wants 50 sh ($5k) but per-name cap is 2% ($2k) → 20 sh
        assert result.position_size == pytest.approx(20.0)
        assert result.exposure_pct <= 0.02 + 1e-9

    @pytest.mark.asyncio
    async def test_missing_stop_is_rejected(self, risk_agent):
        result = await risk_agent._assess(
            equity=100_000,
            entry=100.0,
            stop=0,
            target=110.0,
            positions=[],
            sector="Technology",
            market="us_equity",
        )
        assert result.approved is False
        assert any("Stop loss" in v for v in result.violations)

    @pytest.mark.asyncio
    async def test_zero_stop_distance_is_rejected(self, risk_agent):
        result = await risk_agent._assess(
            equity=100_000,
            entry=100.0,
            stop=100.0,
            target=110.0,
            positions=[],
            sector="Technology",
            market="us_equity",
        )
        assert result.approved is False
        assert any("zero" in v.lower() for v in result.violations)

    @pytest.mark.asyncio
    async def test_rr_below_minimum_is_rejected(self, risk_agent):
        result = await risk_agent._assess(
            equity=100_000,
            entry=100.0,
            stop=95.0,
            target=102.0,  # R:R = 0.4
            positions=[],
            sector="Technology",
            market="us_equity",
        )
        assert result.approved is False
        assert any("R:R" in v for v in result.violations)

    @pytest.mark.asyncio
    async def test_rr_at_exact_minimum_passes(self, risk_agent):
        result = await risk_agent._assess(
            equity=100_000,
            entry=100.0,
            stop=80.0,
            target=130.0,  # R:R = 1.5, notional = 50 * 100 = $5k = 5%
            positions=[],
            sector="Technology",
            market="us_equity",
        )
        assert result.approved is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize("sector", [None, "", "Other", "unknown", "unavailable"])
    async def test_missing_candidate_sector_is_rejected(self, risk_agent, sector):
        result = await risk_agent._assess(
            equity=100_000,
            entry=100.0,
            stop=80.0,
            target=130.0,
            positions=[],
            sector=sector,
            market="us_equity",
        )

        assert result.approved is False
        assert any("concentration cannot be evaluated" in v for v in result.violations)

    @pytest.mark.asyncio
    async def test_max_open_positions_blocks_new_trade(self, risk_agent, monkeypatch):
        monkeypatch.setattr("src.agents.risk.settings.max_open_positions", 2)
        positions = [
            MockPosition("AAPL", 10, 150),
            MockPosition("MSFT", 10, 300),
        ]
        result = await risk_agent._assess(
            equity=100_000,
            entry=100.0,
            stop=95.0,
            target=110.0,
            positions=positions,
            sector="Technology",
            market="us_equity",
        )
        assert result.approved is False
        assert any("Max open positions" in v for v in result.violations)

    @pytest.mark.asyncio
    async def test_max_exposure_blocks_oversized_portfolio(self, risk_agent, monkeypatch):
        monkeypatch.setattr("src.agents.risk.settings.max_exposure", 0.05)
        positions = [MockPosition("AAPL", 100, 400)]  # $40k exposure on $100k = 40%
        result = await risk_agent._assess(
            equity=100_000,
            entry=100.0,
            stop=95.0,
            target=110.0,
            positions=positions,
            sector="Technology",
            market="us_equity",
        )
        assert result.approved is False
        assert any("exposure" in v.lower() for v in result.violations)

    @pytest.mark.asyncio
    async def test_daily_risk_budget_halts_trading(self, risk_agent, monkeypatch):
        monkeypatch.setattr("src.agents.risk.settings.daily_risk_limit", 0.03)
        monkeypatch.setattr("src.agents.risk.settings.risk_per_trade", 0.01)
        risk_agent.daily_risk_used = 0.0295  # 2.95% used; a sized-down add still exceeds 3%
        result = await risk_agent._assess(
            equity=100_000,
            entry=100.0,
            stop=95.0,
            target=110.0,
            positions=[],
            sector="Technology",
            market="us_equity",
        )
        assert result.approved is False
        assert any("Daily risk budget" in v for v in result.violations)

    @pytest.mark.asyncio
    async def test_sector_concentration_limit(self, risk_agent, monkeypatch):
        monkeypatch.setattr("src.agents.risk.settings.max_sector_positions", 2)
        positions = [
            MockPosition("AAPL", 10, 150, sector="Technology"),
            MockPosition("MSFT", 10, 300, sector="Technology"),
        ]
        result = await risk_agent._assess(
            equity=100_000,
            entry=100.0,
            stop=95.0,
            target=110.0,
            positions=positions,
            sector="Technology",
            market="us_equity",
        )
        assert result.approved is False
        assert any("sector" in v.lower() for v in result.violations)

    @pytest.mark.asyncio
    async def test_position_size_never_exceeds_risk_budget(self, risk_agent):
        result = await risk_agent._assess(
            equity=100_000,
            entry=100.0,
            stop=99.0,  # tight stop = large size
            target=103.0,
            positions=[],
            sector="Technology",
            market="us_equity",
        )
        max_loss = result.position_size * abs(100.0 - 99.0)
        assert max_loss <= 100_000 * 0.01 + 0.01  # 1% equity + float tolerance

    @pytest.mark.asyncio
    async def test_multiple_violations_all_reported(self, risk_agent, monkeypatch):
        monkeypatch.setattr("src.agents.risk.settings.max_open_positions", 1)
        positions = [MockPosition("AAPL", 500, 100)]  # huge exposure
        result = await risk_agent._assess(
            equity=100_000,
            entry=100.0,
            stop=100.0,  # zero distance
            target=110.0,
            positions=positions,
            sector="Technology",
            market="us_equity",
        )
        assert result.approved is False
        assert len(result.violations) >= 3

    @pytest.mark.asyncio
    async def test_tight_stop_sized_down_to_exposure_cap(self, risk_agent):
        """Tight stops are cut to max notional instead of rejected."""
        result = await risk_agent._assess(
            equity=100_000,
            entry=100.0,
            stop=95.0,
            target=110.0,
            positions=[],
            sector="Technology",
            market="us_equity",
        )
        assert result.approved is True
        assert result.position_size * 100.0 <= 100_000 * 0.02 + 0.01

    @pytest.mark.asyncio
    async def test_one_name_cannot_consume_the_whole_book(self, risk_agent):
        result = await risk_agent._assess(
            equity=100_000,
            entry=36.0,
            stop=34.92,  # 3% stop → 1% risk wants ~$33k, must cap per name
            target=38.0,
            positions=[],
            sector="Technology",
            market="us_equity",
            symbol="TY",
        )
        assert result.approved is True
        assert result.position_size * 36.0 <= 100_000 * 0.02 + 0.05
        assert result.position_size * 36.0 < 100_000 * 0.05

    @pytest.mark.asyncio
    async def test_leftover_dust_is_rejected(self, risk_agent):
        positions = [MockPosition("TY", 136, 36.0)]  # ~$4.9k of the $5k book
        result = await risk_agent._assess(
            equity=100_000,
            entry=12.80,
            stop=12.40,
            target=13.50,
            positions=positions,
            sector="Technology",
            market="us_equity",
            symbol="AVK",
        )
        assert result.approved is False
        assert any("dust" in v.lower() or "minimum" in v.lower() for v in result.violations)

    @pytest.mark.asyncio
    async def test_duplicate_symbol_is_rejected(self, risk_agent):
        positions = [MockPosition("TY", 100, 36.0)]
        result = await risk_agent._assess(
            equity=100_000,
            entry=36.25,
            stop=35.0,
            target=38.5,
            positions=positions,
            sector="Technology",
            market="us_equity",
            symbol="TY",
        )
        assert result.approved is False
        assert any("Already holding" in v for v in result.violations)

    @pytest.mark.asyncio
    async def test_short_direction_rr_calculated_correctly(self, risk_agent):
        result = await risk_agent._assess(
            equity=100_000,
            entry=100.0,
            stop=120.0,
            target=70.0,  # R:R = 2.0, size = 1000/20 = 50, notional = $5k
            positions=[],
            sector="Technology",
            market="us_equity",
        )
        assert result.approved is True


class TestRiskOverviewStatus:
    @pytest.fixture(autouse=True)
    def isolated_circuit_state(self, monkeypatch):
        async def circuit(_equity, session_factory):
            return {
                "halted": False,
                "reasons": [],
                "realized_pnl": 0.0,
                "realized_loss_pct": 0.0,
                "equity_drawdown_pct": 0.0,
            }

        async def no_incidents(_session):
            return []

        monkeypatch.setattr("src.agents.risk.refresh_entry_halt_state", circuit)
        monkeypatch.setattr("src.agents.risk.unresolved_incidents", no_incidents)

    @pytest.mark.asyncio
    async def test_halts_when_daily_budget_exhausted(self, risk_agent, monkeypatch):
        monkeypatch.setattr("src.agents.risk.settings.daily_risk_limit", 0.03)
        risk_agent.daily_risk_used = 0.03

        async def persisted_daily_risk():
            return risk_agent.daily_risk_used

        monkeypatch.setattr(risk_agent, "_load_daily_risk_used", persisted_daily_risk)

        class ExhaustedRiskRegistry:
            def all(self):
                return [self]

            async def get_equity(self):
                return 100_000

            async def get_positions(self):
                return []

        risk_agent.registry = ExhaustedRiskRegistry()
        overview = await risk_agent.get_risk_overview()
        assert overview["status"] == "HALTED"

    @pytest.mark.asyncio
    async def test_warns_near_exposure_limit(self, risk_agent, monkeypatch):
        monkeypatch.setattr("src.agents.risk.settings.max_exposure", 0.05)

        async def no_reserved_risk():
            return 0.0

        monkeypatch.setattr(risk_agent, "_load_daily_risk_used", no_reserved_risk)

        class HighExposureRegistry:
            def all(self):
                return [self]

            async def get_equity(self):
                return 100_000

            async def get_positions(self):
                return [MockPosition("AAPL", 100, 45)]  # $4500 = 4.5% > 80% of 5%

        risk_agent.registry = HighExposureRegistry()
        overview = await risk_agent.get_risk_overview()
        assert overview["status"] == "WARNING"
