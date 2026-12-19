import asyncio
from dataclasses import dataclass

import pytest

from src.models.schemas import MarketType


@pytest.fixture(autouse=True)
def isolate_default_alpaca_coordination(tmp_path, monkeypatch):
    """Default adapter construction must never touch a real test-runner DB."""
    from sqlalchemy import create_engine
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from src.models.db import BrokerEntryFence

    path = tmp_path / "default-alpaca-fence.db"
    sync_engine = create_engine(f"sqlite:///{path}")
    BrokerEntryFence.__table__.create(sync_engine)
    sync_engine.dispose()
    engine = create_async_engine(f"sqlite+aiosqlite:///{path}")
    factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr("src.markets.alpaca.adapter.default_session_factory", factory)
    yield factory
    asyncio.run(engine.dispose())


@pytest.fixture(autouse=True)
def clear_cloud_model_credentials(monkeypatch):
    """Tests must never inherit live model credentials from a local .env file."""
    from src.config import settings

    monkeypatch.setattr(settings, "callosum_api_key", "")


@dataclass
class MockPosition:
    symbol: str
    quantity: float
    current_price: float
    sector: str = "Technology"


@pytest.fixture
def risk_agent():
    from src.agents.risk import RiskAgent
    from src.bus.events import EventBus
    from src.markets.registry import MarketRegistry

    return RiskAgent(MarketRegistry(), EventBus())


@pytest.fixture
def committee():
    from src.bus.events import EventBus
    from src.committee.deliberate import InvestmentCommittee

    return InvestmentCommittee(EventBus())


@pytest.fixture
def execute_agent():
    from src.agents.execute import ExecuteAgent
    from src.bus.events import EventBus
    from src.markets.registry import MarketRegistry

    return ExecuteAgent(MarketRegistry(), EventBus())


@pytest.fixture
def valid_levels():
    return {"entry": 100.0, "stop": 95.0, "target": 110.0}


@pytest.fixture
def valid_risk():
    return {
        "approved": True,
        "position_size": 20.0,
        "risk_amount": 1000.0,
        "risk_pct": 0.01,
        "exposure_pct": 0.02,
        "violations": [],
    }


@pytest.fixture
def trade_event():
    from src.models.schemas import EventType, PipelineStage, TradeEvent

    return TradeEvent(
        trace_id="test-trace-001",
        event_type=EventType.RISK_APPROVED,
        stage=PipelineStage.COMMITTEE,
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        payload={},
    )
