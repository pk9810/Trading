from datetime import datetime
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


class MarketType(str, Enum):
    US_EQUITY = "us_equity"


class TradeDirection(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"


class PipelineStage(str, Enum):
    SCAN = "scan"
    RESEARCH = "research"
    ANALYZE = "analyze"
    ANALYSTS = "analysts"
    BACKTEST = "backtest"
    RISK = "risk"
    COMMITTEE = "committee"
    EXECUTE = "execute"
    MONITOR = "monitor"
    LEARN = "learn"


class EventType(str, Enum):
    CANDIDATE_FOUND = "candidate_found"
    SETUP_SCORED = "setup_scored"
    ANALYSTS_READY = "analysts_ready"
    BACKTEST_PASSED = "backtest_passed"
    BACKTEST_FAILED = "backtest_failed"
    RISK_APPROVED = "risk_approved"
    RISK_REJECTED = "risk_rejected"
    COMMITTEE_GO = "committee_go"
    COMMITTEE_NO_GO = "committee_no_go"
    TRADE_OPENED = "trade_opened"
    POSITION_UPDATE = "position_update"
    TRADE_CLOSED = "trade_closed"
    RULE_UPDATE = "rule_update"


class SymbolMeta(BaseModel):
    symbol: str
    market: MarketType
    name: str | None = None
    asset_class: str = "equity"
    currency: str = "USD"
    sector: str | None = None
    overnight_tradable: bool = False
    overnight_halted: bool = False


class Quote(BaseModel):
    symbol: str
    price: float
    volume: float | None = None
    timestamp: datetime | None = None
    bid: float | None = None
    ask: float | None = None
    feed: str | None = None


class Bar(BaseModel):
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


class OrderRequest(BaseModel):
    symbol: str
    market: MarketType
    direction: TradeDirection
    quantity: float
    order_type: str = "market"
    # Entry cap/floor is distinct from a bracket's take-profit limit_price.
    entry_limit_price: float | None = None
    limit_price: float | None = None
    stop_price: float | None = None
    reference_price: float | None = None
    client_order_id: str | None = None


class OrderResult(BaseModel):
    order_id: str
    symbol: str
    status: str
    filled_price: float | None = None
    filled_qty: float | None = None
    filled_at: datetime | None = None
    client_order_id: str | None = None


class Position(BaseModel):
    symbol: str
    market: MarketType
    direction: TradeDirection
    quantity: float
    entry_price: float
    current_price: float
    # Alpaca's position endpoint does not report this application's exit levels.
    stop_loss: float | None = None
    target_price: float | None = None
    sector: str | None = None
    unrealized_pnl_pct: float = 0.0


class FactorScores(BaseModel):
    trend: float = 0.0
    momentum: float = 0.0
    volume: float = 0.0
    catalyst: float = 0.0
    risk: float = 0.0

    @property
    def total(self) -> float:
        return self.trend + self.momentum + self.volume + self.catalyst + self.risk


class SetupLevels(BaseModel):
    entry: float
    stop: float
    target: float
    timeframe: str = "1H"

    @property
    def risk_reward(self) -> float:
        risk = abs(self.entry - self.stop)
        reward = abs(self.target - self.entry)
        return reward / risk if risk > 0 else 0.0


class TradeSetup(BaseModel):
    symbol: str
    market: MarketType | None = None
    direction: TradeDirection
    scores: FactorScores
    levels: SetupLevels
    sector: str | None = None
    confidence: str = "medium"
    memo: str = ""
    context: dict = Field(default_factory=dict)


class BacktestResult(BaseModel):
    passed: bool
    # This production gate checks data integrity only. Performance fields stay
    # unavailable rather than masquerading as measured zeroes; use offline replay.
    win_rate: float | None = None
    expectancy: float | None = None
    max_drawdown: float | None = None
    sample_size: int
    avg_r: float | None = None
    memo: str = ""


class RiskAssessment(BaseModel):
    approved: bool
    position_size: float
    risk_amount: float
    risk_pct: float
    exposure_pct: float
    violations: list[str] = Field(default_factory=list)
    memo: str = ""


class AnalystReport(BaseModel):
    role: str
    stance: str = "neutral"
    confidence: float = 0.5
    summary: str = ""
    points: list[str] = Field(default_factory=list)
    headlines: list[str] = Field(default_factory=list)


class CommitteeDecision(BaseModel):
    decision: str  # GO | NO_GO | DEFER
    thesis: str
    bull_case: list[str] = Field(default_factory=list)
    bear_case: list[str] = Field(default_factory=list)
    risk_summary: str = ""
    # GO means enter now. Missing/false confirmation always fails closed.
    entry_confirmed: bool = False
    capital_allocation_pct: float = 1.0
    dissent: str | None = None


class TradeEvent(BaseModel):
    trace_id: str = Field(default_factory=lambda: str(uuid4()))
    event_type: EventType
    stage: PipelineStage
    symbol: str
    market: MarketType
    payload: dict[str, Any] = Field(default_factory=dict)
    agent_memo: str = ""
    timestamp: datetime = Field(default_factory=datetime.utcnow)
