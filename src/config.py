from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

KIMI_MODEL = "kimi-k3.1:nvidia-b300"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    callosum_api_key: str = ""
    callosum_base_url: str = "https://api.callosum.ai/v1"
    kimi_timeout_seconds: float = Field(default=75.0, gt=0, le=180)
    # K3 reasoning shares max_tokens with the final JSON. Low effort preserves
    # structured decisions without the default max effort exhausting that budget.
    kimi_reasoning_effort: Literal["", "low", "high", "max"] = "low"

    alpaca_api_key: str = ""
    alpaca_secret_key: str = ""
    alpaca_paper: bool = True
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/ai_trader"
    redis_url: str = "redis://localhost:6379/0"
    trading_mode: str = "paper"
    # Shadow mode is the safe default. Enabling submissions requires a separate,
    # reviewed deployment change after replay and broker-parity validation.
    order_submission_enabled: bool = False
    strategy_version: str = "score-55-65-paper-v1"
    quote_max_age_seconds: int = Field(default=900, gt=0, le=900)
    monitor_max_spread_pct: float = Field(default=1.0, gt=0, le=10)
    risk_per_trade: float = 0.01
    daily_risk_limit: float = 0.03
    daily_realized_loss_limit: float = Field(default=0.03, gt=0, le=0.2)
    daily_equity_drawdown_limit: float = Field(default=0.03, gt=0, le=0.2)
    max_exposure: float = 0.05
    max_position_exposure: float = 0.02
    min_position_notional: float = 250.0
    min_risk_reward: float = 1.5
    min_stop_pct: float = Field(default=0.015, gt=0, le=0.04)
    target_min_hold_seconds: int = Field(default=600, ge=0, le=1800)
    # Intraday entries stop 60 minutes before the Alpaca regular close. All
    # remaining owned positions begin guarded liquidation 30 minutes before it.
    # The same offsets apply to early-close days using the broker calendar.
    intraday_entry_cutoff_before_close_minutes: int = Field(default=60, ge=30, le=180)
    intraday_liquidation_before_close_minutes: int = Field(default=30, ge=5, le=120)
    max_open_positions: int = 5
    max_sector_positions: int = 2
    flag_score_threshold: int = 55
    top_setup_score_threshold: int = 65
    max_concurrent_setups: int = 12
    # Unrelated traces may overlap, but each trace remains ordered and all
    # external provider/model admission remains independently bounded.
    event_handler_max_concurrency: int = Field(default=4, ge=1, le=16)
    learning_handler_max_concurrency: int = Field(default=1, ge=1, le=4)
    llm_max_concurrent_calls: int = Field(default=2, ge=1, le=12)
    scan_interval: int = 30
    monitor_interval: int = 60
    recovery_grace_seconds: int = Field(default=120, ge=30, le=900)
    protection_incident_grace_seconds: int = Field(default=300, ge=0, le=3600)
    scan_universe_size: int = 0
    scan_batch_size: int = 0
    scan_momentum_threshold: float = 2.5
    scan_volume_threshold: float = 50.0
    scan_min_price: float = 5.0
    scan_min_daily_volume: float = 250_000
    scan_min_dollar_volume: float = 2_000_000
    scan_max_spread_pct: float = 0.5
    scan_max_flagged: int = Field(default=200, ge=1, le=200)
    max_entry_slippage_pct: float = Field(default=0.5, gt=0, le=2.0)
    extended_hours_entries_enabled: bool = False
    # Retained as a stricter legacy ceiling for existing deployments. New entries
    # use max_entry_slippage_pct in every session and extended hours default off.
    extended_max_entry_slippage_pct: float = Field(default=0.5, gt=0, le=2.0)
    # Zero disables only the application-side estimate cap. Provider limits,
    # usage accounting, and billing-error handling remain independent.
    llm_monthly_cap_usd: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    llm_learn_model: str = KIMI_MODEL
    llm_committee_model: str = KIMI_MODEL
    llm_analyst_model: str = KIMI_MODEL

    # Optional Alpaca market-data wakeups. These settings never enable order
    # submission or replace the adapter's authoritative freshness/safety checks.
    alpaca_stream_enabled: bool = False
    alpaca_stream_url: str = "wss://stream.data.alpaca.markets/v2/iex"
    alpaca_stream_max_symbols: int = Field(default=64, ge=1, le=500)
    alpaca_stream_queue_size: int = Field(default=256, ge=1, le=10_000)
    alpaca_stream_subscription_batch_size: int = Field(default=50, ge=1, le=100)
    alpaca_stream_heartbeat_seconds: float = Field(default=20.0, gt=0, le=120)
    alpaca_stream_stale_after_seconds: float = Field(default=90.0, gt=0, le=600)
    alpaca_stream_reconnect_initial_seconds: float = Field(default=1.0, gt=0, le=60)
    alpaca_stream_reconnect_max_seconds: float = Field(default=30.0, gt=0, le=300)
    alpaca_stream_reconnect_jitter: float = Field(default=0.2, ge=0.0, le=1.0)
    alpaca_stream_max_quote_age_seconds: float = Field(default=30.0, gt=0, le=900)
    alpaca_stream_max_event_age_seconds: float = Field(default=120.0, gt=0, le=900)
    alpaca_stream_max_future_skew_seconds: float = Field(default=5.0, ge=0.0, le=60)
    alpaca_stream_max_spread_pct: float = Field(default=1.0, gt=0, le=10)
    alpaca_stream_max_message_bytes: int = Field(default=1_000_000, ge=1024, le=10_000_000)
    alpaca_stream_wakeup_debounce_seconds: float = Field(default=0.5, gt=0, le=10)

    @model_validator(mode="after")
    def validate_intraday_schedule(self):
        if (
            self.intraday_entry_cutoff_before_close_minutes
            <= self.intraday_liquidation_before_close_minutes
        ):
            raise ValueError("Intraday entry cutoff must precede scheduled liquidation")
        return self

    @property
    def is_paper(self) -> bool:
        return self.trading_mode.lower() == "paper"


settings = Settings()
