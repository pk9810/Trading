from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    ml_signals_enabled: bool = False
    ml_model_dir: str = "models/lightgbm"

    local_news_enabled: bool = False
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen3:4b"
    local_news_timeout: float = Field(default=45.0, gt=0, le=120)

    moonshot_api_key: str = ""
    moonshot_base_url: str = "https://api.moonshot.ai/v1"
    kimi_timeout_seconds: float = Field(default=75.0, gt=0, le=180)
    kimi_reasoning_effort: str = "low"
    anthropic_api_key: str = ""  # Legacy client only; trading agents use Kimi.
    alpaca_api_key: str = ""
    alpaca_secret_key: str = ""
    alpaca_paper: bool = True
    enable_crypto: bool = False
    binance_api_key: str = ""
    binance_secret_key: str = ""
    binance_testnet: bool = True
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/ai_trader"
    redis_url: str = "redis://localhost:6379/0"
    trading_mode: str = "paper"
    risk_per_trade: float = 0.01
    daily_risk_limit: float = 0.03
    max_exposure: float = 0.05
    max_position_exposure: float = 0.02
    min_position_notional: float = 250.0
    min_risk_reward: float = 1.5
    min_stop_pct: float = Field(default=0.015, gt=0, le=0.04)
    target_min_hold_seconds: int = Field(default=600, ge=0, le=1800)
    max_open_positions: int = 5
    max_sector_positions: int = 2
    flag_score_threshold: int = 60
    top_setup_score_threshold: int = 70
    backtest_min_win_rate: float = 45.0
    max_concurrent_setups: int = 12
    scan_interval: int = 60
    monitor_interval: int = 60
    scan_universe_size: int = 0
    scan_batch_size: int = 0
    scan_momentum_threshold: float = 2.5
    scan_volume_threshold: float = 50.0
    scan_min_price: float = 5.0
    scan_min_daily_volume: float = 250_000
    scan_min_dollar_volume: float = 2_000_000
    scan_max_spread_pct: float = 0.5
    scan_max_flagged: int = 15
    llm_monthly_cap_usd: float = Field(default=5.0, le=5.0)
    llm_learn_model: str = "kimi-k3"
    llm_committee_model: str = "kimi-k3"
    llm_analyst_model: str = "kimi-k3"

    @field_validator("llm_monthly_cap_usd")
    @classmethod
    def enforce_llm_cap(cls, v: float) -> float:
        if v > 5.0:
            return 5.0
        return max(0.0, v)

    @property
    def is_paper(self) -> bool:
        return self.trading_mode.lower() == "paper"


settings = Settings()
