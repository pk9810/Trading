from datetime import datetime

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    inspect,
    text,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from src.config import settings


class Base(DeclarativeBase):
    pass


class AgentMemo(Base):
    __tablename__ = "agent_memos"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trace_id: Mapped[str] = mapped_column(String(36), index=True)
    stage: Mapped[str] = mapped_column(String(32))
    symbol: Mapped[str] = mapped_column(String(32), index=True)
    market: Mapped[str] = mapped_column(String(32))
    memo: Mapped[str] = mapped_column(Text)
    payload: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class StageReceipt(Base):
    """Durable stage output used to make redelivery idempotent.

    The receipt and all memos/records for a stage commit atomically. A redelivery
    republishes this exact handoff instead of repeating model work or appending
    another decision trail. Publication remains at-least-once; durable effects
    are exactly-once with respect to this stage key.
    """

    __tablename__ = "stage_receipts"

    trace_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    stage: Mapped[str] = mapped_column(String(32), primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32))
    market: Mapped[str] = mapped_column(String(32))
    event_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    payload: Mapped[dict] = mapped_column(JSON, default=dict)
    memo: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class TradeSetupRecord(Base):
    __tablename__ = "trade_setups"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trace_id: Mapped[str] = mapped_column(String(36), unique=True, index=True)
    symbol: Mapped[str] = mapped_column(String(32), index=True)
    market: Mapped[str] = mapped_column(String(32))
    direction: Mapped[str] = mapped_column(String(8))
    total_score: Mapped[float] = mapped_column(Float)
    scores: Mapped[dict] = mapped_column(JSON)
    entry: Mapped[float] = mapped_column(Float)
    stop: Mapped[float] = mapped_column(Float)
    target: Mapped[float] = mapped_column(Float)
    timeframe: Mapped[str] = mapped_column(String(8))
    status: Mapped[str] = mapped_column(String(32), default="pending")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class TradeRecord(Base):
    __tablename__ = "trades"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trace_id: Mapped[str] = mapped_column(String(36), index=True)
    symbol: Mapped[str] = mapped_column(String(32), index=True)
    market: Mapped[str] = mapped_column(String(32))
    direction: Mapped[str] = mapped_column(String(8))
    entry_price: Mapped[float] = mapped_column(Float)
    stop_loss: Mapped[float] = mapped_column(Float)
    target_price: Mapped[float] = mapped_column(Float)
    # Quantity is the remaining broker quantity. Initial quantity is immutable.
    quantity: Mapped[float] = mapped_column(Float)
    initial_quantity: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(16), default="open")
    exit_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    pnl_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    r_multiple: Mapped[float | None] = mapped_column(Float, nullable=True)
    realized_pnl: Mapped[float | None] = mapped_column(Float, nullable=True)
    fees: Mapped[float | None] = mapped_column(Float, nullable=True)
    broker_order_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    client_order_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    last_fill_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    sector: Mapped[str | None] = mapped_column(String(64), nullable=True)
    protection: Mapped[str | None] = mapped_column(String(24), nullable=True)
    entry_session: Mapped[str | None] = mapped_column(String(16), nullable=True)
    protection_failed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    initial_risk_amount: Mapped[float | None] = mapped_column(Float, nullable=True)
    reconciliation_status: Mapped[str | None] = mapped_column(String(64), nullable=True)
    close_reason: Mapped[str | None] = mapped_column(String(32), nullable=True)
    # Monitor's close generation is durable before broker I/O. Terminal closes
    # clear the client ID so a later pass can submit a new attempt; ambiguous
    # closes retain it for exact recovery instead of duplicate submission.
    exit_attempt: Mapped[int] = mapped_column(Integer, default=0)
    exit_client_order_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    peak_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    strategy_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    config_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)
    opened_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    closed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    # Closed trades are refreshed for late fees in bounded round-robin batches.
    # A durable timestamp prevents restarts from starving older history or
    # refetching every closed trade on every protection pass.
    accounting_checked_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class ExecutionIntent(Base):
    """Durable pre-submission record used for idempotency and crash recovery."""

    __tablename__ = "execution_intents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trace_id: Mapped[str] = mapped_column(String(36), unique=True, index=True)
    client_order_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    broker_order_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    symbol: Mapped[str] = mapped_column(String(32), index=True)
    market: Mapped[str] = mapped_column(String(32))
    direction: Mapped[str] = mapped_column(String(8))
    quantity: Mapped[float] = mapped_column(Float)
    request: Mapped[dict] = mapped_column(JSON, default=dict)
    result: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    status: Mapped[str] = mapped_column(String(24), default="approved", index=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    submitted_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )


class BrokerEntryFence(Base):
    """Durable account/symbol ownership and in-flight broker operation state."""

    __tablename__ = "broker_entry_fences"

    account_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    market: Mapped[str] = mapped_column(String(32), primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32), primary_key=True)
    generation: Mapped[int] = mapped_column(BigInteger, default=0)
    state: Mapped[str] = mapped_column(String(24), default="empty", index=True)
    order_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    client_order_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    previous_order_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    direction: Mapped[str | None] = mapped_column(String(8), nullable=True)
    filled_quantity: Mapped[float | None] = mapped_column(Float, nullable=True)
    filled_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    filled_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    # A protective mutation becomes durable before broker I/O. Cancellation or
    # process loss therefore blocks entries/closes until its exact order outcome
    # is recovered; these fields never attest entry ownership by themselves.
    protection_order_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    protection_client_order_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    protection_request: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    protection_attempt: Mapped[int] = mapped_column(BigInteger, default=0)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )


class RiskReservation(Base):
    """Persistent daily risk consumption; approvals are not reset by a restart."""

    __tablename__ = "risk_reservations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trace_id: Mapped[str] = mapped_column(String(36), unique=True, index=True)
    symbol: Mapped[str] = mapped_column(String(32), index=True)
    trade_date: Mapped[str] = mapped_column(String(10), index=True)
    risk_pct: Mapped[float] = mapped_column(Float)
    risk_amount: Mapped[float] = mapped_column(Float)
    # Exact approved quantity is required to replay duplicate events without
    # letting a later portfolio snapshot increase the original reservation.
    position_size: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(16), default="reserved")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class RecoveryIncident(Base):
    """Durable unresolved execution/protection state that blocks new entries."""

    __tablename__ = "recovery_incidents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    incident_key: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    symbol: Mapped[str] = mapped_column(String(32), index=True)
    market: Mapped[str] = mapped_column(String(32))
    kind: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16), default="open", index=True)
    detail: Mapped[str] = mapped_column(Text)
    first_seen_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class DailyRiskState(Base):
    """Persistent session baseline for realized-loss and equity-drawdown halts."""

    __tablename__ = "daily_risk_state"

    trade_date: Mapped[str] = mapped_column(String(10), primary_key=True)
    start_equity: Mapped[float] = mapped_column(Float)
    last_equity: Mapped[float] = mapped_column(Float)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )


class ScanResult(Base):
    __tablename__ = "scan_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(32), index=True)
    market: Mapped[str] = mapped_column(String(32))
    price: Mapped[float] = mapped_column(Float)
    volume_change_pct: Mapped[float] = mapped_column(Float, default=0.0)
    momentum_pct: Mapped[float] = mapped_column(Float, default=0.0)
    volatility_pct: Mapped[float] = mapped_column(Float, default=0.0)
    status: Mapped[str] = mapped_column(String(16), default="scanned")
    scanned_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class SystemKPI(Base):
    __tablename__ = "system_kpis"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trades_analyzed: Mapped[int] = mapped_column(Integer, default=0)
    win_rate: Mapped[float] = mapped_column(Float, default=0.0)
    avg_risk_per_trade: Mapped[float] = mapped_column(Float, default=0.0)
    expectancy: Mapped[float] = mapped_column(Float, default=0.0)
    system_health: Mapped[str] = mapped_column(String(32), default="GOOD")
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class TradeJournal(Base):
    __tablename__ = "trade_journals"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trace_id: Mapped[str] = mapped_column(String(36), index=True)
    symbol: Mapped[str] = mapped_column(String(32))
    what_worked: Mapped[str] = mapped_column(Text, default="")
    what_failed: Mapped[str] = mapped_column(Text, default="")
    setup_valid: Mapped[bool] = mapped_column(Boolean, default=True)
    risk_rules_worked: Mapped[bool] = mapped_column(Boolean, default=True)
    insights: Mapped[str] = mapped_column(Text, default="")
    # Only deterministic fallbacks may be regenerated after accounting changes.
    # Legacy rows default to authored so an unknown LLM observation is preserved.
    origin: Mapped[str] = mapped_column(String(16), default="authored", server_default="authored")
    chart_context: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class LLMUsageMonthly(Base):
    __tablename__ = "llm_usage_monthly"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    month: Mapped[str] = mapped_column(String(7), unique=True, index=True)
    call_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    input_tokens: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    output_tokens: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    total_spend_usd: Mapped[float] = mapped_column(Float, default=0.0, server_default="0")
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class RuleProposal(Base):
    __tablename__ = "rule_proposals"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trace_id: Mapped[str | None] = mapped_column(
        String(36), nullable=True, unique=True, index=True
    )
    rule_name: Mapped[str] = mapped_column(String(64))
    description: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(16), default="pending")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class AdaptiveState(Base):
    __tablename__ = "adaptive_state"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    payload: Mapped[dict] = mapped_column(JSON, default=dict)
    version: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class LearningChangeState(Base):
    """Database-maintained source version and conservative learning checkpoint."""

    __tablename__ = "learning_change_state"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    version: Mapped[int] = mapped_column(BigInteger, default=0, server_default="0")
    checkpoint_version: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    checkpoint_generation: Mapped[str | None] = mapped_column(String(64), nullable=True)


class CloseEventReceipt(Base):
    """Completion record and canonical close facts committed with learned effects."""

    __tablename__ = "close_event_receipts"

    trace_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32))
    payload: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


engine = create_async_engine(settings.database_url, echo=False)
async_session = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


# Non-destructive upgrades for existing paper databases. Destructive schema changes
# require a separately reviewed backup/restore migration; create_all alone cannot
# add columns or widen existing varchar values.
_JOURNAL_ADDITIONS = {
    "origin": "VARCHAR(16) NOT NULL DEFAULT 'authored'",
    "chart_context": "JSON",
}
_RECEIPT_ADDITIONS = {"payload": "JSON"}
_ADAPTIVE_ADDITIONS = {"version": "INTEGER NOT NULL DEFAULT 0"}
_FENCE_ADDITIONS = {
    "protection_order_id": "VARCHAR(64)",
    "protection_client_order_id": "VARCHAR(64)",
    "protection_request": "JSON",
    "protection_attempt": "BIGINT NOT NULL DEFAULT 0",
}
_PROPOSAL_ADDITIONS = {"trace_id": "VARCHAR(36)"}
_LEARNING_SOURCE_TABLES = (
    "trades",
    "agent_memos",
    "trade_journals",
    "close_event_receipts",
    "rule_proposals",
)

_TRADE_ADDITIONS = {
    "initial_quantity": "FLOAT",
    "realized_pnl": "FLOAT",
    "fees": "FLOAT",
    "broker_order_id": "VARCHAR(64)",
    "client_order_id": "VARCHAR(64)",
    "last_fill_id": "VARCHAR(64)",
    "sector": "VARCHAR(64)",
    "protection": "VARCHAR(24)",
    "entry_session": "VARCHAR(16)",
    "protection_failed_at": "TIMESTAMP",
    "initial_risk_amount": "FLOAT",
    "reconciliation_status": "VARCHAR(64)",
    "close_reason": "VARCHAR(32)",
    "exit_attempt": "INTEGER NOT NULL DEFAULT 0",
    "exit_client_order_id": "VARCHAR(64)",
    "peak_price": "FLOAT",
    "strategy_version": "VARCHAR(64)",
    "config_fingerprint": "VARCHAR(64)",
    "accounting_checked_at": "TIMESTAMP",
}


def _migrate_columns(sync_conn) -> None:
    inspector = inspect(sync_conn)
    tables = set(inspector.get_table_names())

    def add_columns(table: str, additions: dict[str, str]) -> None:
        if table not in tables:
            return
        existing = {column["name"] for column in inspector.get_columns(table)}
        for name, sql_type in additions.items():
            if name not in existing:
                sync_conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}"))

    add_columns("trade_journals", _JOURNAL_ADDITIONS)
    add_columns("close_event_receipts", _RECEIPT_ADDITIONS)
    add_columns("adaptive_state", _ADAPTIVE_ADDITIONS)
    add_columns("broker_entry_fences", _FENCE_ADDITIONS)
    add_columns("rule_proposals", _PROPOSAL_ADDITIONS)
    if "rule_proposals" in tables:
        indexes = {index["name"] for index in inspector.get_indexes("rule_proposals")}
        if "ix_rule_proposals_trace_id" not in indexes:
            sync_conn.execute(
                text(
                    "CREATE UNIQUE INDEX IF NOT EXISTS ix_rule_proposals_trace_id "
                    "ON rule_proposals (trace_id)"
                )
            )

    if "risk_reservations" in tables:
        existing = {column["name"] for column in inspector.get_columns("risk_reservations")}
        if "position_size" not in existing:
            sync_conn.execute(text("ALTER TABLE risk_reservations ADD COLUMN position_size FLOAT"))

    if "trades" in tables:
        columns = {column["name"]: column for column in inspector.get_columns("trades")}
        for name, sql_type in _TRADE_ADDITIONS.items():
            if name in columns:
                continue
            sync_conn.execute(text(f"ALTER TABLE trades ADD COLUMN {name} {sql_type}"))
        reconciliation = columns.get("reconciliation_status")
        reconciliation_type = reconciliation.get("type") if reconciliation else None
        dialect_name = getattr(getattr(sync_conn, "dialect", None), "name", None)
        if (
            dialect_name == "postgresql"
            and getattr(reconciliation_type, "length", None) is not None
            and reconciliation_type.length < 64
        ):
            sync_conn.execute(
                text(
                    "ALTER TABLE trades ALTER COLUMN reconciliation_status "
                    "TYPE VARCHAR(64)"
                )
            )

    if "system_kpis" in tables:
        columns = {column["name"]: column for column in inspector.get_columns("system_kpis")}
        health_type = columns["system_health"]["type"]
        if getattr(health_type, "length", None) is not None and health_type.length < 32:
            sync_conn.execute(
                text("ALTER TABLE system_kpis ALTER COLUMN system_health TYPE VARCHAR(32)")
            )


def _migrate_learning_cursor(sync_conn) -> None:
    """Install atomic source-version triggers without rewriting trading history.

    A NULL checkpoint deliberately forces one full learning rebuild after an
    upgrade. Statement-level triggers keep the hot-path overhead bounded and
    count zero-row writes conservatively; an unnecessary rebuild is safe, while
    a missed late mutation is not.
    """
    dialect = sync_conn.dialect.name
    if dialect not in {"postgresql", "sqlite"}:
        return
    tables = set(inspect(sync_conn).get_table_names())
    if "learning_change_state" not in tables:
        return
    sync_conn.execute(
        text(
            "INSERT INTO learning_change_state "
            "(id, version, checkpoint_version, checkpoint_generation) "
            "VALUES (1, 0, NULL, NULL) ON CONFLICT (id) DO NOTHING"
        )
    )
    if dialect == "postgresql":
        sync_conn.execute(
            text(
                "CREATE OR REPLACE FUNCTION learning_change_touch() "
                "RETURNS trigger AS $$ "
                "BEGIN "
                "UPDATE learning_change_state SET version = version + 1 WHERE id = 1; "
                "RETURN NULL; "
                "END; $$ LANGUAGE plpgsql"
            )
        )
    for table in _LEARNING_SOURCE_TABLES:
        if table not in tables:
            continue
        for operation in ("INSERT", "UPDATE", "DELETE"):
            trigger = f"learning_change_{table}_{operation.lower()}"
            if dialect == "postgresql":
                sync_conn.execute(text(f"DROP TRIGGER IF EXISTS {trigger} ON {table}"))
                sync_conn.execute(
                    text(
                        f"CREATE TRIGGER {trigger} AFTER {operation} ON {table} "
                        "FOR EACH STATEMENT EXECUTE FUNCTION learning_change_touch()"
                    )
                )
            else:
                sync_conn.execute(text(f"DROP TRIGGER IF EXISTS {trigger}"))
                sync_conn.execute(
                    text(
                        f"CREATE TRIGGER {trigger} AFTER {operation} ON {table} "
                        "BEGIN UPDATE learning_change_state "
                        "SET version = version + 1 WHERE id = 1; END"
                    )
                )


async def init_db() -> None:
    async with engine.begin() as conn:
        if conn.dialect.name == "postgresql":
            # Inspect-then-ALTER is not concurrency safe on a legacy schema. Keep
            # all cooperating starters on one short transaction-scoped advisory
            # lock, including the initially absent unique index. No external I/O
            # occurs here; cancellation releases the lock with the transaction,
            # and a retry safely resumes whether the DDL response committed or was lost.
            await conn.execute(
                text("SELECT pg_advisory_xact_lock(:namespace, 0)"),
                {"namespace": 0x4C45524E},  # "LERN", migration rather than snapshot key
            )
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(_migrate_columns)
        await conn.run_sync(_migrate_learning_cursor)


async def get_session() -> AsyncSession:
    async with async_session() as session:
        yield session
