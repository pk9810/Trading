import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from src.models import db
from src.models.db import AgentMemo, LearningChangeState


@pytest.mark.asyncio
async def test_sqlite_learning_cursor_triggers_are_idempotent_and_atomic(tmp_path, monkeypatch):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'learning-cursor.db'}")
    monkeypatch.setattr(db, "engine", engine)
    monkeypatch.setattr(db, "async_session", async_sessionmaker(engine, expire_on_commit=False))
    try:
        await db.init_db()
        await db.init_db()  # upgrades/restarts must not duplicate or lose the cursor

        async with engine.begin() as connection:
            row = (
                await connection.execute(
                    text(
                        "SELECT version, checkpoint_version, checkpoint_generation "
                        "FROM learning_change_state WHERE id = 1"
                    )
                )
            ).mappings().one()
            assert row == {
                "version": 0,
                "checkpoint_version": None,
                "checkpoint_generation": None,
            }
            triggers = (
                await connection.execute(
                    text("SELECT tbl_name, name FROM sqlite_master WHERE type = 'trigger'")
                )
            ).all()
            for table in db._LEARNING_SOURCE_TABLES:
                table_triggers = [name for source, name in triggers if source == table]
                assert len(table_triggers) == 3
                assert len(set(table_triggers)) == 3

        async with db.async_session() as session:
            memo = AgentMemo(
                trace_id="cursor-trace",
                stage="analysts",
                symbol="AAPL",
                market="us_equity",
                memo="one",
                payload={},
            )
            session.add(memo)
            await session.commit()
            version = await session.scalar(
                select(LearningChangeState.version).where(LearningChangeState.id == 1)
            )
            assert version == 1

            memo.memo = "late authoritative edit"
            await session.commit()
            assert await session.scalar(
                select(LearningChangeState.version).where(LearningChangeState.id == 1)
            ) == 2

            await session.delete(memo)
            await session.commit()
            assert await session.scalar(
                select(LearningChangeState.version).where(LearningChangeState.id == 1)
            ) == 3
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_existing_entry_fence_gains_protection_fields_without_losing_owner(
    tmp_path, monkeypatch
):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'fence-upgrade.db'}")
    monkeypatch.setattr(db, "engine", engine)
    monkeypatch.setattr(db, "async_session", async_sessionmaker(engine, expire_on_commit=False))
    try:
        async with engine.begin() as connection:
            await connection.execute(
                text(
                    """
                    CREATE TABLE broker_entry_fences (
                        account_key VARCHAR(64) NOT NULL,
                        market VARCHAR(32) NOT NULL,
                        symbol VARCHAR(32) NOT NULL,
                        generation BIGINT NOT NULL,
                        state VARCHAR(24) NOT NULL,
                        order_id VARCHAR(64),
                        client_order_id VARCHAR(64),
                        previous_order_id VARCHAR(64),
                        direction VARCHAR(8),
                        filled_quantity FLOAT,
                        filled_price FLOAT,
                        filled_at TIMESTAMP,
                        updated_at TIMESTAMP NOT NULL,
                        PRIMARY KEY (account_key, market, symbol)
                    )
                    """
                )
            )
            await connection.execute(
                text(
                    """
                    INSERT INTO broker_entry_fences (
                        account_key, market, symbol, generation, state, order_id,
                        direction, filled_quantity, filled_price, updated_at
                    ) VALUES (
                        'account', 'us_equity', 'AAPL', 7, 'active', 'order-old',
                        'LONG', 10, 100.25, CURRENT_TIMESTAMP
                    )
                    """
                )
            )
        await db.init_db()
        await db.init_db()
        async with db.async_session() as session:
            row = (
                await session.execute(
                    text(
                        """
                        SELECT order_id, direction, filled_quantity, filled_price,
                               protection_order_id, protection_client_order_id,
                               protection_request, protection_attempt
                        FROM broker_entry_fences
                        """
                    )
                )
            ).mappings().one()
            assert row == {
                "order_id": "order-old",
                "direction": "LONG",
                "filled_quantity": 10,
                "filled_price": 100.25,
                "protection_order_id": None,
                "protection_client_order_id": None,
                "protection_request": None,
                "protection_attempt": 0,
            }
    finally:
        await engine.dispose()
