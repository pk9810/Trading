"""Durable, redelivery-safe stage handoffs.

A stage handler commits its evidence and outbound event under one receipt key.
When Redis redelivers the input, the handler republishes that receipt instead of
repeating database effects or making another decision. Redis delivery and the
downstream event remain at-least-once; the receipt makes the stage's durable
effects idempotent.
"""

from collections.abc import Iterable
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from src.bus.events import EventBus, publish_stage_event
from src.models.db import StageReceipt, async_session
from src.models.schemas import EventType, PipelineStage, TradeEvent


def new_stage_receipt(
    event: TradeEvent,
    *,
    stage: PipelineStage | str,
    event_type: EventType | None,
    payload: dict[str, Any],
    memo: str = "",
) -> StageReceipt:
    stage_value = stage.value if isinstance(stage, PipelineStage) else str(stage)
    return StageReceipt(
        trace_id=event.trace_id,
        stage=stage_value,
        symbol=event.symbol,
        market=event.market.value,
        event_type=event_type.value if event_type is not None else None,
        payload=payload,
        memo=memo,
    )


async def load_stage_receipt(
    trace_id: str,
    stage: PipelineStage | str,
    *,
    session_factory=None,
) -> StageReceipt | None:
    stage_value = stage.value if isinstance(stage, PipelineStage) else str(stage)
    factory = session_factory or async_session
    async with factory() as session:
        result = await session.execute(
            select(StageReceipt).where(
                StageReceipt.trace_id == trace_id,
                StageReceipt.stage == stage_value,
            )
        )
        return result.scalars().first()


async def add_stage_receipt(
    session,
    receipt: StageReceipt,
    *,
    records: Iterable[Any] = (),
) -> tuple[StageReceipt, bool]:
    """Add evidence and its handoff to a caller-owned transaction.

    The caller must commit the surrounding transaction before publishing. This
    variant lets a stage include another durable effect, such as a risk
    reservation, in exactly the same atomic commit.
    """
    result = await session.execute(
        select(StageReceipt).where(
            StageReceipt.trace_id == receipt.trace_id,
            StageReceipt.stage == receipt.stage,
        )
    )
    existing = result.scalars().first()
    if existing is not None:
        return existing, False
    session.add(receipt)
    for record in records:
        session.add(record)
    return receipt, True


async def commit_stage_receipt(
    receipt: StageReceipt,
    *,
    records: Iterable[Any] = (),
    session_factory=None,
) -> tuple[StageReceipt, bool]:
    """Commit evidence and its handoff once, returning (winning receipt, created).

    The unique composite key is the final cross-process fence. Per-trace event
    ordering normally prevents a race; IntegrityError handles crash failover or
    another cooperating writer without producing a second memo/record set.
    """
    factory = session_factory or async_session
    async with factory() as session:
        existing, created = await add_stage_receipt(session, receipt, records=records)
        if not created:
            return existing, False
        try:
            await session.commit()
            return receipt, True
        except IntegrityError:
            await session.rollback()

    async with factory() as session:
        result = await session.execute(
            select(StageReceipt).where(
                StageReceipt.trace_id == receipt.trace_id,
                StageReceipt.stage == receipt.stage,
            )
        )
        existing = result.scalars().first()
        if existing is not None:
            return existing, False
        # Preserve legacy uniqueness failures (for example an old TradeSetupRecord)
        # as errors. The input remains pending instead of acknowledging a handoff
        # whose receipt was never committed.
        if existing is None:
            raise IntegrityError("stage receipt commit failed without a receipt", {}, None)
        return existing, False


async def publish_receipt(bus: EventBus, receipt: StageReceipt) -> None:
    """Republish the durable handoff; terminal receipts intentionally have none."""
    if receipt.event_type is None:
        return
    await publish_stage_event(
        bus,
        trace_id=receipt.trace_id,
        event_type=EventType(receipt.event_type),
        stage=receipt.stage,
        symbol=receipt.symbol,
        market=receipt.market,
        payload=receipt.payload or {},
        memo=receipt.memo or "",
    )


async def replay_stage_receipt(bus: EventBus, receipt: StageReceipt | None) -> bool:
    if receipt is None:
        return False
    await publish_receipt(bus, receipt)
    return True
