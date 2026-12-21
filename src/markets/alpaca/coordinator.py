"""Durable, serialized ownership for system-owned Alpaca entry cycles."""

from __future__ import annotations

import asyncio
import hashlib
import math
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select, text

from src.models.db import BrokerEntryFence
from src.models.schemas import OrderRequest, OrderResult

EMPTY = "empty"
ENTRY_PENDING = "entry_pending"
ACTIVE = "active"
PROTECTION_PENDING = "protection_pending"
CLOSE_PENDING = "close_pending"
# A pre-fence trade may request an exact-evidence exit without being promoted
# to ACTIVE ownership. This state blocks replacements until the close resolves.
LEGACY_CLOSE_PENDING = "legacy_close_pending"
_CLEAN_REJECTIONS = {"rejected", "canceled", "expired"}
_LOCK_TIMEOUT_SECONDS = 30.0
_LOCAL_LOCKS: dict[str, list] = {}


@dataclass(slots=True)
class FenceState:
    generation: int = 0
    state: str = EMPTY
    order_id: str | None = None
    client_order_id: str | None = None
    previous_order_id: str | None = None
    direction: str | None = None
    filled_quantity: float | None = None
    filled_price: float | None = None
    filled_at: datetime | None = None
    protection_order_id: str | None = None
    protection_client_order_id: str | None = None
    protection_request: dict | None = None
    protection_attempt: int = 0


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _signed_lock_key(value: str) -> int:
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], signed=True)


def _clean_rejection(result: OrderResult) -> bool:
    return (
        result.status in _CLEAN_REJECTIONS
        and not result.filled_qty
        and not result.filled_price
    )


def _complete_fill(result: OrderResult) -> bool:
    return bool(
        result.status == "filled"
        and result.order_id
        and result.filled_at is not None
        and result.filled_qty is not None
        and result.filled_price is not None
        and math.isfinite(result.filled_qty)
        and math.isfinite(result.filled_price)
        and result.filled_qty > 0
        and result.filled_price > 0
    )


@asynccontextmanager
async def _local_lock(key: str):
    item = _LOCAL_LOCKS.get(key)
    if item is None:
        item = [asyncio.Lock(), 0]
        _LOCAL_LOCKS[key] = item
    lock = item[0]
    item[1] += 1
    try:
        async with lock:
            yield
    finally:
        item[1] -= 1
        if item[1] == 0:
            _LOCAL_LOCKS.pop(key, None)


class EntryCoordinator:
    """Coordinate entries/closes for one broker account.

    A session factory enables the durable DB fence and a cross-process operation
    lock. Without one, state is intentionally confined to this coordinator and
    is useful only for explicitly shared in-process adapters and isolated tests.
    """

    def __init__(self, account_key: str):
        self.account_key = account_key
        self._states: dict[tuple[str, str], FenceState] = {}

    def operation(
        self,
        market: str,
        symbol: str,
        *,
        session_factory=None,
    ) -> _OperationContext:
        return _OperationContext(self, market, symbol.upper(), session_factory)

    async def current(
        self, market: str, symbol: str, *, session_factory=None
    ) -> FenceState:
        if session_factory is None:
            return replace(self._states.get((market, symbol.upper()), FenceState()))
        async with session_factory() as db:
            return await self._read(db, market, symbol.upper())

    async def recover_entry(
        self,
        market: str,
        symbol: str,
        order: OrderRequest,
        result: OrderResult,
        *,
        session_factory=None,
    ) -> bool:
        """Resolve only the exact persisted pending generation for this client ID."""
        async with self.operation(
            market, symbol, session_factory=session_factory
        ) as operation:
            state = await operation._read()
            if (
                state.state in {ACTIVE, PROTECTION_PENDING}
                and state.order_id == result.order_id
                and _complete_fill(result)
            ):
                # Protection-pending already belongs to this exact committed
                # entry. Leave the mutation fence intact so the caller must still
                # reconcile its exact broker outcome before any close or replace.
                return True
            if (
                state.state in {EMPTY, ACTIVE}
                and state.client_order_id == order.client_order_id
                and _clean_rejection(result)
            ):
                return True
            if (
                state.state != ENTRY_PENDING
                or state.client_order_id != order.client_order_id
            ):
                return False
            operation.generation = state.generation
            return await operation.finish_entry(order, result)

    async def _read(self, db, market: str, symbol: str) -> FenceState:
        row = await db.scalar(
            select(BrokerEntryFence).where(
                BrokerEntryFence.account_key == self.account_key,
                BrokerEntryFence.market == market,
                BrokerEntryFence.symbol == symbol,
            )
        )
        if row is None:
            return FenceState()
        return FenceState(
            generation=row.generation,
            state=row.state,
            order_id=row.order_id,
            client_order_id=row.client_order_id,
            previous_order_id=row.previous_order_id,
            direction=row.direction,
            filled_quantity=row.filled_quantity,
            filled_price=row.filled_price,
            filled_at=row.filled_at,
            protection_order_id=row.protection_order_id,
            protection_client_order_id=row.protection_client_order_id,
            protection_request=row.protection_request,
            protection_attempt=row.protection_attempt,
        )

    async def _write(
        self, db, market: str, symbol: str, state: FenceState
    ) -> None:
        row = await db.scalar(
            select(BrokerEntryFence).where(
                BrokerEntryFence.account_key == self.account_key,
                BrokerEntryFence.market == market,
                BrokerEntryFence.symbol == symbol,
            )
        )
        if row is None:
            row = BrokerEntryFence(
                account_key=self.account_key,
                market=market,
                symbol=symbol,
            )
            db.add(row)
        row.generation = state.generation
        row.state = state.state
        row.order_id = state.order_id
        row.client_order_id = state.client_order_id
        row.previous_order_id = state.previous_order_id
        row.direction = state.direction
        row.filled_quantity = state.filled_quantity
        row.filled_price = state.filled_price
        row.filled_at = state.filled_at
        row.protection_order_id = state.protection_order_id
        row.protection_client_order_id = state.protection_client_order_id
        row.protection_request = state.protection_request
        row.protection_attempt = state.protection_attempt
        await db.commit()


class FenceOperation:
    def __init__(
        self,
        coordinator: EntryCoordinator,
        market: str,
        symbol: str,
        session_factory,
    ):
        self.coordinator = coordinator
        self.market = market
        self.symbol = symbol
        self.session_factory = session_factory
        self.generation: int | None = None
        self.close_was_pending = False

    async def _read(self) -> FenceState:
        return await self.coordinator.current(
            self.market, self.symbol, session_factory=self.session_factory
        )

    async def _write(self, state: FenceState) -> None:
        if self.session_factory is None:
            self.coordinator._states[(self.market, self.symbol)] = replace(state)
            return
        async with self.session_factory() as db:
            await self.coordinator._write(db, self.market, self.symbol, state)

    async def begin_entry(self, order: OrderRequest) -> bool:
        if not order.client_order_id:
            return False
        state = await self._read()
        if state.state in {
            ENTRY_PENDING,
            PROTECTION_PENDING,
            CLOSE_PENDING,
            LEGACY_CLOSE_PENDING,
        }:
            return False
        previous = state.order_id if state.state == ACTIVE else None
        next_state = FenceState(
            generation=state.generation + 1,
            state=ENTRY_PENDING,
            client_order_id=order.client_order_id,
            previous_order_id=previous,
            # A replacement keeps the complete prior owner until its exact fill
            # commits. A clean rejection can then restore protection metadata.
            direction=(
                state.direction
                if previous
                else getattr(order.direction, "value", str(order.direction))
            ),
            filled_quantity=state.filled_quantity if previous else None,
            filled_price=state.filled_price if previous else None,
            filled_at=state.filled_at if previous else None,
            protection_attempt=state.protection_attempt,
        )
        await self._write(next_state)
        self.generation = next_state.generation
        return True

    async def finish_entry(self, order: OrderRequest, result: OrderResult) -> bool:
        state = await self._read()
        if (
            state.state != ENTRY_PENDING
            or state.client_order_id != order.client_order_id
            or state.generation != self.generation
        ):
            return False
        if _complete_fill(result):
            state.state = ACTIVE
            state.order_id = result.order_id
            state.previous_order_id = None
            state.direction = getattr(order.direction, "value", str(order.direction))
            state.filled_quantity = float(result.filled_qty)
            state.filled_price = float(result.filled_price)
            state.filled_at = result.filled_at
            if state.filled_at.tzinfo is not None:
                state.filled_at = state.filled_at.astimezone(UTC).replace(tzinfo=None)
        elif _clean_rejection(result):
            previous = state.previous_order_id
            if previous and not (
                state.direction
                and state.filled_quantity is not None
                and state.filled_price is not None
                and state.filled_at is not None
            ):
                # Pending rows written before complete-generation retention are
                # not enough to reconstruct ownership. Keep them fail-closed.
                return False
            state.state = ACTIVE if previous else EMPTY
            state.order_id = previous
            state.previous_order_id = None
            if not previous:
                state.direction = None
                state.filled_quantity = None
                state.filled_price = None
                state.filled_at = None
        else:
            # Ambiguous submissions remain pending. Only exact client-order
            # recovery for this generation may resolve them.
            return False
        await self._write(state)
        return True

    async def begin_close(
        self, expected_order_id: str, *, allow_legacy_empty: bool = False
    ) -> bool:
        state = await self._read()
        self.close_was_pending = False
        if not expected_order_id:
            return False
        if (
            allow_legacy_empty
            and state.state == EMPTY
            and state.order_id is None
        ):
            # This is not an ownership attestation. The adapter must still prove
            # the exact broker cycle before any mutation; a crash remains pending
            # and cannot restore an unverified legacy row to ACTIVE.
            state.state = LEGACY_CLOSE_PENDING
            state.order_id = expected_order_id
            state.client_order_id = None
        elif (
            state.state in {ACTIVE, CLOSE_PENDING, LEGACY_CLOSE_PENDING}
            and state.order_id == expected_order_id
        ):
            self.close_was_pending = state.state in {CLOSE_PENDING, LEGACY_CLOSE_PENDING}
            if state.state != LEGACY_CLOSE_PENDING:
                state.state = CLOSE_PENDING
        else:
            return False
        await self._write(state)
        self.generation = state.generation
        return True

    async def abort_close(self, expected_order_id: str) -> None:
        state = await self._read()
        if state.order_id != expected_order_id:
            return
        if state.state == CLOSE_PENDING:
            state.state = ACTIVE
            await self._write(state)
        elif state.state == LEGACY_CLOSE_PENDING:
            state.state = EMPTY
            state.order_id = None
            state.client_order_id = None
            state.previous_order_id = None
            state.direction = None
            state.filled_quantity = None
            state.filled_price = None
            state.filled_at = None
            await self._write(state)

    async def begin_protection(
        self,
        expected_order_id: str,
        direction: str,
        request: dict,
        *,
        broker_order_id: str | None = None,
        create: bool = False,
    ) -> FenceState | None:
        """Persist one exact stop mutation before any broker request is sent."""
        state = await self._read()
        if (
            state.state != ACTIVE
            or state.order_id != expected_order_id
            or state.direction != direction
        ):
            return None
        if create and broker_order_id:
            return None
        if not create and not broker_order_id:
            return None
        attempt = state.protection_attempt + 1
        client_order_id = None
        if create:
            identity = (
                f"{self.coordinator.account_key}:{self.market}:{self.symbol}:"
                f"{expected_order_id}:{attempt}"
            )
            client_order_id = f"aips-{_digest(identity)[:40]}"
            request["payload"]["client_order_id"] = client_order_id
        state.state = PROTECTION_PENDING
        state.protection_order_id = broker_order_id
        state.protection_client_order_id = client_order_id
        state.protection_request = request
        state.protection_attempt = attempt
        await self._write(state)
        return replace(state)

    async def finish_protection(
        self, expected_order_id: str, attempt: int
    ) -> bool:
        """Clear ambiguity only after an exact applied/terminal broker outcome."""
        state = await self._read()
        if (
            state.state != PROTECTION_PENDING
            or state.order_id != expected_order_id
            or state.protection_attempt != attempt
        ):
            return False
        state.state = ACTIVE
        state.protection_order_id = None
        state.protection_client_order_id = None
        state.protection_request = None
        await self._write(state)
        return True

    async def confirm_close(
        self, expected_order_id: str, residual: float | None
    ) -> None:
        state = await self._read()
        if state.order_id != expected_order_id or state.state not in {
            ACTIVE,
            CLOSE_PENDING,
            LEGACY_CLOSE_PENDING,
        }:
            return
        if residual is None or not math.isfinite(residual) or residual < 0:
            return
        if residual > 1e-7 and state.state not in {CLOSE_PENDING, LEGACY_CLOSE_PENDING}:
            return
        if residual <= 1e-7:
            state.generation += 1
            state.state = EMPTY
            state.order_id = None
            state.client_order_id = None
            state.previous_order_id = None
            state.direction = None
            state.filled_quantity = None
            state.filled_price = None
            state.filled_at = None
            state.protection_order_id = None
            state.protection_client_order_id = None
            state.protection_request = None
        else:
            # A partial close leaves ownership with the same entry order.
            state.state = ACTIVE
        await self._write(state)


class _OperationContext:
    def __init__(
        self,
        coordinator: EntryCoordinator,
        market: str,
        symbol: str,
        session_factory,
    ):
        self.coordinator = coordinator
        self.market = market
        self.symbol = symbol
        self.session_factory = session_factory
        self.session = None
        self.namespace = f"memory:{id(coordinator)}:{coordinator.account_key}"
        self.dialect: str | None = None
        self.database: str | None = None
        self._pg_locked = False
        self._pg_acquire_attempted = False
        self._descriptor: int | None = None

    async def __aenter__(self) -> FenceOperation:
        if self.session_factory is not None:
            self.session = self.session_factory()
            bind = self.session.bind
            self.dialect = bind.dialect.name if bind is not None else None
            if bind is not None:
                url = bind.url
                self.database = url.render_as_string(hide_password=True)
                if self.dialect == "sqlite":
                    sqlite_database = url.database or ":memory:"
                    self.database = (
                        ":memory:"
                        if sqlite_database == ":memory:" or url.query.get("mode") == "memory"
                        else str(Path(sqlite_database).resolve())
                    )
                self.namespace = f"db:{_digest(self.database)}:{self.coordinator.account_key}"
            else:
                self.namespace = f"session:{id(self.session_factory)}:{self.coordinator.account_key}"
        self.key = (
            f"{self.namespace}:{self.market}:{self.symbol}"
        )
        await self._local_lock_cm.__aenter__()
        try:
            if self.dialect == "postgresql":
                await self._acquire_postgres()
            elif self.dialect == "sqlite" and self.database != ":memory:":
                await self._acquire_sqlite()
            return FenceOperation(
                self.coordinator, self.market, self.symbol, self.session_factory
            )
        except BaseException:
            await self._release()
            raise

    @property
    def _local_lock_cm(self):
        # Created only once per context; the property keeps __aenter__ readable.
        if not hasattr(self, "_lock_cm"):
            self._lock_cm = _local_lock(self.key)
        return self._lock_cm

    async def _acquire_postgres(self) -> None:
        key = _signed_lock_key(f"{self.coordinator.account_key}:{self.market}:{self.symbol}")
        deadline = time.monotonic() + _LOCK_TIMEOUT_SECONDS
        self._pg_acquire_attempted = True
        while True:
            result = await self.session.execute(
                text("SELECT pg_try_advisory_lock(:key)"), {"key": key}
            )
            if result.scalar():
                self._pg_locked = True
                self._pg_key = key
                return
            if time.monotonic() >= deadline:
                raise TimeoutError("timed out acquiring Alpaca entry operation lock")
            await asyncio.sleep(0.01)

    async def _acquire_sqlite(self) -> None:
        import fcntl

        assert self.database is not None
        suffix = _digest(f"{self.coordinator.account_key}:{self.market}:{self.symbol}")[:24]
        path = f"{self.database}.entry-fence-{suffix}.lock"
        self._descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        deadline = time.monotonic() + _LOCK_TIMEOUT_SECONDS
        try:
            while True:
                try:
                    fcntl.flock(self._descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("timed out acquiring SQLite entry operation lock")
                    await asyncio.sleep(0.01)
        except BaseException:
            os.close(self._descriptor)
            self._descriptor = None
            raise

    async def _release(self) -> None:
        import fcntl

        error = None
        if self._descriptor is not None:
            try:
                fcntl.flock(self._descriptor, fcntl.LOCK_UN)
            except BaseException as exc:  # noqa: BLE001
                error = exc
            finally:
                os.close(self._descriptor)
                self._descriptor = None
        if self._pg_locked:
            try:
                result = await self.session.execute(
                    text("SELECT pg_advisory_unlock(:key)"), {"key": self._pg_key}
                )
                if not result.scalar():
                    raise RuntimeError("PostgreSQL entry operation lock was not held")
                self._pg_acquire_attempted = False
            except BaseException as exc:  # noqa: BLE001
                error = exc
                await self.session.invalidate()
                self._pg_acquire_attempted = False
            finally:
                self._pg_locked = False
        elif self._pg_acquire_attempted:
            # Cancellation can occur after PostgreSQL acquires the session lock
            # but before pg_try_advisory_lock returns. Never pool that connection:
            # invalidation closes it and releases any server-side lock.
            try:
                await self.session.invalidate()
            except BaseException as exc:  # noqa: BLE001
                error = exc
            finally:
                self._pg_acquire_attempted = False
        if self.session is not None:
            await self.session.close()
            self.session = None
        if hasattr(self, "_lock_cm"):
            await self._lock_cm.__aexit__(None, None, None)
        if error is not None:
            raise error

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        try:
            await self._release()
        except BaseException:
            if exc_type is None:
                raise
