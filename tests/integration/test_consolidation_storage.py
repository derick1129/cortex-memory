import asyncio
from datetime import datetime, timedelta, timezone
import os
from typing import Any, Dict, List
from uuid import UUID, uuid4

import pytest
import pytest_asyncio

from cortex.core.models import EpisodicEvent, EventType, OutcomeStatus
from cortex.storage.postgres_store import PostgresEpisodicStore

DEFAULT_TEST_POSTGRES_URL = "postgresql://cortex:cortex_secure_password@localhost:5432/cortex_memory"

pytestmark = pytest.mark.skipif(
    os.getenv("CORTEX_RUN_INTEGRATION") != "1",
    reason="PostgreSQL integration tests are opt-in (set CORTEX_RUN_INTEGRATION=1)",
)


def _postgres_url() -> str:
    return (
        os.getenv("CORTEX_TEST_POSTGRES_URL")
        or os.getenv("CORTEX_POSTGRES_URL")
        or DEFAULT_TEST_POSTGRES_URL
    )


def _make_event(
    session_id: str,
    turn_index: int,
    valid_time: datetime,
    *,
    event_id: UUID | None = None,
    event_type: EventType = EventType.FILE_EDIT,
    target_entity: str = "src/example.py",
    payload: Dict[str, Any] | None = None,
    outcome_status: OutcomeStatus = OutcomeStatus.SUCCESS,
) -> EpisodicEvent:
    kwargs: Dict[str, Any] = {
        "session_id": session_id,
        "turn_index": turn_index,
        "valid_time": valid_time,
        "recorded_time": valid_time,
        "event_type": event_type,
        "target_entity": target_entity,
        "payload": payload if payload is not None else {"turn": turn_index},
        "outcome_status": outcome_status,
    }
    if event_id is not None:
        kwargs["event_id"] = event_id
    return EpisodicEvent(**kwargs)


@pytest_asyncio.fixture
async def pg_stores():
    url = _postgres_url()
    store_a = PostgresEpisodicStore(postgres_url=url)
    store_b = PostgresEpisodicStore(postgres_url=url)
    created_ids: List[UUID] = []

    async def seed(event: EpisodicEvent) -> EpisodicEvent:
        await store_a.record_event(event)
        created_ids.append(event.event_id)
        return event

    try:
        await store_a.connect()
        await store_b.connect()
        await store_a.initialize_schema()
        yield store_a, store_b, seed
    finally:
        try:
            if created_ids and store_a._pool is not None:
                async with store_a._pool.acquire() as conn:
                    await conn.execute(
                        "DELETE FROM episodic_events WHERE event_id = ANY($1::uuid[])",
                        created_ids,
                    )
        finally:
            await store_b.disconnect()
            await store_a.disconnect()


@pytest.mark.asyncio
async def test_concurrent_claims_are_disjoint(pg_stores):
    store_a, store_b, seed = pg_stores
    session_id = f"test_disjoint_{uuid4().hex[:12]}"
    base = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)

    for i in range(4):
        await seed(_make_event(session_id, i, base + timedelta(seconds=i)))

    async with store_a.claim_batch(limit=2, session_id=session_id) as batch_1:
        ids_1 = [e.event_id for e in batch_1.episodes]
        assert len(ids_1) == 2

        async with store_b.claim_batch(limit=2, session_id=session_id) as batch_2:
            ids_2 = [e.event_id for e in batch_2.episodes]
            assert len(ids_2) == 2
            assert set(ids_1).isdisjoint(set(ids_2))
            await batch_2.complete()

        await batch_1.complete()

    async with store_a.claim_batch(limit=10, session_id=session_id) as empty_batch:
        assert empty_batch.episodes == []

    async with store_a._pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT event_id, consolidated, consolidated_at FROM episodic_events WHERE session_id = $1",
            session_id,
        )
    assert len(rows) == 4
    assert all(r["consolidated"] is True and r["consolidated_at"] is not None for r in rows)


@pytest.mark.asyncio
async def test_claim_batch_orders_by_valid_time_then_event_id(pg_stores):
    store_a, _, seed = pg_stores
    session_id = f"test_order_{uuid4().hex[:12]}"
    t0 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=10)

    id_low, id_high = sorted([uuid4(), uuid4()])
    ev_late = await seed(_make_event(session_id, 3, t1, payload={"order": "late"}))
    ev_tie_high = await seed(_make_event(session_id, 2, t0, event_id=id_high, payload={"order": "tie_high"}))
    ev_tie_low = await seed(_make_event(session_id, 1, t0, event_id=id_low, payload={"order": "tie_low"}))

    async with store_a.claim_batch(limit=10, session_id=session_id) as batch:
        claimed = batch.episodes
        assert [e.event_id for e in claimed] == [ev_tie_low.event_id, ev_tie_high.event_id, ev_late.event_id]
        assert claimed[0].payload == {"order": "tie_low"}
        assert claimed[0].event_type == EventType.FILE_EDIT
        assert claimed[0].outcome_status == OutcomeStatus.SUCCESS
        assert claimed[0].target_entity == "src/example.py"
        assert claimed[0].consolidated is False
        assert claimed[0].consolidated_at is None
        assert claimed[0].content_hash == ev_tie_low.content_hash
        await batch.complete()


@pytest.mark.asyncio
async def test_claim_batch_filters_by_session_id(pg_stores):
    store_a, _, seed = pg_stores
    sess_a = f"test_sess_a_{uuid4().hex[:12]}"
    sess_b = f"test_sess_b_{uuid4().hex[:12]}"
    t0 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)

    ev_a = await seed(_make_event(sess_a, 1, t0))
    ev_b = await seed(_make_event(sess_b, 1, t0 + timedelta(seconds=5)))

    async with store_a.claim_batch(limit=10, session_id=sess_b) as batch:
        assert [e.event_id for e in batch.episodes] == [ev_b.event_id]
        await batch.complete()

    async with store_a.claim_batch(limit=10, session_id=sess_a) as remaining:
        assert [e.event_id for e in remaining.episodes] == [ev_a.event_id]


@pytest.mark.asyncio
async def test_claim_batch_respects_limit_and_validates_bounds(pg_stores):
    store_a, _, seed = pg_stores
    session_id = f"test_limit_{uuid4().hex[:12]}"
    base = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)

    for bad_limit in (0, -1, 51):
        with pytest.raises(ValueError):
            async with store_a.claim_batch(limit=bad_limit, session_id=session_id):
                pass

    seeded = [await seed(_make_event(session_id, i, base + timedelta(seconds=i))) for i in range(5)]

    async with store_a.claim_batch(limit=2, session_id=session_id) as first:
        assert [e.event_id for e in first.episodes] == [e.event_id for e in seeded[:2]]
        await first.complete()

    async with store_a.claim_batch(limit=10, session_id=session_id) as second:
        assert [e.event_id for e in second.episodes] == [e.event_id for e in seeded[2:]]
        await second.complete()


@pytest.mark.asyncio
async def test_failed_and_uncompleted_claims_roll_back(pg_stores):
    store_a, store_b, seed = pg_stores
    session_id = f"test_rollback_{uuid4().hex[:12]}"
    t0 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    ev = await seed(_make_event(session_id, 1, t0))

    # 1. Exception before complete() rolls back and releases lock
    with pytest.raises(RuntimeError, match="boom"):
        async with store_a.claim_batch(limit=5, session_id=session_id) as batch:
            assert [e.event_id for e in batch.episodes] == [ev.event_id]
            raise RuntimeError("boom")

    # 2. Normal exit without complete() also rolls back
    async with store_b.claim_batch(limit=5, session_id=session_id) as batch:
        assert [e.event_id for e in batch.episodes] == [ev.event_id]

    # 3. Exception after complete() but before commit rolls back the UPDATE
    with pytest.raises(RuntimeError, match="post-complete boom"):
        async with store_a.claim_batch(limit=5, session_id=session_id) as batch:
            assert [e.event_id for e in batch.episodes] == [ev.event_id]
            await batch.complete()
            raise RuntimeError("post-complete boom")

    # 4. Still unconsolidated and claimable on next cycle
    async with store_b.claim_batch(limit=5, session_id=session_id) as batch:
        assert [e.event_id for e in batch.episodes] == [ev.event_id]
        await batch.complete()

    async with store_a.claim_batch(limit=5, session_id=session_id) as empty_batch:
        assert empty_batch.episodes == []


@pytest.mark.asyncio
async def test_cancelled_claim_rolls_back_promptly(pg_stores):
    store_a, store_b, seed = pg_stores
    session_id = f"test_cancel_{uuid4().hex[:12]}"
    ev = await seed(_make_event(session_id, 1, datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)))

    claimed = asyncio.Event()

    async def hold_claim() -> None:
        async with store_a.claim_batch(limit=5, session_id=session_id) as batch:
            assert [e.event_id for e in batch.episodes] == [ev.event_id]
            claimed.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(hold_claim())
    await asyncio.wait_for(claimed.wait(), timeout=5.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    async with store_b.claim_batch(limit=5, session_id=session_id) as batch:
        assert [e.event_id for e in batch.episodes] == [ev.event_id]
        await batch.complete()
