import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import os
from typing import Any, Dict, List
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest
import pytest_asyncio

from cortex.core.models import (
    EpisodeReconciliation,
    EpisodicEvent,
    EventType,
    GraphNode,
    GraphRelationship,
    OutcomeStatus,
    ReconciliationAction,
    ReconciliationInstruction,
)
from cortex.engine.consolidation_daemon import ConsolidationDaemon
from cortex.storage.neo4j_store import DependencyCycleError, MissingGraphEndpointError, Neo4jGraphStore
from cortex.storage.postgres_store import PostgresEpisodicStore

DEFAULT_TEST_POSTGRES_URL = "postgresql://cortex:cortex_secure_password@localhost:5432/cortex_memory"
DEFAULT_TEST_NEO4J_URI = "bolt://localhost:7687"
DEFAULT_TEST_NEO4J_USER = "neo4j"
DEFAULT_TEST_NEO4J_PASSWORD = "cortex_secure_password"

pytestmark = pytest.mark.skipif(
    os.getenv("CORTEX_RUN_INTEGRATION") != "1",
    reason="Storage integration tests are opt-in (set CORTEX_RUN_INTEGRATION=1)",
)


def _neo4j_settings() -> tuple[str, str, str]:
    return (
        os.getenv("CORTEX_TEST_NEO4J_URI") or os.getenv("CORTEX_NEO4J_URI") or DEFAULT_TEST_NEO4J_URI,
        os.getenv("CORTEX_TEST_NEO4J_USER") or os.getenv("CORTEX_NEO4J_USER") or DEFAULT_TEST_NEO4J_USER,
        os.getenv("CORTEX_TEST_NEO4J_PASSWORD")
        or os.getenv("CORTEX_NEO4J_PASSWORD")
        or DEFAULT_TEST_NEO4J_PASSWORD,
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


@pytest_asyncio.fixture
async def neo4j_stores():
    uri, user, password = _neo4j_settings()
    store_a = Neo4jGraphStore(uri=uri, user=user, password=password)
    store_b = Neo4jGraphStore(uri=uri, user=user, password=password)
    owned_node_ids: List[str] = []
    owned_receipt_ids: List[str] = []

    def track_nodes(*node_ids: str) -> None:
        owned_node_ids.extend(node_ids)

    def track_receipts(*event_ids: UUID) -> None:
        owned_receipt_ids.extend(str(eid) for eid in event_ids)

    try:
        await store_a.connect()
        await store_b.connect()
        await store_a.initialize_schema()
        yield store_a, store_b, track_nodes, track_receipts
    finally:
        try:
            if store_a._driver is not None:
                async with store_a._driver.session() as session:
                    if owned_node_ids:
                        await session.run(
                            "MATCH (n) WHERE n.id IN $ids DETACH DELETE n",
                            ids=list(set(owned_node_ids)),
                        )
                    if owned_receipt_ids:
                        await session.run(
                            "MATCH (rc:EpisodeReceipt) WHERE rc.event_id IN $ids DELETE rc",
                            ids=list(set(owned_receipt_ids)),
                        )
        finally:
            await store_b.disconnect()
            await store_a.disconnect()


class _FailOnceCompletePgWrapper:
    def __init__(self, inner: PostgresEpisodicStore, fail_times: int = 1):
        self._inner = inner
        self._remaining_failures = fail_times

    @asynccontextmanager
    async def claim_batch(self, limit: int = 25, session_id: str | None = None):
        async with self._inner.claim_batch(limit=limit, session_id=session_id) as batch:
            orig_complete = batch.complete

            async def _maybe_fail_complete() -> None:
                if self._remaining_failures > 0:
                    self._remaining_failures -= 1
                    raise RuntimeError("injected postgres completion failure")
                await orig_complete()

            batch.complete = _maybe_fail_complete
            yield batch


@pytest.mark.asyncio
async def test_retry_after_postgres_failure_does_not_repeat_graph_write(pg_stores, neo4j_stores):
    pg_store, _, seed = pg_stores
    neo4j_store, _, track_nodes, track_receipts = neo4j_stores
    suffix = uuid4().hex[:12]
    session_id = f"test_replay_{suffix}"
    node_a = f"replay_a_{suffix}"
    node_b = f"replay_b_{suffix}"
    t0 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)

    ep1 = await seed(_make_event(session_id, 1, t0))
    ep2 = await seed(_make_event(session_id, 2, t0 + timedelta(seconds=1), event_type=EventType.TOOL_CALL))
    track_nodes(node_a, node_b)
    track_receipts(ep1.event_id, ep2.event_id)

    fake_provider = AsyncMock()
    fake_provider.reflect.return_value = [
        EpisodeReconciliation(
            event_id=ep1.event_id,
            instructions=[
                ReconciliationInstruction(
                    action=ReconciliationAction.ADD,
                    target_type="NODE",
                    node_data=GraphNode(id=node_a, name=node_a, labels=["CodeEntity"]),
                    reasoning="Add A",
                ),
                ReconciliationInstruction(
                    action=ReconciliationAction.ADD,
                    target_type="NODE",
                    node_data=GraphNode(id=node_b, name=node_b, labels=["CodeEntity"]),
                    reasoning="Add B",
                ),
                ReconciliationInstruction(
                    action=ReconciliationAction.ADD,
                    target_type="RELATIONSHIP",
                    relationship_data=GraphRelationship(
                        source_id=node_a, target_id=node_b, rel_type="DEPENDS_ON"
                    ),
                    reasoning="A depends on B",
                ),
            ],
        ),
        EpisodeReconciliation(
            event_id=ep2.event_id,
            instructions=[
                ReconciliationInstruction(
                    action=ReconciliationAction.NOOP,
                    target_type="NODE",
                    reasoning="Transient tool call",
                )
            ],
        ),
    ]

    failing_pg = _FailOnceCompletePgWrapper(pg_store, fail_times=1)
    daemon = ConsolidationDaemon(
        postgres_store=failing_pg,
        neo4j_store=neo4j_store,
        reflection_provider=fake_provider,
    )

    with pytest.raises(RuntimeError, match="injected postgres completion failure"):
        await daemon.consolidate_batch(limit=10, session_id=session_id)

    # Retry should find committed receipts, skip model call & graph mutation, and complete PG.
    retry_result = await daemon.consolidate_batch(limit=10, session_id=session_id)
    assert retry_result.events_consolidated == 2
    assert retry_result.graph_mutations == {"added": 0, "updated": 0, "invalidated": 0, "noop": 0}
    assert fake_provider.reflect.await_count == 1

    async with neo4j_store._driver.session() as session:
        rel_res = await session.run(
            "MATCH (a {id: $a})-[r:DEPENDS_ON]->(b {id: $b}) RETURN count(r) AS cnt",
            a=node_a,
            b=node_b,
        )
        assert (await rel_res.single())["cnt"] == 1

        rc_res = await session.run(
            "MATCH (rc:EpisodeReceipt) WHERE rc.event_id IN $ids RETURN count(rc) AS cnt",
            ids=[str(ep1.event_id), str(ep2.event_id)],
        )
        assert (await rc_res.single())["cnt"] == 2

    async with pg_store._pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT consolidated FROM episodic_events WHERE session_id = $1",
            session_id,
        )
    assert len(rows) == 2
    assert all(r["consolidated"] is True for r in rows)


@pytest.mark.asyncio
async def test_neo4j_11_hop_cycle_and_concurrent_opposing_edges(neo4j_stores):
    store_a, store_b, track_nodes, track_receipts = neo4j_stores
    suffix = uuid4().hex[:12]
    node_ids = [f"cyc_{suffix}_{i}" for i in range(12)]
    track_nodes(*node_ids)
    t10 = datetime(2026, 12, 30, 10, 0, tzinfo=timezone.utc)
    t12 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)

    seed_ep = _make_event(f"test_cyc_{suffix}", 1, t10)
    track_receipts(seed_ep.event_id)
    seed_instructions = [
        ReconciliationInstruction(
            action=ReconciliationAction.ADD,
            target_type="NODE",
            node_data=GraphNode(id=nid, name=nid, labels=["CodeEntity"]),
            reasoning="seed node",
        )
        for nid in node_ids
    ] + [
        ReconciliationInstruction(
            action=ReconciliationAction.ADD,
            target_type="RELATIONSHIP",
            relationship_data=GraphRelationship(
                source_id=node_ids[i], target_id=node_ids[i + 1], rel_type="DEPENDS_ON"
            ),
            reasoning="seed chain edge",
        )
        for i in range(11)
    ]
    await store_a.apply_episode_reconciliations(
        [seed_ep],
        [EpisodeReconciliation(event_id=seed_ep.event_id, instructions=seed_instructions)],
    )

    cyc_ep = _make_event(f"test_cyc_{suffix}", 2, t12)
    track_receipts(cyc_ep.event_id)
    with pytest.raises(DependencyCycleError):
        await store_a.apply_episode_reconciliations(
            [cyc_ep],
            [
                EpisodeReconciliation(
                    event_id=cyc_ep.event_id,
                    instructions=[
                        ReconciliationInstruction(
                            action=ReconciliationAction.ADD,
                            target_type="RELATIONSHIP",
                            relationship_data=GraphRelationship(
                                source_id=node_ids[11], target_id=node_ids[0], rel_type="DEPENDS_ON"
                            ),
                            reasoning="11-hop cycle",
                        )
                    ],
                )
            ],
        )

    # Concurrent opposing edges on fresh pair must serialize so exactly one commits.
    pair_a, pair_b = f"pair_a_{suffix}", f"pair_b_{suffix}"
    track_nodes(pair_a, pair_b)
    pair_seed = _make_event(f"test_pair_{suffix}", 1, t10)
    track_receipts(pair_seed.event_id)
    await store_a.apply_episode_reconciliations(
        [pair_seed],
        [
            EpisodeReconciliation(
                event_id=pair_seed.event_id,
                instructions=[
                    ReconciliationInstruction(
                        action=ReconciliationAction.ADD,
                        target_type="NODE",
                        node_data=GraphNode(id=pair_a, name=pair_a, labels=["CodeEntity"]),
                        reasoning="seed pair A",
                    ),
                    ReconciliationInstruction(
                        action=ReconciliationAction.ADD,
                        target_type="NODE",
                        node_data=GraphNode(id=pair_b, name=pair_b, labels=["CodeEntity"]),
                        reasoning="seed pair B",
                    ),
                ],
            )
        ],
    )

    ep_ab = _make_event(f"test_pair_{suffix}", 2, t12)
    ep_ba = _make_event(f"test_pair_{suffix}", 3, t12)
    track_receipts(ep_ab.event_id, ep_ba.event_id)

    outcomes = await asyncio.gather(
        store_a.apply_episode_reconciliations(
            [ep_ab],
            [
                EpisodeReconciliation(
                    event_id=ep_ab.event_id,
                    instructions=[
                        ReconciliationInstruction(
                            action=ReconciliationAction.ADD,
                            target_type="RELATIONSHIP",
                            relationship_data=GraphRelationship(
                                source_id=pair_a, target_id=pair_b, rel_type="DEPENDS_ON"
                            ),
                            reasoning="A -> B",
                        )
                    ],
                )
            ],
        ),
        store_b.apply_episode_reconciliations(
            [ep_ba],
            [
                EpisodeReconciliation(
                    event_id=ep_ba.event_id,
                    instructions=[
                        ReconciliationInstruction(
                            action=ReconciliationAction.ADD,
                            target_type="RELATIONSHIP",
                            relationship_data=GraphRelationship(
                                source_id=pair_b, target_id=pair_a, rel_type="DEPENDS_ON"
                            ),
                            reasoning="B -> A",
                        )
                    ],
                )
            ],
        ),
        return_exceptions=True,
    )
    assert sum(1 for o in outcomes if isinstance(o, dict)) == 1
    assert sum(1 for o in outcomes if isinstance(o, DependencyCycleError)) == 1


@pytest.mark.asyncio
async def test_neo4j_relationship_interval_selection_and_same_time_delete(neo4j_stores):
    store, _, track_nodes, track_receipts = neo4j_stores
    suffix = uuid4().hex[:12]
    src, dst = f"int_a_{suffix}", f"int_b_{suffix}"
    track_nodes(src, dst)
    t10 = datetime(2026, 12, 30, 10, 0, tzinfo=timezone.utc)
    t12 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    t14 = datetime(2026, 12, 30, 14, 0, tzinfo=timezone.utc)

    ep_setup = _make_event(f"test_int_{suffix}", 1, t10)
    ep_future = _make_event(f"test_int_{suffix}", 2, t14)
    ep_same_del = _make_event(f"test_int_{suffix}", 3, t10)
    ep_check_upd = _make_event(f"test_int_{suffix}", 4, t12)
    track_receipts(ep_setup.event_id, ep_future.event_id, ep_same_del.event_id, ep_check_upd.event_id)

    await store.apply_episode_reconciliations(
        [ep_setup, ep_future],
        [
            EpisodeReconciliation(
                event_id=ep_setup.event_id,
                instructions=[
                    ReconciliationInstruction(
                        action=ReconciliationAction.ADD,
                        target_type="NODE",
                        node_data=GraphNode(id=src, name=src, labels=["CodeEntity"]),
                        reasoning="src",
                    ),
                    ReconciliationInstruction(
                        action=ReconciliationAction.ADD,
                        target_type="NODE",
                        node_data=GraphNode(id=dst, name=dst, labels=["CodeEntity"]),
                        reasoning="dst",
                    ),
                    ReconciliationInstruction(
                        action=ReconciliationAction.ADD,
                        target_type="RELATIONSHIP",
                        relationship_data=GraphRelationship(
                            source_id=src, target_id=dst, rel_type="DEPENDS_ON", confidence=0.5
                        ),
                        reasoning="edge at 10:00",
                    ),
                ],
            ),
            EpisodeReconciliation(
                event_id=ep_future.event_id,
                instructions=[
                    ReconciliationInstruction(
                        action=ReconciliationAction.ADD,
                        target_type="RELATIONSHIP",
                        relationship_data=GraphRelationship(
                            source_id=src, target_id=dst, rel_type="DEPENDS_ON", confidence=0.8
                        ),
                        reasoning="future edge at 14:00",
                    ),
                ],
            ),
        ],
    )

    counts = await store.apply_episode_reconciliations(
        [ep_same_del],
        [
            EpisodeReconciliation(
                event_id=ep_same_del.event_id,
                instructions=[
                    ReconciliationInstruction(
                        action=ReconciliationAction.DELETE,
                        target_type="RELATIONSHIP",
                        source_id=src,
                        target_id=dst,
                        rel_type="DEPENDS_ON",
                        reasoning="same-time delete at 10:00",
                    )
                ],
            )
        ],
    )
    assert counts["invalidated"] == 1

    with pytest.raises(MissingGraphEndpointError):
        await store.apply_episode_reconciliations(
            [ep_check_upd],
            [
                EpisodeReconciliation(
                    event_id=ep_check_upd.event_id,
                    instructions=[
                        ReconciliationInstruction(
                            action=ReconciliationAction.UPDATE,
                            target_type="RELATIONSHIP",
                            relationship_data=GraphRelationship(
                                source_id=src, target_id=dst, rel_type="DEPENDS_ON", confidence=0.1
                            ),
                            reasoning="must ignore future edge at 14:00 and retracted edge at 10:00",
                        )
                    ],
                )
            ],
        )
