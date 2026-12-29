from datetime import datetime, timedelta, timezone
import os
from uuid import UUID, uuid4

import pytest
import pytest_asyncio

from cortex.core.models import (
    EpisodicEvent,
    EventType,
    GraphNode,
    GraphRelationship,
    OutcomeStatus,
)
from cortex.storage.neo4j_store import Neo4jGraphStore
from cortex.storage.postgres_store import PostgresEpisodicStore

DEFAULT_TEST_POSTGRES_URL = "postgresql://cortex:cortex_secure_password@localhost:5432/cortex_memory"
DEFAULT_TEST_NEO4J_URI = "bolt://localhost:7687"
DEFAULT_TEST_NEO4J_USER = "neo4j"
DEFAULT_TEST_NEO4J_PASSWORD = "cortex_secure_password"

pytestmark = pytest.mark.skipif(
    os.getenv("CORTEX_RUN_INTEGRATION") != "1",
    reason="Storage integration tests are opt-in (set CORTEX_RUN_INTEGRATION=1)",
)


def _postgres_url() -> str:
    return (
        os.getenv("CORTEX_TEST_POSTGRES_URL")
        or os.getenv("CORTEX_POSTGRES_URL")
        or DEFAULT_TEST_POSTGRES_URL
    )


def _neo4j_settings() -> tuple[str, str, str]:
    return (
        os.getenv("CORTEX_TEST_NEO4J_URI") or os.getenv("CORTEX_NEO4J_URI") or DEFAULT_TEST_NEO4J_URI,
        os.getenv("CORTEX_TEST_NEO4J_USER") or os.getenv("CORTEX_NEO4J_USER") or DEFAULT_TEST_NEO4J_USER,
        os.getenv("CORTEX_TEST_NEO4J_PASSWORD")
        or os.getenv("CORTEX_NEO4J_PASSWORD")
        or DEFAULT_TEST_NEO4J_PASSWORD,
    )


@pytest_asyncio.fixture
async def pg_store():
    store = PostgresEpisodicStore(postgres_url=_postgres_url())
    created_ids: list[UUID] = []

    async def seed(event: EpisodicEvent) -> EpisodicEvent:
        await store.record_event(event)
        created_ids.append(event.event_id)
        return event

    try:
        await store.connect()
        await store.initialize_schema()
        yield store, seed
    finally:
        try:
            if created_ids and store._pool is not None:
                async with store._pool.acquire() as conn:
                    await conn.execute(
                        "DELETE FROM episodic_events WHERE event_id = ANY($1::uuid[])",
                        created_ids,
                    )
        finally:
            await store.disconnect()


@pytest_asyncio.fixture
async def neo4j_store():
    uri, user, password = _neo4j_settings()
    store = Neo4jGraphStore(uri=uri, user=user, password=password)
    node_ids: list[str] = []

    def track(node_id: str) -> str:
        node_ids.append(node_id)
        return node_id

    try:
        await store.connect()
        yield store, track
    finally:
        try:
            if node_ids and store._driver is not None:
                async with store._driver.session() as session:
                    await session.run(
                        "MATCH (n) WHERE n.id IN $ids DETACH DELETE n",
                        ids=node_ids,
                    )
        finally:
            await store.disconnect()


@pytest.mark.asyncio
async def test_find_related_failures_integration(pg_store):
    store, seed = pg_store
    run_id = uuid4().hex[:10]
    session_id = f"recall_pg_{run_id}"
    target = f"src/auth_{run_id}.py"
    target_hash = ("a" * 54) + run_id
    other_hash = ("b" * 54) + run_id
    t_12 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)

    exact_older = await seed(
        EpisodicEvent(
            session_id=session_id,
            turn_index=1,
            valid_time=t_12 - timedelta(minutes=15),
            recorded_time=t_12 - timedelta(minutes=15),
            event_type=EventType.TEST_FAILURE,
            target_entity=f"other_{run_id}.py",
            payload={"stderr": "Exact hash error", "remedy": "Rotate key"},
            outcome_status=OutcomeStatus.FAILED,
            content_hash=target_hash,
        )
    )
    target_newer = await seed(
        EpisodicEvent(
            session_id=session_id,
            turn_index=2,
            valid_time=t_12,
            recorded_time=t_12,
            event_type=EventType.TEST_FAILURE,
            target_entity=target,
            payload={"error": "Target failure at cutoff"},
            outcome_status=OutcomeStatus.FAILED,
            content_hash=other_hash,
        )
    )
    await seed(
        EpisodicEvent(
            session_id=session_id,
            turn_index=3,
            valid_time=t_12 + timedelta(seconds=1),
            recorded_time=t_12 + timedelta(seconds=1),
            event_type=EventType.TEST_FAILURE,
            target_entity=target,
            payload={"error": "Future failure"},
            outcome_status=OutcomeStatus.FAILED,
            content_hash=target_hash,
        )
    )
    await seed(
        EpisodicEvent(
            session_id=session_id,
            turn_index=4,
            valid_time=t_12 - timedelta(minutes=2),
            recorded_time=t_12 - timedelta(minutes=2),
            event_type=EventType.TEST_FAILURE,
            target_entity=target,
            payload={"error": "Non-failure event"},
            outcome_status=OutcomeStatus.SUCCESS,
            content_hash=target_hash,
        )
    )

    hits = await store.find_related_failures(target_hash, target, t_12, limit=10)
    assert [h["event_id"] for h in hits] == [exact_older.event_id, target_newer.event_id]
    assert hits[0]["exact_hash_match"] is True
    assert hits[0]["remedy"] == "Rotate key"
    assert hits[1]["exact_hash_match"] is False
    assert hits[1]["summary"] == "Target failure at cutoff"


@pytest.mark.asyncio
async def test_traverse_dependencies_temporal_bounds_and_scoping_integration(neo4j_store):
    store, track = neo4j_store
    prefix = f"recall_{uuid4().hex[:10]}"
    root = track(f"{prefix}:root")
    mid = track(f"{prefix}:mid")
    leaf = track(f"{prefix}:leaf")
    mutated = track(f"{prefix}:mutated")
    proto = track(f"{prefix}:proto")

    await store.upsert_node(GraphNode(id=root, name="root", labels=["CodeEntity"]))
    await store.upsert_node(GraphNode(id=mid, name="mid", labels=["CodeEntity"]))
    await store.upsert_node(GraphNode(id=leaf, name="leaf", labels=["CodeEntity"]))
    await store.upsert_node(GraphNode(id=mutated, name="mutated", labels=["CodeEntity"]))
    await store.upsert_node(GraphNode(id=proto, name="proto", labels=["Protocol"]))

    t_11 = datetime(2026, 12, 30, 11, 0, tzinfo=timezone.utc)
    t_12 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    t_12_ist = datetime(2026, 12, 30, 17, 30, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    t_13 = datetime(2026, 12, 30, 13, 0, tzinfo=timezone.utc)

    # root -[DEPENDS_ON]-> mid valid [12:00, 13:00)
    await store.create_bi_temporal_relationship(
        GraphRelationship(
            source_id=root,
            target_id=mid,
            rel_type="DEPENDS_ON",
            valid_from=t_12,
            valid_to=t_13,
            confidence=0.8,
            properties={"call_pattern": "load()"},
        )
    )
    # mid -[DEPENDS_ON]-> leaf valid [11:00, open)
    await store.create_bi_temporal_relationship(
        GraphRelationship(
            source_id=mid,
            target_id=leaf,
            rel_type="DEPENDS_ON",
            valid_from=t_11,
            valid_to=None,
            confidence=0.9,
        )
    )
    # root -[USES_PROTOCOL]-> proto valid [11:00, open) with higher confidence than mid
    await store.create_bi_temporal_relationship(
        GraphRelationship(
            source_id=root,
            target_id=proto,
            rel_type="USES_PROTOCOL",
            valid_from=t_11,
            valid_to=None,
            confidence=0.95,
        )
    )
    # root -[MUTATES]-> mutated (excluded from recall traversal, included in legacy inspect_graph)
    await store.create_bi_temporal_relationship(
        GraphRelationship(
            source_id=root,
            target_id=mutated,
            rel_type="MUTATES",
            valid_from=t_11,
            valid_to=None,
            confidence=1.0,
        )
    )

    at_12 = await store.traverse_dependencies(root, temporal_point=t_12_ist, max_depth=2)
    assert [h["id"] for h in at_12] == [proto, mid, leaf]
    assert at_12[1]["edge_context"] == f"{root} -[DEPENDS_ON]-> {mid} [load()]"
    assert at_12[2]["depth"] == 2
    assert len(at_12[2]["edges"]) == 2
    assert mutated not in {h["id"] for h in at_12}

    # At 13:00 (exact valid_to of root->mid), both mid and 2-hop leaf disappear.
    at_13 = await store.traverse_dependencies(root, temporal_point=t_13, max_depth=2)
    assert [h["id"] for h in at_13] == [proto]

    # Legacy inspect_graph still sees MUTATES.
    legacy = await store.inspect_graph(root, temporal_point=t_12, max_depth=1)
    assert mutated in {h["id"] for h in legacy}
