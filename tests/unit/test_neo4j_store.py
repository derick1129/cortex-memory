import asyncio
import pytest
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID

from cortex.core.models import (
    EpisodeReconciliation,
    EpisodicEvent,
    EventType,
    GraphNode,
    GraphRelationship,
    OutcomeStatus,
    ReconciliationAction,
    ReconciliationInstruction,
    derive_decision_id,
)
from cortex.storage.neo4j_store import (
    DependencyCycleError,
    MissingGraphEndpointError,
    Neo4jGraphStore,
)


@pytest.mark.asyncio
async def test_connect_and_disconnect():
    store = Neo4jGraphStore(uri="bolt://localhost:7687", user="neo4j", password="password")
    assert store._driver is None

    with patch("cortex.storage.neo4j_store.AsyncGraphDatabase.driver") as mock_driver_factory:
        mock_driver = MagicMock()
        mock_driver.close = AsyncMock()
        mock_driver_factory.return_value = mock_driver

        await store.connect()
        assert store._driver == mock_driver
        mock_driver_factory.assert_called_once_with(
            "bolt://localhost:7687", auth=("neo4j", "password")
        )

        await store.disconnect()
        mock_driver.close.assert_awaited_once()
        assert store._driver is None


@pytest.mark.asyncio
async def test_initialize_schema():
    store = Neo4jGraphStore(uri="bolt://localhost:7687", user="neo4j", password="password", embedding_dim=1536)
    mock_driver = MagicMock()
    mock_session = AsyncMock()
    show_result = AsyncMock()
    show_result.data.return_value = []
    ddl_result = AsyncMock()
    ddl_result.consume = AsyncMock()

    async def fake_run(query, **_kwargs):
        if "SHOW INDEXES" in query:
            return show_result
        return ddl_result

    mock_session.run.side_effect = fake_run
    mock_driver.session.return_value.__aenter__.return_value = mock_session
    store._driver = mock_driver

    report = await store.initialize_schema()

    assert report == {
        "created": ["entity_embeddings", "decision_embeddings"],
        "rebuilt": [],
        "unchanged": [],
    }
    queries = [call.args[0] for call in mock_session.run.call_args_list]
    assert any("unique_code_entity" in q for q in queries)
    assert any("unique_decision" in q for q in queries)
    assert any("SHOW INDEXES" in q for q in queries)
    assert any("unique_episode_receipt" in q for q in queries)
    assert any("unique_dependency_lock" in q for q in queries)
    assert any("entity_embeddings" in q and "1536" in q for q in queries)
    assert any("decision_embeddings" in q and "1536" in q for q in queries)
    assert sum("db.awaitIndex" in q for q in queries) == 2


@pytest.mark.asyncio
async def test_upsert_node_cypher_execution():
    store = Neo4jGraphStore(uri="bolt://localhost:7687", user="neo4j", password="password")
    mock_driver = MagicMock()
    mock_session = AsyncMock()
    mock_driver.session.return_value.__aenter__.return_value = mock_session
    store._driver = mock_driver

    node = GraphNode(
        id="src/auth/jwt.py",
        name="jwt.py",
        labels=["CodeEntity"],
        properties={"path": "src/auth/jwt.py", "language": "python"},
        embedding=[0.1] * 1536,
    )

    await store.upsert_node(node)
    assert mock_session.run.called
    call_args = mock_session.run.call_args
    cypher = call_args.args[0]
    kwargs = call_args.kwargs
    assert "MERGE (n:CodeEntity {id: $id})" in cypher
    assert kwargs["id"] == "src/auth/jwt.py"
    assert kwargs["name"] == "jwt.py"
    assert kwargs["embedding"] == [0.1] * 1536
    assert kwargs["properties"] == {"path": "src/auth/jwt.py", "language": "python"}


@pytest.mark.asyncio
async def test_upsert_node_default_label():
    store = Neo4jGraphStore(uri="bolt://localhost:7687", user="neo4j", password="password")
    mock_driver = MagicMock()
    mock_session = AsyncMock()
    mock_driver.session.return_value.__aenter__.return_value = mock_session
    store._driver = mock_driver

    node = GraphNode(
        id="root",
        name="root",
        labels=[],
        properties={},
    )

    await store.upsert_node(node)
    call_args = mock_session.run.call_args
    cypher = call_args.args[0]
    assert "MERGE (n:CodeEntity {id: $id})" in cypher


@pytest.mark.asyncio
async def test_create_bi_temporal_relationship():
    store = Neo4jGraphStore(uri="bolt://localhost:7687", user="neo4j", password="password")
    mock_driver = MagicMock()
    mock_session = AsyncMock()
    mock_driver.session.return_value.__aenter__.return_value = mock_session
    store._driver = mock_driver

    now = datetime.now(timezone.utc)
    rel = GraphRelationship(
        source_id="src/auth/jwt.py",
        target_id="src/core/security.py",
        rel_type="IMPORTS",
        valid_from=now,
        valid_to=None,
        confidence=0.95,
        properties={"syntax": "from ... import ..."},
    )

    await store.create_bi_temporal_relationship(rel)
    assert mock_session.run.called
    call_args = mock_session.run.call_args
    cypher = call_args.args[0]
    kwargs = call_args.kwargs
    assert "CREATE (from)-[r:IMPORTS" in cypher
    assert kwargs["source_id"] == "src/auth/jwt.py"
    assert kwargs["target_id"] == "src/core/security.py"
    assert kwargs["valid_from"] == now.isoformat()
    assert kwargs["valid_to"] is None
    assert kwargs["confidence"] == 0.95
    assert kwargs["properties"] == {"syntax": "from ... import ..."}


@pytest.mark.asyncio
async def test_invalidate_relationship():
    store = Neo4jGraphStore(uri="bolt://localhost:7687", user="neo4j", password="password")
    mock_driver = MagicMock()
    mock_session = AsyncMock()
    mock_result = AsyncMock()
    mock_result.single.return_value = {"updated_count": 1}
    mock_session.run.return_value = mock_result
    mock_driver.session.return_value.__aenter__.return_value = mock_session
    store._driver = mock_driver

    inval_time = datetime(2026, 9, 14, 12, 0, 0, tzinfo=timezone.utc)
    updated = await store.invalidate_relationship(
        source_id="src/auth/jwt.py",
        target_id="src/core/security.py",
        rel_type="IMPORTS",
        invalidated_at=inval_time,
    )

    assert updated == 1
    call_args = mock_session.run.call_args
    cypher = call_args.args[0]
    kwargs = call_args.kwargs
    assert "MATCH (from {id: $source_id})-[r:IMPORTS]->(to {id: $target_id})" in cypher
    assert "WHERE r.valid_to IS NULL" in cypher
    assert kwargs["invalid_time"] == inval_time.isoformat()


@pytest.mark.asyncio
async def test_vector_search():
    store = Neo4jGraphStore(uri="bolt://localhost:7687", user="neo4j", password="password", embedding_dim=1536)
    mock_driver = MagicMock()
    mock_session = AsyncMock()
    entity_result = AsyncMock()
    entity_result.data.return_value = [
        {"id": "src/auth/jwt.py", "name": "jwt.py", "labels": ["CodeEntity"], "score": 0.92}
    ]
    decision_result = AsyncMock()
    decision_result.data.return_value = []
    mock_session.run.side_effect = [entity_result, decision_result]
    mock_driver.session.return_value.__aenter__.return_value = mock_session
    store._driver = mock_driver

    query_embedding = [0.1] * 1536
    results = await store.vector_search(query_embedding, top_k=5)

    assert len(results) == 1
    assert results[0]["id"] == "src/auth/jwt.py"
    assert mock_session.run.call_count == 2
    calls = mock_session.run.call_args_list
    assert calls[0].kwargs["index_name"] == "entity_embeddings"
    assert calls[1].kwargs["index_name"] == "decision_embeddings"
    for call in calls:
        assert "CALL db.index.vector.queryNodes($index_name, $top_k, $embedding)" in call.args[0]
        assert call.kwargs["top_k"] == 5
        assert call.kwargs["embedding"] == query_embedding


@pytest.mark.asyncio
async def test_traverse_dependencies():
    store = Neo4jGraphStore(uri="bolt://localhost:7687", user="neo4j", password="password")
    mock_driver = MagicMock()
    mock_session = AsyncMock()
    mock_result = AsyncMock()
    mock_result.data.return_value = [
        {
            "id": "src/core/security.py",
            "name": "security.py",
            "labels": ["CodeEntity"],
            "depth": 1,
            "rel_type": "DEPENDS_ON",
            "confidence": 0.9,
            "valid_from": "2026-09-14T11:00:00+00:00",
            "valid_to": None,
            "edges": [
                {
                    "source_id": "src/auth/jwt.py",
                    "target_id": "src/core/security.py",
                    "rel_type": "DEPENDS_ON",
                    "valid_from": "2026-09-14T11:00:00+00:00",
                    "valid_to": None,
                    "confidence": 0.9,
                    "call_pattern": "verify_signature()",
                }
            ],
        }
    ]
    mock_session.run.return_value = mock_result
    mock_driver.session.return_value.__aenter__.return_value = mock_session
    store._driver = mock_driver

    now = datetime(2026, 9, 14, 12, 0, 0, tzinfo=timezone.utc)
    results = await store.traverse_dependencies(
        entity_id="src/auth/jwt.py",
        temporal_point=now,
        max_depth=2,
        limit=12,
    )

    assert len(results) == 1
    assert results[0]["name"] == "security.py"
    assert results[0]["edge_context"] == (
        "src/auth/jwt.py -[DEPENDS_ON]-> src/core/security.py [verify_signature()]"
    )
    assert results[0]["edges"][0]["rel_type"] == "DEPENDS_ON"
    call_args = mock_session.run.call_args
    cypher = call_args.args[0]
    kwargs = call_args.kwargs
    assert "r:DEPENDS_ON|USES_PROTOCOL*1..2" in cypher
    assert "neighbor.id <> $entity_id" in cypher
    assert "datetime(rel.valid_from) <= datetime($t_check)" in cypher
    assert "datetime(rel.valid_to) > datetime($t_check)" in cypher
    assert "datetime(neighbor.valid_to) > datetime($t_check)" in cypher
    assert "ORDER BY hit.depth ASC," in cypher
    assert "hit.confidence DESC," in cypher
    assert "datetime(hit.valid_from) DESC," in cypher
    assert "hit.id ASC," in cypher
    assert "LIMIT $limit" in cypher
    assert kwargs["entity_id"] == "src/auth/jwt.py"
    assert kwargs["t_check"] == now.isoformat()
    assert kwargs["limit"] == 12


@pytest.mark.asyncio
async def test_traverse_dependencies_validation_and_timezone_normalization():
    store = Neo4jGraphStore(uri="bolt://localhost:7687", user="neo4j", password="password")
    mock_driver = MagicMock()
    mock_session = AsyncMock()
    mock_result = AsyncMock()
    mock_result.data.return_value = []
    mock_session.run.return_value = mock_result
    mock_driver.session.return_value.__aenter__.return_value = mock_session
    store._driver = mock_driver

    with pytest.raises(ValueError, match="entity_id"):
        await store.traverse_dependencies("   ")

    with pytest.raises(ValueError, match="max_depth"):
        await store.traverse_dependencies("src/a.py", max_depth=3)

    with pytest.raises(ValueError, match="max_depth"):
        await store.traverse_dependencies("src/a.py", max_depth=0)

    with pytest.raises(ValueError, match="limit"):
        await store.traverse_dependencies("src/a.py", limit=0)

    with pytest.raises(ValueError, match="timezone"):
        await store.traverse_dependencies("src/a.py", temporal_point=datetime(2026, 9, 14, 12, 0))

    mock_session.run.assert_not_awaited()

    ist_time = datetime(2026, 9, 14, 17, 30, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    expected_utc = datetime(2026, 9, 14, 12, 0, 0, tzinfo=timezone.utc)
    await store.traverse_dependencies("src/a.py", temporal_point=ist_time)
    assert mock_session.run.call_args.kwargs["t_check"] == expected_utc.isoformat()
    assert mock_session.run.call_args.kwargs["limit"] == 15


@pytest.mark.asyncio
async def test_inspect_graph_preserves_legacy_traversal():
    store = Neo4jGraphStore(uri="bolt://localhost:7687", user="neo4j", password="password")
    mock_driver = MagicMock()
    mock_session = AsyncMock()
    mock_result = AsyncMock()
    mock_result.data.return_value = [
        {"id": "src/core/security.py", "name": "security.py", "labels": ["CodeEntity"], "depth": 1}
    ]
    mock_session.run.return_value = mock_result
    mock_driver.session.return_value.__aenter__.return_value = mock_session
    store._driver = mock_driver

    now = datetime(2026, 9, 14, 12, 0, 0, tzinfo=timezone.utc)
    results = await store.inspect_graph(
        entity_id="src/auth/jwt.py",
        temporal_point=now,
        max_depth=3,
    )

    assert len(results) == 1
    assert results[0]["name"] == "security.py"
    call_args = mock_session.run.call_args
    cypher = call_args.args[0]
    kwargs = call_args.kwargs
    assert "r*1..3" in cypher
    assert "LIMIT 25" in cypher
    assert kwargs["entity_id"] == "src/auth/jwt.py"
    assert kwargs["t_check"] == now.isoformat()


@pytest.mark.asyncio
async def test_unconnected_driver_raises():
    store = Neo4jGraphStore(uri="bolt://localhost:7687", user="neo4j", password="password")
    with pytest.raises(AssertionError):
        await store.initialize_schema()


class _FakeResult:
    def __init__(self, record=None, records=None):
        self._record = record
        self._records = records if records is not None else ([record] if record is not None else [])

    async def single(self):
        return self._record

    async def data(self):
        return list(self._records)


def _parse_utc(value: str) -> datetime:
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class _FakeGraphTx:
    """In-memory transactional simulator for reconciliation Cypher queries."""

    def __init__(self, state: dict, dep_lock: asyncio.Lock, on_lock_acquired=None, on_edges_read=None):
        self.state = state
        self.state.setdefault("receipts", {})
        self.state.setdefault("lock_version", 0)
        self._dep_lock = dep_lock
        self._holds_dep_lock = False
        self._on_lock_acquired = on_lock_acquired
        self._on_edges_read = on_edges_read
        self.queries: list[tuple[str, dict]] = []

    def release_locks(self):
        if self._holds_dep_lock:
            self._holds_dep_lock = False
            self._dep_lock.release()

    async def run(self, cypher: str, **params):
        self.queries.append((cypher, deepcopy(params)))
        nodes = self.state["nodes"]
        rels = self.state["rels"]
        receipts = self.state["receipts"]

        if "MERGE (lock:DependencyLock" in cypher:
            if not self._holds_dep_lock:
                await self._dep_lock.acquire()
                self._holds_dep_lock = True
                # Re-point to current state in case another tx mutated while we waited.
                receipts = self.state["receipts"]
                if self._on_lock_acquired is not None:
                    await self._on_lock_acquired()
            self.state["lock_version"] = self.state.get("lock_version", 0) + 1
            return _FakeResult({"version": self.state["lock_version"]})

        if "MATCH (rc:EpisodeReceipt)" in cypher:
            event_ids = set(params["event_ids"])
            matched = [
                {"event_id": eid}
                for eid in receipts
                if eid in event_ids
            ]
            return _FakeResult(records=matched)

        if "CREATE (rc:EpisodeReceipt" in cypher:
            eid = str(params["event_id"])
            if eid in receipts:
                raise RuntimeError(f"ConstraintValidationFailed: duplicate receipt {eid}")
            receipts[eid] = params["applied_at"]
            return _FakeResult({"event_id": eid})

        if "MERGE (n:" in cypher:
            label = cypher.split("MERGE (n:", 1)[1].split(" ", 1)[0]
            node_id = params["id"]
            if node_id not in nodes:
                nodes[node_id] = {
                    "labels": {label},
                    "props": {
                        "id": node_id,
                        "valid_from": params["event_time"],
                        "valid_to": None,
                    },
                }
            else:
                nodes[node_id]["labels"].add(label)
            node = nodes[node_id]
            node["props"]["name"] = params["name"]
            node["props"]["recorded_at"] = params["recorded_at"]
            if "embedding" in params and params["embedding"] is not None:
                node["props"]["embedding"] = list(params["embedding"])
            node["props"].update(params.get("properties", {}))
            if "SET n:" in cypher:
                extra = cypher.split("SET n:", 1)[1].split()[0]
                for lbl in extra.split(":"):
                    node["labels"].add(lbl)
            return _FakeResult({"id": node_id})

        if "MATCH (n" in cypher and "RETURN n.id AS node_id" in cypher:
            node_id = params["id"]
            if node_id not in nodes:
                return _FakeResult(None)
            node = nodes[node_id]
            if "name" in params:
                node["props"]["name"] = params["name"]
            node["props"]["recorded_at"] = params["recorded_at"]
            if "embedding" in params and params["embedding"] is not None:
                node["props"]["embedding"] = list(params["embedding"])
            node["props"].update(params.get("properties", {}))
            return _FakeResult({"node_id": node_id})

        if "RETURN 1 AS ok" in cypher:
            if params["source_id"] in nodes and params["target_id"] in nodes:
                return _FakeResult({"ok": 1})
            return _FakeResult(None)

        if "MATCH (u)-[r:DEPENDS_ON]->(v)" in cypher:
            valid_from_dt = _parse_utc(params["valid_from"])
            matched = [
                {
                    "source_id": rel["source_id"],
                    "target_id": rel["target_id"],
                    "valid_from": rel["valid_from"],
                    "valid_to": rel["valid_to"],
                }
                for rel in rels
                if rel["rel_type"] == "DEPENDS_ON"
                and rel.get("valid_from") is not None
                and (rel["valid_to"] is None or _parse_utc(rel["valid_to"]) > valid_from_dt)
            ]
            if self._on_edges_read is not None:
                await self._on_edges_read()
            return _FakeResult(records=matched)

        if "CREATE (from)-[r:" in cypher:
            rel_type = cypher.split("CREATE (from)-[r:", 1)[1].split(" ", 1)[0]
            src = params["source_id"]
            dst = params["target_id"]
            if src not in nodes or dst not in nodes:
                return _FakeResult({"created_count": 0})
            rel = {
                "source_id": src,
                "target_id": dst,
                "rel_type": rel_type,
                "valid_from": params["valid_from"],
                "valid_to": params["valid_to"],
                "recorded_at": params["recorded_at"],
                "confidence": params["confidence"],
                **params.get("properties", {}),
            }
            rels.append(rel)
            return _FakeResult({"created_count": 1})

        if "SET r.confidence = $confidence" in cypher:
            rel_type = cypher.split("-[r:", 1)[1].split("]->", 1)[0]
            event_dt = _parse_utc(params["event_time"])
            candidates = [
                rel
                for rel in rels
                if rel["source_id"] == params["source_id"]
                and rel["target_id"] == params["target_id"]
                and rel["rel_type"] == rel_type
                and _parse_utc(rel["valid_from"]) <= event_dt
                and (rel["valid_to"] is None or _parse_utc(rel["valid_to"]) > event_dt)
            ]
            if not candidates:
                return _FakeResult({"updated_count": 0})
            candidates.sort(
                key=lambda r: (
                    _parse_utc(r["valid_from"]),
                    _parse_utc(r.get("recorded_at") or r["valid_from"]),
                ),
                reverse=True,
            )
            chosen = candidates[0]
            chosen["confidence"] = params["confidence"]
            chosen["recorded_at"] = params["recorded_at"]
            for k, v in params.get("properties", {}).items():
                chosen[k] = v
            return _FakeResult({"updated_count": 1})

        if "SET r.valid_to = $invalid_time" in cypher:
            rel_type = cypher.split("-[r:", 1)[1].split("]->", 1)[0]
            invalid_dt = _parse_utc(params["invalid_time"])
            candidates = [
                rel
                for rel in rels
                if rel["source_id"] == params["source_id"]
                and rel["target_id"] == params["target_id"]
                and rel["rel_type"] == rel_type
                and _parse_utc(rel["valid_from"]) <= invalid_dt
                and (rel["valid_to"] is None or _parse_utc(rel["valid_to"]) > invalid_dt)
            ]
            if not candidates:
                return _FakeResult({"updated_count": 0})
            candidates.sort(
                key=lambda r: (
                    _parse_utc(r["valid_from"]),
                    _parse_utc(r.get("recorded_at") or r["valid_from"]),
                ),
                reverse=True,
            )
            chosen = candidates[0]
            chosen["valid_to"] = params["invalid_time"]
            chosen["recorded_at"] = params["recorded_at"]
            return _FakeResult({"updated_count": 1})

        raise AssertionError(f"Unexpected Cypher in fake tx: {cypher}")


class _FakeTransactionalSession:
    def __init__(self, state: dict, dep_lock: asyncio.Lock, on_lock_acquired=None, on_edges_read=None):
        self.state = state
        self.dep_lock = dep_lock
        self.on_lock_acquired = on_lock_acquired
        self.on_edges_read = on_edges_read
        self.tx_count = 0
        self.read_tx_count = 0
        self.last_queries: list[tuple[str, dict]] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def execute_read(self, work_fn):
        self.read_tx_count += 1
        tx = _FakeGraphTx(self.state, self.dep_lock)
        result = await work_fn(tx)
        self.last_queries = list(tx.queries)
        return result

    async def execute_write(self, work_fn):
        self.tx_count += 1
        # Use a working copy so concurrent transactions don't corrupt each other before commit
        # (re-synchronized inside _FakeGraphTx when DependencyLock is acquired).
        working_state = deepcopy(self.state)
        tx = _FakeGraphTx(
            working_state,
            self.dep_lock,
            on_lock_acquired=self.on_lock_acquired,
            on_edges_read=self.on_edges_read,
        )
        # Re-sync working copy right after acquiring DependencyLock so serialized txs read latest committed state.
        orig_run = tx.run

        async def _sync_run(cypher: str, **params):
            if "MERGE (lock:DependencyLock" in cypher and not tx._holds_dep_lock:
                await tx._dep_lock.acquire()
                tx._holds_dep_lock = True
                working_state.clear()
                working_state.update(deepcopy(self.state))
                if tx._on_lock_acquired is not None:
                    await tx._on_lock_acquired()
                working_state["lock_version"] = working_state.get("lock_version", 0) + 1
                tx.queries.append((cypher, deepcopy(params)))
                return _FakeResult({"version": working_state["lock_version"]})
            return await orig_run(cypher, **params)

        tx.run = _sync_run
        try:
            result = await work_fn(tx)
            # Commit working state into shared committed state.
            self.state.clear()
            self.state.update(deepcopy(working_state))
            self.last_queries = list(tx.queries)
            return result
        finally:
            tx.release_locks()


def _make_fake_neo4j_store(
    initial_state: dict | None = None,
    dep_lock: asyncio.Lock | None = None,
    on_lock_acquired=None,
    on_edges_read=None,
):
    state = initial_state if initial_state is not None else {"nodes": {}, "rels": [], "receipts": {}}
    state.setdefault("receipts", {})
    lock = dep_lock if dep_lock is not None else asyncio.Lock()
    session = _FakeTransactionalSession(
        state,
        lock,
        on_lock_acquired=on_lock_acquired,
        on_edges_read=on_edges_read,
    )
    driver = MagicMock()
    driver.session.return_value = session
    store = Neo4jGraphStore(uri="bolt://localhost:7687", user="neo4j", password="password")
    store._driver = driver
    return store, state, session


def _make_event(event_id: str, valid_time: datetime) -> EpisodicEvent:
    return EpisodicEvent(
        event_id=UUID(event_id),
        session_id="sess_1",
        turn_index=1,
        valid_time=valid_time,
        event_type=EventType.FILE_EDIT,
        payload={},
        outcome_status=OutcomeStatus.SUCCESS,
    )


@pytest.mark.asyncio
async def test_reconciliation_uses_event_time():
    store, state, session = _make_fake_neo4j_store()
    t12 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    t1230 = datetime(2026, 12, 30, 12, 30, tzinfo=timezone.utc)
    t13 = datetime(2026, 12, 30, 13, 0, tzinfo=timezone.utc)

    ep1 = _make_event("00000000-0000-0000-0000-000000000001", t12)
    ep2 = _make_event("00000000-0000-0000-0000-000000000002", t1230)
    ep3 = _make_event("00000000-0000-0000-0000-000000000003", t13)

    results = [
        EpisodeReconciliation(
            event_id=ep1.event_id,
            instructions=[
                ReconciliationInstruction(
                    action=ReconciliationAction.ADD,
                    target_type="NODE",
                    node_data=GraphNode(
                        id="src/a.py",
                        name="a.py",
                        labels=["CodeEntity"],
                        properties={"owner": "core", "role": "api"},
                    ),
                    reasoning="Add node A",
                ),
                ReconciliationInstruction(
                    action=ReconciliationAction.ADD,
                    target_type="NODE",
                    node_data=GraphNode(
                        id="src/b.py",
                        name="b.py",
                        labels=["CodeEntity"],
                        properties={"role": "auth"},
                    ),
                    reasoning="Add node B",
                ),
                ReconciliationInstruction(
                    action=ReconciliationAction.ADD,
                    target_type="RELATIONSHIP",
                    relationship_data=GraphRelationship(
                        source_id="src/a.py",
                        target_id="src/b.py",
                        rel_type="DEPENDS_ON",
                        # Deliberately pass a bogus valid_from to confirm episode valid_time wins
                        valid_from=datetime(2020, 1, 1, tzinfo=timezone.utc),
                        confidence=0.6,
                    ),
                    reasoning="A depends on B",
                ),
            ],
        ),
        EpisodeReconciliation(
            event_id=ep2.event_id,
            instructions=[
                ReconciliationInstruction(
                    action=ReconciliationAction.UPDATE,
                    target_type="NODE",
                    node_data=GraphNode(
                        id="src/a.py",
                        name="",
                        labels=["CodeEntity"],
                        properties={"owner": "platform"},
                    ),
                    reasoning="Update owner without erasing role or name",
                ),
                ReconciliationInstruction(
                    action=ReconciliationAction.UPDATE,
                    target_type="RELATIONSHIP",
                    relationship_data=GraphRelationship(
                        source_id="src/a.py",
                        target_id="src/b.py",
                        rel_type="DEPENDS_ON",
                        confidence=0.95,
                    ),
                    reasoning="Raise dependency confidence",
                ),
                ReconciliationInstruction(
                    action=ReconciliationAction.NOOP,
                    target_type="NODE",
                    reasoning="No-op observation",
                ),
            ],
        ),
        EpisodeReconciliation(
            event_id=ep3.event_id,
            instructions=[
                ReconciliationInstruction(
                    action=ReconciliationAction.DELETE,
                    target_type="RELATIONSHIP",
                    source_id="src/a.py",
                    target_id="src/b.py",
                    rel_type="DEPENDS_ON",
                    reasoning="Removed dependency",
                ),
            ],
        ),
    ]

    counts = await store.apply_episode_reconciliations([ep1, ep2, ep3], results)
    assert session.tx_count == 1
    assert counts == {"added": 3, "updated": 2, "invalidated": 1, "noop": 1}

    # Edge preserved with exact half-open interval [12:00, 13:00) and updated confidence
    assert len(state["rels"]) == 1
    rel = state["rels"][0]
    assert rel["valid_from"] == t12.isoformat()
    assert rel["valid_to"] == t13.isoformat()
    assert rel["confidence"] == 0.95

    # Node update preserved existing properties and name
    node_a = state["nodes"]["src/a.py"]["props"]
    assert node_a["owner"] == "platform"
    assert node_a["role"] == "api"
    assert node_a["name"] == "a.py"


@pytest.mark.asyncio
async def test_reconciliation_rejects_cycle_atomically():
    store, state, session = _make_fake_neo4j_store()
    t12 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    ep = _make_event("00000000-0000-0000-0000-000000000010", t12)

    results = [
        EpisodeReconciliation(
            event_id=ep.event_id,
            instructions=[
                ReconciliationInstruction(
                    action=ReconciliationAction.ADD,
                    target_type="NODE",
                    node_data=GraphNode(id="A", name="A", labels=["CodeEntity"]),
                    reasoning="Add A",
                ),
                ReconciliationInstruction(
                    action=ReconciliationAction.ADD,
                    target_type="NODE",
                    node_data=GraphNode(id="B", name="B", labels=["CodeEntity"]),
                    reasoning="Add B",
                ),
                ReconciliationInstruction(
                    action=ReconciliationAction.ADD,
                    target_type="RELATIONSHIP",
                    relationship_data=GraphRelationship(
                        source_id="A", target_id="B", rel_type="DEPENDS_ON"
                    ),
                    reasoning="A -> B",
                ),
                ReconciliationInstruction(
                    action=ReconciliationAction.ADD,
                    target_type="RELATIONSHIP",
                    relationship_data=GraphRelationship(
                        source_id="B", target_id="A", rel_type="DEPENDS_ON"
                    ),
                    reasoning="B -> A cycle",
                ),
            ],
        )
    ]

    with pytest.raises(DependencyCycleError):
        await store.apply_episode_reconciliations([ep], results)

    assert session.tx_count == 1
    assert state["nodes"] == {}
    assert state["rels"] == []


@pytest.mark.asyncio
async def test_reconciliation_allows_non_overlapping_reversed_dependency():
    t10 = datetime(2026, 12, 30, 10, 0, tzinfo=timezone.utc)
    t12 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    initial_state = {
        "nodes": {
            "A": {"labels": {"CodeEntity"}, "props": {"id": "A", "name": "A"}},
            "B": {"labels": {"CodeEntity"}, "props": {"id": "B", "name": "B"}},
        },
        "rels": [
            {
                "source_id": "A",
                "target_id": "B",
                "rel_type": "DEPENDS_ON",
                "valid_from": t10.isoformat(),
                "valid_to": None,
                "recorded_at": t10.isoformat(),
                "confidence": 1.0,
            }
        ],
    }
    store, state, _ = _make_fake_neo4j_store(initial_state)
    ep = _make_event("00000000-0000-0000-0000-000000000011", t12)

    results = [
        EpisodeReconciliation(
            event_id=ep.event_id,
            instructions=[
                ReconciliationInstruction(
                    action=ReconciliationAction.DELETE,
                    target_type="RELATIONSHIP",
                    source_id="A",
                    target_id="B",
                    rel_type="DEPENDS_ON",
                    reasoning="End old A -> B at 12:00",
                ),
                ReconciliationInstruction(
                    action=ReconciliationAction.ADD,
                    target_type="RELATIONSHIP",
                    relationship_data=GraphRelationship(
                        source_id="B", target_id="A", rel_type="DEPENDS_ON"
                    ),
                    reasoning="Start B -> A at 12:00",
                ),
            ],
        )
    ]

    counts = await store.apply_episode_reconciliations([ep], results)
    assert counts == {"added": 1, "updated": 0, "invalidated": 1, "noop": 0}
    assert state["rels"][0]["valid_to"] == t12.isoformat()
    assert state["rels"][1]["valid_from"] == t12.isoformat()
    assert state["rels"][1]["valid_to"] is None


@pytest.mark.asyncio
async def test_reconciliation_missing_endpoint_aborts_atomically():
    store, state, session = _make_fake_neo4j_store()
    t12 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    ep = _make_event("00000000-0000-0000-0000-000000000012", t12)

    results = [
        EpisodeReconciliation(
            event_id=ep.event_id,
            instructions=[
                ReconciliationInstruction(
                    action=ReconciliationAction.ADD,
                    target_type="NODE",
                    node_data=GraphNode(id="A", name="A", labels=["CodeEntity"]),
                    reasoning="Add A",
                ),
                ReconciliationInstruction(
                    action=ReconciliationAction.ADD,
                    target_type="RELATIONSHIP",
                    relationship_data=GraphRelationship(
                        source_id="A", target_id="MISSING", rel_type="DEPENDS_ON"
                    ),
                    reasoning="Dangling edge",
                ),
            ],
        )
    ]

    with pytest.raises(MissingGraphEndpointError):
        await store.apply_episode_reconciliations([ep], results)

    assert session.tx_count == 1
    assert state["nodes"] == {}
    assert state["rels"] == []


@pytest.mark.asyncio
async def test_reconciliation_noop_and_decision_id_derivation():
    store, state, session = _make_fake_neo4j_store()
    t12 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    ep = _make_event("00000000-0000-0000-0000-000000000013", t12)

    results = [
        EpisodeReconciliation(
            event_id=ep.event_id,
            instructions=[
                ReconciliationInstruction(
                    action=ReconciliationAction.NOOP,
                    target_type="NODE",
                    reasoning="Skip transient event",
                ),
                ReconciliationInstruction(
                    action=ReconciliationAction.ADD,
                    target_type="NODE",
                    node_data=GraphNode(
                        id="",
                        name="Adopt bi-temporal intervals",
                        labels=["ArchitecturalDecision"],
                        properties={"status": "accepted"},
                    ),
                    reasoning="Record architectural decision",
                ),
            ],
        )
    ]

    counts = await store.apply_episode_reconciliations([ep], results)
    assert session.tx_count == 1
    assert counts == {"added": 1, "updated": 0, "invalidated": 0, "noop": 1}
    expected_id = derive_decision_id(ep.event_id, 1)
    assert expected_id in state["nodes"]
    assert state["nodes"][expected_id]["props"]["valid_from"] == t12.isoformat()


@pytest.mark.asyncio
async def test_reconciliation_rejects_unknown_episode_before_transaction():
    store, _, session = _make_fake_neo4j_store()
    ep = _make_event("00000000-0000-0000-0000-000000000014", datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc))
    unknown_id = UUID("99999999-9999-9999-9999-999999999999")

    with pytest.raises(ValueError):
        await store.apply_episode_reconciliations(
            [ep],
            [
                EpisodeReconciliation(
                    event_id=unknown_id,
                    instructions=[
                        ReconciliationInstruction(
                            action=ReconciliationAction.NOOP,
                            target_type="NODE",
                            reasoning="wrong episode",
                        )
                    ],
                )
            ],
        )

    assert session.tx_count == 0


@pytest.mark.asyncio
async def test_receipts_committed_with_graph_effects_and_noop_replay():
    store, state, session = _make_fake_neo4j_store()
    t12 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    ep_add = _make_event("00000000-0000-0000-0000-000000000020", t12)
    ep_noop = _make_event("00000000-0000-0000-0000-000000000021", t12)
    ep_empty = _make_event("00000000-0000-0000-0000-000000000022", t12)

    assert await store.applied_episode_ids([]) == set()
    assert await store.applied_episode_ids([ep_add.event_id, ep_noop.event_id]) == set()

    results = [
        EpisodeReconciliation(
            event_id=ep_add.event_id,
            instructions=[
                ReconciliationInstruction(
                    action=ReconciliationAction.ADD,
                    target_type="NODE",
                    node_data=GraphNode(id="A", name="A", labels=["CodeEntity"]),
                    reasoning="Add A",
                ),
                ReconciliationInstruction(
                    action=ReconciliationAction.ADD,
                    target_type="NODE",
                    node_data=GraphNode(id="B", name="B", labels=["CodeEntity"]),
                    reasoning="Add B",
                ),
                ReconciliationInstruction(
                    action=ReconciliationAction.ADD,
                    target_type="RELATIONSHIP",
                    relationship_data=GraphRelationship(
                        source_id="A", target_id="B", rel_type="DEPENDS_ON"
                    ),
                    reasoning="A -> B",
                ),
            ],
        ),
        EpisodeReconciliation(
            event_id=ep_noop.event_id,
            instructions=[
                ReconciliationInstruction(
                    action=ReconciliationAction.NOOP,
                    target_type="NODE",
                    reasoning="Transient activity",
                )
            ],
        ),
        EpisodeReconciliation(event_id=ep_empty.event_id, instructions=[]),
    ]

    first_counts = await store.apply_episode_reconciliations([ep_add, ep_noop, ep_empty], results)
    assert first_counts == {"added": 3, "updated": 0, "invalidated": 0, "noop": 1}
    assert session.tx_count == 1
    assert await store.applied_episode_ids([ep_add.event_id, ep_noop.event_id, ep_empty.event_id]) == {
        ep_add.event_id,
        ep_noop.event_id,
        ep_empty.event_id,
    }
    assert len(state["rels"]) == 1
    assert len(state["receipts"]) == 3

    # Replay of the exact same batch inside Neo4j skips already-applied episodes
    replay_counts = await store.apply_episode_reconciliations([ep_add, ep_noop, ep_empty], results)
    assert replay_counts == {"added": 0, "updated": 0, "invalidated": 0, "noop": 0}
    assert len(state["rels"]) == 1
    assert len(state["receipts"]) == 3


@pytest.mark.asyncio
async def test_cycle_rollback_does_not_commit_receipts():
    store, state, _ = _make_fake_neo4j_store()
    t12 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    ep = _make_event("00000000-0000-0000-0000-000000000025", t12)

    with pytest.raises(DependencyCycleError):
        await store.apply_episode_reconciliations(
            [ep],
            [
                EpisodeReconciliation(
                    event_id=ep.event_id,
                    instructions=[
                        ReconciliationInstruction(
                            action=ReconciliationAction.ADD,
                            target_type="NODE",
                            node_data=GraphNode(id="A", name="A", labels=["CodeEntity"]),
                            reasoning="A",
                        ),
                        ReconciliationInstruction(
                            action=ReconciliationAction.ADD,
                            target_type="NODE",
                            node_data=GraphNode(id="B", name="B", labels=["CodeEntity"]),
                            reasoning="B",
                        ),
                        ReconciliationInstruction(
                            action=ReconciliationAction.ADD,
                            target_type="RELATIONSHIP",
                            relationship_data=GraphRelationship(
                                source_id="A", target_id="B", rel_type="DEPENDS_ON"
                            ),
                            reasoning="A -> B",
                        ),
                        ReconciliationInstruction(
                            action=ReconciliationAction.ADD,
                            target_type="RELATIONSHIP",
                            relationship_data=GraphRelationship(
                                source_id="B", target_id="A", rel_type="DEPENDS_ON"
                            ),
                            reasoning="B -> A",
                        ),
                    ],
                )
            ],
        )

    assert state["nodes"] == {}
    assert state["rels"] == []
    assert state["receipts"] == {}


@pytest.mark.asyncio
async def test_relationship_update_and_delete_select_containing_interval():
    t10 = datetime(2026, 12, 30, 10, 0, tzinfo=timezone.utc)
    t11 = datetime(2026, 12, 30, 11, 0, tzinfo=timezone.utc)
    t12 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    t13 = datetime(2026, 12, 30, 13, 0, tzinfo=timezone.utc)
    t14 = datetime(2026, 12, 30, 14, 0, tzinfo=timezone.utc)

    initial_state = {
        "nodes": {
            "A": {"labels": {"CodeEntity"}, "props": {"id": "A", "name": "A"}},
            "B": {"labels": {"CodeEntity"}, "props": {"id": "B", "name": "B"}},
        },
        "rels": [
            # Historical closed edge [10:00, 12:00)
            {
                "source_id": "A",
                "target_id": "B",
                "rel_type": "DEPENDS_ON",
                "valid_from": t10.isoformat(),
                "valid_to": t12.isoformat(),
                "recorded_at": t10.isoformat(),
                "confidence": 0.4,
            },
            # Future open edge [14:00, NULL)
            {
                "source_id": "A",
                "target_id": "B",
                "rel_type": "DEPENDS_ON",
                "valid_from": t14.isoformat(),
                "valid_to": None,
                "recorded_at": t14.isoformat(),
                "confidence": 0.5,
            },
        ],
        "receipts": {},
    }
    store, state, _ = _make_fake_neo4j_store(initial_state)

    # Event at 11:00 updates historical [10:00, 12:00), leaving future [14:00, NULL) untouched.
    ep_update = _make_event("00000000-0000-0000-0000-000000000030", t11)
    counts = await store.apply_episode_reconciliations(
        [ep_update],
        [
            EpisodeReconciliation(
                event_id=ep_update.event_id,
                instructions=[
                    ReconciliationInstruction(
                        action=ReconciliationAction.UPDATE,
                        target_type="RELATIONSHIP",
                        relationship_data=GraphRelationship(
                            source_id="A",
                            target_id="B",
                            rel_type="DEPENDS_ON",
                            confidence=0.9,
                        ),
                        reasoning="Refine confidence during [10, 12)",
                    )
                ],
            )
        ],
    )
    assert counts["updated"] == 1
    assert state["rels"][0]["confidence"] == 0.9
    assert state["rels"][1]["confidence"] == 0.5

    # Event at 12:00 (exact upper bound of [10, 12), before future [14, NULL)) must NOT match either edge.
    ep_update_boundary = _make_event("00000000-0000-0000-0000-000000000031", t12)
    with pytest.raises(MissingGraphEndpointError):
        await store.apply_episode_reconciliations(
            [ep_update_boundary],
            [
                EpisodeReconciliation(
                    event_id=ep_update_boundary.event_id,
                    instructions=[
                        ReconciliationInstruction(
                            action=ReconciliationAction.UPDATE,
                            target_type="RELATIONSHIP",
                            relationship_data=GraphRelationship(
                                source_id="A",
                                target_id="B",
                                rel_type="DEPENDS_ON",
                                confidence=0.1,
                            ),
                            reasoning="No active interval at 12:00",
                        )
                    ],
                )
            ],
        )
    assert state["rels"][0]["confidence"] == 0.9
    assert state["rels"][1]["confidence"] == 0.5

    # DELETE at 13:00 must NOT close future [14:00, NULL) or re-close [10:00, 12:00).
    ep_del_noop = _make_event("00000000-0000-0000-0000-000000000032", t13)
    del_counts = await store.apply_episode_reconciliations(
        [ep_del_noop],
        [
            EpisodeReconciliation(
                event_id=ep_del_noop.event_id,
                instructions=[
                    ReconciliationInstruction(
                        action=ReconciliationAction.DELETE,
                        target_type="RELATIONSHIP",
                        source_id="A",
                        target_id="B",
                        rel_type="DEPENDS_ON",
                        reasoning="Nothing active at 13:00",
                    )
                ],
            )
        ],
    )
    assert del_counts["invalidated"] == 0
    assert state["rels"][0]["valid_to"] == t12.isoformat()
    assert state["rels"][1]["valid_to"] is None

    # DELETE at 11:00 shortens [10:00, 12:00) to [10:00, 11:00), leaving [14:00, NULL) untouched.
    ep_del_hist = _make_event("00000000-0000-0000-0000-000000000033", t11)
    del_hist_counts = await store.apply_episode_reconciliations(
        [ep_del_hist],
        [
            EpisodeReconciliation(
                event_id=ep_del_hist.event_id,
                instructions=[
                    ReconciliationInstruction(
                        action=ReconciliationAction.DELETE,
                        target_type="RELATIONSHIP",
                        source_id="A",
                        target_id="B",
                        rel_type="DEPENDS_ON",
                        reasoning="Shorten historical edge at 11:00",
                    )
                ],
            )
        ],
    )
    assert del_hist_counts["invalidated"] == 1
    assert state["rels"][0]["valid_to"] == t11.isoformat()
    assert state["rels"][1]["valid_to"] is None


@pytest.mark.asyncio
async def test_relationship_same_time_deletion_creates_inactive_empty_interval():
    t12 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    store, state, _ = _make_fake_neo4j_store()
    ep1 = _make_event("00000000-0000-0000-0000-000000000040", t12)

    counts = await store.apply_episode_reconciliations(
        [ep1],
        [
            EpisodeReconciliation(
                event_id=ep1.event_id,
                instructions=[
                    ReconciliationInstruction(
                        action=ReconciliationAction.ADD,
                        target_type="NODE",
                        node_data=GraphNode(id="A", name="A", labels=["CodeEntity"]),
                        reasoning="Add A",
                    ),
                    ReconciliationInstruction(
                        action=ReconciliationAction.ADD,
                        target_type="NODE",
                        node_data=GraphNode(id="B", name="B", labels=["CodeEntity"]),
                        reasoning="Add B",
                    ),
                    ReconciliationInstruction(
                        action=ReconciliationAction.ADD,
                        target_type="RELATIONSHIP",
                        relationship_data=GraphRelationship(
                            source_id="A", target_id="B", rel_type="DEPENDS_ON"
                        ),
                        reasoning="Add A -> B at 12:00",
                    ),
                    ReconciliationInstruction(
                        action=ReconciliationAction.DELETE,
                        target_type="RELATIONSHIP",
                        source_id="A",
                        target_id="B",
                        rel_type="DEPENDS_ON",
                        reasoning="Immediately retract A -> B at 12:00",
                    ),
                    # Adding reverse B -> A at 12:00 must succeed because [12:00, 12:00) is empty.
                    ReconciliationInstruction(
                        action=ReconciliationAction.ADD,
                        target_type="RELATIONSHIP",
                        relationship_data=GraphRelationship(
                            source_id="B", target_id="A", rel_type="DEPENDS_ON"
                        ),
                        reasoning="Add B -> A at 12:00",
                    ),
                ],
            )
        ],
    )
    assert counts == {"added": 4, "updated": 0, "invalidated": 1, "noop": 0}
    assert state["rels"][0]["valid_from"] == t12.isoformat()
    assert state["rels"][0]["valid_to"] == t12.isoformat()

    # Second DELETE at 12:00 must not double-invalidate the already-closed [12:00, 12:00) edge.
    ep2 = _make_event("00000000-0000-0000-0000-000000000041", t12)
    counts2 = await store.apply_episode_reconciliations(
        [ep2],
        [
            EpisodeReconciliation(
                event_id=ep2.event_id,
                instructions=[
                    ReconciliationInstruction(
                        action=ReconciliationAction.DELETE,
                        target_type="RELATIONSHIP",
                        source_id="A",
                        target_id="B",
                        rel_type="DEPENDS_ON",
                        reasoning="Already retracted",
                    )
                ],
            )
        ],
    )
    assert counts2["invalidated"] == 0

    # UPDATE at 12:00 must not match the empty [12:00, 12:00) edge.
    ep3 = _make_event("00000000-0000-0000-0000-000000000042", t12)
    with pytest.raises(MissingGraphEndpointError):
        await store.apply_episode_reconciliations(
            [ep3],
            [
                EpisodeReconciliation(
                    event_id=ep3.event_id,
                    instructions=[
                        ReconciliationInstruction(
                            action=ReconciliationAction.UPDATE,
                            target_type="RELATIONSHIP",
                            relationship_data=GraphRelationship(
                                source_id="A",
                                target_id="B",
                                rel_type="DEPENDS_ON",
                                confidence=0.2,
                            ),
                            reasoning="Should not match empty interval",
                        )
                    ],
                )
            ],
        )


@pytest.mark.asyncio
async def test_11_hop_directed_overlapping_cycle_rejected_atomically():
    t10 = datetime(2026, 12, 30, 10, 0, tzinfo=timezone.utc)
    t12 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    nodes = {f"n{i}": {"labels": {"CodeEntity"}, "props": {"id": f"n{i}", "name": f"n{i}"}} for i in range(12)}
    rels = [
        {
            "source_id": f"n{i}",
            "target_id": f"n{i + 1}",
            "rel_type": "DEPENDS_ON",
            "valid_from": t10.isoformat(),
            "valid_to": None,
            "recorded_at": t10.isoformat(),
            "confidence": 1.0,
        }
        for i in range(11)
    ]
    store, state, _ = _make_fake_neo4j_store({"nodes": nodes, "rels": rels, "receipts": {}})

    # Closing n11 -> n0 creates an 11-hop directed overlapping cycle (exceeds old 10-hop cap).
    ep = _make_event("00000000-0000-0000-0000-000000000050", t12)
    with pytest.raises(DependencyCycleError):
        await store.apply_episode_reconciliations(
            [ep],
            [
                EpisodeReconciliation(
                    event_id=ep.event_id,
                    instructions=[
                        ReconciliationInstruction(
                            action=ReconciliationAction.ADD,
                            target_type="RELATIONSHIP",
                            relationship_data=GraphRelationship(
                                source_id="n11", target_id="n0", rel_type="DEPENDS_ON"
                            ),
                            reasoning="Close 11-hop cycle",
                        )
                    ],
                )
            ],
        )

    assert len(state["rels"]) == 11
    assert state["receipts"] == {}


@pytest.mark.asyncio
async def test_11_hop_non_overlapping_and_undirected_paths_allowed():
    t10 = datetime(2026, 12, 30, 10, 0, tzinfo=timezone.utc)
    t11 = datetime(2026, 12, 30, 11, 0, tzinfo=timezone.utc)
    t12 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    nodes = {f"n{i}": {"labels": {"CodeEntity"}, "props": {"id": f"n{i}", "name": f"n{i}"}} for i in range(12)}

    # Case 1: One edge in the 11-hop chain ends at 11:00 while new edge starts at 12:00 (non-overlapping).
    non_overlap_rels = [
        {
            "source_id": f"n{i}",
            "target_id": f"n{i + 1}",
            "rel_type": "DEPENDS_ON",
            "valid_from": t10.isoformat(),
            "valid_to": t11.isoformat() if i == 5 else None,
            "recorded_at": t10.isoformat(),
            "confidence": 1.0,
        }
        for i in range(11)
    ]
    store1, state1, _ = _make_fake_neo4j_store({"nodes": nodes, "rels": non_overlap_rels, "receipts": {}})
    ep1 = _make_event("00000000-0000-0000-0000-000000000051", t12)
    counts1 = await store1.apply_episode_reconciliations(
        [ep1],
        [
            EpisodeReconciliation(
                event_id=ep1.event_id,
                instructions=[
                    ReconciliationInstruction(
                        action=ReconciliationAction.ADD,
                        target_type="RELATIONSHIP",
                        relationship_data=GraphRelationship(
                            source_id="n11", target_id="n0", rel_type="DEPENDS_ON"
                        ),
                        reasoning="No temporal overlap across edge 5",
                    )
                ],
            )
        ],
    )
    assert counts1["added"] == 1
    assert len(state1["rels"]) == 12

    # Case 2: One edge in the 11-hop chain is reversed (undirected path only, not a directed cycle).
    undirected_rels = [
        {
            "source_id": f"n{i + 1}" if i == 5 else f"n{i}",
            "target_id": f"n{i}" if i == 5 else f"n{i + 1}",
            "rel_type": "DEPENDS_ON",
            "valid_from": t10.isoformat(),
            "valid_to": None,
            "recorded_at": t10.isoformat(),
            "confidence": 1.0,
        }
        for i in range(11)
    ]
    store2, state2, _ = _make_fake_neo4j_store({"nodes": nodes, "rels": undirected_rels, "receipts": {}})
    ep2 = _make_event("00000000-0000-0000-0000-000000000052", t12)
    counts2 = await store2.apply_episode_reconciliations(
        [ep2],
        [
            EpisodeReconciliation(
                event_id=ep2.event_id,
                instructions=[
                    ReconciliationInstruction(
                        action=ReconciliationAction.ADD,
                        target_type="RELATIONSHIP",
                        relationship_data=GraphRelationship(
                            source_id="n11", target_id="n0", rel_type="DEPENDS_ON"
                        ),
                        reasoning="Undirected path only",
                    )
                ],
            )
        ],
    )
    assert counts2["added"] == 1
    assert len(state2["rels"]) == 12


@pytest.mark.asyncio
async def test_concurrent_opposing_depends_on_edges_serialized():
    t12 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    shared_state = {
        "nodes": {
            "A": {"labels": {"CodeEntity"}, "props": {"id": "A", "name": "A"}},
            "B": {"labels": {"CodeEntity"}, "props": {"id": "B", "name": "B"}},
        },
        "rels": [],
        "receipts": {},
    }
    shared_lock = asyncio.Lock()
    first_in_tx = asyncio.Event()

    async def pause_first_after_lock():
        if not first_in_tx.is_set():
            first_in_tx.set()
            await asyncio.sleep(0.05)

    store_a, _, _ = _make_fake_neo4j_store(
        shared_state,
        dep_lock=shared_lock,
        on_lock_acquired=pause_first_after_lock,
    )
    store_b, _, _ = _make_fake_neo4j_store(
        shared_state,
        dep_lock=shared_lock,
        on_lock_acquired=pause_first_after_lock,
    )

    ep_ab = _make_event("00000000-0000-0000-0000-000000000060", t12)
    ep_ba = _make_event("00000000-0000-0000-0000-000000000061", t12)

    async def add_edge(store, ep, src, dst):
        return await store.apply_episode_reconciliations(
            [ep],
            [
                EpisodeReconciliation(
                    event_id=ep.event_id,
                    instructions=[
                        ReconciliationInstruction(
                            action=ReconciliationAction.ADD,
                            target_type="RELATIONSHIP",
                            relationship_data=GraphRelationship(
                                source_id=src, target_id=dst, rel_type="DEPENDS_ON"
                            ),
                            reasoning=f"{src} -> {dst}",
                        )
                    ],
                )
            ],
        )

    outcomes = await asyncio.gather(
        add_edge(store_a, ep_ab, "A", "B"),
        add_edge(store_b, ep_ba, "B", "A"),
        return_exceptions=True,
    )

    successes = [o for o in outcomes if isinstance(o, dict)]
    cycle_errors = [o for o in outcomes if isinstance(o, DependencyCycleError)]
    assert len(successes) == 1
    assert len(cycle_errors) == 1
    assert len(shared_state["rels"]) == 1
    assert len(shared_state["receipts"]) == 1
    assert shared_state["lock_version"] >= 1
