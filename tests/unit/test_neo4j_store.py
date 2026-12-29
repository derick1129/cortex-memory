import pytest
from copy import deepcopy
from datetime import datetime, timezone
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
    mock_driver.session.return_value.__aenter__.return_value = mock_session
    store._driver = mock_driver

    await store.initialize_schema()

    # Should execute constraints and vector indexes
    assert mock_session.run.call_count == 4
    queries = [call.args[0] for call in mock_session.run.call_args_list]
    assert any("unique_code_entity" in q for q in queries)
    assert any("unique_decision" in q for q in queries)
    assert any("entity_embeddings" in q and "1536" in q for q in queries)
    assert any("decision_embeddings" in q and "1536" in q for q in queries)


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
    store = Neo4jGraphStore(uri="bolt://localhost:7687", user="neo4j", password="password")
    mock_driver = MagicMock()
    mock_session = AsyncMock()
    mock_result = AsyncMock()
    mock_result.data.return_value = [
        {"id": "src/auth/jwt.py", "name": "jwt.py", "labels": ["CodeEntity"], "score": 0.92}
    ]
    mock_session.run.return_value = mock_result
    mock_driver.session.return_value.__aenter__.return_value = mock_session
    store._driver = mock_driver

    query_embedding = [0.1] * 1536
    results = await store.vector_search(query_embedding, top_k=5)

    assert len(results) == 1
    assert results[0]["id"] == "src/auth/jwt.py"
    call_args = mock_session.run.call_args
    cypher = call_args.args[0]
    kwargs = call_args.kwargs
    assert "CALL db.index.vector.queryNodes('entity_embeddings', $top_k, $embedding)" in cypher
    assert kwargs["top_k"] == 5
    assert kwargs["embedding"] == query_embedding


@pytest.mark.asyncio
async def test_traverse_dependencies():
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
    results = await store.traverse_dependencies(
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


class _FakeGraphTx:
    """In-memory transactional simulator for reconciliation Cypher queries."""

    def __init__(self, state: dict):
        self.state = state
        self.queries: list[tuple[str, dict]] = []

    async def run(self, cypher: str, **params):
        self.queries.append((cypher, deepcopy(params)))
        nodes = self.state["nodes"]
        rels = self.state["rels"]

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

        if "MATCH path = (to {id: $target_id})-[:DEPENDS_ON*" in cypher:
            target_id = params["target_id"]
            source_id = params["source_id"]
            new_start = params["valid_from"]
            new_end = params["valid_to"]

            def _intersect(a_start, a_end, b_start, b_end):
                start = max(a_start, b_start)
                if a_end is None:
                    end = b_end
                elif b_end is None:
                    end = a_end
                else:
                    end = min(a_end, b_end)
                return start, end

            def _has_overlapping_path(cur, ov_start, ov_end, visited):
                if cur == source_id:
                    return ov_end is None or ov_start < ov_end
                for rel in rels:
                    if rel["rel_type"] != "DEPENDS_ON" or rel["source_id"] != cur:
                        continue
                    nxt = rel["target_id"]
                    if nxt in visited:
                        continue
                    ns, ne = _intersect(ov_start, ov_end, rel["valid_from"], rel["valid_to"])
                    if ne is not None and ns >= ne:
                        continue
                    if _has_overlapping_path(nxt, ns, ne, visited | {nxt}):
                        return True
                return False

            if _has_overlapping_path(target_id, new_start, new_end, {target_id}):
                return _FakeResult({"cycle_found": 1})
            return _FakeResult(None)

        if "SET r.confidence = $confidence" in cypher:
            rel_type = cypher.split("-[r:", 1)[1].split("]->", 1)[0]
            updated = 0
            for rel in rels:
                if (
                    rel["source_id"] == params["source_id"]
                    and rel["target_id"] == params["target_id"]
                    and rel["rel_type"] == rel_type
                    and rel["valid_to"] is None
                ):
                    rel["confidence"] = params["confidence"]
                    rel["recorded_at"] = params["recorded_at"]
                    for k, v in params.get("properties", {}).items():
                        rel[k] = v
                    updated += 1
            return _FakeResult({"updated_count": updated})

        if "SET r.valid_to = $invalid_time" in cypher:
            rel_type = cypher.split("-[r:", 1)[1].split("]->", 1)[0]
            updated = 0
            for rel in rels:
                if (
                    rel["source_id"] == params["source_id"]
                    and rel["target_id"] == params["target_id"]
                    and rel["rel_type"] == rel_type
                    and rel["valid_to"] is None
                    and rel["valid_from"] <= params["invalid_time"]
                ):
                    rel["valid_to"] = params["invalid_time"]
                    rel["recorded_at"] = params["recorded_at"]
                    updated += 1
            return _FakeResult({"updated_count": updated})

        raise AssertionError(f"Unexpected Cypher in fake tx: {cypher}")


class _FakeTransactionalSession:
    def __init__(self, state: dict):
        self.state = state
        self.tx_count = 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def execute_write(self, work_fn):
        self.tx_count += 1
        snapshot = deepcopy(self.state)
        tx = _FakeGraphTx(self.state)
        try:
            return await work_fn(tx)
        except Exception:
            self.state.clear()
            self.state.update(snapshot)
            raise


def _make_fake_neo4j_store(initial_state: dict | None = None):
    state = initial_state if initial_state is not None else {"nodes": {}, "rels": []}
    session = _FakeTransactionalSession(state)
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
