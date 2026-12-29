"""Focused unit tests for atomic embedding generation during consolidation reconciliation."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
from datetime import datetime, timezone
import re
from typing import Any, Callable, Dict, List, Optional, Sequence
from unittest.mock import MagicMock
from uuid import UUID

import pytest

from cortex.config import CortexConfig, DEFAULT_EMBEDDING_DIMENSION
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
from cortex.engine.consolidation_daemon import ConsolidationDaemon
from cortex.engine.embeddings import EmbeddingDimensionError
from cortex.storage.neo4j_store import (
    EMBEDDING_TEXT_FIELDS,
    MissingGraphEndpointError,
    Neo4jGraphStore,
    build_node_embedding_text,
)


def _deterministic_vector(text: str, dimension: int, *, tag: float = 0.0) -> list[float]:
    checksum = sum((idx + 1) * ord(ch) for idx, ch in enumerate(text)) % 997
    first = round((checksum / 1000.0) + tag, 6)
    second = round(len(text) / 1000.0, 6)
    return [first, second, *[0.0] * (dimension - 2)]


class _FakeEmbedder:
    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        dimension: int = DEFAULT_EMBEDDING_DIMENSION,
        *,
        tag: float = 0.0,
        override_fn: Optional[Callable[[list[str]], Any]] = None,
    ) -> None:
        self._model_name = model_name
        self._dimension = dimension
        self._tag = tag
        self._override_fn = override_fn
        self.calls: List[List[str]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        batch = list(texts)
        self.calls.append(batch)
        if self._override_fn is not None:
            result = self._override_fn(batch)
            if asyncio.iscoroutine(result):
                return await result
            return result
        return [_deterministic_vector(text, self._dimension, tag=self._tag) for text in batch]


class _FakeResult:
    def __init__(self, record=None, records=None) -> None:
        self._record = record
        self._records = records if records is not None else ([record] if record is not None else [])

    async def single(self):
        return deepcopy(self._record)

    async def data(self):
        return deepcopy(self._records)


class _EmbeddingFakeTx:
    """In-memory Neo4j write tx simulator with per-node write locks and elementId snapshots."""

    def __init__(
        self,
        state: Dict[str, Any],
        working_state: Dict[str, Any],
        node_locks: Dict[str, asyncio.Lock],
        dep_lock: asyncio.Lock,
        *,
        on_node_locked: Optional[Callable[[str, str], Any]] = None,
        fail_receipt_write: bool = False,
        force_embedding_update_count: Optional[int] = None,
    ) -> None:
        self.committed_state = state
        self.state = working_state
        self.node_locks = node_locks
        self.dep_lock = dep_lock
        self._held_node_locks: List[str] = []
        self._holds_dep_lock = False
        self._on_node_locked = on_node_locked
        self._fail_receipt_write = fail_receipt_write
        self._force_embedding_update_count = force_embedding_update_count
        self.queries: List[tuple[str, Dict[str, Any]]] = []

    def release_locks(self) -> None:
        for node_id in reversed(self._held_node_locks):
            self.node_locks[node_id].release()
        self._held_node_locks.clear()
        if self._holds_dep_lock:
            self._holds_dep_lock = False
            self.dep_lock.release()

    async def _acquire_node_lock(self, node_id: str, action: str) -> None:
        if node_id not in self._held_node_locks:
            lock = self.node_locks.setdefault(node_id, asyncio.Lock())
            await lock.acquire()
            self._held_node_locks.append(node_id)
            # Refresh uncommitted working view of this node from latest committed state
            # so serialized transactions always observe committed mutations and prior vectors.
            if node_id in self.committed_state["nodes"]:
                self.state["nodes"][node_id] = deepcopy(self.committed_state["nodes"][node_id])
            if self._on_node_locked is not None:
                res = self._on_node_locked(node_id, action)
                if asyncio.iscoroutine(res):
                    await res

    def _snapshot_fields(self, props: Dict[str, Any]) -> Dict[str, Any]:
        return {field: props.get(field) for field in EMBEDDING_TEXT_FIELDS}

    async def run(self, cypher: str, **params: Any) -> _FakeResult:
        self.queries.append((cypher, deepcopy(params)))
        nodes = self.state["nodes"]
        receipts = self.state["receipts"]
        rels = self.state["rels"]

        if "MERGE (lock:DependencyLock" in cypher:
            if not self._holds_dep_lock:
                await self.dep_lock.acquire()
                self._holds_dep_lock = True
                self.state.clear()
                self.state.update(deepcopy(self.committed_state))
            self.state["lock_version"] = self.state.get("lock_version", 0) + 1
            return _FakeResult({"version": self.state["lock_version"]})

        if "MATCH (rc:EpisodeReceipt)" in cypher:
            event_ids = set(params["event_ids"])
            return _FakeResult(records=[{"event_id": eid} for eid in receipts if eid in event_ids])

        if "CREATE (rc:EpisodeReceipt" in cypher:
            if self._fail_receipt_write:
                raise RuntimeError("simulated receipt write failure")
            eid = str(params["event_id"])
            if eid in receipts:
                raise RuntimeError(f"duplicate receipt {eid}")
            receipts[eid] = params["applied_at"]
            return _FakeResult({"event_id": eid})

        if "UNWIND $items AS item" in cypher and "WHERE elementId(n) = item.element_id" in cypher:
            updated = 0
            for item in params["items"]:
                elem_id = item["element_id"]
                for node in nodes.values():
                    if node["element_id"] == elem_id:
                        node["props"]["embedding"] = list(item["embedding"])
                        node["props"]["embedding_model"] = params["embedding_model"]
                        updated += 1
                        break
            if self._force_embedding_update_count is not None:
                updated = self._force_embedding_update_count
            return _FakeResult({"updated_count": updated})

        if "MERGE (n:" in cypher:
            label = cypher.split("MERGE (n:", 1)[1].split(" ", 1)[0]
            node_id = params["id"]
            await self._acquire_node_lock(node_id, "ADD")

            existing = nodes.get(node_id)
            if existing is not None and label in existing["labels"]:
                node = existing
                node["props"]["recorded_at"] = params["recorded_at"]
            else:
                # Track next elementId monotonically.
                self.state["next_elem_id"] = self.state.get("next_elem_id", 1) + 1
                node = {
                    "element_id": f"4:test:{self.state['next_elem_id']}",
                    "labels": {label},
                    "props": {
                        "id": node_id,
                        "valid_from": params["event_time"],
                        "valid_to": None,
                    },
                }
                nodes[node_id] = node

            prev_labels = sorted(node["labels"])
            prev_fields = self._snapshot_fields(node["props"])
            prev_emb = node["props"].get("embedding")
            prev_model = node["props"].get("embedding_model")
            prev_has_emb = prev_emb is not None
            prev_emb_dim = len(prev_emb) if prev_emb is not None else None

            node["props"]["name"] = params["name"]
            node["props"]["recorded_at"] = params["recorded_at"]
            for key, value in params.get("properties", {}).items():
                if value is None:
                    node["props"].pop(key, None)
                else:
                    node["props"][key] = value
            extra_match = re.search(r"SET n:([^\n]+)", cypher)
            if extra_match:
                for lbl in extra_match.group(1).strip().split(":"):
                    node["labels"].add(lbl)

            if "RETURN elementId(n) AS element_id" in cypher:
                return _FakeResult(
                    {
                        "element_id": node["element_id"],
                        "id": node_id,
                        "prev_labels": prev_labels,
                        "prev_fields": prev_fields,
                        "prev_embedding_model": prev_model,
                        "prev_has_embedding": prev_has_emb,
                        "prev_embedding_dim": prev_emb_dim,
                        "new_labels": sorted(node["labels"]),
                        "new_fields": self._snapshot_fields(node["props"]),
                    }
                )
            return _FakeResult({"id": node_id})

        if "MATCH (n" in cypher and "RETURN elementId(n) AS element_id" in cypher:
            node_id = params["id"]
            label_match = re.search(r"MATCH \(n:(\w+)\s+\{id:", cypher)
            required_label = label_match.group(1) if label_match else None
            await self._acquire_node_lock(node_id, "UPDATE")

            node = nodes.get(node_id)
            if node is None or (required_label is not None and required_label not in node["labels"]):
                return _FakeResult(None)

            # Simulate `SET n.recorded_at = $recorded_at` before reading prev_*
            node["props"]["recorded_at"] = params["recorded_at"]

            prev_labels = sorted(node["labels"])
            prev_fields = self._snapshot_fields(node["props"])
            prev_emb = node["props"].get("embedding")
            prev_model = node["props"].get("embedding_model")
            prev_has_emb = prev_emb is not None
            prev_emb_dim = len(prev_emb) if prev_emb is not None else None

            if "name" in params:
                node["props"]["name"] = params["name"]
            for key, value in params.get("properties", {}).items():
                if value is None:
                    node["props"].pop(key, None)
                else:
                    node["props"][key] = value

            return _FakeResult(
                {
                    "element_id": node["element_id"],
                    "node_id": node_id,
                    "prev_labels": prev_labels,
                    "prev_fields": prev_fields,
                    "prev_embedding_model": prev_model,
                    "prev_has_embedding": prev_has_emb,
                    "prev_embedding_dim": prev_emb_dim,
                    "new_labels": sorted(node["labels"]),
                    "new_fields": self._snapshot_fields(node["props"]),
                }
            )

        if "RETURN 1 AS ok" in cypher:
            if params["source_id"] in nodes and params["target_id"] in nodes:
                return _FakeResult({"ok": 1})
            return _FakeResult(None)

        if "MATCH (u)-[r:DEPENDS_ON]->(v)" in cypher:
            return _FakeResult(records=[])

        if "CREATE (from)-[r:" in cypher:
            src = params["source_id"]
            dst = params["target_id"]
            if src not in nodes or dst not in nodes:
                return _FakeResult({"created_count": 0})
            rel_type = cypher.split("CREATE (from)-[r:", 1)[1].split(" ", 1)[0]
            rels.append(
                {
                    "source_id": src,
                    "target_id": dst,
                    "rel_type": rel_type,
                    "valid_from": params["valid_from"],
                    "valid_to": params["valid_to"],
                }
            )
            return _FakeResult({"created_count": 1})

        raise AssertionError(f"Unexpected Cypher in _EmbeddingFakeTx:\n{cypher}")


class _EmbeddingFakeSession:
    def __init__(
        self,
        state: Dict[str, Any],
        node_locks: Dict[str, asyncio.Lock],
        dep_lock: asyncio.Lock,
        *,
        on_node_locked: Optional[Callable[[str, str], Any]] = None,
        fail_receipt_write: bool = False,
        force_embedding_update_count: Optional[int] = None,
    ) -> None:
        self.state = state
        self.node_locks = node_locks
        self.dep_lock = dep_lock
        self.on_node_locked = on_node_locked
        self.fail_receipt_write = fail_receipt_write
        self.force_embedding_update_count = force_embedding_update_count
        self.tx_count = 0
        self.rolled_back_count = 0
        self.last_queries: List[tuple[str, Dict[str, Any]]] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def execute_read(self, work_fn):
        tx = _EmbeddingFakeTx(self.state, deepcopy(self.state), self.node_locks, self.dep_lock)
        return await work_fn(tx)

    async def execute_write(self, work_fn):
        self.tx_count += 1
        working_state = deepcopy(self.state)
        tx = _EmbeddingFakeTx(
            self.state,
            working_state,
            self.node_locks,
            self.dep_lock,
            on_node_locked=self.on_node_locked,
            fail_receipt_write=self.fail_receipt_write,
            force_embedding_update_count=self.force_embedding_update_count,
        )
        try:
            result = await work_fn(tx)
            # Merge committed mutations for nodes we locked + new nodes + receipts/rels.
            for node_id in tx._held_node_locks:
                if node_id in working_state["nodes"]:
                    self.state["nodes"][node_id] = deepcopy(working_state["nodes"][node_id])
            for eid, val in working_state["receipts"].items():
                self.state["receipts"][eid] = val
            if len(working_state["rels"]) > len(self.state["rels"]):
                self.state["rels"].extend(deepcopy(working_state["rels"][len(self.state["rels"]):]))
            self.state["next_elem_id"] = max(
                self.state.get("next_elem_id", 1),
                working_state.get("next_elem_id", 1),
            )
            self.last_queries = list(tx.queries)
            return result
        except BaseException:
            self.rolled_back_count += 1
            self.last_queries = list(tx.queries)
            raise
        finally:
            tx.release_locks()


def _make_store(
    initial_nodes: Optional[Dict[str, Dict[str, Any]]] = None,
    *,
    embedding_dim: int = DEFAULT_EMBEDDING_DIMENSION,
    on_node_locked: Optional[Callable[[str, str], Any]] = None,
    fail_receipt_write: bool = False,
    force_embedding_update_count: Optional[int] = None,
    shared_state: Optional[Dict[str, Any]] = None,
    shared_node_locks: Optional[Dict[str, asyncio.Lock]] = None,
    shared_dep_lock: Optional[asyncio.Lock] = None,
):
    state = (
        shared_state
        if shared_state is not None
        else {
            "nodes": deepcopy(initial_nodes or {}),
            "rels": [],
            "receipts": {},
            "next_elem_id": 100,
        }
    )
    node_locks = shared_node_locks if shared_node_locks is not None else {}
    dep_lock = shared_dep_lock if shared_dep_lock is not None else asyncio.Lock()
    session = _EmbeddingFakeSession(
        state,
        node_locks,
        dep_lock,
        on_node_locked=on_node_locked,
        fail_receipt_write=fail_receipt_write,
        force_embedding_update_count=force_embedding_update_count,
    )
    driver = MagicMock()
    driver.session.return_value = session
    store = Neo4jGraphStore(
        uri="bolt://localhost:7687",
        user="neo4j",
        password="password",
        embedding_dim=embedding_dim,
    )
    store._driver = driver
    return store, state, session


def _make_event(
    event_id: str,
    valid_time: datetime | None = None,
    *,
    event_type: EventType = EventType.FILE_EDIT,
    target_entity: Optional[str] = "src/auth.py",
) -> EpisodicEvent:
    return EpisodicEvent(
        event_id=UUID(event_id),
        session_id="sess_1",
        turn_index=1,
        valid_time=valid_time or datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc),
        event_type=event_type,
        target_entity=target_entity,
        payload={},
        outcome_status=OutcomeStatus.SUCCESS,
    )


class _FakeBatch:
    def __init__(self, episodes: list[EpisodicEvent]) -> None:
        self.episodes = list(episodes)
        self.completed = False

    async def complete(self) -> None:
        self.completed = True


class _FakePostgresStore:
    def __init__(self, episodes: list[EpisodicEvent]) -> None:
        self.episodes = list(episodes)
        self.consolidated_ids: set[UUID] = set()
        self.commits = 0
        self.rollbacks = 0

    @asynccontextmanager
    async def claim_batch(self, limit: int = 25, session_id: Optional[str] = None):
        pending = [
            ep
            for ep in self.episodes
            if ep.event_id not in self.consolidated_ids
            and (session_id is None or ep.session_id == session_id)
        ]
        batch = _FakeBatch(pending[:limit])
        try:
            yield batch
        except BaseException:
            self.rollbacks += 1
            raise
        if batch.completed:
            self.commits += 1
            self.consolidated_ids.update(ep.event_id for ep in batch.episodes)
        else:
            self.rollbacks += 1


@pytest.mark.asyncio
async def test_add_indexed_nodes_embeds_with_backfill_text_and_persists_in_receipt_tx():
    store, state, session = _make_store()
    embedder = _FakeEmbedder()
    ep = _make_event("00000000-0000-0000-0000-000000000001")
    decision_id = derive_decision_id(ep.event_id, 1)

    rec = EpisodeReconciliation(
        event_id=ep.event_id,
        instructions=[
            ReconciliationInstruction(
                action=ReconciliationAction.ADD,
                target_type="NODE",
                node_data=GraphNode(
                    id="src/auth.py",
                    name="auth.py",
                    labels=["CodeEntity"],
                    properties={"path": "src/auth.py", "description": "JWT verifier", "last_seen": "2026-12-30"},
                ),
                reasoning="Add code entity",
            ),
            ReconciliationInstruction(
                action=ReconciliationAction.ADD,
                target_type="NODE",
                node_data=GraphNode(
                    id="",
                    name="Use RS256",
                    labels=["ArchitecturalDecision"],
                    properties={"content": "Sign tokens with RS256 keys", "rationale": "Key rotation"},
                ),
                reasoning="Add architectural decision",
            ),
            ReconciliationInstruction(
                action=ReconciliationAction.ADD,
                target_type="NODE",
                node_data=GraphNode(
                    id="svc:identity",
                    name="IdentityService",
                    labels=["Service"],
                    properties={"description": "Non-indexed service"},
                ),
                reasoning="Add non-indexed service",
            ),
        ],
    )

    counts = await store.apply_episode_reconciliations([ep], [rec], embedder=embedder)
    assert counts == {"added": 3, "updated": 0, "invalidated": 0, "noop": 0}
    assert session.tx_count == 1
    assert len(embedder.calls) == 1

    expected_code_text = build_node_embedding_text(
        ["CodeEntity"],
        {"name": "auth.py", "path": "src/auth.py", "description": "JWT verifier"},
        node_id="src/auth.py",
    )
    expected_decision_text = build_node_embedding_text(
        ["ArchitecturalDecision"],
        {
            "name": "Use RS256",
            "content": "Sign tokens with RS256 keys",
            "rationale": "Key rotation",
        },
        node_id=decision_id,
    )
    assert embedder.calls[0] == [expected_code_text, expected_decision_text]

    code_props = state["nodes"]["src/auth.py"]["props"]
    assert code_props["embedding"] == _deterministic_vector(expected_code_text, DEFAULT_EMBEDDING_DIMENSION)
    assert code_props["embedding_model"] == embedder.model_name

    dec_props = state["nodes"][decision_id]["props"]
    assert dec_props["embedding"] == _deterministic_vector(expected_decision_text, DEFAULT_EMBEDDING_DIMENSION)
    assert dec_props["embedding_model"] == embedder.model_name

    svc_props = state["nodes"]["svc:identity"]["props"]
    assert "embedding" not in svc_props
    assert "embedding_model" not in svc_props

    # Embeddings persisted before receipt creation inside the same transaction.
    query_texts = [q for q, _ in session.last_queries]
    emb_idx = next(i for i, q in enumerate(query_texts) if "UNWIND $items AS item" in q)
    receipt_idx = next(i for i, q in enumerate(query_texts) if "CREATE (rc:EpisodeReceipt" in q)
    assert emb_idx < receipt_idx
    assert str(ep.event_id) in state["receipts"]


@pytest.mark.asyncio
async def test_add_merge_and_update_embed_effective_merged_content():
    existing = {
        "src/auth.py": {
            "element_id": "4:test:1",
            "labels": {"CodeEntity"},
            "props": {
                "id": "src/auth.py",
                "name": "auth.py",
                "description": "Original auth logic",
                "path": "src/auth.py",
                "embedding": [0.1] * DEFAULT_EMBEDDING_DIMENSION,
                "embedding_model": "BAAI/bge-small-en-v1.5",
            },
        },
        "dec:1": {
            "element_id": "4:test:2",
            "labels": {"ArchitecturalDecision"},
            "props": {
                "id": "dec:1",
                "name": "Token Format",
                "content": "Use JWT",
                "rationale": "Stateless auth",
                "embedding": [0.2] * DEFAULT_EMBEDDING_DIMENSION,
                "embedding_model": "BAAI/bge-small-en-v1.5",
            },
        },
    }
    store, state, session = _make_store(existing)
    embedder = _FakeEmbedder()
    ep1 = _make_event("00000000-0000-0000-0000-000000000010")
    ep2 = _make_event("00000000-0000-0000-0000-000000000011")

    results = [
        EpisodeReconciliation(
            event_id=ep1.event_id,
            instructions=[
                # ADD merging existing node: updates name only, keeps description and path.
                ReconciliationInstruction(
                    action=ReconciliationAction.ADD,
                    target_type="NODE",
                    node_data=GraphNode(
                        id="src/auth.py",
                        name="auth_v2.py",
                        labels=["CodeEntity"],
                        properties={"last_seen": "2026-12-30T12:00:00+00:00"},
                    ),
                    reasoning="Merge updated name",
                ),
            ],
        ),
        EpisodeReconciliation(
            event_id=ep2.event_id,
            instructions=[
                # UPDATE with empty labels and empty name: must still detect indexed node and keep name/rationale.
                ReconciliationInstruction(
                    action=ReconciliationAction.UPDATE,
                    target_type="NODE",
                    node_data=GraphNode(
                        id="dec:1",
                        name="",
                        labels=[],
                        properties={"content": "Use PASETO v4"},
                    ),
                    reasoning="Switch token format",
                ),
            ],
        ),
    ]

    counts = await store.apply_episode_reconciliations([ep1, ep2], results, embedder=embedder)
    assert counts == {"added": 1, "updated": 1, "invalidated": 0, "noop": 0}
    assert len(embedder.calls) == 1

    expected_code_text = build_node_embedding_text(
        ["CodeEntity"],
        {"name": "auth_v2.py", "description": "Original auth logic", "path": "src/auth.py"},
        node_id="src/auth.py",
    )
    expected_dec_text = build_node_embedding_text(
        ["ArchitecturalDecision"],
        {"name": "Token Format", "content": "Use PASETO v4", "rationale": "Stateless auth"},
        node_id="dec:1",
    )
    assert embedder.calls[0] == [expected_code_text, expected_dec_text]
    assert state["nodes"]["src/auth.py"]["props"]["embedding"] == _deterministic_vector(
        expected_code_text, DEFAULT_EMBEDDING_DIMENSION
    )
    assert state["nodes"]["dec:1"]["props"]["embedding"] == _deterministic_vector(
        expected_dec_text, DEFAULT_EMBEDDING_DIMENSION
    )

    # Confirm write lock precedes prev_fields snapshot in both ADD and UPDATE Cypher.
    add_query = session.last_queries[1][0]
    assert "ON MATCH SET n.recorded_at = $recorded_at" in add_query
    assert add_query.index("ON MATCH SET n.recorded_at") < add_query.index("AS prev_fields")
    update_query = session.last_queries[2][0]
    assert "SET n.recorded_at = $recorded_at" in update_query
    assert update_query.index("SET n.recorded_at") < update_query.index("AS prev_fields")


@pytest.mark.asyncio
async def test_skips_inference_for_unmodified_content_and_reembeds_missing_or_stale_vectors():
    fresh_vec = [0.5] * DEFAULT_EMBEDDING_DIMENSION
    existing = {
        "fresh": {
            "element_id": "4:test:1",
            "labels": {"CodeEntity"},
            "props": {
                "id": "fresh",
                "name": "fresh.py",
                "description": "Unchanged",
                "embedding": list(fresh_vec),
                "embedding_model": "BAAI/bge-small-en-v1.5",
            },
        },
        "stale_model": {
            "element_id": "4:test:2",
            "labels": {"CodeEntity"},
            "props": {
                "id": "stale_model",
                "name": "stale.py",
                "description": "Same text",
                "embedding": [0.9] * DEFAULT_EMBEDDING_DIMENSION,
                "embedding_model": "old-model",
            },
        },
        "wrong_dim": {
            "element_id": "4:test:3",
            "labels": {"CodeEntity"},
            "props": {
                "id": "wrong_dim",
                "name": "dim.py",
                "description": "Same text",
                "embedding": [0.3] * 16,
                "embedding_model": "BAAI/bge-small-en-v1.5",
            },
        },
    }
    store, state, _ = _make_store(existing)
    embedder = _FakeEmbedder()
    ep = _make_event("00000000-0000-0000-0000-000000000020")

    rec = EpisodeReconciliation(
        event_id=ep.event_id,
        instructions=[
            # Non-embedding property only on fresh node -> skip inference.
            ReconciliationInstruction(
                action=ReconciliationAction.UPDATE,
                target_type="NODE",
                node_data=GraphNode(
                    id="fresh",
                    name="fresh.py",
                    labels=["CodeEntity"],
                    properties={"last_seen": "2026-12-30", "description": "Unchanged  "},
                ),
                reasoning="No semantic change",
            ),
            # Unmodified text on old model -> MUST re-embed.
            ReconciliationInstruction(
                action=ReconciliationAction.ADD,
                target_type="NODE",
                node_data=GraphNode(
                    id="stale_model",
                    name="stale.py",
                    labels=["CodeEntity"],
                    properties={"last_seen": "2026-12-30"},
                ),
                reasoning="Merge unchanged stale node",
            ),
            # Unmodified text on wrong-dimension vector -> MUST re-embed.
            ReconciliationInstruction(
                action=ReconciliationAction.UPDATE,
                target_type="NODE",
                node_data=GraphNode(
                    id="wrong_dim",
                    name="",
                    labels=["CodeEntity"],
                    properties={"last_seen": "2026-12-30"},
                ),
                reasoning="Touch wrong-dim node",
            ),
        ],
    )

    await store.apply_episode_reconciliations([ep], [rec], embedder=embedder)
    assert len(embedder.calls) == 1
    assert len(embedder.calls[0]) == 2
    assert "stale.py" in embedder.calls[0][0]
    assert "dim.py" in embedder.calls[0][1]
    assert state["nodes"]["fresh"]["props"]["embedding"] == fresh_vec
    assert state["nodes"]["stale_model"]["props"]["embedding_model"] == embedder.model_name
    assert len(state["nodes"]["wrong_dim"]["props"]["embedding"]) == DEFAULT_EMBEDDING_DIMENSION


@pytest.mark.asyncio
async def test_same_batch_coalescing_and_revert_avoids_extra_inference():
    existing = {
        "n1": {
            "element_id": "4:test:1",
            "labels": {"CodeEntity"},
            "props": {
                "id": "n1",
                "name": "n1.py",
                "description": "v0",
                "embedding": [0.4] * DEFAULT_EMBEDDING_DIMENSION,
                "embedding_model": "BAAI/bge-small-en-v1.5",
            },
        }
    }
    store, state, _ = _make_store(existing)
    embedder = _FakeEmbedder()

    # Two updates ending at a new value -> embedded ONCE with final value.
    ep1 = _make_event("00000000-0000-0000-0000-000000000030")
    ep2 = _make_event("00000000-0000-0000-0000-000000000031")
    results = [
        EpisodeReconciliation(
            event_id=ep1.event_id,
            instructions=[
                ReconciliationInstruction(
                    action=ReconciliationAction.UPDATE,
                    target_type="NODE",
                    node_data=GraphNode(id="n1", name="", labels=["CodeEntity"], properties={"description": "v1"}),
                    reasoning="Intermediate update",
                )
            ],
        ),
        EpisodeReconciliation(
            event_id=ep2.event_id,
            instructions=[
                ReconciliationInstruction(
                    action=ReconciliationAction.UPDATE,
                    target_type="NODE",
                    node_data=GraphNode(id="n1", name="", labels=["CodeEntity"], properties={"description": "v2"}),
                    reasoning="Final update",
                )
            ],
        ),
    ]
    await store.apply_episode_reconciliations([ep1, ep2], results, embedder=embedder)
    assert len(embedder.calls) == 1
    expected_v2 = build_node_embedding_text(["CodeEntity"], {"name": "n1.py", "description": "v2"}, node_id="n1")
    assert embedder.calls[0] == [expected_v2]

    # Change and revert back to v2 within one batch -> 0 embedder calls.
    embedder.calls.clear()
    ep3 = _make_event("00000000-0000-0000-0000-000000000032")
    ep4 = _make_event("00000000-0000-0000-0000-000000000033")
    revert_results = [
        EpisodeReconciliation(
            event_id=ep3.event_id,
            instructions=[
                ReconciliationInstruction(
                    action=ReconciliationAction.UPDATE,
                    target_type="NODE",
                    node_data=GraphNode(id="n1", name="", labels=["CodeEntity"], properties={"description": "temp"}),
                    reasoning="Temp change",
                )
            ],
        ),
        EpisodeReconciliation(
            event_id=ep4.event_id,
            instructions=[
                ReconciliationInstruction(
                    action=ReconciliationAction.UPDATE,
                    target_type="NODE",
                    node_data=GraphNode(id="n1", name="", labels=["CodeEntity"], properties={"description": "v2"}),
                    reasoning="Revert to v2",
                )
            ],
        ),
    ]
    await store.apply_episode_reconciliations([ep3, ep4], revert_results, embedder=embedder)
    assert embedder.calls == []


@pytest.mark.asyncio
async def test_secondary_indexed_label_and_property_removal_are_embedded():
    store, state, _ = _make_store()
    embedder = _FakeEmbedder()
    ep1 = _make_event("00000000-0000-0000-0000-000000000040")
    await store.apply_episode_reconciliations(
        [ep1],
        [
            EpisodeReconciliation(
                event_id=ep1.event_id,
                instructions=[
                    ReconciliationInstruction(
                        action=ReconciliationAction.ADD,
                        target_type="NODE",
                        node_data=GraphNode(
                            id="svc:billing",
                            name="billing",
                            labels=["Service", "CodeEntity"],
                            properties={"description": "Handles invoices"},
                        ),
                        reasoning="Secondary indexed label",
                    )
                ],
            )
        ],
        embedder=embedder,
    )
    assert len(embedder.calls) == 1
    expected_initial = build_node_embedding_text(
        ["CodeEntity", "Service"],
        {"name": "billing", "description": "Handles invoices"},
        node_id="svc:billing",
    )
    assert embedder.calls[0] == [expected_initial]

    # Removing description via None value must trigger re-embedding without description.
    embedder.calls.clear()
    ep2 = _make_event("00000000-0000-0000-0000-000000000041")
    await store.apply_episode_reconciliations(
        [ep2],
        [
            EpisodeReconciliation(
                event_id=ep2.event_id,
                instructions=[
                    ReconciliationInstruction(
                        action=ReconciliationAction.UPDATE,
                        target_type="NODE",
                        node_data=GraphNode(
                            id="svc:billing",
                            name="",
                            labels=[],
                            properties={"description": None},
                        ),
                        reasoning="Clear description",
                    )
                ],
            )
        ],
        embedder=embedder,
    )
    expected_removed = build_node_embedding_text(
        ["CodeEntity", "Service"],
        {"name": "billing"},
        node_id="svc:billing",
    )
    assert embedder.calls == [[expected_removed]]
    assert state["nodes"]["svc:billing"]["props"]["embedding"] == _deterministic_vector(
        expected_removed, DEFAULT_EMBEDDING_DIMENSION
    )


@pytest.mark.asyncio
async def test_rejects_model_supplied_vectors_and_invalid_embedder_before_tx():
    store, state, session = _make_store()
    embedder = _FakeEmbedder()
    ep = _make_event("00000000-0000-0000-0000-000000000050")

    # 1. Model-supplied top-level node embedding rejected when embedder configured.
    with pytest.raises(ValueError, match="Model-supplied node embeddings"):
        await store.apply_episode_reconciliations(
            [ep],
            [
                EpisodeReconciliation(
                    event_id=ep.event_id,
                    instructions=[
                        ReconciliationInstruction(
                            action=ReconciliationAction.ADD,
                            target_type="NODE",
                            node_data=GraphNode(
                                id="src/a.py",
                                name="a.py",
                                labels=["CodeEntity"],
                                embedding=[0.1] * DEFAULT_EMBEDDING_DIMENSION,
                            ),
                            reasoning="Spoofed embedding",
                        )
                    ],
                )
            ],
            embedder=embedder,
        )

    # 2. Spoofed embedding_model inside properties rejected.
    with pytest.raises(ValueError, match="embedding_model"):
        await store.apply_episode_reconciliations(
            [ep],
            [
                EpisodeReconciliation(
                    event_id=ep.event_id,
                    instructions=[
                        ReconciliationInstruction(
                            action=ReconciliationAction.ADD,
                            target_type="NODE",
                            node_data=GraphNode(
                                id="src/a.py",
                                name="a.py",
                                labels=["CodeEntity"],
                                properties={"embedding_model": "fake-model"},
                            ),
                            reasoning="Spoofed model",
                        )
                    ],
                )
            ],
            embedder=embedder,
        )

    # 3. Wrong embedder dimension rejected before tx.
    bad_dim_embedder = _FakeEmbedder(dimension=128)
    with pytest.raises(EmbeddingDimensionError):
        await store.apply_episode_reconciliations(
            [ep],
            [EpisodeReconciliation(event_id=ep.event_id, instructions=[])],
            embedder=bad_dim_embedder,
        )

    # 4. Blank model_name rejected before tx.
    blank_model_embedder = _FakeEmbedder(model_name="   ")
    with pytest.raises(ValueError, match="model_name"):
        await store.apply_episode_reconciliations(
            [ep],
            [EpisodeReconciliation(event_id=ep.event_id, instructions=[])],
            embedder=blank_model_embedder,
        )

    assert session.tx_count == 0
    assert embedder.calls == []
    assert bad_dim_embedder.calls == []
    assert state["nodes"] == {}


@pytest.mark.asyncio
async def test_embedder_and_receipt_failures_roll_back_atomically():
    initial_vec = [0.25] * DEFAULT_EMBEDDING_DIMENSION
    initial_nodes = {
        "src/auth.py": {
            "element_id": "4:test:1",
            "labels": {"CodeEntity"},
            "props": {
                "id": "src/auth.py",
                "name": "auth.py",
                "description": "v0",
                "embedding": list(initial_vec),
                "embedding_model": "BAAI/bge-small-en-v1.5",
            },
        }
    }
    ep = _make_event("00000000-0000-0000-0000-000000000060")
    rec = EpisodeReconciliation(
        event_id=ep.event_id,
        instructions=[
            ReconciliationInstruction(
                action=ReconciliationAction.UPDATE,
                target_type="NODE",
                node_data=GraphNode(
                    id="src/auth.py",
                    name="",
                    labels=["CodeEntity"],
                    properties={"description": "v1"},
                ),
                reasoning="Update description",
            )
        ],
    )

    # Case 1: Embedder raises runtime error.
    store1, state1, session1 = _make_store(initial_nodes)
    failing_embedder = _FakeEmbedder(override_fn=lambda _: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        await store1.apply_episode_reconciliations([ep], [rec], embedder=failing_embedder)
    assert session1.rolled_back_count == 1
    assert state1["nodes"]["src/auth.py"]["props"]["description"] == "v0"
    assert state1["nodes"]["src/auth.py"]["props"]["embedding"] == initial_vec
    assert state1["receipts"] == {}

    # Case 2: Embedder returns wrong vector count.
    store2, state2, _ = _make_store(initial_nodes)
    wrong_count_embedder = _FakeEmbedder(override_fn=lambda _: [])
    with pytest.raises(ValueError, match="returned 0 vectors"):
        await store2.apply_episode_reconciliations([ep], [rec], embedder=wrong_count_embedder)
    assert state2["nodes"]["src/auth.py"]["props"]["description"] == "v0"
    assert state2["receipts"] == {}

    # Case 3: Embedder returns wrong vector dimension.
    store3, state3, _ = _make_store(initial_nodes)
    wrong_vec_dim = _FakeEmbedder(override_fn=lambda _: [[0.1, 0.2]])
    with pytest.raises(EmbeddingDimensionError):
        await store3.apply_episode_reconciliations([ep], [rec], embedder=wrong_vec_dim)
    assert state3["nodes"]["src/auth.py"]["props"]["description"] == "v0"
    assert state3["receipts"] == {}

    # Case 4: Embedder returns NaN.
    store4, state4, _ = _make_store(initial_nodes)
    nan_embedder = _FakeEmbedder(override_fn=lambda _: [[float("nan")] * DEFAULT_EMBEDDING_DIMENSION])
    with pytest.raises(ValueError, match="finite"):
        await store4.apply_episode_reconciliations([ep], [rec], embedder=nan_embedder)
    assert state4["nodes"]["src/auth.py"]["props"]["description"] == "v0"
    assert state4["receipts"] == {}

    # Case 5: Receipt write fails after embeddings were written inside tx.
    store5, state5, _ = _make_store(initial_nodes, fail_receipt_write=True)
    ok_embedder = _FakeEmbedder()
    with pytest.raises(RuntimeError, match="receipt write failure"):
        await store5.apply_episode_reconciliations([ep], [rec], embedder=ok_embedder)
    assert state5["nodes"]["src/auth.py"]["props"]["description"] == "v0"
    assert state5["nodes"]["src/auth.py"]["props"]["embedding"] == initial_vec
    assert state5["receipts"] == {}

    # Case 6: Embedding write updated fewer nodes than expected.
    store6, state6, _ = _make_store(initial_nodes, force_embedding_update_count=0)
    with pytest.raises(RuntimeError, match="Failed to persist embeddings"):
        await store6.apply_episode_reconciliations([ep], [rec], embedder=ok_embedder)
    assert state6["nodes"]["src/auth.py"]["props"]["description"] == "v0"
    assert state6["nodes"]["src/auth.py"]["props"]["embedding"] == initial_vec
    assert state6["receipts"] == {}


@pytest.mark.asyncio
async def test_concurrent_updates_serialize_on_node_lock_with_no_stale_vector():
    shared_state = {
        "nodes": {
            "src/auth.py": {
                "element_id": "4:test:1",
                "labels": {"CodeEntity"},
                "props": {
                    "id": "src/auth.py",
                    "name": "auth.py",
                    "description": "v0",
                    "embedding": [0.1] * DEFAULT_EMBEDDING_DIMENSION,
                    "embedding_model": "BAAI/bge-small-en-v1.5",
                },
            }
        },
        "rels": [],
        "receipts": {},
        "next_elem_id": 100,
    }
    shared_node_locks: Dict[str, asyncio.Lock] = {}
    shared_dep_lock = asyncio.Lock()

    tx1_locked = asyncio.Event()
    release_tx1 = asyncio.Event()

    async def on_tx1_embed(texts: list[str]):
        tx1_locked.set()
        await release_tx1.wait()
        return [_deterministic_vector(t, DEFAULT_EMBEDDING_DIMENSION) for t in texts]

    embedder1 = _FakeEmbedder(override_fn=on_tx1_embed)
    embedder2 = _FakeEmbedder()

    store1, _, _ = _make_store(
        shared_state=shared_state,
        shared_node_locks=shared_node_locks,
        shared_dep_lock=shared_dep_lock,
    )
    store2, _, _ = _make_store(
        shared_state=shared_state,
        shared_node_locks=shared_node_locks,
        shared_dep_lock=shared_dep_lock,
    )

    ep1 = _make_event("00000000-0000-0000-0000-000000000070")
    ep2 = _make_event("00000000-0000-0000-0000-000000000071")

    rec1 = EpisodeReconciliation(
        event_id=ep1.event_id,
        instructions=[
            ReconciliationInstruction(
                action=ReconciliationAction.UPDATE,
                target_type="NODE",
                node_data=GraphNode(
                    id="src/auth.py",
                    name="",
                    labels=["CodeEntity"],
                    properties={"description": "v1"},
                ),
                reasoning="Tx1 updates description",
            )
        ],
    )
    rec2 = EpisodeReconciliation(
        event_id=ep2.event_id,
        instructions=[
            ReconciliationInstruction(
                action=ReconciliationAction.UPDATE,
                target_type="NODE",
                node_data=GraphNode(
                    id="src/auth.py",
                    name="",
                    labels=["CodeEntity"],
                    properties={"title": "Auth Module"},
                ),
                reasoning="Tx2 updates title",
            )
        ],
    )

    task1 = asyncio.create_task(store1.apply_episode_reconciliations([ep1], [rec1], embedder=embedder1))
    await asyncio.wait_for(tx1_locked.wait(), timeout=2.0)

    task2 = asyncio.create_task(store2.apply_episode_reconciliations([ep2], [rec2], embedder=embedder2))
    # Give task2 a chance to contend on the node lock while tx1 is in flight.
    await asyncio.sleep(0.02)
    assert not task2.done()
    assert embedder2.calls == []

    release_tx1.set()
    await asyncio.gather(task1, task2)

    final_props = shared_state["nodes"]["src/auth.py"]["props"]
    assert final_props["name"] == "auth.py"
    assert final_props["description"] == "v1"
    assert final_props["title"] == "Auth Module"

    expected_final_text = build_node_embedding_text(
        ["CodeEntity"],
        {"name": "auth.py", "title": "Auth Module", "description": "v1"},
        node_id="src/auth.py",
    )
    assert embedder2.calls == [[expected_final_text]]
    assert final_props["embedding"] == _deterministic_vector(
        expected_final_text, DEFAULT_EMBEDDING_DIMENSION
    )
    assert final_props["embedding_model"] == "BAAI/bge-small-en-v1.5"


@pytest.mark.asyncio
async def test_failed_instruction_and_receipt_replay_skip_embedder():
    store, state, _ = _make_store()
    embedder = _FakeEmbedder()
    ep = _make_event("00000000-0000-0000-0000-000000000080")

    # Missing target for UPDATE aborts before embedder runs.
    with pytest.raises(MissingGraphEndpointError):
        await store.apply_episode_reconciliations(
            [ep],
            [
                EpisodeReconciliation(
                    event_id=ep.event_id,
                    instructions=[
                        ReconciliationInstruction(
                            action=ReconciliationAction.ADD,
                            target_type="NODE",
                            node_data=GraphNode(id="src/a.py", name="a.py", labels=["CodeEntity"]),
                            reasoning="Add A",
                        ),
                        ReconciliationInstruction(
                            action=ReconciliationAction.UPDATE,
                            target_type="NODE",
                            node_data=GraphNode(id="src/missing.py", name="m.py", labels=["CodeEntity"]),
                            reasoning="Fail on missing node",
                        ),
                    ],
                )
            ],
            embedder=embedder,
        )
    assert embedder.calls == []
    assert state["nodes"] == {}
    assert state["receipts"] == {}

    # Already-applied receipt skips embedder completely.
    state["receipts"][str(ep.event_id)] = "2026-12-30T12:00:00+00:00"
    counts = await store.apply_episode_reconciliations(
        [ep],
        [
            EpisodeReconciliation(
                event_id=ep.event_id,
                instructions=[
                    ReconciliationInstruction(
                        action=ReconciliationAction.ADD,
                        target_type="NODE",
                        node_data=GraphNode(id="src/a.py", name="a.py", labels=["CodeEntity"]),
                        reasoning="Replay",
                    )
                ],
            )
        ],
        embedder=embedder,
    )
    assert counts == {"added": 0, "updated": 0, "invalidated": 0, "noop": 0}
    assert embedder.calls == []


@pytest.mark.asyncio
async def test_daemon_passes_injected_embedder_and_rolls_back_on_error():
    ep = _make_event(
        "00000000-0000-0000-0000-000000000090",
        event_type=EventType.FILE_EDIT,
        target_entity="src/auth.py",
    )
    fake_pg = _FakePostgresStore([ep])
    store, state, _ = _make_store()
    embedder = _FakeEmbedder()

    daemon = ConsolidationDaemon(
        postgres_store=fake_pg,
        neo4j_store=store,
        config=CortexConfig(llm_provider="disabled"),
        embedder=embedder,
    )

    result = await daemon.consolidate_batch(limit=10)
    assert result.events_consolidated == 1
    assert result.graph_mutations["added"] == 1
    assert fake_pg.consolidated_ids == {ep.event_id}
    assert len(embedder.calls) == 1
    expected_text = build_node_embedding_text(
        ["CodeEntity"],
        {"name": "auth.py"},
        node_id="src/auth.py",
    )
    assert state["nodes"]["src/auth.py"]["props"]["embedding"] == _deterministic_vector(
        expected_text, DEFAULT_EMBEDDING_DIMENSION
    )
    assert state["nodes"]["src/auth.py"]["props"]["embedding_model"] == embedder.model_name

    # Failing embedder leaves both Neo4j and PostgreSQL rolled back.
    ep2 = _make_event(
        "00000000-0000-0000-0000-000000000091",
        event_type=EventType.FILE_EDIT,
        target_entity="src/payments.py",
    )
    fake_pg2 = _FakePostgresStore([ep2])
    failing_embedder = _FakeEmbedder(override_fn=lambda _: (_ for _ in ()).throw(RuntimeError("embed fail")))
    daemon2 = ConsolidationDaemon(
        postgres_store=fake_pg2,
        neo4j_store=store,
        config=CortexConfig(llm_provider="disabled"),
        embedder=failing_embedder,
    )
    with pytest.raises(RuntimeError, match="embed fail"):
        await daemon2.consolidate_batch(limit=10)
    assert "src/payments.py" not in state["nodes"]
    assert str(ep2.event_id) not in state["receipts"]
    assert fake_pg2.consolidated_ids == set()
    assert fake_pg2.rollbacks == 1
