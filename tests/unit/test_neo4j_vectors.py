"""Unit tests for Neo4j vector index upgrade, CAS-guarded backfill, advisory lock, and dual-index search."""

from __future__ import annotations

import asyncio
import math
import re
from copy import deepcopy
from typing import Any, Callable, Dict, List, Optional, Sequence
from unittest.mock import MagicMock

import pytest

from cortex.config import DEFAULT_EMBEDDING_DIMENSION
from cortex.engine.embeddings import EmbeddingDimensionError
from cortex.storage.neo4j_store import (
    DECISION_VECTOR_INDEX,
    DEFAULT_VECTOR_MIGRATION_LOCK_KEY,
    EMBEDDING_TEXT_FIELDS,
    ENTITY_VECTOR_INDEX,
    Neo4jGraphStore,
    build_node_embedding_text,
    derive_advisory_lock_id,
    initialize_neo4j_schema_locked,
    postgres_advisory_lock,
)


class _DeterministicEmbedder:
    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        dimension: int = DEFAULT_EMBEDDING_DIMENSION,
        *,
        on_embed: Optional[Callable[[list[str]], None]] = None,
        override_vectors: Optional[Callable[[list[str]], list[list[float]]]] = None,
    ) -> None:
        self._model_name = model_name
        self._dimension = dimension
        self.calls: List[List[str]] = []
        self._on_embed = on_embed
        self._override_vectors = override_vectors

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        batch = list(texts)
        self.calls.append(batch)
        if self._on_embed is not None:
            self._on_embed(batch)
        if self._override_vectors is not None:
            return self._override_vectors(batch)
        vectors: List[List[float]] = []
        for text in batch:
            base = (sum(ord(ch) for ch in text) % 97) / 100.0 + 0.01
            vec = [base if i == 0 else float(len(text) % 13) / 100.0 for i in range(self._dimension)]
            vectors.append(vec)
        return vectors


class _FakeResult:
    def __init__(
        self,
        records: Optional[List[Dict[str, Any]]] = None,
        *,
        on_consume: Optional[Callable[[], None]] = None,
        consume_error: Optional[Exception] = None,
    ) -> None:
        self._records = list(records or [])
        self._on_consume = on_consume
        self._consume_error = consume_error
        self.consumed = False

    async def data(self) -> List[Dict[str, Any]]:
        self.consumed = True
        return deepcopy(self._records)

    async def single(self) -> Optional[Dict[str, Any]]:
        self.consumed = True
        return deepcopy(self._records[0]) if self._records else None

    async def consume(self) -> Dict[str, Any]:
        self.consumed = True
        if self._on_consume is not None:
            self._on_consume()
        if self._consume_error is not None:
            raise self._consume_error
        return {}


class _FakeNeo4jState:
    def __init__(
        self,
        *,
        indexes: Optional[Dict[str, Dict[str, Any]]] = None,
        nodes: Optional[Dict[str, Dict[str, Any]]] = None,
        vector_hits: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    ) -> None:
        self.indexes: Dict[str, Dict[str, Any]] = deepcopy(indexes or {})
        self.nodes: Dict[str, Dict[str, Any]] = deepcopy(nodes or {})
        self.vector_hits: Dict[str, List[Dict[str, Any]]] = deepcopy(vector_hits or {})
        self.queries: List[tuple[str, Dict[str, Any]]] = []
        self.results: List[tuple[str, _FakeResult]] = []
        self.awaited_indexes: List[tuple[str, int]] = []
        self.dropped_indexes: List[str] = []
        self.created_indexes: List[str] = []
        self.consume_errors: Dict[str, Exception] = {}

    def _stale_match(self, props: Dict[str, Any], model_name: str, dimension: int) -> bool:
        emb = props.get("embedding")
        if emb is None:
            return True
        model = props.get("embedding_model")
        if model is None or model != model_name:
            return True
        if len(emb) != dimension:
            return True
        return False

    def _run_query(self, cypher: str, params: Dict[str, Any]) -> _FakeResult:
        self.queries.append((cypher, deepcopy(params)))

        def _make_result(records=None, tag: str = "") -> _FakeResult:
            err = self.consume_errors.get(tag)
            res = _FakeResult(records, consume_error=err)
            self.results.append((cypher, res))
            return res

        if "CREATE CONSTRAINT " in cypher:
            return _make_result(tag="constraint")

        if "SHOW INDEXES" in cypher:
            names = set(params.get("names", []))
            rows = [idx for name, idx in self.indexes.items() if name in names]
            return _make_result(rows, tag="show")

        if "DROP INDEX " in cypher:
            match = re.search(r"DROP INDEX\s+(\w+)", cypher)
            assert match is not None
            index_name = match.group(1)
            self.dropped_indexes.append(index_name)
            self.indexes.pop(index_name, None)
            return _make_result(tag=f"drop:{index_name}")

        if "CREATE VECTOR INDEX " in cypher:
            match = re.search(
                r"CREATE VECTOR INDEX\s+(\w+)\s+IF NOT EXISTS\s+FOR\s+\(\w+:(\w+)\)\s+ON\s+\(\w+\.(\w+)\)",
                cypher,
            )
            assert match is not None
            index_name, label, prop = match.groups()
            dim_match = re.search(r"`vector\.dimensions`:\s*(\d+)", cypher)
            sim_match = re.search(r"`vector\.similarity_function`:\s*'([^']+)'", cypher)
            assert dim_match is not None and sim_match is not None
            self.created_indexes.append(index_name)
            self.indexes[index_name] = {
                "name": index_name,
                "state": "ONLINE",
                "type": "VECTOR",
                "entityType": "NODE",
                "labelsOrTypes": [label],
                "properties": [prop],
                "options": {
                    "indexConfig": {
                        "vector.dimensions": int(dim_match.group(1)),
                        "vector.similarity_function": sim_match.group(1),
                    }
                },
            }
            return _make_result(tag=f"create:{index_name}")

        if "CALL db.awaitIndex" in cypher:
            index_name = params["index_name"]
            timeout_seconds = params["timeout_seconds"]
            self.awaited_indexes.append((index_name, timeout_seconds))
            return _make_result(tag=f"await:{index_name}")

        if "RETURN elementId(n) AS element_id" in cypher:
            match = re.search(r"MATCH \(n:(\w+)\)", cypher)
            assert match is not None
            label = match.group(1)
            after_id = params.get("after_element_id")
            model_name = params["model_name"]
            dimension = params["dimension"]
            batch_size = params["batch_size"]

            candidates = []
            for elem_id in sorted(self.nodes.keys()):
                if after_id is not None and elem_id <= after_id:
                    continue
                node = self.nodes[elem_id]
                if label not in node["labels"]:
                    continue
                props = node["props"]
                if not self._stale_match(props, model_name, dimension):
                    continue
                emb = props.get("embedding")
                candidates.append(
                    {
                        "element_id": elem_id,
                        "id": props.get("id"),
                        "labels": sorted(node["labels"]),
                        "embedding_model": props.get("embedding_model"),
                        "has_embedding": emb is not None,
                        "embedding_dim": len(emb) if emb is not None else None,
                        "text_fields": {k: props.get(k) for k in EMBEDDING_TEXT_FIELDS},
                    }
                )
            return _make_result(candidates[:batch_size], tag=f"select:{label}")

        if "UNWIND $items AS item" in cypher and "SET n.embedding = item.embedding" in cypher:
            match = re.search(r"MATCH \(n:(\w+)\)", cypher)
            assert match is not None
            label = match.group(1)
            model_name = params["model_name"]
            dimension = params["dimension"]
            text_field_keys = params["text_field_keys"]
            updated = 0

            for item in params["items"]:
                node = self.nodes.get(item["element_id"])
                if node is None or label not in node["labels"]:
                    continue
                props = node["props"]
                if props.get("id") != item["expected_id"]:
                    continue
                if any(props.get(k) != item["expected_fields"].get(k) for k in text_field_keys):
                    continue
                if props.get("embedding_model") != item["expected_model"]:
                    continue
                emb = props.get("embedding")
                if item["expected_has_embedding"]:
                    if emb is None or len(emb) != item["expected_embedding_dim"]:
                        continue
                else:
                    if emb is not None:
                        continue
                if not self._stale_match(props, model_name, dimension):
                    continue
                props["embedding"] = list(item["embedding"])
                props["embedding_model"] = model_name
                updated += 1

            return _make_result([{"updated_count": updated}], tag=f"update:{label}")

        if "CALL db.index.vector.queryNodes($index_name, $top_k, $embedding)" in cypher:
            index_name = params["index_name"]
            top_k = params["top_k"]
            hits = self.vector_hits.get(index_name, [])[:top_k]
            return _make_result(hits, tag=f"search:{index_name}")

        raise AssertionError(f"Unexpected Cypher in fake Neo4j state: {cypher}")


class _FakeTx:
    def __init__(self, state: _FakeNeo4jState) -> None:
        self._state = state

    async def run(self, cypher: str, **params: Any) -> _FakeResult:
        return self._state._run_query(cypher, params)


class _FakeSession:
    def __init__(self, state: _FakeNeo4jState) -> None:
        self._state = state
        self.write_tx_count = 0

    async def __aenter__(self) -> "_FakeSession":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return False

    async def run(self, cypher: str, **params: Any) -> _FakeResult:
        return self._state._run_query(cypher, params)

    async def execute_write(self, work_fn: Callable[[_FakeTx], Any]) -> Any:
        self.write_tx_count += 1
        return await work_fn(_FakeTx(self._state))


def _make_store(
    state: Optional[_FakeNeo4jState] = None,
    *,
    embedding_dim: int = DEFAULT_EMBEDDING_DIMENSION,
) -> tuple[Neo4jGraphStore, _FakeNeo4jState, List[_FakeSession]]:
    st = state if state is not None else _FakeNeo4jState()
    sessions: List[_FakeSession] = []

    def _session_factory():
        sess = _FakeSession(st)
        sessions.append(sess)
        return sess

    driver = MagicMock()
    driver.session.side_effect = _session_factory
    store = Neo4jGraphStore(
        uri="bolt://localhost:7687",
        user="neo4j",
        password="password",
        embedding_dim=embedding_dim,
    )
    store._driver = driver
    return store, st, sessions


def _index_meta(
    name: str,
    label: str,
    *,
    dim: int = 384,
    similarity: str = "cosine",
    prop: str = "embedding",
    index_type: str = "VECTOR",
    entity_type: str = "NODE",
    state: str = "ONLINE",
) -> Dict[str, Any]:
    return {
        "name": name,
        "state": state,
        "type": index_type,
        "entityType": entity_type,
        "labelsOrTypes": [label],
        "properties": [prop],
        "options": {
            "indexConfig": {
                "vector.dimensions": dim,
                "vector.similarity_function": similarity,
            }
        },
    }


def test_default_embedding_dimension_and_validation():
    store = Neo4jGraphStore(uri="bolt://localhost:7687", user="neo4j", password="password")
    assert store.embedding_dim == DEFAULT_EMBEDDING_DIMENSION == 384
    for bad in (0, -1, True, "384"):
        with pytest.raises(ValueError):
            Neo4jGraphStore(uri="bolt://localhost:7687", user="neo4j", password="password", embedding_dim=bad)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_initialize_schema_creates_indexes_consumes_ddl_and_awaits_readiness():
    store, state, _ = _make_store(embedding_dim=384)
    report = await store.initialize_schema(timeout_seconds=12.2)

    assert report == {
        "created": [ENTITY_VECTOR_INDEX, DECISION_VECTOR_INDEX],
        "rebuilt": [],
        "unchanged": [],
    }
    assert state.dropped_indexes == []
    assert state.created_indexes == [ENTITY_VECTOR_INDEX, DECISION_VECTOR_INDEX]
    assert state.awaited_indexes == [(ENTITY_VECTOR_INDEX, 13), (DECISION_VECTOR_INDEX, 13)]
    assert all(res.consumed for _, res in state.results)
    assert state.indexes[ENTITY_VECTOR_INDEX]["options"]["indexConfig"]["vector.dimensions"] == 384
    assert state.indexes[DECISION_VECTOR_INDEX]["options"]["indexConfig"]["vector.dimensions"] == 384


@pytest.mark.asyncio
async def test_initialize_schema_rebuilds_only_mismatched_cortex_indexes_and_preserves_facts():
    state = _FakeNeo4jState(
        indexes={
            ENTITY_VECTOR_INDEX: _index_meta(ENTITY_VECTOR_INDEX, "CodeEntity", dim=1536),
            DECISION_VECTOR_INDEX: _index_meta(DECISION_VECTOR_INDEX, "ArchitecturalDecision", dim=384),
            "custom_user_vector_idx": _index_meta("custom_user_vector_idx", "CustomNode", dim=768),
        },
        nodes={
            "elem-1": {
                "labels": {"CodeEntity"},
                "props": {"id": "src/auth.py", "name": "auth.py"},
            }
        },
    )
    store, _, _ = _make_store(state, embedding_dim=384)

    report = await store.initialize_schema()

    assert report == {
        "created": [],
        "rebuilt": [ENTITY_VECTOR_INDEX],
        "unchanged": [DECISION_VECTOR_INDEX],
    }
    assert state.dropped_indexes == [ENTITY_VECTOR_INDEX]
    assert state.created_indexes == [ENTITY_VECTOR_INDEX]
    assert "custom_user_vector_idx" in state.indexes
    assert state.indexes["custom_user_vector_idx"]["options"]["indexConfig"]["vector.dimensions"] == 768
    assert state.nodes["elem-1"]["props"] == {"id": "src/auth.py", "name": "auth.py"}
    assert state.awaited_indexes == [(ENTITY_VECTOR_INDEX, 60), (DECISION_VECTOR_INDEX, 60)]
    assert all(res.consumed for _, res in state.results)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_meta",
    [
        _index_meta(ENTITY_VECTOR_INDEX, "CodeEntity", dim=384, similarity="euclidean"),
        _index_meta(ENTITY_VECTOR_INDEX, "WrongLabel", dim=384),
        _index_meta(ENTITY_VECTOR_INDEX, "CodeEntity", dim=384, prop="other_embedding"),
        _index_meta(ENTITY_VECTOR_INDEX, "CodeEntity", dim=384, index_type="RANGE"),
        _index_meta(ENTITY_VECTOR_INDEX, "CodeEntity", dim=384, entity_type="RELATIONSHIP"),
        _index_meta(ENTITY_VECTOR_INDEX, "CodeEntity", dim=384, state="FAILED"),
    ],
)
async def test_ensure_vector_indexes_rebuilds_on_any_config_mismatch(bad_meta):
    state = _FakeNeo4jState(
        indexes={
            ENTITY_VECTOR_INDEX: bad_meta,
            DECISION_VECTOR_INDEX: _index_meta(DECISION_VECTOR_INDEX, "ArchitecturalDecision", dim=384),
        }
    )
    store, _, _ = _make_store(state, embedding_dim=384)

    report = await store.ensure_vector_indexes()

    assert report["rebuilt"] == [ENTITY_VECTOR_INDEX]
    assert report["unchanged"] == [DECISION_VECTOR_INDEX]
    assert state.indexes[ENTITY_VECTOR_INDEX]["options"]["indexConfig"]["vector.dimensions"] == 384
    assert state.indexes[ENTITY_VECTOR_INDEX]["options"]["indexConfig"]["vector.similarity_function"] == "cosine"


@pytest.mark.asyncio
async def test_ensure_vector_indexes_awaits_populating_matched_index_without_rebuild():
    state = _FakeNeo4jState(
        indexes={
            ENTITY_VECTOR_INDEX: _index_meta(ENTITY_VECTOR_INDEX, "CodeEntity", dim=384, state="POPULATING"),
            DECISION_VECTOR_INDEX: _index_meta(DECISION_VECTOR_INDEX, "ArchitecturalDecision", dim=384, state="ONLINE"),
        }
    )
    store, _, _ = _make_store(state, embedding_dim=384)

    report = await store.ensure_vector_indexes(timeout_seconds=30)

    assert report == {
        "created": [],
        "rebuilt": [],
        "unchanged": [ENTITY_VECTOR_INDEX, DECISION_VECTOR_INDEX],
    }
    assert state.dropped_indexes == []
    assert state.awaited_indexes == [(ENTITY_VECTOR_INDEX, 30), (DECISION_VECTOR_INDEX, 30)]


@pytest.mark.asyncio
async def test_ensure_vector_indexes_surfaces_consume_and_await_errors_and_validates_timeout():
    state = _FakeNeo4jState()
    state.consume_errors[f"create:{ENTITY_VECTOR_INDEX}"] = RuntimeError("DDL failed")
    store, _, _ = _make_store(state)

    with pytest.raises(RuntimeError, match="DDL failed"):
        await store.ensure_vector_indexes()

    state2 = _FakeNeo4jState()
    state2.consume_errors[f"await:{DECISION_VECTOR_INDEX}"] = TimeoutError("index timed out")
    store2, _, _ = _make_store(state2)

    with pytest.raises(TimeoutError, match="index timed out"):
        await store2.ensure_vector_indexes()

    for bad_timeout in (0, -1, True, math.nan, math.inf):
        with pytest.raises(ValueError):
            await store2.ensure_vector_indexes(timeout_seconds=bad_timeout)  # type: ignore[arg-type]


def test_build_node_embedding_text_is_deterministic_and_excludes_volatile_fields():
    props = {
        "last_seen": "2026-12-30T00:00:00Z",
        "recorded_at": "2026-12-30T00:00:00Z",
        "valid_from": "2026-12-30T00:00:00Z",
        "content": "  Use stateless JWT tokens  ",
        "name": "Auth Strategy",
        "description": "",
        "status": "accepted",
    }
    text = build_node_embedding_text(["ArchitecturalDecision"], props, node_id="dec:1")
    assert text == "name: Auth Strategy\ncontent: Use stateless JWT tokens\nstatus: accepted"
    assert "last_seen" not in text
    assert "recorded_at" not in text

    bare = build_node_embedding_text(["CodeEntity"], {}, node_id="src/bare.py")
    assert bare == "id: src/bare.py"


@pytest.mark.asyncio
async def test_backfill_rejects_wrong_embedder_dimension_before_any_graph_query():
    state = _FakeNeo4jState(
        nodes={"elem-1": {"labels": {"CodeEntity"}, "props": {"id": "a.py", "name": "a.py"}}}
    )
    store, _, sessions = _make_store(state, embedding_dim=384)
    wrong_embedder = _DeterministicEmbedder(dimension=1536)

    with pytest.raises(EmbeddingDimensionError):
        await store.backfill_embeddings(wrong_embedder)

    assert state.queries == []
    assert wrong_embedder.calls == []
    assert sessions == []


@pytest.mark.asyncio
async def test_backfill_rejects_wrong_vector_length_before_write_tx():
    state = _FakeNeo4jState(
        nodes={"elem-1": {"labels": {"CodeEntity"}, "props": {"id": "a.py", "name": "a.py"}}}
    )
    store, _, sessions = _make_store(state, embedding_dim=384)
    bad_embedder = _DeterministicEmbedder(
        dimension=384,
        override_vectors=lambda batch: [[0.1] * 128 for _ in batch],
    )

    with pytest.raises(EmbeddingDimensionError):
        await store.backfill_embeddings(bad_embedder)

    assert all(s.write_tx_count == 0 for s in sessions)
    assert "embedding" not in state.nodes["elem-1"]["props"]


@pytest.mark.asyncio
async def test_backfill_updates_missing_wrong_model_and_wrong_dim_across_batches_and_is_idempotent():
    state = _FakeNeo4jState(
        nodes={
            "elem-1": {
                "labels": {"CodeEntity"},
                "props": {"id": "src/a.py", "name": "a.py", "path": "src/a.py", "role": "api"},
            },
            "elem-2": {
                "labels": {"CodeEntity"},
                "props": {
                    "id": "src/b.py",
                    "name": "b.py",
                    "embedding": [0.2] * 384,
                    "embedding_model": "old-model",
                },
            },
            "elem-3": {
                "labels": {"CodeEntity"},
                "props": {
                    "id": "src/c.py",
                    "name": "c.py",
                    "embedding": [0.3] * 1536,
                    "embedding_model": "BAAI/bge-small-en-v1.5",
                },
            },
            "elem-4": {
                "labels": {"CodeEntity"},
                "props": {
                    "id": "src/fresh.py",
                    "name": "fresh.py",
                    "embedding": [0.4] * 384,
                    "embedding_model": "BAAI/bge-small-en-v1.5",
                },
            },
            "elem-5": {
                "labels": {"ArchitecturalDecision"},
                "props": {
                    "id": "decision:1:0",
                    "name": "Use JWT",
                    "content": "Prefer short-lived bearer tokens",
                },
            },
        }
    )
    store, _, _ = _make_store(state, embedding_dim=384)
    embedder = _DeterministicEmbedder(model_name="BAAI/bge-small-en-v1.5", dimension=384)

    updated = await store.backfill_embeddings(embedder, batch_size=2)
    assert updated == 4

    # Batching obeyed across CodeEntity (2 + 1) and ArchitecturalDecision (1)
    assert [len(batch) for batch in embedder.calls] == [2, 1, 1]
    assert any("Prefer short-lived bearer tokens" in t for t in embedder.calls[2])

    # Non-embedding properties preserved
    assert state.nodes["elem-1"]["props"]["role"] == "api"
    for eid in ("elem-1", "elem-2", "elem-3", "elem-5"):
        assert len(state.nodes[eid]["props"]["embedding"]) == 384
        assert state.nodes[eid]["props"]["embedding_model"] == "BAAI/bge-small-en-v1.5"
    # Fresh node untouched
    assert state.nodes["elem-4"]["props"]["embedding"] == [0.4] * 384

    # Second run updates zero rows and does not invoke the embedder
    embedder.calls.clear()
    second_updated = await store.backfill_embeddings(embedder, batch_size=2)
    assert second_updated == 0
    assert embedder.calls == []


@pytest.mark.asyncio
async def test_backfill_cas_guard_skips_concurrent_content_model_and_embedding_changes():
    state = _FakeNeo4jState(
        nodes={
            "elem-1": {
                "labels": {"ArchitecturalDecision"},
                "props": {"id": "dec:content", "name": "D1", "content": "v1 content"},
            },
            "elem-2": {
                "labels": {"ArchitecturalDecision"},
                "props": {
                    "id": "dec:model",
                    "name": "D2",
                    "content": "stable",
                    "embedding": [0.1] * 384,
                    "embedding_model": "old-model",
                },
            },
            "elem-3": {
                "labels": {"ArchitecturalDecision"},
                "props": {"id": "dec:emb", "name": "D3", "content": "stable"},
            },
            "elem-4": {
                "labels": {"ArchitecturalDecision"},
                "props": {"id": "dec:ok", "name": "D4", "content": "unchanged"},
            },
        }
    )

    call_count = {"n": 0}

    def simulate_concurrent_writes(_batch: list[str]) -> None:
        call_count["n"] += 1
        if call_count["n"] == 1:
            # 1. Newer content arrives while batch 1 is embedding
            state.nodes["elem-1"]["props"]["content"] = "v2 newer content"
            # 2. Another writer already updated model & vector during batch 1
            state.nodes["elem-2"]["props"]["embedding"] = [0.99] * 384
            state.nodes["elem-2"]["props"]["embedding_model"] = "BAAI/bge-small-en-v1.5"
        elif call_count["n"] == 2:
            # 3. Another writer populated an embedding on previously-null node during batch 2
            state.nodes["elem-3"]["props"]["embedding"] = [0.77] * 384

    store, _, _ = _make_store(state, embedding_dim=384)
    embedder = _DeterministicEmbedder(on_embed=simulate_concurrent_writes)

    # Batch size 2 ensures cursor pagination advances cleanly even when batch 1 rows are skipped
    updated = await store.backfill_embeddings(embedder, batch_size=2)

    assert updated == 1
    assert "embedding" not in state.nodes["elem-1"]["props"]
    assert state.nodes["elem-1"]["props"]["content"] == "v2 newer content"
    assert state.nodes["elem-2"]["props"]["embedding"] == [0.99] * 384
    assert state.nodes["elem-2"]["props"]["embedding_model"] == "BAAI/bge-small-en-v1.5"
    assert state.nodes["elem-3"]["props"]["embedding"] == [0.77] * 384
    assert "embedding_model" not in state.nodes["elem-3"]["props"]
    assert state.nodes["elem-4"]["props"]["embedding_model"] == "BAAI/bge-small-en-v1.5"


@pytest.mark.asyncio
async def test_backfill_validates_batch_size():
    store, _, _ = _make_store()
    embedder = _DeterministicEmbedder()
    for bad in (0, -1, True):
        with pytest.raises(ValueError):
            await store.backfill_embeddings(embedder, batch_size=bad)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_vector_search_merges_dual_indexes_with_reproducible_tie_break_and_dedup():
    shared_node_low = {
        "id": "shared:1",
        "name": "Shared",
        "labels": ["CodeEntity", "ArchitecturalDecision"],
        "score": 0.80,
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "properties": {"content": "shared fact", "embedding": [0.1] * 384},
    }
    shared_node_high = {
        "id": "shared:1",
        "name": "Shared",
        "labels": ["ArchitecturalDecision", "CodeEntity"],
        "score": 0.90,
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "properties": {"content": "shared fact", "embedding": [0.1] * 384},
    }
    state = _FakeNeo4jState(
        vector_hits={
            ENTITY_VECTOR_INDEX: [
                {"id": "z.py", "name": "z.py", "labels": ["CodeEntity"], "score": 0.85},
                {"id": "a.py", "name": "a.py", "labels": ["CodeEntity"], "score": 0.85},
                shared_node_low,
                {"id": "bad.py", "name": "bad.py", "labels": ["CodeEntity"], "score": float("nan")},
            ],
            DECISION_VECTOR_INDEX: [
                {"id": "dec:2", "name": "D2", "labels": ["ArchitecturalDecision"], "score": 0.85},
                shared_node_high,
                {"id": "dec:low", "name": "Low", "labels": ["ArchitecturalDecision"], "score": 0.10},
            ],
        }
    )
    store, _, _ = _make_store(state, embedding_dim=384)
    query_vec = [0.05] * 384

    results_1 = await store.vector_search(query_vec, top_k=4)

    # Reverse input order to prove sorting is fully reproducible
    state.vector_hits[ENTITY_VECTOR_INDEX].reverse()
    state.vector_hits[DECISION_VECTOR_INDEX].reverse()
    results_2 = await store.vector_search(query_vec, top_k=4)

    assert results_1 == results_2
    assert [(r["id"], r["score"]) for r in results_1] == [
        ("shared:1", 0.90),
        ("dec:2", 0.85),
        ("a.py", 0.85),
        ("z.py", 0.85),
    ]
    # Raw embedding array stripped from returned properties
    assert results_1[0]["properties"] == {"content": "shared fact"}
    assert results_1[0]["embedding_model"] == "BAAI/bge-small-en-v1.5"


@pytest.mark.asyncio
async def test_vector_search_validates_inputs_before_query():
    store, state, _ = _make_store(embedding_dim=384)
    with pytest.raises(EmbeddingDimensionError):
        await store.vector_search([0.1] * 10)
    with pytest.raises(ValueError):
        await store.vector_search([math.nan] * 384)
    with pytest.raises(ValueError):
        await store.vector_search([0.1] * 384, top_k=0)
    with pytest.raises(ValueError):
        await store.vector_search([0.1] * 384, top_k=True)  # type: ignore[arg-type]
    assert state.queries == []


def test_advisory_lock_key_derivation_and_validation():
    key_a = derive_advisory_lock_id(DEFAULT_VECTOR_MIGRATION_LOCK_KEY)
    key_b = derive_advisory_lock_id(DEFAULT_VECTOR_MIGRATION_LOCK_KEY)
    assert key_a == key_b
    assert -(2**63) <= key_a < 2**63
    with pytest.raises(ValueError):
        derive_advisory_lock_id("   ")


class _FakeAdvisoryPool:
    def __init__(self, *, fail_lock: bool = False) -> None:
        self.events: List[tuple[str, int]] = []
        self._sem = asyncio.Semaphore(1)
        self._fail_lock = fail_lock
        self._next_conn_id = 0

    def acquire(self):
        pool = self

        class _Ctx:
            def __init__(self) -> None:
                self._conn: Optional[_FakePgConn] = None

            async def __aenter__(self):
                pool._next_conn_id += 1
                self._conn = _FakePgConn(pool, pool._next_conn_id)
                return self._conn

            async def __aexit__(self, exc_type, exc, tb):
                return False

        return _Ctx()


class _FakePgConn:
    def __init__(self, pool: _FakeAdvisoryPool, conn_id: int) -> None:
        self._pool = pool
        self.conn_id = conn_id

    async def execute(self, sql: str, lock_id: int) -> None:
        if "pg_advisory_lock(" in sql:
            if self._pool._fail_lock:
                raise RuntimeError("lock failed")
            await self._pool._sem.acquire()
            self._pool.events.append((f"lock:{self.conn_id}", lock_id))
        elif "pg_advisory_unlock(" in sql:
            self._pool.events.append((f"unlock:{self.conn_id}", lock_id))
            self._pool._sem.release()
        else:
            raise AssertionError(f"Unexpected SQL: {sql}")


@pytest.mark.asyncio
async def test_postgres_advisory_lock_uses_same_connection_and_unlocks_on_error():
    pool = _FakeAdvisoryPool()
    expected_id = derive_advisory_lock_id("my-lock")

    with pytest.raises(RuntimeError, match="migration boom"):
        async with postgres_advisory_lock(pool, lock_key="my-lock"):
            raise RuntimeError("migration boom")

    assert pool.events == [("lock:1", expected_id), ("unlock:1", expected_id)]

    # Direct connection usage
    direct_pool = _FakeAdvisoryPool()
    direct_conn = _FakePgConn(direct_pool, conn_id=9)
    async with postgres_advisory_lock(direct_conn, lock_key=42):
        pass
    assert direct_pool.events == [("lock:9", 42), ("unlock:9", 42)]

    # Failed acquisition must not attempt unlock
    failing_pool = _FakeAdvisoryPool(fail_lock=True)
    with pytest.raises(RuntimeError, match="lock failed"):
        async with postgres_advisory_lock(failing_pool, lock_key=42):
            pass
    assert failing_pool.events == []

    # Invalid lock keys rejected
    with pytest.raises(ValueError):
        async with postgres_advisory_lock(pool, lock_key=True):  # type: ignore[arg-type]
            pass
    with pytest.raises(ValueError):
        async with postgres_advisory_lock(pool, lock_key=2**63):
            pass


@pytest.mark.asyncio
async def test_initialize_neo4j_schema_locked_serializes_concurrent_upgrades():
    pool = _FakeAdvisoryPool()
    store, _, _ = _make_store()
    overlap = {"active": 0, "max_active": 0}

    original_init = store.initialize_schema

    async def tracked_init(*, timeout_seconds: float = 60.0):
        overlap["active"] += 1
        overlap["max_active"] = max(overlap["max_active"], overlap["active"])
        await asyncio.sleep(0.02)
        try:
            return await original_init(timeout_seconds=timeout_seconds)
        finally:
            overlap["active"] -= 1

    store.initialize_schema = tracked_init  # type: ignore[method-assign]

    reports = await asyncio.gather(
        initialize_neo4j_schema_locked(store, pool),
        initialize_neo4j_schema_locked(store, pool),
    )

    assert overlap["max_active"] == 1
    assert len(reports) == 2
    assert len(pool.events) == 4
