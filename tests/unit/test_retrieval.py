from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import UUID

import pytest
import tiktoken

from cortex.config import CortexConfig
from cortex.core.hashing import compute_content_hash
from cortex.engine.retrieval import (
    EMPTY_RESULT_MESSAGE,
    MemoryRetriever,
    SECTION_DECISIONS,
    SECTION_DEPENDENCIES,
    SECTION_EPISODIC,
    SECTION_SCRATCHPAD,
)
from cortex.engine.token_budgeter import ENCODING_NAME, HARD_TOKEN_CEILING

ENC = tiktoken.get_encoding(ENCODING_NAME)

EVENT_UUID_1 = UUID("11111111-1111-1111-1111-111111111111")
EVENT_UUID_2 = UUID("22222222-2222-2222-2222-222222222222")


def _count_tokens(text: str) -> int:
    return len(ENC.encode(text, disallowed_special=()))


class FakeEmbedder:
    def __init__(self, vector: list[float] | None = None, model_name: str = "fake-model") -> None:
        self._vector = vector if vector is not None else [0.1, 0.2, 0.3]
        self._model_name = model_name
        self.calls: list[list[str]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return len(self._vector)

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [list(self._vector) for _ in texts]


class FakeVectorStore:
    def __init__(self, hits: list[dict[str, Any]] | None = None) -> None:
        self.hits = list(hits or [])
        self.calls: list[tuple[list[float], int]] = []

    async def vector_search(
        self,
        embedding: list[float],
        top_k: int = 15,
    ) -> list[dict[str, Any]]:
        self.calls.append((list(embedding), top_k))
        return list(self.hits)


class FakeGraphStore:
    def __init__(self, hits: list[dict[str, Any]] | None = None) -> None:
        self.hits = list(hits or [])
        self.calls: list[tuple[str, datetime | None, int]] = []

    async def traverse_dependencies(
        self,
        entity_id: str,
        temporal_point: datetime | None = None,
        max_depth: int = 2,
    ) -> list[dict[str, Any]]:
        self.calls.append((entity_id, temporal_point, max_depth))
        if temporal_point is None:
            return list(self.hits)
        matched: list[dict[str, Any]] = []
        for hit in self.hits:
            vf_raw = hit.get("valid_from")
            vt_raw = hit.get("valid_to")
            vf = datetime.fromisoformat(vf_raw) if isinstance(vf_raw, str) else vf_raw
            vt = datetime.fromisoformat(vt_raw) if isinstance(vt_raw, str) else vt_raw
            if vf is not None and temporal_point < vf:
                continue
            if vt is not None and temporal_point >= vt:
                continue
            matched.append(hit)
        return matched


class FakeEpisodicStore:
    def __init__(self, hits: list[dict[str, Any]] | None = None) -> None:
        self.hits = list(hits or [])
        self.calls: list[tuple[str, str | None, datetime, int]] = []

    async def find_related_failures(
        self,
        query_hash: str,
        target_entity: str | None,
        temporal_point: datetime,
        limit: int = 15,
    ) -> list[dict[str, Any]]:
        self.calls.append((query_hash, target_entity, temporal_point, limit))
        return list(self.hits)


class FakeWorkingMemory:
    def __init__(self, contexts: dict[str, str] | None = None) -> None:
        self.contexts = dict(contexts or {})
        self.calls: list[str] = []

    def format_context(self, session_id: str) -> str:
        self.calls.append(session_id)
        return self.contexts.get(session_id, "")


@pytest.mark.asyncio
async def test_query_fuses_modalities():
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    query_text = "TypeError: JWT signature expired"
    expected_hash = compute_content_hash(query_text)

    embedder = FakeEmbedder([0.25, 0.5, 0.75])
    vector_store = FakeVectorStore(
        [
            {"id": "entity-a", "name": "EntityA", "labels": ["CodeEntity"], "score": 0.95},
            {"id": "entity-b", "name": "EntityB", "labels": ["CodeEntity"], "score": 0.85},
            {
                "id": "decision-1",
                "name": "Use HTTP-only session cookies",
                "labels": ["ArchitecturalDecision"],
                "score": 0.70,
                "properties": {
                    "name": "This property cannot shadow the result name",
                    "status": "ACTIVE",
                    "content": "Avoid storing tokens in localStorage.",
                    "rationale": "Keep session credentials out of client scripts.",
                },
            },
        ]
    )
    graph_store = FakeGraphStore(
        [
            {
                "id": "entity-b",
                "name": "EntityB",
                "labels": ["CodeEntity"],
                "depth": 1,
                "rel_type": "DEPENDS_ON",
                "edge_context": "verifies session",
            },
            {
                "id": "entity-b",
                "name": "EntityB",
                "labels": ["CodeEntity"],
                "depth": 2,
                "rel_type": "USES_PROTOCOL",
            },
            {
                "id": "entity-a",
                "name": "EntityA",
                "labels": ["CodeEntity"],
                "depth": 2,
                "rel_type": "DEPENDS_ON",
            },
        ]
    )
    episodic_store = FakeEpisodicStore(
        [
            {
                "event_id": EVENT_UUID_1,
                "content_hash": expected_hash,
                "target_entity": "auth/session.py",
                "valid_time": datetime(2026, 12, 30, 11, 30, tzinfo=timezone.utc),
                "event_type": "test_failure",
                "outcome_status": "FAILED",
                "payload": {"stderr": "Token expired during refresh"},
                "remedy": "Rotate signing key and check clock skew",
                "match_type": "exact_hash",
            },
            {
                "event_id": str(EVENT_UUID_1),
                "content_hash": expected_hash,
                "target_entity": "auth/session.py",
                "valid_time": datetime(2026, 12, 30, 11, 30, tzinfo=timezone.utc),
                "payload": {"stderr": "Duplicate event should appear once"},
            },
        ]
    )
    wm = FakeWorkingMemory({"sess-1": "**Active Goal:** Fix auth refresh loop"})

    retriever = MemoryRetriever(
        vector_store=vector_store,
        graph_store=graph_store,
        episodic_store=episodic_store,
        embedder=embedder,
        working_memory=wm,
        config=CortexConfig(rrf_k=60, weight_vector=1.0, weight_graph=1.2, weight_episodic=0.8),
        now_fn=lambda: now,
    )

    result = await retriever.query(
        query=query_text,
        session_id="sess-1",
        target_entity="auth/session.py",
    )

    assert embedder.calls == [[query_text]]
    assert vector_store.calls == [([0.25, 0.5, 0.75], 15)]
    assert graph_store.calls == [("auth/session.py", now, 2)]
    assert episodic_store.calls == [(expected_hash, "auth/session.py", now, 15)]
    assert wm.calls == ["sess-1"]

    assert f"### {SECTION_SCRATCHPAD}" in result
    assert "Fix auth refresh loop" in result
    assert f"### {SECTION_DECISIONS}" in result
    assert "Use HTTP-only session cookies" in result
    assert "Avoid storing tokens in localStorage." in result
    assert "status ACTIVE" in result
    assert "Keep session credentials out of client scripts." in result
    assert "This property cannot shadow the result name" not in result
    assert f"### {SECTION_DEPENDENCIES}" in result
    assert f"### {SECTION_EPISODIC}" in result

    # EntityB (vector rank 2 + graph rank 1 * 1.2) outranks EntityA (vector rank 1 + graph rank 2 * 1.2)
    pos_b = result.index("EntityB")
    pos_a = result.index("EntityA")
    assert pos_b < pos_a
    assert result.count("EntityB") == 1
    assert result.count("EntityA") == 1
    assert "verifies session" in result
    assert "depth 1" in result

    # Episodic hit is present once with remedy evidence and exact hash marker
    assert result.count("Rotate signing key and check clock skew") == 1
    assert "exact hash match" in result
    assert "Duplicate event should appear once" not in result


@pytest.mark.asyncio
async def test_query_respects_configured_weights_and_deduplicates_per_modality():
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    embedder = FakeEmbedder()
    vector_store = FakeVectorStore(
        [
            {"id": "x", "name": "NodeX", "labels": ["CodeEntity"], "score": 0.9},
            {"id": "x", "name": "NodeX", "labels": ["CodeEntity"], "score": 0.8},
            {"id": "y", "name": "NodeY", "labels": ["CodeEntity"], "score": 0.7},
        ]
    )
    graph_store = FakeGraphStore(
        [
            {"id": "y", "name": "NodeY", "labels": ["CodeEntity"], "depth": 1},
            {"id": "y", "name": "NodeY", "labels": ["CodeEntity"], "depth": 2},
            {"id": "y", "name": "NodeY", "labels": ["CodeEntity"], "depth": 2},
            {"id": "x", "name": "NodeX", "labels": ["CodeEntity"], "depth": 2},
        ]
    )

    # With heavy vector weight, X beats Y even though Y appears three times in graph results.
    vector_heavy = MemoryRetriever(
        vector_store=vector_store,
        graph_store=graph_store,
        embedder=embedder,
        config=CortexConfig(rrf_k=60, weight_vector=5.0, weight_graph=1.0, weight_episodic=0.8),
        now_fn=lambda: now,
    )
    res_vec = await vector_heavy.query("check weighting", target_entity="root")
    assert res_vec.index("NodeX") < res_vec.index("NodeY")
    assert res_vec.count("NodeX") == 1
    assert res_vec.count("NodeY") == 1

    # With heavy graph weight, Y beats X even though X appears twice in vector results.
    graph_heavy = MemoryRetriever(
        vector_store=vector_store,
        graph_store=graph_store,
        embedder=embedder,
        config=CortexConfig(rrf_k=60, weight_vector=1.0, weight_graph=5.0, weight_episodic=0.8),
        now_fn=lambda: now,
    )
    res_graph = await graph_heavy.query("check weighting", target_entity="root")
    assert res_graph.index("NodeY") < res_graph.index("NodeX")


@pytest.mark.asyncio
async def test_query_canonical_identity_uses_sorted_labels_and_id():
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    embedder = FakeEmbedder()
    vector_store = FakeVectorStore(
        [
            {"id": "shared", "name": "SharedService", "labels": ["Service", "CodeEntity"], "score": 0.9},
            {"id": "shared", "name": "SharedDecision", "labels": ["ArchitecturalDecision"], "score": 0.8},
        ]
    )
    graph_store = FakeGraphStore(
        [
            {"id": "shared", "name": "SharedService", "labels": ["CodeEntity", "Service"], "depth": 1},
        ]
    )

    retriever = MemoryRetriever(
        vector_store=vector_store,
        graph_store=graph_store,
        embedder=embedder,
        now_fn=lambda: now,
    )
    result = await retriever.query("shared identity", target_entity="root")

    # Different label order for same node deduplicates to one entry.
    assert result.count("SharedService") == 1
    # Same ID with a different label stays distinct and lands in the decisions section.
    assert result.count("SharedDecision") == 1
    assert f"### {SECTION_DECISIONS}" in result
    assert f"### {SECTION_DEPENDENCIES}" in result


@pytest.mark.asyncio
async def test_query_applies_temporal_bounds_and_omits_live_state_for_history():
    t_12 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    t_13 = datetime(2026, 12, 30, 13, 0, tzinfo=timezone.utc)
    t_12_plus_offset = datetime(2026, 12, 30, 17, 30, tzinfo=timezone(timedelta(hours=5, minutes=30)))

    embedder = FakeEmbedder()
    vector_store = FakeVectorStore(
        [{"id": "live-vec", "name": "LiveVectorNode", "labels": ["CodeEntity"], "score": 0.99}]
    )
    graph_store = FakeGraphStore(
        [
            {
                "id": "edge-node",
                "name": "BoundedEdgeNode",
                "labels": ["CodeEntity"],
                "depth": 1,
                "valid_from": "2026-12-30T12:00:00+00:00",
                "valid_to": "2026-12-30T13:00:00+00:00",
            },
        ]
    )
    episodic_store = FakeEpisodicStore(
        [
            {
                "event_id": EVENT_UUID_1,
                "target_entity": "svc.py",
                "valid_time": "2026-12-30T11:55:00+00:00",
                "summary": "Past failure before noon",
            },
            {
                "event_id": EVENT_UUID_2,
                "target_entity": "svc.py",
                "valid_time": "2026-12-30T12:30:00+00:00",
                "summary": "Future failure after noon",
            },
        ]
    )
    wm = FakeWorkingMemory({"sess-1": "LIVE_SCRATCHPAD_SECRET"})

    retriever = MemoryRetriever(
        vector_store=vector_store,
        graph_store=graph_store,
        episodic_store=episodic_store,
        embedder=embedder,
        working_memory=wm,
    )

    at_12 = await retriever.query(
        query="state at noon",
        session_id="sess-1",
        target_entity="svc.py",
        temporal_point=t_12_plus_offset,
    )
    # Non-UTC offset is normalized to UTC 12:00 before reaching storage.
    assert graph_store.calls[-1] == ("svc.py", t_12, 2)
    assert episodic_store.calls[-1][2] == t_12
    # Live vectors and scratchpad are omitted on explicit historical queries.
    assert embedder.calls == []
    assert vector_store.calls == []
    assert wm.calls == []
    assert "LIVE_SCRATCHPAD_SECRET" not in at_12
    assert "LiveVectorNode" not in at_12
    # Edge valid_from <= 12:00 < valid_to is present; future failure at 12:30 is filtered out.
    assert "BoundedEdgeNode" in at_12
    assert "Past failure before noon" in at_12
    assert "Future failure after noon" not in at_12

    # At 13:00 (equal to valid_to), the edge disappears while the 12:30 failure becomes visible.
    at_13 = await retriever.query(
        query="state at 13",
        session_id="sess-1",
        target_entity="svc.py",
        temporal_point=t_13,
    )
    assert graph_store.calls[-1] == ("svc.py", t_13, 2)
    assert "BoundedEdgeNode" not in at_13
    assert "Past failure before noon" in at_13
    assert "Future failure after noon" in at_13


@pytest.mark.asyncio
async def test_query_filters_nested_edge_intervals_defensively():
    t_12 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)

    # Simulate a backend that returns a stale hit despite temporal_point.
    class UnfilteredGraphStore:
        async def traverse_dependencies(
            self,
            entity_id: str,
            temporal_point: datetime | None = None,
            max_depth: int = 2,
        ) -> list[dict[str, Any]]:
            return [
                {
                    "id": "expired-via-edge",
                    "name": "ExpiredViaEdge",
                    "labels": ["CodeEntity"],
                    "depth": 2,
                    "edges": [
                        {"valid_from": "2026-12-30T10:00:00Z", "valid_to": None},
                        {"valid_from": "2026-12-30T11:00:00Z", "valid_to": "2026-12-30T12:00:00Z"},
                    ],
                },
                {
                    "id": "active-via-edge",
                    "name": "ActiveViaEdge",
                    "labels": ["CodeEntity"],
                    "depth": 1,
                    "edges": [
                        {"valid_from": "2026-12-30T12:00:00Z", "valid_to": None},
                    ],
                },
            ]

    retriever = MemoryRetriever(graph_store=UnfilteredGraphStore())
    result = await retriever.query("edge check", target_entity="root", temporal_point=t_12)
    assert "ActiveViaEdge" in result
    assert "ExpiredViaEdge" not in result


@pytest.mark.asyncio
async def test_rendered_context_obeys_hard_cap_and_config_ceiling():
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    dense_chunk = "🚀🔥✨漢語記憶系統café naïve résumé " * 120
    embedder = FakeEmbedder()
    vector_store = FakeVectorStore(
        [
            {
                "id": f"node-{i}",
                "name": f"DenseNode{i}",
                "labels": ["CodeEntity"],
                "score": 1.0 - (i * 0.01),
                "description": dense_chunk,
            }
            for i in range(6)
        ]
    )

    retriever = MemoryRetriever(
        vector_store=vector_store,
        embedder=embedder,
        config=CortexConfig(context_budget_ceiling=2500),
        now_fn=lambda: now,
    )
    packed = await retriever.query("dense unicode", max_tokens=10_000)
    assert packed
    assert "\ufffd" not in packed
    assert _count_tokens(packed) <= HARD_TOKEN_CEILING

    capped_retriever = MemoryRetriever(
        vector_store=vector_store,
        embedder=embedder,
        config=CortexConfig(context_budget_ceiling=120),
        now_fn=lambda: now,
    )
    capped = await capped_retriever.query("dense unicode", max_tokens=2000)
    assert capped
    assert "\ufffd" not in capped
    assert _count_tokens(capped) <= 120


@pytest.mark.asyncio
async def test_empty_result_and_tiny_budget():
    retriever = MemoryRetriever(
        vector_store=FakeVectorStore([]),
        graph_store=FakeGraphStore([]),
        episodic_store=FakeEpisodicStore([]),
        embedder=FakeEmbedder(),
        now_fn=lambda: datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc),
    )

    assert await retriever.query("nothing here") == EMPTY_RESULT_MESSAGE

    tiny = await retriever.query("nothing here", max_tokens=3)
    assert _count_tokens(tiny) <= 3
    assert EMPTY_RESULT_MESSAGE.startswith(tiny)


@pytest.mark.asyncio
async def test_rejects_naive_temporal_point_and_invalid_budgets():
    retriever = MemoryRetriever()

    with pytest.raises(ValueError, match="timezone"):
        await retriever.query("hello", temporal_point=datetime(2026, 12, 30, 12, 0))

    for bad_budget in (0, -1, -50, False, True):
        with pytest.raises(ValueError, match="positive integer"):
            await retriever.query("hello", max_tokens=bad_budget)


@pytest.mark.asyncio
async def test_constructor_validates_depth_and_hit_identities():
    with pytest.raises(ValueError, match="graph_max_depth"):
        MemoryRetriever(graph_max_depth=3)

    bad_vec_retriever = MemoryRetriever(
        embedder=FakeEmbedder(),
        vector_store=FakeVectorStore([{"name": "NoId", "labels": ["CodeEntity"], "score": 0.9}]),
    )
    with pytest.raises(ValueError, match="id"):
        await bad_vec_retriever.query("bad vector hit")

    bad_ep_retriever = MemoryRetriever(
        episodic_store=FakeEpisodicStore([{"summary": "Missing event_id"}]),
    )
    with pytest.raises(ValueError, match="event_id"):
        await bad_ep_retriever.query("bad episodic hit")
