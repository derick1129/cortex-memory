"""Opt-in live Neo4j 5.26 integration tests for vector index upgrade, backfill, and dual-index search.

Run only against an isolated disposable test Neo4j instance:
    CORTEX_RUN_INTEGRATION=1 CORTEX_TEST_NEO4J_DISPOSABLE=1 \
    CORTEX_TEST_NEO4J_URI=bolt://localhost:7687 \
    CORTEX_TEST_NEO4J_USER=neo4j \
    CORTEX_TEST_NEO4J_PASSWORD=cortex_secure_password \
    uv run pytest tests/integration/test_neo4j_vectors_integration.py -q
"""

from __future__ import annotations

import os
from typing import Sequence
from uuid import uuid4

import pytest
import pytest_asyncio

from cortex.storage.neo4j_store import (
    DECISION_VECTOR_INDEX,
    ENTITY_VECTOR_INDEX,
    Neo4jGraphStore,
)

DEFAULT_TEST_NEO4J_USER = "neo4j"
DEFAULT_TEST_NEO4J_PASSWORD = "cortex_secure_password"

pytestmark = pytest.mark.skipif(
    os.getenv("CORTEX_RUN_INTEGRATION") != "1",
    reason="Neo4j integration tests are opt-in (set CORTEX_RUN_INTEGRATION=1)",
)


def _neo4j_settings() -> tuple[str, str, str]:
    uri = os.getenv("CORTEX_TEST_NEO4J_URI")
    if os.getenv("CORTEX_TEST_NEO4J_DISPOSABLE") != "1" or not uri:
        pytest.skip("Set CORTEX_TEST_NEO4J_DISPOSABLE=1 and an explicit disposable Neo4j URI to rebuild indexes")
    user = os.getenv("CORTEX_TEST_NEO4J_USER") or os.getenv("CORTEX_NEO4J_USER") or DEFAULT_TEST_NEO4J_USER
    password = (
        os.getenv("CORTEX_TEST_NEO4J_PASSWORD")
        or os.getenv("CORTEX_NEO4J_PASSWORD")
        or DEFAULT_TEST_NEO4J_PASSWORD
    )
    return uri, user, password


class _FakeEmbedder:
    model_name = "test/deterministic-384"
    dimension = 384

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lowered = text.lower()
            v = [0.0] * self.dimension
            if "auth" in lowered or "jwt" in lowered:
                v[0] = 1.0
            if "decision" in lowered or "stateless" in lowered:
                v[1] = 1.0
            if v[0] == 0.0 and v[1] == 0.0:
                v[2] = 1.0
            vectors.append(v)
        return vectors


@pytest_asyncio.fixture
async def live_neo4j_fixture():
    uri, user, password = _neo4j_settings()
    store = Neo4jGraphStore(uri=uri, user=user, password=password, embedding_dim=384)
    prefix = f"__cortex_vec_test_{uuid4().hex[:12]}__"
    extra_index = f"test_unrelated_vec_{uuid4().hex[:8]}"
    extra_label = f"TestVecLabel_{uuid4().hex[:8]}"

    await store.connect()
    try:
        yield store, prefix, extra_index, extra_label
    finally:
        if store._driver is not None:
            async with store._driver.session() as session:
                res = await session.run(
                    "MATCH (n) WHERE n.id STARTS WITH $prefix DETACH DELETE n",
                    prefix=prefix,
                )
                await res.consume()
                res = await session.run(f"DROP INDEX {extra_index} IF EXISTS")
                await res.consume()
        await store.disconnect()


@pytest.mark.asyncio
async def test_backfill_upgrades_legacy_index_and_searches_both_indexes(live_neo4j_fixture):
    store, prefix, extra_index, extra_label = live_neo4j_fixture
    entity_id = f"{prefix}entity:auth"
    decision_id = f"{prefix}decision:jwt"
    extra_node_id = f"{prefix}extra:1"

    assert store._driver is not None
    async with store._driver.session() as session:
        # Simulate legacy 1536-dim Cortex indexes plus an unrelated vector index.
        for idx_name, label in (
            (ENTITY_VECTOR_INDEX, "CodeEntity"),
            (DECISION_VECTOR_INDEX, "ArchitecturalDecision"),
            (extra_index, extra_label),
        ):
            r = await session.run(f"DROP INDEX {idx_name} IF EXISTS")
            await r.consume()
            dim = 1536 if idx_name in (ENTITY_VECTOR_INDEX, DECISION_VECTOR_INDEX) else 4
            r = await session.run(
                f"""
                CREATE VECTOR INDEX {idx_name} IF NOT EXISTS
                FOR (n:{label}) ON (n.embedding)
                OPTIONS {{indexConfig: {{
                  `vector.dimensions`: {dim},
                  `vector.similarity_function`: 'cosine'
                }}}}
                """
            )
            await r.consume()
            r = await session.run("CALL db.awaitIndex($name, 60)", name=idx_name)
            await r.consume()

        # Seed unembedded entity, unembedded decision, and an unrelated node.
        r = await session.run(
            """
            CREATE (:CodeEntity {id: $entity_id, name: 'auth_service.py', description: 'JWT auth handler'}),
                   (:ArchitecturalDecision {id: $decision_id, name: 'JWT Decision', content: 'Use stateless JWT auth'}),
                   (:""" + extra_label + """ {id: $extra_node_id, name: 'extra', embedding: [1.0, 0.0, 0.0, 0.0]})
            """,
            entity_id=entity_id,
            decision_id=decision_id,
            extra_node_id=extra_node_id,
        )
        await r.consume()

    # Upgrade legacy indexes to 384 without dropping facts or touching unrelated index.
    report = await store.initialize_schema(timeout_seconds=60.0)
    assert sorted(report["rebuilt"]) == sorted([ENTITY_VECTOR_INDEX, DECISION_VECTOR_INDEX])

    async with store._driver.session() as session:
        idx_rows = await (
            await session.run(
                "SHOW VECTOR INDEXES YIELD name, state, options WHERE name IN $names",
                names=[ENTITY_VECTOR_INDEX, DECISION_VECTOR_INDEX, extra_index],
            )
        ).data()
    by_name = {row["name"]: row for row in idx_rows}
    assert by_name[ENTITY_VECTOR_INDEX]["state"] == "ONLINE"
    assert by_name[ENTITY_VECTOR_INDEX]["options"]["indexConfig"]["vector.dimensions"] == 384
    assert by_name[DECISION_VECTOR_INDEX]["state"] == "ONLINE"
    assert by_name[DECISION_VECTOR_INDEX]["options"]["indexConfig"]["vector.dimensions"] == 384
    assert by_name[extra_index]["options"]["indexConfig"]["vector.dimensions"] == 4

    # Backfill missing vectors using deterministic fake embedder (no model download).
    embedder = _FakeEmbedder()
    first_count = await store.backfill_embeddings(embedder, batch_size=10)
    assert first_count >= 2

    async with store._driver.session() as session:
        node_rows = await (
            await session.run(
                """
                MATCH (n)
                WHERE n.id IN [$entity_id, $decision_id]
                RETURN n.id AS id, n.embedding_model AS model, size(n.embedding) AS dim
                """,
                entity_id=entity_id,
                decision_id=decision_id,
            )
        ).data()
    assert len(node_rows) == 2
    assert all(r["model"] == embedder.model_name and r["dim"] == 384 for r in node_rows)

    # Second backfill updates zero rows.
    second_count = await store.backfill_embeddings(embedder, batch_size=10)
    assert second_count == 0

    # Dual-index search finds both seeded nodes and orders reproducibly.
    query_vec = [0.0] * 384
    query_vec[0] = 1.0
    query_vec[1] = 1.0
    hits_a = await store.vector_search(query_vec, top_k=15)
    hits_b = await store.vector_search(query_vec, top_k=15)
    assert hits_a == hits_b

    found_ids = {hit["id"] for hit in hits_a}
    assert entity_id in found_ids
    assert decision_id in found_ids
