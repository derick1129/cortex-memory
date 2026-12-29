"""Opt-in end-to-end MCP acceptance test against isolated PostgreSQL and Neo4j instances.

Start the Compose topology (or dedicated test containers initialized with
``docker/postgres-init/01-schema.sql``) and pass explicit test store settings:

    docker compose -f docker/docker-compose.yml up -d
    CORTEX_RUN_INTEGRATION=1 \
    CORTEX_TEST_POSTGRES_URL=postgresql://cortex:cortex_secure_password@localhost:5432/cortex_memory \
    CORTEX_TEST_NEO4J_URI=bolt://localhost:7687 \
    CORTEX_TEST_NEO4J_USER=neo4j \
    CORTEX_TEST_NEO4J_PASSWORD=cortex_secure_password \
    uv run pytest tests/integration/test_mcp_memory.py -q

All ``CORTEX_TEST_*`` settings are required explicitly; this module never falls back to
``.env``, ``CORTEX_POSTGRES_URL``, ``CORTEX_NEO4J_*``, or localhost defaults.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from typing import Any, Sequence
from uuid import UUID, uuid4

import asyncpg
from mcp.client.session import ClientSession
from mcp.shared.memory import create_connected_server_and_client_session
from neo4j import AsyncGraphDatabase
import pytest
import pytest_asyncio

from cortex.config import CortexConfig, DEFAULT_EMBEDDING_DIMENSION
from cortex.core.models import (
    EpisodeReconciliation,
    EpisodicEvent,
    GraphNode,
    GraphRelationship,
    ReconciliationAction,
    ReconciliationInstruction,
)
from cortex.engine.token_budgeter import HARD_TOKEN_CEILING, TokenBudgeter
from cortex.mcp.server import create_cortex_mcp_server

EMBEDDING_DIM = DEFAULT_EMBEDDING_DIMENSION
CONSOLIDATION_DEADLINE_SECONDS = 10.0
POLL_INTERVAL_SECONDS = 0.1
REQUIRED_NOTIFY_TRIGGER = "trg_episodic_event_notify"
REQUIRED_ENV_VARS = (
    "CORTEX_TEST_POSTGRES_URL",
    "CORTEX_TEST_NEO4J_URI",
    "CORTEX_TEST_NEO4J_USER",
    "CORTEX_TEST_NEO4J_PASSWORD",
)
_ALLOWED_PG_SCHEMES = ("postgresql://", "postgres://")
_ALLOWED_NEO4J_SCHEMES = (
    "bolt://",
    "bolt+s://",
    "bolt+ssc://",
    "neo4j://",
    "neo4j+s://",
    "neo4j+ssc://",
)

pytestmark = pytest.mark.skipif(
    os.getenv("CORTEX_RUN_INTEGRATION") != "1",
    reason="MCP end-to-end integration tests are opt-in (set CORTEX_RUN_INTEGRATION=1)",
)


@dataclass(frozen=True)
class _TestStoreSettings:
    postgres_url: str
    neo4j_uri: str
    neo4j_user: str
    neo4j_password: str


def _load_test_store_settings() -> _TestStoreSettings:
    values: dict[str, str] = {}
    missing: list[str] = []
    for name in REQUIRED_ENV_VARS:
        raw = os.getenv(name)
        cleaned = raw.strip() if raw is not None else ""
        if not cleaned:
            missing.append(name)
        else:
            values[name] = cleaned

    if missing:
        pytest.skip(
            "Explicit isolated test store configuration required; missing: "
            f"{', '.join(missing)}. Refusing to access default or existing stores."
        )

    pg_url = values["CORTEX_TEST_POSTGRES_URL"]
    neo4j_uri = values["CORTEX_TEST_NEO4J_URI"]
    if not pg_url.startswith(_ALLOWED_PG_SCHEMES):
        pytest.fail(
            f"CORTEX_TEST_POSTGRES_URL must start with one of {_ALLOWED_PG_SCHEMES}, got {pg_url!r}."
        )
    if not neo4j_uri.startswith(_ALLOWED_NEO4J_SCHEMES):
        pytest.fail(
            f"CORTEX_TEST_NEO4J_URI must start with one of {_ALLOWED_NEO4J_SCHEMES}, got {neo4j_uri!r}."
        )

    return _TestStoreSettings(
        postgres_url=pg_url,
        neo4j_uri=neo4j_uri,
        neo4j_user=values["CORTEX_TEST_NEO4J_USER"],
        neo4j_password=values["CORTEX_TEST_NEO4J_PASSWORD"],
    )


def _basis_vector(axis: int, dim: int = EMBEDDING_DIM) -> list[float]:
    vec = [0.0] * dim
    vec[axis] = 1.0
    return vec


class DeterministicEmbedder:
    """Deterministic local embedder with zero model downloads or network calls."""

    def __init__(
        self,
        primary_terms: Sequence[str],
        legacy_terms: Sequence[str] = (),
        *,
        dimension: int = EMBEDDING_DIM,
    ) -> None:
        self._model_name = f"test/deterministic-{dimension}"
        self._dimension = dimension
        self._primary_terms = tuple(term.lower() for term in primary_terms)
        self._legacy_terms = tuple(term.lower() for term in legacy_terms)
        self.calls: list[list[str]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        batch = list(texts)
        self.calls.append(batch)
        vectors: list[list[float]] = []
        for text in batch:
            lowered = text.lower()
            if any(term in lowered for term in self._primary_terms):
                vectors.append(_basis_vector(0, self._dimension))
            elif any(term in lowered for term in self._legacy_terms):
                vectors.append(_basis_vector(1, self._dimension))
            else:
                vectors.append(_basis_vector(2, self._dimension))
        return vectors


class DeterministicReflectionProvider:
    """Deterministic reflection provider scoped strictly to one fixture session."""

    def __init__(
        self,
        *,
        session_id: str,
        entity_a: str,
        name_a: str,
        entity_b: str,
        name_b: str,
        entity_c: str,
        name_c: str,
    ) -> None:
        self.session_id = session_id
        self.entity_a = entity_a
        self.name_a = name_a
        self.entity_b = entity_b
        self.name_b = name_b
        self.entity_c = entity_c
        self.name_c = name_c
        self.batches: list[list[UUID]] = []
        self.seen_event_ids: list[UUID] = []
        self.emitted_node_ids: set[str] = set()

    async def reflect(self, episodes: Sequence[EpisodicEvent]) -> list[EpisodeReconciliation]:
        batch_ids = [ep.event_id for ep in episodes]
        self.batches.append(batch_ids)
        reconciliations: list[EpisodeReconciliation] = []

        for ep in episodes:
            if ep.session_id != self.session_id:
                raise AssertionError(
                    f"Isolated test DB received unexpected foreign session {ep.session_id!r}; "
                    f"expected only {self.session_id!r}."
                )
            self.seen_event_ids.append(ep.event_id)
            step = ep.payload.get("step")

            if step == "failure":
                reconciliations.append(
                    EpisodeReconciliation(
                        event_id=ep.event_id,
                        instructions=[
                            ReconciliationInstruction(
                                action=ReconciliationAction.NOOP,
                                target_type="NODE",
                                reasoning="Retain failed attempt in Tier 2 episodic storage.",
                            )
                        ],
                    )
                )
                continue

            if step == "add_dependency_ab":
                self.emitted_node_ids.update((self.entity_a, self.entity_b))
                reconciliations.append(
                    EpisodeReconciliation(
                        event_id=ep.event_id,
                        instructions=[
                            ReconciliationInstruction(
                                action=ReconciliationAction.ADD,
                                target_type="NODE",
                                node_data=GraphNode(
                                    id=self.entity_a,
                                    name=self.name_a,
                                    labels=["CodeEntity"],
                                    properties={"description": f"Service module {self.name_a}"},
                                ),
                                reasoning=f"Add service entity {self.name_a}",
                            ),
                            ReconciliationInstruction(
                                action=ReconciliationAction.ADD,
                                target_type="NODE",
                                node_data=GraphNode(
                                    id=self.entity_b,
                                    name=self.name_b,
                                    labels=["CodeEntity"],
                                    properties={"description": f"Legacy dependency {self.name_b}"},
                                ),
                                reasoning=f"Add legacy dependency {self.name_b}",
                            ),
                            ReconciliationInstruction(
                                action=ReconciliationAction.ADD,
                                target_type="RELATIONSHIP",
                                relationship_data=GraphRelationship(
                                    source_id=self.entity_a,
                                    target_id=self.entity_b,
                                    rel_type="DEPENDS_ON",
                                    confidence=0.9,
                                    properties={"call_pattern": "legacy_adapter()"},
                                ),
                                reasoning=f"{self.name_a} initially depends on {self.name_b}",
                            ),
                        ],
                    )
                )
                continue

            if step == "refactor_to_ac":
                decision_id = f"decision:{ep.event_id}"
                self.emitted_node_ids.update((self.entity_c, decision_id))
                reconciliations.append(
                    EpisodeReconciliation(
                        event_id=ep.event_id,
                        instructions=[
                            ReconciliationInstruction(
                                action=ReconciliationAction.ADD,
                                target_type="NODE",
                                node_data=GraphNode(
                                    id=self.entity_c,
                                    name=self.name_c,
                                    labels=["CodeEntity"],
                                    properties={"description": f"Refactored dependency {self.name_c}"},
                                ),
                                reasoning=f"Add replacement dependency {self.name_c}",
                            ),
                            ReconciliationInstruction(
                                action=ReconciliationAction.ADD,
                                target_type="NODE",
                                node_data=GraphNode(
                                    id=decision_id,
                                    name="Refactor adapter decision",
                                    labels=["ArchitecturalDecision"],
                                    properties={
                                        "content": "Use the modern adapter for all new calls.",
                                        "rationale": "The legacy adapter no longer supports retries.",
                                    },
                                ),
                                reasoning="Preserve the migration decision for semantic recall.",
                            ),
                            ReconciliationInstruction(
                                action=ReconciliationAction.DELETE,
                                target_type="RELATIONSHIP",
                                source_id=self.entity_a,
                                target_id=self.entity_b,
                                rel_type="DEPENDS_ON",
                                reasoning=f"Invalidate {self.name_a} -> {self.name_b} after refactor",
                            ),
                            ReconciliationInstruction(
                                action=ReconciliationAction.ADD,
                                target_type="RELATIONSHIP",
                                relationship_data=GraphRelationship(
                                    source_id=self.entity_a,
                                    target_id=self.entity_c,
                                    rel_type="DEPENDS_ON",
                                    confidence=0.95,
                                    properties={"call_pattern": "refactored_adapter()"},
                                ),
                                reasoning=f"{self.name_a} now depends on {self.name_c}",
                            ),
                        ],
                    )
                )
                continue

            raise AssertionError(f"Unexpected episode step in fixture session: {step!r}")

        return reconciliations


def _extract_tool_payload(result: Any) -> Any:
    if result.isError:
        details = [getattr(item, "text", repr(item)) for item in (result.content or [])]
        raise AssertionError(f"MCP tool call returned error: {'; '.join(details)}")
    structured = getattr(result, "structuredContent", None)
    if isinstance(structured, dict) and "result" in structured:
        return structured["result"]
    content = getattr(result, "content", None) or []
    if len(content) == 1 and hasattr(content[0], "text"):
        return content[0].text
    return structured if structured is not None else content


async def _call_tool_json(
    client: ClientSession,
    name: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    raw = _extract_tool_payload(await client.call_tool(name, arguments))
    if isinstance(raw, str):
        raw = json.loads(raw)
    assert isinstance(raw, dict), f"Expected dict result from {name}, got {type(raw).__name__}: {raw!r}"
    return raw


async def _call_tool_text(
    client: ClientSession,
    name: str,
    arguments: dict[str, Any],
) -> str:
    raw = _extract_tool_payload(await client.call_tool(name, arguments))
    assert isinstance(raw, str), f"Expected str result from {name}, got {type(raw).__name__}: {raw!r}"
    return raw


async def _wait_for_consolidation(
    pg_conn: asyncpg.Connection,
    event_ids: Sequence[UUID],
    *,
    timeout_seconds: float = CONSOLIDATION_DEADLINE_SECONDS,
) -> dict[UUID, datetime]:
    deadline = asyncio.get_running_loop().time() + timeout_seconds
    expected = list(event_ids)
    while True:
        rows = await pg_conn.fetch(
            """
            SELECT event_id, valid_time, consolidated, consolidated_at
            FROM episodic_events
            WHERE event_id = ANY($1::uuid[])
            """,
            expected,
        )
        by_id = {row["event_id"]: row for row in rows}
        if len(by_id) == len(expected) and all(
            bool(row["consolidated"]) and row["consolidated_at"] is not None
            for row in by_id.values()
        ):
            return {event_id: by_id[event_id]["valid_time"] for event_id in expected}

        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            status = {
                str(eid): (
                    None
                    if eid not in by_id
                    else {
                        "consolidated": bool(by_id[eid]["consolidated"]),
                        "consolidated_at": by_id[eid]["consolidated_at"],
                    }
                )
                for eid in expected
            }
            raise AssertionError(
                f"Automatic consolidation did not complete within {timeout_seconds:.1f}s: {status}"
            )
        await asyncio.sleep(min(POLL_INTERVAL_SECONDS, remaining))


@dataclass
class _FixtureContext:
    session_id: str
    entity_a: str
    name_a: str
    entity_b: str
    name_b: str
    entity_c: str
    name_c: str
    pg_conn: asyncpg.Connection
    config: CortexConfig
    reflection: DeterministicReflectionProvider
    embedder: DeterministicEmbedder
    tracked_event_ids: list[UUID]
    tracked_node_ids: set[str]


@pytest_asyncio.fixture
async def mcp_fixture():
    settings = _load_test_store_settings()
    run_id = uuid4().hex[:10]
    session_id = f"mcp_accept_{run_id}"
    name_a = f"service_a_{run_id}.py"
    name_b = f"legacy_b_{run_id}.py"
    name_c = f"modern_c_{run_id}.py"
    entity_a = f"src/{name_a}"
    entity_b = f"src/{name_b}"
    entity_c = f"src/{name_c}"

    pg_conn = await asyncpg.connect(settings.postgres_url)
    neo4j_driver = AsyncGraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )
    tracked_event_ids: list[UUID] = []
    tracked_node_ids: set[str] = {entity_a, entity_b, entity_c}
    reflection = DeterministicReflectionProvider(
        session_id=session_id,
        entity_a=entity_a,
        name_a=name_a,
        entity_b=entity_b,
        name_b=name_b,
        entity_c=entity_c,
        name_c=name_c,
    )
    embedder = DeterministicEmbedder(
        primary_terms=(name_a, name_c, entity_a, entity_c, "refactor"),
        legacy_terms=(name_b, entity_b),
        dimension=EMBEDDING_DIM,
    )
    config = CortexConfig(
        _env_file=None,
        postgres_url=settings.postgres_url,
        neo4j_uri=settings.neo4j_uri,
        neo4j_user=settings.neo4j_user,
        neo4j_password=settings.neo4j_password,
        llm_provider="disabled",
        embedding_dimension=EMBEDDING_DIM,
    )

    try:
        has_table = await pg_conn.fetchval(
            "SELECT to_regclass('public.episodic_events') IS NOT NULL"
        )
        if not has_table:
            pytest.fail(
                "Test PostgreSQL DB is missing episodic_events table. "
                "Initialize it with docker/postgres-init/01-schema.sql."
            )
        has_trigger = await pg_conn.fetchval(
            """
            SELECT EXISTS (
                SELECT 1
                FROM pg_trigger
                WHERE tgname = $1
                  AND tgrelid = 'episodic_events'::regclass
                  AND tgenabled <> 'D'
            )
            """,
            REQUIRED_NOTIFY_TRIGGER,
        )
        if not has_trigger:
            pytest.fail(
                f"Test PostgreSQL DB is missing enabled trigger {REQUIRED_NOTIFY_TRIGGER!r} "
                "on episodic_events. Initialize it with docker/postgres-init/01-schema.sql."
            )

        await neo4j_driver.verify_connectivity()

        yield _FixtureContext(
            session_id=session_id,
            entity_a=entity_a,
            name_a=name_a,
            entity_b=entity_b,
            name_b=name_b,
            entity_c=entity_c,
            name_c=name_c,
            pg_conn=pg_conn,
            config=config,
            reflection=reflection,
            embedder=embedder,
            tracked_event_ids=tracked_event_ids,
            tracked_node_ids=tracked_node_ids,
        )
    finally:
        all_event_ids = list(dict.fromkeys([*tracked_event_ids, *reflection.seen_event_ids]))
        all_node_ids = sorted(tracked_node_ids | reflection.emitted_node_ids)
        try:
            if all_node_ids:
                async with neo4j_driver.session() as neo_session:
                    res = await neo_session.run(
                        "MATCH (n) WHERE n.id IN $ids DETACH DELETE n",
                        ids=all_node_ids,
                    )
                    await res.consume()
            if all_event_ids:
                async with neo4j_driver.session() as neo_session:
                    res = await neo_session.run(
                        "MATCH (rc:EpisodeReceipt) WHERE rc.event_id IN $ids DELETE rc",
                        ids=[str(eid) for eid in all_event_ids],
                    )
                    await res.consume()
        finally:
            try:
                if all_event_ids:
                    await pg_conn.execute(
                        "DELETE FROM episodic_events WHERE event_id = ANY($1::uuid[]) OR session_id = $2",
                        all_event_ids,
                        session_id,
                    )
                else:
                    await pg_conn.execute(
                        "DELETE FROM episodic_events WHERE session_id = $1",
                        session_id,
                    )
            finally:
                try:
                    await pg_conn.close()
                finally:
                    await neo4j_driver.close()


@pytest.mark.asyncio
async def test_record_event_is_automatically_recalled(mcp_fixture: _FixtureContext):
    fx = mcp_fixture
    run_tag = fx.session_id.removeprefix("mcp_accept_")
    failure_error = f"LegacyAdapterTimeout_{run_tag}: connection reset on upstream call"
    failure_remedy = f"Switch {fx.name_a} to refactored_adapter_{run_tag}"
    scratchpad_goal = f"LIVE_SCRATCHPAD_GOAL_{run_tag}"

    server = create_cortex_mcp_server(
        config=fx.config,
        reflection_provider=fx.reflection,
        embedder=fx.embedder,
    )

    async with create_connected_server_and_client_session(server, raise_exceptions=True) as client:
        listed = await client.list_tools()
        tool_names = {tool.name for tool in listed.tools}
        assert {
            "cortex_record_event",
            "cortex_update_scratchpad",
            "cortex_query_memory",
        }.issubset(tool_names)

        # Seed Tier 1 live scratchpad so we verify live recall includes it and historical omits it.
        scratchpad_res = await _call_tool_json(
            client,
            "cortex_update_scratchpad",
            {
                "session_id": fx.session_id,
                "active_goal": scratchpad_goal,
                "notes": "Tracking active service dependency",
            },
        )
        assert scratchpad_res == {"status": "UPDATED", "session_id": fx.session_id}

        # 1. Record a failed attempt on entity A.
        fail_res = await _call_tool_json(
            client,
            "cortex_record_event",
            {
                "session_id": fx.session_id,
                "turn_index": 1,
                "event_type": "test_failure",
                "target_entity": fx.entity_a,
                "outcome_status": "FAILED",
                "payload": {
                    "step": "failure",
                    "stderr": failure_error,
                    "remedy": failure_remedy,
                },
            },
        )
        fail_id = UUID(fail_res["event_id"])
        fx.tracked_event_ids.append(fail_id)

        # 2. Record initial dependency A -> B.
        ab_res = await _call_tool_json(
            client,
            "cortex_record_event",
            {
                "session_id": fx.session_id,
                "turn_index": 2,
                "event_type": "file_edit",
                "target_entity": fx.entity_a,
                "outcome_status": "SUCCESS",
                "payload": {
                    "step": "add_dependency_ab",
                    "summary": f"Wire {fx.name_a} to {fx.name_b}",
                },
            },
        )
        ab_id = UUID(ab_res["event_id"])
        fx.tracked_event_ids.append(ab_id)

        # Wait for the automatic worker to consolidate the first two events before recording A -> C.
        first_times = await _wait_for_consolidation(fx.pg_conn, [fail_id, ab_id])
        await asyncio.sleep(0.05)
        t_before_refactor = datetime.now(timezone.utc)
        await asyncio.sleep(0.05)

        # 3. Record the refactor replacing A -> B with A -> C.
        ac_res = await _call_tool_json(
            client,
            "cortex_record_event",
            {
                "session_id": fx.session_id,
                "turn_index": 3,
                "event_type": "file_edit",
                "target_entity": fx.entity_a,
                "outcome_status": "SUCCESS",
                "payload": {
                    "step": "refactor_to_ac",
                    "summary": f"Refactor {fx.name_a} from {fx.name_b} to {fx.name_c}",
                },
            },
        )
        ac_id = UUID(ac_res["event_id"])
        fx.tracked_event_ids.append(ac_id)

        # Wait for automatic completion of all three episodes without calling cortex_force_consolidation.
        all_times = await _wait_for_consolidation(fx.pg_conn, [fail_id, ab_id, ac_id])
        assert max(first_times[fail_id], first_times[ab_id]) <= t_before_refactor < all_times[ac_id]
        assert {fail_id, ab_id, ac_id}.issubset(set(fx.reflection.seen_event_ids))

        # Live recall: sees current dependency C, stored failure, live scratchpad, and respects budget.
        live_cap = 500
        live_recall = await _call_tool_text(
            client,
            "cortex_query_memory",
            {
                "query": f"refactor {fx.name_a}",
                "session_id": fx.session_id,
                "target_entity": fx.entity_a,
                "max_tokens": live_cap,
            },
        )
        assert fx.name_c in live_recall
        assert "Use the modern adapter for all new calls." in live_recall
        assert "The legacy adapter no longer supports retries." in live_recall
        assert failure_error in live_recall
        assert failure_remedy in live_recall
        assert scratchpad_goal in live_recall
        assert fx.embedder.calls, "Live recall should embed the query for Tier 3 vector search"
        assert TokenBudgeter(max_tokens=live_cap).estimate_tokens(live_recall) <= live_cap

        # Historical recall before the refactor: sees B and failure, omits C, scratchpad, and live vector call.
        embed_calls_before_hist = len(fx.embedder.calls)
        hist_cap = 500
        historical_recall = await _call_tool_text(
            client,
            "cortex_query_memory",
            {
                "query": failure_error,
                "session_id": fx.session_id,
                "target_entity": fx.entity_a,
                "max_tokens": hist_cap,
                "temporal_point": t_before_refactor.isoformat(),
            },
        )
        assert fx.name_b in historical_recall
        assert fx.name_c not in historical_recall
        assert scratchpad_goal not in historical_recall
        assert failure_error in historical_recall
        assert failure_remedy in historical_recall
        assert len(fx.embedder.calls) == embed_calls_before_hist
        assert TokenBudgeter(max_tokens=hist_cap).estimate_tokens(historical_recall) <= hist_cap

        # Query a point after the refactor without ranking current semantic matches.
        after_recall = await _call_tool_text(
            client,
            "cortex_query_memory",
            {
                "query": failure_error,
                "session_id": fx.session_id,
                "target_entity": fx.entity_a,
                "max_tokens": hist_cap,
                "temporal_point": datetime.now(timezone.utc).isoformat(),
            },
        )
        assert fx.name_c in after_recall
        assert fx.name_b not in after_recall

        # Tight token cap is enforced exactly over the MCP wire.
        tight_cap = 40
        tight_recall = await _call_tool_text(
            client,
            "cortex_query_memory",
            {
                "query": f"refactor {fx.name_a}",
                "session_id": fx.session_id,
                "target_entity": fx.entity_a,
                "max_tokens": tight_cap,
            },
        )
        assert tight_recall.strip()
        assert TokenBudgeter(max_tokens=tight_cap).estimate_tokens(tight_recall) <= tight_cap

        # Hard ceiling is enforced even when caller requests above HARD_TOKEN_CEILING.
        await _call_tool_json(
            client,
            "cortex_update_scratchpad",
            {
                "session_id": fx.session_id,
                "active_goal": scratchpad_goal,
                "notes": " ".join(["constraint"] * 3500),
            },
        )
        capped_recall = await _call_tool_text(
            client,
            "cortex_query_memory",
            {
                "query": f"refactor {fx.name_a}",
                "session_id": fx.session_id,
                "target_entity": fx.entity_a,
                "max_tokens": HARD_TOKEN_CEILING + 1000,
            },
        )
        assert TokenBudgeter(max_tokens=HARD_TOKEN_CEILING).estimate_tokens(capped_recall) <= HARD_TOKEN_CEILING
