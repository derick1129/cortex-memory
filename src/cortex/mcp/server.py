import asyncio
import contextlib
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
from typing import Any, AsyncIterator, Dict, List, Optional
import asyncpg
from mcp.server.fastmcp import FastMCP

from cortex.config import CortexConfig
from cortex.core.hashing import compute_content_hash
from cortex.core.models import EpisodicEvent, EventType, OutcomeStatus
from cortex.engine.consolidation_daemon import ConsolidationDaemon
from cortex.engine.consolidation_worker import ConsolidationWorker
from cortex.engine.embeddings import Embedder, build_embedder, prepare_embedder
from cortex.engine.reflection import ReflectionProvider
from cortex.engine.retrieval import DEFAULT_MAX_TOKENS, MemoryRetriever
from cortex.engine.working_memory import WorkingMemoryManager
from cortex.storage.neo4j_store import Neo4jGraphStore, postgres_advisory_lock
from cortex.storage.postgres_store import PostgresEpisodicStore

CONSOLIDATION_TELEMETRY_URI = "cortex://telemetry/consolidation"
CONSOLIDATION_TELEMETRY_TEMPLATE = "cortex://telemetry/consolidation/{session_id}"


def _parse_temporal_point(temporal_point: Optional[str]) -> Optional[datetime]:
    """Parse an optional timezone-aware ISO 8601 timestamp into UTC."""
    if temporal_point is None:
        return None
    if not isinstance(temporal_point, str) or not temporal_point.strip():
        raise ValueError(
            "temporal_point must be a valid ISO 8601 timestamp with an explicit timezone offset."
        )
    try:
        parsed = datetime.fromisoformat(temporal_point.strip())
    except ValueError as exc:
        raise ValueError(
            f"temporal_point must be a valid ISO 8601 timestamp with an explicit timezone offset, got {temporal_point!r}."
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("temporal_point must include an explicit timezone offset.")
    return parsed.astimezone(timezone.utc)


async def _initialize_memory_schema(
    postgres_url: str, graph_store: Neo4jGraphStore, embedder: Embedder,
) -> None:
    await prepare_embedder(embedder)
    connection = await asyncpg.connect(postgres_url, timeout=10)
    try:
        async with postgres_advisory_lock(connection):
            await graph_store.initialize_schema()
            await graph_store.backfill_embeddings(embedder)
    finally:
        await connection.close(timeout=10)


def create_cortex_mcp_server(
    config: Optional[CortexConfig] = None,
    reflection_provider: Optional[ReflectionProvider] = None,
    embedder: Optional[Embedder] = None,
) -> FastMCP:
    cfg = config or CortexConfig()

    pg_store = PostgresEpisodicStore(cfg.postgres_url)
    neo4j_store = Neo4jGraphStore(
        cfg.neo4j_uri, cfg.neo4j_user, cfg.neo4j_password, embedding_dim=cfg.embedding_dimension,
    )
    wm_manager = WorkingMemoryManager(cfg)
    shared_embedder: Embedder = embedder if embedder is not None else build_embedder(cfg)
    retriever = MemoryRetriever(
        vector_store=neo4j_store,
        graph_store=neo4j_store,
        episodic_store=pg_store,
        embedder=shared_embedder,
        working_memory=wm_manager,
        config=cfg,
    )
    daemon = ConsolidationDaemon(
        pg_store,
        neo4j_store,
        cfg,
        reflection_provider=reflection_provider,
        embedder=shared_embedder,
    )
    schema_lock = asyncio.Lock()
    schema_ready = False

    async def _prepare_memory_stores() -> None:
        nonlocal schema_ready
        async with schema_lock:
            await pg_store.connect()
            await neo4j_store.connect()
            if not schema_ready:
                await _initialize_memory_schema(cfg.postgres_url, neo4j_store, shared_embedder)
                schema_ready = True

    async def _run_worker_cycle(limit: int = 25) -> int:
        return await daemon.run_cycle(limit=limit)

    worker = ConsolidationWorker(cfg.postgres_url, _run_worker_cycle)

    @asynccontextmanager
    async def lifespan(_app: FastMCP) -> AsyncIterator[None]:
        nonlocal schema_ready
        worker_task: Optional[asyncio.Task[None]] = None
        try:
            if daemon.reflection_provider is not None:
                await _prepare_memory_stores()
                worker_task = asyncio.create_task(
                    worker.serve(),
                    name="cortex-consolidation-worker",
                )
            yield
        finally:
            try:
                if worker_task is not None:
                    worker_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await worker_task
            finally:
                schema_ready = False
                try:
                    await pg_store.disconnect()
                finally:
                    await neo4j_store.disconnect()

    mcp = FastMCP("cortex-memory", lifespan=lifespan)

    @mcp.tool()
    async def cortex_record_event(
        session_id: str,
        turn_index: int,
        event_type: str,
        payload: Dict[str, Any],
        outcome_status: str,
        target_entity: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Hot-path non-blocking episodic event logging."""
        event = EpisodicEvent(
            session_id=session_id,
            turn_index=turn_index,
            event_type=EventType(event_type),
            payload=payload,
            outcome_status=OutcomeStatus(outcome_status),
            target_entity=target_entity,
        )
        await pg_store.connect()
        event_id, content_hash = await pg_store.record_event(event)
        loop_count = await pg_store.check_repetitive_loop(session_id, content_hash)
        return {
            "event_id": str(event_id),
            "content_hash": content_hash,
            "repetitive_loop_detected": loop_count > 1,
            "occurrence_count": loop_count,
        }

    @mcp.tool()
    async def cortex_check_error_loop(session_id: str, error_output: str) -> Dict[str, Any]:
        """Checks if identical error stack trace has occurred previously."""
        await pg_store.connect()
        content_hash = compute_content_hash(error_output)
        count = await pg_store.check_repetitive_loop(session_id, content_hash)
        return {
            "loop_detected": count > 1,
            "occurrence_count": count,
            "content_hash": content_hash,
        }

    @mcp.tool()
    def cortex_update_scratchpad(
        session_id: str,
        active_goal: Optional[str] = None,
        current_hypothesis: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Updates Tier 1 transient working memory scratchpad."""
        state = wm_manager.update_scratchpad(
            session_id=session_id,
            active_goal=active_goal,
            current_hypothesis=current_hypothesis,
            notes=notes,
        )
        return {"status": "UPDATED", "session_id": state.session_id}

    @mcp.tool()
    async def cortex_query_memory(
        query: str,
        session_id: Optional[str] = None,
        target_entity: Optional[str] = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temporal_point: Optional[str] = None,
    ) -> str:
        """Hybrid 4-tier retrieval returning synthesized, token-budgeted context.

        Vector hits represent current node content and are included only for
        live queries (when temporal_point is omitted). When an explicit
        timezone-aware ISO 8601 temporal_point is supplied, live vector hits
        and the session scratchpad are omitted and only temporally verified
        graph and episodic evidence are returned.
        """
        parsed_temporal_point = _parse_temporal_point(temporal_point)
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
            raise ValueError(f"max_tokens must be a positive integer, got {max_tokens!r}")

        has_query = bool(query.strip())
        has_target = bool(target_entity and target_entity.strip())
        is_historical = parsed_temporal_point is not None

        if not is_historical and has_query:
            await _prepare_memory_stores()
        else:
            if has_target:
                await neo4j_store.connect()
            if has_query or has_target:
                await pg_store.connect()

        return await retriever.query(
            query=query,
            session_id=session_id,
            target_entity=target_entity,
            max_tokens=max_tokens,
            temporal_point=parsed_temporal_point,
        )

    @mcp.tool()
    async def cortex_inspect_graph(entity_id: str) -> List[Dict[str, Any]]:
        """Queries bi-temporal knowledge graph dependencies for a code entity."""
        await neo4j_store.connect()
        return await neo4j_store.inspect_graph(entity_id)

    @mcp.tool()
    async def cortex_force_consolidation(
        limit: int = 25,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Manually forces background sleep-cycle consolidation."""
        await _prepare_memory_stores()
        result = await daemon.consolidate_batch(limit=limit, session_id=session_id)
        return {
            "consolidated_count": result.events_consolidated,
            "events_consolidated": result.events_consolidated,
            "graph_mutations": result.graph_mutations,
        }

    async def _build_consolidation_telemetry(session_id: Optional[str] = None) -> str:
        clean_session_id: Optional[str] = None
        if session_id is not None:
            clean_session_id = session_id.strip()
            if not clean_session_id:
                raise ValueError("session_id must be a non-empty string.")
        pending_episodes: Optional[int] = None
        pending_query_failed = False
        pending_scope = "session" if clean_session_id is not None else "process"
        if pg_store.is_connected:
            try:
                pending_episodes = await pg_store.count_unconsolidated(session_id=clean_session_id)
            except Exception:
                pending_episodes = None
                pending_query_failed = True
        snapshot = daemon.telemetry.snapshot(
            pending_episodes=pending_episodes,
            pending_scope=pending_scope,
            pending_query_failed=pending_query_failed,
            session_id=clean_session_id,
        )
        return json.dumps(snapshot, sort_keys=True)

    @mcp.resource(
        CONSOLIDATION_TELEMETRY_URI,
        name="consolidation_telemetry",
        description="Read-only process-scoped consolidation provider usage and pending status (no payloads or secrets).",
        mime_type="application/json",
    )
    async def cortex_consolidation_telemetry() -> str:
        """Read-only process-scoped consolidation telemetry resource."""
        return await _build_consolidation_telemetry(session_id=None)

    @mcp.resource(
        CONSOLIDATION_TELEMETRY_TEMPLATE,
        name="session_consolidation_telemetry",
        description="Read-only process-scoped consolidation provider usage with session-scoped pending count (no payloads or secrets).",
        mime_type="application/json",
    )
    async def cortex_session_consolidation_telemetry(session_id: str) -> str:
        """Read-only process-scoped consolidation telemetry with session-scoped pending count."""
        return await _build_consolidation_telemetry(session_id=session_id)

    return mcp


mcp_server = create_cortex_mcp_server()

if __name__ == "__main__":
    mcp_server.run()
