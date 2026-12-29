import asyncio
from datetime import datetime, timezone
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import UUID
import pytest
from mcp.server.fastmcp.exceptions import ToolError
from mcp.shared.memory import create_connected_server_and_client_session
from pydantic import AnyUrl

from cortex.config import CortexConfig
from cortex.core.hashing import compute_content_hash
from cortex.core.models import EpisodicEvent, EventType, OutcomeStatus
from cortex.engine.consolidation_daemon import ConsolidationResult
from cortex.engine.embeddings import FastEmbedder
from cortex.engine.reflection import AnthropicReflectionProvider
from cortex.mcp.server import (
    CONSOLIDATION_TELEMETRY_TEMPLATE,
    CONSOLIDATION_TELEMETRY_URI,
    _initialize_memory_schema,
    create_cortex_mcp_server,
)


class FakeReflectionProvider:
    async def reflect(self, episodes):
        return []


class FakeEmbedder:
    def __init__(self, vector=None, model_name="fake-embedder"):
        self._vector = vector if vector is not None else [0.1, 0.2, 0.3]
        self._model_name = model_name
        self.calls = []

    @property
    def model_name(self):
        return self._model_name

    @property
    def dimension(self):
        return len(self._vector)

    async def embed(self, texts):
        self.calls.append(list(texts))
        return [list(self._vector) for _ in texts]


def test_mcp_server_initialization():
    server = create_cortex_mcp_server()
    assert server.name == "cortex-memory"


@pytest.mark.asyncio
async def test_mcp_update_scratchpad_tool():
    server = create_cortex_mcp_server()
    tool = server._tool_manager.get_tool("cortex_update_scratchpad")
    assert tool is not None
    result = await tool.run(
        {
            "session_id": "sess_test",
            "active_goal": "Goal 1",
            "current_hypothesis": "Hyp 1",
            "notes": "Note 1",
        }
    )
    assert result["status"] == "UPDATED"
    assert result["session_id"] == "sess_test"


@pytest.mark.asyncio
async def test_mcp_check_error_loop():
    server = create_cortex_mcp_server()
    tool = server._tool_manager.get_tool("cortex_check_error_loop")
    assert tool is not None

    with patch("cortex.storage.postgres_store.PostgresEpisodicStore.connect", new_callable=AsyncMock), \
         patch("cortex.storage.postgres_store.PostgresEpisodicStore.check_repetitive_loop", new_callable=AsyncMock, return_value=3):
        res = await tool.run({"session_id": "sess_test", "error_output": "IndexError: out of range"})
        assert res["loop_detected"] is True
        assert res["occurrence_count"] == 3
        assert len(res["content_hash"]) == 64


@pytest.mark.asyncio
async def test_mcp_record_event():
    server = create_cortex_mcp_server()
    tool = server._tool_manager.get_tool("cortex_record_event")
    assert tool is not None

    with patch("cortex.storage.postgres_store.PostgresEpisodicStore.connect", new_callable=AsyncMock), \
         patch("cortex.storage.postgres_store.PostgresEpisodicStore.record_event", new_callable=AsyncMock, return_value=("uuid-123", "hash-123")), \
         patch("cortex.storage.postgres_store.PostgresEpisodicStore.check_repetitive_loop", new_callable=AsyncMock, return_value=1):
        res = await tool.run({
            "session_id": "sess_test",
            "turn_index": 1,
            "event_type": "tool_call",
            "payload": {"cmd": "pytest"},
            "outcome_status": "SUCCESS",
        })
        assert res["event_id"] == "uuid-123"
        assert res["content_hash"] == "hash-123"
        assert res["repetitive_loop_detected"] is False


@pytest.mark.asyncio
async def test_mcp_query_memory_and_inspect_graph():
    embedder = FakeEmbedder([0.25, 0.5, 0.75])
    server = create_cortex_mcp_server(embedder=embedder)
    query_tool = server._tool_manager.get_tool("cortex_query_memory")
    inspect_tool = server._tool_manager.get_tool("cortex_inspect_graph")

    # Update scratchpad
    update_tool = server._tool_manager.get_tool("cortex_update_scratchpad")
    await update_tool.run({"session_id": "sess_test", "active_goal": "Build Auth", "notes": "Use JWT"})

    ep_id = UUID("11111111-1111-1111-1111-111111111111")
    with patch("cortex.mcp.server._initialize_memory_schema", new_callable=AsyncMock), \
         patch("cortex.storage.postgres_store.PostgresEpisodicStore.connect", new_callable=AsyncMock) as pg_connect, \
         patch("cortex.storage.neo4j_store.Neo4jGraphStore.connect", new_callable=AsyncMock) as neo4j_connect, \
         patch(
             "cortex.storage.neo4j_store.Neo4jGraphStore.vector_search",
             new_callable=AsyncMock,
             return_value=[{"id": "dec:1", "name": "Use HTTP-only cookies", "labels": ["ArchitecturalDecision"], "score": 0.9}],
         ) as mock_vec, \
         patch(
             "cortex.storage.neo4j_store.Neo4jGraphStore.traverse_dependencies",
             new_callable=AsyncMock,
             return_value=[
                 {
                     "id": "src/jwt.py",
                     "name": "jwt.py",
                     "labels": ["CodeEntity"],
                     "depth": 1,
                     "rel_type": "DEPENDS_ON",
                     "edge_context": "src/auth.py -[DEPENDS_ON]-> src/jwt.py",
                 }
             ],
         ) as mock_traverse, \
         patch(
             "cortex.storage.postgres_store.PostgresEpisodicStore.find_related_failures",
             new_callable=AsyncMock,
             return_value=[
                 {
                     "event_id": ep_id,
                     "target_entity": "src/auth.py",
                     "valid_time": datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc),
                     "summary": "Invalid audience",
                     "remedy": "Set aud claim",
                     "exact_hash_match": True,
                 }
             ],
         ) as mock_pg, \
         patch(
             "cortex.storage.neo4j_store.Neo4jGraphStore.inspect_graph",
             new_callable=AsyncMock,
             return_value=[{"id": "src/jwt.py", "name": "jwt.py", "labels": ["CodeEntity"], "depth": 1}],
         ) as mock_inspect:
        query_res = await query_tool.run(
            {"query": "Auth", "session_id": "sess_test", "target_entity": "src/auth.py"}
        )
        assert "Build Auth" in query_res
        assert "Use HTTP-only cookies" in query_res
        assert "jwt.py" in query_res
        assert "src/auth.py -[DEPENDS_ON]-> src/jwt.py" in query_res
        assert "Invalid audience" in query_res
        assert "Set aud claim" in query_res
        assert embedder.calls == [["Auth"]]
        mock_vec.assert_awaited_once_with([0.25, 0.5, 0.75], top_k=15)
        assert mock_traverse.await_args.kwargs["entity_id"] == "src/auth.py"
        assert mock_traverse.await_args.kwargs["max_depth"] == 2
        assert mock_pg.await_args.kwargs["query_hash"] == compute_content_hash("Auth")
        assert mock_pg.await_args.kwargs["target_entity"] == "src/auth.py"
        pg_connect.assert_awaited_once()
        neo4j_connect.assert_awaited_once()

        inspect_res = await inspect_tool.run({"entity_id": "src/auth.py"})
        assert len(inspect_res) == 1
        assert inspect_res[0]["name"] == "jwt.py"
        mock_inspect.assert_awaited_once_with("src/auth.py")


@pytest.mark.asyncio
async def test_mcp_query_memory_historical_temporal_point_omits_live_state():
    embedder = FakeEmbedder([0.1, 0.2, 0.3])
    server = create_cortex_mcp_server(embedder=embedder)
    query_tool = server._tool_manager.get_tool("cortex_query_memory")
    update_tool = server._tool_manager.get_tool("cortex_update_scratchpad")
    await update_tool.run({"session_id": "sess_hist", "active_goal": "LIVE_SECRET"})

    expected_utc = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    with patch("cortex.storage.postgres_store.PostgresEpisodicStore.connect", new_callable=AsyncMock) as pg_connect, \
         patch("cortex.storage.neo4j_store.Neo4jGraphStore.connect", new_callable=AsyncMock) as neo4j_connect, \
         patch("cortex.storage.neo4j_store.Neo4jGraphStore.vector_search", new_callable=AsyncMock) as mock_vec, \
         patch(
             "cortex.storage.neo4j_store.Neo4jGraphStore.traverse_dependencies",
             new_callable=AsyncMock,
             return_value=[
                 {
                     "id": "src/old.py",
                     "name": "old.py",
                     "labels": ["CodeEntity"],
                     "depth": 1,
                     "valid_from": "2026-12-30T12:00:00+00:00",
                     "valid_to": "2026-12-30T13:00:00+00:00",
                 }
             ],
         ) as mock_traverse, \
         patch(
             "cortex.storage.postgres_store.PostgresEpisodicStore.find_related_failures",
             new_callable=AsyncMock,
             return_value=[],
         ) as mock_pg:
        res = await query_tool.run(
            {
                "query": "historical auth state",
                "session_id": "sess_hist",
                "target_entity": "src/auth.py",
                "temporal_point": "2026-12-30T17:30:00+05:30",
            }
        )

    assert "old.py" in res
    assert "LIVE_SECRET" not in res
    assert embedder.calls == []
    mock_vec.assert_not_awaited()
    assert mock_traverse.await_args.kwargs["temporal_point"] == expected_utc
    assert mock_pg.await_args.kwargs["temporal_point"] == expected_utc
    pg_connect.assert_awaited_once()
    neo4j_connect.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_args",
    [
        {"query": "auth", "temporal_point": "2026-12-30T12:00:00"},
        {"query": "auth", "temporal_point": "not-a-timestamp"},
        {"query": "auth", "temporal_point": "   "},
        {"query": "auth", "max_tokens": 0},
        {"query": "auth", "max_tokens": -5},
    ],
)
async def test_mcp_query_memory_rejects_invalid_temporal_point_and_budget_before_connect(bad_args):
    server = create_cortex_mcp_server(embedder=FakeEmbedder())
    query_tool = server._tool_manager.get_tool("cortex_query_memory")

    with patch("cortex.storage.postgres_store.PostgresEpisodicStore.connect", new_callable=AsyncMock) as pg_connect, \
         patch("cortex.storage.neo4j_store.Neo4jGraphStore.connect", new_callable=AsyncMock) as neo4j_connect:
        with pytest.raises(ToolError):
            await query_tool.run(bad_args)

        pg_connect.assert_not_awaited()
        neo4j_connect.assert_not_awaited()


@pytest.mark.asyncio
async def test_mcp_query_memory_empty_query_and_no_target_skips_store_connections():
    server = create_cortex_mcp_server(embedder=FakeEmbedder())
    query_tool = server._tool_manager.get_tool("cortex_query_memory")

    with patch("cortex.storage.postgres_store.PostgresEpisodicStore.connect", new_callable=AsyncMock) as pg_connect, \
         patch("cortex.storage.neo4j_store.Neo4jGraphStore.connect", new_callable=AsyncMock) as neo4j_connect:
        res = await query_tool.run({"query": "   "})

    assert res == "No historical memories found for query."
    pg_connect.assert_not_awaited()
    neo4j_connect.assert_not_awaited()


@pytest.mark.asyncio
async def test_mcp_force_consolidation():
    server = create_cortex_mcp_server()
    tool = server._tool_manager.get_tool("cortex_force_consolidation")

    with patch("cortex.storage.postgres_store.PostgresEpisodicStore.connect", new_callable=AsyncMock), \
         patch("cortex.storage.neo4j_store.Neo4jGraphStore.connect", new_callable=AsyncMock), \
         patch("cortex.mcp.server._initialize_memory_schema", new_callable=AsyncMock), \
         patch("cortex.engine.consolidation_daemon.ConsolidationDaemon.consolidate_batch", new_callable=AsyncMock, return_value=ConsolidationResult(5, {"added": 1})) as mock_run:
        res = await tool.run({"limit": 25})
        assert res == {"consolidated_count": 5, "events_consolidated": 5, "graph_mutations": {"added": 1}}
        mock_run.assert_awaited_once_with(limit=25, session_id=None)


@pytest.mark.asyncio
async def test_mcp_force_consolidation_honors_session_filter():
    server = create_cortex_mcp_server()
    tool = server._tool_manager.get_tool("cortex_force_consolidation")

    with patch("cortex.storage.postgres_store.PostgresEpisodicStore.connect", new_callable=AsyncMock), \
         patch("cortex.storage.neo4j_store.Neo4jGraphStore.connect", new_callable=AsyncMock), \
         patch("cortex.mcp.server._initialize_memory_schema", new_callable=AsyncMock), \
         patch("cortex.engine.consolidation_daemon.ConsolidationDaemon.consolidate_batch", new_callable=AsyncMock, return_value=ConsolidationResult(3, {"added": 1})) as mock_run:
        res = await tool.run({"limit": 10, "session_id": "sess_a"})
        assert res == {"consolidated_count": 3, "events_consolidated": 3, "graph_mutations": {"added": 1}}
        mock_run.assert_awaited_once_with(limit=10, session_id="sess_a")


@pytest.mark.asyncio
async def test_mcp_lifespan_skips_worker_when_reflection_disabled():
    cfg = CortexConfig(llm_provider="disabled")
    server = create_cortex_mcp_server(config=cfg)
    assert server.settings.lifespan is not None

    with patch("cortex.storage.postgres_store.PostgresEpisodicStore.connect", new_callable=AsyncMock) as pg_connect, \
         patch("cortex.storage.neo4j_store.Neo4jGraphStore.connect", new_callable=AsyncMock) as neo4j_connect, \
         patch("cortex.storage.postgres_store.PostgresEpisodicStore.disconnect", new_callable=AsyncMock) as pg_disconnect, \
         patch("cortex.storage.neo4j_store.Neo4jGraphStore.disconnect", new_callable=AsyncMock) as neo4j_disconnect, \
         patch("cortex.engine.consolidation_worker.ConsolidationWorker.serve", new_callable=AsyncMock) as worker_serve:
        async with server.settings.lifespan(server):
            await asyncio.sleep(0)
            pg_connect.assert_not_awaited()
            neo4j_connect.assert_not_awaited()
            worker_serve.assert_not_called()

        pg_disconnect.assert_awaited_once()
        neo4j_disconnect.assert_awaited_once()


@pytest.mark.asyncio
async def test_mcp_lifespan_starts_and_cancels_worker_before_store_disconnect():
    events = []
    worker_started = asyncio.Event()

    async def fake_pg_connect():
        events.append("pg.connect")

    async def fake_neo4j_connect():
        events.append("neo4j.connect")

    async def fake_pg_disconnect():
        events.append("pg.disconnect")

    async def fake_neo4j_disconnect():
        events.append("neo4j.disconnect")

    async def fake_serve():
        events.append("worker.started")
        worker_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await asyncio.sleep(0)
            events.append("worker.cancelled")
            raise

    cfg = CortexConfig(
        llm_provider="anthropic",
        llm_model="claude-3-5-haiku-latest",
        llm_api_key="sk-fake-test-key",
    )
    server = create_cortex_mcp_server(config=cfg, reflection_provider=FakeReflectionProvider())
    assert server.settings.lifespan is not None

    with patch("cortex.storage.postgres_store.PostgresEpisodicStore.connect", side_effect=fake_pg_connect), \
         patch("cortex.storage.neo4j_store.Neo4jGraphStore.connect", side_effect=fake_neo4j_connect), \
         patch("cortex.storage.postgres_store.PostgresEpisodicStore.disconnect", side_effect=fake_pg_disconnect), \
         patch("cortex.storage.neo4j_store.Neo4jGraphStore.disconnect", side_effect=fake_neo4j_disconnect), \
         patch("cortex.mcp.server._initialize_memory_schema", new_callable=AsyncMock), \
         patch("cortex.engine.consolidation_worker.ConsolidationWorker.serve", side_effect=fake_serve):
        async with server.settings.lifespan(server):
            await asyncio.wait_for(worker_started.wait(), timeout=1.0)
            assert events == ["pg.connect", "neo4j.connect", "worker.started"]

    assert events == [
        "pg.connect",
        "neo4j.connect",
        "worker.started",
        "worker.cancelled",
        "pg.disconnect",
        "neo4j.disconnect",
    ]


@pytest.mark.asyncio
async def test_mcp_lifespan_disconnects_stores_when_neo4j_connect_fails():
    cfg = CortexConfig(
        llm_provider="anthropic",
        llm_model="claude-3-5-haiku-latest",
        llm_api_key="sk-fake-test-key",
    )
    server = create_cortex_mcp_server(config=cfg)
    assert server.settings.lifespan is not None

    with patch("cortex.storage.postgres_store.PostgresEpisodicStore.connect", new_callable=AsyncMock) as pg_connect, \
         patch("cortex.storage.neo4j_store.Neo4jGraphStore.connect", new_callable=AsyncMock, side_effect=RuntimeError("neo4j down")), \
         patch("cortex.storage.postgres_store.PostgresEpisodicStore.disconnect", new_callable=AsyncMock) as pg_disconnect, \
         patch("cortex.storage.neo4j_store.Neo4jGraphStore.disconnect", new_callable=AsyncMock) as neo4j_disconnect, \
         patch("cortex.engine.consolidation_worker.ConsolidationWorker.serve", new_callable=AsyncMock) as worker_serve:
        with pytest.raises(RuntimeError, match="neo4j down"):
            async with server.settings.lifespan(server):
                pass

        pg_connect.assert_awaited_once()
        worker_serve.assert_not_called()
        pg_disconnect.assert_awaited_once()
        neo4j_disconnect.assert_awaited_once()


@pytest.mark.asyncio
async def test_mcp_lifespan_enables_worker_with_configured_anthropic_provider():
    worker_started = asyncio.Event()
    worker_cancelled = asyncio.Event()

    async def fake_serve():
        worker_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            worker_cancelled.set()
            raise

    cfg = CortexConfig(
        llm_provider="anthropic",
        llm_model="claude-3-5-haiku-latest",
        llm_api_key="sk-fake-test-key",
    )
    server = create_cortex_mcp_server(config=cfg)
    assert server.settings.lifespan is not None

    with patch("cortex.storage.postgres_store.PostgresEpisodicStore.connect", new_callable=AsyncMock), \
         patch("cortex.storage.neo4j_store.Neo4jGraphStore.connect", new_callable=AsyncMock), \
         patch("cortex.storage.postgres_store.PostgresEpisodicStore.disconnect", new_callable=AsyncMock), \
         patch("cortex.storage.neo4j_store.Neo4jGraphStore.disconnect", new_callable=AsyncMock), \
         patch("cortex.mcp.server._initialize_memory_schema", new_callable=AsyncMock), \
         patch("cortex.engine.consolidation_worker.ConsolidationWorker.serve", side_effect=fake_serve):
        async with server.settings.lifespan(server):
            await asyncio.wait_for(worker_started.wait(), timeout=1.0)

    assert worker_cancelled.is_set()


@pytest.mark.asyncio
async def test_mcp_exposes_read_only_telemetry_resources_without_extra_tools_or_secrets():
    secret_payload = "TOP_SECRET_EPISODE_SOURCE_CODE_SENTINEL"
    secret_api_key = "sk-ant-super-secret-do-not-leak"
    ep_manual = EpisodicEvent(
        event_id=UUID("00000000-0000-0000-0000-000000000101"),
        session_id="sess_tel",
        turn_index=1,
        event_type=EventType.FILE_EDIT,
        target_entity="src/a.py",
        payload={"diff": secret_payload},
        outcome_status=OutcomeStatus.SUCCESS,
    )
    ep_auto = EpisodicEvent(
        event_id=UUID("00000000-0000-0000-0000-000000000102"),
        session_id="sess_tel",
        turn_index=2,
        event_type=EventType.FILE_EDIT,
        target_entity="src/b.py",
        payload={"diff": secret_payload},
        outcome_status=OutcomeStatus.SUCCESS,
    )

    call_idx = 0

    class _FakeMessages:
        async def create(self, **kwargs):
            nonlocal call_idx
            call_idx += 1
            ep = ep_manual if call_idx == 1 else ep_auto
            raw = json.dumps(
                [
                    {
                        "event_id": str(ep.event_id),
                        "instructions": [{"action": "NOOP", "target_type": "NODE", "reasoning": secret_payload}],
                    }
                ]
            )
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text=raw)],
                usage=SimpleNamespace(
                    input_tokens=100 if call_idx == 1 else 60,
                    output_tokens=20 if call_idx == 1 else 15,
                    cache_read_input_tokens=10 if call_idx == 1 else 5,
                    cache_creation_input_tokens=4 if call_idx == 1 else 2,
                ),
            )

    provider = AnthropicReflectionProvider(
        model="fake-anthropic-model",
        api_key=secret_api_key,
        client=SimpleNamespace(messages=_FakeMessages()),
    )
    cfg = CortexConfig(
        llm_provider="anthropic",
        llm_model="fake-anthropic-model",
        llm_api_key=secret_api_key,
        postgres_url="postgresql://secret_user:secret_pass@127.0.0.1:5432/cortex",
    )
    server = create_cortex_mcp_server(config=cfg, reflection_provider=provider, embedder=FakeEmbedder())

    with patch("cortex.storage.postgres_store.PostgresEpisodicStore.connect", new_callable=AsyncMock), \
         patch("cortex.storage.neo4j_store.Neo4jGraphStore.connect", new_callable=AsyncMock), \
         patch("cortex.storage.postgres_store.PostgresEpisodicStore.disconnect", new_callable=AsyncMock), \
         patch("cortex.storage.neo4j_store.Neo4jGraphStore.disconnect", new_callable=AsyncMock), \
         patch("cortex.mcp.server._initialize_memory_schema", new_callable=AsyncMock), \
         patch("cortex.engine.consolidation_worker.ConsolidationWorker.serve", new_callable=AsyncMock):
        async with create_connected_server_and_client_session(server._mcp_server) as client:
            tools = await client.list_tools()
            assert sorted(t.name for t in tools.tools) == [
                "cortex_check_error_loop",
                "cortex_force_consolidation",
                "cortex_inspect_graph",
                "cortex_query_memory",
                "cortex_record_event",
                "cortex_update_scratchpad",
            ]
            resources = await client.list_resources()
            templates = await client.list_resource_templates()
            assert CONSOLIDATION_TELEMETRY_URI in [str(r.uri) for r in resources.resources]
            assert CONSOLIDATION_TELEMETRY_TEMPLATE in [t.uriTemplate for t in templates.resourceTemplates]

            # Run one manual and one automatic consolidation call against fake stores.
            from contextlib import asynccontextmanager

            class _FakeBatch:
                def __init__(self, eps):
                    self.episodes = eps
                    self.completed = False

                async def complete(self):
                    self.completed = True

            remaining = [ep_manual, ep_auto]

            @asynccontextmanager
            async def fake_claim_batch(limit=25, session_id=None):
                batch_eps = remaining[:limit]
                batch = _FakeBatch(batch_eps)
                yield batch
                if batch.completed:
                    del remaining[: len(batch_eps)]

            with patch("cortex.storage.postgres_store.PostgresEpisodicStore.claim_batch", side_effect=fake_claim_batch), \
                 patch("cortex.storage.postgres_store.PostgresEpisodicStore.is_connected", True), \
                 patch(
                     "cortex.storage.postgres_store.PostgresEpisodicStore.count_unconsolidated",
                     new_callable=AsyncMock,
                     return_value=0,
                 ) as mock_pending, \
                 patch("cortex.storage.neo4j_store.Neo4jGraphStore.applied_episode_ids", new_callable=AsyncMock, return_value=set()), \
                 patch(
                     "cortex.storage.neo4j_store.Neo4jGraphStore.apply_episode_reconciliations",
                     new_callable=AsyncMock,
                     return_value={"added": 0, "updated": 0, "invalidated": 0, "noop": 1},
                 ):
                # Manual call via MCP tool.
                manual_res = await client.call_tool("cortex_force_consolidation", {"limit": 1, "session_id": "sess_tel"})
                assert manual_res.isError is False

                # Simulate automatic worker cycle calling daemon directly in same process.
                daemon = next(
                    cell.cell_contents
                    for cell in server._tool_manager.get_tool("cortex_force_consolidation").fn.__closure__
                    if hasattr(cell.cell_contents, "run_cycle")
                )
                assert await daemon.run_cycle(limit=1) == 1

                raw_proc = await client.read_resource(AnyUrl(CONSOLIDATION_TELEMETRY_URI))
                proc_text = raw_proc.contents[0].text
                proc_data = json.loads(proc_text)
                assert proc_data["scope"] == "process"
                assert proc_data["pending_scope"] == "process"
                assert proc_data["pending_episodes"] == 0
                assert proc_data["settled"] is True
                assert proc_data["telemetry_status"] == "complete"
                assert proc_data["manual_calls"] == 1
                assert proc_data["automatic_calls"] == 1
                assert proc_data["calls"] == 2
                assert proc_data["input_tokens"] == 160
                assert proc_data["output_tokens"] == 35
                assert proc_data["cache_read_input_tokens"] == 15
                assert proc_data["cache_creation_input_tokens"] == 6
                assert secret_payload not in proc_text
                assert secret_api_key not in proc_text
                assert "secret_pass" not in proc_text

                raw_sess = await client.read_resource(AnyUrl(f"{CONSOLIDATION_TELEMETRY_URI}/sess_tel"))
                sess_data = json.loads(raw_sess.contents[0].text)
                assert sess_data["scope"] == "process"
                assert sess_data["pending_scope"] == "session"
                assert sess_data["session_id"] == "sess_tel"
                assert sess_data["settled"] is True
                assert mock_pending.await_args_list[0].kwargs == {"session_id": None}
                assert mock_pending.await_args_list[1].kwargs == {"session_id": "sess_tel"}

            # Query failure must fail closed without leaking exception details.
            with patch("cortex.storage.postgres_store.PostgresEpisodicStore.is_connected", True), \
                 patch(
                     "cortex.storage.postgres_store.PostgresEpisodicStore.count_unconsolidated",
                     new_callable=AsyncMock,
                     side_effect=RuntimeError("db password secret_pass leaked"),
                 ):
                raw_err = await client.read_resource(AnyUrl(f"{CONSOLIDATION_TELEMETRY_URI}/sess_tel"))
                err_text = raw_err.contents[0].text
                err_data = json.loads(err_text)
                assert err_data["pending_episodes"] is None
                assert err_data["settled"] is None
                assert err_data["telemetry_status"] == "incomplete"
                assert "pending_episode_count_unavailable" in err_data["incomplete_reasons"]
                assert "secret_pass" not in err_text


@pytest.mark.asyncio
async def test_mcp_listing_tools_and_scratchpad_keep_fast_embedder_cold():
    factory_calls: list[str] = []

    class _FakeModel:
        embedding_size = 384

        def embed(self, docs):
            for _ in docs:
                yield [0.0] * 384

    def factory(model_name: str):
        factory_calls.append(model_name)
        return _FakeModel()

    cold_embedder = FastEmbedder(model_factory=factory)
    server = create_cortex_mcp_server(embedder=cold_embedder)

    async with create_connected_server_and_client_session(server._mcp_server) as client:
        tools = await client.list_tools()
        assert len(tools.tools) == 6
        scratchpad = await client.call_tool(
            "cortex_update_scratchpad",
            {"session_id": "sess_cold", "active_goal": "stay cold"},
        )
        assert scratchpad.isError is False

    assert cold_embedder.is_loaded is False
    assert factory_calls == []


@pytest.mark.asyncio
async def test_initialize_memory_schema_prepares_embedder_before_lock_and_backfill():
    events: list[str] = []

    class _FakeModel:
        embedding_size = 384

        def embed(self, docs):
            for _ in docs:
                yield [0.0] * 384

    def factory(model_name: str):
        events.append("embedder.load")
        return _FakeModel()

    cold_embedder = FastEmbedder(model_factory=factory)

    class _FakeConn:
        async def close(self, timeout=10):
            events.append("pg.close")

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def fake_advisory_lock(_conn):
        assert cold_embedder.is_loaded is True
        events.append("pg.lock.enter")
        try:
            yield
        finally:
            events.append("pg.lock.exit")

    async def fake_connect(_url, timeout=10):
        assert cold_embedder.is_loaded is True
        events.append("pg.connect")
        return _FakeConn()

    class _FakeGraphStore:
        async def initialize_schema(self):
            assert cold_embedder.is_loaded is True
            events.append("neo4j.initialize_schema")

        async def backfill_embeddings(self, embedder):
            assert embedder is cold_embedder
            assert cold_embedder.is_loaded is True
            events.append("neo4j.backfill")

    with patch("cortex.mcp.server.asyncpg.connect", side_effect=fake_connect), \
         patch("cortex.mcp.server.postgres_advisory_lock", side_effect=fake_advisory_lock):
        await _initialize_memory_schema("postgresql://unused", _FakeGraphStore(), cold_embedder)

    assert events == [
        "embedder.load",
        "pg.connect",
        "pg.lock.enter",
        "neo4j.initialize_schema",
        "neo4j.backfill",
        "pg.lock.exit",
        "pg.close",
    ]
