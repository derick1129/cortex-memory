import asyncio
from unittest.mock import AsyncMock, patch
import pytest

from cortex.config import CortexConfig
from cortex.engine.consolidation_daemon import ConsolidationResult
from cortex.mcp.server import create_cortex_mcp_server


class FakeReflectionProvider:
    async def reflect(self, episodes):
        return []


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
    server = create_cortex_mcp_server()
    query_tool = server._tool_manager.get_tool("cortex_query_memory")
    inspect_tool = server._tool_manager.get_tool("cortex_inspect_graph")

    # Update scratchpad
    update_tool = server._tool_manager.get_tool("cortex_update_scratchpad")
    await update_tool.run({"session_id": "sess_test", "active_goal": "Build Auth", "notes": "Use JWT"})

    with patch("cortex.storage.neo4j_store.Neo4jGraphStore.connect", new_callable=AsyncMock), \
         patch("cortex.storage.neo4j_store.Neo4jGraphStore.traverse_dependencies", new_callable=AsyncMock, return_value=[{"name": "jwt.py", "depth": 1}]):
        query_res = await query_tool.run({"query": "Auth", "session_id": "sess_test", "target_entity": "src/auth.py"})
        assert "Build Auth" in query_res
        assert "jwt.py" in query_res

        inspect_res = await inspect_tool.run({"entity_id": "src/auth.py"})
        assert len(inspect_res) == 1
        assert inspect_res[0]["name"] == "jwt.py"


@pytest.mark.asyncio
async def test_mcp_force_consolidation():
    server = create_cortex_mcp_server()
    tool = server._tool_manager.get_tool("cortex_force_consolidation")

    with patch("cortex.storage.postgres_store.PostgresEpisodicStore.connect", new_callable=AsyncMock), \
         patch("cortex.storage.neo4j_store.Neo4jGraphStore.connect", new_callable=AsyncMock), \
         patch("cortex.storage.neo4j_store.Neo4jGraphStore.initialize_schema", new_callable=AsyncMock), \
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
         patch("cortex.storage.neo4j_store.Neo4jGraphStore.initialize_schema", new_callable=AsyncMock), \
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
         patch("cortex.storage.neo4j_store.Neo4jGraphStore.initialize_schema", new_callable=AsyncMock), \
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
         patch("cortex.storage.neo4j_store.Neo4jGraphStore.initialize_schema", new_callable=AsyncMock), \
         patch("cortex.engine.consolidation_worker.ConsolidationWorker.serve", side_effect=fake_serve):
        async with server.settings.lifespan(server):
            await asyncio.wait_for(worker_started.wait(), timeout=1.0)

    assert worker_cancelled.is_set()
