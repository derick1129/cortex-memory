from datetime import datetime, timezone
from unittest.mock import AsyncMock
from uuid import UUID
import pytest

from cortex.config import CortexConfig
from cortex.core.models import (
    EpisodeReconciliation,
    GraphNode,
    GraphRelationship,
    ReconciliationAction,
    ReconciliationInstruction,
)
from cortex.engine.consolidation_daemon import ConsolidationDaemon
from cortex.engine.reflection import ReflectionValidationError


@pytest.mark.asyncio
async def test_reconciliation_execution_add_and_delete():
    mock_pg = AsyncMock()
    mock_neo4j = AsyncMock()
    daemon = ConsolidationDaemon(postgres_store=mock_pg, neo4j_store=mock_neo4j)

    instructions = [
        ReconciliationInstruction(
            action=ReconciliationAction.DELETE,
            target_type="RELATIONSHIP",
            source_id="src/api.py",
            target_id="src/old_auth.py",
            rel_type="DEPENDS_ON",
            reasoning="Refactored out old auth",
        ),
        ReconciliationInstruction(
            action=ReconciliationAction.ADD,
            target_type="NODE",
            node_data=GraphNode(
                id="src/new_auth.py",
                name="new_auth.py",
                labels=["CodeEntity"],
            ),
            reasoning="Created new auth module",
        ),
        ReconciliationInstruction(
            action=ReconciliationAction.ADD,
            target_type="RELATIONSHIP",
            relationship_data=GraphRelationship(
                source_id="src/api.py",
                target_id="src/new_auth.py",
                rel_type="DEPENDS_ON",
            ),
            reasoning="Wired dependency",
        ),
        ReconciliationInstruction(
            action=ReconciliationAction.NOOP,
            target_type="NODE",
            reasoning="Nothing to do",
        ),
    ]

    counts = await daemon.apply_reconciliation(instructions)
    assert counts["invalidated"] == 1
    assert counts["added"] == 2
    assert counts["noop"] == 1
    assert mock_neo4j.invalidate_relationship.called
    assert mock_neo4j.upsert_node.called
    assert mock_neo4j.create_bi_temporal_relationship.called


@pytest.mark.asyncio
async def test_run_cycle_with_unconsolidated_events():
    mock_pg = AsyncMock()
    mock_neo4j = AsyncMock()
    daemon = ConsolidationDaemon(postgres_store=mock_pg, neo4j_store=mock_neo4j)

    records = [
        {
            "event_id": "00000000-0000-0000-0000-000000000001",
            "session_id": "sess_1",
            "turn_index": 1,
            "valid_time": datetime.now(timezone.utc),
            "event_type": "file_edit",
            "target_entity": "src/auth.py",
            "payload": {},
            "outcome_status": "SUCCESS",
            "content_hash": "abc",
        }
    ]
    mock_pg.fetch_unconsolidated_batch.return_value = records

    count = await daemon.run_cycle(limit=10)
    assert count == 1
    assert mock_pg.mark_consolidated.called
    assert mock_neo4j.upsert_node.called


@pytest.mark.asyncio
async def test_run_cycle_with_fake_reflection_provider():
    mock_pg = AsyncMock()
    mock_neo4j = AsyncMock()
    mock_neo4j.apply_episode_reconciliations.return_value = {
        "added": 1,
        "updated": 0,
        "invalidated": 0,
        "noop": 1,
    }

    id1 = UUID("00000000-0000-0000-0000-000000000001")
    id2 = UUID("00000000-0000-0000-0000-000000000002")
    t1 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 12, 30, 12, 5, tzinfo=timezone.utc)

    mock_pg.fetch_unconsolidated_batch.return_value = [
        {
            "event_id": id2,
            "session_id": "sess_1",
            "turn_index": 2,
            "valid_time": t2,
            "event_type": "tool_call",
            "target_entity": None,
            "payload": '{"cmd": "ls"}',
            "outcome_status": "SUCCESS",
            "content_hash": "def",
        },
        {
            "event_id": id1,
            "session_id": "sess_1",
            "turn_index": 1,
            "valid_time": t1,
            "event_type": "file_edit",
            "target_entity": "src/auth.py",
            "payload": {"diff": "+pass"},
            "outcome_status": "SUCCESS",
            "content_hash": "abc",
        },
    ]

    fake_provider = AsyncMock()
    fake_provider.reflect.return_value = [
        EpisodeReconciliation(
            event_id=id1,
            instructions=[
                ReconciliationInstruction(
                    action=ReconciliationAction.ADD,
                    target_type="NODE",
                    node_data=GraphNode(id="src/auth.py", name="auth.py", labels=["CodeEntity"]),
                    reasoning="Added auth module",
                )
            ],
        ),
        EpisodeReconciliation(
            event_id=id2,
            instructions=[
                ReconciliationInstruction(
                    action=ReconciliationAction.NOOP,
                    target_type="NODE",
                    reasoning="Transient command",
                )
            ],
        ),
    ]

    daemon = ConsolidationDaemon(
        postgres_store=mock_pg,
        neo4j_store=mock_neo4j,
        config=CortexConfig(llm_provider="disabled"),
        reflection_provider=fake_provider,
    )

    count = await daemon.run_cycle(limit=25)
    assert count == 2
    fake_provider.reflect.assert_awaited_once()
    reflected_eps = fake_provider.reflect.call_args.args[0]
    assert [ep.event_id for ep in reflected_eps] == [id1, id2]
    mock_neo4j.apply_episode_reconciliations.assert_awaited_once()
    mock_pg.mark_consolidated.assert_awaited_once_with([id1, id2])


@pytest.mark.asyncio
async def test_run_cycle_with_mismatched_provider_output_skips_writes():
    mock_pg = AsyncMock()
    mock_neo4j = AsyncMock()
    id1 = UUID("00000000-0000-0000-0000-000000000001")
    mock_pg.fetch_unconsolidated_batch.return_value = [
        {
            "event_id": id1,
            "session_id": "sess_1",
            "turn_index": 1,
            "valid_time": datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc),
            "event_type": "file_edit",
            "target_entity": "src/auth.py",
            "payload": {},
            "outcome_status": "SUCCESS",
            "content_hash": "abc",
        }
    ]

    fake_provider = AsyncMock()
    fake_provider.reflect.return_value = []

    daemon = ConsolidationDaemon(
        postgres_store=mock_pg,
        neo4j_store=mock_neo4j,
        reflection_provider=fake_provider,
    )

    with pytest.raises(ReflectionValidationError):
        await daemon.run_cycle(limit=10)

    mock_neo4j.apply_episode_reconciliations.assert_not_called()
    mock_pg.mark_consolidated.assert_not_called()
