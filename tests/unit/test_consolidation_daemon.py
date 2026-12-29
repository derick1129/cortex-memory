import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from unittest.mock import AsyncMock
from uuid import UUID
import pytest

from cortex.config import CortexConfig
from cortex.core.models import (
    EpisodeReconciliation,
    EpisodicEvent,
    EventType,
    GraphNode,
    GraphRelationship,
    OutcomeStatus,
    ReconciliationAction,
    ReconciliationInstruction,
)
from cortex.engine.consolidation_daemon import ConsolidationDaemon, ConsolidationResult
from cortex.engine.reflection import ReflectionValidationError
from cortex.storage.neo4j_store import DependencyCycleError


class _FakeBatch:
    def __init__(self, episodes: list[EpisodicEvent], complete_fn=None):
        self.episodes = list(episodes)
        self.completed = False
        self.complete_calls = 0
        self._complete_fn = complete_fn

    async def complete(self) -> None:
        self.complete_calls += 1
        if self._complete_fn is not None:
            await self._complete_fn(self.episodes)
        self.completed = True


class _FakePostgresStore:
    def __init__(self, episodes: list[EpisodicEvent], fail_complete_times: int = 0):
        self.episodes = list(episodes)
        self.consolidated_ids: set[UUID] = set()
        self.fail_complete_times = fail_complete_times
        self.claim_calls: list[tuple[int, str | None]] = []
        self.rollbacks = 0
        self.commits = 0
        self.last_batch: _FakeBatch | None = None

    @asynccontextmanager
    async def claim_batch(self, limit: int = 25, session_id: str | None = None):
        self.claim_calls.append((limit, session_id))
        pending = [
            ep
            for ep in self.episodes
            if ep.event_id not in self.consolidated_ids
            and (session_id is None or ep.session_id == session_id)
        ]
        pending.sort(key=lambda ep: (ep.valid_time, str(ep.event_id)))
        batch_eps = pending[:limit]

        async def _complete(eps: list[EpisodicEvent]):
            if self.fail_complete_times > 0:
                self.fail_complete_times -= 1
                raise RuntimeError("postgres completion failed")

        batch = _FakeBatch(batch_eps, complete_fn=_complete)
        self.last_batch = batch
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


class _StatefulFakeNeo4jStore:
    def __init__(self):
        self.nodes: dict[str, GraphNode] = {}
        self.rels: list[tuple[str, str, str]] = []
        self.receipts: set[UUID] = set()
        self.apply_calls = 0

    async def applied_episode_ids(self, event_ids):
        return {eid for eid in event_ids if eid in self.receipts}

    async def apply_episode_reconciliations(self, episodes, results):
        self.apply_calls += 1
        counts = {"added": 0, "updated": 0, "invalidated": 0, "noop": 0}
        by_id = {rec.event_id: rec for rec in results}
        for ep in episodes:
            if ep.event_id in self.receipts:
                continue
            for inst in by_id[ep.event_id].instructions:
                if inst.action == ReconciliationAction.NOOP:
                    counts["noop"] += 1
                elif inst.action == ReconciliationAction.ADD and inst.target_type == "NODE" and inst.node_data:
                    self.nodes[inst.node_data.id] = inst.node_data
                    counts["added"] += 1
                elif inst.action == ReconciliationAction.ADD and inst.target_type == "RELATIONSHIP" and inst.relationship_data:
                    rel = inst.relationship_data
                    self.rels.append((rel.source_id, rel.target_id, rel.rel_type))
                    counts["added"] += 1
            self.receipts.add(ep.event_id)
        return counts


def _make_ep(
    event_id: str,
    valid_time: datetime,
    *,
    session_id: str = "sess_1",
    turn_index: int = 1,
    event_type: EventType = EventType.FILE_EDIT,
    target_entity: str | None = "src/auth.py",
    payload: dict | None = None,
) -> EpisodicEvent:
    return EpisodicEvent(
        event_id=UUID(event_id),
        session_id=session_id,
        turn_index=turn_index,
        valid_time=valid_time,
        event_type=event_type,
        target_entity=target_entity,
        payload=payload if payload is not None else {},
        outcome_status=OutcomeStatus.SUCCESS,
    )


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
    ep1 = _make_ep(
        "00000000-0000-0000-0000-000000000001",
        datetime.now(timezone.utc),
        event_type=EventType.FILE_EDIT,
        target_entity="src/auth.py",
    )
    ep2 = _make_ep(
        "00000000-0000-0000-0000-000000000002",
        datetime.now(timezone.utc),
        turn_index=2,
        event_type=EventType.TOOL_CALL,
        target_entity=None,
    )
    fake_pg = _FakePostgresStore([ep1, ep2])
    fake_neo4j = _StatefulFakeNeo4jStore()
    daemon = ConsolidationDaemon(postgres_store=fake_pg, neo4j_store=fake_neo4j)

    count = await daemon.run_cycle(limit=10, session_id="sess_1")
    assert count == 2
    assert fake_pg.claim_calls == [(10, "sess_1")]
    assert fake_pg.commits == 1
    assert fake_pg.consolidated_ids == {ep1.event_id, ep2.event_id}
    assert fake_neo4j.apply_calls == 1
    assert "src/auth.py" in fake_neo4j.nodes
    # Receipt written for BOTH the structural node event AND the non-file event
    assert fake_neo4j.receipts == {ep1.event_id, ep2.event_id}


@pytest.mark.asyncio
async def test_run_cycle_with_fake_reflection_provider():
    id1 = UUID("00000000-0000-0000-0000-000000000001")
    id2 = UUID("00000000-0000-0000-0000-000000000002")
    t1 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 12, 30, 12, 5, tzinfo=timezone.utc)

    ep1 = _make_ep(str(id1), t1, payload={"diff": "+pass"})
    ep2 = _make_ep(
        str(id2),
        t2,
        turn_index=2,
        event_type=EventType.TOOL_CALL,
        target_entity=None,
        payload={"cmd": "ls"},
    )
    fake_pg = _FakePostgresStore([ep2, ep1])
    fake_neo4j = _StatefulFakeNeo4jStore()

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
        postgres_store=fake_pg,
        neo4j_store=fake_neo4j,
        config=CortexConfig(llm_provider="disabled"),
        reflection_provider=fake_provider,
    )

    result = await daemon.consolidate_batch(limit=25, session_id="sess_1")
    assert isinstance(result, ConsolidationResult)
    assert result.events_consolidated == 2
    assert result.graph_mutations == {"added": 1, "updated": 0, "invalidated": 0, "noop": 1}
    fake_provider.reflect.assert_awaited_once()
    reflected_eps = fake_provider.reflect.call_args.args[0]
    assert [ep.event_id for ep in reflected_eps] == [id1, id2]
    assert fake_neo4j.receipts == {id1, id2}
    assert fake_pg.consolidated_ids == {id1, id2}


@pytest.mark.asyncio
async def test_run_cycle_with_mismatched_provider_output_skips_writes():
    ep1 = _make_ep(
        "00000000-0000-0000-0000-000000000001",
        datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc),
    )
    fake_pg = _FakePostgresStore([ep1])
    mock_neo4j = AsyncMock()
    mock_neo4j.applied_episode_ids.return_value = set()

    fake_provider = AsyncMock()
    fake_provider.reflect.return_value = []

    daemon = ConsolidationDaemon(
        postgres_store=fake_pg,
        neo4j_store=mock_neo4j,
        reflection_provider=fake_provider,
    )

    with pytest.raises(ReflectionValidationError):
        await daemon.run_cycle(limit=10)

    mock_neo4j.apply_episode_reconciliations.assert_not_called()
    assert fake_pg.last_batch is not None
    assert fake_pg.last_batch.complete_calls == 0
    assert fake_pg.rollbacks == 1
    assert fake_pg.consolidated_ids == set()


@pytest.mark.asyncio
async def test_retry_after_postgres_completion_failure_skips_duplicate_writes():
    t12 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    ep1 = _make_ep("00000000-0000-0000-0000-000000000011", t12)
    ep2 = _make_ep("00000000-0000-0000-0000-000000000012", t12, turn_index=2)
    fake_pg = _FakePostgresStore([ep1, ep2], fail_complete_times=1)
    fake_neo4j = _StatefulFakeNeo4jStore()

    fake_provider = AsyncMock()
    fake_provider.reflect.return_value = [
        EpisodeReconciliation(
            event_id=ep1.event_id,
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
            ],
        ),
        EpisodeReconciliation(
            event_id=ep2.event_id,
            instructions=[
                ReconciliationInstruction(
                    action=ReconciliationAction.NOOP,
                    target_type="NODE",
                    reasoning="No-op",
                )
            ],
        ),
    ]

    daemon = ConsolidationDaemon(
        postgres_store=fake_pg,
        neo4j_store=fake_neo4j,
        reflection_provider=fake_provider,
    )

    # First attempt commits Neo4j (including NOOP receipt) then fails PostgreSQL completion.
    with pytest.raises(RuntimeError, match="postgres completion failed"):
        await daemon.consolidate_batch(limit=25)

    assert fake_pg.rollbacks == 1
    assert fake_pg.consolidated_ids == set()
    assert len(fake_neo4j.rels) == 1
    assert fake_neo4j.receipts == {ep1.event_id, ep2.event_id}
    assert fake_provider.reflect.await_count == 1
    assert fake_neo4j.apply_calls == 1

    # Retry sees committed receipts, skips model & graph writes, and completes PostgreSQL.
    result = await daemon.consolidate_batch(limit=25)
    assert result == ConsolidationResult(
        events_consolidated=2,
        graph_mutations={"added": 0, "updated": 0, "invalidated": 0, "noop": 0},
    )
    assert fake_provider.reflect.await_count == 1
    assert fake_neo4j.apply_calls == 1
    assert len(fake_neo4j.rels) == 1
    assert fake_neo4j.receipts == {ep1.event_id, ep2.event_id}
    assert fake_pg.consolidated_ids == {ep1.event_id, ep2.event_id}
    assert fake_pg.commits == 1


@pytest.mark.asyncio
async def test_partial_receipt_replay_only_reflects_pending_episodes():
    t12 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    ep1 = _make_ep("00000000-0000-0000-0000-000000000021", t12)
    ep2 = _make_ep("00000000-0000-0000-0000-000000000022", t12, turn_index=2)
    fake_pg = _FakePostgresStore([ep1, ep2])
    fake_neo4j = _StatefulFakeNeo4jStore()
    fake_neo4j.receipts.add(ep1.event_id)

    fake_provider = AsyncMock()
    fake_provider.reflect.return_value = [
        EpisodeReconciliation(
            event_id=ep2.event_id,
            instructions=[
                ReconciliationInstruction(
                    action=ReconciliationAction.NOOP,
                    target_type="NODE",
                    reasoning="Pending episode noop",
                )
            ],
        )
    ]

    daemon = ConsolidationDaemon(
        postgres_store=fake_pg,
        neo4j_store=fake_neo4j,
        reflection_provider=fake_provider,
    )

    result = await daemon.consolidate_batch(limit=25)
    assert result == ConsolidationResult(
        events_consolidated=2,
        graph_mutations={"added": 0, "updated": 0, "invalidated": 0, "noop": 1},
    )
    assert [ep.event_id for ep in fake_provider.reflect.call_args.args[0]] == [ep2.event_id]
    assert fake_neo4j.receipts == {ep1.event_id, ep2.event_id}
    assert fake_pg.consolidated_ids == {ep1.event_id, ep2.event_id}


@pytest.mark.asyncio
async def test_model_and_graph_errors_never_complete_episodes():
    t12 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    ep = _make_ep("00000000-0000-0000-0000-000000000031", t12)

    # 1. Model timeout / error
    fake_pg_model = _FakePostgresStore([ep])
    mock_neo4j_model = AsyncMock()
    mock_neo4j_model.applied_episode_ids.return_value = set()

    async def slow_reflect(episodes):
        await asyncio.sleep(0.2)
        return []

    provider_slow = AsyncMock()
    provider_slow.reflect.side_effect = slow_reflect

    daemon_model = ConsolidationDaemon(
        postgres_store=fake_pg_model,
        neo4j_store=mock_neo4j_model,
        reflection_provider=provider_slow,
        reflection_timeout=0.02,
    )
    with pytest.raises(asyncio.TimeoutError):
        await daemon_model.run_cycle(limit=10)

    mock_neo4j_model.apply_episode_reconciliations.assert_not_called()
    assert fake_pg_model.last_batch is not None
    assert fake_pg_model.last_batch.complete_calls == 0
    assert fake_pg_model.consolidated_ids == set()

    # 2. Graph error (cycle rejection)
    fake_pg_graph = _FakePostgresStore([ep])
    mock_neo4j_graph = AsyncMock()
    mock_neo4j_graph.applied_episode_ids.return_value = set()
    mock_neo4j_graph.apply_episode_reconciliations.side_effect = DependencyCycleError("cycle")

    provider_ok = AsyncMock()
    provider_ok.reflect.return_value = [
        EpisodeReconciliation(event_id=ep.event_id, instructions=[])
    ]

    daemon_graph = ConsolidationDaemon(
        postgres_store=fake_pg_graph,
        neo4j_store=mock_neo4j_graph,
        reflection_provider=provider_ok,
    )
    with pytest.raises(DependencyCycleError):
        await daemon_graph.run_cycle(limit=10)

    assert fake_pg_graph.last_batch is not None
    assert fake_pg_graph.last_batch.complete_calls == 0
    assert fake_pg_graph.consolidated_ids == set()
    assert fake_pg_graph.rollbacks == 1


@pytest.mark.asyncio
async def test_empty_batch_skips_neo4j_and_model_calls():
    fake_pg = _FakePostgresStore([])
    mock_neo4j = AsyncMock()
    fake_provider = AsyncMock()
    daemon = ConsolidationDaemon(
        postgres_store=fake_pg,
        neo4j_store=mock_neo4j,
        reflection_provider=fake_provider,
    )

    result = await daemon.consolidate_batch(limit=25)
    assert result == ConsolidationResult(
        events_consolidated=0,
        graph_mutations={"added": 0, "updated": 0, "invalidated": 0, "noop": 0},
    )
    mock_neo4j.applied_episode_ids.assert_not_called()
    fake_provider.reflect.assert_not_called()
    mock_neo4j.apply_episode_reconciliations.assert_not_called()
    assert fake_pg.last_batch is not None
    assert fake_pg.last_batch.complete_calls == 0


@pytest.mark.asyncio
async def test_cancellation_rolls_back_without_completing():
    ep = _make_ep(
        "00000000-0000-0000-0000-000000000041",
        datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc),
    )
    fake_pg = _FakePostgresStore([ep])
    mock_neo4j = AsyncMock()
    mock_neo4j.applied_episode_ids.return_value = set()

    started = asyncio.Event()

    async def hanging_reflect(episodes):
        started.set()
        await asyncio.Event().wait()

    fake_provider = AsyncMock()
    fake_provider.reflect.side_effect = hanging_reflect

    daemon = ConsolidationDaemon(
        postgres_store=fake_pg,
        neo4j_store=mock_neo4j,
        reflection_provider=fake_provider,
    )

    task = asyncio.create_task(daemon.consolidate_batch(limit=10))
    await asyncio.wait_for(started.wait(), timeout=5.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert fake_pg.last_batch is not None
    assert fake_pg.last_batch.complete_calls == 0
    assert fake_pg.rollbacks == 1
    assert fake_pg.consolidated_ids == set()
