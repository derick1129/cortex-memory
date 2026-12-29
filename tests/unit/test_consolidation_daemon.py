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
from cortex.engine.embeddings import EmbeddingError, FastEmbedder
from cortex.engine.reflection import (
    ReflectionUsage,
    ReflectionValidationError,
    report_reflection_usage,
)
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
async def test_daemon_tracks_manual_and_automatic_reflection_usage_separately():
    ep1 = _make_ep(
        "00000000-0000-0000-0000-000000000051",
        datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc),
    )
    ep2 = _make_ep(
        "00000000-0000-0000-0000-000000000052",
        datetime(2026, 12, 30, 12, 1, tzinfo=timezone.utc),
    )
    fake_pg = _FakePostgresStore([ep1, ep2])
    mock_neo4j = AsyncMock()
    mock_neo4j.applied_episode_ids.return_value = set()
    mock_neo4j.apply_episode_reconciliations.return_value = {
        "added": 0, "updated": 0, "invalidated": 0, "noop": 1,
    }

    class _UsageReportingProvider:
        provider_name = "anthropic"
        model = "fake-haiku"

        def __init__(self):
            self.call_idx = 0

        async def reflect(self, episodes):
            self.call_idx += 1
            if self.call_idx == 1:
                report_reflection_usage(
                    ReflectionUsage(
                        input_tokens=100,
                        output_tokens=20,
                        cache_read_input_tokens=10,
                        cache_creation_input_tokens=5,
                        usage_available=True,
                        provider="anthropic",
                        model="fake-haiku",
                    )
                )
            else:
                report_reflection_usage(
                    ReflectionUsage(
                        input_tokens=40,
                        output_tokens=10,
                        cache_read_input_tokens=8,
                        cache_creation_input_tokens=2,
                        usage_available=True,
                        provider="anthropic",
                        model="fake-haiku",
                    )
                )
            return [EpisodeReconciliation(event_id=ep.event_id, instructions=[]) for ep in episodes]

    daemon = ConsolidationDaemon(
        postgres_store=fake_pg,
        neo4j_store=mock_neo4j,
        reflection_provider=_UsageReportingProvider(),
    )

    await daemon.consolidate_batch(limit=1)
    await daemon.run_cycle(limit=1)
    # Empty batch must not increment provider call counts.
    await daemon.run_cycle(limit=5)

    snap = daemon.telemetry.snapshot(pending_episodes=0, pending_scope="process")
    assert snap["schema_version"] == 1
    assert snap["scope"] == "process"
    assert snap["provider"] == "anthropic"
    assert snap["model"] == "fake-haiku"
    assert snap["telemetry_status"] == "complete"
    assert snap["telemetry_complete"] is True
    assert snap["automatic_calls_tracked"] is True
    assert snap["settled"] is True
    assert snap["manual_calls"] == 1
    assert snap["automatic_calls"] == 1
    assert snap["calls"] == 2
    assert snap["events_consolidated"] == 2
    assert snap["manual_input_tokens"] == 100
    assert snap["manual_output_tokens"] == 20
    assert snap["manual_cache_read_input_tokens"] == 10
    assert snap["manual_cache_creation_input_tokens"] == 5
    assert snap["automatic_input_tokens"] == 40
    assert snap["automatic_output_tokens"] == 10
    assert snap["automatic_cache_read_input_tokens"] == 8
    assert snap["automatic_cache_creation_input_tokens"] == 2
    assert snap["input_tokens"] == 140
    assert snap["output_tokens"] == 30
    assert snap["cache_read_input_tokens"] == 18
    assert snap["cache_creation_input_tokens"] == 7
    assert snap["incomplete_reasons"] == []

    # Pending episodes remaining -> incomplete / unsettled.
    unsettled = daemon.telemetry.snapshot(pending_episodes=1, pending_scope="session")
    assert unsettled["settled"] is False
    assert unsettled["telemetry_status"] == "incomplete"
    assert unsettled["telemetry_complete"] is False
    assert "pending_episodes_unsettled" in unsettled["incomplete_reasons"]

    # Missing pending count -> unconfirmed.
    unknown_pending = daemon.telemetry.snapshot(pending_episodes=None, pending_scope="session")
    assert unknown_pending["settled"] is None
    assert unknown_pending["telemetry_status"] == "unconfirmed"
    assert unknown_pending["telemetry_complete"] is False
    assert "pending_episode_count_unavailable" in unknown_pending["incomplete_reasons"]


@pytest.mark.asyncio
async def test_daemon_marks_unavailable_usage_and_failures_incomplete():
    ep = _make_ep(
        "00000000-0000-0000-0000-000000000061",
        datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc),
    )

    # Case 1: Provider succeeds without emitting usage -> usage_unavailable_calls=1, totals=None.
    pg1 = _FakePostgresStore([ep])
    neo4j1 = AsyncMock()
    neo4j1.applied_episode_ids.return_value = set()
    neo4j1.apply_episode_reconciliations.return_value = {
        "added": 0, "updated": 0, "invalidated": 0, "noop": 0,
    }

    class _SilentProvider:
        async def reflect(self, episodes):
            return [EpisodeReconciliation(event_id=e.event_id, instructions=[]) for e in episodes]

    d1 = ConsolidationDaemon(pg1, neo4j1, reflection_provider=_SilentProvider())
    await d1.run_cycle(limit=5)
    s1 = d1.telemetry.snapshot(pending_episodes=0, pending_scope="process")
    assert s1["telemetry_status"] == "incomplete"
    assert s1["usage_unavailable_calls"] == 1
    assert s1["failed_calls"] == 0
    assert s1["input_tokens"] is None
    assert s1["output_tokens"] is None
    assert "provider_usage_unavailable" in s1["incomplete_reasons"]

    # Case 2: Provider emits valid usage then fails validation -> failed_calls=1, batch_failures=0.
    pg2 = _FakePostgresStore([ep])
    neo4j2 = AsyncMock()
    neo4j2.applied_episode_ids.return_value = set()

    class _BadAfterUsageProvider:
        async def reflect(self, episodes):
            report_reflection_usage(
                ReflectionUsage(
                    input_tokens=50,
                    output_tokens=5,
                    cache_read_input_tokens=0,
                    cache_creation_input_tokens=0,
                    usage_available=True,
                    provider="anthropic",
                    model="fake",
                )
            )
            return []  # Missing episode -> ReflectionValidationError

    d2 = ConsolidationDaemon(pg2, neo4j2, reflection_provider=_BadAfterUsageProvider())
    with pytest.raises(ReflectionValidationError):
        await d2.consolidate_batch(limit=5)
    s2 = d2.telemetry.snapshot(pending_episodes=1, pending_scope="process")
    assert s2["telemetry_status"] == "incomplete"
    assert s2["failed_calls"] == 1
    assert s2["batch_failures"] == 0
    assert s2["usage_unavailable_calls"] == 0
    assert s2["input_tokens"] is None
    assert "consolidation_call_failed" in s2["incomplete_reasons"]

    # Case 3: Neo4j apply fails after successful reflection -> batch_failures=1, incomplete.
    pg3 = _FakePostgresStore([ep])
    neo4j3 = AsyncMock()
    neo4j3.applied_episode_ids.return_value = set()
    neo4j3.apply_episode_reconciliations.side_effect = RuntimeError("neo4j down")

    class _GoodProvider:
        async def reflect(self, episodes):
            report_reflection_usage(
                ReflectionUsage(
                    input_tokens=20,
                    output_tokens=5,
                    cache_read_input_tokens=0,
                    cache_creation_input_tokens=0,
                    usage_available=True,
                    provider="anthropic",
                    model="fake",
                )
            )
            return [EpisodeReconciliation(event_id=e.event_id, instructions=[]) for e in episodes]

    d3 = ConsolidationDaemon(pg3, neo4j3, reflection_provider=_GoodProvider())
    with pytest.raises(RuntimeError, match="neo4j down"):
        await d3.consolidate_batch(limit=5)
    s3 = d3.telemetry.snapshot(pending_episodes=1, pending_scope="process")
    assert s3["telemetry_status"] == "incomplete"
    assert s3["failed_calls"] == 0
    assert s3["batch_failures"] == 1
    assert s3["input_tokens"] is None
    assert "consolidation_call_failed" in s3["incomplete_reasons"]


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


@pytest.mark.asyncio
async def test_daemon_tracks_manual_and_automatic_reflection_usage_separately():
    ep1 = _make_ep(
        "00000000-0000-0000-0000-000000000051",
        datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc),
    )
    ep2 = _make_ep(
        "00000000-0000-0000-0000-000000000052",
        datetime(2026, 12, 30, 12, 1, tzinfo=timezone.utc),
    )
    fake_pg = _FakePostgresStore([ep1, ep2])
    mock_neo4j = AsyncMock()
    mock_neo4j.applied_episode_ids.return_value = set()
    mock_neo4j.apply_episode_reconciliations.return_value = {
        "added": 0, "updated": 0, "invalidated": 0, "noop": 1,
    }

    class _UsageReportingProvider:
        provider_name = "anthropic"
        model = "fake-haiku"

        def __init__(self):
            self.call_idx = 0

        async def reflect(self, episodes):
            self.call_idx += 1
            if self.call_idx == 1:
                report_reflection_usage(
                    ReflectionUsage(
                        input_tokens=100,
                        output_tokens=20,
                        cache_read_input_tokens=10,
                        cache_creation_input_tokens=5,
                        usage_available=True,
                        provider="anthropic",
                        model="fake-haiku",
                    )
                )
            else:
                report_reflection_usage(
                    ReflectionUsage(
                        input_tokens=40,
                        output_tokens=10,
                        cache_read_input_tokens=8,
                        cache_creation_input_tokens=2,
                        usage_available=True,
                        provider="anthropic",
                        model="fake-haiku",
                    )
                )
            return [EpisodeReconciliation(event_id=ep.event_id, instructions=[]) for ep in episodes]

    daemon = ConsolidationDaemon(
        postgres_store=fake_pg,
        neo4j_store=mock_neo4j,
        reflection_provider=_UsageReportingProvider(),
    )

    await daemon.consolidate_batch(limit=1)
    await daemon.run_cycle(limit=1)
    # Empty batch must not increment provider call counts.
    await daemon.run_cycle(limit=5)

    snap = daemon.telemetry.snapshot(pending_episodes=0, pending_scope="process")
    assert snap["schema_version"] == 1
    assert snap["scope"] == "process"
    assert snap["provider"] == "anthropic"
    assert snap["model"] == "fake-haiku"
    assert snap["telemetry_status"] == "complete"
    assert snap["telemetry_complete"] is True
    assert snap["automatic_calls_tracked"] is True
    assert snap["settled"] is True
    assert snap["manual_calls"] == 1
    assert snap["automatic_calls"] == 1
    assert snap["calls"] == 2
    assert snap["events_consolidated"] == 2
    assert snap["manual_input_tokens"] == 100
    assert snap["manual_output_tokens"] == 20
    assert snap["manual_cache_read_input_tokens"] == 10
    assert snap["manual_cache_creation_input_tokens"] == 5
    assert snap["automatic_input_tokens"] == 40
    assert snap["automatic_output_tokens"] == 10
    assert snap["automatic_cache_read_input_tokens"] == 8
    assert snap["automatic_cache_creation_input_tokens"] == 2
    assert snap["input_tokens"] == 140
    assert snap["output_tokens"] == 30
    assert snap["cache_read_input_tokens"] == 18
    assert snap["cache_creation_input_tokens"] == 7
    assert snap["incomplete_reasons"] == []

    # Pending episodes remaining -> incomplete / unsettled.
    unsettled = daemon.telemetry.snapshot(pending_episodes=1, pending_scope="session")
    assert unsettled["settled"] is False
    assert unsettled["telemetry_status"] == "incomplete"
    assert unsettled["telemetry_complete"] is False
    assert "pending_episodes_unsettled" in unsettled["incomplete_reasons"]

    # Missing pending count -> unconfirmed.
    unknown_pending = daemon.telemetry.snapshot(pending_episodes=None, pending_scope="session")
    assert unknown_pending["settled"] is None
    assert unknown_pending["telemetry_status"] == "unconfirmed"
    assert unknown_pending["telemetry_complete"] is False
    assert "pending_episode_count_unavailable" in unknown_pending["incomplete_reasons"]


@pytest.mark.asyncio
async def test_daemon_marks_unavailable_usage_and_failures_incomplete():
    ep = _make_ep(
        "00000000-0000-0000-0000-000000000061",
        datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc),
    )

    # Case 1: Provider succeeds without emitting usage -> usage_unavailable_calls=1, totals=None.
    pg1 = _FakePostgresStore([ep])
    neo4j1 = AsyncMock()
    neo4j1.applied_episode_ids.return_value = set()
    neo4j1.apply_episode_reconciliations.return_value = {
        "added": 0, "updated": 0, "invalidated": 0, "noop": 0,
    }

    class _SilentProvider:
        async def reflect(self, episodes):
            return [EpisodeReconciliation(event_id=e.event_id, instructions=[]) for e in episodes]

    d1 = ConsolidationDaemon(pg1, neo4j1, reflection_provider=_SilentProvider())
    await d1.run_cycle(limit=5)
    s1 = d1.telemetry.snapshot(pending_episodes=0, pending_scope="process")
    assert s1["telemetry_status"] == "incomplete"
    assert s1["usage_unavailable_calls"] == 1
    assert s1["failed_calls"] == 0
    assert s1["input_tokens"] is None
    assert s1["output_tokens"] is None
    assert "provider_usage_unavailable" in s1["incomplete_reasons"]

    # Case 2: Provider emits valid usage then fails validation -> failed_calls=1, batch_failures=0.
    pg2 = _FakePostgresStore([ep])
    neo4j2 = AsyncMock()
    neo4j2.applied_episode_ids.return_value = set()

    class _BadAfterUsageProvider:
        async def reflect(self, episodes):
            report_reflection_usage(
                ReflectionUsage(
                    input_tokens=50,
                    output_tokens=5,
                    cache_read_input_tokens=0,
                    cache_creation_input_tokens=0,
                    usage_available=True,
                    provider="anthropic",
                    model="fake",
                )
            )
            return []  # Missing episode -> ReflectionValidationError

    d2 = ConsolidationDaemon(pg2, neo4j2, reflection_provider=_BadAfterUsageProvider())
    with pytest.raises(ReflectionValidationError):
        await d2.consolidate_batch(limit=5)
    s2 = d2.telemetry.snapshot(pending_episodes=1, pending_scope="process")
    assert s2["telemetry_status"] == "incomplete"
    assert s2["failed_calls"] == 1
    assert s2["batch_failures"] == 0
    assert s2["usage_unavailable_calls"] == 0
    assert s2["input_tokens"] is None
    assert "consolidation_call_failed" in s2["incomplete_reasons"]

    # Case 3: Neo4j apply fails after successful reflection -> batch_failures=1, incomplete.
    pg3 = _FakePostgresStore([ep])
    neo4j3 = AsyncMock()
    neo4j3.applied_episode_ids.return_value = set()
    neo4j3.apply_episode_reconciliations.side_effect = RuntimeError("neo4j down")

    class _GoodProvider:
        async def reflect(self, episodes):
            report_reflection_usage(
                ReflectionUsage(
                    input_tokens=20,
                    output_tokens=5,
                    cache_read_input_tokens=0,
                    cache_creation_input_tokens=0,
                    usage_available=True,
                    provider="anthropic",
                    model="fake",
                )
            )
            return [EpisodeReconciliation(event_id=e.event_id, instructions=[]) for e in episodes]

    d3 = ConsolidationDaemon(pg3, neo4j3, reflection_provider=_GoodProvider())
    with pytest.raises(RuntimeError, match="neo4j down"):
        await d3.consolidate_batch(limit=5)
    s3 = d3.telemetry.snapshot(pending_episodes=1, pending_scope="process")
    assert s3["telemetry_status"] == "incomplete"
    assert s3["failed_calls"] == 0
    assert s3["batch_failures"] == 1
    assert s3["input_tokens"] is None
    assert "consolidation_call_failed" in s3["incomplete_reasons"]


@pytest.mark.asyncio
async def test_daemon_prepares_cold_fast_embedder_outside_claim_and_graph_write():
    events: list[str] = []
    factory_calls: list[str] = []

    class _FakeModel:
        embedding_size = 4

        def embed(self, docs):
            for _ in docs:
                yield [0.1, 0.2, 0.3, 0.4]

    def factory(model_name: str):
        events.append("embedder.load")
        factory_calls.append(model_name)
        return _FakeModel()

    embedder = FastEmbedder(model_name="test/fake-4d", dimension=4, model_factory=factory)
    assert embedder.is_loaded is False

    ep1 = _make_ep(
        "00000000-0000-0000-0000-000000000071",
        datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc),
    )
    ep2 = _make_ep(
        "00000000-0000-0000-0000-000000000072",
        datetime(2026, 12, 30, 12, 1, tzinfo=timezone.utc),
    )
    base_pg = _FakePostgresStore([ep1, ep2])

    class _TrackingPg:
        @asynccontextmanager
        async def claim_batch(self, limit: int = 25, session_id: str | None = None):
            assert embedder.is_loaded is True
            events.append("pg.claim")
            async with base_pg.claim_batch(limit=limit, session_id=session_id) as batch:
                yield batch

    class _TrackingNeo4j:
        def __init__(self):
            self.receipts: set[UUID] = set()

        async def applied_episode_ids(self, event_ids):
            assert embedder.is_loaded is True
            events.append("neo4j.applied_episode_ids")
            return {eid for eid in event_ids if eid in self.receipts}

        async def apply_episode_reconciliations(self, episodes, results, *, embedder=None):
            assert embedder is not None and embedder.is_loaded is True
            events.append("neo4j.apply")
            self.receipts.update(ep.event_id for ep in episodes)
            return {"added": 1, "updated": 0, "invalidated": 0, "noop": 0}

    daemon = ConsolidationDaemon(
        postgres_store=_TrackingPg(),
        neo4j_store=_TrackingNeo4j(),
        embedder=embedder,
    )

    assert await daemon.run_cycle(limit=1) == 1
    assert await daemon.run_cycle(limit=1) == 1
    assert factory_calls == ["test/fake-4d"]
    assert events == [
        "embedder.load",
        "pg.claim",
        "neo4j.applied_episode_ids",
        "neo4j.apply",
        "pg.claim",
        "neo4j.applied_episode_ids",
        "neo4j.apply",
    ]


@pytest.mark.asyncio
async def test_daemon_skips_claim_and_graph_write_when_embedder_prepare_fails():
    secret = "EPISODE_SECRET_DO_NOT_LEAK"
    attempts = 0

    async def no_sleep(_seconds: float) -> None:
        return None

    def failing_factory(model_name: str):
        nonlocal attempts
        attempts += 1
        raise RuntimeError(f"network down: {secret}")

    embedder = FastEmbedder(
        model_name="test/fake-4d",
        dimension=4,
        model_factory=failing_factory,
        prepare_max_attempts=2,
        prepare_retry_initial_delay_seconds=0.0,
        prepare_retry_max_delay_seconds=0.0,
        sleep=no_sleep,
    )

    claim_called = False

    class _TrackingPg:
        @asynccontextmanager
        async def claim_batch(self, limit: int = 25, session_id: str | None = None):
            nonlocal claim_called
            claim_called = True
            yield _FakeBatch([])

    mock_neo4j = AsyncMock()
    daemon = ConsolidationDaemon(
        postgres_store=_TrackingPg(),
        neo4j_store=mock_neo4j,
        embedder=embedder,
    )

    with pytest.raises(EmbeddingError) as exc_info:
        await daemon.consolidate_batch(limit=5)

    assert attempts == 2
    assert claim_called is False
    mock_neo4j.applied_episode_ids.assert_not_called()
    mock_neo4j.apply_episode_reconciliations.assert_not_called()
    assert secret not in str(exc_info.value)
    snap = daemon.telemetry.snapshot(pending_episodes=1, pending_scope="process")
    assert snap["batch_failures"] == 1
    assert snap["in_flight_calls"] == 0
    assert snap["telemetry_status"] == "incomplete"
