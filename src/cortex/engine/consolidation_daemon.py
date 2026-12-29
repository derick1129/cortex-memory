import asyncio
from dataclasses import dataclass
import json
import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional
from uuid import UUID

from cortex.config import CortexConfig
from cortex.core.models import (
    EpisodeReconciliation,
    EpisodicEvent,
    EventType,
    GraphNode,
    OutcomeStatus,
    ReconciliationAction,
    ReconciliationInstruction,
)
from cortex.engine.embeddings import Embedder
from cortex.engine.reflection import (
    DEFAULT_REFLECTION_TIMEOUT_SECONDS,
    REFLECTION_SYSTEM_PROMPT,
    ReflectionProvider,
    build_reflection_provider,
    validate_reconciliation_batch,
)
from cortex.storage.neo4j_store import Neo4jGraphStore
from cortex.storage.postgres_store import PostgresEpisodicStore

CONSOLIDATION_PROMPT = REFLECTION_SYSTEM_PROMPT
DEFAULT_STORE_TIMEOUT_SECONDS = 10.0


def _empty_mutation_counts() -> Dict[str, int]:
    return {"added": 0, "updated": 0, "invalidated": 0, "noop": 0}


def _validate_timeout(timeout: float, name: str) -> float:
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError(f"{name} must be a positive finite number, got {timeout!r}")
    return float(timeout)


@dataclass(frozen=True)
class ConsolidationResult:
    events_consolidated: int
    graph_mutations: Dict[str, int]


def _record_to_event(record: Mapping[str, Any]) -> EpisodicEvent:
    raw_payload = record["payload"]
    payload = json.loads(raw_payload) if isinstance(raw_payload, str) else dict(raw_payload)
    valid_time = record["valid_time"]
    if isinstance(valid_time, str):
        valid_time = datetime.fromisoformat(valid_time)
    if valid_time.tzinfo is None:
        valid_time = valid_time.replace(tzinfo=timezone.utc)
    recorded_time = record.get("recorded_time") or valid_time
    if isinstance(recorded_time, str):
        recorded_time = datetime.fromisoformat(recorded_time)
    event_id = record["event_id"]
    if not isinstance(event_id, UUID):
        event_id = UUID(str(event_id))
    return EpisodicEvent(
        event_id=event_id,
        session_id=str(record["session_id"]),
        turn_index=int(record["turn_index"]),
        valid_time=valid_time,
        recorded_time=recorded_time,
        event_type=EventType(record["event_type"]),
        target_entity=record.get("target_entity"),
        payload=payload,
        outcome_status=OutcomeStatus(record["outcome_status"]),
        content_hash=str(record.get("content_hash") or ""),
    )


class ConsolidationDaemon:
    def __init__(
        self,
        postgres_store: PostgresEpisodicStore,
        neo4j_store: Neo4jGraphStore,
        config: Optional[CortexConfig] = None,
        reflection_provider: Optional[ReflectionProvider] = None,
        embedder: Optional[Embedder] = None,
        reflection_timeout: float = DEFAULT_REFLECTION_TIMEOUT_SECONDS,
        store_timeout: float = DEFAULT_STORE_TIMEOUT_SECONDS,
    ) -> None:
        self.pg = postgres_store
        self.neo4j = neo4j_store
        self.config = config or CortexConfig()
        self.embedder: Optional[Embedder] = embedder
        self.reflection_timeout = _validate_timeout(reflection_timeout, "reflection_timeout")
        self.store_timeout = _validate_timeout(store_timeout, "store_timeout")
        if reflection_provider is not None:
            self.reflection_provider: Optional[ReflectionProvider] = reflection_provider
        else:
            self.reflection_provider = build_reflection_provider(self.config)
        self._running = False

    async def apply_reconciliation(self, instructions: List[ReconciliationInstruction]) -> Dict[str, int]:
        counts = {"added": 0, "updated": 0, "invalidated": 0, "noop": 0}
        for inst in instructions:
            if inst.action == ReconciliationAction.NOOP:
                counts["noop"] += 1
                continue
            if inst.action == ReconciliationAction.DELETE and inst.target_type == "RELATIONSHIP":
                assert inst.source_id and inst.target_id and inst.rel_type
                await self.neo4j.invalidate_relationship(inst.source_id, inst.target_id, inst.rel_type)
                counts["invalidated"] += 1
            elif inst.action == ReconciliationAction.ADD and inst.target_type == "NODE" and inst.node_data:
                await self.neo4j.upsert_node(inst.node_data)
                counts["added"] += 1
            elif inst.action == ReconciliationAction.ADD and inst.target_type == "RELATIONSHIP" and inst.relationship_data:
                await self.neo4j.create_bi_temporal_relationship(inst.relationship_data)
                counts["added"] += 1
        return counts

    def _build_structural_reconciliations(
        self,
        episodes: List[EpisodicEvent],
    ) -> List[EpisodeReconciliation]:
        reconciliations: List[EpisodeReconciliation] = []
        for ep in episodes:
            instructions: List[ReconciliationInstruction] = []
            target = ep.target_entity
            if target and ep.event_type in (EventType.FILE_EDIT, EventType.GIT_COMMIT):
                instructions.append(
                    ReconciliationInstruction(
                        action=ReconciliationAction.ADD,
                        target_type="NODE",
                        node_data=GraphNode(
                            id=target,
                            name=target.split("/")[-1],
                            labels=["CodeEntity"],
                            properties={"last_seen": ep.valid_time.isoformat()},
                        ),
                        reasoning=f"Entity updated in event {ep.event_id}",
                    )
                )
            reconciliations.append(
                EpisodeReconciliation(event_id=ep.event_id, instructions=instructions)
            )
        return reconciliations

    async def consolidate_batch(
        self,
        limit: int = 25,
        session_id: Optional[str] = None,
    ) -> ConsolidationResult:
        async with self.pg.claim_batch(limit=limit, session_id=session_id) as batch:
            if not batch.episodes:
                return ConsolidationResult(
                    events_consolidated=0,
                    graph_mutations=_empty_mutation_counts(),
                )

            episodes = sorted(
                batch.episodes,
                key=lambda ep: (ep.valid_time, str(ep.event_id)),
            )
            event_ids: List[UUID] = [ep.event_id for ep in episodes]

            already_applied = await asyncio.wait_for(
                self.neo4j.applied_episode_ids(event_ids),
                timeout=self.store_timeout,
            )
            pending_episodes = [ep for ep in episodes if ep.event_id not in already_applied]

            if pending_episodes:
                if self.reflection_provider is not None:
                    results = await asyncio.wait_for(
                        self.reflection_provider.reflect(pending_episodes),
                        timeout=self.reflection_timeout,
                    )
                    validated = validate_reconciliation_batch(pending_episodes, results)
                else:
                    validated = self._build_structural_reconciliations(pending_episodes)

                if self.embedder is not None:
                    apply_coro = self.neo4j.apply_episode_reconciliations(
                        pending_episodes,
                        validated,
                        embedder=self.embedder,
                    )
                else:
                    apply_coro = self.neo4j.apply_episode_reconciliations(
                        pending_episodes,
                        validated,
                    )
                graph_mutations = await asyncio.wait_for(
                    apply_coro,
                    timeout=self.store_timeout,
                )
                counts = dict(graph_mutations)
            else:
                counts = _empty_mutation_counts()

            await asyncio.wait_for(batch.complete(), timeout=self.store_timeout)
            return ConsolidationResult(
                events_consolidated=len(episodes),
                graph_mutations=counts,
            )

    async def run_cycle(
        self,
        limit: int = 25,
        session_id: Optional[str] = None,
    ) -> int:
        result = await self.consolidate_batch(limit=limit, session_id=session_id)
        return result.events_consolidated
