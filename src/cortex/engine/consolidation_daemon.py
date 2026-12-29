import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional
from uuid import UUID

from cortex.config import CortexConfig
from cortex.core.models import (
    EpisodicEvent,
    EventType,
    GraphNode,
    OutcomeStatus,
    ReconciliationAction,
    ReconciliationInstruction,
)
from cortex.engine.reflection import (
    REFLECTION_SYSTEM_PROMPT,
    ReflectionProvider,
    build_reflection_provider,
    validate_reconciliation_batch,
)
from cortex.storage.neo4j_store import Neo4jGraphStore
from cortex.storage.postgres_store import PostgresEpisodicStore

CONSOLIDATION_PROMPT = REFLECTION_SYSTEM_PROMPT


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
    ) -> None:
        self.pg = postgres_store
        self.neo4j = neo4j_store
        self.config = config or CortexConfig()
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

    async def run_cycle(self, limit: int = 25) -> int:
        records = await self.pg.fetch_unconsolidated_batch(limit=limit)
        if not records:
            return 0

        episodes = [_record_to_event(r) for r in records]
        episodes.sort(key=lambda ep: (ep.valid_time, str(ep.event_id)))
        event_ids: List[UUID] = [ep.event_id for ep in episodes]

        if self.reflection_provider is not None:
            results = await self.reflection_provider.reflect(episodes)
            validated = validate_reconciliation_batch(episodes, results)
            await self.neo4j.apply_episode_reconciliations(episodes, validated)
            await self.pg.mark_consolidated(event_ids)
            return len(event_ids)

        # Fallback when reflection provider is disabled: structural extraction only
        instructions: List[ReconciliationInstruction] = []
        for ep in episodes:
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

        if instructions:
            await self.apply_reconciliation(instructions)
        await self.pg.mark_consolidated(event_ids)
        return len(event_ids)
