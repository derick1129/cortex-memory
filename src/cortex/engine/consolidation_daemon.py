import asyncio
from dataclasses import dataclass, field
import json
import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence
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
from cortex.engine.embeddings import Embedder, prepare_embedder
from cortex.engine.reflection import (
    DEFAULT_REFLECTION_TIMEOUT_SECONDS,
    REFLECTION_SYSTEM_PROMPT,
    ReflectionProvider,
    ReflectionUsage,
    build_reflection_provider,
    capture_reflection_usage,
    validate_reconciliation_batch,
)
from cortex.storage.neo4j_store import Neo4jGraphStore
from cortex.storage.postgres_store import PostgresEpisodicStore

CONSOLIDATION_PROMPT = REFLECTION_SYSTEM_PROMPT
DEFAULT_STORE_TIMEOUT_SECONDS = 10.0
TELEMETRY_SCHEMA_VERSION = 1

ConsolidationTrigger = Literal["manual", "automatic"]


def _is_non_negative_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= 0


def _empty_mutation_counts() -> Dict[str, int]:
    return {"added": 0, "updated": 0, "invalidated": 0, "noop": 0}


@dataclass
class _SourceUsageCounters:
    calls: int = 0
    failed_calls: int = 0
    usage_unavailable_calls: int = 0
    in_flight_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    def is_complete(self) -> bool:
        return (
            self.failed_calls == 0
            and self.usage_unavailable_calls == 0
            and self.in_flight_calls == 0
        )


@dataclass
class ConsolidationTelemetry:
    """Process-scoped, payload-free usage and outcome accounting for consolidation."""

    provider: Optional[str] = None
    model: Optional[str] = None
    provider_enabled: bool = False
    manual: _SourceUsageCounters = field(default_factory=_SourceUsageCounters)
    automatic: _SourceUsageCounters = field(default_factory=_SourceUsageCounters)
    events_consolidated: int = 0
    graph_mutations: Dict[str, int] = field(default_factory=_empty_mutation_counts)
    batch_failures: int = 0

    def _source(self, trigger: ConsolidationTrigger) -> _SourceUsageCounters:
        if trigger == "manual":
            return self.manual
        if trigger == "automatic":
            return self.automatic
        raise ValueError(f"Unsupported consolidation trigger: {trigger!r}")

    def begin_call(self, trigger: ConsolidationTrigger) -> None:
        self._source(trigger).in_flight_calls += 1

    def end_call(self, trigger: ConsolidationTrigger) -> None:
        counters = self._source(trigger)
        if counters.in_flight_calls > 0:
            counters.in_flight_calls -= 1

    def record_provider_call(
        self,
        trigger: ConsolidationTrigger,
        observations: Sequence[ReflectionUsage],
        *,
        failed: bool = False,
    ) -> None:
        counters = self._source(trigger)
        counters.calls += 1
        if failed:
            counters.failed_calls += 1
        if not observations:
            counters.usage_unavailable_calls += 1
            return
        for obs in observations:
            if (
                obs.usage_available
                and _is_non_negative_int(obs.input_tokens)
                and _is_non_negative_int(obs.output_tokens)
                and _is_non_negative_int(obs.cache_read_input_tokens)
                and _is_non_negative_int(obs.cache_creation_input_tokens)
            ):
                counters.input_tokens += int(obs.input_tokens)  # type: ignore[arg-type]
                counters.output_tokens += int(obs.output_tokens)  # type: ignore[arg-type]
                counters.cache_read_input_tokens += int(obs.cache_read_input_tokens)  # type: ignore[arg-type]
                counters.cache_creation_input_tokens += int(obs.cache_creation_input_tokens)  # type: ignore[arg-type]
                if self.provider is None and obs.provider:
                    self.provider = obs.provider
                if self.model is None and obs.model:
                    self.model = obs.model
            else:
                counters.usage_unavailable_calls += 1

    def record_batch_failure(self) -> None:
        self.batch_failures += 1

    def record_batch_result(
        self,
        *,
        events_consolidated: int,
        graph_mutations: Mapping[str, int],
    ) -> None:
        self.events_consolidated += int(events_consolidated)
        for key in ("added", "updated", "invalidated", "noop"):
            self.graph_mutations[key] += int(graph_mutations.get(key, 0) or 0)

    def snapshot(
        self,
        *,
        pending_episodes: Optional[int] = None,
        pending_scope: Optional[Literal["process", "session"]] = None,
        pending_query_failed: bool = False,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return a JSON-serializable, payload-free snapshot of process-scoped counters."""
        failed_calls = self.manual.failed_calls + self.automatic.failed_calls
        usage_unavailable_calls = (
            self.manual.usage_unavailable_calls + self.automatic.usage_unavailable_calls
        )
        in_flight_calls = self.manual.in_flight_calls + self.automatic.in_flight_calls
        manual_calls = self.manual.calls
        automatic_calls = self.automatic.calls
        total_calls = manual_calls + automatic_calls

        incomplete_reasons: List[str] = []
        if failed_calls > 0 or self.batch_failures > 0:
            incomplete_reasons.append("consolidation_call_failed")
        if usage_unavailable_calls > 0:
            incomplete_reasons.append("provider_usage_unavailable")
        if in_flight_calls > 0:
            incomplete_reasons.append("consolidation_in_flight")

        usage_complete = (
            failed_calls == 0
            and self.batch_failures == 0
            and usage_unavailable_calls == 0
            and in_flight_calls == 0
        )

        settled: Optional[bool]
        if pending_query_failed:
            settled = None
            incomplete_reasons.append("pending_episode_count_unavailable")
        elif pending_episodes is None:
            settled = None
            incomplete_reasons.append("pending_episode_count_unavailable")
        elif pending_episodes > 0:
            settled = False
            incomplete_reasons.append("pending_episodes_unsettled")
        else:
            settled = in_flight_calls == 0

        if not usage_complete:
            telemetry_status = "incomplete"
            telemetry_complete = False
        elif pending_episodes is not None and pending_episodes > 0:
            telemetry_status = "incomplete"
            telemetry_complete = False
        elif pending_query_failed:
            telemetry_status = "incomplete"
            telemetry_complete = False
        elif settled is True:
            telemetry_status = "complete"
            telemetry_complete = True
        else:
            telemetry_status = "unconfirmed"
            telemetry_complete = False

        manual_ok = self.manual.is_complete() and self.batch_failures == 0
        auto_ok = self.automatic.is_complete() and self.batch_failures == 0

        payload: Dict[str, Any] = {
            "schema_version": TELEMETRY_SCHEMA_VERSION,
            "scope": "process",
            "provider": self.provider,
            "model": self.model,
            "provider_enabled": self.provider_enabled,
            "telemetry_status": telemetry_status,
            "telemetry_complete": telemetry_complete,
            "usage_complete": usage_complete,
            "automatic_calls_tracked": True,
            "manual_calls": manual_calls,
            "automatic_calls": automatic_calls,
            "calls": total_calls,
            "failed_calls": failed_calls,
            "batch_failures": self.batch_failures,
            "usage_unavailable_calls": usage_unavailable_calls,
            "in_flight_calls": in_flight_calls,
            "pending_scope": pending_scope,
            "pending_episodes": pending_episodes,
            "settled": settled,
            "events_consolidated": self.events_consolidated,
            "graph_mutations": dict(self.graph_mutations),
            "input_tokens": (
                self.manual.input_tokens + self.automatic.input_tokens if usage_complete else None
            ),
            "output_tokens": (
                self.manual.output_tokens + self.automatic.output_tokens if usage_complete else None
            ),
            "cache_read_input_tokens": (
                self.manual.cache_read_input_tokens + self.automatic.cache_read_input_tokens
                if usage_complete
                else None
            ),
            "cache_creation_input_tokens": (
                self.manual.cache_creation_input_tokens + self.automatic.cache_creation_input_tokens
                if usage_complete
                else None
            ),
            "manual_input_tokens": self.manual.input_tokens if manual_ok else None,
            "manual_output_tokens": self.manual.output_tokens if manual_ok else None,
            "manual_cache_read_input_tokens": (
                self.manual.cache_read_input_tokens if manual_ok else None
            ),
            "manual_cache_creation_input_tokens": (
                self.manual.cache_creation_input_tokens if manual_ok else None
            ),
            "automatic_input_tokens": self.automatic.input_tokens if auto_ok else None,
            "automatic_output_tokens": self.automatic.output_tokens if auto_ok else None,
            "automatic_cache_read_input_tokens": (
                self.automatic.cache_read_input_tokens if auto_ok else None
            ),
            "automatic_cache_creation_input_tokens": (
                self.automatic.cache_creation_input_tokens if auto_ok else None
            ),
            "incomplete_reasons": incomplete_reasons,
        }
        if session_id is not None:
            payload["session_id"] = session_id
        return payload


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
            resolved_provider = getattr(reflection_provider, "provider_name", None) or (
                self.config.llm_provider if self.config.llm_provider != "disabled" else "custom"
            )
            resolved_model = getattr(reflection_provider, "model", None) or (
                self.config.llm_model or None
            )
        else:
            self.reflection_provider = build_reflection_provider(self.config)
            if self.reflection_provider is not None:
                resolved_provider = getattr(self.reflection_provider, "provider_name", None) or (
                    self.config.llm_provider
                )
                resolved_model = getattr(self.reflection_provider, "model", None) or (
                    self.config.llm_model or None
                )
            else:
                resolved_provider = "disabled"
                resolved_model = None
        self.telemetry = ConsolidationTelemetry(
            provider=resolved_provider,
            model=resolved_model,
            provider_enabled=self.reflection_provider is not None,
        )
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
        *,
        trigger: ConsolidationTrigger = "manual",
    ) -> ConsolidationResult:
        if trigger not in ("manual", "automatic"):
            raise ValueError(f"Unsupported consolidation trigger: {trigger!r}")
        self.telemetry.begin_call(trigger)
        provider_failed = False
        try:
            if self.embedder is not None:
                await prepare_embedder(self.embedder)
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
                        with capture_reflection_usage() as captured_usage:
                            try:
                                results = await asyncio.wait_for(
                                    self.reflection_provider.reflect(pending_episodes),
                                    timeout=self.reflection_timeout,
                                )
                                validated = validate_reconciliation_batch(pending_episodes, results)
                            except BaseException:
                                provider_failed = True
                                raise
                            finally:
                                self.telemetry.record_provider_call(
                                    trigger,
                                    captured_usage,
                                    failed=provider_failed,
                                )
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
                self.telemetry.record_batch_result(
                    events_consolidated=len(episodes),
                    graph_mutations=counts,
                )
                return ConsolidationResult(
                    events_consolidated=len(episodes),
                    graph_mutations=counts,
                )
        except BaseException:
            if not provider_failed:
                self.telemetry.record_batch_failure()
            raise
        finally:
            self.telemetry.end_call(trigger)

    async def run_cycle(
        self,
        limit: int = 25,
        session_id: Optional[str] = None,
        *,
        trigger: ConsolidationTrigger = "automatic",
    ) -> int:
        result = await self.consolidate_batch(
            limit=limit,
            session_id=session_id,
            trigger=trigger,
        )
        return result.events_consolidated
