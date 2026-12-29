"""Neo4j Knowledge Graph and Native Vector Store implementation for Cortex Memory."""

import asyncio
from collections import deque
from datetime import datetime, timezone
import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from uuid import UUID

from neo4j import AsyncDriver, AsyncGraphDatabase, unit_of_work

from cortex.core.models import (
    ALLOWED_NODE_LABELS,
    ALLOWED_RELATIONSHIP_TYPES,
    EpisodeReconciliation,
    EpisodicEvent,
    GraphNode,
    GraphRelationship,
    RESERVED_GRAPH_PROPERTIES,
    ReconciliationAction,
    ReconciliationInstruction,
    derive_decision_id,
)


class DependencyCycleError(ValueError):
    """Raised when a DEPENDS_ON instruction introduces a temporally overlapping cycle."""


class MissingGraphEndpointError(ValueError):
    """Raised when a graph mutation references a node or active relationship that does not exist."""


DEFAULT_TX_TIMEOUT = 10.0
DEPENDENCY_LOCK_ID = "__cortex_depends_on_lock__"


def _validate_timeout(timeout: float) -> float:
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError(f"timeout must be a positive finite number, got {timeout!r}")
    return float(timeout)


def _to_utc_iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc).isoformat()
    return dt.astimezone(timezone.utc).isoformat()


def _parse_iso_utc(value: str) -> datetime:
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _intersect_intervals(
    a_start: datetime,
    a_end: Optional[datetime],
    b_start: datetime,
    b_end: Optional[datetime],
) -> Optional[Tuple[datetime, Optional[datetime]]]:
    start = a_start if a_start >= b_start else b_start
    if a_end is None:
        end = b_end
    elif b_end is None:
        end = a_end
    else:
        end = a_end if a_end <= b_end else b_end
    if end is not None and start >= end:
        return None
    return start, end


def _interval_contains(
    outer_start: datetime,
    outer_end: Optional[datetime],
    inner_start: datetime,
    inner_end: Optional[datetime],
) -> bool:
    if outer_start > inner_start:
        return False
    if outer_end is None:
        return True
    if inner_end is None:
        return False
    return inner_end <= outer_end


def _has_overlapping_dependency_path(
    edges: Sequence[Dict[str, Any]],
    start_node: str,
    goal_node: str,
    new_start: datetime,
    new_end: Optional[datetime],
) -> bool:
    """Return True iff a directed DEPENDS_ON path from start_node to goal_node shares a non-empty [start, end) overlap with [new_start, new_end)."""
    adjacency: Dict[str, List[Tuple[str, datetime, Optional[datetime]]]] = {}
    for edge in edges:
        src = edge.get("source_id")
        dst = edge.get("target_id")
        raw_start = edge.get("valid_from")
        raw_end = edge.get("valid_to")
        if src is None or dst is None or raw_start is None:
            continue
        edge_start = _parse_iso_utc(str(raw_start))
        edge_end = _parse_iso_utc(str(raw_end)) if raw_end is not None else None
        if _intersect_intervals(new_start, new_end, edge_start, edge_end) is None:
            continue
        adjacency.setdefault(str(src), []).append((str(dst), edge_start, edge_end))

    if start_node not in adjacency:
        return False

    seen: Dict[str, List[Tuple[datetime, Optional[datetime]]]] = {
        start_node: [(new_start, new_end)]
    }
    queue: deque[Tuple[str, datetime, Optional[datetime]]] = deque(
        [(start_node, new_start, new_end)]
    )

    while queue:
        cur, ov_start, ov_end = queue.popleft()
        for nxt, edge_start, edge_end in adjacency.get(cur, ()):
            overlap = _intersect_intervals(ov_start, ov_end, edge_start, edge_end)
            if overlap is None:
                continue
            if nxt == goal_node:
                return True
            ns, ne = overlap
            existing = seen.get(nxt)
            if existing and any(_interval_contains(ps, pe, ns, ne) for ps, pe in existing):
                continue
            if existing:
                seen[nxt] = [
                    (ps, pe)
                    for ps, pe in existing
                    if not _interval_contains(ns, ne, ps, pe)
                ]
                seen[nxt].append((ns, ne))
            else:
                seen[nxt] = [(ns, ne)]
            queue.append((nxt, ns, ne))

    return False


def _validate_properties_map(props: Dict[str, Any]) -> Dict[str, Any]:
    for key in props:
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Graph property names must be non-empty strings.")
        if key in RESERVED_GRAPH_PROPERTIES:
            raise ValueError(f"Reserved graph property name is not allowed: {key}")
    return dict(props)


class Neo4jGraphStore:
    """Tier 3 (Vector) & Tier 4 (Knowledge Graph) Neo4j Storage Engine."""

    def __init__(
        self,
        uri: str,
        user: str,
        password: str,
        embedding_dim: int = 1536,
        tx_timeout: float = DEFAULT_TX_TIMEOUT,
    ) -> None:
        self.uri = uri
        self.user = user
        self.password = password
        self.embedding_dim = embedding_dim
        self.tx_timeout = _validate_timeout(tx_timeout)
        self._driver: Optional[AsyncDriver] = None

    async def connect(self) -> None:
        """Connect to the Neo4j instance using the async driver."""
        if not self._driver:
            self._driver = AsyncGraphDatabase.driver(self.uri, auth=(self.user, self.password))

    async def disconnect(self) -> None:
        """Disconnect and close the driver."""
        if self._driver:
            await self._driver.close()
            self._driver = None

    async def initialize_schema(self) -> None:
        """Initialize uniqueness constraints and vector indexes."""
        assert self._driver is not None, "Neo4j driver is not connected."
        queries = [
            "CREATE CONSTRAINT unique_code_entity IF NOT EXISTS FOR (e:CodeEntity) REQUIRE e.id IS UNIQUE;",
            "CREATE CONSTRAINT unique_decision IF NOT EXISTS FOR (d:ArchitecturalDecision) REQUIRE d.id IS UNIQUE;",
            "CREATE CONSTRAINT unique_episode_receipt IF NOT EXISTS FOR (r:EpisodeReceipt) REQUIRE r.event_id IS UNIQUE;",
            "CREATE CONSTRAINT unique_dependency_lock IF NOT EXISTS FOR (l:DependencyLock) REQUIRE l.id IS UNIQUE;",
            f"""
            CREATE VECTOR INDEX entity_embeddings IF NOT EXISTS
            FOR (e:CodeEntity) ON (e.embedding)
            OPTIONS {{indexConfig: {{
              `vector.dimensions`: {self.embedding_dim},
              `vector.similarity_function`: 'cosine'
            }}}};
            """,
            f"""
            CREATE VECTOR INDEX decision_embeddings IF NOT EXISTS
            FOR (d:ArchitecturalDecision) ON (d.embedding)
            OPTIONS {{indexConfig: {{
              `vector.dimensions`: {self.embedding_dim},
              `vector.similarity_function`: 'cosine'
            }}}};
            """,
        ]
        async with self._driver.session() as session:
            for q in queries:
                await session.run(q)

    async def upsert_node(self, node: GraphNode) -> None:
        """Upsert a code or architectural node with its metadata and embedding."""
        assert self._driver is not None, "Neo4j driver is not connected."
        primary_label = node.labels[0] if node.labels else "CodeEntity"
        cypher = f"""
        MERGE (n:{primary_label} {{id: $id}})
        SET n.name = $name,
            n.embedding = $embedding,
            n += $properties
        """
        async with self._driver.session() as session:
            await session.run(
                cypher,
                id=node.id,
                name=node.name,
                embedding=node.embedding,
                properties=node.properties,
            )

    async def create_bi_temporal_relationship(self, rel: GraphRelationship) -> None:
        """Create a directed bi-temporal relationship with confidence score."""
        assert self._driver is not None, "Neo4j driver is not connected."
        cypher = f"""
        MATCH (from {{id: $source_id}}), (to {{id: $target_id}})
        CREATE (from)-[r:{rel.rel_type} {{
            valid_from: $valid_from,
            valid_to: $valid_to,
            confidence: $confidence
        }}]->(to)
        SET r += $properties
        """
        async with self._driver.session() as session:
            await session.run(
                cypher,
                source_id=rel.source_id,
                target_id=rel.target_id,
                valid_from=rel.valid_from.isoformat(),
                valid_to=rel.valid_to.isoformat() if rel.valid_to else None,
                confidence=rel.confidence,
                properties=rel.properties,
            )

    async def invalidate_relationship(
        self,
        source_id: str,
        target_id: str,
        rel_type: str,
        invalidated_at: Optional[datetime] = None,
    ) -> int:
        """Invalidate an active relationship by setting its valid_to timestamp."""
        assert self._driver is not None, "Neo4j driver is not connected."
        invalid_time = (invalidated_at or datetime.now(timezone.utc)).isoformat()
        cypher = f"""
        MATCH (from {{id: $source_id}})-[r:{rel_type}]->(to {{id: $target_id}})
        WHERE r.valid_to IS NULL
        SET r.valid_to = $invalid_time
        RETURN count(r) AS updated_count
        """
        async with self._driver.session() as session:
            result = await session.run(
                cypher,
                source_id=source_id,
                target_id=target_id,
                invalid_time=invalid_time,
            )
            record = await result.single()
            return int(record["updated_count"] if record else 0)

    async def vector_search(self, embedding: List[float], top_k: int = 10) -> List[Dict[str, Any]]:
        """Perform cosine similarity search on code entity vector embeddings."""
        assert self._driver is not None, "Neo4j driver is not connected."
        cypher = """
        CALL db.index.vector.queryNodes('entity_embeddings', $top_k, $embedding)
        YIELD node, score
        RETURN node.id AS id, node.name AS name, labels(node) AS labels, score
        ORDER BY score DESC
        """
        async with self._driver.session() as session:
            result = await session.run(cypher, top_k=top_k, embedding=embedding)
            records = await result.data()
            return records

    async def traverse_dependencies(
        self,
        entity_id: str,
        temporal_point: Optional[datetime] = None,
        max_depth: int = 2,
    ) -> List[Dict[str, Any]]:
        """Traverse relationship paths bounded by bi-temporal validity."""
        assert self._driver is not None, "Neo4j driver is not connected."
        t_check = _to_utc_iso(temporal_point or datetime.now(timezone.utc))
        cypher = f"""
        MATCH path = (root {{id: $entity_id}})-[r*1..{max_depth}]-(neighbor)
        WHERE ALL(rel IN r WHERE rel.valid_from <= $t_check AND (rel.valid_to IS NULL OR rel.valid_to > $t_check))
        RETURN neighbor.id AS id, neighbor.name AS name, labels(neighbor) AS labels, length(path) AS depth
        LIMIT 25
        """
        async with self._driver.session() as session:
            result = await session.run(cypher, entity_id=entity_id, t_check=t_check)
            return await result.data()

    async def applied_episode_ids(self, event_ids: Sequence[UUID]) -> Set[UUID]:
        """Return the subset of event_ids that already have committed Neo4j receipts."""
        assert self._driver is not None, "Neo4j driver is not connected."
        unique_ids = list(dict.fromkeys(str(eid) for eid in event_ids))
        if not unique_ids:
            return set()

        cypher = """
        MATCH (rc:EpisodeReceipt)
        WHERE rc.event_id IN $event_ids
        RETURN rc.event_id AS event_id
        """

        @unit_of_work(timeout=self.tx_timeout)
        async def _read_receipts(tx: Any) -> Set[UUID]:
            res = await tx.run(cypher, event_ids=unique_ids)
            records = await res.data()
            return {UUID(str(rec["event_id"])) for rec in records}

        async with self._driver.session() as session:
            return await asyncio.wait_for(
                session.execute_read(_read_receipts),
                timeout=self.tx_timeout,
            )

    async def apply_episode_reconciliations(
        self,
        episodes: Sequence[EpisodicEvent],
        results: Sequence[EpisodeReconciliation],
    ) -> Dict[str, int]:
        """Apply a complete batch of episode reconciliations and receipts in a single atomic transaction."""
        assert self._driver is not None, "Neo4j driver is not connected."
        counts = {"added": 0, "updated": 0, "invalidated": 0, "noop": 0}
        if not episodes and not results:
            return counts

        # Validate batch completeness and all instructions before opening any transaction.
        expected_ids = [ep.event_id for ep in episodes]
        expected_set = set(expected_ids)
        if len(expected_set) != len(expected_ids):
            raise ValueError("Duplicate event_id values in episode batch.")

        results_by_id: Dict[UUID, EpisodeReconciliation] = {}
        for rec in results:
            if rec.event_id not in expected_set:
                raise ValueError(f"Unknown event_id in reconciliation results: {rec.event_id}")
            if rec.event_id in results_by_id:
                raise ValueError(f"Duplicate event_id in reconciliation results: {rec.event_id}")
            results_by_id[rec.event_id] = rec

        missing = expected_set - set(results_by_id)
        if missing:
            missing_str = ", ".join(sorted(str(m) for m in missing))
            raise ValueError(f"Missing event_id values in reconciliation results: {missing_str}")

        validated_ops: List[tuple[EpisodicEvent, int, ReconciliationInstruction]] = []
        has_depends_on_mutation = False
        for episode in episodes:
            rec = results_by_id[episode.event_id]
            for inst_index, raw_inst in enumerate(rec.instructions):
                inst = ReconciliationInstruction.model_validate(raw_inst.model_dump())
                if inst.node_data is not None:
                    _validate_properties_map(inst.node_data.properties)
                    invalid_labels = [
                        lbl for lbl in inst.node_data.labels if lbl not in ALLOWED_NODE_LABELS
                    ]
                    if invalid_labels:
                        raise ValueError(f"Unapproved node label(s): {', '.join(invalid_labels)}")
                if inst.relationship_data is not None:
                    _validate_properties_map(inst.relationship_data.properties)
                    if inst.relationship_data.rel_type not in ALLOWED_RELATIONSHIP_TYPES:
                        raise ValueError(
                            f"Unapproved relationship type: {inst.relationship_data.rel_type}"
                        )
                if inst.rel_type is not None and inst.rel_type not in ALLOWED_RELATIONSHIP_TYPES:
                    raise ValueError(f"Unapproved relationship type: {inst.rel_type}")
                if (
                    inst.target_type == "RELATIONSHIP"
                    and inst.action != ReconciliationAction.NOOP
                ):
                    effective_rel_type = (
                        inst.rel_type
                        if inst.rel_type is not None
                        else (inst.relationship_data.rel_type if inst.relationship_data else None)
                    )
                    if effective_rel_type == "DEPENDS_ON":
                        has_depends_on_mutation = True
                validated_ops.append((episode, inst_index, inst))

        recorded_at = datetime.now(timezone.utc).isoformat()
        episode_id_strings = [str(eid) for eid in expected_ids]

        @unit_of_work(timeout=self.tx_timeout)
        async def _apply_batch(tx: Any) -> Dict[str, int]:
            tx_counts = {"added": 0, "updated": 0, "invalidated": 0, "noop": 0}

            # Serialize all DEPENDS_ON mutations across concurrent writer transactions.
            # Acquiring this exclusive write lock before reading existing receipts or edges
            # prevents write-skew cycles and avoids lock-order deadlocks.
            if has_depends_on_mutation:
                await tx.run(
                    "MERGE (lock:DependencyLock {id: $lock_id})\n"
                    "SET lock.version = coalesce(lock.version, 0) + 1\n"
                    "RETURN lock.version AS version",
                    lock_id=DEPENDENCY_LOCK_ID,
                )

            # Re-check receipts inside the write transaction to guard against races/replays.
            receipt_res = await tx.run(
                "MATCH (rc:EpisodeReceipt)\n"
                "WHERE rc.event_id IN $event_ids\n"
                "RETURN rc.event_id AS event_id",
                event_ids=episode_id_strings,
            )
            already_applied = {
                UUID(str(rec["event_id"])) for rec in await receipt_res.data()
            }
            pending_episodes = [ep for ep in episodes if ep.event_id not in already_applied]
            if not pending_episodes:
                return tx_counts

            for episode, inst_index, inst in validated_ops:
                if episode.event_id in already_applied:
                    continue
                event_time = _to_utc_iso(episode.valid_time)
                event_dt = _parse_iso_utc(event_time)

                if inst.action == ReconciliationAction.NOOP:
                    tx_counts["noop"] += 1
                    continue

                if inst.target_type == "NODE":
                    if inst.action == ReconciliationAction.ADD:
                        assert inst.node_data is not None
                        node = inst.node_data
                        primary_label = node.labels[0]
                        node_id = node.id.strip() or derive_decision_id(episode.event_id, inst_index)
                        props = _validate_properties_map(node.properties)
                        params: Dict[str, Any] = {
                            "id": node_id,
                            "name": node.name,
                            "event_time": event_time,
                            "recorded_at": recorded_at,
                            "properties": props,
                        }
                        embedding_clause = ""
                        if node.embedding is not None:
                            embedding_clause = ",\n    n.embedding = $embedding"
                            params["embedding"] = list(node.embedding)
                        extra_labels = [lbl for lbl in node.labels[1:] if lbl != primary_label]
                        extra_label_clause = (
                            f"\nSET n:{':'.join(dict.fromkeys(extra_labels))}" if extra_labels else ""
                        )
                        cypher = (
                            f"MERGE (n:{primary_label} {{id: $id}})\n"
                            "ON CREATE SET n.valid_from = $event_time, n.valid_to = NULL\n"
                            "SET n.name = $name,\n"
                            f"    n.recorded_at = $recorded_at{embedding_clause}\n"
                            f"SET n += $properties{extra_label_clause}\n"
                            "RETURN n.id AS id"
                        )
                        await tx.run(cypher, **params)
                        tx_counts["added"] += 1
                        continue

                    if inst.action == ReconciliationAction.UPDATE:
                        assert inst.node_data is not None
                        node = inst.node_data
                        props = _validate_properties_map(node.properties)
                        label_clause = f":{node.labels[0]}" if node.labels else ""
                        set_lines = ["SET n.recorded_at = $recorded_at"]
                        params = {
                            "id": node.id,
                            "recorded_at": recorded_at,
                            "properties": props,
                        }
                        if node.name.strip():
                            set_lines.append("    n.name = $name")
                            params["name"] = node.name
                        if node.embedding is not None:
                            set_lines.append("    n.embedding = $embedding")
                            params["embedding"] = list(node.embedding)
                        set_block = ",\n".join(set_lines)
                        cypher = (
                            f"MATCH (n{label_clause} {{id: $id}})\n"
                            f"{set_block}\n"
                            "SET n += $properties\n"
                            "RETURN n.id AS node_id"
                        )
                        res = await tx.run(cypher, **params)
                        record = await res.single()
                        if record is None:
                            raise MissingGraphEndpointError(f"Node not found for UPDATE: {node.id}")
                        tx_counts["updated"] += 1
                        continue

                    if inst.action == ReconciliationAction.DELETE:
                        node_id = inst.source_id or inst.target_id or (
                            inst.node_data.id if inst.node_data else ""
                        )
                        cypher = (
                            "MATCH (n {id: $node_id})\n"
                            "WHERE n.valid_to IS NULL\n"
                            "SET n.valid_to = $event_time,\n"
                            "    n.recorded_at = $recorded_at\n"
                            "RETURN count(n) AS updated_count"
                        )
                        res = await tx.run(
                            cypher,
                            node_id=node_id,
                            event_time=event_time,
                            recorded_at=recorded_at,
                        )
                        record = await res.single()
                        tx_counts["invalidated"] += int(record["updated_count"] if record else 0)
                        continue

                # target_type == "RELATIONSHIP"
                if inst.action == ReconciliationAction.ADD:
                    assert inst.relationship_data is not None
                    rel = inst.relationship_data
                    rel_type = rel.rel_type
                    if rel_type == "DEPENDS_ON" and rel.source_id == rel.target_id:
                        raise DependencyCycleError(
                            f"Self-dependency cycle is not allowed: {rel.source_id}"
                        )
                    props = _validate_properties_map(rel.properties)

                    if rel_type == "DEPENDS_ON":
                        endpoint_res = await tx.run(
                            "MATCH (from {id: $source_id}), (to {id: $target_id})\n"
                            "RETURN 1 AS ok",
                            source_id=rel.source_id,
                            target_id=rel.target_id,
                        )
                        if await endpoint_res.single() is None:
                            raise MissingGraphEndpointError(
                                f"Missing endpoint for {rel_type}: {rel.source_id} -> {rel.target_id}"
                            )

                        edges_res = await tx.run(
                            "MATCH (u)-[r:DEPENDS_ON]->(v)\n"
                            "WHERE r.valid_from IS NOT NULL\n"
                            "  AND (r.valid_to IS NULL OR datetime(r.valid_to) > datetime($valid_from))\n"
                            "RETURN u.id AS source_id, v.id AS target_id,\n"
                            "       r.valid_from AS valid_from, r.valid_to AS valid_to",
                            valid_from=event_time,
                        )
                        existing_edges = await edges_res.data()
                        if _has_overlapping_dependency_path(
                            existing_edges,
                            start_node=rel.target_id,
                            goal_node=rel.source_id,
                            new_start=event_dt,
                            new_end=None,
                        ):
                            raise DependencyCycleError(
                                f"Adding DEPENDS_ON {rel.source_id} -> {rel.target_id} "
                                "creates a temporally overlapping cycle."
                            )

                    cypher = (
                        "MATCH (from {id: $source_id}), (to {id: $target_id})\n"
                        f"CREATE (from)-[r:{rel_type} {{\n"
                        "    valid_from: $valid_from,\n"
                        "    valid_to: $valid_to,\n"
                        "    recorded_at: $recorded_at,\n"
                        "    confidence: $confidence\n"
                        "}]->(to)\n"
                        "SET r += $properties\n"
                        "RETURN count(r) AS created_count"
                    )
                    res = await tx.run(
                        cypher,
                        source_id=rel.source_id,
                        target_id=rel.target_id,
                        valid_from=event_time,
                        valid_to=None,
                        recorded_at=recorded_at,
                        confidence=rel.confidence,
                        properties=props,
                    )
                    record = await res.single()
                    created = int(record["created_count"] if record else 0)
                    if created == 0:
                        raise MissingGraphEndpointError(
                            f"Missing endpoint for {rel_type}: {rel.source_id} -> {rel.target_id}"
                        )
                    tx_counts["added"] += 1
                    continue

                if inst.action == ReconciliationAction.UPDATE:
                    assert inst.relationship_data is not None
                    rel = inst.relationship_data
                    rel_type = rel.rel_type
                    props = _validate_properties_map(rel.properties)
                    cypher = (
                        f"MATCH (from {{id: $source_id}})-[r:{rel_type}]->(to {{id: $target_id}})\n"
                        "WHERE datetime(r.valid_from) <= datetime($event_time)\n"
                        "  AND (r.valid_to IS NULL OR datetime(r.valid_to) > datetime($event_time))\n"
                        "WITH r\n"
                        "ORDER BY datetime(r.valid_from) DESC, datetime(coalesce(r.recorded_at, r.valid_from)) DESC\n"
                        "LIMIT 1\n"
                        "SET r.confidence = $confidence,\n"
                        "    r.recorded_at = $recorded_at\n"
                        "SET r += $properties\n"
                        "RETURN count(r) AS updated_count"
                    )
                    res = await tx.run(
                        cypher,
                        source_id=rel.source_id,
                        target_id=rel.target_id,
                        event_time=event_time,
                        confidence=rel.confidence,
                        recorded_at=recorded_at,
                        properties=props,
                    )
                    record = await res.single()
                    updated = int(record["updated_count"] if record else 0)
                    if updated == 0:
                        raise MissingGraphEndpointError(
                            f"Active relationship not found for UPDATE {rel_type}: "
                            f"{rel.source_id} -> {rel.target_id}"
                        )
                    tx_counts["updated"] += updated
                    continue

                if inst.action == ReconciliationAction.DELETE:
                    rel = inst.relationship_data
                    source_id = inst.source_id if inst.source_id is not None else (rel.source_id if rel else "")
                    target_id = inst.target_id if inst.target_id is not None else (rel.target_id if rel else "")
                    rel_type = inst.rel_type if inst.rel_type is not None else (rel.rel_type if rel else "")
                    # Closing an edge whose valid_from equals invalid_time yields an empty
                    # half-open interval [T, T): preserved in the graph, inactive at all timestamps.
                    cypher = (
                        f"MATCH (from {{id: $source_id}})-[r:{rel_type}]->(to {{id: $target_id}})\n"
                        "WHERE datetime(r.valid_from) <= datetime($invalid_time)\n"
                        "  AND (r.valid_to IS NULL OR datetime(r.valid_to) > datetime($invalid_time))\n"
                        "WITH r\n"
                        "ORDER BY datetime(r.valid_from) DESC, datetime(coalesce(r.recorded_at, r.valid_from)) DESC\n"
                        "LIMIT 1\n"
                        "SET r.valid_to = $invalid_time,\n"
                        "    r.recorded_at = $recorded_at\n"
                        "RETURN count(r) AS updated_count"
                    )
                    res = await tx.run(
                        cypher,
                        source_id=source_id,
                        target_id=target_id,
                        invalid_time=event_time,
                        recorded_at=recorded_at,
                    )
                    record = await res.single()
                    tx_counts["invalidated"] += int(record["updated_count"] if record else 0)
                    continue

            # Persist receipts atomically with graph effects, including NOOP and empty episodes.
            for episode in pending_episodes:
                await tx.run(
                    "CREATE (rc:EpisodeReceipt {\n"
                    "    event_id: $event_id,\n"
                    "    applied_at: $applied_at\n"
                    "})",
                    event_id=str(episode.event_id),
                    applied_at=recorded_at,
                )

            return tx_counts

        async with self._driver.session() as session:
            return await asyncio.wait_for(
                session.execute_write(_apply_batch),
                timeout=self.tx_timeout,
            )
