"""Neo4j Knowledge Graph and Native Vector Store implementation for Cortex Memory."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence
from uuid import UUID

from neo4j import AsyncDriver, AsyncGraphDatabase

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


def _to_utc_iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc).isoformat()
    return dt.astimezone(timezone.utc).isoformat()


def _validate_properties_map(props: Dict[str, Any]) -> Dict[str, Any]:
    for key in props:
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Graph property names must be non-empty strings.")
        if key in RESERVED_GRAPH_PROPERTIES:
            raise ValueError(f"Reserved graph property name is not allowed: {key}")
    return dict(props)


class Neo4jGraphStore:
    """Tier 3 (Vector) & Tier 4 (Knowledge Graph) Neo4j Storage Engine."""

    def __init__(self, uri: str, user: str, password: str, embedding_dim: int = 1536) -> None:
        self.uri = uri
        self.user = user
        self.password = password
        self.embedding_dim = embedding_dim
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

    async def apply_episode_reconciliations(
        self,
        episodes: Sequence[EpisodicEvent],
        results: Sequence[EpisodeReconciliation],
    ) -> Dict[str, int]:
        """Apply a complete batch of episode reconciliations in a single atomic transaction."""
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
                validated_ops.append((episode, inst_index, inst))

        recorded_at = datetime.now(timezone.utc).isoformat()

        async def _apply_batch(tx: Any) -> Dict[str, int]:
            tx_counts = {"added": 0, "updated": 0, "invalidated": 0, "noop": 0}
            for episode, inst_index, inst in validated_ops:
                event_time = _to_utc_iso(episode.valid_time)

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

                    if rel_type == "DEPENDS_ON":
                        cycle_cypher = (
                            "MATCH path = (to {id: $target_id})-[:DEPENDS_ON*1..10]->(from {id: $source_id})\n"
                            "WITH reduce(max_start = $valid_from, rel IN relationships(path) |\n"
                            "         CASE WHEN rel.valid_from > max_start THEN rel.valid_from ELSE max_start END\n"
                            "     ) AS overlap_start,\n"
                            "     reduce(min_end = $valid_to, rel IN relationships(path) |\n"
                            "         CASE\n"
                            "             WHEN rel.valid_to IS NULL THEN min_end\n"
                            "             WHEN min_end IS NULL THEN rel.valid_to\n"
                            "             WHEN rel.valid_to < min_end THEN rel.valid_to\n"
                            "             ELSE min_end\n"
                            "         END\n"
                            "     ) AS overlap_end\n"
                            "WHERE overlap_end IS NULL OR overlap_start < overlap_end\n"
                            "RETURN 1 AS cycle_found\n"
                            "LIMIT 1"
                        )
                        cycle_res = await tx.run(
                            cycle_cypher,
                            source_id=rel.source_id,
                            target_id=rel.target_id,
                            valid_from=event_time,
                            valid_to=None,
                        )
                        if await cycle_res.single() is not None:
                            raise DependencyCycleError(
                                f"Adding DEPENDS_ON {rel.source_id} -> {rel.target_id} "
                                "creates a temporally overlapping cycle."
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
                        "WHERE r.valid_to IS NULL\n"
                        "SET r.confidence = $confidence,\n"
                        "    r.recorded_at = $recorded_at\n"
                        "SET r += $properties\n"
                        "RETURN count(r) AS updated_count"
                    )
                    res = await tx.run(
                        cypher,
                        source_id=rel.source_id,
                        target_id=rel.target_id,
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
                    cypher = (
                        f"MATCH (from {{id: $source_id}})-[r:{rel_type}]->(to {{id: $target_id}})\n"
                        "WHERE r.valid_to IS NULL AND r.valid_from <= $invalid_time\n"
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

            return tx_counts

        async with self._driver.session() as session:
            return await session.execute_write(_apply_batch)
