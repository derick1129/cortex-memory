"""Neo4j Knowledge Graph and Native Vector Store implementation for Cortex Memory."""

import asyncio
import contextlib
import hashlib
import inspect
import json
import numbers
from collections import deque
from collections.abc import AsyncIterator, Mapping
from datetime import datetime, timezone
import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from uuid import UUID

from neo4j import AsyncDriver, AsyncGraphDatabase, unit_of_work

from cortex.config import DEFAULT_EMBEDDING_DIMENSION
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
from cortex.engine.embeddings import Embedder, EmbeddingDimensionError

ENTITY_VECTOR_INDEX = "entity_embeddings"
DECISION_VECTOR_INDEX = "decision_embeddings"
CORTEX_VECTOR_INDEXES: tuple[tuple[str, str], ...] = (
    (ENTITY_VECTOR_INDEX, "CodeEntity"),
    (DECISION_VECTOR_INDEX, "ArchitecturalDecision"),
)
INDEXED_NODE_LABELS: frozenset[str] = frozenset(label for _, label in CORTEX_VECTOR_INDEXES)
VECTOR_INDEX_PROPERTY = "embedding"
VECTOR_MODEL_PROPERTY = "embedding_model"
VECTOR_SIMILARITY_FUNCTION = "cosine"
DEFAULT_VECTOR_TOP_K = 15
DEFAULT_VECTOR_INDEX_TIMEOUT_SECONDS = 60.0
DEFAULT_BACKFILL_BATCH_SIZE = 100
DEFAULT_VECTOR_MIGRATION_LOCK_KEY = "cortex:neo4j:vector_index_migration"
EMBEDDING_TEXT_FIELDS: tuple[str, ...] = (
    "name",
    "title",
    "description",
    "content",
    "summary",
    "rationale",
    "decision",
    "status",
    "path",
    "type",
    "language",
    "signature",
)


def _validate_positive_timeout(timeout_seconds: Any) -> float:
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError(f"timeout_seconds must be a positive finite number, got {timeout_seconds!r}.")
    return float(timeout_seconds)


def _validate_embedding_vector(vector: Any, expected_dim: int, label: str = "embedding") -> List[float]:
    if isinstance(vector, (str, bytes, dict)):
        raise ValueError(f"{label} must be a sequence of finite real numbers, got {type(vector).__name__}.")
    try:
        items = list(vector)
    except TypeError as exc:
        raise ValueError(f"{label} must be a sequence of finite real numbers.") from exc

    normalized: List[float] = []
    for pos, component in enumerate(items):
        if isinstance(component, bool) or not isinstance(component, numbers.Real):
            raise ValueError(
                f"{label}[{pos}] must be a finite real number, got {type(component).__name__}."
            )
        value = float(component)
        if not math.isfinite(value):
            raise ValueError(f"{label}[{pos}] must be finite, got {component!r}.")
        normalized.append(value)

    if len(normalized) != expected_dim:
        raise EmbeddingDimensionError(
            f"{label} dimension mismatch: expected {expected_dim}, got {len(normalized)}."
        )
    return normalized


def build_node_embedding_text(
    labels: Sequence[str],
    properties: Mapping[str, Any],
    *,
    node_id: Optional[str] = None,
) -> str:
    """Build deterministic recall text from node name and stable text fields."""
    parts: List[str] = []
    for field in EMBEDDING_TEXT_FIELDS:
        raw = properties.get(field)
        if raw is None:
            continue
        if isinstance(raw, str):
            text = raw.strip()
            if not text:
                continue
        elif isinstance(raw, (bool, int, float)):
            text = str(raw)
        else:
            text = json.dumps(raw, sort_keys=True, ensure_ascii=False)
        parts.append(f"{field}: {text}")

    if not parts:
        fallback_id = node_id if node_id is not None else properties.get("id")
        if fallback_id is not None and str(fallback_id).strip():
            parts.append(f"id: {str(fallback_id).strip()}")
        elif labels:
            parts.append(f"label: {str(labels[0]).strip()}")
        else:
            parts.append("node")

    return "\n".join(parts)


def derive_advisory_lock_id(name: str = DEFAULT_VECTOR_MIGRATION_LOCK_KEY) -> int:
    """Derive a deterministic signed 64-bit PostgreSQL advisory lock key."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Advisory lock name must be a non-empty string.")
    digest = hashlib.sha256(name.strip().encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=True)


def _resolve_advisory_lock_id(lock_key: str | int) -> int:
    if isinstance(lock_key, bool):
        raise ValueError("Advisory lock key must be a non-empty str or signed 64-bit int, not bool.")
    if isinstance(lock_key, int):
        if not (-(2**63) <= lock_key < 2**63):
            raise ValueError(f"Advisory lock integer key out of signed 64-bit range: {lock_key}.")
        return lock_key
    return derive_advisory_lock_id(lock_key)


@contextlib.asynccontextmanager
async def postgres_advisory_lock(
    conn_or_pool: Any,
    lock_key: str | int = DEFAULT_VECTOR_MIGRATION_LOCK_KEY,
) -> AsyncIterator[Any]:
    """Hold a session-level PostgreSQL advisory lock on a single dedicated connection."""
    lock_id = _resolve_advisory_lock_id(lock_key)
    acquire = getattr(conn_or_pool, "acquire", None)

    if callable(acquire):
        ctx = acquire()
        if inspect.iscoroutine(ctx):
            ctx = await ctx
        async with ctx as conn:
            await conn.execute("SELECT pg_advisory_lock($1)", lock_id)
            try:
                yield conn
            finally:
                await conn.execute("SELECT pg_advisory_unlock($1)", lock_id)
    else:
        await conn_or_pool.execute("SELECT pg_advisory_lock($1)", lock_id)
        try:
            yield conn_or_pool
        finally:
            await conn_or_pool.execute("SELECT pg_advisory_unlock($1)", lock_id)


async def initialize_neo4j_schema_locked(
    neo4j_store: "Neo4jGraphStore",
    pg_conn_or_pool: Any,
    *,
    lock_key: str | int = DEFAULT_VECTOR_MIGRATION_LOCK_KEY,
    timeout_seconds: float = DEFAULT_VECTOR_INDEX_TIMEOUT_SECONDS,
) -> Dict[str, List[str]]:
    """Serialize Neo4j schema and vector index upgrades with a PostgreSQL advisory lock."""
    async with postgres_advisory_lock(pg_conn_or_pool, lock_key=lock_key):
        return await neo4j_store.initialize_schema(timeout_seconds=timeout_seconds)


def _vector_index_matches(
    record: Mapping[str, Any],
    *,
    expected_label: str,
    expected_dim: int,
) -> bool:
    """Return True if an existing index record matches the expected Cortex vector index config."""
    state = str(record.get("state") or "").upper()
    if state == "FAILED":
        return False

    index_type = str(record.get("type") or "").upper()
    entity_type = str(record.get("entityType") or "").upper()
    if index_type != "VECTOR" or entity_type != "NODE":
        return False

    labels_or_types = record.get("labelsOrTypes")
    if not isinstance(labels_or_types, Sequence) or isinstance(labels_or_types, (str, bytes)):
        return False
    if [str(item) for item in labels_or_types] != [expected_label]:
        return False

    properties = record.get("properties")
    if not isinstance(properties, Sequence) or isinstance(properties, (str, bytes)):
        return False
    if [str(item) for item in properties] != [VECTOR_INDEX_PROPERTY]:
        return False

    options = record.get("options")
    if not isinstance(options, Mapping):
        return False
    index_config = options.get("indexConfig")
    if not isinstance(index_config, Mapping):
        return False

    dims = index_config.get("vector.dimensions")
    if isinstance(dims, bool) or not isinstance(dims, int) or dims != expected_dim:
        return False

    similarity = str(index_config.get("vector.similarity_function") or "").lower()
    if similarity != VECTOR_SIMILARITY_FUNCTION:
        return False

    return True


def _build_create_vector_index_cypher(index_name: str, label: str, embedding_dim: int) -> str:
    return (
        f"CREATE VECTOR INDEX {index_name} IF NOT EXISTS\n"
        f"FOR (n:{label}) ON (n.{VECTOR_INDEX_PROPERTY})\n"
        "OPTIONS {indexConfig: {\n"
        f"  `vector.dimensions`: {embedding_dim},\n"
        f"  `vector.similarity_function`: '{VECTOR_SIMILARITY_FUNCTION}'\n"
        "}};"
    )


def _vector_hit_sort_key(item: Mapping[str, Any]) -> tuple[float, tuple[str, ...], str]:
    sorted_labels = tuple(sorted(str(lbl) for lbl in (item.get("labels") or [])))
    node_id = "" if item.get("id") is None else str(item["id"])
    return (-float(item["score"]), sorted_labels, node_id)


def _vector_hit_identity(item: Mapping[str, Any]) -> tuple[tuple[str, ...], str]:
    sorted_labels = tuple(sorted(str(lbl) for lbl in (item.get("labels") or [])))
    node_id = "" if item.get("id") is None else str(item["id"])
    return (sorted_labels, node_id)


async def _consume_result(result: Any) -> None:
    """Consume a Neo4j AsyncResult so DDL and procedure errors surface immediately."""
    consume = getattr(result, "consume", None)
    if callable(consume):
        await consume()


class DependencyCycleError(ValueError):
    """Raised when a DEPENDS_ON instruction introduces a temporally overlapping cycle."""


class MissingGraphEndpointError(ValueError):
    """Raised when a graph mutation references a node or active relationship that does not exist."""


DEFAULT_TX_TIMEOUT = 10.0
DEFAULT_TRAVERSAL_LIMIT = 15
MAX_TRAVERSAL_DEPTH = 2
DEPENDENCY_LOCK_ID = "__cortex_depends_on_lock__"
RECALL_DEPENDENCY_REL_TYPES = ("DEPENDS_ON", "USES_PROTOCOL")


def _validate_positive_int(value: int, name: str, *, maximum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be at most {maximum}, got {value!r}")
    return value


def _normalize_temporal_point(temporal_point: datetime, name: str = "temporal_point") -> datetime:
    if not isinstance(temporal_point, datetime):
        raise ValueError(f"{name} must be a timezone-aware datetime, got {type(temporal_point).__name__}.")
    if temporal_point.tzinfo is None or temporal_point.utcoffset() is None:
        raise ValueError(f"{name} must include an explicit timezone offset.")
    return temporal_point.astimezone(timezone.utc)


def _format_edge_context(edges: Sequence[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for edge in edges:
        if not isinstance(edge, dict):
            continue
        src = str(edge.get("source_id") or "?").strip() or "?"
        dst = str(edge.get("target_id") or "?").strip() or "?"
        rel_type = str(edge.get("rel_type") or "RELATED").strip() or "RELATED"
        segment = f"{src} -[{rel_type}]-> {dst}"
        call_pattern = edge.get("call_pattern")
        if isinstance(call_pattern, str) and call_pattern.strip():
            segment += f" [{call_pattern.strip()}]"
        parts.append(segment)
    return "; ".join(parts)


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


def _validate_reconciliation_embedder(embedder: Embedder, expected_dim: int) -> str:
    model_name = getattr(embedder, "model_name", "")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("embedder.model_name must be a non-empty string.")
    model_name = model_name.strip()

    embedder_dim = _validate_positive_int(getattr(embedder, "dimension", None), "embedder.dimension")
    if embedder_dim != expected_dim:
        raise EmbeddingDimensionError(
            f"Embedder dimension mismatch for model '{model_name}': "
            f"store expects {expected_dim}, embedder produces {embedder_dim}."
        )
    return model_name


def _build_embedding_field_projection(alias: str = "n") -> str:
    return ",\n".join(f"        {field}: {alias}.{field}" for field in EMBEDDING_TEXT_FIELDS)


def _normalize_text_fields(raw_fields: Any, text_field_keys: Sequence[str]) -> Dict[str, Any]:
    mapping = raw_fields if isinstance(raw_fields, Mapping) else {}
    return {k: mapping.get(k) for k in text_field_keys}


def _record_touched_node(
    touched_nodes: Dict[str, Dict[str, Any]],
    record: Mapping[str, Any],
    text_field_keys: Sequence[str],
    *,
    id_key: str,
) -> None:
    element_id = record.get("element_id")
    if not isinstance(element_id, str) or not element_id:
        raise RuntimeError("Missing element_id for mutated node in embedding transaction.")
    node_id = record.get(id_key)
    new_labels = [str(lbl) for lbl in (record.get("new_labels") or [])]
    new_fields = _normalize_text_fields(record.get("new_fields"), text_field_keys)
    existing = touched_nodes.get(element_id)
    if existing is None:
        prev_labels = [str(lbl) for lbl in (record.get("prev_labels") or [])]
        prev_fields = _normalize_text_fields(record.get("prev_fields"), text_field_keys)
        touched_nodes[element_id] = {
            "element_id": element_id,
            "node_id": node_id,
            "initial_labels": prev_labels,
            "initial_fields": prev_fields,
            "initial_model": record.get("prev_embedding_model"),
            "initial_has_embedding": bool(record.get("prev_has_embedding", False)),
            "initial_embedding_dim": record.get("prev_embedding_dim"),
            "latest_labels": new_labels,
            "latest_fields": new_fields,
        }
    else:
        existing["node_id"] = node_id
        existing["latest_labels"] = new_labels
        existing["latest_fields"] = new_fields


class Neo4jGraphStore:
    """Tier 3 (Vector) & Tier 4 (Knowledge Graph) Neo4j Storage Engine."""

    def __init__(
        self,
        uri: str,
        user: str,
        password: str,
        embedding_dim: int = DEFAULT_EMBEDDING_DIMENSION,
        tx_timeout: float = DEFAULT_TX_TIMEOUT,
    ) -> None:
        self.uri = uri
        self.user = user
        self.password = password
        self.embedding_dim = _validate_positive_int(embedding_dim, "embedding_dim")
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

    async def _inspect_cortex_vector_indexes(self, session: Any) -> Dict[str, Mapping[str, Any]]:
        """Inspect existing Neo4j index metadata for the two Cortex vector indexes only."""
        index_names = [name for name, _ in CORTEX_VECTOR_INDEXES]
        result = await session.run(
            """
            SHOW INDEXES
            YIELD name, state, type, entityType, labelsOrTypes, properties, options
            WHERE name IN $names
            """,
            names=index_names,
        )
        rows = await result.data()
        allowed = set(index_names)
        existing: Dict[str, Mapping[str, Any]] = {}
        for row in rows:
            name = row.get("name")
            if isinstance(name, str) and name in allowed:
                existing[name] = row
        return existing

    async def _await_vector_index(self, session: Any, index_name: str, timeout_seconds: float) -> None:
        """Wait for a Neo4j vector index to come online."""
        timeout_int = max(1, int(math.ceil(timeout_seconds)))
        result = await session.run(
            "CALL db.awaitIndex($index_name, $timeout_seconds)",
            index_name=index_name,
            timeout_seconds=timeout_int,
        )
        await _consume_result(result)

    async def ensure_vector_indexes(
        self,
        *,
        timeout_seconds: float = DEFAULT_VECTOR_INDEX_TIMEOUT_SECONDS,
    ) -> Dict[str, List[str]]:
        """Ensure Cortex vector indexes match embedding_dim without dropping graph facts."""
        assert self._driver is not None, "Neo4j driver is not connected."
        validated_timeout = _validate_positive_timeout(timeout_seconds)
        report: Dict[str, List[str]] = {"created": [], "rebuilt": [], "unchanged": []}

        async with self._driver.session() as session:
            existing = await self._inspect_cortex_vector_indexes(session)
            for index_name, label in CORTEX_VECTOR_INDEXES:
                record = existing.get(index_name)
                if record is None:
                    create_cypher = _build_create_vector_index_cypher(
                        index_name, label, self.embedding_dim
                    )
                    res = await session.run(create_cypher)
                    await _consume_result(res)
                    report["created"].append(index_name)
                elif not _vector_index_matches(
                    record,
                    expected_label=label,
                    expected_dim=self.embedding_dim,
                ):
                    drop_res = await session.run(f"DROP INDEX {index_name} IF EXISTS")
                    await _consume_result(drop_res)
                    create_cypher = _build_create_vector_index_cypher(
                        index_name, label, self.embedding_dim
                    )
                    create_res = await session.run(create_cypher)
                    await _consume_result(create_res)
                    report["rebuilt"].append(index_name)
                else:
                    report["unchanged"].append(index_name)

            for index_name, _ in CORTEX_VECTOR_INDEXES:
                await self._await_vector_index(session, index_name, validated_timeout)

        return report

    async def initialize_schema(
        self,
        *,
        timeout_seconds: float = DEFAULT_VECTOR_INDEX_TIMEOUT_SECONDS,
    ) -> Dict[str, List[str]]:
        """Initialize uniqueness constraints and upgrade/await Cortex vector indexes."""
        assert self._driver is not None, "Neo4j driver is not connected."
        validated_timeout = _validate_positive_timeout(timeout_seconds)
        constraint_queries = [
            "CREATE CONSTRAINT unique_code_entity IF NOT EXISTS FOR (e:CodeEntity) REQUIRE e.id IS UNIQUE;",
            "CREATE CONSTRAINT unique_decision IF NOT EXISTS FOR (d:ArchitecturalDecision) REQUIRE d.id IS UNIQUE;",
            "CREATE CONSTRAINT unique_episode_receipt IF NOT EXISTS FOR (r:EpisodeReceipt) REQUIRE r.event_id IS UNIQUE;",
            "CREATE CONSTRAINT unique_dependency_lock IF NOT EXISTS FOR (l:DependencyLock) REQUIRE l.id IS UNIQUE;",
        ]
        async with self._driver.session() as session:
            for q in constraint_queries:
                res = await session.run(q)
                await _consume_result(res)

        return await self.ensure_vector_indexes(timeout_seconds=validated_timeout)

    async def backfill_embeddings(
        self,
        embedder: Embedder,
        batch_size: int = DEFAULT_BACKFILL_BATCH_SIZE,
    ) -> int:
        """Backfill missing or stale node embeddings in bounded, CAS-guarded batches."""
        assert self._driver is not None, "Neo4j driver is not connected."
        validated_batch_size = _validate_positive_int(batch_size, "batch_size")

        model_name = getattr(embedder, "model_name", "")
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("embedder.model_name must be a non-empty string.")
        model_name = model_name.strip()

        embedder_dim = _validate_positive_int(getattr(embedder, "dimension", None), "embedder.dimension")
        if embedder_dim != self.embedding_dim:
            raise EmbeddingDimensionError(
                f"Embedder dimension mismatch for model '{model_name}': "
                f"store expects {self.embedding_dim}, embedder produces {embedder_dim}."
            )

        text_field_keys = list(EMBEDDING_TEXT_FIELDS)
        field_projection = ",\n".join(f"             {field}: n.{field}" for field in text_field_keys)
        total_updated = 0

        async with self._driver.session() as session:
            for _index_name, label in CORTEX_VECTOR_INDEXES:
                after_element_id: Optional[str] = None
                select_cypher = (
                    f"MATCH (n:{label})\n"
                    "WHERE ($after_element_id IS NULL OR elementId(n) > $after_element_id)\n"
                    "  AND (\n"
                    "      n.embedding IS NULL\n"
                    "      OR n.embedding_model IS NULL\n"
                    "      OR n.embedding_model <> $model_name\n"
                    "      OR size(n.embedding) <> $dimension\n"
                    "  )\n"
                    "RETURN elementId(n) AS element_id,\n"
                    "       n.id AS id,\n"
                    "       labels(n) AS labels,\n"
                    "       n.embedding_model AS embedding_model,\n"
                    "       n.embedding IS NOT NULL AS has_embedding,\n"
                    "       CASE WHEN n.embedding IS NOT NULL THEN size(n.embedding) ELSE NULL END AS embedding_dim,\n"
                    "       {\n"
                    f"{field_projection}\n"
                    "       } AS text_fields\n"
                    "ORDER BY elementId(n) ASC\n"
                    "LIMIT $batch_size"
                )
                update_cypher = (
                    "UNWIND $items AS item\n"
                    f"MATCH (n:{label})\n"
                    "WHERE elementId(n) = item.element_id\n"
                    # The dependent SET acquires the node write lock before the snapshot check.
                    "SET n.embedding_model = n.embedding_model\n"
                    "WITH n, item\n"
                    "WHERE ((n.id IS NULL AND item.expected_id IS NULL) OR n.id = item.expected_id)\n"
                    "  AND ALL(k IN $text_field_keys WHERE\n"
                    "      (n[k] IS NULL AND item.expected_fields[k] IS NULL)\n"
                    "      OR n[k] = item.expected_fields[k]\n"
                    "  )\n"
                    "  AND (\n"
                    "      (n.embedding_model IS NULL AND item.expected_model IS NULL)\n"
                    "      OR n.embedding_model = item.expected_model\n"
                    "  )\n"
                    "  AND (\n"
                    "      (item.expected_has_embedding = false AND n.embedding IS NULL)\n"
                    "      OR (\n"
                    "          item.expected_has_embedding = true\n"
                    "          AND n.embedding IS NOT NULL\n"
                    "          AND size(n.embedding) = item.expected_embedding_dim\n"
                    "      )\n"
                    "  )\n"
                    "  AND (\n"
                    "      n.embedding IS NULL\n"
                    "      OR n.embedding_model IS NULL\n"
                    "      OR n.embedding_model <> $model_name\n"
                    "      OR size(n.embedding) <> $dimension\n"
                    "  )\n"
                    "SET n.embedding = item.embedding,\n"
                    "    n.embedding_model = $model_name\n"
                    "RETURN count(n) AS updated_count"
                )

                while True:
                    result = await session.run(
                        select_cypher,
                        after_element_id=after_element_id,
                        model_name=model_name,
                        dimension=self.embedding_dim,
                        batch_size=validated_batch_size,
                    )
                    rows = await result.data()
                    if not rows:
                        break

                    texts: List[str] = []
                    snapshots: List[Dict[str, Any]] = []
                    for row in rows:
                        raw_fields = row.get("text_fields")
                        text_fields = dict(raw_fields) if isinstance(raw_fields, Mapping) else {}
                        expected_fields = {k: text_fields.get(k) for k in text_field_keys}
                        node_id = row.get("id")
                        labels = [str(lbl) for lbl in (row.get("labels") or [label])]
                        texts.append(
                            build_node_embedding_text(
                                labels,
                                expected_fields,
                                node_id=None if node_id is None else str(node_id),
                            )
                        )
                        snapshots.append(
                            {
                                "element_id": row["element_id"],
                                "expected_id": node_id,
                                "expected_fields": expected_fields,
                                "expected_model": row.get("embedding_model"),
                                "expected_has_embedding": bool(row.get("has_embedding", False)),
                                "expected_embedding_dim": row.get("embedding_dim"),
                            }
                        )

                    raw_vectors = await embedder.embed(texts)
                    if len(raw_vectors) != len(snapshots):
                        raise ValueError(
                            f"Embedder returned {len(raw_vectors)} vectors for {len(snapshots)} nodes."
                        )

                    items = []
                    for idx, (snapshot, raw_vector) in enumerate(zip(snapshots, raw_vectors)):
                        vector = _validate_embedding_vector(
                            raw_vector,
                            self.embedding_dim,
                            label=f"embedding[{idx}]",
                        )
                        items.append({**snapshot, "embedding": vector})

                    async def _write_batch(tx: Any) -> int:
                        res = await tx.run(
                            update_cypher,
                            items=items,
                            text_field_keys=text_field_keys,
                            model_name=model_name,
                            dimension=self.embedding_dim,
                        )
                        record = await res.single()
                        return int(record["updated_count"] if record else 0)

                    total_updated += await session.execute_write(_write_batch)

                    if len(rows) < validated_batch_size:
                        break
                    after_element_id = rows[-1]["element_id"]

        return total_updated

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

    async def vector_search(
        self,
        embedding: Sequence[float],
        top_k: int = DEFAULT_VECTOR_TOP_K,
    ) -> List[Dict[str, Any]]:
        """Perform cosine similarity search across entity and decision vector indexes."""
        assert self._driver is not None, "Neo4j driver is not connected."
        validated_top_k = _validate_positive_int(top_k, "top_k")
        query_vector = _validate_embedding_vector(embedding, self.embedding_dim, label="embedding")

        cypher = """
        CALL db.index.vector.queryNodes($index_name, $top_k, $embedding)
        YIELD node, score
        RETURN node.id AS id,
               node.name AS name,
               labels(node) AS labels,
               score,
               node.embedding_model AS embedding_model,
               properties(node) AS properties
        ORDER BY score DESC, node.id ASC
        """
        best_by_identity: Dict[tuple[tuple[str, ...], str], Dict[str, Any]] = {}

        async with self._driver.session() as session:
            for index_name, _label in CORTEX_VECTOR_INDEXES:
                result = await session.run(
                    cypher,
                    index_name=index_name,
                    top_k=validated_top_k,
                    embedding=query_vector,
                )
                records = await result.data()
                for record in records:
                    raw_score = record.get("score")
                    if isinstance(raw_score, bool) or not isinstance(raw_score, numbers.Real):
                        continue
                    score = float(raw_score)
                    if not math.isfinite(score):
                        continue

                    item: Dict[str, Any] = {
                        "id": record.get("id"),
                        "name": record.get("name"),
                        "labels": [str(lbl) for lbl in (record.get("labels") or [])],
                        "score": score,
                    }
                    if record.get("embedding_model") is not None:
                        item["embedding_model"] = record["embedding_model"]
                    raw_props = record.get("properties")
                    if isinstance(raw_props, Mapping):
                        item["properties"] = {
                            k: v for k, v in raw_props.items() if k != VECTOR_INDEX_PROPERTY
                        }

                    identity = _vector_hit_identity(item)
                    previous = best_by_identity.get(identity)
                    if previous is None or _vector_hit_sort_key(item) < _vector_hit_sort_key(previous):
                        best_by_identity[identity] = item

        merged = sorted(best_by_identity.values(), key=_vector_hit_sort_key)
        return merged[:validated_top_k]

    async def inspect_graph(
        self,
        entity_id: str,
        temporal_point: Optional[datetime] = None,
        max_depth: int = 2,
    ) -> List[Dict[str, Any]]:
        """Legacy relationship traversal for cortex_inspect_graph across all relationship types."""
        assert self._driver is not None, "Neo4j driver is not connected."
        validated_depth = _validate_positive_int(max_depth, "max_depth")
        t_check = _to_utc_iso(temporal_point or datetime.now(timezone.utc))
        cypher = f"""
        MATCH path = (root {{id: $entity_id}})-[r*1..{validated_depth}]-(neighbor)
        WHERE ALL(rel IN r WHERE rel.valid_from <= $t_check AND (rel.valid_to IS NULL OR rel.valid_to > $t_check))
        RETURN neighbor.id AS id, neighbor.name AS name, labels(neighbor) AS labels, length(path) AS depth
        LIMIT 25
        """
        async with self._driver.session() as session:
            result = await session.run(cypher, entity_id=entity_id, t_check=t_check)
            return await result.data()

    async def traverse_dependencies(
        self,
        entity_id: str,
        temporal_point: Optional[datetime] = None,
        max_depth: int = MAX_TRAVERSAL_DEPTH,
        *,
        limit: int = DEFAULT_TRAVERSAL_LIMIT,
    ) -> List[Dict[str, Any]]:
        """Traverse dependency relationships for recall, bounded by half-open bi-temporal validity.

        Scopes traversal to DEPENDS_ON and USES_PROTOCOL edges, converts timestamps with
        Cypher datetime() on every hop, ranks deterministically (depth, confidence,
        valid_from, node id, relationship type, edge path), and exposes edge context.
        """
        assert self._driver is not None, "Neo4j driver is not connected."
        if not isinstance(entity_id, str) or not entity_id.strip():
            raise ValueError("entity_id must be a non-empty string.")
        validated_depth = _validate_positive_int(
            max_depth, "max_depth", maximum=MAX_TRAVERSAL_DEPTH
        )
        validated_limit = _validate_positive_int(limit, "limit")
        if temporal_point is None:
            effective_time = datetime.now(timezone.utc)
        else:
            effective_time = _normalize_temporal_point(temporal_point, name="temporal_point")
        t_check = effective_time.isoformat()

        rel_filter = "|".join(RECALL_DEPENDENCY_REL_TYPES)
        cypher = f"""
        MATCH path = (root {{id: $entity_id}})-[r:{rel_filter}*1..{validated_depth}]-(neighbor)
        WHERE neighbor.id <> $entity_id
          AND (root.valid_from IS NULL OR datetime(root.valid_from) <= datetime($t_check))
          AND (root.valid_to IS NULL OR datetime(root.valid_to) > datetime($t_check))
          AND (neighbor.valid_from IS NULL OR datetime(neighbor.valid_from) <= datetime($t_check))
          AND (neighbor.valid_to IS NULL OR datetime(neighbor.valid_to) > datetime($t_check))
          AND ALL(rel IN r WHERE
            rel.valid_from IS NOT NULL
            AND datetime(rel.valid_from) <= datetime($t_check)
            AND (rel.valid_to IS NULL OR datetime(rel.valid_to) > datetime($t_check))
          )
        WITH neighbor, path, r,
             last(r) AS last_rel,
             length(path) AS depth,
             reduce(c = 1.0, rel IN r |
               CASE WHEN coalesce(rel.confidence, 1.0) < c THEN coalesce(rel.confidence, 1.0) ELSE c END
             ) AS confidence,
             reduce(vf = head(r).valid_from, rel IN tail(r) |
               CASE WHEN datetime(rel.valid_from) > datetime(vf) THEN rel.valid_from ELSE vf END
             ) AS path_valid_from,
             reduce(vt = head(r).valid_to, rel IN tail(r) |
               CASE
                 WHEN vt IS NULL THEN rel.valid_to
                 WHEN rel.valid_to IS NULL THEN vt
                 WHEN datetime(rel.valid_to) < datetime(vt) THEN rel.valid_to
                 ELSE vt
               END
             ) AS path_valid_to,
             [rel IN r | {{
               source_id: startNode(rel).id,
               target_id: endNode(rel).id,
               rel_type: type(rel),
               valid_from: toString(rel.valid_from),
               valid_to: toString(rel.valid_to),
               confidence: coalesce(rel.confidence, 1.0),
               call_pattern: rel.call_pattern
             }}] AS edges,
             reduce(ek = '', rel IN r |
               ek + '|' + type(rel) + ':' + coalesce(startNode(rel).id, '') + '->' + coalesce(endNode(rel).id, '') + ':' + toString(rel.valid_from)
             ) AS edge_key
        ORDER BY depth ASC,
                 confidence DESC,
                 datetime(path_valid_from) DESC,
                 neighbor.id ASC,
                 type(last_rel) ASC,
                 edge_key ASC
        WITH neighbor,
             head(collect({{
               id: neighbor.id,
               name: coalesce(neighbor.name, neighbor.id),
               labels: labels(neighbor),
               depth: depth,
               rel_type: type(last_rel),
               confidence: confidence,
               valid_from: toString(path_valid_from),
               valid_to: toString(path_valid_to),
               call_pattern: last_rel.call_pattern,
               description: neighbor.description,
               content: neighbor.content,
               summary: neighbor.summary,
               decision: neighbor.decision,
               rationale: neighbor.rationale,
               status: neighbor.status,
               path: neighbor.path,
               edges: edges,
               edge_key: edge_key
             }})) AS hit
        ORDER BY hit.depth ASC,
                 hit.confidence DESC,
                 datetime(hit.valid_from) DESC,
                 hit.id ASC,
                 hit.rel_type ASC,
                 hit.edge_key ASC
        LIMIT $limit
        RETURN hit.id AS id,
               hit.name AS name,
               hit.labels AS labels,
               hit.depth AS depth,
               hit.rel_type AS rel_type,
               hit.confidence AS confidence,
               hit.valid_from AS valid_from,
               hit.valid_to AS valid_to,
               hit.call_pattern AS call_pattern,
               hit.description AS description,
               hit.content AS content,
               hit.summary AS summary,
               hit.decision AS decision,
               hit.rationale AS rationale,
               hit.status AS status,
               hit.path AS path,
               hit.edges AS edges
        """
        async with self._driver.session() as session:
            result = await session.run(
                cypher,
                entity_id=entity_id,
                t_check=t_check,
                limit=validated_limit,
            )
            records = await result.data()

        enriched: List[Dict[str, Any]] = []
        for record in records:
            row = dict(record)
            edges = row.get("edges")
            if isinstance(edges, list) and edges and not row.get("edge_context"):
                edge_context = _format_edge_context(edges)
                if edge_context:
                    row["edge_context"] = edge_context
            enriched.append(row)
        return enriched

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
        *,
        embedder: Optional[Embedder] = None,
    ) -> Dict[str, int]:
        """Apply a complete batch of episode reconciliations and receipts in a single atomic transaction."""
        assert self._driver is not None, "Neo4j driver is not connected."
        counts = {"added": 0, "updated": 0, "invalidated": 0, "noop": 0}
        embedder_model_name: Optional[str] = None
        if embedder is not None:
            embedder_model_name = _validate_reconciliation_embedder(embedder, self.embedding_dim)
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
                    node_props = _validate_properties_map(inst.node_data.properties)
                    if VECTOR_MODEL_PROPERTY in node_props:
                        raise ValueError(
                            f"Reserved graph property name is not allowed: {VECTOR_MODEL_PROPERTY}"
                        )
                    if embedder is not None and inst.node_data.embedding is not None:
                        raise ValueError(
                            "Model-supplied node embeddings are not accepted when an embedder is configured."
                        )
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
        text_field_keys = list(EMBEDDING_TEXT_FIELDS)
        field_projection = _build_embedding_field_projection("n")

        @unit_of_work(timeout=self.tx_timeout)
        async def _apply_batch(tx: Any) -> Dict[str, int]:
            tx_counts = {"added": 0, "updated": 0, "invalidated": 0, "noop": 0}
            touched_nodes: Dict[str, Dict[str, Any]] = {}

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
                        extra_labels = [lbl for lbl in node.labels[1:] if lbl != primary_label]
                        extra_label_clause = (
                            f"\nSET n:{':'.join(dict.fromkeys(extra_labels))}" if extra_labels else ""
                        )
                        if embedder is not None:
                            cypher = (
                                f"MERGE (n:{primary_label} {{id: $id}})\n"
                                "ON CREATE SET n.valid_from = $event_time, n.valid_to = NULL\n"
                                "ON MATCH SET n.recorded_at = $recorded_at\n"
                                "WITH n,\n"
                                "     labels(n) AS prev_labels,\n"
                                "     n.embedding_model AS prev_embedding_model,\n"
                                "     n.embedding IS NOT NULL AS prev_has_embedding,\n"
                                "     CASE WHEN n.embedding IS NOT NULL THEN size(n.embedding) ELSE NULL END AS prev_embedding_dim,\n"
                                "     {\n"
                                f"{field_projection}\n"
                                "     } AS prev_fields\n"
                                "SET n.name = $name,\n"
                                "    n.recorded_at = $recorded_at\n"
                                f"SET n += $properties{extra_label_clause}\n"
                                "RETURN elementId(n) AS element_id,\n"
                                "       n.id AS id,\n"
                                "       prev_labels,\n"
                                "       prev_fields,\n"
                                "       prev_embedding_model,\n"
                                "       prev_has_embedding,\n"
                                "       prev_embedding_dim,\n"
                                "       labels(n) AS new_labels,\n"
                                "       {\n"
                                f"{field_projection}\n"
                                "       } AS new_fields"
                            )
                            res = await tx.run(cypher, **params)
                            record = await res.single()
                            if record is None:
                                raise RuntimeError(f"Node mutation returned no record for ADD: {node_id}")
                            _record_touched_node(touched_nodes, record, text_field_keys, id_key="id")
                        else:
                            embedding_clause = ""
                            if node.embedding is not None:
                                embedding_clause = ",\n    n.embedding = $embedding"
                                params["embedding"] = list(node.embedding)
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
                        params = {
                            "id": node.id,
                            "recorded_at": recorded_at,
                            "properties": props,
                        }
                        if node.name.strip():
                            params["name"] = node.name
                        if embedder is not None:
                            name_set_clause = "SET n.name = $name\n" if node.name.strip() else ""
                            cypher = (
                                f"MATCH (n{label_clause} {{id: $id}})\n"
                                "SET n.recorded_at = $recorded_at\n"
                                "WITH n,\n"
                                "     labels(n) AS prev_labels,\n"
                                "     n.embedding_model AS prev_embedding_model,\n"
                                "     n.embedding IS NOT NULL AS prev_has_embedding,\n"
                                "     CASE WHEN n.embedding IS NOT NULL THEN size(n.embedding) ELSE NULL END AS prev_embedding_dim,\n"
                                "     {\n"
                                f"{field_projection}\n"
                                "     } AS prev_fields\n"
                                f"{name_set_clause}"
                                "SET n += $properties\n"
                                "RETURN elementId(n) AS element_id,\n"
                                "       n.id AS node_id,\n"
                                "       prev_labels,\n"
                                "       prev_fields,\n"
                                "       prev_embedding_model,\n"
                                "       prev_has_embedding,\n"
                                "       prev_embedding_dim,\n"
                                "       labels(n) AS new_labels,\n"
                                "       {\n"
                                f"{field_projection}\n"
                                "       } AS new_fields"
                            )
                            res = await tx.run(cypher, **params)
                            record = await res.single()
                            if record is None:
                                raise MissingGraphEndpointError(f"Node not found for UPDATE: {node.id}")
                            _record_touched_node(touched_nodes, record, text_field_keys, id_key="node_id")
                        else:
                            set_lines = ["SET n.recorded_at = $recorded_at"]
                            if node.name.strip():
                                set_lines.append("    n.name = $name")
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

            # Embed and persist vectors for mutated indexed nodes inside the receipt transaction.
            if embedder is not None and touched_nodes:
                assert embedder_model_name is not None
                embed_targets: List[Tuple[str, str]] = []
                for entry in touched_nodes.values():
                    latest_labels = entry["latest_labels"]
                    if not any(lbl in INDEXED_NODE_LABELS for lbl in latest_labels):
                        continue
                    node_id = entry["node_id"]
                    node_id_str = None if node_id is None else str(node_id)
                    latest_text = build_node_embedding_text(
                        latest_labels,
                        entry["latest_fields"],
                        node_id=node_id_str,
                    )
                    initial_labels = entry["initial_labels"]
                    initial_is_indexed = any(lbl in INDEXED_NODE_LABELS for lbl in initial_labels)
                    has_fresh_embedding = (
                        initial_is_indexed
                        and entry["initial_has_embedding"]
                        and entry["initial_model"] == embedder_model_name
                        and entry["initial_embedding_dim"] == self.embedding_dim
                    )
                    if has_fresh_embedding:
                        initial_text = build_node_embedding_text(
                            initial_labels,
                            entry["initial_fields"],
                            node_id=node_id_str,
                        )
                        if latest_text == initial_text:
                            continue
                    embed_targets.append((entry["element_id"], latest_text))

                if embed_targets:
                    raw_vectors = await embedder.embed([text for _, text in embed_targets])
                    if len(raw_vectors) != len(embed_targets):
                        raise ValueError(
                            f"Embedder returned {len(raw_vectors)} vectors for {len(embed_targets)} nodes."
                        )
                    items = []
                    for idx, ((element_id, _), raw_vector) in enumerate(
                        zip(embed_targets, raw_vectors)
                    ):
                        vector = _validate_embedding_vector(
                            raw_vector,
                            self.embedding_dim,
                            label=f"embedding[{idx}]",
                        )
                        items.append({"element_id": element_id, "embedding": vector})

                    emb_res = await tx.run(
                        "UNWIND $items AS item\n"
                        "MATCH (n)\n"
                        "WHERE elementId(n) = item.element_id\n"
                        f"SET n.{VECTOR_INDEX_PROPERTY} = item.embedding,\n"
                        f"    n.{VECTOR_MODEL_PROPERTY} = $embedding_model\n"
                        "RETURN count(n) AS updated_count",
                        items=items,
                        embedding_model=embedder_model_name,
                    )
                    emb_record = await emb_res.single()
                    updated_count = int(emb_record["updated_count"] if emb_record else 0)
                    if updated_count != len(items):
                        raise RuntimeError(
                            f"Failed to persist embeddings for all mutated nodes: "
                            f"expected {len(items)}, updated {updated_count}."
                        )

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
