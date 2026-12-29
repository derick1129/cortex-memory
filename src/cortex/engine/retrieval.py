"""Hybrid multi-tier memory retrieval, RRF ranking, and exact token-budgeted rendering.

Modalities and temporal semantics:
- Vector hits (Tier 3) represent *current* node content from Neo4j vector indexes.
  Because embeddings are not versioned historically, explicit historical queries
  (``temporal_point is not None``) omit both live vector search and the live
  Tier 1 working-memory scratchpad, relying strictly on temporally verified graph
  traversal (Tier 4) and episodic failure evidence (Tier 2).
- Graph/vector candidate identity is canonicalized as ``"{labels}:{id}"`` where
  ``labels`` are sorted, deduplicated node labels joined with ``":"``.
- Episodic candidate identity is canonicalized as the event UUID string.
- Each candidate is deduplicated within each modality before calling
  ``fuse_reciprocal_ranks`` so repeated paths or hits contribute at most once
  per modality.
- Temporal validity follows half-open intervals ``valid_from <= t < valid_to``
  (with ``valid_to is None`` treated as open).

Expected dependency hit schemas:
- ``VectorSearchStore.vector_search(embedding, top_k=15)`` returns dicts with:
  - Required: ``id`` (str)
  - Existing Neo4j fields: ``name`` (str), ``labels`` (list[str]), ``score`` (float)
  - Optional: ``description`` / ``content`` / ``summary`` (str), ``status`` (str),
    ``path`` (str)
- ``GraphTraversalStore.traverse_dependencies(entity_id, temporal_point=None, max_depth=2)``
  returns dicts with:
  - Required: ``id`` (str)
  - Existing Neo4j fields: ``name`` (str), ``labels`` (list[str]), ``depth`` (int)
  - Optional: ``rel_type`` / ``relationship_type`` / ``relation`` (str),
    ``edge_context`` (str | dict), ``call_pattern`` (str), ``confidence`` (float),
    ``valid_from`` / ``valid_to`` (datetime | ISO 8601 str | None),
    ``edges`` (list[dict] with optional ``valid_from`` / ``valid_to``),
    ``description`` / ``content`` / ``summary`` (str), ``status`` (str)
- ``EpisodicFailureStore.find_related_failures(query_hash, target_entity, temporal_point, limit=15)``
  returns dicts with:
  - Required: ``event_id`` (UUID | str)
  - Optional: ``content_hash`` (str), ``target_entity`` (str | None),
    ``valid_time`` (datetime | ISO 8601 str), ``event_type`` (str),
    ``outcome_status`` (str), ``payload`` (dict[str, Any]),
    ``remedy`` (str | None), ``summary`` (str | None),
    ``match_type`` (str | None), ``exact_hash_match`` (bool | None)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
from typing import Any, Callable, Optional, Protocol
from uuid import UUID

from cortex.config import CortexConfig
from cortex.core.hashing import compute_content_hash
from cortex.engine.embeddings import Embedder
from cortex.engine.rrf import fuse_reciprocal_ranks
from cortex.engine.token_budgeter import HARD_TOKEN_CEILING, TokenBudgeter

DEFAULT_MAX_TOKENS = 2000
DEFAULT_VECTOR_TOP_K = 15
DEFAULT_GRAPH_MAX_DEPTH = 2
DEFAULT_EPISODIC_LIMIT = 15
EMPTY_RESULT_MESSAGE = "No historical memories found for query."

SECTION_SCRATCHPAD = "Active Working Scratchpad"
SECTION_DECISIONS = "Active Architectural Constraints"
SECTION_DEPENDENCIES = "Code Dependencies & Interfaces"
SECTION_EPISODIC = "Known Gotchas & Past Remedies"

_DECISION_LABEL = "ArchitecturalDecision"


class VectorSearchStore(Protocol):
    """Narrow protocol for Tier 3 semantic vector retrieval."""

    async def vector_search(
        self,
        embedding: list[float],
        top_k: int = DEFAULT_VECTOR_TOP_K,
    ) -> list[dict[str, Any]]:
        ...


class GraphTraversalStore(Protocol):
    """Narrow protocol for Tier 4 bi-temporal dependency traversal."""

    async def traverse_dependencies(
        self,
        entity_id: str,
        temporal_point: datetime | None = None,
        max_depth: int = DEFAULT_GRAPH_MAX_DEPTH,
    ) -> list[dict[str, Any]]:
        ...


class EpisodicFailureStore(Protocol):
    """Narrow protocol for Tier 2 episodic failure lookup."""

    async def find_related_failures(
        self,
        query_hash: str,
        target_entity: str | None,
        temporal_point: datetime,
        limit: int = DEFAULT_EPISODIC_LIMIT,
    ) -> list[dict[str, Any]]:
        ...


class WorkingMemoryProvider(Protocol):
    """Narrow protocol for Tier 1 live working-memory scratchpad formatting."""

    def format_context(self, session_id: str) -> str:
        ...


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _validate_non_negative_weight(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return float(value)


def _normalize_temporal_point(temporal_point: datetime, name: str = "temporal_point") -> datetime:
    if not isinstance(temporal_point, datetime):
        raise ValueError(f"{name} must be a timezone-aware datetime, got {type(temporal_point).__name__}.")
    if temporal_point.tzinfo is None or temporal_point.utcoffset() is None:
        raise ValueError(f"{name} must include an explicit timezone offset.")
    return temporal_point.astimezone(timezone.utc)


def _parse_optional_instant(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            return None
        return value.astimezone(timezone.utc)
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError:
            return None
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            return None
        return parsed.astimezone(timezone.utc)
    return None


def _interval_active_at(valid_from_raw: Any, valid_to_raw: Any, point: datetime) -> bool:
    valid_from = _parse_optional_instant(valid_from_raw)
    if valid_from is not None and point < valid_from:
        return False
    valid_to = _parse_optional_instant(valid_to_raw)
    if valid_to is not None and point >= valid_to:
        return False
    return True


def _graph_hit_active_at(hit: dict[str, Any], point: datetime) -> bool:
    if not _interval_active_at(hit.get("valid_from"), hit.get("valid_to"), point):
        return False
    edges = hit.get("edges")
    if isinstance(edges, list):
        for edge in edges:
            if isinstance(edge, dict) and not _interval_active_at(
                edge.get("valid_from"), edge.get("valid_to"), point
            ):
                return False
    return True


def _episodic_hit_active_at(hit: dict[str, Any], point: datetime) -> bool:
    valid_time = _parse_optional_instant(hit.get("valid_time"))
    if valid_time is not None and valid_time > point:
        return False
    return True


def _canonical_labels(raw_labels: Any) -> tuple[str, ...]:
    if isinstance(raw_labels, str):
        label = raw_labels.strip()
        return (label,) if label else ("Node",)
    if isinstance(raw_labels, (list, tuple, set, frozenset)):
        cleaned = sorted({str(lbl).strip() for lbl in raw_labels if str(lbl).strip()})
        if cleaned:
            return tuple(cleaned)
    return ("Node",)


def _canonical_node_key(hit: dict[str, Any]) -> tuple[str, str, tuple[str, ...]]:
    raw_id = hit.get("id")
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise ValueError(f"Graph/vector hit missing non-empty string 'id': {hit!r}")
    node_id = raw_id.strip()
    labels = _canonical_labels(hit.get("labels"))
    key = f"{':'.join(labels)}:{node_id}"
    return key, node_id, labels


def _canonical_episodic_key(hit: dict[str, Any]) -> str:
    raw_id = hit.get("event_id")
    if raw_id is None:
        raise ValueError(f"Episodic hit missing 'event_id': {hit!r}")
    if isinstance(raw_id, UUID):
        return str(raw_id)
    raw_str = str(raw_id).strip()
    if not raw_str:
        raise ValueError(f"Episodic hit missing non-empty 'event_id': {hit!r}")
    try:
        return str(UUID(raw_str))
    except ValueError:
        return raw_str


def _finite_score(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _extract_first_text(mapping: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        text = _clean_text(mapping.get(key))
        if text:
            return text
    return ""


def _clamp_plain_text(text: str, budgeter: TokenBudgeter) -> str:
    if budgeter.estimate_tokens(text) <= budgeter.max_tokens:
        return text
    low = 1
    high = len(text)
    best = ""
    while low <= high:
        mid = (low + high) // 2
        candidate = text[:mid].rstrip()
        if not candidate:
            low = mid + 1
            continue
        if budgeter.estimate_tokens(candidate) <= budgeter.max_tokens:
            best = candidate
            low = mid + 1
        else:
            high = mid - 1
    return best


@dataclass
class _CandidateRecord:
    doc_id: str
    kind: str  # "node" or "episodic"
    data: dict[str, Any] = field(default_factory=dict)
    labels: tuple[str, ...] = ()
    modalities: set[str] = field(default_factory=set)

    def merge_node(self, hit: dict[str, Any], labels: tuple[str, ...], modality: str) -> None:
        self.modalities.add(modality)
        if not self.labels:
            self.labels = labels
        properties = hit.get("properties")
        if isinstance(properties, dict):
            hit = {
                **hit,
                **{
                    key: properties[key]
                    for key in ("status", "description", "content", "summary", "decision", "rationale")
                    if key in properties and hit.get(key) in (None, "")
                },
            }
        for key, value in hit.items():
            if value is None:
                continue
            if key not in self.data or self.data[key] is None or self.data[key] == "":
                self.data[key] = value
                continue
            if key == "depth":
                if (
                    isinstance(value, int)
                    and not isinstance(value, bool)
                    and isinstance(self.data[key], int)
                    and value < self.data[key]
                ):
                    self.data[key] = value
            elif key == "score":
                new_score = _finite_score(value)
                old_score = _finite_score(self.data[key])
                if new_score is not None and (old_score is None or new_score > old_score):
                    self.data[key] = new_score


def _format_node_line(record: _CandidateRecord) -> str:
    data = record.data
    node_id = _clean_text(data.get("id"))
    name = _clean_text(data.get("name")) or node_id
    headline = name if not node_id or node_id == name else f"{name} (`{node_id}`)"

    details: list[str] = []
    status = _clean_text(data.get("status"))
    if status:
        details.append(f"status {status}")

    rel_type = _extract_first_text(data, ("rel_type", "relationship_type", "relation"))
    if rel_type:
        details.append(f"via {rel_type}")

    depth = data.get("depth")
    if isinstance(depth, int) and not isinstance(depth, bool):
        details.append(f"depth {depth}")

    confidence = _finite_score(data.get("confidence"))
    if confidence is not None:
        details.append(f"confidence {confidence:.2f}")

    score = _finite_score(data.get("score"))
    if score is not None:
        details.append(f"score {score:.3f}")

    valid_from = _parse_optional_instant(data.get("valid_from"))
    valid_to = _parse_optional_instant(data.get("valid_to"))
    if valid_from is not None:
        end_label = valid_to.isoformat() if valid_to is not None else "open"
        details.append(f"valid {valid_from.isoformat()}..{end_label}")

    edge_context = data.get("edge_context")
    if isinstance(edge_context, str) and edge_context.strip():
        details.append(edge_context.strip())
    elif isinstance(edge_context, dict) and edge_context:
        rendered_ctx = ", ".join(f"{k}={v}" for k, v in edge_context.items())
        details.append(rendered_ctx)
    else:
        call_pattern = _clean_text(data.get("call_pattern"))
        if call_pattern:
            details.append(call_pattern)

    line = f"- {headline}"
    if details:
        line += f" ({', '.join(details)})"

    body = _extract_first_text(data, ("content", "decision", "description", "summary"))
    if body and body != name:
        line += f": {body}"
    rationale = _clean_text(data.get("rationale"))
    if rationale and rationale not in {body, name}:
        line += f" (Rationale: {rationale})"
    return line


def _format_episodic_line(record: _CandidateRecord) -> str:
    data = record.data
    payload = data.get("payload") if isinstance(data.get("payload"), dict) else {}

    target = _clean_text(data.get("target_entity"))
    summary = _clean_text(data.get("summary")) or _extract_first_text(
        payload, ("summary", "error", "stderr", "message")
    )
    remedy = _clean_text(data.get("remedy")) or _extract_first_text(
        payload, ("remedy", "fix", "resolution")
    )

    label = target or "Past failure"
    line = f"- [{label}]"
    if summary:
        line += f" {summary}"
    if remedy:
        line += f" | Remedy: {remedy}"

    meta: list[str] = []
    if data.get("exact_hash_match") is True or _clean_text(data.get("match_type")) == "exact_hash":
        meta.append("exact hash match")
    valid_time = _parse_optional_instant(data.get("valid_time"))
    if valid_time is not None:
        meta.append(valid_time.isoformat())
    content_hash = _clean_text(data.get("content_hash"))
    if content_hash:
        meta.append(f"hash {content_hash[:12]}")
    if meta:
        line += f" ({', '.join(meta)})"
    return line


class MemoryRetriever:
    """Orchestrates multi-tier hybrid retrieval, RRF fusion, and exact token packing."""

    def __init__(
        self,
        vector_store: VectorSearchStore | None = None,
        graph_store: GraphTraversalStore | None = None,
        episodic_store: EpisodicFailureStore | None = None,
        embedder: Embedder | None = None,
        working_memory: WorkingMemoryProvider | None = None,
        config: CortexConfig | None = None,
        *,
        vector_top_k: int = DEFAULT_VECTOR_TOP_K,
        graph_max_depth: int = DEFAULT_GRAPH_MAX_DEPTH,
        episodic_limit: int = DEFAULT_EPISODIC_LIMIT,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.graph_store = graph_store
        self.episodic_store = episodic_store
        self.embedder = embedder
        self.working_memory = working_memory
        self.config = config or CortexConfig()

        _validate_positive_int(self.config.context_budget_ceiling, "context_budget_ceiling")
        if (
            isinstance(self.config.rrf_k, bool)
            or not isinstance(self.config.rrf_k, int)
            or self.config.rrf_k < 0
        ):
            raise ValueError(f"rrf_k must be a non-negative integer, got {self.config.rrf_k!r}")
        _validate_non_negative_weight(self.config.weight_vector, "weight_vector")
        _validate_non_negative_weight(self.config.weight_graph, "weight_graph")
        _validate_non_negative_weight(self.config.weight_episodic, "weight_episodic")

        self.vector_top_k = _validate_positive_int(vector_top_k, "vector_top_k")
        validated_depth = _validate_positive_int(graph_max_depth, "graph_max_depth")
        if validated_depth > DEFAULT_GRAPH_MAX_DEPTH:
            raise ValueError(
                f"graph_max_depth must be at most {DEFAULT_GRAPH_MAX_DEPTH}, got {validated_depth}"
            )
        self.graph_max_depth = validated_depth
        self.episodic_limit = _validate_positive_int(episodic_limit, "episodic_limit")
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))

    def _effective_budget(self, max_tokens: int) -> int:
        requested = _validate_positive_int(max_tokens, "max_tokens")
        return min(requested, self.config.context_budget_ceiling, HARD_TOKEN_CEILING)

    async def _fetch_vector_hits(self, query: str) -> list[dict[str, Any]]:
        if self.embedder is None or self.vector_store is None or not query.strip():
            return []
        embeddings = await self.embedder.embed([query])
        if len(embeddings) != 1:
            raise ValueError(f"Expected 1 query embedding, got {len(embeddings)}.")
        hits = await self.vector_store.vector_search(embeddings[0], top_k=self.vector_top_k)
        if not hits:
            return []
        if all(_finite_score(hit.get("score")) is not None for hit in hits):
            return sorted(hits, key=lambda h: -float(h["score"]))
        return list(hits)

    async def _fetch_graph_hits(
        self,
        target_entity: str | None,
        temporal_point: datetime,
    ) -> list[dict[str, Any]]:
        if self.graph_store is None or not target_entity or not target_entity.strip():
            return []
        hits = await self.graph_store.traverse_dependencies(
            entity_id=target_entity,
            temporal_point=temporal_point,
            max_depth=self.graph_max_depth,
        )
        return [hit for hit in hits if _graph_hit_active_at(hit, temporal_point)]

    async def _fetch_episodic_hits(
        self,
        query: str,
        target_entity: str | None,
        temporal_point: datetime,
    ) -> list[dict[str, Any]]:
        if self.episodic_store is None:
            return []
        has_query = bool(query.strip())
        has_target = bool(target_entity and target_entity.strip())
        if not has_query and not has_target:
            return []
        query_hash = compute_content_hash(query)
        hits = await self.episodic_store.find_related_failures(
            query_hash=query_hash,
            target_entity=target_entity,
            temporal_point=temporal_point,
            limit=self.episodic_limit,
        )
        return [hit for hit in hits if _episodic_hit_active_at(hit, temporal_point)]

    async def query(
        self,
        query: str,
        session_id: str | None = None,
        target_entity: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temporal_point: datetime | None = None,
    ) -> str:
        """Retrieve, fuse, temporally verify, and pack memory context within the token budget."""
        budgeter = TokenBudgeter(max_tokens=self._effective_budget(max_tokens))

        if temporal_point is None:
            is_historical = False
            effective_time = _normalize_temporal_point(self._now_fn(), name="now_fn()")
        else:
            is_historical = True
            effective_time = _normalize_temporal_point(temporal_point, name="temporal_point")

        items: list[dict[str, str]] = []
        if not is_historical and session_id and self.working_memory is not None:
            wm_text = self.working_memory.format_context(session_id)
            if wm_text and wm_text.strip():
                items.append({"section": SECTION_SCRATCHPAD, "content": wm_text})

        vector_hits = [] if is_historical else await self._fetch_vector_hits(query)
        graph_hits = await self._fetch_graph_hits(target_entity, effective_time)
        episodic_hits = await self._fetch_episodic_hits(query, target_entity, effective_time)

        candidates: dict[str, _CandidateRecord] = {}
        rankings: dict[str, list[str]] = {}

        if vector_hits:
            deduped_vector: list[str] = []
            seen_vector: set[str] = set()
            for hit in vector_hits:
                doc_id, _node_id, labels = _canonical_node_key(hit)
                if doc_id not in candidates:
                    candidates[doc_id] = _CandidateRecord(doc_id=doc_id, kind="node")
                candidates[doc_id].merge_node(hit, labels, "vector")
                if doc_id not in seen_vector:
                    seen_vector.add(doc_id)
                    deduped_vector.append(doc_id)
            rankings["vector"] = deduped_vector

        if graph_hits:
            deduped_graph: list[str] = []
            seen_graph: set[str] = set()
            for hit in graph_hits:
                doc_id, _node_id, labels = _canonical_node_key(hit)
                if doc_id not in candidates:
                    candidates[doc_id] = _CandidateRecord(doc_id=doc_id, kind="node")
                candidates[doc_id].merge_node(hit, labels, "graph")
                if doc_id not in seen_graph:
                    seen_graph.add(doc_id)
                    deduped_graph.append(doc_id)
            rankings["graph"] = deduped_graph

        if episodic_hits:
            deduped_episodic: list[str] = []
            seen_episodic: set[str] = set()
            for hit in episodic_hits:
                doc_id = _canonical_episodic_key(hit)
                if doc_id not in candidates:
                    candidates[doc_id] = _CandidateRecord(
                        doc_id=doc_id,
                        kind="episodic",
                        data=dict(hit),
                        modalities={"episodic"},
                    )
                if doc_id not in seen_episodic:
                    seen_episodic.add(doc_id)
                    deduped_episodic.append(doc_id)
            rankings["episodic"] = deduped_episodic

        if rankings:
            weights = {
                "vector": self.config.weight_vector,
                "graph": self.config.weight_graph,
                "episodic": self.config.weight_episodic,
            }
            fused = fuse_reciprocal_ranks(
                rankings=rankings,
                weights=weights,
                k=self.config.rrf_k,
            )

            decision_lines: list[str] = []
            dependency_lines: list[str] = []
            episodic_lines: list[str] = []

            for doc_id, _score in fused:
                record = candidates[doc_id]
                if record.kind == "episodic":
                    episodic_lines.append(_format_episodic_line(record))
                elif _DECISION_LABEL in record.labels:
                    decision_lines.append(_format_node_line(record))
                else:
                    dependency_lines.append(_format_node_line(record))

            if decision_lines:
                items.append({"section": SECTION_DECISIONS, "content": "\n".join(decision_lines)})
            if dependency_lines:
                items.append(
                    {"section": SECTION_DEPENDENCIES, "content": "\n".join(dependency_lines)}
                )
            if episodic_lines:
                items.append({"section": SECTION_EPISODIC, "content": "\n".join(episodic_lines)})

        if not items:
            return _clamp_plain_text(EMPTY_RESULT_MESSAGE, budgeter)

        return budgeter.pack(items)
