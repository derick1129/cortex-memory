from datetime import datetime, timezone
from enum import Enum
import math
from typing import Any, Dict, List, Literal, Optional
from uuid import UUID, uuid4
from pydantic import BaseModel, Field, field_validator, model_validator
from cortex.core.hashing import compute_content_hash


ALLOWED_NODE_LABELS: frozenset[str] = frozenset({
    "CodeEntity",
    "ArchitecturalDecision",
    "ErrorPattern",
    "Protocol",
    "Service",
})

ALLOWED_RELATIONSHIP_TYPES: frozenset[str] = frozenset({
    "DEPENDS_ON",
    "MUTATES",
    "SUPERSEDES",
    "USES_PROTOCOL",
    "RESOLVED_BY",
})

RESERVED_GRAPH_PROPERTIES: frozenset[str] = frozenset({
    "id",
    "name",
    "labels",
    "source_id",
    "target_id",
    "rel_type",
    "valid_from",
    "valid_to",
    "recorded_at",
    "confidence",
    "embedding",
    "embedding_model",
})


def derive_decision_id(event_id: UUID, instruction_index: int) -> str:
    """Derive a deterministic node ID for a new ArchitecturalDecision."""
    return f"decision:{event_id}:{instruction_index}"


def _validate_graph_properties(props: Dict[str, Any]) -> Dict[str, Any]:
    for key in props:
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Graph property names must be non-empty strings.")
        if key in RESERVED_GRAPH_PROPERTIES:
            raise ValueError(f"Reserved graph property name is not allowed: {key}")
    return props


class EventType(str, Enum):
    TOOL_CALL = "tool_call"
    USER_PROMPT = "user_prompt"
    GIT_COMMIT = "git_commit"
    TEST_FAILURE = "test_failure"
    FILE_EDIT = "file_edit"


class OutcomeStatus(str, Enum):
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    PENDING = "PENDING"


class EpisodicEvent(BaseModel):
    event_id: UUID = Field(default_factory=uuid4)
    session_id: str
    turn_index: int
    valid_time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    recorded_time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    event_type: EventType
    target_entity: Optional[str] = None
    payload: Dict[str, Any]
    outcome_status: OutcomeStatus
    content_hash: str = ""
    consolidated: bool = False
    consolidated_at: Optional[datetime] = None

    def model_post_init(self, __context: Any) -> None:
        if not self.content_hash:
            raw_repr = str(self.payload.get("stderr") or self.payload.get("error") or self.payload)
            self.content_hash = compute_content_hash(raw_repr)


class WorkingMemoryState(BaseModel):
    session_id: str
    active_goal: str = ""
    current_hypothesis: str = ""
    scratchpad_notes: str = ""
    turn_window: List[Dict[str, Any]] = Field(default_factory=list)
    last_updated: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class GraphNode(BaseModel):
    id: str
    name: str
    labels: List[str]
    properties: Dict[str, Any] = Field(default_factory=dict)
    embedding: Optional[List[float]] = None

    @field_validator("properties")
    @classmethod
    def _validate_properties(cls, value: Dict[str, Any]) -> Dict[str, Any]:
        return _validate_graph_properties(value)


class GraphRelationship(BaseModel):
    source_id: str
    target_id: str
    rel_type: str
    valid_from: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    valid_to: Optional[datetime] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    properties: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("confidence")
    @classmethod
    def _validate_confidence_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Relationship confidence must be a finite number.")
        return value

    @field_validator("properties")
    @classmethod
    def _validate_properties(cls, value: Dict[str, Any]) -> Dict[str, Any]:
        return _validate_graph_properties(value)

    @model_validator(mode="after")
    def _validate_interval(self) -> "GraphRelationship":
        if self.valid_to is not None and self.valid_to <= self.valid_from:
            raise ValueError("Relationship valid_to must be after valid_from.")
        return self


class ReconciliationAction(str, Enum):
    ADD = "ADD"
    UPDATE = "UPDATE"
    DELETE = "DELETE"
    NOOP = "NOOP"


class ReconciliationInstruction(BaseModel):
    action: ReconciliationAction
    target_type: Literal["NODE", "RELATIONSHIP"]
    source_id: Optional[str] = None
    target_id: Optional[str] = None
    rel_type: Optional[str] = None
    node_data: Optional[GraphNode] = None
    relationship_data: Optional[GraphRelationship] = None
    reasoning: str

    @model_validator(mode="after")
    def _validate_action_fields(self) -> "ReconciliationInstruction":
        if self.action == ReconciliationAction.NOOP:
            if self.node_data is not None or self.relationship_data is not None:
                raise ValueError("NOOP instructions must not include node_data or relationship_data.")
            return self

        if self.target_type == "NODE":
            if self.relationship_data is not None or self.rel_type is not None:
                raise ValueError("NODE instructions must not include relationship fields.")

            if self.action == ReconciliationAction.ADD:
                if self.node_data is None:
                    raise ValueError("ADD NODE requires node_data.")
                if self.source_id is not None or self.target_id is not None:
                    raise ValueError("ADD NODE must not set source_id or target_id.")
                if not self.node_data.labels:
                    raise ValueError("ADD NODE requires at least one label.")
                invalid_labels = [lbl for lbl in self.node_data.labels if lbl not in ALLOWED_NODE_LABELS]
                if invalid_labels:
                    raise ValueError(f"Unapproved node label(s): {', '.join(invalid_labels)}")
                if not self.node_data.name.strip():
                    raise ValueError("ADD NODE requires a non-empty name.")
                if not self.node_data.id.strip() and "ArchitecturalDecision" not in self.node_data.labels:
                    raise ValueError("ADD NODE requires a non-empty id for non-decision nodes.")
                return self

            if self.action == ReconciliationAction.UPDATE:
                if self.node_data is None:
                    raise ValueError("UPDATE NODE requires node_data.")
                if self.source_id is not None or self.target_id is not None:
                    raise ValueError("UPDATE NODE must not set source_id or target_id.")
                if not self.node_data.id.strip():
                    raise ValueError("UPDATE NODE requires a non-empty node_data.id.")
                invalid_labels = [lbl for lbl in self.node_data.labels if lbl not in ALLOWED_NODE_LABELS]
                if invalid_labels:
                    raise ValueError(f"Unapproved node label(s): {', '.join(invalid_labels)}")
                return self

            if self.action == ReconciliationAction.DELETE:
                node_id = self.source_id or self.target_id or (self.node_data.id if self.node_data else None)
                if not node_id or not node_id.strip():
                    raise ValueError("DELETE NODE requires a non-empty node identifier.")
                return self

        # target_type == "RELATIONSHIP"
        if self.node_data is not None:
            raise ValueError("RELATIONSHIP instructions must not include node_data.")

        if self.action in (ReconciliationAction.ADD, ReconciliationAction.UPDATE):
            if self.relationship_data is None:
                raise ValueError(f"{self.action.value} RELATIONSHIP requires relationship_data.")
            rel = self.relationship_data
            if not rel.source_id.strip() or not rel.target_id.strip():
                raise ValueError(f"{self.action.value} RELATIONSHIP requires non-empty source_id and target_id.")
            if rel.rel_type not in ALLOWED_RELATIONSHIP_TYPES:
                raise ValueError(f"Unapproved relationship type: {rel.rel_type}")
            if self.source_id is not None and self.source_id != rel.source_id:
                raise ValueError("source_id does not match relationship_data.source_id.")
            if self.target_id is not None and self.target_id != rel.target_id:
                raise ValueError("target_id does not match relationship_data.target_id.")
            if self.rel_type is not None and self.rel_type != rel.rel_type:
                raise ValueError("rel_type does not match relationship_data.rel_type.")
            return self

        # DELETE RELATIONSHIP
        rel = self.relationship_data
        src = self.source_id if self.source_id is not None else (rel.source_id if rel else None)
        dst = self.target_id if self.target_id is not None else (rel.target_id if rel else None)
        rt = self.rel_type if self.rel_type is not None else (rel.rel_type if rel else None)
        if rel is not None:
            if self.source_id is not None and self.source_id != rel.source_id:
                raise ValueError("source_id does not match relationship_data.source_id.")
            if self.target_id is not None and self.target_id != rel.target_id:
                raise ValueError("target_id does not match relationship_data.target_id.")
            if self.rel_type is not None and self.rel_type != rel.rel_type:
                raise ValueError("rel_type does not match relationship_data.rel_type.")
        if not src or not src.strip() or not dst or not dst.strip() or not rt or not rt.strip():
            raise ValueError("DELETE RELATIONSHIP requires source_id, target_id, and rel_type.")
        if rt not in ALLOWED_RELATIONSHIP_TYPES:
            raise ValueError(f"Unapproved relationship type: {rt}")
        return self


class EpisodeReconciliation(BaseModel):
    event_id: UUID
    instructions: List[ReconciliationInstruction] = Field(default_factory=list)
