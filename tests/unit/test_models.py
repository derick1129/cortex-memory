from datetime import datetime, timezone
from uuid import UUID
import pytest
from pydantic import ValidationError
from cortex.core.models import (
    EpisodicEvent,
    GraphNode,
    GraphRelationship,
    RESERVED_GRAPH_PROPERTIES,
    ReconciliationAction,
    ReconciliationInstruction,
    WorkingMemoryState,
)


def test_episodic_event_creation():
    event = EpisodicEvent(
        session_id="sess_123",
        turn_index=1,
        valid_time=datetime.now(timezone.utc),
        event_type="test_failure",
        payload={"stderr": "AssertionError: 404 != 200"},
        outcome_status="FAILED",
    )
    assert isinstance(event.event_id, UUID)
    assert len(event.content_hash) == 64
    assert event.consolidated is False


def test_embedding_model_is_reserved_at_validation_boundary():
    assert "embedding_model" in RESERVED_GRAPH_PROPERTIES

    with pytest.raises(ValidationError, match="embedding_model"):
        GraphNode(
            id="src/a.py",
            name="a.py",
            labels=["CodeEntity"],
            properties={"embedding_model": "spoofed"},
        )

    with pytest.raises(ValidationError, match="embedding_model"):
        GraphRelationship(
            source_id="src/a.py",
            target_id="src/b.py",
            rel_type="DEPENDS_ON",
            properties={"embedding_model": "spoofed"},
        )

    with pytest.raises(ValidationError, match="embedding_model"):
        ReconciliationInstruction(
            action=ReconciliationAction.ADD,
            target_type="NODE",
            node_data={
                "id": "src/a.py",
                "name": "a.py",
                "labels": ["CodeEntity"],
                "properties": {"embedding_model": "spoofed"},
            },
            reasoning="Attempt to spoof model metadata",
        )
