import pytest
from pydantic import ValidationError

from cortex.config import CortexConfig, DEFAULT_EMBEDDING_DIMENSION, DEFAULT_EMBEDDING_MODEL


def test_default_config():
    config = CortexConfig(
        postgres_url="postgresql://cortex:secret@localhost:5432/cortex_memory",
        neo4j_uri="bolt://localhost:7687",
        neo4j_user="neo4j",
        neo4j_password="password",
    )
    assert config.postgres_url == "postgresql://cortex:secret@localhost:5432/cortex_memory"
    assert config.neo4j_uri == "bolt://localhost:7687"
    assert config.working_memory_token_cap == 4000
    assert config.context_budget_ceiling == 2500
    assert config.embedding_model == DEFAULT_EMBEDDING_MODEL == "BAAI/bge-small-en-v1.5"
    assert config.embedding_dimension == DEFAULT_EMBEDDING_DIMENSION == 384


def test_config_derives_dimension_for_supported_model_override():
    config = CortexConfig(embedding_model="BAAI/bge-base-en-v1.5")
    assert config.embedding_model == "BAAI/bge-base-en-v1.5"
    assert config.embedding_dimension == 768


def test_config_rejects_mismatched_explicit_embedding_dimension():
    with pytest.raises(ValidationError, match="384.*1536"):
        CortexConfig(
            embedding_model="BAAI/bge-small-en-v1.5",
            embedding_dimension=1536,
        )


def test_config_rejects_mismatched_env_override(monkeypatch):
    monkeypatch.setenv("CORTEX_EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
    monkeypatch.setenv("CORTEX_EMBEDDING_DIMENSION", "384")
    with pytest.raises(ValidationError, match="768.*384"):
        CortexConfig()


def test_config_derives_dimension_from_env_model_only(monkeypatch):
    monkeypatch.setenv("CORTEX_EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
    monkeypatch.delenv("CORTEX_EMBEDDING_DIMENSION", raising=False)
    config = CortexConfig()
    assert config.embedding_model == "BAAI/bge-base-en-v1.5"
    assert config.embedding_dimension == 768


def test_config_handles_custom_embedding_model():
    with pytest.raises(ValidationError, match="Unknown embedding model"):
        CortexConfig(embedding_model="custom/my-embedder")

    config = CortexConfig(embedding_model="custom/my-embedder", embedding_dimension=512)
    assert config.embedding_model == "custom/my-embedder"
    assert config.embedding_dimension == 512


def test_config_strips_embedding_model_and_rejects_blank():
    config = CortexConfig(embedding_model="  BAAI/bge-small-en-v1.5  ")
    assert config.embedding_model == "BAAI/bge-small-en-v1.5"
    assert config.embedding_dimension == 384

    with pytest.raises(ValidationError, match="non-empty"):
        CortexConfig(embedding_model="   ")


def test_config_accepts_matching_explicit_embedding_dimension():
    config = CortexConfig(
        embedding_model="baai/bge-small-en-v1.5",
        embedding_dimension=384,
    )
    assert config.embedding_model == "baai/bge-small-en-v1.5"
    assert config.embedding_dimension == 384


def test_config_rejects_invalid_embedding_dimension_values():
    with pytest.raises(ValidationError):
        CortexConfig(embedding_dimension=0)

    with pytest.raises(ValidationError):
        CortexConfig(embedding_dimension=-8)

    with pytest.raises(ValidationError):
        CortexConfig(embedding_dimension=True)  # type: ignore[arg-type]

