from typing import Any, Literal, Optional

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_EMBEDDING_DIMENSION = 384
_KNOWN_DEFAULT_MODEL_DIMENSIONS: dict[str, int] = {
    DEFAULT_EMBEDDING_MODEL.lower(): DEFAULT_EMBEDDING_DIMENSION,
}


def resolve_known_embedding_dimension(model_name: str) -> Optional[int]:
    """Return the embedding dimension for a known FastEmbed model without loading weights."""
    normalized = model_name.strip().lower()
    if not normalized:
        return None
    if normalized in _KNOWN_DEFAULT_MODEL_DIMENSIONS:
        return _KNOWN_DEFAULT_MODEL_DIMENSIONS[normalized]

    from fastembed import TextEmbedding

    try:
        return int(TextEmbedding.get_embedding_size(model_name.strip()))
    except ValueError:
        return None


class CortexConfig(BaseSettings):
    postgres_url: str = Field(default="postgresql://cortex:cortex_secure_password@localhost:5432/cortex_memory")
    neo4j_uri: str = Field(default="bolt://localhost:7687")
    neo4j_user: str = Field(default="neo4j")
    neo4j_password: str = Field(default="cortex_secure_password")
    working_memory_token_cap: int = Field(default=4000)
    context_budget_ceiling: int = Field(default=2500)
    rrf_k: int = Field(default=60)
    weight_vector: float = Field(default=1.0)
    weight_graph: float = Field(default=1.2)
    weight_episodic: float = Field(default=0.8)
    llm_provider: Literal["disabled", "anthropic"] = Field(default="disabled")
    llm_api_key: Optional[SecretStr] = Field(default=None)
    llm_model: str = Field(default="")
    embedding_model: str = Field(default=DEFAULT_EMBEDDING_MODEL)
    embedding_dimension: int = Field(default=DEFAULT_EMBEDDING_DIMENSION, gt=0)

    @field_validator("embedding_dimension", mode="before")
    @classmethod
    def _reject_bool_embedding_dimension(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("CORTEX_EMBEDDING_DIMENSION must be a positive integer.")
        return value

    @model_validator(mode="after")
    def _validate_llm_configuration(self) -> "CortexConfig":
        if self.llm_provider != "disabled" and not self.llm_model.strip():
            raise ValueError(
                "CORTEX_LLM_MODEL must be explicitly set when CORTEX_LLM_PROVIDER is enabled."
            )
        return self

    @model_validator(mode="after")
    def _validate_embedding_configuration(self) -> "CortexConfig":
        model_name = self.embedding_model.strip()
        if not model_name:
            raise ValueError("CORTEX_EMBEDDING_MODEL must be a non-empty model name.")
        self.embedding_model = model_name

        explicit_dimension = "embedding_dimension" in self.model_fields_set
        known_dimension = resolve_known_embedding_dimension(model_name)

        if known_dimension is None:
            if not explicit_dimension:
                raise ValueError(
                    f"Unknown embedding model '{model_name}': "
                    "set CORTEX_EMBEDDING_DIMENSION explicitly or choose a supported FastEmbed model."
                )
            return self

        if explicit_dimension and self.embedding_dimension != known_dimension:
            raise ValueError(
                f"Embedding dimension mismatch for model '{model_name}': "
                f"model produces {known_dimension} dimensions, "
                f"but CORTEX_EMBEDDING_DIMENSION was explicitly set to {self.embedding_dimension}."
            )

        self.embedding_dimension = known_dimension
        return self

    model_config = SettingsConfigDict(
        env_prefix="CORTEX_",
        env_file=".env",
        extra="ignore",
    )
