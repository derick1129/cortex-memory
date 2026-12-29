"""Local FastEmbed adapter with lazy loading, async offload, and strict dimension checks."""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import numbers
import threading
from collections.abc import Iterable, Sequence
from typing import Any, Awaitable, Callable, Optional, Protocol

from cortex.config import (
    CortexConfig,
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_EMBEDDING_MODEL,
    resolve_known_embedding_dimension,
)

logger = logging.getLogger(__name__)

DEFAULT_PREPARE_MAX_ATTEMPTS = 3
DEFAULT_PREPARE_RETRY_INITIAL_DELAY_SECONDS = 0.5
DEFAULT_PREPARE_RETRY_MAX_DELAY_SECONDS = 4.0

SleepCallable = Callable[[float], Awaitable[None]]


class EmbeddingError(ValueError):
    """Raised when embedding generation or validation fails."""


class EmbeddingDimensionError(EmbeddingError):
    """Raised when an embedding dimension override or vector length does not match."""


class Embedder(Protocol):
    """Async embedding interface returning vectors ordered with their input texts."""

    @property
    def model_name(self) -> str:
        ...

    @property
    def dimension(self) -> int:
        ...

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        ...


def _validate_positive_dimension(dimension: Any, label: str = "dimension") -> int:
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
        raise ValueError(f"{label} must be a positive integer, got {dimension!r}.")
    return dimension


def _validate_non_negative_seconds(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{label} must be a finite non-negative number, got {value!r}.")
    return float(value)


def _normalize_vector(raw_vector: Any, index: int, model_name: str, expected_dimension: int) -> list[float]:
    if isinstance(raw_vector, (str, bytes, dict)):
        raise EmbeddingError(
            f"Embedding model '{model_name}' returned a non-vector value at index {index}: "
            f"{type(raw_vector).__name__}."
        )

    tolist = getattr(raw_vector, "tolist", None)
    values = tolist() if callable(tolist) else raw_vector
    if isinstance(values, (str, bytes, dict)) or not isinstance(values, Iterable):
        raise EmbeddingError(
            f"Embedding model '{model_name}' returned a non-iterable vector at index {index}: "
            f"{type(raw_vector).__name__}."
        )

    vector: list[float] = []
    for pos, component in enumerate(values):
        if isinstance(component, bool) or not isinstance(component, numbers.Real):
            raise EmbeddingError(
                f"Embedding model '{model_name}' returned a non-numeric value at "
                f"vector[{index}][{pos}]: {type(component).__name__}."
            )
        value = float(component)
        if not math.isfinite(value):
            raise EmbeddingError(
                f"Embedding model '{model_name}' returned a non-finite value at "
                f"vector[{index}][{pos}]: {component!r}."
            )
        vector.append(value)

    if len(vector) != expected_dimension:
        raise EmbeddingDimensionError(
            f"Embedding dimension mismatch for model '{model_name}' at index {index}: "
            f"expected {expected_dimension}, got {len(vector)}."
        )
    return vector


class FastEmbedder:
    """Lazy FastEmbed text embedder that offloads synchronous inference from the event loop."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        dimension: Optional[int] = None,
        *,
        model_factory: Optional[Callable[[str], Any]] = None,
        cache_dir: Optional[str] = None,
        threads: Optional[int] = None,
        prepare_max_attempts: int = DEFAULT_PREPARE_MAX_ATTEMPTS,
        prepare_retry_initial_delay_seconds: float = DEFAULT_PREPARE_RETRY_INITIAL_DELAY_SECONDS,
        prepare_retry_max_delay_seconds: float = DEFAULT_PREPARE_RETRY_MAX_DELAY_SECONDS,
        sleep: Optional[SleepCallable] = None,
    ) -> None:
        clean_model = model_name.strip()
        if not clean_model:
            raise ValueError("model_name must be a non-empty string.")

        validated_max_attempts = _validate_positive_dimension(
            prepare_max_attempts, "prepare_max_attempts"
        )
        validated_initial_delay = _validate_non_negative_seconds(
            prepare_retry_initial_delay_seconds, "prepare_retry_initial_delay_seconds"
        )
        validated_max_delay = _validate_non_negative_seconds(
            prepare_retry_max_delay_seconds, "prepare_retry_max_delay_seconds"
        )
        if validated_max_delay < validated_initial_delay:
            raise ValueError(
                "prepare_retry_max_delay_seconds must be >= prepare_retry_initial_delay_seconds."
            )

        known_dimension = resolve_known_embedding_dimension(clean_model)
        if dimension is not None:
            explicit_dimension = _validate_positive_dimension(dimension, "dimension")
            if known_dimension is not None and explicit_dimension != known_dimension:
                raise EmbeddingDimensionError(
                    f"Embedding dimension mismatch for model '{clean_model}': "
                    f"model produces {known_dimension} dimensions, "
                    f"but explicit override was {explicit_dimension}."
                )
            resolved_dimension = explicit_dimension
        elif known_dimension is not None:
            resolved_dimension = known_dimension
        else:
            raise ValueError(
                f"Unknown embedding model '{clean_model}': "
                "specify dimension explicitly or choose a supported FastEmbed model."
            )

        self._model_name = clean_model
        self._dimension = resolved_dimension
        self._model_factory = model_factory
        self._cache_dir = cache_dir
        self._threads = threads
        self._prepare_max_attempts = validated_max_attempts
        self._prepare_retry_initial_delay_seconds = validated_initial_delay
        self._prepare_retry_max_delay_seconds = validated_max_delay
        self._sleep = sleep
        self._model: Any = None
        self._thread_lock = threading.Lock()
        self._async_lock: Optional[asyncio.Lock] = None
        self._lock_loop: Optional[asyncio.AbstractEventLoop] = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _get_async_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._async_lock is None or self._lock_loop is not loop:
            self._async_lock = asyncio.Lock()
            self._lock_loop = loop
        return self._async_lock

    def _default_model_factory(self, model_name: str) -> Any:
        from fastembed import TextEmbedding

        kwargs: dict[str, Any] = {"model_name": model_name}
        if self._cache_dir is not None:
            kwargs["cache_dir"] = self._cache_dir
        if self._threads is not None:
            kwargs["threads"] = self._threads
        return TextEmbedding(**kwargs)

    def _validate_loaded_model(self, model: Any) -> None:
        model_dimension = getattr(model, "embedding_size", None)
        if model_dimension is None:
            return
        if isinstance(model_dimension, bool) or not isinstance(model_dimension, int) or model_dimension <= 0:
            raise EmbeddingDimensionError(
                f"Embedding model '{self._model_name}' reported invalid dimension {model_dimension!r}."
            )
        if model_dimension != self._dimension:
            raise EmbeddingDimensionError(
                f"Embedding dimension mismatch for model '{self._model_name}': "
                f"expected {self._dimension}, loaded model reports {model_dimension}."
            )

    def _get_or_load_model_sync(self) -> Any:
        if self._model is not None:
            return self._model
        with self._thread_lock:
            if self._model is not None:
                return self._model
            factory = self._model_factory or self._default_model_factory
            model = factory(self._model_name)
            self._validate_loaded_model(model)
            self._model = model
            return model

    async def _ensure_model_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        async with self._get_async_lock():
            if self._model is not None:
                return self._model
            return await asyncio.to_thread(self._get_or_load_model_sync)

    async def _pause(self, seconds: float) -> None:
        if self._sleep is not None:
            await self._sleep(seconds)
        elif seconds > 0:
            await asyncio.sleep(seconds)

    async def prepare(self) -> None:
        """Idempotently load the model off the event loop with bounded, payload-free retries."""
        if self._model is not None:
            return
        async with self._get_async_lock():
            if self._model is not None:
                return
            delay = self._prepare_retry_initial_delay_seconds
            for attempt in range(1, self._prepare_max_attempts + 1):
                try:
                    await asyncio.to_thread(self._get_or_load_model_sync)
                    return
                except asyncio.CancelledError:
                    raise
                except EmbeddingDimensionError:
                    raise
                except Exception as exc:
                    exc_type = type(exc).__name__
                    logger.warning(
                        "Embedding model preparation attempt %d/%d failed (%s)",
                        attempt,
                        self._prepare_max_attempts,
                        exc_type,
                    )
                    if attempt >= self._prepare_max_attempts:
                        raise EmbeddingError(
                            f"Embedding model '{self._model_name}' failed to prepare "
                            f"after {self._prepare_max_attempts} attempt(s) ({exc_type})."
                        ) from None
                    await self._pause(delay)
                    delay = min(delay * 2, self._prepare_retry_max_delay_seconds)

    def _embed_sync(self, model: Any, texts: list[str]) -> list[list[float]]:
        raw_output = model.embed(texts)
        if isinstance(raw_output, (str, bytes, dict)) or not isinstance(raw_output, Iterable):
            raise EmbeddingError(
                f"Embedding model '{self._model_name}' returned a non-iterable batch: "
                f"{type(raw_output).__name__}."
            )
        raw_vectors = list(raw_output)
        if len(raw_vectors) != len(texts):
            raise EmbeddingError(
                f"Embedding count mismatch for model '{self._model_name}': "
                f"expected {len(texts)} vectors, got {len(raw_vectors)}."
            )
        return [
            _normalize_vector(raw_vector, idx, self._model_name, self._dimension)
            for idx, raw_vector in enumerate(raw_vectors)
        ]

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if isinstance(texts, (str, bytes)):
            raise TypeError("texts must be a sequence of strings, not a single str or bytes.")
        items = list(texts)
        for idx, item in enumerate(items):
            if not isinstance(item, str):
                raise TypeError(f"texts[{idx}] must be a str, got {type(item).__name__}.")
        if not items:
            return []
        model = await self._ensure_model_loaded()
        return await asyncio.to_thread(self._embed_sync, model, items)


async def prepare_embedder(embedder: Optional[Embedder]) -> None:
    """Invoke an embedder's optional idempotent prepare() hook outside storage claims/locks."""
    if embedder is None:
        return
    prepare_fn = getattr(embedder, "prepare", None)
    if not callable(prepare_fn):
        return
    result = prepare_fn()
    if inspect.isawaitable(result):
        try:
            await asyncio.wait_for(result, timeout=120.0)
        except TimeoutError:
            raise EmbeddingError("Embedding model preparation timed out.") from None


def build_embedder(
    config: CortexConfig,
    *,
    model_factory: Optional[Callable[[str], Any]] = None,
    cache_dir: Optional[str] = None,
    threads: Optional[int] = None,
) -> FastEmbedder:
    """Build a lazy FastEmbedder configured from CortexConfig."""
    return FastEmbedder(
        model_name=config.embedding_model,
        dimension=config.embedding_dimension,
        model_factory=model_factory,
        cache_dir=cache_dir,
        threads=threads,
    )
