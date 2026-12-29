import asyncio
import logging
import threading
import time
from collections.abc import Iterable

import pytest

from cortex.config import CortexConfig, DEFAULT_EMBEDDING_DIMENSION, DEFAULT_EMBEDDING_MODEL
from cortex.engine.embeddings import (
    EmbeddingDimensionError,
    EmbeddingError,
    FastEmbedder,
    build_embedder,
    prepare_embedder,
)


class _DeterministicFakeModel:
    """Deterministic embedding fake yielding ordered vectors from a generator."""

    def __init__(
        self,
        vectors_by_text: dict[str, list[float]] | None = None,
        *,
        embedding_size: int | None = None,
        embed_delay: float = 0.0,
    ) -> None:
        self._vectors_by_text = vectors_by_text or {}
        if embedding_size is not None:
            self.embedding_size = embedding_size
        self._embed_delay = embed_delay
        self.calls: list[tuple[list[str], int]] = []
        self._lock = threading.Lock()

    def embed(self, documents: Iterable[str]):
        batch = list(documents)
        thread_id = threading.get_ident()
        with self._lock:
            self.calls.append((batch, thread_id))
        if self._embed_delay > 0:
            time.sleep(self._embed_delay)
        for idx, text in enumerate(batch):
            if text in self._vectors_by_text:
                yield list(self._vectors_by_text[text])
            else:
                base = float(len(text))
                dim = getattr(self, "embedding_size", 384)
                yield [base + idx * 0.01 + j * 0.001 for j in range(dim)]


def test_embedder_defaults_and_lazy_initialization():
    factory_calls: list[str] = []

    def factory(model_name: str):
        factory_calls.append(model_name)
        return _DeterministicFakeModel(embedding_size=384)

    embedder = FastEmbedder(model_factory=factory)

    assert embedder.model_name == DEFAULT_EMBEDDING_MODEL == "BAAI/bge-small-en-v1.5"
    assert embedder.dimension == DEFAULT_EMBEDDING_DIMENSION == 384
    assert embedder.is_loaded is False
    assert factory_calls == []


@pytest.mark.asyncio
async def test_embedder_returns_aligned_vectors():
    vec_alpha = [float(i) for i in range(384)]
    vec_beta = [float(384 - i) for i in range(384)]
    fake = _DeterministicFakeModel(
        {"alpha": vec_alpha, "beta": vec_beta},
        embedding_size=384,
    )
    factory_calls: list[str] = []

    def factory(model_name: str):
        factory_calls.append(model_name)
        return fake

    embedder = FastEmbedder(model_factory=factory)
    assert embedder.model_name == "BAAI/bge-small-en-v1.5"
    assert embedder.dimension == 384

    result = await embedder.embed(["alpha", "beta"])

    assert factory_calls == ["BAAI/bge-small-en-v1.5"]
    assert embedder.is_loaded is True
    assert len(result) == 2
    assert len(result[0]) == 384
    assert len(result[1]) == 384
    assert result[0] == vec_alpha
    assert result[1] == vec_beta
    assert all(isinstance(v, float) for row in result for v in row)


@pytest.mark.asyncio
async def test_embedder_empty_input_does_not_load_model():
    factory_calls: list[str] = []

    def factory(model_name: str):
        factory_calls.append(model_name)
        return _DeterministicFakeModel(embedding_size=384)

    embedder = FastEmbedder(model_factory=factory)

    assert await embedder.embed([]) == []
    assert factory_calls == []
    assert embedder.is_loaded is False


@pytest.mark.asyncio
async def test_embedder_offloads_load_and_inference_from_event_loop():
    event_loop_thread = threading.get_ident()
    load_threads: list[int] = []
    fake = _DeterministicFakeModel(
        {"a": [1.0, 2.0, 3.0, 4.0]},
        embedding_size=4,
        embed_delay=0.05,
    )

    def factory(model_name: str):
        load_threads.append(threading.get_ident())
        time.sleep(0.05)
        return fake

    embedder = FastEmbedder(model_name="test/fake-4d", dimension=4, model_factory=factory)

    ticks = 0
    stop = asyncio.Event()

    async def ticker():
        nonlocal ticks
        while not stop.is_set():
            ticks += 1
            await asyncio.sleep(0.01)

    ticker_task = asyncio.create_task(ticker())
    try:
        vectors = await embedder.embed(["a"])
    finally:
        stop.set()
        await ticker_task

    assert vectors == [[1.0, 2.0, 3.0, 4.0]]
    assert len(load_threads) == 1
    assert load_threads[0] != event_loop_thread
    assert len(fake.calls) == 1
    assert fake.calls[0][1] != event_loop_thread
    assert ticks > 0


@pytest.mark.asyncio
async def test_embedder_concurrent_first_use_loads_once():
    load_count = 0
    count_lock = threading.Lock()
    load_started = threading.Event()
    release_load = threading.Event()

    fake = _DeterministicFakeModel(
        {
            "one": [1.0, 0.0, 0.0, 0.0],
            "two": [0.0, 1.0, 0.0, 0.0],
            "three": [0.0, 0.0, 1.0, 0.0],
        },
        embedding_size=4,
    )

    def factory(model_name: str):
        nonlocal load_count
        with count_lock:
            load_count += 1
        load_started.set()
        release_load.wait(timeout=2.0)
        return fake

    embedder = FastEmbedder(model_name="test/fake-4d", dimension=4, model_factory=factory)

    tasks = [
        asyncio.create_task(embedder.embed(["one", "two"])),
        asyncio.create_task(embedder.embed(["two", "three"])),
        asyncio.create_task(embedder.embed(["three", "one"])),
    ]

    assert await asyncio.to_thread(load_started.wait, 2.0)
    await asyncio.sleep(0.02)
    release_load.set()

    results = await asyncio.gather(*tasks)

    assert load_count == 1
    assert embedder.is_loaded is True
    assert results == [
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
        [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        [[0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
    ]


@pytest.mark.asyncio
async def test_embedder_retries_after_transient_load_failure():
    attempts = 0
    fake = _DeterministicFakeModel({"ok": [1.0, 2.0, 3.0, 4.0]}, embedding_size=4)

    def flaky_factory(model_name: str):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("temporary load error")
        return fake

    embedder = FastEmbedder(model_name="test/fake-4d", dimension=4, model_factory=flaky_factory)

    with pytest.raises(RuntimeError, match="temporary load error"):
        await embedder.embed(["ok"])
    assert embedder.is_loaded is False

    assert await embedder.embed(["ok"]) == [[1.0, 2.0, 3.0, 4.0]]
    assert attempts == 2
    assert embedder.is_loaded is True


def test_embedder_rejects_mismatched_explicit_dimension_override():
    with pytest.raises(EmbeddingDimensionError, match="384.*1536"):
        FastEmbedder(model_name="BAAI/bge-small-en-v1.5", dimension=1536)


def test_embedder_derives_dimension_for_other_supported_models():
    embedder = FastEmbedder(
        model_name="BAAI/bge-base-en-v1.5",
        model_factory=lambda _: _DeterministicFakeModel(embedding_size=768),
    )
    assert embedder.dimension == 768
    assert embedder.is_loaded is False


def test_embedder_requires_dimension_for_unknown_model():
    with pytest.raises(ValueError, match="Unknown embedding model"):
        FastEmbedder(model_name="custom/unknown-model")


@pytest.mark.asyncio
async def test_embedder_rejects_loaded_model_dimension_mismatch():
    embedder = FastEmbedder(
        model_name="BAAI/bge-small-en-v1.5",
        model_factory=lambda _: _DeterministicFakeModel(embedding_size=512),
    )

    with pytest.raises(EmbeddingDimensionError, match="384.*512"):
        await embedder.embed(["hello"])
    assert embedder.is_loaded is False


@pytest.mark.asyncio
async def test_embedder_rejects_output_vector_dimension_mismatch():
    fake = _DeterministicFakeModel({"bad": [0.1, 0.2, 0.3]})
    embedder = FastEmbedder(
        model_name="BAAI/bge-small-en-v1.5",
        model_factory=lambda _: fake,
    )

    with pytest.raises(EmbeddingDimensionError, match="expected 384, got 3"):
        await embedder.embed(["bad"])


@pytest.mark.asyncio
async def test_embedder_rejects_output_count_mismatch():
    class _ShortBatchModel:
        embedding_size = 4

        def embed(self, documents: Iterable[str]):
            return [[1.0, 2.0, 3.0, 4.0]]

    embedder = FastEmbedder(
        model_name="test/fake-4d",
        dimension=4,
        model_factory=lambda _: _ShortBatchModel(),
    )

    with pytest.raises(EmbeddingError, match="expected 2 vectors, got 1"):
        await embedder.embed(["a", "b"])


@pytest.mark.asyncio
async def test_embedder_normalizes_tolist_and_numpy_scalar_vectors():
    import numpy as np

    class _NumpyModel:
        embedding_size = 4

        def embed(self, documents: Iterable[str]):
            docs = list(documents)
            yield np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
            if len(docs) > 1:
                yield [np.float32(5.0), np.int64(6), 7, 8.5]

    embedder = FastEmbedder(
        model_name="test/fake-4d",
        dimension=4,
        model_factory=lambda _: _NumpyModel(),
    )

    vectors = await embedder.embed(["first", "second"])
    assert vectors == [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.5]]
    assert all(type(v) is float for row in vectors for v in row)


@pytest.mark.asyncio
async def test_embedder_rejects_non_finite_and_invalid_inputs():
    nan_model = _DeterministicFakeModel({"nan": [1.0, float("nan"), 3.0, 4.0]}, embedding_size=4)
    embedder = FastEmbedder(
        model_name="test/fake-4d",
        dimension=4,
        model_factory=lambda _: nan_model,
    )

    with pytest.raises(EmbeddingError, match="non-finite"):
        await embedder.embed(["nan"])

    with pytest.raises(TypeError, match="not a single str"):
        await embedder.embed("oops")

    with pytest.raises(TypeError, match="must be a str"):
        await embedder.embed(["ok", 123])  # type: ignore[list-item]


@pytest.mark.asyncio
async def test_build_embedder_uses_config():
    config = CortexConfig()
    fake = _DeterministicFakeModel(embedding_size=384)
    embedder = build_embedder(config, model_factory=lambda _: fake)

    assert embedder.model_name == "BAAI/bge-small-en-v1.5"
    assert embedder.dimension == 384
    assert embedder.is_loaded is False

    vectors = await embedder.embed(["first", "second"])
    assert len(vectors) == 2
    assert len(vectors[0]) == 384
    assert len(vectors[1]) == 384
    assert vectors[0] != vectors[1]


def test_build_embedder_rejects_invalid_override_from_mutated_config():
    config = CortexConfig().model_copy(update={"embedding_dimension": 1536})
    with pytest.raises(EmbeddingDimensionError, match="384.*1536"):
        build_embedder(config)


@pytest.mark.asyncio
async def test_embedder_prepare_is_idempotent_offloaded_and_skips_embed():
    event_loop_thread = threading.get_ident()
    load_threads: list[int] = []
    fake = _DeterministicFakeModel({"a": [1.0, 2.0, 3.0, 4.0]}, embedding_size=4)

    def factory(model_name: str):
        load_threads.append(threading.get_ident())
        return fake

    embedder = FastEmbedder(model_name="test/fake-4d", dimension=4, model_factory=factory)

    assert embedder.is_loaded is False
    await embedder.prepare()
    assert embedder.is_loaded is True
    assert len(load_threads) == 1
    assert load_threads[0] != event_loop_thread
    assert fake.calls == []

    # Repeated and concurrent prepare() calls remain idempotent no-ops.
    await asyncio.gather(embedder.prepare(), embedder.prepare(), embedder.prepare())
    assert len(load_threads) == 1
    assert fake.calls == []

    # Subsequent embed() reuses the prepared model without reloading.
    vectors = await embedder.embed(["a"])
    assert vectors == [[1.0, 2.0, 3.0, 4.0]]
    assert len(load_threads) == 1


@pytest.mark.asyncio
async def test_embedder_prepare_retries_bounded_with_backoff_and_no_payload_leak(caplog):
    attempts = 0
    delays: list[float] = []
    secret = "TOP_SECRET_FACTORY_PAYLOAD"
    fake = _DeterministicFakeModel(embedding_size=4)

    async def fake_sleep(seconds: float) -> None:
        delays.append(seconds)

    def flaky_factory(model_name: str):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RuntimeError(f"download failed: {secret}")
        return fake

    embedder = FastEmbedder(
        model_name="test/fake-4d",
        dimension=4,
        model_factory=flaky_factory,
        prepare_max_attempts=3,
        prepare_retry_initial_delay_seconds=0.25,
        prepare_retry_max_delay_seconds=0.4,
        sleep=fake_sleep,
    )

    with caplog.at_level(logging.WARNING, logger="cortex.engine.embeddings"):
        await embedder.prepare()

    assert attempts == 3
    assert delays == [0.25, 0.4]
    assert embedder.is_loaded is True
    assert secret not in caplog.text
    assert "RuntimeError" in caplog.text

    # Exhausted retries raise payload-free EmbeddingError without leaking factory message.
    caplog.clear()
    fail_delays: list[float] = []
    fail_attempts = 0

    async def fail_sleep(seconds: float) -> None:
        fail_delays.append(seconds)

    def always_fail(model_name: str):
        nonlocal fail_attempts
        fail_attempts += 1
        raise RuntimeError(f"boom {secret}")

    failing = FastEmbedder(
        model_name="test/fake-4d",
        dimension=4,
        model_factory=always_fail,
        prepare_max_attempts=3,
        prepare_retry_initial_delay_seconds=0.1,
        prepare_retry_max_delay_seconds=1.0,
        sleep=fail_sleep,
    )

    with caplog.at_level(logging.WARNING, logger="cortex.engine.embeddings"):
        with pytest.raises(EmbeddingError) as exc_info:
            await failing.prepare()

    assert fail_attempts == 3
    assert fail_delays == [0.1, 0.2]
    assert failing.is_loaded is False
    assert secret not in str(exc_info.value)
    assert exc_info.value.__context__ is None or exc_info.value.__suppress_context__ is True
    assert secret not in caplog.text
    assert "RuntimeError" in str(exc_info.value)


@pytest.mark.asyncio
async def test_embedder_prepare_does_not_retry_dimension_mismatch_or_cancel():
    dim_attempts = 0
    delays: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        delays.append(seconds)

    def wrong_dim_factory(model_name: str):
        nonlocal dim_attempts
        dim_attempts += 1
        return _DeterministicFakeModel(embedding_size=512)

    embedder = FastEmbedder(
        model_name="BAAI/bge-small-en-v1.5",
        model_factory=wrong_dim_factory,
        prepare_max_attempts=3,
        sleep=fake_sleep,
    )
    with pytest.raises(EmbeddingDimensionError, match="384.*512"):
        await embedder.prepare()
    assert dim_attempts == 1
    assert delays == []
    assert embedder.is_loaded is False

    # Cancellation during retry sleep propagates immediately.
    cancel_attempts = 0
    sleeping = asyncio.Event()

    async def cancellable_sleep(seconds: float) -> None:
        sleeping.set()
        await asyncio.Event().wait()

    def failing_factory(model_name: str):
        nonlocal cancel_attempts
        cancel_attempts += 1
        raise RuntimeError("transient")

    cancellable = FastEmbedder(
        model_name="test/fake-4d",
        dimension=4,
        model_factory=failing_factory,
        prepare_max_attempts=5,
        prepare_retry_initial_delay_seconds=1.0,
        prepare_retry_max_delay_seconds=5.0,
        sleep=cancellable_sleep,
    )
    task = asyncio.create_task(cancellable.prepare())
    await asyncio.wait_for(sleeping.wait(), timeout=2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancel_attempts == 1


@pytest.mark.asyncio
async def test_embedder_prepare_concurrent_first_use_loads_once():
    load_count = 0
    count_lock = threading.Lock()
    load_started = threading.Event()
    release_load = threading.Event()
    fake = _DeterministicFakeModel({"x": [1.0, 0.0, 0.0, 0.0]}, embedding_size=4)

    def factory(model_name: str):
        nonlocal load_count
        with count_lock:
            load_count += 1
        load_started.set()
        release_load.wait(timeout=2.0)
        return fake

    embedder = FastEmbedder(model_name="test/fake-4d", dimension=4, model_factory=factory)

    prep_task = asyncio.create_task(embedder.prepare())
    assert await asyncio.to_thread(load_started.wait, 2.0)
    embed_task = asyncio.create_task(embedder.embed(["x"]))
    await asyncio.sleep(0.02)
    release_load.set()

    await prep_task
    vectors = await embed_task
    assert load_count == 1
    assert vectors == [[1.0, 0.0, 0.0, 0.0]]


def test_embedder_validates_prepare_retry_options():
    with pytest.raises(ValueError, match="prepare_max_attempts"):
        FastEmbedder(model_name="test/fake-4d", dimension=4, prepare_max_attempts=0)
    with pytest.raises(ValueError, match="prepare_max_attempts"):
        FastEmbedder(model_name="test/fake-4d", dimension=4, prepare_max_attempts=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="prepare_retry_initial_delay_seconds"):
        FastEmbedder(
            model_name="test/fake-4d",
            dimension=4,
            prepare_retry_initial_delay_seconds=-0.1,
        )
    with pytest.raises(ValueError, match="prepare_retry_max_delay_seconds"):
        FastEmbedder(
            model_name="test/fake-4d",
            dimension=4,
            prepare_retry_initial_delay_seconds=2.0,
            prepare_retry_max_delay_seconds=1.0,
        )


@pytest.mark.asyncio
async def test_prepare_embedder_helper_handles_optional_hooks():
    await prepare_embedder(None)

    class _NoPrepare:
        model_name = "fake"
        dimension = 4

        async def embed(self, texts):
            return [[0.0] * 4 for _ in texts]

    await prepare_embedder(_NoPrepare())

    called: list[str] = []

    class _AsyncPrepare(_NoPrepare):
        async def prepare(self):
            called.append("async")

    class _SyncPrepare(_NoPrepare):
        def prepare(self):
            called.append("sync")

    await prepare_embedder(_AsyncPrepare())
    await prepare_embedder(_SyncPrepare())
    assert called == ["async", "sync"]
