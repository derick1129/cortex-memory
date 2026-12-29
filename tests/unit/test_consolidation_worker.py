import asyncio
import logging
import math
from typing import Any, Callable, List, Optional
from unittest.mock import patch

import pytest

from cortex.engine.consolidation_worker import (
    DEFAULT_BATCH_LIMIT,
    DEFAULT_FALLBACK_INTERVAL_SECONDS,
    DEFAULT_RECONNECT_INITIAL_DELAY_SECONDS,
    DEFAULT_RECONNECT_MAX_DELAY_SECONDS,
    EPISODE_CHANNEL,
    ConsolidationWorker,
)


class FakeAsyncpgConnection:
    def __init__(self) -> None:
        self.listeners: dict[str, list[Callable[..., Any]]] = {}
        self.termination_listeners: list[Callable[..., Any]] = []
        self.closed = False
        self.removed_listeners: list[tuple[str, Callable[..., Any]]] = []
        self.removed_termination_listeners: list[Callable[..., Any]] = []
        self.close_calls = 0

    def is_closed(self) -> bool:
        return self.closed

    async def add_listener(self, channel: str, callback: Callable[..., Any]) -> None:
        self.listeners.setdefault(channel, []).append(callback)

    async def remove_listener(self, channel: str, callback: Callable[..., Any]) -> None:
        self.removed_listeners.append((channel, callback))
        callbacks = self.listeners.get(channel, [])
        if callback in callbacks:
            callbacks.remove(callback)

    def add_termination_listener(self, callback: Callable[..., Any]) -> None:
        self.termination_listeners.append(callback)

    def remove_termination_listener(self, callback: Callable[..., Any]) -> None:
        self.removed_termination_listeners.append(callback)
        if callback in self.termination_listeners:
            self.termination_listeners.remove(callback)

    async def close(self) -> None:
        self.closed = True
        self.close_calls += 1

    def emit_notify(self, channel: str = EPISODE_CHANNEL, payload: str = "evt-1") -> None:
        for cb in list(self.listeners.get(channel, [])):
            cb(self, 1234, channel, payload)

    def trigger_termination(self) -> None:
        self.closed = True
        for cb in list(self.termination_listeners):
            cb(self)


async def _wait_until(predicate: Callable[[], bool], timeout: float = 1.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() >= deadline:
            raise AssertionError("Timed out waiting for condition")
        await asyncio.sleep(0.005)


async def _cancel_task(task: asyncio.Task[None]) -> None:
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_notification_drains_multiple_batches():
    conn = FakeAsyncpgConnection()
    pending = 0
    batch_sizes: List[int] = []
    calls = 0

    async def fake_connect(_url: str) -> FakeAsyncpgConnection:
        return conn

    async def fake_cycle(limit: int = 25) -> int:
        nonlocal pending, calls
        calls += 1
        taken = min(pending, limit)
        pending -= taken
        if taken:
            batch_sizes.append(taken)
        return taken

    worker = ConsolidationWorker(
        "postgresql://fake/db",
        fake_cycle,
        connect=fake_connect,
    )
    task = asyncio.create_task(worker.serve())
    try:
        # Startup catch-up runs once with zero pending events.
        await _wait_until(lambda: calls == 1 and EPISODE_CHANNEL in conn.listeners)

        pending = 51
        conn.emit_notify(EPISODE_CHANNEL, "evt-51")

        await _wait_until(lambda: pending == 0 and batch_sizes == [25, 25, 1])
        assert batch_sizes == [25, 25, 1]
    finally:
        await _cancel_task(task)


@pytest.mark.asyncio
async def test_notifications_coalesce_and_signal_during_drain_triggers_follow_up():
    conn = FakeAsyncpgConnection()
    entered_first_drain = asyncio.Event()
    release_first_drain = asyncio.Event()
    calls = 0

    async def fake_connect(_url: str) -> FakeAsyncpgConnection:
        return conn

    async def fake_cycle(limit: int = 25) -> int:
        nonlocal calls
        calls += 1
        if calls == 1:
            entered_first_drain.set()
            await release_first_drain.wait()
        return 0

    worker = ConsolidationWorker(
        "postgresql://fake/db",
        fake_cycle,
        connect=fake_connect,
    )
    task = asyncio.create_task(worker.serve())
    try:
        await asyncio.wait_for(entered_first_drain.wait(), timeout=1.0)
        # Emit a burst of notifications while the first cycle is running.
        for i in range(5):
            conn.emit_notify(EPISODE_CHANNEL, f"evt-{i}")
        release_first_drain.set()

        await _wait_until(lambda: calls == 2)
        await asyncio.sleep(0.02)
        # Coalesced into a single follow-up drain rather than 5 extra cycles.
        assert calls == 2
    finally:
        await _cancel_task(task)


@pytest.mark.asyncio
async def test_startup_catch_up_drains_before_any_notification():
    conn = FakeAsyncpgConnection()
    pending = 3
    drained: List[int] = []

    async def fake_connect(_url: str) -> FakeAsyncpgConnection:
        return conn

    async def fake_cycle(limit: int = 25) -> int:
        nonlocal pending
        taken = min(pending, limit)
        pending -= taken
        drained.append(taken)
        return taken

    worker = ConsolidationWorker(
        "postgresql://fake/db",
        fake_cycle,
        connect=fake_connect,
    )
    task = asyncio.create_task(worker.serve())
    try:
        await _wait_until(lambda: pending == 0 and drained == [3])
        assert EPISODE_CHANNEL in conn.listeners
    finally:
        await _cancel_task(task)


@pytest.mark.asyncio
async def test_worker_catches_up_after_disconnect():
    conns: List[FakeAsyncpgConnection] = []
    sleeps: List[float] = []
    pending = 0
    drained: List[int] = []
    calls = 0

    async def fake_connect(_url: str) -> FakeAsyncpgConnection:
        conn = FakeAsyncpgConnection()
        conns.append(conn)
        return conn

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    async def fake_cycle(limit: int = 25) -> int:
        nonlocal pending, calls
        calls += 1
        taken = min(pending, limit)
        pending -= taken
        if taken:
            drained.append(taken)
        return taken

    worker = ConsolidationWorker(
        "postgresql://fake/db",
        fake_cycle,
        connect=fake_connect,
        sleep=fake_sleep,
    )
    task = asyncio.create_task(worker.serve())
    try:
        await _wait_until(lambda: len(conns) == 1 and calls == 1)

        # Insert work while disconnected without emitting any notification.
        pending = 4
        conns[0].trigger_termination()

        await _wait_until(lambda: len(conns) == 2 and pending == 0)
        assert drained == [4]
        assert sleeps == [1.0]
        assert conns[0].close_calls == 1
        assert len(conns[0].removed_listeners) == 1
        assert len(conns[0].removed_termination_listeners) == 1
    finally:
        await _cancel_task(task)


@pytest.mark.asyncio
async def test_reconnect_uses_exponential_backoff_capped_at_30_seconds():
    attempts = 0
    sleeps: List[float] = []
    conns: List[FakeAsyncpgConnection] = []

    async def fake_connect(_url: str) -> FakeAsyncpgConnection:
        nonlocal attempts
        attempts += 1
        if attempts <= 7 or attempts == 9:
            raise ConnectionError("db restarting")
        conn = FakeAsyncpgConnection()
        conns.append(conn)
        return conn

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    async def fake_cycle(limit: int = 25) -> int:
        return 0

    worker = ConsolidationWorker(
        "postgresql://fake/db",
        fake_cycle,
        connect=fake_connect,
        sleep=fake_sleep,
    )
    task = asyncio.create_task(worker.serve())
    try:
        await _wait_until(lambda: len(conns) == 1)
        assert sleeps == [1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0]

        # Once connected, backoff resets back to 1.0s on the next disconnect.
        conns[0].trigger_termination()
        await _wait_until(lambda: len(conns) == 2)
        assert sleeps == [1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0, 1.0, 2.0]
    finally:
        await _cancel_task(task)


@pytest.mark.asyncio
async def test_silent_listener_wakes_on_30_second_fallback():
    conn = FakeAsyncpgConnection()
    pending = 0
    calls = 0
    timeouts_seen: List[Optional[float]] = []
    triggered_fallback = False
    real_wait_for = asyncio.wait_for

    async def fake_connect(_url: str) -> FakeAsyncpgConnection:
        return conn

    async def fake_cycle(limit: int = 25) -> int:
        nonlocal pending, calls
        calls += 1
        taken = min(pending, limit)
        pending -= taken
        return taken

    async def spy_wait_for(aw: Any, timeout: Optional[float] = None) -> Any:
        nonlocal pending, triggered_fallback
        timeouts_seen.append(timeout)
        if calls >= 1 and not triggered_fallback:
            triggered_fallback = True
            # No notification arrives; work appears while silent and fallback wakes the worker.
            pending = 2
            if asyncio.iscoroutine(aw):
                aw.close()
            raise TimeoutError
        return await real_wait_for(aw, timeout=timeout)

    worker = ConsolidationWorker(
        "postgresql://fake/db",
        fake_cycle,
        connect=fake_connect,
    )
    assert worker.batch_limit == DEFAULT_BATCH_LIMIT == 25
    assert worker.fallback_interval_seconds == DEFAULT_FALLBACK_INTERVAL_SECONDS == 30.0
    assert worker.reconnect_initial_delay_seconds == DEFAULT_RECONNECT_INITIAL_DELAY_SECONDS == 1.0
    assert worker.reconnect_max_delay_seconds == DEFAULT_RECONNECT_MAX_DELAY_SECONDS == 30.0

    with patch("cortex.engine.consolidation_worker.asyncio.wait_for", side_effect=spy_wait_for):
        task = asyncio.create_task(worker.serve())
        try:
            await _wait_until(lambda: triggered_fallback and calls >= 2 and pending == 0)
            assert all(t == 30.0 for t in timeouts_seen)
            assert len(timeouts_seen) >= 2
        finally:
            await _cancel_task(task)


@pytest.mark.asyncio
async def test_cancellation_closes_listener_and_connection():
    conn = FakeAsyncpgConnection()
    ready = asyncio.Event()

    async def fake_connect(_url: str) -> FakeAsyncpgConnection:
        return conn

    async def fake_cycle(limit: int = 25) -> int:
        ready.set()
        return 0

    worker = ConsolidationWorker(
        "postgresql://fake/db",
        fake_cycle,
        connect=fake_connect,
    )
    task = asyncio.create_task(worker.serve())
    await asyncio.wait_for(ready.wait(), timeout=1.0)
    await _wait_until(lambda: EPISODE_CHANNEL in conn.listeners)

    await _cancel_task(task)

    assert conn.closed is True
    assert conn.close_calls == 1
    assert len(conn.removed_listeners) == 1
    assert conn.removed_listeners[0][0] == EPISODE_CHANNEL
    assert conn.listeners[EPISODE_CHANNEL] == []
    assert conn.termination_listeners == []
    assert len(conn.removed_termination_listeners) == 1


@pytest.mark.asyncio
async def test_batch_failure_logs_payload_free_error_and_yields(caplog: pytest.LogCaptureFixture):
    conn = FakeAsyncpgConnection()
    calls = 0
    connect_calls = 0
    secret = "SECRET_SOURCE_CODE_AND_TOKEN"

    async def fake_connect(_url: str) -> FakeAsyncpgConnection:
        nonlocal connect_calls
        connect_calls += 1
        return conn

    async def fake_cycle(limit: int = 25) -> int:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError(secret)
        return 0

    worker = ConsolidationWorker(
        "postgresql://fake/db",
        fake_cycle,
        connect=fake_connect,
    )
    with caplog.at_level(logging.ERROR, logger="cortex.engine.consolidation_worker"):
        task = asyncio.create_task(worker.serve())
        try:
            await _wait_until(lambda: calls == 1)
            await asyncio.sleep(0.02)
            # Worker yields instead of tight-looping or disconnecting.
            assert calls == 1
            assert connect_calls == 1
            assert conn.closed is False

            # Next notification wakes worker and succeeds.
            conn.emit_notify(EPISODE_CHANNEL, "evt-retry")
            await _wait_until(lambda: calls == 2)
        finally:
            await _cancel_task(task)

    assert "RuntimeError" in caplog.text
    assert secret not in caplog.text


@pytest.mark.parametrize(
    "kwargs",
    [
        {"batch_limit": 0},
        {"batch_limit": 51},
        {"batch_limit": True},
        {"channel": ""},
        {"channel": "   "},
        {"fallback_interval_seconds": 0},
        {"fallback_interval_seconds": -5},
        {"fallback_interval_seconds": math.nan},
        {"reconnect_initial_delay_seconds": 0},
        {"reconnect_max_delay_seconds": 0.5},
    ],
)
def test_validation_rejects_invalid_worker_parameters(kwargs: dict[str, Any]):
    async def fake_cycle(limit: int = 25) -> int:
        return 0

    with pytest.raises(ValueError):
        ConsolidationWorker("postgresql://fake/db", fake_cycle, **kwargs)


@pytest.mark.asyncio
async def test_worker_never_writes_to_stdout(capsys: pytest.CaptureFixture[str]):
    conn = FakeAsyncpgConnection()
    calls = 0

    async def fake_connect(_url: str) -> FakeAsyncpgConnection:
        return conn

    async def fake_cycle(limit: int = 25) -> int:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("boom")
        return 0

    worker = ConsolidationWorker(
        "postgresql://fake/db",
        fake_cycle,
        connect=fake_connect,
    )
    task = asyncio.create_task(worker.serve())
    try:
        await _wait_until(lambda: calls == 1)
        conn.emit_notify(EPISODE_CHANNEL, "evt-2")
        await _wait_until(lambda: calls == 2)
    finally:
        await _cancel_task(task)

    captured = capsys.readouterr()
    assert captured.out == ""
