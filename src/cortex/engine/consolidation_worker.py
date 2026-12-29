"""Dedicated PostgreSQL LISTEN/NOTIFY worker for episode consolidation."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
from typing import Any, Awaitable, Callable, Optional

import asyncpg

logger = logging.getLogger(__name__)

EPISODE_CHANNEL = "new_episode_channel"
DEFAULT_BATCH_LIMIT = 25
MAX_BATCH_LIMIT = 50
DEFAULT_FALLBACK_INTERVAL_SECONDS = 30.0
DEFAULT_RECONNECT_INITIAL_DELAY_SECONDS = 1.0
DEFAULT_RECONNECT_MAX_DELAY_SECONDS = 30.0

CycleCallable = Callable[..., Awaitable[int]]
ConnectCallable = Callable[[str], Awaitable[Any]]
SleepCallable = Callable[[float], Awaitable[None]]


def _validate_batch_limit(limit: int) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int) or not (1 <= limit <= MAX_BATCH_LIMIT):
        raise ValueError(
            f"batch_limit must be an integer between 1 and {MAX_BATCH_LIMIT}, got {limit!r}"
        )
    return limit


def _validate_positive_seconds(name: str, value: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _is_connection_closed(conn: Any) -> bool:
    is_closed = getattr(conn, "is_closed", None)
    if callable(is_closed):
        try:
            return bool(is_closed())
        except Exception:
            return True
    return False


class ConsolidationWorker:
    """Listens on a dedicated PostgreSQL connection and drains consolidation batches."""

    def __init__(
        self,
        postgres_url: str,
        run_cycle: CycleCallable,
        *,
        channel: str = EPISODE_CHANNEL,
        batch_limit: int = DEFAULT_BATCH_LIMIT,
        fallback_interval_seconds: float = DEFAULT_FALLBACK_INTERVAL_SECONDS,
        reconnect_initial_delay_seconds: float = DEFAULT_RECONNECT_INITIAL_DELAY_SECONDS,
        reconnect_max_delay_seconds: float = DEFAULT_RECONNECT_MAX_DELAY_SECONDS,
        connect: Optional[ConnectCallable] = None,
        sleep: Optional[SleepCallable] = None,
    ) -> None:
        if not channel or not channel.strip():
            raise ValueError("channel must be a non-empty string")
        self.postgres_url = postgres_url
        self._run_cycle = run_cycle
        self.channel = channel
        self.batch_limit = _validate_batch_limit(batch_limit)
        self.fallback_interval_seconds = _validate_positive_seconds(
            "fallback_interval_seconds", fallback_interval_seconds
        )
        self.reconnect_initial_delay_seconds = _validate_positive_seconds(
            "reconnect_initial_delay_seconds", reconnect_initial_delay_seconds
        )
        self.reconnect_max_delay_seconds = _validate_positive_seconds(
            "reconnect_max_delay_seconds", reconnect_max_delay_seconds
        )
        if self.reconnect_max_delay_seconds < self.reconnect_initial_delay_seconds:
            raise ValueError(
                "reconnect_max_delay_seconds must be >= reconnect_initial_delay_seconds"
            )
        self._connect = connect
        self._sleep = sleep

    async def _open_connection(self) -> Any:
        if self._connect is not None:
            return await self._connect(self.postgres_url)
        return await asyncpg.connect(self.postgres_url)

    async def _pause(self, seconds: float) -> None:
        if self._sleep is not None:
            await self._sleep(seconds)
        else:
            await asyncio.sleep(seconds)

    async def _drain_pending(self) -> None:
        try:
            while True:
                count = await self._run_cycle(limit=self.batch_limit)
                if count < self.batch_limit:
                    break
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Keep logs strictly payload-free; yield until the next notification or fallback.
            logger.error("Consolidation cycle failed (%s)", type(exc).__name__)

    async def serve(self) -> None:
        """Listen for notifications and drain pending batches until cancelled."""
        backoff = self.reconnect_initial_delay_seconds

        while True:
            conn: Any = None
            terminated_event = asyncio.Event()
            wake_event = asyncio.Event()
            listener_registered = False
            termination_registered = False
            should_wait_reconnect = False

            def on_notify(_conn: Any, _pid: int, _channel: str, _payload: str) -> None:
                wake_event.set()

            def on_terminated(_conn: Any) -> None:
                terminated_event.set()
                wake_event.set()

            try:
                conn = await self._open_connection()
                if callable(getattr(conn, "add_termination_listener", None)):
                    conn.add_termination_listener(on_terminated)
                    termination_registered = True
                await conn.add_listener(self.channel, on_notify)
                listener_registered = True
                backoff = self.reconnect_initial_delay_seconds

                # Trigger immediate catch-up after startup or reconnect.
                wake_event.set()

                while not terminated_event.is_set():
                    if _is_connection_closed(conn):
                        terminated_event.set()
                        break
                    try:
                        await asyncio.wait_for(
                            wake_event.wait(),
                            timeout=self.fallback_interval_seconds,
                        )
                    except TimeoutError:
                        pass
                    if terminated_event.is_set() or _is_connection_closed(conn):
                        break
                    # Clear before draining so signals arriving mid-drain trigger another pass.
                    wake_event.clear()
                    await self._drain_pending()

                should_wait_reconnect = True
                logger.warning(
                    "Consolidation listener terminated on channel %s; reconnecting in %.1fs",
                    self.channel,
                    backoff,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                should_wait_reconnect = True
                logger.warning(
                    "Consolidation listener error (%s) on channel %s; reconnecting in %.1fs",
                    type(exc).__name__,
                    self.channel,
                    backoff,
                )
            finally:
                if conn is not None:
                    if listener_registered:
                        with contextlib.suppress(Exception):
                            await conn.remove_listener(self.channel, on_notify)
                    if termination_registered:
                        with contextlib.suppress(Exception):
                            conn.remove_termination_listener(on_terminated)
                    with contextlib.suppress(Exception):
                        await conn.close()

            if should_wait_reconnect:
                await self._pause(backoff)
                backoff = min(backoff * 2, self.reconnect_max_delay_seconds)
