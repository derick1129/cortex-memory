import contextlib
import inspect
import json
import math
from typing import Any, AsyncIterator, List, Optional, Sequence, Tuple
from uuid import UUID
import asyncpg
from cortex.core.models import EpisodicEvent, EventType, OutcomeStatus

DEFAULT_BATCH_LIMIT = 25
MAX_BATCH_LIMIT = 50
DEFAULT_QUERY_TIMEOUT = 10.0

SCHEMA_DDL = """
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

CREATE TABLE IF NOT EXISTS episodic_events (
    event_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    session_id VARCHAR(64) NOT NULL,
    turn_index INTEGER NOT NULL,
    valid_time TIMESTAMPTZ NOT NULL,
    recorded_time TIMESTAMPTZ DEFAULT NOW(),
    event_type VARCHAR(32) NOT NULL,
    target_entity VARCHAR(255),
    payload JSONB NOT NULL,
    outcome_status VARCHAR(16) NOT NULL,
    content_hash CHAR(64) NOT NULL,
    consolidated BOOLEAN DEFAULT FALSE,
    consolidated_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_episodic_session_time ON episodic_events(session_id, valid_time DESC);
CREATE INDEX IF NOT EXISTS idx_episodic_hash ON episodic_events(content_hash);
CREATE INDEX IF NOT EXISTS idx_episodic_payload_gin ON episodic_events USING GIN (payload);
CREATE INDEX IF NOT EXISTS idx_episodic_unconsolidated ON episodic_events(valid_time ASC) WHERE NOT consolidated;
"""


def _validate_limit(limit: int) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int) or not (1 <= limit <= MAX_BATCH_LIMIT):
        raise ValueError(f"limit must be an integer between 1 and {MAX_BATCH_LIMIT}, got {limit!r}")
    return limit


def _validate_timeout(timeout: float) -> float:
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError(f"timeout must be a positive finite number, got {timeout!r}")
    return float(timeout)


def _row_to_event(row: Any) -> EpisodicEvent:
    raw_payload = row["payload"]
    if isinstance(raw_payload, str):
        payload = json.loads(raw_payload)
    elif raw_payload is None:
        payload = {}
    else:
        payload = dict(raw_payload)

    raw_hash = row["content_hash"]
    content_hash = str(raw_hash).strip() if raw_hash is not None else ""

    return EpisodicEvent(
        event_id=row["event_id"],
        session_id=row["session_id"],
        turn_index=row["turn_index"],
        valid_time=row["valid_time"],
        recorded_time=row["recorded_time"],
        event_type=EventType(row["event_type"]),
        target_entity=row["target_entity"],
        payload=payload,
        outcome_status=OutcomeStatus(row["outcome_status"]),
        content_hash=content_hash,
        consolidated=bool(row["consolidated"]),
        consolidated_at=row["consolidated_at"],
    )


class EpisodeBatch:
    def __init__(self, episodes: Sequence[EpisodicEvent], conn: Any, timeout: float) -> None:
        self.episodes: List[EpisodicEvent] = list(episodes)
        self._event_ids: Tuple[UUID, ...] = tuple(event.event_id for event in self.episodes)
        self._conn = conn
        self._timeout = timeout
        self._active = True
        self._completed = False

    async def complete(self) -> None:
        if not self._active:
            raise RuntimeError("Cannot complete a closed episode batch")
        if self._completed:
            return
        if not self._event_ids:
            self._completed = True
            return

        await self._conn.execute(
            """
            UPDATE episodic_events
            SET consolidated = TRUE, consolidated_at = NOW()
            WHERE event_id = ANY($1::uuid[])
              AND NOT consolidated
            """,
            list(self._event_ids),
            timeout=self._timeout,
        )
        self._completed = True


class PostgresEpisodicStore:
    def __init__(self, postgres_url: str, query_timeout: float = DEFAULT_QUERY_TIMEOUT) -> None:
        self.postgres_url = postgres_url
        self.query_timeout = _validate_timeout(query_timeout)
        self._pool: Optional[asyncpg.Pool] = None

    @contextlib.asynccontextmanager
    async def _acquire(self) -> AsyncIterator[Any]:
        assert self._pool is not None, "Postgres pool is not connected"
        ctx = self._pool.acquire()
        if inspect.iscoroutine(ctx):
            ctx = await ctx
        async with ctx as conn:
            yield conn

    async def connect(self) -> None:
        if not self._pool:
            pool = asyncpg.create_pool(self.postgres_url)
            if inspect.iscoroutine(pool):
                pool = await pool
            self._pool = pool

    async def disconnect(self) -> None:
        if self._pool:
            res = self._pool.close()
            if inspect.iscoroutine(res):
                await res
            self._pool = None

    async def initialize_schema(self) -> None:
        async with self._acquire() as conn:
            await conn.execute(SCHEMA_DDL)

    async def record_event(self, event: EpisodicEvent) -> Tuple[UUID, str]:
        event_type_val = event.event_type.value if hasattr(event.event_type, "value") else str(event.event_type)
        outcome_status_val = (
            event.outcome_status.value if hasattr(event.outcome_status, "value") else str(event.outcome_status)
        )
        async with self._acquire() as conn:
            query = """
            INSERT INTO episodic_events (
                event_id, session_id, turn_index, valid_time, recorded_time,
                event_type, target_entity, payload, outcome_status, content_hash
            ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
            """
            await conn.execute(
                query,
                event.event_id,
                event.session_id,
                event.turn_index,
                event.valid_time,
                event.recorded_time,
                event_type_val,
                event.target_entity,
                json.dumps(event.payload),
                outcome_status_val,
                event.content_hash,
            )
        return event.event_id, event.content_hash

    async def check_repetitive_loop(self, session_id: str, content_hash: str) -> int:
        async with self._acquire() as conn:
            row = await conn.fetchval(
                """
                SELECT COUNT(*) FROM episodic_events
                WHERE session_id = $1 AND content_hash = $2
                """,
                session_id,
                content_hash,
            )
            return int(row or 0)

    @contextlib.asynccontextmanager
    async def claim_batch(
        self,
        limit: int = DEFAULT_BATCH_LIMIT,
        session_id: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> AsyncIterator[EpisodeBatch]:
        validated_limit = _validate_limit(limit)
        effective_timeout = self.query_timeout if timeout is None else _validate_timeout(timeout)

        async with self._acquire() as conn:
            tx = conn.transaction()
            await tx.start()
            tx_finished = False
            batch: Optional[EpisodeBatch] = None
            try:
                if session_id is not None:
                    query = """
                    SELECT event_id, session_id, turn_index, valid_time, recorded_time,
                           event_type, target_entity, payload, outcome_status,
                           content_hash, consolidated, consolidated_at
                    FROM episodic_events
                    WHERE NOT consolidated
                      AND session_id = $1
                    ORDER BY valid_time ASC, event_id ASC
                    LIMIT $2
                    FOR UPDATE SKIP LOCKED
                    """
                    rows = await conn.fetch(query, session_id, validated_limit, timeout=effective_timeout)
                else:
                    query = """
                    SELECT event_id, session_id, turn_index, valid_time, recorded_time,
                           event_type, target_entity, payload, outcome_status,
                           content_hash, consolidated, consolidated_at
                    FROM episodic_events
                    WHERE NOT consolidated
                    ORDER BY valid_time ASC, event_id ASC
                    LIMIT $1
                    FOR UPDATE SKIP LOCKED
                    """
                    rows = await conn.fetch(query, validated_limit, timeout=effective_timeout)

                episodes = [_row_to_event(row) for row in rows]
                batch = EpisodeBatch(episodes=episodes, conn=conn, timeout=effective_timeout)
                try:
                    yield batch
                finally:
                    batch._active = False

                if batch._completed:
                    await tx.commit()
                else:
                    await tx.rollback()
                tx_finished = True
            except BaseException:
                if batch is not None:
                    batch._active = False
                if not tx_finished:
                    with contextlib.suppress(Exception):
                        await tx.rollback()
                raise

    async def fetch_unconsolidated_batch(self, limit: int = 25) -> List[asyncpg.Record]:
        async with self._acquire() as conn:
            return await conn.fetch(
                """
                SELECT event_id, session_id, turn_index, valid_time, event_type,
                       target_entity, payload, outcome_status, content_hash
                FROM episodic_events
                WHERE NOT consolidated
                ORDER BY valid_time ASC
                LIMIT $1
                FOR UPDATE SKIP LOCKED
                """,
                limit,
            )

    async def mark_consolidated(self, event_ids: List[UUID]) -> None:
        async with self._acquire() as conn:
            await conn.execute(
                """
                UPDATE episodic_events
                SET consolidated = TRUE, consolidated_at = NOW()
                WHERE event_id = ANY($1::uuid[])
                """,
                event_ids,
            )
