from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4
import asyncio
import json
import pytest

from cortex.core.models import EpisodicEvent, EventType, OutcomeStatus
from cortex.storage.postgres_store import (
    DEFAULT_EPISODIC_LIMIT,
    DEFAULT_QUERY_TIMEOUT,
    EpisodeBatch,
    PostgresEpisodicStore,
    SCHEMA_DDL,
)


@pytest.mark.asyncio
async def test_record_event_sql_generation():
    store = PostgresEpisodicStore(postgres_url="postgresql://localhost/dummy")
    event = EpisodicEvent(
        session_id="sess_abc",
        turn_index=2,
        event_type=EventType.TEST_FAILURE,
        payload={"error": "ModuleNotFound"},
        outcome_status=OutcomeStatus.FAILED,
    )

    mock_pool = AsyncMock()
    mock_conn = AsyncMock()
    mock_pool.acquire.return_value.__aenter__.return_value = mock_conn
    mock_conn.execute = AsyncMock()
    store._pool = mock_pool

    event_id, content_hash = await store.record_event(event)
    assert event_id == event.event_id
    assert len(content_hash) == 64
    assert mock_conn.execute.called

    call_args = mock_conn.execute.call_args[0]
    query = call_args[0]
    assert "INSERT INTO episodic_events" in query
    assert call_args[1] == event.event_id
    assert call_args[2] == "sess_abc"
    assert call_args[3] == 2
    assert call_args[6] == "test_failure"
    assert call_args[9] == "FAILED"
    assert call_args[10] == event.content_hash


@pytest.mark.asyncio
async def test_connect_and_disconnect():
    store = PostgresEpisodicStore(postgres_url="postgresql://user:pass@localhost:5432/cortex")
    mock_pool = AsyncMock()

    class AwaitablePool:
        def __await__(self):
            async def initialize():
                await asyncio.sleep(0)
                return mock_pool

            return initialize().__await__()

    with patch("asyncpg.create_pool", return_value=AwaitablePool()) as mock_create_pool:
        await asyncio.gather(store.connect(), store.connect())
        mock_create_pool.assert_called_once_with("postgresql://user:pass@localhost:5432/cortex")
        assert store._pool is mock_pool

        # Connect again should be idempotent and not recreate pool
        await store.connect()
        assert mock_create_pool.call_count == 1

        await store.disconnect()
        mock_pool.close.assert_called_once()
        assert store._pool is None


@pytest.mark.asyncio
async def test_initialize_schema():
    store = PostgresEpisodicStore(postgres_url="postgresql://localhost/dummy")
    mock_pool = AsyncMock()
    mock_conn = AsyncMock()
    mock_pool.acquire.return_value.__aenter__.return_value = mock_conn
    mock_conn.execute = AsyncMock()
    store._pool = mock_pool

    await store.initialize_schema()
    mock_conn.execute.assert_called_once_with(SCHEMA_DDL)


@pytest.mark.asyncio
async def test_check_repetitive_loop():
    store = PostgresEpisodicStore(postgres_url="postgresql://localhost/dummy")
    mock_pool = AsyncMock()
    mock_conn = AsyncMock()
    mock_pool.acquire.return_value.__aenter__.return_value = mock_conn
    mock_conn.fetchval = AsyncMock(return_value=3)
    store._pool = mock_pool

    count = await store.check_repetitive_loop("sess_abc", "deadbeef" * 8)
    assert count == 3
    assert mock_conn.fetchval.called
    call_args = mock_conn.fetchval.call_args[0]
    assert "SELECT COUNT(*)" in call_args[0]
    assert call_args[1] == "sess_abc"
    assert call_args[2] == "deadbeef" * 8


@pytest.mark.asyncio
async def test_fetch_unconsolidated_batch():
    store = PostgresEpisodicStore(postgres_url="postgresql://localhost/dummy")
    mock_pool = AsyncMock()
    mock_conn = AsyncMock()
    mock_pool.acquire.return_value.__aenter__.return_value = mock_conn
    dummy_records = [{"event_id": uuid4()}]
    mock_conn.fetch = AsyncMock(return_value=dummy_records)
    store._pool = mock_pool

    records = await store.fetch_unconsolidated_batch(limit=10)
    assert records == dummy_records
    assert mock_conn.fetch.called
    call_args = mock_conn.fetch.call_args[0]
    assert "WHERE NOT consolidated" in call_args[0]
    assert call_args[1] == 10


@pytest.mark.asyncio
async def test_mark_consolidated():
    store = PostgresEpisodicStore(postgres_url="postgresql://localhost/dummy")
    mock_pool = AsyncMock()
    mock_conn = AsyncMock()
    mock_pool.acquire.return_value.__aenter__.return_value = mock_conn
    mock_conn.execute = AsyncMock()
    store._pool = mock_pool

    ids = [uuid4(), uuid4()]
    await store.mark_consolidated(ids)
    assert mock_conn.execute.called
    call_args = mock_conn.execute.call_args[0]
    assert "UPDATE episodic_events" in call_args[0]
    assert "SET consolidated = TRUE" in call_args[0]
    assert call_args[1] == ids


def _make_record(
    event_id: UUID,
    *,
    session_id: str = "sess_1",
    turn_index: int = 1,
    valid_time: datetime | None = None,
    event_type: str = "file_edit",
    target_entity: str | None = "src/app.py",
    payload: object = None,
    outcome_status: str = "SUCCESS",
    content_hash: str | None = None,
    consolidated: bool = False,
    consolidated_at: datetime | None = None,
) -> dict:
    ts = valid_time or datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    return {
        "event_id": event_id,
        "session_id": session_id,
        "turn_index": turn_index,
        "valid_time": ts,
        "recorded_time": ts,
        "event_type": event_type,
        "target_entity": target_entity,
        "payload": json.dumps({"file": "src/app.py"}) if payload is None else payload,
        "outcome_status": outcome_status,
        "content_hash": content_hash if content_hash is not None else "a" * 64,
        "consolidated": consolidated,
        "consolidated_at": consolidated_at,
    }


def _make_mock_conn(rows: list[dict] | None = None) -> tuple[AsyncMock, AsyncMock]:
    mock_tx = AsyncMock()
    mock_tx.start = AsyncMock()
    mock_tx.commit = AsyncMock()
    mock_tx.rollback = AsyncMock()

    mock_conn = AsyncMock()
    mock_conn.transaction = MagicMock(return_value=mock_tx)
    mock_conn.fetch = AsyncMock(return_value=rows if rows is not None else [])
    mock_conn.execute = AsyncMock()
    return mock_conn, mock_tx


def _attach_pool(store: PostgresEpisodicStore, mock_conn: AsyncMock) -> MagicMock:
    mock_ctx = AsyncMock()
    mock_ctx.__aenter__.return_value = mock_conn
    mock_pool = MagicMock()
    mock_pool.acquire.return_value = mock_ctx
    store._pool = mock_pool
    return mock_pool


@pytest.mark.asyncio
async def test_claim_batch_without_session_orders_deterministically_and_commits():
    store = PostgresEpisodicStore(postgres_url="postgresql://localhost/dummy")
    ev1, ev2 = uuid4(), uuid4()
    rows = [
        _make_record(ev1, turn_index=1, payload=json.dumps({"step": 1})),
        _make_record(ev2, turn_index=2, payload={"step": 2}),
    ]
    mock_conn, mock_tx = _make_mock_conn(rows)
    _attach_pool(store, mock_conn)

    async with store.claim_batch(limit=10) as batch:
        assert isinstance(batch, EpisodeBatch)
        assert [e.event_id for e in batch.episodes] == [ev1, ev2]
        assert batch.episodes[0].payload == {"step": 1}
        assert batch.episodes[1].payload == {"step": 2}
        assert batch.episodes[0].event_type == EventType.FILE_EDIT
        assert batch.episodes[0].outcome_status == OutcomeStatus.SUCCESS
        assert batch.episodes[0].consolidated is False
        await batch.complete()
        # Idempotent second call inside same active batch
        await batch.complete()

    mock_tx.start.assert_awaited_once()
    mock_tx.commit.assert_awaited_once()
    mock_tx.rollback.assert_not_awaited()

    fetch_args, fetch_kwargs = mock_conn.fetch.call_args
    query = fetch_args[0]
    assert "WHERE NOT consolidated" in query
    assert "session_id = " not in query
    assert "ORDER BY valid_time ASC, event_id ASC" in query
    assert "LIMIT $1" in query
    assert "FOR UPDATE SKIP LOCKED" in query
    assert fetch_args[1] == 10
    assert fetch_kwargs["timeout"] == DEFAULT_QUERY_TIMEOUT

    mock_conn.execute.assert_awaited_once()
    exec_args, exec_kwargs = mock_conn.execute.call_args
    assert "UPDATE episodic_events" in exec_args[0]
    assert "SET consolidated = TRUE, consolidated_at = NOW()" in exec_args[0]
    assert "AND NOT consolidated" in exec_args[0]
    assert exec_args[1] == [ev1, ev2]
    assert exec_kwargs["timeout"] == DEFAULT_QUERY_TIMEOUT


@pytest.mark.asyncio
async def test_claim_batch_with_session_filter_and_custom_timeout():
    store = PostgresEpisodicStore(postgres_url="postgresql://localhost/dummy")
    ev1 = uuid4()
    mock_conn, mock_tx = _make_mock_conn([_make_record(ev1, session_id="sess_42", content_hash="b" * 64 + "  ")])
    _attach_pool(store, mock_conn)

    async with store.claim_batch(limit=5, session_id="sess_42", timeout=2.5) as batch:
        assert [e.event_id for e in batch.episodes] == [ev1]
        assert batch.episodes[0].content_hash == "b" * 64
        await batch.complete()

    fetch_args, fetch_kwargs = mock_conn.fetch.call_args
    query = fetch_args[0]
    assert "WHERE NOT consolidated" in query
    assert "AND session_id = $1" in query
    assert "ORDER BY valid_time ASC, event_id ASC" in query
    assert "LIMIT $2" in query
    assert "FOR UPDATE SKIP LOCKED" in query
    assert fetch_args[1:] == ("sess_42", 5)
    assert fetch_kwargs["timeout"] == 2.5

    _, exec_kwargs = mock_conn.execute.call_args
    assert exec_kwargs["timeout"] == 2.5
    mock_tx.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_claim_batch_rolls_back_when_not_completed():
    store = PostgresEpisodicStore(postgres_url="postgresql://localhost/dummy")
    ev1 = uuid4()
    mock_conn, mock_tx = _make_mock_conn([_make_record(ev1)])
    _attach_pool(store, mock_conn)

    async with store.claim_batch() as batch:
        assert [e.event_id for e in batch.episodes] == [ev1]

    mock_conn.execute.assert_not_awaited()
    mock_tx.commit.assert_not_awaited()
    mock_tx.rollback.assert_awaited_once()


@pytest.mark.asyncio
async def test_claim_batch_rolls_back_on_exception_and_cancellation():
    store = PostgresEpisodicStore(postgres_url="postgresql://localhost/dummy")
    ev1 = uuid4()
    mock_conn, mock_tx = _make_mock_conn([_make_record(ev1)])
    _attach_pool(store, mock_conn)

    with pytest.raises(RuntimeError, match="neo4j failed"):
        async with store.claim_batch() as batch:
            assert len(batch.episodes) == 1
            raise RuntimeError("neo4j failed")

    mock_tx.commit.assert_not_awaited()
    mock_tx.rollback.assert_awaited_once()

    mock_conn2, mock_tx2 = _make_mock_conn([_make_record(ev1)])
    _attach_pool(store, mock_conn2)
    with pytest.raises(asyncio.CancelledError):
        async with store.claim_batch():
            raise asyncio.CancelledError()

    mock_tx2.commit.assert_not_awaited()
    mock_tx2.rollback.assert_awaited_once()


@pytest.mark.asyncio
async def test_claim_batch_rolls_back_when_complete_fails_or_post_complete_error():
    store = PostgresEpisodicStore(postgres_url="postgresql://localhost/dummy")
    ev1 = uuid4()

    mock_conn, mock_tx = _make_mock_conn([_make_record(ev1)])
    mock_conn.execute = AsyncMock(side_effect=asyncio.TimeoutError("pg timeout"))
    _attach_pool(store, mock_conn)

    with pytest.raises(asyncio.TimeoutError, match="pg timeout"):
        async with store.claim_batch() as batch:
            await batch.complete()

    mock_tx.commit.assert_not_awaited()
    mock_tx.rollback.assert_awaited_once()

    mock_conn2, mock_tx2 = _make_mock_conn([_make_record(ev1)])
    _attach_pool(store, mock_conn2)

    with pytest.raises(RuntimeError, match="after update"):
        async with store.claim_batch() as batch:
            await batch.complete()
            raise RuntimeError("after update")

    mock_conn2.execute.assert_awaited_once()
    mock_tx2.commit.assert_not_awaited()
    mock_tx2.rollback.assert_awaited_once()


@pytest.mark.asyncio
async def test_claim_batch_complete_after_exit_raises():
    store = PostgresEpisodicStore(postgres_url="postgresql://localhost/dummy")
    mock_conn, mock_tx = _make_mock_conn([_make_record(uuid4())])
    _attach_pool(store, mock_conn)

    async with store.claim_batch() as batch:
        captured = batch

    with pytest.raises(RuntimeError, match="closed episode batch"):
        await captured.complete()

    mock_tx.rollback.assert_awaited_once()


@pytest.mark.asyncio
async def test_claim_batch_empty_complete_skips_update():
    store = PostgresEpisodicStore(postgres_url="postgresql://localhost/dummy")
    mock_conn, mock_tx = _make_mock_conn([])
    _attach_pool(store, mock_conn)

    async with store.claim_batch() as batch:
        assert batch.episodes == []
        await batch.complete()

    mock_conn.execute.assert_not_awaited()
    mock_tx.commit.assert_awaited_once()
    mock_tx.rollback.assert_not_awaited()


@pytest.mark.asyncio
async def test_claim_batch_complete_uses_snapshot_of_claimed_ids():
    store = PostgresEpisodicStore(postgres_url="postgresql://localhost/dummy")
    ev1, ev2 = uuid4(), uuid4()
    mock_conn, mock_tx = _make_mock_conn([_make_record(ev1), _make_record(ev2)])
    _attach_pool(store, mock_conn)

    async with store.claim_batch() as batch:
        batch.episodes.clear()
        await batch.complete()

    assert mock_conn.execute.call_args[0][1] == [ev1, ev2]
    mock_tx.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_claim_batch_disjoint_concurrent_connections():
    store = PostgresEpisodicStore(postgres_url="postgresql://localhost/dummy")
    ids = [uuid4() for _ in range(4)]
    conn_a, tx_a = _make_mock_conn([_make_record(ids[0]), _make_record(ids[1])])
    conn_b, tx_b = _make_mock_conn([_make_record(ids[2]), _make_record(ids[3])])

    ctx_a = AsyncMock()
    ctx_a.__aenter__.return_value = conn_a
    ctx_b = AsyncMock()
    ctx_b.__aenter__.return_value = conn_b
    mock_pool = MagicMock()
    mock_pool.acquire.side_effect = [ctx_a, ctx_b]
    store._pool = mock_pool

    async with store.claim_batch(limit=2) as batch_a:
        async with store.claim_batch(limit=2) as batch_b:
            ids_a = [e.event_id for e in batch_a.episodes]
            ids_b = [e.event_id for e in batch_b.episodes]
            assert set(ids_a).isdisjoint(set(ids_b))
            await batch_b.complete()
        await batch_a.complete()

    assert conn_a.execute.call_args[0][1] == ids[:2]
    assert conn_b.execute.call_args[0][1] == ids[2:]
    tx_a.commit.assert_awaited_once()
    tx_b.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_claim_batch_rolls_back_when_fetch_fails_and_preserves_original_error():
    store = PostgresEpisodicStore(postgres_url="postgresql://localhost/dummy")
    mock_conn, mock_tx = _make_mock_conn([])
    mock_conn.fetch = AsyncMock(side_effect=asyncio.TimeoutError("fetch timeout"))
    _attach_pool(store, mock_conn)

    with pytest.raises(asyncio.TimeoutError, match="fetch timeout"):
        async with store.claim_batch():
            pass

    mock_tx.commit.assert_not_awaited()
    mock_tx.rollback.assert_awaited_once()

    mock_conn2, mock_tx2 = _make_mock_conn([_make_record(uuid4())])
    mock_tx2.rollback = AsyncMock(side_effect=RuntimeError("rollback boom"))
    _attach_pool(store, mock_conn2)

    with pytest.raises(RuntimeError, match="original"):
        async with store.claim_batch():
            raise RuntimeError("original")

    mock_tx2.rollback.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_limit", [0, -1, 51, True, False, "10", 1.5])
async def test_claim_batch_rejects_invalid_limit(bad_limit):
    store = PostgresEpisodicStore(postgres_url="postgresql://localhost/dummy")
    mock_pool = MagicMock()
    store._pool = mock_pool

    with pytest.raises(ValueError, match="limit"):
        async with store.claim_batch(limit=bad_limit):
            pass

    mock_pool.acquire.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_timeout", [0, -1.0, True, float("nan"), float("inf")])
async def test_claim_batch_rejects_invalid_timeout(bad_timeout):
    store = PostgresEpisodicStore(postgres_url="postgresql://localhost/dummy")
    mock_pool = MagicMock()
    store._pool = mock_pool

    with pytest.raises(ValueError, match="timeout"):
        async with store.claim_batch(timeout=bad_timeout):
            pass

    mock_pool.acquire.assert_not_called()


@pytest.mark.asyncio
async def test_find_related_failures_hash_and_target_ranks_exact_hash_first():
    store = PostgresEpisodicStore(postgres_url="postgresql://localhost/dummy", query_timeout=4.5)
    ev1, ev2 = uuid4(), uuid4()
    query_hash = "a" * 64
    other_hash = "b" * 64
    cutoff_ist = datetime(2026, 12, 30, 17, 30, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    cutoff_utc = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)

    rows = [
        _make_record(
            ev1,
            target_entity="other.py",
            outcome_status="FAILED",
            event_type="test_failure",
            content_hash=query_hash + "  ",
            payload=json.dumps({"stderr": "JWT expired", "remedy": "Rotate signing key"}),
            valid_time=cutoff_utc - timedelta(minutes=10),
        ),
        _make_record(
            ev2,
            target_entity="src/auth.py",
            outcome_status="FAILED",
            event_type="test_failure",
            content_hash=other_hash,
            payload={"error": "Timeout", "fix": "Increase retry backoff"},
            valid_time=cutoff_utc - timedelta(minutes=1),
        ),
    ]
    mock_conn, _ = _make_mock_conn(rows)
    _attach_pool(store, mock_conn)

    hits = await store.find_related_failures(
        query_hash=query_hash,
        target_entity="src/auth.py",
        temporal_point=cutoff_ist,
        limit=10,
    )

    assert [h["event_id"] for h in hits] == [ev1, ev2]
    assert hits[0]["exact_hash_match"] is True
    assert hits[0]["match_type"] == "exact_hash"
    assert hits[0]["content_hash"] == query_hash
    assert hits[0]["summary"] == "JWT expired"
    assert hits[0]["remedy"] == "Rotate signing key"
    assert hits[1]["exact_hash_match"] is False
    assert hits[1]["match_type"] == "target_entity"
    assert hits[1]["summary"] == "Timeout"
    assert hits[1]["remedy"] == "Increase retry backoff"

    fetch_args, fetch_kwargs = mock_conn.fetch.call_args
    sql = fetch_args[0]
    assert "outcome_status = 'FAILED'" in sql
    assert "valid_time <= $3" in sql
    assert "(content_hash = $1 OR target_entity = $2)" in sql
    assert "ORDER BY (content_hash = $1) DESC, valid_time DESC, event_id DESC" in sql
    assert "LIMIT $4" in sql
    assert fetch_args[1:] == (query_hash, "src/auth.py", cutoff_utc, 10)
    assert fetch_kwargs["timeout"] == 4.5


@pytest.mark.asyncio
async def test_find_related_failures_hash_only_and_target_only():
    store = PostgresEpisodicStore(postgres_url="postgresql://localhost/dummy")
    cutoff = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    ev1 = uuid4()
    query_hash = "c" * 64

    mock_conn, _ = _make_mock_conn(
        [
            _make_record(
                ev1,
                outcome_status="FAILED",
                content_hash=query_hash,
                payload={"message": "Crash", "resolution": "Guard None"},
                valid_time=cutoff,
            )
        ]
    )
    _attach_pool(store, mock_conn)

    hits_hash = await store.find_related_failures(query_hash, None, cutoff)
    assert len(hits_hash) == 1
    assert hits_hash[0]["exact_hash_match"] is True
    assert hits_hash[0]["remedy"] == "Guard None"
    assert hits_hash[0]["summary"] == "Crash"
    fetch_args, _ = mock_conn.fetch.call_args
    assert "content_hash = $1" in fetch_args[0]
    assert "target_entity = " not in fetch_args[0]
    assert fetch_args[1:] == (query_hash, cutoff, DEFAULT_EPISODIC_LIMIT)

    mock_conn2, _ = _make_mock_conn(
        [
            _make_record(
                ev1,
                outcome_status="FAILED",
                target_entity="src/app.py",
                content_hash="d" * 64,
                payload={"summary": "Build failed"},
                valid_time=cutoff,
            )
        ]
    )
    _attach_pool(store, mock_conn2)

    hits_target = await store.find_related_failures("  ", " src/app.py ", cutoff, limit=5)
    assert len(hits_target) == 1
    assert hits_target[0]["exact_hash_match"] is False
    assert hits_target[0]["match_type"] == "target_entity"
    assert hits_target[0]["remedy"] is None
    assert hits_target[0]["summary"] == "Build failed"
    fetch_args2, _ = mock_conn2.fetch.call_args
    assert "target_entity = $1" in fetch_args2[0]
    assert "content_hash = " not in fetch_args2[0]
    assert fetch_args2[1:] == ("src/app.py", cutoff, 5)


@pytest.mark.asyncio
async def test_find_related_failures_empty_inputs_and_validation():
    store = PostgresEpisodicStore(postgres_url="postgresql://localhost/dummy")
    mock_pool = MagicMock()
    store._pool = mock_pool
    cutoff = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)

    assert await store.find_related_failures("", None, cutoff) == []
    assert await store.find_related_failures("   ", "  ", cutoff) == []
    mock_pool.acquire.assert_not_called()

    with pytest.raises(ValueError, match="timezone"):
        await store.find_related_failures("a" * 64, "src/app.py", datetime(2026, 12, 30, 12, 0))

    for bad_limit in (0, -1, 51, True, False):
        with pytest.raises(ValueError, match="limit"):
            await store.find_related_failures("a" * 64, "src/app.py", cutoff, limit=bad_limit)

    mock_pool.acquire.assert_not_called()


@pytest.mark.asyncio
async def test_count_unconsolidated_supports_process_and_session_scope():
    store = PostgresEpisodicStore(postgres_url="postgresql://localhost/dummy", query_timeout=3.0)
    mock_conn = AsyncMock()
    mock_conn.fetchval.return_value = 4
    _attach_pool(store, mock_conn)

    assert store.is_connected is True
    assert await store.count_unconsolidated() == 4
    args, kwargs = mock_conn.fetchval.call_args
    assert "COUNT(*)" in args[0]
    assert "WHERE NOT consolidated" in args[0]
    assert "session_id" not in args[0]
    assert kwargs["timeout"] == 3.0

    mock_conn.fetchval.reset_mock()
    mock_conn.fetchval.return_value = 2
    assert await store.count_unconsolidated(session_id="sess_a") == 2
    args2, kwargs2 = mock_conn.fetchval.call_args
    assert "WHERE NOT consolidated" in args2[0]
    assert "session_id = $1" in args2[0]
    assert args2[1:] == ("sess_a",)
    assert kwargs2["timeout"] == 3.0
