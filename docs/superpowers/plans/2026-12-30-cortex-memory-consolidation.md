# CortexMemory Consolidation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Distill recorded episodes into validated, durable graph facts and run consolidation automatically.

**Architecture:** The worker claims an ordered PostgreSQL batch and passes it to a configurable reflection adapter. Neo4j commits the reconciliations and episode receipts together, then PostgreSQL marks the batch complete. The manual tool and PostgreSQL listener share the same worker.

**Tech Stack:** Python 3.12+, uv, asyncpg, Neo4j 5.26, Pydantic v2, Anthropic SDK, FastMCP, pytest.

**Spec:** [Design §§4, 6.6, 8](../specs/2026-09-14-cortex-memory-design.md#4-async-sleep-cycle-consolidation-daemon), following [Tasks 1–9](2026-09-14-cortex-memory-implementation.md) and the [project analysis](../../../intent/cortex-memory-analysis.md#5-honest-overall-assessment).

## Global Constraints

- Use PostgreSQL 16 and Neo4j 5.26. Keep event ingestion independent of model calls.
- Claim with `SELECT ... FOR UPDATE SKIP LOCKED`. Default to 25 events and bound batches at 50. Wake on `new_episode_channel` and use a 30 second fallback.
- Use episode valid time for graph changes. Interpret edge validity as `[valid_from, valid_to)`. Preserve invalidated edges.
- Reuse the existing SDK and configuration pattern. Provider access is opt-in because episode payloads can contain source code and logs. Use a fake provider for tests.
- Preserve existing MCP arguments and return keys. Stage only changes for the current task because the server and project configuration may already have local edits.

## Review Focus

- A malformed response or operation referencing an unknown episode fails the batch before any write (Task 10).
- A cycle introduced by two instructions in one batch aborts the graph transaction (Task 10).
- A graph commit followed by a PostgreSQL failure is replayable without repeating mutations (Task 11).
- Two workers claiming simultaneously process disjoint events (Task 11).
- A missed notification during a PostgreSQL restart is recovered after reconnect (Task 12).

## File Structure

- `src/cortex/engine/reflection.py` owns the model interface and provider adapter.
- `src/cortex/core/models.py` owns the validated reconciliation shape.
- `src/cortex/storage/neo4j_store.py` owns atomic graph changes and episode receipts.
- `src/cortex/storage/postgres_store.py` owns batch claims and completion.
- `src/cortex/engine/consolidation_daemon.py` owns batch orchestration and the worker loop.
- `src/cortex/mcp/server.py` owns the listener lifecycle and manual tool.

---

### Task 10: Reflect on episode batches and reconcile graph facts

**Files:** Create `src/cortex/engine/reflection.py`. Modify `src/cortex/core/models.py`, `src/cortex/config.py`, `.env.example`, `src/cortex/storage/neo4j_store.py`, and `src/cortex/engine/consolidation_daemon.py`. Extend `tests/unit/test_consolidation_daemon.py` and `tests/unit/test_neo4j_store.py`. Create `tests/unit/test_reflection.py`.

**Interfaces:** `ReflectionProvider.reflect(episodes: Sequence[EpisodicEvent]) -> list[EpisodeReconciliation]` is async. `EpisodeReconciliation` contains `event_id: UUID` and `instructions: list[ReconciliationInstruction]`. Async `Neo4jGraphStore.apply_episode_reconciliations(episodes: Sequence[EpisodicEvent], results: Sequence[EpisodeReconciliation]) -> dict[str, int]` returns `added`, `updated`, `invalidated`, and `noop` counts.

- [ ] **Write failing reflection tests.** In `test_reflection_validates_complete_batch`, assert that a response containing an ADD for the first input and NOOP for the second returns both input UUIDs. Parameterize `test_reflection_rejects_invalid_output` with malformed JSON, unknown UUID, missing or repeated episode, invalid action fields, and an unapproved relationship type. Assert a validation error and zero calls to graph writes.
- [ ] **Write failing graph tests.** In `test_reconciliation_uses_event_time`, add a dependency at 12:00, update confidence, invalidate it at 13:00, and assert the stored interval is `[12:00, 13:00)`. Assert a node update preserves properties it does not replace. In `test_reconciliation_rejects_cycle_atomically`, submit A→B and B→A in one transaction and assert zero committed changes. Cover NOOP and a missing relationship endpoint.
- [ ] **Run the new tests.** Run `uv run pytest tests/unit/test_reflection.py tests/unit/test_consolidation_daemon.py tests/unit/test_neo4j_store.py -q`. Expect failures for the missing provider and reconciliation paths.
- [ ] **Implement reflection.** Add `CORTEX_LLM_PROVIDER` with values `disabled` (default) and `anthropic`, plus `CORTEX_LLM_API_KEY` as a secret setting. Reuse `CORTEX_LLM_MODEL` and require an explicit model for an enabled provider. Use a 30 second request deadline. Send ordered episode IDs, timestamps, event types and payloads as data. Ask for one result per episode, including NOOP for transient activity. Validate the full response before passing it to storage. With the provider disabled, preserve the existing manual structural consolidation fallback.
- [ ] **Implement graph reconciliation.** Apply one Neo4j transaction per batch, in episode order. Whitelist node labels and relationship types from the design. Parameterize values and reject reserved property names that would overwrite identity, timestamps, confidence, or vectors. ADD creates nodes or timestamped relationships, UPDATE patches node properties or relationship confidence, DELETE closes the matching interval, and NOOP leaves graph facts unchanged. Use temporal overlap in the dependency cycle check. Derive new decision IDs deterministically from the source episode and instruction position when the model adds a decision without an existing ID.
- [ ] **Verify and commit.** Rerun the Task 10 test command and expect all tests to pass. Stage the listed changes and commit as `feat(engine): implement episode reflection and graph reconciliation`.

### Task 11: Claim and complete batches safely across both stores

**Files:** Modify `src/cortex/storage/postgres_store.py`, `src/cortex/storage/neo4j_store.py`, and `src/cortex/engine/consolidation_daemon.py`. Extend `tests/unit/test_consolidation_daemon.py`. Create `tests/integration/test_consolidation_storage.py`.

**Interfaces:** `PostgresEpisodicStore.claim_batch(limit: int = 25, session_id: str | None = None) -> AsyncContextManager[EpisodeBatch]` yields a batch with `episodes: list[EpisodicEvent]` and async `complete() -> None`. Async `Neo4jGraphStore.applied_episode_ids(event_ids: Sequence[UUID]) -> set[UUID]` reads committed receipts. Keep async `ConsolidationDaemon.run_cycle(limit: int = 25, session_id: str | None = None) -> int` as a count-returning wrapper around async `consolidate_batch(limit: int = 25, session_id: str | None = None) -> ConsolidationResult`, whose fields are `events_consolidated: int` and `graph_mutations: dict[str, int]`.

- [ ] **Write failing storage tests.** In `test_concurrent_claims_are_disjoint`, hold one claim open and assert a second connection claims different IDs. Assert a failed claim is available on the next cycle. In `test_retry_after_postgres_failure_does_not_repeat_graph_write`, fail PostgreSQL completion after graph commit, then assert one relationship, one receipt per episode, and a completed PostgreSQL record after retry. In the unit tests, assert a model or Neo4j failure never calls `complete()`.
- [ ] **Run the tests against Docker.** Start the two stores with `docker compose -f docker/docker-compose.yml up -d`. Run `CORTEX_RUN_INTEGRATION=1 uv run pytest tests/integration/test_consolidation_storage.py tests/unit/test_consolidation_daemon.py -q`. Expect failures for missing transaction scope and receipts. Integration tests must skip unless opted in and clean only rows and nodes owned by their fixtures.
- [ ] **Implement claim and replay.** Use one PostgreSQL connection and transaction for claim through completion. Sort by `valid_time, event_id`, scope by session when given, and validate the limit at 1–50. Use a separate connection for listening in Task 12. Commit Neo4j receipts keyed by event UUID in the same graph transaction as the batch, including NOOPs. Check receipts before model calls and again inside the graph transaction. Mark all claimed rows complete only after confirmed graph commit. Use bounded provider and database timeouts and propagate cancellation so the claim rolls back promptly.
- [ ] **Verify and commit.** Rerun the Task 11 command and expect all selected tests to pass with Docker running. Commit as `fix(engine): claim consolidation batches and replay graph commits safely`.

### Task 12: Start the notification worker with MCP

**Files:** Modify `src/cortex/engine/consolidation_daemon.py`, `src/cortex/mcp/server.py`, `.env.example`, and `README.md`. Create `tests/unit/test_consolidation_worker.py`; extend `tests/unit/test_mcp_tools.py`.

**Interfaces:** Async `ConsolidationDaemon.serve() -> None` runs until cancelled. `cortex_force_consolidation(limit: int = 25, session_id: str | None = None)` returns the existing `consolidated_count` plus `events_consolidated` and `graph_mutations`.

- [ ] **Write failing worker tests.** In `test_notification_drains_multiple_batches`, signal one notification and assert 51 pending events are drained with `25, 25, 1` completions. In `test_worker_catches_up_after_disconnect`, insert work while disconnected, reconnect, and assert it is picked up without another notification. Assert a silent listener wakes on the 30 second fallback, cancellation closes the listener, and the manual tool honors the session filter.
- [ ] **Run the worker tests.** Run `uv run pytest tests/unit/test_consolidation_worker.py tests/unit/test_mcp_tools.py -q`. Expect failures for the missing lifecycle and notification loop.
- [ ] **Implement the worker.** Register `add_listener` on a dedicated asyncpg connection. Coalesce signals with `asyncio.Event`, clear the signal before draining, and run a catch-up batch after registration. Reconnect on termination with exponential backoff from 1 to 30 seconds. On a batch failure, log a payload-free error and yield until the next notification or fallback.
- [ ] **Wire the MCP lifespan.** Start the worker when a reflection provider is configured. Cancel and await it before disconnecting storage. Reuse the same consolidation path for the manual tool. Document provider opt-in and payload handling. Keep MCP stdio output clear of worker logs.
- [ ] **Verify and commit.** Rerun the Task 12 command and expect all selected tests to pass. Commit as `feat(mcp): run consolidation on PostgreSQL notifications`.

Continue with [hybrid retrieval](2026-12-30-cortex-memory-hybrid-retrieval.md).
