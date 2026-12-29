# CortexMemory Dogfood Session (Task 17 Maintenance Slice)

This document records one real maintenance dogfood session exercising CortexMemory over its documented stdio MCP entry point (`python -m cortex.mcp.server`) against disposable loopback-only PostgreSQL 16 and Neo4j 5.26 containers.

## Session Metadata

- **Date (UTC):** 2026-12-29 (local: 2026-12-30)
- **Base commit:** `b03c711` (`docs: align setup and MCP examples with verified behavior`)
- **Prerequisite fix applied locally before run:** cherry-picked `642db2c` (`fix(storage): await asyncpg pool initialization`) onto `b03c711` (not authored in this slice)
- **MCP entry point:** `python -m cortex.mcp.server` via `mcp.client.stdio.stdio_client` + `ClientSession` (`server_name="cortex-memory"`, `server_version="1.30.0"`, `protocol_version="2025-11-25"`)
- **Stores:** disposable loopback-only `postgres:16-alpine` (initialized with `docker/postgres-init/01-schema.sql`, table `episodic_events` and trigger `trg_episodic_event_notify` present) and `neo4j:5.26-community` with randomly generated credentials (redacted) and dynamic `127.0.0.1` ports (cleaned up after session)
- **Isolation settings:** `CORTEX_LLM_PROVIDER=disabled`, `CORTEX_LLM_MODEL=""`, `CORTEX_LLM_API_KEY=""`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`
- **Session ID:** `dogfood-task17-postgres-pool`
- **Target entity:** `src/cortex/storage/postgres_store.py`

## Real Investigation Goal

Investigate why `PostgresEpisodicStore.connect()` fails with `pool is not initialized` on `b03c711`, record the reproduced failure, duplicate loop, and remedy decision through MCP, recall the history before and after the failure timestamp, and verify manual consolidation and graph inspection with reflection disabled and no network downloads.

### Pre-Session Reproduction Against Disposable PostgreSQL

Before running the MCP client, checking `asyncpg.create_pool(url)` directly against the disposable PostgreSQL 16 container confirmed the root cause on `b03c711`:

```text
asyncpg.create_pool type: asyncpg.pool.Pool
inspect.iscoroutine(pool_obj): False
inspect.isawaitable(pool_obj): True
unawaited acquire raised: InterfaceError pool is not initialized
```

At `b03c711`, `src/cortex/storage/postgres_store.py` lines 176–181 checked `if inspect.iscoroutine(pool): pool = await pool` without a lock. Because `asyncpg.create_pool(...)` returns an awaitable `asyncpg.pool.Pool` rather than a coroutine object, the pool was never awaited. Cherry-picking `642db2c` replaced that with `async with self._connect_lock:` and an unconditional `await asyncpg.create_pool(self.postgres_url)`.

## Sanitized MCP Transcript Excerpt

Connection details and generated credentials are omitted. All outputs below come from the live stdio MCP session.

### 1. Initialize & Tool Discovery

- `initialize` → `server_name: "cortex-memory"`, `server_version: "1.30.0"`, `protocol_version: "2025-11-25"`
- `list_tools` → 6 tools:
  `cortex_record_event`, `cortex_check_error_loop`, `cortex_update_scratchpad`, `cortex_query_memory`, `cortex_inspect_graph`, `cortex_force_consolidation`

### 2. Record Working Memory & Investigation Events

| Turn / Step | Tool | Key Arguments (Sanitized) | Response Summary |
| :--- | :--- | :--- | :--- |
| Scratchpad | `cortex_update_scratchpad` | `session_id="dogfood-task17-postgres-pool"`, `active_goal="Verify PostgresEpisodicStore.connect() startup failure fix and MCP recall with reflection disabled"` | `{"status": "UPDATED", "session_id": "dogfood-task17-postgres-pool"}` |
| Turn 1 | `cortex_record_event` | `event_type="user_prompt"`, `outcome_status="PENDING"`, `target_entity="src/cortex/storage/postgres_store.py"` | `event_id="5b638d80-9517-4fe5-8eba-23b984f94803"`, `repetitive_loop_detected: false`, `occurrence_count: 1`, `content_hash: "174146fc41d0..."` |
| Turn 2 | `cortex_record_event` | `event_type="test_failure"`, `outcome_status="FAILED"`, `payload.stderr="asyncpg.exceptions._base.InterfaceError: pool is not initialized (inspect.iscoroutine(asyncpg.create_pool(...)) returned False for asyncpg.pool.Pool)"`, `payload.remedy="Acquire self._connect_lock and unconditionally await asyncpg.create_pool(self.postgres_url) (cherry-picked 642db2c)"` | `event_id="8f61f3c6-d514-4246-a192-883a52e73736"`, `repetitive_loop_detected: false`, `occurrence_count: 1`, `content_hash: "bf20438cbf41..."` |
| Loop check #1 | `cortex_check_error_loop` | `error_output=<same stderr>` | `loop_detected: false`, `occurrence_count: 1`, `content_hash: "bf20438cbf41..."` |
| Turn 3 | `cortex_record_event` | `event_type="test_failure"`, `outcome_status="FAILED"`, duplicate `payload.stderr` | `event_id="96d9da75-d2d0-4e2e-ac20-d743c94eb075"`, `repetitive_loop_detected: true`, `occurrence_count: 2`, `content_hash: "bf20438cbf41..."` |
| Loop check #2 | `cortex_check_error_loop` | `error_output=<same stderr>` | `loop_detected: true`, `occurrence_count: 2`, `content_hash: "bf20438cbf41..."` |
| Turn 4 | `cortex_record_event` | `event_type="tool_call"`, `outcome_status="SUCCESS"`, `payload.decision="Cherry-picked 642db2c (await asyncpg.create_pool under asyncio.Lock) onto b03c711 before running MCP dogfood"` | `event_id="434d27f4-6cc4-418f-ad8a-392348eb9cf4"`, `repetitive_loop_detected: false`, `occurrence_count: 1`, `content_hash: "ddeaaa1da1c3..."` |

### 3. Actual Tool Error (Timezone Validation)

Call:

```json
{
  "tool": "cortex_query_memory",
  "arguments": {
    "query": "pool is not initialized",
    "session_id": "dogfood-task17-postgres-pool",
    "target_entity": "src/cortex/storage/postgres_store.py",
    "temporal_point": "2026-12-30T00:00:00"
  }
}
```

Result (`isError: true`):

```text
Error executing tool cortex_query_memory: temporal_point must include an explicit timezone offset.
```

### 4. Historical & Live Episodic Recall

- **Before failure (`temporal_point: "2026-12-29T22:12:26.112101+00:00"`):**
  Returned `No historical memories found for query.` (no premature leakage).
- **After failure by `target_entity` (`query: "pool startup failure"`, `temporal_point: "2026-12-29T22:12:43.568036+00:00"`, `max_tokens: 1200`):**

```markdown
### Known Gotchas & Past Remedies
- [src/cortex/storage/postgres_store.py] asyncpg.exceptions._base.InterfaceError: pool is not initialized (inspect.iscoroutine(asyncpg.create_pool(...)) returned False for asyncpg.pool.Pool) (2026-12-29T22:12:31.138445+00:00, hash bf20438cbf41)
- [src/cortex/storage/postgres_store.py] asyncpg.exceptions._base.InterfaceError: pool is not initialized (inspect.iscoroutine(asyncpg.create_pool(...)) returned False for asyncpg.pool.Pool) | Remedy: Acquire self._connect_lock and unconditionally await asyncpg.create_pool(self.postgres_url) (cherry-picked 642db2c) (2026-12-29T22:12:31.118258+00:00, hash bf20438cbf41)
```

- **After failure by exact error string (`target_entity` omitted, `temporal_point: "2026-12-29T22:12:43.568036+00:00"`):**
  Returned both `FAILED` episodes annotated with `(exact hash match, ...)` and hash `bf20438cbf41`.
- **Live query with empty `query: ""` and `target_entity: "src/cortex/storage/postgres_store.py"`:**
  Returned both `### Active Working Scratchpad` (Tier 1) and `### Known Gotchas & Past Remedies` (Tier 2) without triggering FastEmbed model download.

### 5. Manual Consolidation & Graph Inspection (Reflection Disabled)

- `cortex_force_consolidation(limit=25, session_id="dogfood-task17-postgres-pool")` returned:
  ```json
  {
    "consolidated_count": 4,
    "events_consolidated": 4,
    "graph_mutations": {
      "added": 0,
      "updated": 0,
      "invalidated": 0,
      "noop": 0
    }
  }
  ```
- Direct store inspection after consolidation:
  - PostgreSQL: all 4 rows (`turn_index` 1–4) had `consolidated = true` and non-null `consolidated_at`.
  - Neo4j: 4 `EpisodeReceipt` nodes; 0 `CodeEntity` or `ArchitecturalDecision` nodes; both vector indexes (`decision_embeddings` and `entity_embeddings`) created and `ONLINE` (`vector-2.0`, 384-dim, `COSINE`).
- `cortex_inspect_graph(entity_id="src/cortex/storage/postgres_store.py")` returned `[]`.

## Recall vs. Repository Evidence Check

| Recalled / Observed Claim | Repository Evidence | Status |
| :--- | :--- | :--- |
| `b03c711` checked `inspect.iscoroutine(pool)` without awaiting `asyncpg.pool.Pool` | `git show b03c711:src/cortex/storage/postgres_store.py` lines 176–181; live Python check returned `inspect.iscoroutine(pool_obj) == False`, `inspect.isawaitable(pool_obj) == True`, and `InterfaceError: pool is not initialized` | Verified |
| Fix adds `asyncio.Lock` and awaits `asyncpg.create_pool(self.postgres_url)` | `git show 642db2c` modifies `src/cortex/storage/postgres_store.py` to add `self._connect_lock` and `await asyncpg.create_pool(...)` | Verified |
| All 6 MCP tools load and execute over `python -m cortex.mcp.server` stdio | Live `initialize` + `list_tools` + calls to all 6 tools | Verified |
| Turn 1 (`PENDING`) and Turn 4 (`SUCCESS`) were surfaced by recall | Not returned by `cortex_query_memory`; only `FAILED` turns (2 and 3) appeared | Expected limitation (see below) |
| Neo4j graph holds `CodeEntity` dependencies for `postgres_store.py` | `cortex_inspect_graph` returned `[]`; Neo4j contained only 4 `EpisodeReceipt` nodes | Expected with reflection disabled and no `file_edit`/`git_commit` events |

## Issues and Friction Discovered

### 1. Unit test regression after `642db2c` (Release blocker / fix needed)

Running `uv run pytest tests/unit/test_postgres_sql.py tests/unit/test_mcp_tools.py -q` after cherry-picking `642db2c` produced **1 failed, 48 passed**:

- **Failing test:** `tests/unit/test_postgres_sql.py::test_connect_and_disconnect` (line 57)
- **Error:** `TypeError: object AsyncMock can't be used in 'await' expression` at `src/cortex/storage/postgres_store.py:181`
- **Root cause:** The test patches `asyncpg.create_pool` with `return_value=AsyncMock()` (a non-awaitable mock object). On `b03c711`, the buggy `if inspect.iscoroutine(pool):` branch silently skipped awaiting that mock, masking the production bug.
- **Suggested fix (not applied in this docs-only slice):** Patch `asyncpg.create_pool` with an `AsyncMock(return_value=mock_pool)` or an awaitable double matching `asyncpg.pool.Pool`.

### 2. Heavy Neo4j driver warning output on fresh/empty graphs

The stdio session log reached `644,560` bytes, overwhelmingly from repeated Neo4j `GqlStatusObject` warnings on an unpopulated schema:

- `01N52` (`property key does not exist`): **157 warnings** (`valid_to`: 38, `valid_from`: 34, `id`: 27, `confidence`: 9, `call_pattern`: 6, `name`: 6, `embedding_model`: 6, `status`: 5, `path`: 5, `description`: 5, and 2 each for `decision`, `content`, `signature`, `rationale`, `language`, `summary`, `type`, `title`).
- `01N51` (`relationship type does not exist`): **6 warnings** (`DEPENDS_ON`, `USES_PROTOCOL`).

These warnings did not fail any tool call, but they add substantial stderr noise when running CortexMemory against a fresh Neo4j database.

### 3. Recall scope when reflection is disabled

With `CORTEX_LLM_PROVIDER=disabled`:

- `PostgresEpisodicStore.find_related_failures()` queries only `outcome_status = 'FAILED'`, matching exact `content_hash` or exact `target_entity`. Consequently, `SUCCESS` decisions (Turn 4) and `PENDING` goals (Turn 1) are persisted and marked consolidated in PostgreSQL, but are **not** surfaced by historical `cortex_query_memory`.
- Recording a remedy works reliably in offline historical recall only when embedded in the `FAILED` event's payload (as in Turn 2's `remedy` field).

## Omissions & Limits

The following were intentionally **not** exercised in this slice to respect offline/no-provider constraints and slice boundaries:

- **No live LLM reflection calls:** `CORTEX_LLM_PROVIDER` stayed `disabled`; Anthropic reflection and automatic `pg_notify`-driven background consolidation were not run here.
- **No embedding model download or semantic vector recall:** `BAAI/bge-small-en-v1.5` weights were absent from local caches, so `HF_HUB_OFFLINE=1` was set. Live `cortex_query_memory` with a non-empty `query` and `temporal_point=None` was not invoked (it triggers `_prepare_memory_stores()` and `embedder.embed([query])`).
- **No `file_edit` / `git_commit` structural consolidation:** Those event types emit `CodeEntity` nodes in `ConsolidationDaemon._build_structural_reconciliations()`, which triggers `embedder.embed(...)` inside `apply_episode_reconciliations()`. They were omitted to avoid triggering a model download in offline mode.
- **No wheel build / clean-venv smoke check or benchmark run:** Those belong to separate slices of Task 17 and Task 16.
