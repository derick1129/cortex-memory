# CortexMemory Hybrid Retrieval Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make MCP recall use query text, episodic evidence, graph validity, and working memory within the configured token cap.

**Architecture:** Index graph facts with local embeddings during consolidation. A retrieval engine gathers ranked results from the two Neo4j vector indexes, graph traversal, and PostgreSQL, then reuses reciprocal rank fusion and the token budgeter.

**Tech Stack:** Python 3.12+, uv, FastEmbed, Neo4j 5.26, asyncpg, tiktoken, FastMCP, pytest.

**Spec:** [Design §§3.3, 5, 6.2](../specs/2026-09-14-cortex-memory-design.md#5-retrieval-reciprocal-rank-fusion-rrf--token-budgeter). Execute after [Tasks 10–12](2026-12-30-cortex-memory-consolidation.md).

## Global Constraints

- Search both vector indexes and select the top 15 combined vector candidates. Traverse graph dependencies at most two hops.
- Use RRF `k=60` and default weights vector `1.0`, graph `1.2`, episodic `0.8`.
- Use `valid_from <= point < valid_to` for closed intervals, with null `valid_to` meaning open. Default to current time and apply the same rules to explicit historical timestamps.
- Keep the existing `query`, `session_id`, `target_entity`, and `max_tokens` MCP arguments. Add optional `temporal_point`. Default output budget is 2,000 tokens with a hard ceiling of 2,500.
- Preserve existing fact data and preserve other MCP tool contracts.

## Review Focus

- Existing indexes with the old dimension are upgraded without dropping graph facts (Task 13).
- Existing nodes with missing or stale vectors become searchable (Task 13).
- An edge is present at its start time and absent at its end time (Task 14).
- Repeated paths or hits contribute at most once per modality (Task 14).
- Dense Unicode content and Markdown headings fit inside the actual token budget (Task 14).

## File Structure

- `src/cortex/engine/embeddings.py` owns embedding generation and model metadata.
- `src/cortex/storage/neo4j_store.py` owns vector indexes, backfill, vector queries, and traversal.
- `src/cortex/storage/postgres_store.py` owns episodic lookup.
- `src/cortex/engine/retrieval.py` coordinates retrieval and ranking.
- `src/cortex/engine/token_budgeter.py` measures rendered output. `src/cortex/mcp/server.py` delegates to the retrieval engine.

---

### Task 13: Generate, store, and backfill searchable vectors

**Files:** Create `src/cortex/engine/embeddings.py` and `tests/unit/test_embeddings.py`. Modify `src/cortex/config.py`, `src/cortex/storage/neo4j_store.py`, `src/cortex/engine/consolidation_daemon.py`, `src/cortex/mcp/server.py`, and `README.md`. Extend `tests/integration/test_consolidation_storage.py`.

**Interfaces:** Async `Embedder.embed(texts: Sequence[str]) -> list[list[float]]` returns vectors in input order. It exposes `model_name: str` and `dimension: int`. Async `Neo4jGraphStore.backfill_embeddings(embedder: Embedder, batch_size: int = 100) -> int` returns the number updated.

- [ ] **Write failing tests.** In `test_embedder_returns_aligned_vectors`, assert two inputs return two ordered vectors and the default `BAAI/bge-small-en-v1.5` dimension is 384. Assert a wrong dimension fails before a graph write. In `test_backfill_upgrades_legacy_index`, create an old 1536-dimension index and an unembedded node, then assert the node survives, both indexes use 384, the old node is found, and a second backfill updates zero rows.
- [ ] **Run the tests.** Run `CORTEX_RUN_INTEGRATION=1 uv run pytest tests/unit/test_embeddings.py tests/integration/test_consolidation_storage.py -q` with the Compose stores running. Expect failures for missing embedding and upgrade logic. Use deterministic embedding fakes in tests.
- [ ] **Implement local embeddings.** Lazy-load FastEmbed and offload synchronous inference from the event loop. Share the configured embedder between consolidation and queries. Derive dimensions from the model and fail clearly if an explicit dimension override differs. Embed node names plus stable text fields used for recall, including a decision's content. On UPDATE, embed the effective merged content and persist vectors and model name in the graph transaction.
- [ ] **Implement index upgrade and backfill.** Inspect index settings before creating indexes. Serialize upgrades at startup with a PostgreSQL advisory lock for this deployment. Rebuild only the two Cortex vector indexes when dimensions differ, wait for them to become online, and backfill missing vectors or vectors from a different model using bounded batches. Protect backfill writes from overwriting newer node content by matching the source content at write time. Document first run model download and index rebuild.
- [ ] **Verify and commit.** Rerun the Task 13 test command and expect all selected tests to pass. Commit as `feat(storage): embed and index graph facts for semantic recall`.

### Task 14: Fuse recall results and enforce the context budget

**Files:** Create `src/cortex/engine/retrieval.py` and `tests/unit/test_retrieval.py`. Modify `src/cortex/storage/neo4j_store.py`, `src/cortex/storage/postgres_store.py`, `src/cortex/engine/token_budgeter.py`, and `src/cortex/mcp/server.py`. Extend `tests/unit/test_token_budgeter.py` and `tests/unit/test_mcp_tools.py`.

**Interfaces:** Async `MemoryRetriever.query(query: str, session_id: str | None = None, target_entity: str | None = None, max_tokens: int = 2000, temporal_point: datetime | None = None) -> str`. Async `PostgresEpisodicStore.find_related_failures(query_hash: str, target_entity: str | None, temporal_point: datetime, limit: int = 15) -> list[dict[str, Any]]`. Retain `TokenBudgeter.pack(items: list[dict[str, str]]) -> str`.

- [ ] **Write failing retrieval tests.** In `test_query_fuses_modalities`, use vector results `[A, B]` and graph results `[B, B, A]`. Assert B ranks above A, appears once, and a related past failure is present. Assert the query text reaches the embedder and an exact error hash reaches PostgreSQL. In `test_query_applies_temporal_bounds`, assert an edge valid at 12:00 appears at 12:00 and disappears at 13:00. Assert a failure after the requested point is excluded. In `test_rendered_context_obeys_hard_cap`, ask for 10,000 tokens with dense Unicode input and assert the fully rendered output encodes to at most 2,500 tokens. Add cases for a tiny budget, an empty result, and an offset-free timestamp.
- [ ] **Run the tests.** Run `uv run pytest tests/unit/test_retrieval.py tests/unit/test_token_budgeter.py tests/unit/test_mcp_tools.py -q`. Expect failures for missing modality wiring and the approximate cap.
- [ ] **Implement storage lookups.** Query both entity and decision indexes and merge by score with a stable tie-break. Scope graph traversal to dependency relationships from the spec, filter every hop using the requested instant, and expose edge context. Query PostgreSQL for failed episodes at or before the instant matching either the query hash or target entity. Rank exact hash matches first, then time and event ID. Return stored evidence for remedies when available.
- [ ] **Implement retrieval and MCP routing.** Use label plus ID as the graph/vector identity and UUID for an episodic hit. Deduplicate each modality before calling `fuse_reciprocal_ranks`. Render ranked facts into architectural constraints, dependencies, and past remedies. Include the session scratchpad only for current-time queries, since it holds live state. Document that vector hits represent current node content. For explicit historical queries, omit those current snapshots and use temporally verified graph and episodic evidence. Require an explicit timezone for supplied ISO 8601 instants.
- [ ] **Implement exact packing.** Count the final Markdown with a fixed `tiktoken` encoding (`cl100k_base`), including headers and separators. Clamp the requested budget to the lower of the configured cap and 2,500. Reject nonpositive requests. Trim an oversized selected section to fit and count the empty-result message against the same budget.
- [ ] **Verify and commit.** Rerun the Task 14 command and expect all selected tests to pass. Commit as `feat(mcp): retrieve and rank memory across storage tiers`.

Continue with [verification and benchmarks](2026-12-30-cortex-memory-verification.md).
