# CortexMemory Paired 50-Turn Refactor Benchmark

This directory defines a reproducible, paired benchmark comparing a **baseline agent** (retaining its full running conversation history) against a **CortexMemory agent** (capped working window plus MCP recall and episodic recording) on a synthetic 50-turn refactoring workload.

> **Status: Live benchmark execution pending.**
> Only fake-backed unit tests and offline configuration validation (`--validate-only`) have been run in this branch. No live LLM API calls were executed, and no production repository source or secrets are included in the fixture.
> Any quantitative savings currently cited in the repository root `README.md` (e.g., ~82.2% cumulative token reduction, ~75% p95 latency reduction) are **design estimates** from `intent/memory_architecture_deep_dive.md`, not measured benchmark results.

## Directory Layout

- `benchmarks/fixture/`: Self-contained, stdlib-only `billing_ledger` synthetic repository.
  - Starts with `OrderService` depending on `LegacyTaxClient` (`legacy_tax_client.py`).
  - Target v2 engine is `RegionalTaxEngine` (`regional_tax_engine.py`), using `Decimal` and `ROUND_HALF_EVEN`.
  - Contains a repeatable `EUR` rounding error trap (`ValueError: EUR rounding requires explicit rounding mode ROUND_HALF_EVEN`).
  - Includes standing decisions (`Decimal` precision, required `idempotency_key`, structured `AuditLog`).
  - Baseline unit tests run offline via `python3 -m unittest discover -s tests -v`.
- `benchmarks/scenarios/refactor_50_turns.json`: 50 strictly ordered turns with verifiable checkpoints for:
  - Initial standing decisions (`cp_initial_decision_recorded`, turn 11)
  - Repeated error loop detection (`cp_repeated_error_detected`, turn 28)
  - Superseded dependency migration (`cp_superseded_dependency_migrated`, turn 36)
  - Revisited idempotency decision (`cp_revisited_decision_enforced`, turn 42)
  - Final functional test suite (`cp_final_functional_test`, turn 50)
- `benchmarks/run_refactor.py`: Paired runner CLI, sandboxed repo tools, MCP stdio adapter, checkpoint verifiers, paired summarizer, and sanitizer.
- `tests/unit/test_refactor_benchmark.py`: Offline fake-backed unit tests verifying scenario structure, paired reduction math, exclusion of failed/missing runs, arm alternation, workspace isolation, consolidation accounting, percentile math, and sanitization.

## Reproducible Commands

### 1. Offline verification (no Docker, no API keys)

```bash
uv run pytest tests/unit/test_refactor_benchmark.py -q
```

Validate the scenario, fixture revision hash, and protocol metadata without calling a live model:

```bash
uv run python benchmarks/run_refactor.py \
  --scenario benchmarks/scenarios/refactor_50_turns.json \
  --model MODEL \
  --repetitions 3 \
  --output benchmarks/results/validated.json \
  --validate-only
```

### 2. Live paired benchmark (requires Docker sandbox + ephemeral DB images + explicit model credentials)

Ensure Docker is running and the sandbox, PostgreSQL 16, and Neo4j 5.26 images are pulled locally (the runner fails closed if any required image or Docker daemon is unavailable, and does **not** use shared default Compose databases). Configure your chosen provider credentials (`ANTHROPIC_API_KEY` or `OPENAI_API_KEY`) plus optional consolidation settings (`CORTEX_LLM_PROVIDER`, `CORTEX_LLM_MODEL`, `CORTEX_LLM_API_KEY`).

```bash
docker pull python:3.12-slim
docker pull postgres:16-alpine
docker pull neo4j:5.26-community

uv run python benchmarks/run_refactor.py \
  --scenario benchmarks/scenarios/refactor_50_turns.json \
  --model MODEL \
  --repetitions 3 \
  --output benchmarks/results/raw_run.json \
  --sanitize-summary-out benchmarks/results/sanitized_summary.json
```

Keep raw run outputs local (do not commit raw responses, diffs, or workspace logs). Publish only sanitized aggregates in this file.

Optional reproducibility and isolation flags:
- `--provider anthropic|openai` (default: `anthropic`)
- `--consolidation-provider disabled|anthropic|openai` and `--consolidation-model ID`
- `--consolidation-settle-timeout-seconds SEC` (default: `10.0`) — bounded wait for pending session episodes to consolidate before reading final telemetry
- `--sandbox-image IMAGE` (default: `python:3.12-slim`), `--sandbox-timeout-seconds SEC` (default: `60`), `--sandbox-memory LIMIT` (default: `256m`), `--sandbox-cpus N` (default: `1.0`), `--sandbox-pids-limit N` (default: `64`)
- `--postgres-image IMAGE` (default: `postgres:16-alpine`), `--neo4j-image IMAGE` (default: `neo4j:5.26-community`), `--store-readiness-timeout-seconds SEC` (default: `60`)
- `--cache-accounting-mode inclusive|additive` (defaults: `additive` for Anthropic, `inclusive` for OpenAI)
- `--pricing-json PATH` (maps model IDs to `input_per_mtok`, `cached_input_per_mtok`, optional `cache_creation_input_per_mtok` defaulting to `input_per_mtok`, `output_per_mtok`)
- `--max-turns N` (enforces the exact same turn limit in both arms)
- `--working-window-turns 5` (matches `WorkingMemoryManager`)
- `--memory-max-tokens 2000` and `--context-budget-ceiling 2500` (matches `CortexConfig` / MCP recall cap)
- `--seed INT` and `--config-id LABEL`

## Experimental Protocol

1. **Paired Design & Arm Alternation:** Odd pairs (`pair_id` 1, 3, 5, ...) run `["baseline", "cortex"]`; even pairs (`pair_id` 2, 4, 6, ...) run `["cortex", "baseline"]`.
2. **Fresh Workspaces & Isolated Stores:** Every `(pair_id, arm)` run receives a fresh copy of `benchmarks/fixture/` and a unique `session_id` / `memory_namespace`. Each live CortexMemory arm additionally provisions fresh disposable Postgres and Neo4j Docker containers with ephemeral credentials bound to loopback ephemeral ports (initialized from `docker/postgres-init/01-schema.sql`), refuses shared default targets/passwords or reused URLs, and guarantees failure-safe container teardown in `finally` blocks.
3. **Containerized Execution (Fail Closed):** Both agent `run_tests` tool calls and all `command_exit_zero` checkpoints execute inside disposable Docker containers with `--network none`, `--read-only`, `--tmpfs /tmp:rw,noexec,nosuid,size=64m`, `--cap-drop ALL`, `--security-opt no-new-privileges`, `--ipc none`, non-root `--user 65534:65534`, bounded memory/CPUs/PIDs, a fixture-only `:ro` bind mount, minimal host env (no inherited API or DB secrets), and explicit timeout with forced container removal. Host execution is disabled and fails closed if Docker or the sandbox image is unavailable.
4. **Identical Conditions:** Both arms receive identical repo tools (`list_files`, `read_file`, `write_file`, `edit_file`, `search_text`, `run_tests`, sandboxed to the run workspace), identical scripted prompts in the exact same order, identical model ID, temperature (`0.0`), max output tokens, timeout, and turn limit.
5. **History Difference Under Test:**
   - **Baseline:** retains full running turn history.
   - **CortexMemory:** retains the documented working window (last 5 turns) plus MCP recall (`cortex_query_memory`), logs episodes (`cortex_record_event`), updates scratchpad (`cortex_update_scratchpad`), checks error loops (`cortex_check_error_loop`), and invokes consolidation (`cortex_force_consolidation`) at scenario checkpoints.
6. **MCP Compatibility & Child Isolation:** `StdioMcpMemoryClient` spawns the MCP child with `cwd` set to a fresh isolated empty temporary directory (cleaned up on `close()` and on failed `connect()`) so relative `.env` files in the checkout are never loaded by `CortexConfig`, while preserving real module imports via the configured environment/install (relative `PYTHONPATH` and `VIRTUAL_ENV` entries are absolutized against the launcher `cwd`). Only `PATH`, `HOME`, `LANG`, `LC_ALL`, `TMPDIR`, `PYTHONPATH`, and `VIRTUAL_ENV` are allowlisted from the host environment. The following `CORTEX_*` settings are explicitly pinned by `build_isolated_mcp_env`:
   - Store isolation: `CORTEX_POSTGRES_URL`, `CORTEX_NEO4J_URI`, `CORTEX_NEO4J_USER`, `CORTEX_NEO4J_PASSWORD` (bound to the arm's disposable stores).
   - Reflection/LLM config: `CORTEX_LLM_PROVIDER` (declared `--consolidation-provider`, or `"disabled"`), `CORTEX_LLM_MODEL` (declared `--consolidation-model`, or `""` when disabled/unset), `CORTEX_LLM_API_KEY` (explicit `CORTEX_LLM_API_KEY` when enabled, or `""` when disabled/unset).
   - Host `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, checkout `.env`, and ambient `CORTEX_*` variables are excluded, so unpinned `CortexConfig` fields use their declared defaults (`working_memory_token_cap=4000`, `context_budget_ceiling=2500`, `embedding_model="BAAI/bge-small-en-v1.5"`, `embedding_dimension=384`, `rrf_k=60`, `weight_vector=1.0`, `weight_graph=1.2`, `weight_episodic=0.8`).
   - At initialization, the client inspects the connected server's tool schemas and resource definitions, passes optional post-integration arguments (`temporal_point` on `cortex_query_memory`, `session_id` on `cortex_force_consolidation`) when supported, and reads final process-scoped consolidation telemetry from the read-only `cortex://telemetry/consolidation/{session_id}` (or `cortex://telemetry/consolidation`) MCP resource when exposed.
7. **Cold-Start Labeling:** The first run of each arm is labeled `cold_start: true` (and `cold_start: true` on turn 1). Subsequent pairs are labeled `cold_start: false`.

## Metric Definitions

All definitions are embedded verbatim in every output JSON under `definitions` and apply identically to both arms:

- **Percentile Method:** `linear_interpolation_r7` (NIST/R type 7 linear interpolation over sorted observations). Returns `null` when no observations exist.
- **Cache Accounting Mode:**
  - `inclusive` (e.g., OpenAI): `input_tokens` is provider-reported total prompt tokens including cached tokens; `cache_read_input_tokens` is reported separately as a subset.
  - `additive` (e.g., Anthropic): `input_tokens` is provider-reported uncached prompt tokens; effective prompt tokens equal `input_tokens + cache_read_input_tokens + cache_creation_input_tokens`. If cache reporting differs asymmetrically between arms in a pair, the pair is excluded with `asymmetric_cache_accounting`.
- **Consolidation Usage & Telemetry Completeness:** Recorded separately under `consolidation` (`model`, `provider`, `telemetry_status`, `telemetry_source`, `automatic_calls_tracked`, `automatic_calls`, `manual_calls`, `input_tokens`, `output_tokens`, `cache_read_input_tokens`, `cache_creation_input_tokens`, `manual_input_tokens`, `manual_output_tokens`, `automatic_input_tokens`, `automatic_output_tokens`, `events_consolidated`, `graph_mutations`, `calls`, `failed_calls`, `batch_failures`, `usage_unavailable_calls`, `in_flight_calls`, `pending_episodes`, `settled`, `latency_ms`, `cost_usd`, `incomplete_reasons`). When the MCP server exposes the read-only `cortex://telemetry/consolidation` resource (no payloads or secrets), the harness polls boundedly for session settlement (`pending_episodes == 0`, `in_flight_calls == 0`, `settled == true`) and applies the final process-scoped counters without double counting manual `cortex_force_consolidation` tool data. Legacy servers without the resource, unavailable provider usage, consolidation/batch failures, or unsettled pending episodes remain explicitly marked `unconfirmed` or `incomplete` with unknown totals kept `null` (never coerced to `0`), and `consolidation_cost_complete` is `false`. Reflection cache accounting mode is derived independently from the reflection provider (`anthropic` -> `additive`, `openai` -> `inclusive`, otherwise falling back to the main arm's `cache_accounting_mode`) and recorded under `pair_comparisons[].consolidation_cache_accounting_mode`. Both `hot_path_input_token_reduction_pct` (turn prompts only) and `input_token_reduction_pct` (including consolidation input tokens) are reported. USD cost accounting via `--pricing-json` supports `input_per_mtok`, `cached_input_per_mtok` (defaults to `input_per_mtok`), `cache_creation_input_per_mtok` (defaults to `input_per_mtok`), and `output_per_mtok`.
- **Latency Metrics:**
  - `ttft_ms`: monotonic wall-clock ms from request dispatch to first streamed token (`null` when non-streaming or unobserved).
  - `latency_ms`: monotonic wall-clock ms from turn dispatch to turn completion including in-turn repo tool calls.
  - `event_ingestion_latency_ms`: wall-clock ms for `cortex_record_event` (CortexMemory arm).
  - `memory_query_latency_ms`: wall-clock ms for `cortex_query_memory` (CortexMemory arm).
- **Exclusion Policy:** A pair is marked `comparable: false` with explicit `exclusion_reasons` (and excluded from reduction aggregates) if either arm is missing, failed, incomplete, has any failed turn, lacks `input_tokens`, has asymmetric cache reporting (`additive` mode), or has incomplete/unconfirmed consolidation telemetry (including untracked automatic calls or missing token counts). Failed and missing runs are never coerced to zero tokens or presented as gains.

## Sanitized Aggregate Results

| Metric | Value | Notes |
| --- | --- | --- |
| Status | **Pending live execution** | Harness, fixture, scenario, and fake-backed tests implemented only |
| Model / Config ID | Pending | Supply via `--model` and `--config-id` |
| Consolidation Model / Provider | Pending | Supply via `--consolidation-model` and `--consolidation-provider` |
| Fixture Revision (SHA-256) | Computed at runtime | Stored under `metadata.fixture_revision` |
| Repetitions (Matched Pairs) | Pending (default `3`) | Alternate arm order across pairs |
| Percentile Method | `linear_interpolation_r7` | Shared across all latency summaries |
| Baseline vs. CortexMemory Input Tokens | Pending | Report hot-path and total-with-consolidation separately |
| Turn Latency p50 / p95 | Pending | End-to-end wall-clock ms |
| TTFT p50 / p95 | Pending | Reported when streaming exposes first token |
| Event Ingestion Latency p50 / p95 | Pending | `cortex_record_event` wall-clock ms |
| Checkpoint Pass Rates | Pending | Reported overall and per category |
| Failed / Excluded Pairs | Pending | Must be reported alongside any aggregates |
