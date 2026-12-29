# CortexMemory Verification and Benchmarks Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Verify the complete memory loop, measure its behavior on a repeatable coding workload, and bring public documentation in line with the results.

**Architecture:** Keep deterministic integration tests separate from agent benchmarks. Integration tests exercise the real MCP interface and both stores with local doubles for the models. The benchmark runs paired agent sessions in isolated fixture checkouts and records the quality and cost of both arms.

**Tech Stack:** Python 3.12+, uv, pytest, Docker Compose, FastMCP, PostgreSQL 16, Neo4j 5.26.

**Spec:** [Design §§4–8](../specs/2026-09-14-cortex-memory-design.md#4-async-sleep-cycle-consolidation-daemon), [50-turn scenario](../../../intent/memory_architecture_deep_dive.md#b-numerical-scenario-50-turn-complex-refactoring-task), and [project analysis](../../../intent/cortex-memory-analysis.md#5-honest-overall-assessment). Execute after [Tasks 13–14](2026-12-30-cortex-memory-hybrid-retrieval.md).

## Global Constraints

- Reuse the Compose topology. Keep unit tests runnable without Docker, API keys, or model downloads.
- Use an isolated benchmark fixture, the same model and settings in each arm, and the same scripted prompts in the same order.
- Report provider-reported tokens and measured wall-clock times. Report task quality and any incomplete or failed runs alongside cost.
- Store reproducible commands and sanitized outputs. Publish external artifacts and packages only with separate authorization.

## Review Focus

- The integration test requires the automatic listener to run (Task 15).
- The same refactor produces different valid answers before and after a change (Task 15).
- A failed arm or missing token sample cannot be presented as a gain (Task 16).
- Cache and latency definitions do not differ silently between arms (Task 16).
- The wheel installs independently of the source tree and exposes the documented MCP entry point (Task 17).

## File Structure

- `tests/integration/test_mcp_memory.py` owns the full MCP/storage acceptance test.
- `benchmarks/scenarios/refactor_50_turns.json` defines prompts and checkpoints. `benchmarks/fixture/` contains the synthetic repo.
- `benchmarks/run_refactor.py` runs the paired workload. `benchmarks/README.md` holds the protocol and results.
- `README.md` holds measured user-facing claims and setup instructions.

---

### Task 15: Verify ingestion, automatic consolidation, and recall through MCP

**Files:** Create `tests/integration/test_mcp_memory.py`. Modify `README.md` and, if needed for fixtures, `src/cortex/mcp/server.py`.

**Interfaces:** The server factory accepts keyword-only `reflection_provider: ReflectionProvider | None = None` and `embedder: Embedder | None = None` overrides for a test MCP session. Production starts from the settings when the overrides are omitted. Use the MCP client to initialize and call the registered tools with the real server lifespan.

- [ ] **Write the acceptance test.** In `test_record_event_is_automatically_recalled`, use unique session and entity IDs, record a failed attempt, add dependency A→B, and record the refactor to A→C. Use deterministic model and embedding fixtures. Wait up to 10 seconds for PostgreSQL completion without calling the manual consolidation tool. Assert all episodes are completed and current recall contains C while the explicit historical query contains B. Assert recall also surfaces the relevant stored failure and meets the token cap. Clean up only fixture-owned records.
- [ ] **Run the new test against both stores.** Run `docker compose -f docker/docker-compose.yml up -d`, then `CORTEX_RUN_INTEGRATION=1 uv run pytest tests/integration/test_mcp_memory.py -q`. It may pass if prior tasks already provide all wiring. Disable the worker in the fixture once and confirm the test fails at the consolidation deadline, then restore it.
- [ ] **Wire any missing acceptance test hooks.** Keep model injection at the factory boundary and use the existing transport. Document the Compose command and integration opt-in.
- [ ] **Verify and commit.** Run `CORTEX_RUN_INTEGRATION=1 uv run pytest tests/integration -q` and `uv run pytest tests/unit -q`. Expect both commands to pass. Commit as `test(mcp): verify the memory pipeline against both stores`.

### Task 16: Run a paired 50-turn refactor benchmark

**Files:** Create `benchmarks/scenarios/refactor_50_turns.json`, `benchmarks/fixture/`, `benchmarks/run_refactor.py`, `benchmarks/README.md`, and `tests/unit/test_refactor_benchmark.py`. Modify `README.md`.

**Interfaces:** `uv run python benchmarks/run_refactor.py --scenario benchmarks/scenarios/refactor_50_turns.json --model MODEL --repetitions 3 --output RESULTS.json`. Each turn records the arm, pair ID, turn, success, input/output/cache token counts when available, time to first token when observed, end-to-end latency, and assertion outcomes. Record consolidation model usage separately and include it in CortexMemory's total cost.

- [ ] **Write failing harness tests.** In `test_summary_uses_paired_runs`, use a fake agent that produces 100 baseline and 80 CortexMemory input tokens for a matched sample and assert a 20% reduction. Assert failed or missing runs are visible and yield no comparison for that pair. In `test_scenario_has_fifty_turns_and_verifiable_checkpoints`, assert 50 ordered turns and checkpoints for a superseded dependency, a repeated error, and a final functional test.
- [ ] **Run the harness tests.** Run `uv run pytest tests/unit/test_refactor_benchmark.py -q`. Expect failures for the missing harness and scenario.
- [ ] **Implement the fixture and protocol.** Define a synthetic refactor that revisits earlier decisions, changes a dependency, and encounters a repeatable failure. Use fresh fixture workspaces and fresh memory namespaces per run. Alternate arm order across pairs. Give both agents identical repo tools, prompts, model settings, and turn limits. The baseline retains its running history; the CortexMemory arm uses the documented working window plus MCP recall and records the relevant episodes. Label cold starts and report cache counts when the provider exposes them.
- [ ] **Run and report.** Run the fake-backed unit tests, then run the CLI with a configured model. Report cumulative tokens, turn latency p50/p95, event ingestion latency, checkpoint pass rates, and run failures. Include model/configuration IDs, fixture revision, repetition count, and the percentile method. Keep raw run data local and publish sanitized aggregates in `benchmarks/README.md`. Replace the README's existing “measured” numbers with actual results. If model access blocks the measurement, label prior estimates as estimates or remove them and record that benchmark execution is pending.
- [ ] **Verify and commit.** Check the checked-in summary against the harness output and ensure failures and missing metrics are visible. Commit the harness and docs as `perf: add reproducible CortexMemory refactor benchmark`.

### Task 17: Use CortexMemory on its own repo and prepare a release candidate

**Files:** Modify `README.md` and `benchmarks/README.md`. Add `docs/dogfood-session.md`. Update packaging metadata in `pyproject.toml` only if the wheel smoke check identifies a packaging defect.

**Interfaces:** Use the existing MCP setup and the documented `python -m cortex.mcp.server` entry point.

- [ ] **Run one real maintenance session.** Use CortexMemory while investigating or making an authorized change in this repository. Record a goal, a failed attempt or decision, the later recall request, and whether the answer matched repository evidence. Use a sanitized transcript excerpt. Record misses and needed fixes with a reproduction.
- [ ] **Build a release candidate.** Run `uv build`. Install the resulting wheel in a fresh virtual environment outside the repository and smoke-check MCP initialization and tool listing over stdio. Check that the quickstart, provider opt-in, model download, and benchmark reproduction instructions work from a clean setup.
- [ ] **Record release readiness and commit.** Document the dogfood result and any issue that blocks release. Commit as `docs: record dogfood results and package verification`. Public distribution to PyPI or GitHub is a separate release action once authorized.
