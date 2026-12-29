# CortexMemory

> **Bi-Temporal, 4-Tier Hybrid Cognitive Memory Engine for Autonomous Coding Agents**

CortexMemory provides external cognitive memory for AI coding assistants via the **Model Context Protocol (MCP)**. It keeps a bounded scratchpad, records past work, and retrieves relevant decisions and dependencies across sessions.

The engine runs **100% locally on your machine** using Docker (PostgreSQL 16 + Neo4j 5.26) and local vector embeddings.

---

## Architecture Overview

![CortexMemory Architecture](intent/cortexmemory_neo4j_postgres_1788856579091.jpg)

CortexMemory separates memory into **4 distinct tiers** coordinated across two asynchronous pathways:

### The Dual Pathways
1. **The Hot Path:**
   - Every tool call, error, and diff is logged non-blockingly to **PostgreSQL (Tier 2)**.
   - When the agent queries memory, the **Cognitive Memory Router** blends active scratchpad state (Tier 1), dense vector retrieval (Tier 3), and bi-temporal graph traversals (Tier 4) via **Reciprocal Rank Fusion (RRF)**:
     $$RRF(d) = \sum_{m \in \{\text{vector}, \text{graph}, \text{episodic}\}} \frac{w_m}{k + \text{rank}_m(d)}$$
   - A **Token Budgeter** packs the top ranked facts into a lean Markdown injection capped at 2,500 tokens.

2. **The Sleep-Cycle Consolidation Path (Background Reflection):**
   - An `AFTER INSERT` trigger on PostgreSQL fires `pg_notify('new_episode_channel')`.
   - With reflection enabled, the daemon wakes on notifications or a 30 second fallback and claims unconsolidated batches using `SELECT ... FOR UPDATE SKIP LOCKED`.
   - It distills raw events through the configured Anthropic reflection model into **4 atomic operations**:
     - `ADD`: Inserts a new entity or dependency edge (`valid_from = episode.valid_time, valid_to = null`).
     - `UPDATE`: Refreshes properties or bumps confidence scores.
     - `DELETE`: Sets `valid_to = episode.valid_time` on superseded relationships (soft invalidation).
     - `NOOP`: Discards transient noise (e.g. `ls`, exploratory file reads).
   - Updates are committed to Neo4j, and episodes are marked `consolidated = true`.

---

## 🧠 The Memory Hierarchy & Engine Philosophy

### Why Flat Context & Naive Vector RAG Fail

| Approach | How It Operates | Core Failure Mode |
| :--- | :--- | :--- |
| **Flat Context Accumulation** | Piles raw turns and tool outputs into a single prompt window. | Linear context growth ($O(N)$) triggers lossy compaction at ~160k tokens, causing **compaction amnesia** and repetitive error spirals. |
| **Naive Vector RAG** | Indexes code snippets into a flat vector database (Pinecone, Chroma). | **Temporal Blindness:** Outdated code often matches queries with high similarity, causing hallucinations. Cannot resolve multi-hop graph dependencies or detect error loops. |

---

### The 4-Tier Memory Hierarchy (Computer Architecture Analogy)

CortexMemory maps cognitive memory to computer storage tiers (Registers $\rightarrow$ SSD WAL $\rightarrow$ Inverted Index $\rightarrow$ Relational Topology):

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  Tier 1: Working Memory (RAM / L1 Cache)                                    │
│  - Engine: In-Memory / Python dictionary (Strict 4,000 token ceiling)       │
│  - Role: Active goal, current debugging hypothesis, transient scratchpad   │
│  - Benefit: Sub-millisecond prompt focus; prevents task drift               │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │ (Async Log & Action Stream)
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  Tier 2: Episodic Store (Write-Ahead Log / SSD)                             │
│  - Engine: PostgreSQL 16 (JSONB, GIN Indexing, SHA-256 Hashes)              │
│  - Role: Append-only audit trail of every tool execution, diff, and output  │
│  - Benefit: Lossless auditability; instant repetitive error detection via   │
│             SHA-256 hash match; zero-polling pg_notify triggers             │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │ (Background Sleep-Cycle Consolidation)
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  Tier 3: Semantic Store (Fast Inverted Search Index)                        │
│  - Engine: Neo4j Native Lucene Vector Index (384-dim Cosine Similarity )    │
│  - Role: Dense vector embeddings of entities, patterns, and decisions       │
│  - Benefit: Conceptual discovery when exact symbol names are unknown        │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │ (Unified in Neo4j)
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  Tier 4: Knowledge Graph (Bi-Temporal Relational Topology)                  │
│  - Engine: Neo4j Bi-Temporal Property Graph                                 │
│  - Role: Code entities and edges with [valid_from, valid_to] intervals      │
│  - Benefit: Multi-hop dependency traversal; deterministic temporal          │
│             disambiguation (valid_to IS NULL = active, non-null = obsolete) │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

### Benchmark Protocol

The [50-turn refactor benchmark](benchmarks/README.md) compares a baseline agent with CortexMemory. It records token use, latency, and task checkpoints across paired runs. Live results are pending. The figures in the [original workload model](intent/memory_architecture_deep_dive.md#b-numerical-scenario-50-turn-complex-refactoring-task) are design estimates.

---

## Key Use Cases

### 1. Halting Repetitive Debugging Loops
* **Scenario:** An agent encounters an environment or test error, attempts a fix that fails, and later repeats the exact same attempt because previous command outputs rolled off context.
* **Cortex Action:** Every error is indexed with a canonical SHA-256 hash in Tier 2. When the same failure repeats, Cortex flags `repetitive_loop_detected: true` with the occurrence count, instructing the agent to change approach immediately.

### 2. Temporal Disambiguation During Refactors
* **Scenario:** A project migrates from REST to tRPC. An agent reading older commits or documentation attempts to generate obsolete REST endpoints.
* **Cortex Action:** Consolidation marks obsolete relationships with `valid_to = datetime()`. Cypher queries filter `WHERE valid_to IS NULL`, ensuring only currently active architecture conventions are supplied to the prompt.

---

## Quickstart & Setup

### 1. Launch Infrastructure
Starts PostgreSQL 16 and Neo4j 5.26 with pre-configured schemas and APOC plugins:
```bash
docker compose -f docker/docker-compose.yml up -d
```
- **PostgreSQL:** `localhost:5432` (`user: cortex`, `db: cortex_memory`)
- **Neo4j Browser:** [http://localhost:7474](http://localhost:7474) (`user: neo4j`, `pass: cortex_secure_password`)

### 2. Install & Verify
```bash
uv sync
uv run pytest tests/unit -q
```
To verify automatic consolidation and recall with disposable PostgreSQL and Neo4j instances, initialize PostgreSQL with `docker/postgres-init/01-schema.sql`. Set `CORTEX_TEST_POSTGRES_URL`, `CORTEX_TEST_NEO4J_URI`, `CORTEX_TEST_NEO4J_USER`, and `CORTEX_TEST_NEO4J_PASSWORD` to point to those instances, then run:

```bash
CORTEX_RUN_INTEGRATION=1 uv run pytest tests/integration/test_mcp_memory.py -q
```

---

### Enable background reflection

Set `CORTEX_LLM_PROVIDER=anthropic`, `CORTEX_LLM_MODEL` to the model you want to use, and `CORTEX_LLM_API_KEY` before starting the MCP server. This opts in to sending recorded episode payloads, which can contain source code and tool output, to Anthropic. With reflection disabled, the manual consolidation tool can still record file and commit entities.

### Upgrade existing vector indexes

The first semantic query, manual consolidation, or startup with reflection enabled checks the two CortexMemory vector indexes. If their settings differ from the configured model, CortexMemory rebuilds those indexes and backfills missing or stale vectors while preserving graph facts. The default local model uses 384 dimensions and downloads its weights on first use if they are absent from the cache.

## Agent Integration (FastMCP)

CortexMemory implements the **Model Context Protocol (MCP)**, connecting directly to **Claude Code**, **Cursor**, **Windsurf**, and **Antigravity**.

### Client Configuration (`~/.claude.json` or `cursor.json`)
```json
{
  "mcpServers": {
    "cortex-memory": {
      "command": "uv",
      "args": [
        "--directory",
        "/absolute/path/to/cortex-memory",
        "run",
        "python",
        "-m",
        "cortex.mcp.server"
      ]
    }
  }
}
```

### Available MCP Tools

| Tool Name | Description | Key Parameters |
| :--- | :--- | :--- |
| `cortex_record_event` | Ingests a tool run, prompt, git commit, or error into Tier 2. | `session_id`, `turn_index`, `event_type`, `payload`, `outcome_status` |
| `cortex_query_memory` | Hybrid RRF retrieval returning synthesized, token-budgeted context. | `query`, `session_id`, `target_entity`, `max_tokens`, `temporal_point` |
| `cortex_check_error_loop` | Checks if a stack trace or error has occurred previously. | `session_id`, `error_output` |
| `cortex_update_scratchpad` | Sets active goal and hypothesis in Tier 1 Working Memory. | `session_id`, `active_goal`, `current_hypothesis`, `notes` |
| `cortex_inspect_graph` | Traverses active dependencies for a file or function in Neo4j. | `entity_id` |
| `cortex_force_consolidation` | Triggers background sleep-cycle distillation on demand. | `limit`, `session_id` |

---

## Example Usage

### 1. Ingesting Events & Detecting Loops
```python
# Agent logs a test failure
response = await cortex_record_event(
    session_id="session_01",
    turn_index=12,
    event_type="test_failure",
    payload={"stderr": "AssertionError: 401 != 200 at auth.test.ts:45"},
    outcome_status="FAILED",
    target_entity="src/auth/jwt.ts"
)

# Output:
# {
#   "event_id": "c71a39...",
#   "content_hash": "8ea6c75...",
#   "repetitive_loop_detected": true,
#   "occurrence_count": 2
# }
```

### 2. Querying Memory for Synthesized Context
```python
# Agent queries relevant architectural facts before editing
context = await cortex_query_memory(
    query="How is authentication validated in API routes?",
    target_entity="src/api/routes.ts",
    max_tokens=1500
)

# Injected Context:
# ### Active Working Scratchpad
# **Active Goal:** Migrate from REST to tRPC
# 
# ### Graph Dependencies
# - src/auth/session.ts (depth 1) [USES_PROTOCOL: tRPC]
# - src/models/user.ts (depth 2)
```

---

## License

Apache 2.0
