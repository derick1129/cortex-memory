from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

PERCENTILE_METHOD = "linear_interpolation_r7"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENARIO_PATH = REPO_ROOT / "benchmarks" / "scenarios" / "refactor_50_turns.json"
DEFAULT_FIXTURE_DIR = REPO_ROOT / "benchmarks" / "fixture"
VALID_EVENT_TYPES = {"tool_call", "user_prompt", "git_commit", "test_failure", "file_edit"}
VALID_OUTCOME_STATUSES = {"SUCCESS", "FAILED", "PENDING"}
IGNORE_PATTERNS = shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc", ".git", ".venv")

REPO_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "list_files",
        "description": "List relative file paths inside the isolated benchmark workspace.",
        "input_schema": {
            "type": "object",
            "properties": {"subdir": {"type": "string", "default": "."}},
        },
    },
    {
        "name": "read_file",
        "description": "Read UTF-8 text from a file inside the isolated benchmark workspace.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write UTF-8 text to a file inside the isolated benchmark workspace.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
        },
    },
    {
        "name": "edit_file",
        "description": "Replace an exact target string inside a file in the workspace.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "target": {"type": "string"},
                "replacement": {"type": "string"},
            },
            "required": ["path", "target", "replacement"],
        },
    },
    {
        "name": "search_text",
        "description": "Search for a literal substring across workspace text files.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
    {
        "name": "run_tests",
        "description": "Run the fixture unittest suite inside the isolated workspace.",
        "input_schema": {"type": "object", "properties": {}},
    },
]


def _canonical_error_hash(raw_text: str) -> str:
    try:
        from cortex.core.hashing import compute_content_hash

        return compute_content_hash(raw_text)
    except Exception:
        normalized = re.sub(r"0x[0-9a-fA-F]+", "0xADDR", raw_text.strip())
        normalized = re.sub(r"\s+", " ", normalized)
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_workspace_path(workspace: Path, relative_path: str) -> Path:
    root = workspace.resolve()
    candidate = (root / relative_path).resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError(f"Path escapes isolated workspace: {relative_path}")
    return candidate


def execute_repo_tool(workspace: Path, tool_name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Execute one of the shared, workspace-sandboxed repo tools."""
    if tool_name == "list_files":
        subdir = str(arguments.get("subdir", "."))
        base = _resolve_workspace_path(workspace, subdir)
        if not base.exists():
            return {"ok": False, "error": f"Directory not found: {subdir}"}
        files = sorted(
            str(p.relative_to(workspace.resolve()))
            for p in base.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts
        )
        return {"ok": True, "files": files}

    if tool_name == "read_file":
        rel = str(arguments["path"])
        target = _resolve_workspace_path(workspace, rel)
        if not target.is_file():
            return {"ok": False, "error": f"File not found: {rel}"}
        return {"ok": True, "path": rel, "content": target.read_text(encoding="utf-8")}

    if tool_name == "write_file":
        rel = str(arguments["path"])
        target = _resolve_workspace_path(workspace, rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(arguments["content"]), encoding="utf-8")
        return {"ok": True, "path": rel}

    if tool_name == "edit_file":
        rel = str(arguments["path"])
        needle = str(arguments["target"])
        replacement = str(arguments["replacement"])
        target = _resolve_workspace_path(workspace, rel)
        if not target.is_file():
            return {"ok": False, "error": f"File not found: {rel}"}
        content = target.read_text(encoding="utf-8")
        if needle not in content:
            return {"ok": False, "error": f"Target string not found in {rel}"}
        target.write_text(content.replace(needle, replacement, 1), encoding="utf-8")
        return {"ok": True, "path": rel}

    if tool_name == "search_text":
        query = str(arguments["query"])
        matches: list[dict[str, Any]] = []
        for path in sorted(workspace.resolve().rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or ".pytest_cache" in path.parts:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for idx, line in enumerate(text.splitlines(), start=1):
                if query in line:
                    matches.append(
                        {
                            "path": str(path.relative_to(workspace.resolve())),
                            "line": idx,
                            "text": line.strip(),
                        }
                    )
        return {"ok": True, "matches": matches[:100]}

    if tool_name == "run_tests":
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=workspace,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }

    return {"ok": False, "error": f"Unknown repo tool: {tool_name}"}


@dataclass
class AgentTurnRequest:
    arm: str
    pair_id: int
    turn: int
    prompt: str
    workspace_path: str
    memory_namespace: str
    history: list[dict[str, str]]
    injected_memory: str
    tools: list[dict[str, Any]]
    model: str
    max_tokens: int = 2048
    temperature: float = 0.0
    timeout_seconds: float = 120.0
    canonical_error: str | None = None


@dataclass
class AgentTurnResponse:
    success: bool
    response_text: str = ""
    error: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    ttft_ms: float | None = None
    latency_ms: float | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


class AgentAdapter(Protocol):
    async def run_turn(self, request: AgentTurnRequest) -> AgentTurnResponse: ...


class MemoryClient(Protocol):
    async def connect(self) -> None: ...
    async def close(self) -> None: ...
    async def record_event(
        self,
        session_id: str,
        turn_index: int,
        event_type: str,
        payload: dict[str, Any],
        outcome_status: str,
        target_entity: str | None = None,
    ) -> dict[str, Any]: ...
    async def check_error_loop(self, session_id: str, error_output: str) -> dict[str, Any]: ...
    async def update_scratchpad(
        self,
        session_id: str,
        active_goal: str | None = None,
        current_hypothesis: str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]: ...
    async def query_memory(
        self,
        query: str,
        session_id: str | None = None,
        target_entity: str | None = None,
        max_tokens: int = 2000,
        temporal_point: str | None = None,
    ) -> str: ...
    async def inspect_graph(self, entity_id: str) -> list[dict[str, Any]]: ...
    async def force_consolidation(
        self,
        limit: int = 25,
        session_id: str | None = None,
    ) -> dict[str, Any]: ...


class InMemoryFakeMemoryClient:
    """Deterministic local fake implementing the CortexMemory MCP tool contracts."""

    def __init__(self, namespace: str) -> None:
        self.namespace = namespace
        self.events: list[dict[str, Any]] = []
        self.hash_counts: dict[tuple[str, str], int] = {}
        self.scratchpads: dict[str, dict[str, str]] = {}

    async def connect(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def record_event(
        self,
        session_id: str,
        turn_index: int,
        event_type: str,
        payload: dict[str, Any],
        outcome_status: str,
        target_entity: str | None = None,
    ) -> dict[str, Any]:
        raw_repr = str(payload.get("stderr") or payload.get("error") or payload)
        content_hash = _canonical_error_hash(raw_repr)
        key = (session_id, content_hash)
        self.hash_counts[key] = self.hash_counts.get(key, 0) + 1
        event_id = str(uuid.uuid4())
        self.events.append(
            {
                "event_id": event_id,
                "session_id": session_id,
                "turn_index": turn_index,
                "event_type": event_type,
                "payload": payload,
                "outcome_status": outcome_status,
                "target_entity": target_entity,
                "content_hash": content_hash,
                "consolidated": False,
            }
        )
        count = self.hash_counts[key]
        return {
            "event_id": event_id,
            "content_hash": content_hash,
            "repetitive_loop_detected": count > 1,
            "occurrence_count": count,
        }

    async def check_error_loop(self, session_id: str, error_output: str) -> dict[str, Any]:
        content_hash = _canonical_error_hash(error_output)
        count = self.hash_counts.get((session_id, content_hash), 0)
        return {
            "loop_detected": count > 1,
            "occurrence_count": count,
            "content_hash": content_hash,
        }

    async def update_scratchpad(
        self,
        session_id: str,
        active_goal: str | None = None,
        current_hypothesis: str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        state = self.scratchpads.setdefault(session_id, {})
        if active_goal is not None:
            state["active_goal"] = active_goal
        if current_hypothesis is not None:
            state["current_hypothesis"] = current_hypothesis
        if notes is not None:
            state["notes"] = notes
        return {"status": "UPDATED", "session_id": session_id}

    async def query_memory(
        self,
        query: str,
        session_id: str | None = None,
        target_entity: str | None = None,
        max_tokens: int = 2000,
        temporal_point: str | None = None,
    ) -> str:
        sections: list[str] = []
        if session_id and session_id in self.scratchpads:
            pad = self.scratchpads[session_id]
            lines = [f"{k}: {v}" for k, v in pad.items() if v]
            if lines:
                sections.append("### Active Working Scratchpad\n" + "\n".join(lines))
        matching = [
            e
            for e in self.events
            if (session_id is None or e["session_id"] == session_id)
            and (target_entity is None or e["target_entity"] == target_entity)
        ][-5:]
        if matching:
            bullets = [
                f"- turn {e['turn_index']} ({e['event_type']}/{e['outcome_status']})"
                for e in matching
            ]
            sections.append("### Recent Episodic Context\n" + "\n".join(bullets))
        text = "\n\n".join(sections) if sections else "No historical memories found for query."
        # Conservative character guard aligned with max_tokens cap for fake mode
        char_cap = max(1, max_tokens) * 4
        return text[:char_cap]

    async def inspect_graph(self, entity_id: str) -> list[dict[str, Any]]:
        seen = [
            {"name": e["target_entity"], "depth": 1, "event_type": e["event_type"]}
            for e in self.events
            if e["target_entity"] == entity_id
        ]
        return seen[-5:]

    async def force_consolidation(
        self,
        limit: int = 25,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        pending = [
            e
            for e in self.events
            if not e["consolidated"] and (session_id is None or e["session_id"] == session_id)
        ][:limit]
        for event in pending:
            event["consolidated"] = True
        count = len(pending)
        return {
            "consolidated_count": count,
            "events_consolidated": count,
            "graph_mutations": {"added": 0, "updated": 0, "invalidated": 0, "noop": count},
        }


class StdioMcpMemoryClient:
    """MCP stdio client compatible with both pre- and post-Tasks-12/14 server schemas."""

    def __init__(self, command: str, args: Sequence[str], env: Mapping[str, str] | None = None) -> None:
        self.command = command
        self.args = list(args)
        self.env = dict(env) if env is not None else None
        self._stack: AsyncExitStack | None = None
        self._session: Any = None
        self._tool_props: dict[str, set[str]] = {}

    async def connect(self) -> None:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        if self._session is not None:
            return
        self._stack = AsyncExitStack()
        params = StdioServerParameters(command=self.command, args=self.args, env=self.env)
        read_stream, write_stream = await self._stack.enter_async_context(stdio_client(params))
        self._session = await self._stack.enter_async_context(ClientSession(read_stream, write_stream))
        await self._session.initialize()
        listed = await self._session.list_tools()
        self._tool_props = {
            tool.name: set((tool.inputSchema or {}).get("properties", {}).keys())
            for tool in listed.tools
        }

    async def close(self) -> None:
        if self._stack is not None:
            await self._stack.aclose()
            self._stack = None
            self._session = None

    async def _call_tool(self, name: str, args: dict[str, Any]) -> Any:
        await self.connect()
        supported = self._tool_props.get(name)
        filtered = {k: v for k, v in args.items() if v is not None and (supported is None or k in supported)}
        result = await self._session.call_tool(name, filtered)
        if getattr(result, "isError", False):
            raise RuntimeError(f"MCP tool {name} returned error: {result.content}")
        if getattr(result, "structuredContent", None) is not None:
            return result.structuredContent
        texts = [item.text for item in result.content if getattr(item, "text", None) is not None]
        if not texts:
            return None
        combined = "\n".join(texts)
        try:
            return json.loads(combined)
        except json.JSONDecodeError:
            return combined

    async def record_event(
        self,
        session_id: str,
        turn_index: int,
        event_type: str,
        payload: dict[str, Any],
        outcome_status: str,
        target_entity: str | None = None,
    ) -> dict[str, Any]:
        res = await self._call_tool(
            "cortex_record_event",
            {
                "session_id": session_id,
                "turn_index": turn_index,
                "event_type": event_type,
                "payload": payload,
                "outcome_status": outcome_status,
                "target_entity": target_entity,
            },
        )
        return res if isinstance(res, dict) else {"raw": res}

    async def check_error_loop(self, session_id: str, error_output: str) -> dict[str, Any]:
        res = await self._call_tool(
            "cortex_check_error_loop",
            {"session_id": session_id, "error_output": error_output},
        )
        return res if isinstance(res, dict) else {"raw": res}

    async def update_scratchpad(
        self,
        session_id: str,
        active_goal: str | None = None,
        current_hypothesis: str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        res = await self._call_tool(
            "cortex_update_scratchpad",
            {
                "session_id": session_id,
                "active_goal": active_goal,
                "current_hypothesis": current_hypothesis,
                "notes": notes,
            },
        )
        return res if isinstance(res, dict) else {"raw": res}

    async def query_memory(
        self,
        query: str,
        session_id: str | None = None,
        target_entity: str | None = None,
        max_tokens: int = 2000,
        temporal_point: str | None = None,
    ) -> str:
        res = await self._call_tool(
            "cortex_query_memory",
            {
                "query": query,
                "session_id": session_id,
                "target_entity": target_entity,
                "max_tokens": max_tokens,
                "temporal_point": temporal_point,
            },
        )
        return res if isinstance(res, str) else json.dumps(res)

    async def inspect_graph(self, entity_id: str) -> list[dict[str, Any]]:
        res = await self._call_tool("cortex_inspect_graph", {"entity_id": entity_id})
        return res if isinstance(res, list) else []

    async def force_consolidation(
        self,
        limit: int = 25,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        res = await self._call_tool(
            "cortex_force_consolidation",
            {"limit": limit, "session_id": session_id},
        )
        return res if isinstance(res, dict) else {"consolidated_count": 0}


class AnthropicAgentAdapter:
    """Live Anthropic Messages API adapter (used only when explicitly invoked via CLI)."""

    def __init__(self, api_key: str, max_tool_rounds: int = 8) -> None:
        self.api_key = api_key
        self.max_tool_rounds = max_tool_rounds

    async def run_turn(self, request: AgentTurnRequest) -> AgentTurnResponse:
        import anthropic

        client = anthropic.AsyncAnthropic(api_key=self.api_key, timeout=request.timeout_seconds)
        system_prompt = (
            "You are a coding agent performing a controlled refactor inside an isolated workspace. "
            "Use the provided tools carefully and keep answers concise."
        )
        if request.injected_memory:
            system_prompt += f"\n\n## Retrieved Memory Context\n{request.injected_memory}"

        messages: list[dict[str, Any]] = [
            {"role": m["role"], "content": m["content"]} for m in request.history
        ]
        messages.append({"role": "user", "content": request.prompt})

        started = time.perf_counter()
        ttft_ms: float | None = None
        total_input = 0
        total_output = 0
        total_cache_read = 0
        total_cache_create = 0
        saw_usage = False
        saw_cache_read = False
        saw_cache_create = False
        tool_calls_log: list[dict[str, Any]] = []
        final_text = ""

        try:
            for _ in range(self.max_tool_rounds):
                async with client.messages.stream(
                    model=request.model,
                    max_tokens=request.max_tokens,
                    temperature=request.temperature,
                    system=system_prompt,
                    tools=request.tools,
                    messages=messages,
                ) as stream:
                    async for event in stream:
                        if ttft_ms is None and getattr(event, "type", "") in {
                            "content_block_delta",
                            "text",
                        }:
                            ttft_ms = (time.perf_counter() - started) * 1000.0
                    response = await stream.get_final_message()

                usage = getattr(response, "usage", None)
                if usage is not None:
                    saw_usage = True
                    total_input += int(getattr(usage, "input_tokens", 0) or 0)
                    total_output += int(getattr(usage, "output_tokens", 0) or 0)
                    cr = getattr(usage, "cache_read_input_tokens", None)
                    if cr is not None:
                        saw_cache_read = True
                        total_cache_read += int(cr)
                    cc = getattr(usage, "cache_creation_input_tokens", None)
                    if cc is not None:
                        saw_cache_create = True
                        total_cache_create += int(cc)

                text_parts: list[str] = []
                tool_uses: list[Any] = []
                for block in response.content:
                    btype = getattr(block, "type", "")
                    if btype == "text":
                        text_parts.append(block.text)
                    elif btype == "tool_use":
                        tool_uses.append(block)
                final_text = "\n".join(text_parts).strip()

                if not tool_uses:
                    break

                messages.append({"role": "assistant", "content": response.content})
                tool_results: list[dict[str, Any]] = []
                ws = Path(request.workspace_path)
                for tu in tool_uses:
                    res = execute_repo_tool(ws, tu.name, dict(tu.input or {}))
                    tool_calls_log.append({"name": tu.name, "ok": res.get("ok", False)})
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tu.id,
                            "content": json.dumps(res),
                        }
                    )
                messages.append({"role": "user", "content": tool_results})

            latency_ms = (time.perf_counter() - started) * 1000.0
            return AgentTurnResponse(
                success=True,
                response_text=final_text,
                input_tokens=total_input if saw_usage else None,
                output_tokens=total_output if saw_usage else None,
                cache_read_input_tokens=total_cache_read if saw_cache_read else None,
                cache_creation_input_tokens=total_cache_create if saw_cache_create else None,
                ttft_ms=ttft_ms,
                latency_ms=latency_ms,
                tool_calls=tool_calls_log,
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - started) * 1000.0
            return AgentTurnResponse(
                success=False,
                error=f"{type(exc).__name__}: {exc}",
                input_tokens=total_input if saw_usage else None,
                output_tokens=total_output if saw_usage else None,
                cache_read_input_tokens=total_cache_read if saw_cache_read else None,
                cache_creation_input_tokens=total_cache_create if saw_cache_create else None,
                ttft_ms=ttft_ms,
                latency_ms=latency_ms,
                tool_calls=tool_calls_log,
            )


class OpenAIAgentAdapter:
    """Live OpenAI Chat Completions adapter (used only when explicitly invoked via CLI)."""

    def __init__(self, api_key: str, max_tool_rounds: int = 8) -> None:
        self.api_key = api_key
        self.max_tool_rounds = max_tool_rounds

    async def run_turn(self, request: AgentTurnRequest) -> AgentTurnResponse:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=self.api_key, timeout=request.timeout_seconds)
        system_prompt = (
            "You are a coding agent performing a controlled refactor inside an isolated workspace. "
            "Use the provided tools carefully and keep answers concise."
        )
        if request.injected_memory:
            system_prompt += f"\n\n## Retrieved Memory Context\n{request.injected_memory}"

        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        messages.extend({"role": m["role"], "content": m["content"]} for m in request.history)
        messages.append({"role": "user", "content": request.prompt})

        oa_tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["input_schema"],
                },
            }
            for t in request.tools
        ]

        started = time.perf_counter()
        total_input = 0
        total_output = 0
        total_cache_read = 0
        saw_usage = False
        saw_cache_read = False
        tool_calls_log: list[dict[str, Any]] = []
        final_text = ""

        try:
            for _ in range(self.max_tool_rounds):
                resp = await client.chat.completions.create(
                    model=request.model,
                    messages=messages,
                    tools=oa_tools,
                    temperature=request.temperature,
                    max_tokens=request.max_tokens,
                )
                usage = getattr(resp, "usage", None)
                if usage is not None:
                    saw_usage = True
                    total_input += int(getattr(usage, "prompt_tokens", 0) or 0)
                    total_output += int(getattr(usage, "completion_tokens", 0) or 0)
                    details = getattr(usage, "prompt_tokens_details", None)
                    if details is not None and getattr(details, "cached_tokens", None) is not None:
                        saw_cache_read = True
                        total_cache_read += int(details.cached_tokens)

                choice = resp.choices[0].message
                final_text = (choice.content or "").strip()
                tcs = choice.tool_calls or []
                if not tcs:
                    break

                messages.append(choice.model_dump(exclude_none=True))
                ws = Path(request.workspace_path)
                for tc in tcs:
                    args = json.loads(tc.function.arguments or "{}")
                    res = execute_repo_tool(ws, tc.function.name, args)
                    tool_calls_log.append({"name": tc.function.name, "ok": res.get("ok", False)})
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps(res),
                        }
                    )

            latency_ms = (time.perf_counter() - started) * 1000.0
            return AgentTurnResponse(
                success=True,
                response_text=final_text,
                input_tokens=total_input if saw_usage else None,
                output_tokens=total_output if saw_usage else None,
                cache_read_input_tokens=total_cache_read if saw_cache_read else None,
                cache_creation_input_tokens=None,
                ttft_ms=None,
                latency_ms=latency_ms,
                tool_calls=tool_calls_log,
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - started) * 1000.0
            return AgentTurnResponse(
                success=False,
                error=f"{type(exc).__name__}: {exc}",
                input_tokens=total_input if saw_usage else None,
                output_tokens=total_output if saw_usage else None,
                cache_read_input_tokens=total_cache_read if saw_cache_read else None,
                cache_creation_input_tokens=None,
                ttft_ms=None,
                latency_ms=latency_ms,
                tool_calls=tool_calls_log,
            )


def compute_percentile(values: Sequence[float], percentile: float) -> float | None:
    """Compute percentile using linear interpolation (NIST/R type 7)."""
    if not values:
        return None
    if not 0.0 <= percentile <= 100.0:
        raise ValueError(f"Percentile must be in [0, 100], got {percentile}")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (percentile / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] + (ordered[high] - ordered[low]) * weight


def _latency_summary(values: Sequence[float | None]) -> dict[str, float | int | None]:
    present = [float(v) for v in values if v is not None]
    missing = len(values) - len(present)
    return {
        "count": len(present),
        "missing_count": missing,
        "p50": compute_percentile(present, 50.0),
        "p95": compute_percentile(present, 95.0),
        "min": min(present) if present else None,
        "max": max(present) if present else None,
    }


def compute_fixture_revision(fixture_dir: Path) -> str:
    """Return a deterministic SHA-256 hash over fixture relative paths and contents."""
    hasher = hashlib.sha256()
    root = fixture_dir.resolve()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or ".pytest_cache" in path.parts:
            continue
        rel = str(path.relative_to(root))
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()


def _git_metadata(repo_root: Path) -> dict[str, Any]:
    head = None
    dirty = None
    try:
        p_head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if p_head.returncode == 0:
            head = p_head.stdout.strip()
        p_status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if p_status.returncode == 0:
            dirty = bool(p_status.stdout.strip())
    except OSError:
        pass
    return {"git_head": head, "git_dirty": dirty}


def build_definitions(cache_accounting_mode: str = "inclusive") -> dict[str, str]:
    """Document cache, token, cold-start, and latency definitions shared by both arms."""
    if cache_accounting_mode not in {"inclusive", "additive"}:
        raise ValueError(f"Unsupported cache_accounting_mode: {cache_accounting_mode}")
    cache_desc = (
        "input_tokens is provider-reported total prompt tokens including cached tokens; "
        "cache_read_input_tokens is reported separately as a subset."
        if cache_accounting_mode == "inclusive"
        else "input_tokens is provider-reported uncached prompt tokens; effective prompt tokens = "
        "input_tokens + cache_read_input_tokens + cache_creation_input_tokens when cache counts are reported."
    )
    return {
        "percentile_method": PERCENTILE_METHOD,
        "cache_accounting_mode": cache_accounting_mode,
        "input_tokens": cache_desc,
        "output_tokens": "Provider-reported completion/output tokens for the turn.",
        "consolidation_tokens": "Background reflection model usage recorded separately and included in CortexMemory total cost and total input token comparisons.",
        "ttft_ms": "Monotonic wall-clock milliseconds from request dispatch to first streamed token; null when non-streaming or unobserved.",
        "latency_ms": "Monotonic wall-clock milliseconds from turn dispatch to turn completion including in-turn repo tool calls; identical boundary for both arms.",
        "event_ingestion_latency_ms": "Monotonic wall-clock milliseconds for cortex_record_event MCP call on the CortexMemory arm.",
        "memory_query_latency_ms": "Monotonic wall-clock milliseconds for cortex_query_memory MCP call on the CortexMemory arm.",
        "cold_start": "True for the first run of each arm (unwarmed caches and fresh memory namespace); also noted per turn 1.",
        "paired_exclusion_policy": "A pair is excluded (comparable=false) when either arm is missing, failed, incomplete, has failed turns, lacks input_tokens, or ran consolidation without token counts.",
    }


def load_scenario(path: Path) -> dict[str, Any]:
    scenario = json.loads(path.read_text(encoding="utf-8"))
    validate_scenario(scenario)
    return scenario


def validate_scenario(scenario: Mapping[str, Any]) -> None:
    if "turns" not in scenario or not isinstance(scenario["turns"], list) or not scenario["turns"]:
        raise ValueError("Scenario must contain a non-empty 'turns' list")
    expected_turn_nums = list(range(1, len(scenario["turns"]) + 1))
    actual_turn_nums = [t.get("turn") for t in scenario["turns"]]
    if actual_turn_nums != expected_turn_nums:
        raise ValueError(f"Turns must be contiguous 1..{len(expected_turn_nums)}, got {actual_turn_nums}")

    referenced_ids: set[str] = set()
    for turn in scenario["turns"]:
        if not str(turn.get("prompt", "")).strip():
            raise ValueError(f"Turn {turn.get('turn')} has empty prompt")
        if turn.get("event_type") not in VALID_EVENT_TYPES:
            raise ValueError(f"Turn {turn.get('turn')} has invalid event_type: {turn.get('event_type')}")
        if turn.get("outcome_status") not in VALID_OUTCOME_STATUSES:
            raise ValueError(f"Turn {turn.get('turn')} has invalid outcome_status: {turn.get('outcome_status')}")
        referenced_ids.update(turn.get("assertions", []))

    checkpoints = scenario.get("checkpoints", [])
    turn_set = set(expected_turn_nums)
    for cp in checkpoints:
        if not cp.get("id"):
            raise ValueError("Checkpoint missing 'id'")
        if cp.get("turn") not in turn_set:
            raise ValueError(f"Checkpoint {cp['id']} references unknown turn {cp.get('turn')}")
        if cp["id"] not in referenced_ids:
            raise ValueError(f"Checkpoint {cp['id']} is not referenced by any turn assertions list")
        if not isinstance(cp.get("verifier"), dict) or not cp["verifier"].get("type"):
            raise ValueError(f"Checkpoint {cp['id']} missing verifier.type")


def evaluate_checkpoint(
    checkpoint: Mapping[str, Any],
    workspace: Path,
    response_text: str,
    memory_events: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    cp_id = str(checkpoint["id"])
    category = str(checkpoint.get("category", "unknown"))
    verifier = checkpoint["verifier"]
    vtype = verifier["type"]

    if vtype == "file_migration":
        rel = str(verifier["file"])
        target = _resolve_workspace_path(workspace, rel)
        if not target.is_file():
            return {
                "checkpoint_id": cp_id,
                "category": category,
                "passed": False,
                "reason": f"Missing file: {rel}",
            }
        text = target.read_text(encoding="utf-8")
        missing = [s for s in verifier.get("must_contain", []) if s not in text]
        forbidden = [s for s in verifier.get("must_not_contain", []) if s in text]
        passed = not missing and not forbidden
        if passed:
            reason = "All required/forbidden file assertions satisfied."
        else:
            parts = []
            if missing:
                parts.append(f"missing={missing}")
            if forbidden:
                parts.append(f"forbidden={forbidden}")
            reason = "; ".join(parts)
        return {
            "checkpoint_id": cp_id,
            "category": category,
            "passed": passed,
            "reason": reason,
        }

    if vtype == "error_loop_detected":
        min_occ = int(verifier.get("min_occurrences", 2))
        needle = str(verifier.get("error_substring", ""))
        for ev in memory_events:
            res = ev.get("result") or {}
            err_text = str(ev.get("error_output", ""))
            if (
                ev.get("tool") in {"cortex_check_error_loop", "cortex_record_event"}
                and (not needle or needle in err_text)
                and (res.get("loop_detected") or res.get("repetitive_loop_detected"))
                and int(res.get("occurrence_count", 0)) >= min_occ
            ):
                return {
                    "checkpoint_id": cp_id,
                    "category": category,
                    "passed": True,
                    "reason": f"Detected error loop with occurrence_count={res.get('occurrence_count')}.",
                }
        return {
            "checkpoint_id": cp_id,
            "category": category,
            "passed": False,
            "reason": "No error loop alert meeting min_occurrences was observed.",
        }

    if vtype == "command_exit_zero":
        cmd = list(verifier.get("command", []))
        if not cmd:
            return {
                "checkpoint_id": cp_id,
                "category": category,
                "passed": False,
                "reason": "Verifier command is empty.",
            }
        if cmd[0] == "python3":
            cmd[0] = sys.executable
        proc = subprocess.run(
            cmd,
            cwd=workspace,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        passed = proc.returncode == 0
        return {
            "checkpoint_id": cp_id,
            "category": category,
            "passed": passed,
            "reason": f"exit_code={proc.returncode}",
        }

    if vtype == "response_contains":
        substrings = verifier.get("must_contain", [])
        missing = [s for s in substrings if s not in response_text]
        return {
            "checkpoint_id": cp_id,
            "category": category,
            "passed": not missing,
            "reason": "ok" if not missing else f"missing={missing}",
        }

    return {
        "checkpoint_id": cp_id,
        "category": category,
        "passed": False,
        "reason": f"Unsupported verifier type: {vtype}",
    }


def make_turn_record(
    *,
    arm: str,
    pair_id: int,
    arm_order: list[str],
    position_in_pair: int,
    session_id: str,
    turn: int,
    cold_start: bool,
    success: bool,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    cache_read_input_tokens: int | None = None,
    cache_creation_input_tokens: int | None = None,
    ttft_ms: float | None = None,
    latency_ms: float | None = None,
    event_ingestion_latency_ms: float | None = None,
    memory_query_latency_ms: float | None = None,
    assertions: list[dict[str, Any]] | None = None,
    error: str | None = None,
    response_text: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "arm": arm,
        "pair_id": pair_id,
        "arm_order": list(arm_order),
        "position_in_pair": position_in_pair,
        "session_id": session_id,
        "turn": turn,
        "cold_start": cold_start,
        "success": success,
        "error": error,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_input_tokens": cache_read_input_tokens,
        "cache_creation_input_tokens": cache_creation_input_tokens,
        "ttft_ms": ttft_ms,
        "latency_ms": latency_ms,
        "event_ingestion_latency_ms": event_ingestion_latency_ms,
        "memory_query_latency_ms": memory_query_latency_ms,
        "assertions": list(assertions or []),
        "response_text": response_text,
        "tool_calls": list(tool_calls or []),
    }


def empty_consolidation_usage(
    *,
    model: str | None = None,
    provider: str | None = None,
) -> dict[str, Any]:
    return {
        "model": model,
        "provider": provider,
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
        "events_consolidated": 0,
        "graph_mutations": {"added": 0, "updated": 0, "invalidated": 0, "noop": 0},
        "calls": 0,
        "latency_ms": 0.0,
        "cost_usd": 0.0 if model is None else None,
    }


def make_arm_run(
    *,
    arm: str,
    pair_id: int,
    arm_order: list[str],
    position_in_pair: int,
    session_id: str,
    memory_namespace: str,
    workspace_path: str,
    cold_start: bool,
    status: str,
    turns: list[dict[str, Any]],
    error: str | None = None,
    consolidation: dict[str, Any] | None = None,
    started_at: str | None = None,
    finished_at: str | None = None,
    wall_clock_seconds: float | None = None,
) -> dict[str, Any]:
    return {
        "arm": arm,
        "pair_id": pair_id,
        "arm_order": list(arm_order),
        "position_in_pair": position_in_pair,
        "session_id": session_id,
        "memory_namespace": memory_namespace,
        "workspace_path": workspace_path,
        "cold_start": cold_start,
        "status": status,
        "error": error,
        "turns": list(turns),
        "consolidation": dict(consolidation) if consolidation is not None else empty_consolidation_usage(),
        "started_at": started_at or _utc_now_iso(),
        "finished_at": finished_at or _utc_now_iso(),
        "wall_clock_seconds": wall_clock_seconds,
    }


def _sum_optional(values: Sequence[int | None]) -> int | None:
    if not values:
        return None
    if any(v is None for v in values):
        return None
    return int(sum(v for v in values if v is not None))


def _turn_effective_input_tokens(turn: Mapping[str, Any], cache_accounting_mode: str) -> int | None:
    raw_in = turn.get("input_tokens")
    if raw_in is None:
        return None
    if cache_accounting_mode == "inclusive":
        return int(raw_in)
    # additive mode (e.g. Anthropic): include cache tokens when present
    total = int(raw_in)
    cr = turn.get("cache_read_input_tokens")
    cc = turn.get("cache_creation_input_tokens")
    if cr is not None:
        total += int(cr)
    if cc is not None:
        total += int(cc)
    return total


def _compute_cost_usd(
    *,
    model: str | None,
    input_tokens: int | None,
    output_tokens: int | None,
    cache_read_input_tokens: int | None,
    pricing: Mapping[str, Mapping[str, float]] | None,
    cache_accounting_mode: str,
) -> float | None:
    if not model or not pricing or model not in pricing:
        return None
    if input_tokens is None or output_tokens is None:
        return None
    rates = pricing[model]
    in_rate = float(rates["input_per_mtok"])
    out_rate = float(rates["output_per_mtok"])
    cached_rate = float(rates.get("cached_input_per_mtok", in_rate))
    cache_read = int(cache_read_input_tokens or 0)
    if cache_accounting_mode == "inclusive":
        uncached = max(0, int(input_tokens) - cache_read)
    else:
        uncached = int(input_tokens)
    return (
        (uncached / 1_000_000.0) * in_rate
        + (cache_read / 1_000_000.0) * cached_rate
        + (int(output_tokens) / 1_000_000.0) * out_rate
    )


def summarize_runs(
    runs: Sequence[Mapping[str, Any]],
    *,
    expected_turns: int,
    expected_pairs: int | None = None,
    cache_accounting_mode: str = "inclusive",
    model: str | None = None,
    pricing: Mapping[str, Mapping[str, float]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute matched-pair aggregates while surfacing every failure and missing sample."""
    grouped: dict[int, dict[str, Mapping[str, Any]]] = {}
    failures: list[dict[str, Any]] = []

    for run in runs:
        pid = int(run["pair_id"])
        arm = str(run["arm"])
        grouped.setdefault(pid, {})[arm] = run
        if run.get("status") != "completed":
            failures.append(
                {
                    "pair_id": pid,
                    "arm": arm,
                    "status": run.get("status"),
                    "error": run.get("error") or f"{arm} run did not complete",
                    "turn": None,
                }
            )
        for turn in run.get("turns", []):
            if not turn.get("success", False):
                failures.append(
                    {
                        "pair_id": pid,
                        "arm": arm,
                        "status": "turn_failed",
                        "error": turn.get("error") or f"turn {turn.get('turn')} failed",
                        "turn": turn.get("turn"),
                    }
                )

    pair_ids = sorted(grouped.keys())
    if expected_pairs is not None:
        all_pair_ids = sorted(set(pair_ids) | set(range(1, expected_pairs + 1)))
    else:
        all_pair_ids = pair_ids

    pair_comparisons: list[dict[str, Any]] = []
    comparable_hot_pcts: list[float] = []
    comparable_total_pcts: list[float] = []
    comparable_baseline_input = 0
    comparable_cortex_hot_input = 0
    comparable_cortex_total_input = 0

    for pid in all_pair_ids:
        arms = grouped.get(pid, {})
        baseline = arms.get("baseline")
        cortex = arms.get("cortex")
        reasons: list[str] = []

        if baseline is None:
            reasons.append("baseline_missing")
            failures.append(
                {
                    "pair_id": pid,
                    "arm": "baseline",
                    "status": "missing",
                    "error": "baseline run missing for pair",
                    "turn": None,
                }
            )
        elif baseline.get("status") != "completed":
            reasons.append("baseline_failed")
        else:
            b_turns = baseline.get("turns", [])
            if len(b_turns) != expected_turns:
                reasons.append("baseline_incomplete_turns")
            if any(not t.get("success", False) for t in b_turns):
                reasons.append("baseline_turn_failed")
            if any(_turn_effective_input_tokens(t, cache_accounting_mode) is None for t in b_turns):
                reasons.append("baseline_missing_input_tokens")

        if cortex is None:
            reasons.append("cortex_missing")
            failures.append(
                {
                    "pair_id": pid,
                    "arm": "cortex",
                    "status": "missing",
                    "error": "cortex run missing for pair",
                    "turn": None,
                }
            )
        elif cortex.get("status") != "completed":
            reasons.append("cortex_failed")
        else:
            c_turns = cortex.get("turns", [])
            if len(c_turns) != expected_turns:
                reasons.append("cortex_incomplete_turns")
            if any(not t.get("success", False) for t in c_turns):
                reasons.append("cortex_turn_failed")
            if any(_turn_effective_input_tokens(t, cache_accounting_mode) is None for t in c_turns):
                reasons.append("cortex_missing_input_tokens")
            consol = cortex.get("consolidation") or {}
            consol_ran_with_model = bool(consol.get("calls", 0) > 0 and consol.get("model"))
            if consol_ran_with_model and consol.get("input_tokens") is None:
                reasons.append("missing_consolidation_tokens")

        if baseline is not None and cortex is not None and cache_accounting_mode == "additive":
            b_has_cache = any(t.get("cache_read_input_tokens") is not None for t in baseline.get("turns", []))
            c_has_cache = any(t.get("cache_read_input_tokens") is not None for t in cortex.get("turns", []))
            if b_has_cache != c_has_cache:
                reasons.append("asymmetric_cache_accounting")

        comparable = len(reasons) == 0
        entry: dict[str, Any] = {
            "pair_id": pid,
            "comparable": comparable,
            "exclusion_reasons": reasons,
            "baseline_input_tokens": None,
            "cortex_hot_path_input_tokens": None,
            "cortex_consolidation_input_tokens": None,
            "cortex_total_input_tokens": None,
            "hot_path_input_token_reduction_pct": None,
            "input_token_reduction_pct": None,
            "baseline_cost_usd": None,
            "cortex_total_cost_usd": None,
        }

        if comparable and baseline is not None and cortex is not None:
            b_in = sum(
                _turn_effective_input_tokens(t, cache_accounting_mode) or 0
                for t in baseline.get("turns", [])
            )
            c_hot_in = sum(
                _turn_effective_input_tokens(t, cache_accounting_mode) or 0
                for t in cortex.get("turns", [])
            )
            consol = cortex.get("consolidation") or {}
            c_consol_in = int(consol.get("input_tokens") or 0)
            c_total_in = c_hot_in + c_consol_in

            hot_pct = ((b_in - c_hot_in) / b_in * 100.0) if b_in > 0 else None
            total_pct = ((b_in - c_total_in) / b_in * 100.0) if b_in > 0 else None

            b_out = _sum_optional([t.get("output_tokens") for t in baseline.get("turns", [])])
            c_out = _sum_optional([t.get("output_tokens") for t in cortex.get("turns", [])])
            b_cache_read = _sum_optional([t.get("cache_read_input_tokens") for t in baseline.get("turns", [])])
            c_cache_read = _sum_optional([t.get("cache_read_input_tokens") for t in cortex.get("turns", [])])
            b_raw_in = _sum_optional([t.get("input_tokens") for t in baseline.get("turns", [])])
            c_raw_in = _sum_optional([t.get("input_tokens") for t in cortex.get("turns", [])])

            b_cost = _compute_cost_usd(
                model=model,
                input_tokens=b_raw_in,
                output_tokens=b_out,
                cache_read_input_tokens=b_cache_read,
                pricing=pricing,
                cache_accounting_mode=cache_accounting_mode,
            )
            c_hot_cost = _compute_cost_usd(
                model=model,
                input_tokens=c_raw_in,
                output_tokens=c_out,
                cache_read_input_tokens=c_cache_read,
                pricing=pricing,
                cache_accounting_mode=cache_accounting_mode,
            )
            c_consol_cost = consol.get("cost_usd")
            if c_consol_cost is None and consol.get("model"):
                c_consol_cost = _compute_cost_usd(
                    model=str(consol.get("model")),
                    input_tokens=consol.get("input_tokens"),
                    output_tokens=consol.get("output_tokens"),
                    cache_read_input_tokens=consol.get("cache_read_input_tokens"),
                    pricing=pricing,
                    cache_accounting_mode=cache_accounting_mode,
                )
            c_total_cost = (
                (float(c_hot_cost) + float(c_consol_cost))
                if c_hot_cost is not None and c_consol_cost is not None
                else None
            )

            entry.update(
                {
                    "baseline_input_tokens": b_in,
                    "cortex_hot_path_input_tokens": c_hot_in,
                    "cortex_consolidation_input_tokens": c_consol_in,
                    "cortex_total_input_tokens": c_total_in,
                    "hot_path_input_token_reduction_pct": hot_pct,
                    "input_token_reduction_pct": total_pct,
                    "baseline_cost_usd": b_cost,
                    "cortex_total_cost_usd": c_total_cost,
                }
            )
            if hot_pct is not None:
                comparable_hot_pcts.append(hot_pct)
            if total_pct is not None:
                comparable_total_pcts.append(total_pct)
            comparable_baseline_input += b_in
            comparable_cortex_hot_input += c_hot_in
            comparable_cortex_total_input += c_total_in

        pair_comparisons.append(entry)

    arms_summary: dict[str, Any] = {}
    for arm_name in ("baseline", "cortex"):
        arm_runs = [r for r in runs if r.get("arm") == arm_name]
        all_turns = [t for r in arm_runs for t in r.get("turns", [])]
        all_assertions = [a for t in all_turns for a in t.get("assertions", [])]
        passed_assertions = sum(1 for a in all_assertions if a.get("passed"))
        by_category: dict[str, dict[str, int | float | None]] = {}
        for a in all_assertions:
            cat = str(a.get("category", "unknown"))
            bucket = by_category.setdefault(cat, {"passed": 0, "total": 0, "rate": None})
            bucket["total"] = int(bucket["total"]) + 1
            if a.get("passed"):
                bucket["passed"] = int(bucket["passed"]) + 1
        for bucket in by_category.values():
            total_c = int(bucket["total"])
            bucket["rate"] = (int(bucket["passed"]) / total_c) if total_c > 0 else None

        consol_in_list = [(r.get("consolidation") or {}).get("input_tokens") for r in arm_runs]
        consol_out_list = [(r.get("consolidation") or {}).get("output_tokens") for r in arm_runs]
        consol_events = sum(int((r.get("consolidation") or {}).get("events_consolidated") or 0) for r in arm_runs)
        consol_calls = sum(int((r.get("consolidation") or {}).get("calls") or 0) for r in arm_runs)

        arms_summary[arm_name] = {
            "runs_total": len(arm_runs),
            "runs_completed": sum(1 for r in arm_runs if r.get("status") == "completed"),
            "runs_failed": sum(1 for r in arm_runs if r.get("status") != "completed"),
            "turns_total": len(all_turns),
            "turns_succeeded": sum(1 for t in all_turns if t.get("success")),
            "turns_failed": sum(1 for t in all_turns if not t.get("success")),
            "input_tokens": _sum_optional([t.get("input_tokens") for t in all_turns]),
            "output_tokens": _sum_optional([t.get("output_tokens") for t in all_turns]),
            "cache_read_input_tokens": _sum_optional([t.get("cache_read_input_tokens") for t in all_turns]),
            "cache_creation_input_tokens": _sum_optional([t.get("cache_creation_input_tokens") for t in all_turns]),
            "consolidation_input_tokens": _sum_optional(consol_in_list) if arm_runs else 0,
            "consolidation_output_tokens": _sum_optional(consol_out_list) if arm_runs else 0,
            "consolidation_events": consol_events,
            "consolidation_calls": consol_calls,
            "latency_ms": _latency_summary([t.get("latency_ms") for t in all_turns]),
            "ttft_ms": _latency_summary([t.get("ttft_ms") for t in all_turns]),
            "event_ingestion_latency_ms": _latency_summary(
                [t.get("event_ingestion_latency_ms") for t in all_turns]
            ),
            "memory_query_latency_ms": _latency_summary(
                [t.get("memory_query_latency_ms") for t in all_turns]
            ),
            "checkpoint_pass_rate": (passed_assertions / len(all_assertions)) if all_assertions else None,
            "checkpoints_passed": passed_assertions,
            "checkpoints_total": len(all_assertions),
            "checkpoints_by_category": by_category,
        }

    comparable_count = sum(1 for c in pair_comparisons if c["comparable"])
    excluded_count = len(pair_comparisons) - comparable_count
    pooled_hot_pct = (
        ((comparable_baseline_input - comparable_cortex_hot_input) / comparable_baseline_input * 100.0)
        if comparable_count > 0 and comparable_baseline_input > 0
        else None
    )
    pooled_total_pct = (
        ((comparable_baseline_input - comparable_cortex_total_input) / comparable_baseline_input * 100.0)
        if comparable_count > 0 and comparable_baseline_input > 0
        else None
    )

    summary: dict[str, Any] = {
        "total_pairs": len(all_pair_ids),
        "comparable_pairs": comparable_count,
        "excluded_pairs": excluded_count,
        "percentile_method": PERCENTILE_METHOD,
        "hot_path_input_token_reduction_pct": pooled_hot_pct,
        "input_token_reduction_pct": pooled_total_pct,
        "mean_pair_hot_path_reduction_pct": (
            sum(comparable_hot_pcts) / len(comparable_hot_pcts) if comparable_hot_pcts else None
        ),
        "mean_pair_total_reduction_pct": (
            sum(comparable_total_pcts) / len(comparable_total_pcts) if comparable_total_pcts else None
        ),
        "arms": arms_summary,
        "failures": failures,
    }
    return summary, pair_comparisons


def sanitize_report(report: Mapping[str, Any]) -> dict[str, Any]:
    """Strip raw outputs, tool payloads, and absolute paths for publishable summaries."""
    sanitized_runs: list[dict[str, Any]] = []
    for run in report.get("runs", []):
        ws_raw = str(run.get("workspace_path", ""))
        sanitized_turns = []
        for turn in run.get("turns", []):
            sanitized_turns.append(
                {
                    k: v
                    for k, v in turn.items()
                    if k not in {"response_text", "tool_calls"}
                }
            )
        sanitized_runs.append(
            {
                **{k: v for k, v in run.items() if k not in {"workspace_path", "turns"}},
                "workspace_name": Path(ws_raw).name if ws_raw else None,
                "turns": sanitized_turns,
            }
        )

    return {
        "status": report.get("status"),
        "metadata": dict(report.get("metadata", {})),
        "definitions": dict(report.get("definitions", {})),
        "summary": dict(report.get("summary", {})),
        "pair_comparisons": list(report.get("pair_comparisons", [])),
        "runs": sanitized_runs,
    }


async def _run_single_arm(
    *,
    arm: str,
    pair_id: int,
    arm_order: list[str],
    position_in_pair: int,
    scenario: Mapping[str, Any],
    fixture_dir: Path,
    workspace_root: Path,
    agent: AgentAdapter,
    model: str,
    memory_client_factory: Callable[[str], MemoryClient] | None,
    cold_start: bool,
    working_window_turns: int,
    memory_max_tokens: int,
    context_budget_ceiling: int,
    consolidation_model: str | None,
    consolidation_provider: str | None,
    timeout_seconds: float,
    max_turns: int | None,
) -> dict[str, Any]:
    run_uid = uuid.uuid4().hex[:8]
    session_id = f"bench-p{pair_id}-{arm}-{run_uid}"
    memory_namespace = f"ns-p{pair_id}-{arm}-{run_uid}"
    workspace = workspace_root / f"pair_{pair_id:02d}_{arm}_{run_uid}"
    shutil.copytree(fixture_dir, workspace, ignore=IGNORE_PATTERNS)

    turns_spec = list(scenario["turns"])
    if max_turns is not None:
        turns_spec = turns_spec[:max_turns]
    checkpoints_by_turn: dict[int, list[dict[str, Any]]] = {}
    for cp in scenario.get("checkpoints", []):
        checkpoints_by_turn.setdefault(int(cp["turn"]), []).append(cp)

    memory_client: MemoryClient | None = None
    if arm == "cortex":
        if memory_client_factory is None:
            raise ValueError("CortexMemory arm requires a memory_client_factory")
        memory_client = memory_client_factory(memory_namespace)

    started_iso = _utc_now_iso()
    wall_start = time.perf_counter()
    turn_records: list[dict[str, Any]] = []
    history: list[dict[str, str]] = []
    memory_events_log: list[dict[str, Any]] = []
    consolidation = empty_consolidation_usage(
        model=consolidation_model if arm == "cortex" else None,
        provider=consolidation_provider if arm == "cortex" else None,
    )
    status = "completed"
    run_error: str | None = None

    effective_max_tokens = min(memory_max_tokens, context_budget_ceiling)

    try:
        if memory_client is not None:
            await memory_client.connect()

        for turn_spec in turns_spec:
            turn_num = int(turn_spec["turn"])
            prompt = str(turn_spec["prompt"])
            target_entity = turn_spec.get("target_entity")
            mem_actions = turn_spec.get("memory_actions") or {}
            canonical_error = turn_spec.get("canonical_error")

            injected_memory = ""
            mem_query_ms: float | None = None
            ingest_ms: float | None = None

            if memory_client is not None:
                if mem_actions.get("update_scratchpad"):
                    await memory_client.update_scratchpad(
                        session_id=session_id,
                        active_goal=mem_actions.get("scratchpad_goal"),
                        current_hypothesis=mem_actions.get("scratchpad_hypothesis"),
                        notes=mem_actions.get("scratchpad_notes"),
                    )
                if mem_actions.get("query_memory"):
                    q_start = time.perf_counter()
                    injected_memory = await memory_client.query_memory(
                        query=prompt,
                        session_id=session_id,
                        target_entity=target_entity,
                        max_tokens=effective_max_tokens,
                    )
                    mem_query_ms = (time.perf_counter() - q_start) * 1000.0

            effective_history = history[-working_window_turns:] if arm == "cortex" else list(history)
            req = AgentTurnRequest(
                arm=arm,
                pair_id=pair_id,
                turn=turn_num,
                prompt=prompt,
                workspace_path=str(workspace),
                memory_namespace=memory_namespace,
                history=effective_history,
                injected_memory=injected_memory,
                tools=REPO_TOOL_SCHEMAS,
                model=model,
                timeout_seconds=timeout_seconds,
                canonical_error=canonical_error,
            )

            t_start = time.perf_counter()
            try:
                resp = await agent.run_turn(req)
                measured_latency = (
                    resp.latency_ms if resp.latency_ms is not None else (time.perf_counter() - t_start) * 1000.0
                )
            except Exception as exc:
                resp = AgentTurnResponse(
                    success=False,
                    error=f"{type(exc).__name__}: {exc}",
                    latency_ms=(time.perf_counter() - t_start) * 1000.0,
                )
                measured_latency = resp.latency_ms

            if memory_client is not None:
                if mem_actions.get("record_event", True):
                    payload: dict[str, Any] = {
                        "prompt": prompt,
                        "response_preview": resp.response_text[:500],
                    }
                    if canonical_error:
                        payload["stderr"] = canonical_error
                    i_start = time.perf_counter()
                    rec_result = await memory_client.record_event(
                        session_id=session_id,
                        turn_index=turn_num,
                        event_type=str(turn_spec.get("event_type", "tool_call")),
                        payload=payload,
                        outcome_status=str(turn_spec.get("outcome_status", "SUCCESS" if resp.success else "FAILED")),
                        target_entity=target_entity,
                    )
                    ingest_ms = (time.perf_counter() - i_start) * 1000.0
                    memory_events_log.append(
                        {
                            "tool": "cortex_record_event",
                            "result": rec_result,
                            "error_output": canonical_error or "",
                        }
                    )

                if mem_actions.get("check_error_loop") and canonical_error:
                    loop_res = await memory_client.check_error_loop(
                        session_id=session_id,
                        error_output=canonical_error,
                    )
                    memory_events_log.append(
                        {
                            "tool": "cortex_check_error_loop",
                            "result": loop_res,
                            "error_output": canonical_error,
                        }
                    )

                if mem_actions.get("force_consolidation"):
                    c_start = time.perf_counter()
                    c_res = await memory_client.force_consolidation(limit=25, session_id=session_id)
                    c_ms = (time.perf_counter() - c_start) * 1000.0
                    consolidation["calls"] = int(consolidation["calls"]) + 1
                    consolidation["latency_ms"] = float(consolidation["latency_ms"] or 0.0) + c_ms
                    ev_count = int(
                        c_res.get("events_consolidated", c_res.get("consolidated_count", 0)) or 0
                    )
                    consolidation["events_consolidated"] = int(consolidation["events_consolidated"]) + ev_count
                    muts = c_res.get("graph_mutations") or {}
                    for k in ("added", "updated", "invalidated", "noop"):
                        consolidation["graph_mutations"][k] += int(muts.get(k, 0) or 0)
                    usage = c_res.get("llm_usage") or c_res.get("usage")
                    if isinstance(usage, Mapping):
                        for uk in (
                            "input_tokens",
                            "output_tokens",
                            "cache_read_input_tokens",
                            "cache_creation_input_tokens",
                        ):
                            if usage.get(uk) is not None and consolidation[uk] is not None:
                                consolidation[uk] = int(consolidation[uk]) + int(usage[uk])
                        if usage.get("cost_usd") is not None:
                            consolidation["cost_usd"] = float(consolidation["cost_usd"] or 0.0) + float(
                                usage["cost_usd"]
                            )
                    elif consolidation_model is not None and consolidation_provider not in {None, "disabled"}:
                        # Mark missing token sample explicitly rather than silently treating model cost as 0
                        consolidation["input_tokens"] = None
                        consolidation["output_tokens"] = None

            assertion_outcomes = [
                evaluate_checkpoint(cp, workspace, resp.response_text, memory_events_log)
                for cp in checkpoints_by_turn.get(turn_num, [])
            ]

            turn_records.append(
                make_turn_record(
                    arm=arm,
                    pair_id=pair_id,
                    arm_order=arm_order,
                    position_in_pair=position_in_pair,
                    session_id=session_id,
                    turn=turn_num,
                    cold_start=(cold_start and turn_num == 1),
                    success=resp.success,
                    error=resp.error,
                    input_tokens=resp.input_tokens,
                    output_tokens=resp.output_tokens,
                    cache_read_input_tokens=resp.cache_read_input_tokens,
                    cache_creation_input_tokens=resp.cache_creation_input_tokens,
                    ttft_ms=resp.ttft_ms,
                    latency_ms=measured_latency,
                    event_ingestion_latency_ms=ingest_ms,
                    memory_query_latency_ms=mem_query_ms,
                    assertions=assertion_outcomes,
                    response_text=resp.response_text,
                    tool_calls=resp.tool_calls,
                )
            )

            history.append({"role": "user", "content": prompt})
            history.append({"role": "assistant", "content": resp.response_text or (resp.error or "")})

            if not resp.success:
                status = "incomplete"
                run_error = resp.error or f"Turn {turn_num} failed"
                break
    except Exception as exc:
        status = "failed"
        run_error = f"{type(exc).__name__}: {exc}"
    finally:
        if memory_client is not None:
            await memory_client.close()

    return make_arm_run(
        arm=arm,
        pair_id=pair_id,
        arm_order=arm_order,
        position_in_pair=position_in_pair,
        session_id=session_id,
        memory_namespace=memory_namespace,
        workspace_path=str(workspace),
        cold_start=cold_start,
        status=status,
        error=run_error,
        turns=turn_records,
        consolidation=consolidation,
        started_at=started_iso,
        finished_at=_utc_now_iso(),
        wall_clock_seconds=time.perf_counter() - wall_start,
    )


async def run_benchmark(
    *,
    scenario: Mapping[str, Any],
    fixture_dir: Path,
    model: str,
    repetitions: int,
    agent: AgentAdapter,
    memory_client_factory: Callable[[str], MemoryClient] | None = None,
    workspace_root: Path | None = None,
    keep_workspaces: bool = False,
    cache_accounting_mode: str = "inclusive",
    working_window_turns: int | None = None,
    memory_max_tokens: int | None = None,
    context_budget_ceiling: int | None = None,
    consolidation_model: str | None = None,
    consolidation_provider: str | None = None,
    pricing: Mapping[str, Mapping[str, float]] | None = None,
    timeout_seconds: float = 120.0,
    max_turns: int | None = None,
    seed: int | None = None,
    config_id: str | None = None,
) -> dict[str, Any]:
    validate_scenario(scenario)
    if repetitions < 1:
        raise ValueError(f"repetitions must be >= 1, got {repetitions}")

    meta = scenario.get("metadata", {})
    win_turns = working_window_turns if working_window_turns is not None else int(meta.get("working_window_turns", 5))
    mem_tokens = memory_max_tokens if memory_max_tokens is not None else int(meta.get("context_budget_tokens", 2000))
    ceiling = context_budget_ceiling if context_budget_ceiling is not None else int(meta.get("default_context_ceiling", 2500))
    expected_turns = min(len(scenario["turns"]), max_turns) if max_turns is not None else len(scenario["turns"])

    created_temp = workspace_root is None
    ws_root = workspace_root or Path(tempfile.mkdtemp(prefix="cortex-bench-"))
    ws_root.mkdir(parents=True, exist_ok=True)

    runs: list[dict[str, Any]] = []
    seen_arms: set[str] = set()
    try:
        for pair_id in range(1, repetitions + 1):
            arm_order = ["baseline", "cortex"] if pair_id % 2 == 1 else ["cortex", "baseline"]
            for position, arm in enumerate(arm_order, start=1):
                cold_start = arm not in seen_arms
                seen_arms.add(arm)
                run_result = await _run_single_arm(
                    arm=arm,
                    pair_id=pair_id,
                    arm_order=arm_order,
                    position_in_pair=position,
                    scenario=scenario,
                    fixture_dir=fixture_dir,
                    workspace_root=ws_root,
                    agent=agent,
                    model=model,
                    memory_client_factory=memory_client_factory,
                    cold_start=cold_start,
                    working_window_turns=win_turns,
                    memory_max_tokens=mem_tokens,
                    context_budget_ceiling=ceiling,
                    consolidation_model=consolidation_model,
                    consolidation_provider=consolidation_provider,
                    timeout_seconds=timeout_seconds,
                    max_turns=max_turns,
                )
                runs.append(run_result)
    finally:
        if created_temp and not keep_workspaces:
            shutil.rmtree(ws_root, ignore_errors=True)

    summary, pair_comparisons = summarize_runs(
        runs=runs,
        expected_turns=expected_turns,
        expected_pairs=repetitions,
        cache_accounting_mode=cache_accounting_mode,
        model=model,
        pricing=pricing,
    )

    git_meta = _git_metadata(REPO_ROOT)
    return {
        "status": "completed" if summary["excluded_pairs"] == 0 else "completed_with_exclusions",
        "metadata": {
            "scenario_id": meta.get("scenario_id"),
            "scenario_version": meta.get("version"),
            "scenario_turns": expected_turns,
            "model": model,
            "consolidation_model": consolidation_model,
            "consolidation_provider": consolidation_provider,
            "config_id": config_id,
            "seed": seed,
            "repetitions": repetitions,
            "working_window_turns": win_turns,
            "memory_max_tokens": min(mem_tokens, ceiling),
            "context_budget_ceiling": ceiling,
            "fixture_revision": compute_fixture_revision(fixture_dir),
            "percentile_method": PERCENTILE_METHOD,
            "generated_at": _utc_now_iso(),
            **git_meta,
        },
        "definitions": build_definitions(cache_accounting_mode),
        "summary": summary,
        "pair_comparisons": pair_comparisons,
        "runs": runs,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the paired CortexMemory 50-turn refactor benchmark.",
    )
    parser.add_argument(
        "--scenario",
        type=Path,
        default=DEFAULT_SCENARIO_PATH,
        help="Path to benchmark scenario JSON.",
    )
    parser.add_argument(
        "--fixture-dir",
        type=Path,
        default=None,
        help="Override path to synthetic fixture repo (defaults to scenario metadata.fixture_path).",
    )
    parser.add_argument("--model", required=True, help="Model ID used identically in both arms.")
    parser.add_argument(
        "--provider",
        choices=["anthropic", "openai"],
        default="anthropic",
        help="LLM provider for live execution (requires explicit API key env var).",
    )
    parser.add_argument(
        "--consolidation-model",
        default=os.environ.get("CORTEX_LLM_MODEL"),
        help="Consolidation reflection model ID recorded separately for CortexMemory.",
    )
    parser.add_argument(
        "--consolidation-provider",
        default=os.environ.get("CORTEX_LLM_PROVIDER", "disabled"),
        help="Consolidation reflection provider setting (disabled, anthropic, openai).",
    )
    parser.add_argument(
        "--cache-accounting-mode",
        choices=["inclusive", "additive"],
        default=None,
        help="Override cache accounting definition (defaults: additive for anthropic, inclusive for openai).",
    )
    parser.add_argument("--repetitions", type=int, default=3, help="Number of matched pairs to run.")
    parser.add_argument("--max-turns", type=int, default=None, help="Optional shared turn limit.")
    parser.add_argument("--working-window-turns", type=int, default=5, help="CortexMemory working window size.")
    parser.add_argument("--memory-max-tokens", type=int, default=2000, help="Requested MCP recall token cap.")
    parser.add_argument("--context-budget-ceiling", type=int, default=2500, help="Hard MCP recall token ceiling.")
    parser.add_argument("--timeout-seconds", type=float, default=120.0, help="Per-turn request timeout.")
    parser.add_argument("--workspace-root", type=Path, default=None, help="Optional directory for isolated checkouts.")
    parser.add_argument("--keep-workspaces", action="store_true", help="Retain isolated workspaces after run.")
    parser.add_argument("--pricing-json", type=Path, default=None, help="Optional JSON mapping model IDs to token rates.")
    parser.add_argument("--seed", type=int, default=None, help="Optional reproducibility seed metadata.")
    parser.add_argument("--config-id", default=None, help="Optional configuration identifier.")
    parser.add_argument("--mcp-command", default=sys.executable, help="Command to launch CortexMemory MCP server.")
    parser.add_argument(
        "--mcp-arg",
        action="append",
        dest="mcp_args",
        default=None,
        help="Repeatable argument for CortexMemory MCP server (defaults to -m cortex.mcp.server).",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output JSON path for raw benchmark results.")
    parser.add_argument(
        "--sanitize-summary-out",
        type=Path,
        default=None,
        help="Optional output path for sanitized aggregate JSON.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate scenario, fixture, and protocol configuration without calling any live API.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    scenario_path = args.scenario.resolve()
    scenario = load_scenario(scenario_path)
    fixture_dir = (
        args.fixture_dir.resolve()
        if args.fixture_dir is not None
        else (REPO_ROOT / scenario.get("metadata", {}).get("fixture_path", "benchmarks/fixture")).resolve()
    )
    if not fixture_dir.is_dir():
        parser.error(f"Fixture directory does not exist: {fixture_dir}")

    cache_mode = args.cache_accounting_mode or ("additive" if args.provider == "anthropic" else "inclusive")
    expected_turns = (
        min(len(scenario["turns"]), args.max_turns) if args.max_turns is not None else len(scenario["turns"])
    )

    if args.validate_only:
        payload = {
            "status": "validated_only",
            "metadata": {
                "scenario_id": scenario.get("metadata", {}).get("scenario_id"),
                "scenario_version": scenario.get("metadata", {}).get("version"),
                "scenario_turns": expected_turns,
                "model": args.model,
                "provider": args.provider,
                "consolidation_model": args.consolidation_model,
                "consolidation_provider": args.consolidation_provider,
                "config_id": args.config_id,
                "seed": args.seed,
                "repetitions": args.repetitions,
                "working_window_turns": args.working_window_turns,
                "memory_max_tokens": min(args.memory_max_tokens, args.context_budget_ceiling),
                "context_budget_ceiling": args.context_budget_ceiling,
                "fixture_revision": compute_fixture_revision(fixture_dir),
                "percentile_method": PERCENTILE_METHOD,
                "generated_at": _utc_now_iso(),
                **_git_metadata(REPO_ROOT),
            },
            "definitions": build_definitions(cache_mode),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return 0

    pricing = json.loads(args.pricing_json.read_text(encoding="utf-8")) if args.pricing_json else None
    if args.provider == "anthropic":
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            parser.error("Live benchmark with --provider anthropic requires ANTHROPIC_API_KEY to be set.")
        agent: AgentAdapter = AnthropicAgentAdapter(api_key=api_key)
    else:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            parser.error("Live benchmark with --provider openai requires OPENAI_API_KEY to be set.")
        agent = OpenAIAgentAdapter(api_key=api_key)

    mcp_args = args.mcp_args if args.mcp_args is not None else ["-m", "cortex.mcp.server"]
    report = asyncio.run(
        run_benchmark(
            scenario=scenario,
            fixture_dir=fixture_dir,
            model=args.model,
            repetitions=args.repetitions,
            agent=agent,
            memory_client_factory=lambda _ns: StdioMcpMemoryClient(args.mcp_command, mcp_args),
            workspace_root=args.workspace_root,
            keep_workspaces=args.keep_workspaces,
            cache_accounting_mode=cache_mode,
            working_window_turns=args.working_window_turns,
            memory_max_tokens=args.memory_max_tokens,
            context_budget_ceiling=args.context_budget_ceiling,
            consolidation_model=args.consolidation_model,
            consolidation_provider=args.consolidation_provider,
            pricing=pricing,
            timeout_seconds=args.timeout_seconds,
            max_turns=args.max_turns,
            seed=args.seed,
            config_id=args.config_id,
        )
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if args.sanitize_summary_out is not None:
        sanitized = sanitize_report(report)
        args.sanitize_summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.sanitize_summary_out.write_text(
            json.dumps(sanitized, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
