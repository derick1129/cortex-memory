from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import re
import secrets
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
from urllib.parse import quote, urlsplit, urlunsplit

PERCENTILE_METHOD = "linear_interpolation_r7"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENARIO_PATH = REPO_ROOT / "benchmarks" / "scenarios" / "refactor_50_turns.json"
DEFAULT_FIXTURE_DIR = REPO_ROOT / "benchmarks" / "fixture"
DEFAULT_POSTGRES_INIT_SQL = REPO_ROOT / "docker" / "postgres-init" / "01-schema.sql"
DEFAULT_SANDBOX_IMAGE = "python:3.12-slim"
DEFAULT_SANDBOX_TIMEOUT_SECONDS = 60.0
DEFAULT_SANDBOX_MEMORY = "256m"
DEFAULT_SANDBOX_CPUS = 1.0
DEFAULT_SANDBOX_PIDS_LIMIT = 64
DEFAULT_SANDBOX_TMPFS_SIZE = "64m"
DEFAULT_SANDBOX_MAX_OUTPUT_BYTES = 65536
DEFAULT_POSTGRES_IMAGE = "postgres:16-alpine"
DEFAULT_NEO4J_IMAGE = "neo4j:5.26-community"
DEFAULT_STORE_READINESS_TIMEOUT_SECONDS = 60.0
CONSOLIDATION_TELEMETRY_URI = "cortex://telemetry/consolidation"
CONSOLIDATION_TELEMETRY_TEMPLATE = "cortex://telemetry/consolidation/{session_id}"
DEFAULT_CONSOLIDATION_SETTLE_TIMEOUT_SECONDS = 10.0
DEFAULT_CONSOLIDATION_SETTLE_POLL_INTERVAL_SECONDS = 0.25
SHARED_DEFAULT_PASSWORD = "cortex_secure_password"
SHARED_DEFAULT_HOSTS = {"localhost", "127.0.0.1", "::1", "cortex-postgres", "cortex-neo4j", "neo4j"}
VALID_EVENT_TYPES = {"tool_call", "user_prompt", "git_commit", "test_failure", "file_edit"}
VALID_OUTCOME_STATUSES = {"SUCCESS", "FAILED", "PENDING"}
IGNORE_PATTERNS = shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc", ".git", ".venv")


class SandboxUnavailableError(RuntimeError):
    """Raised when the required isolated container sandbox cannot be used."""


class StoreIsolationError(RuntimeError):
    """Raised when isolated per-arm memory stores cannot be provisioned or validated."""


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


class CommandRunner(Protocol):
    def verify_available(self) -> None: ...
    def run(
        self,
        *,
        workspace: Path,
        command: Sequence[str],
        timeout_seconds: float | None = None,
    ) -> CommandResult: ...


@dataclass(frozen=True)
class ProvisionedStoreConfig:
    namespace: str
    postgres_url: str
    neo4j_uri: str
    neo4j_user: str
    neo4j_password: str
    postgres_container: str | None = None
    neo4j_container: str | None = None
    postgres_db: str | None = None
    postgres_port: int | None = None
    neo4j_port: int | None = None
    mode: str = "ephemeral_docker"


class MemoryStoreProvisioner(Protocol):
    def verify_available(self) -> None: ...
    async def provision(self, namespace: str) -> ProvisionedStoreConfig: ...
    async def teardown(self, store: ProvisionedStoreConfig) -> None: ...


def _truncate_output(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return text
    truncated = encoded[:max_bytes].decode("utf-8", errors="ignore")
    return truncated + f"\n... [truncated {len(encoded) - max_bytes} bytes]"


def _minimal_docker_env(
    base_env: Mapping[str, str] | None = None,
    *,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return a minimal env for invoking docker CLI without inheriting API/DB secrets."""
    src = base_env if base_env is not None else os.environ
    env: dict[str, str] = {"PATH": src.get("PATH", "/usr/bin:/bin")}
    for key in (
        "HOME",
        "DOCKER_HOST",
        "DOCKER_CONTEXT",
        "DOCKER_CONFIG",
        "DOCKER_TLS_VERIFY",
        "DOCKER_CERT_PATH",
    ):
        if key in src:
            env[key] = src[key]
    if extra_env:
        env.update(extra_env)
    return env


def _safe_identifier(value: str, max_len: int = 32) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    return (cleaned or "run")[:max_len]


def _redact_url_password(url: str) -> str:
    try:
        parts = urlsplit(url)
    except ValueError:
        return "<invalid-url>"
    if parts.password is None:
        return url
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = host
    if parts.port is not None:
        netloc = f"{netloc}:{parts.port}"
    if parts.username is not None:
        netloc = f"{parts.username}:***@{netloc}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def _normalize_pg_target(url: str) -> tuple[str, int, str]:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    port = parts.port if parts.port is not None else 5432
    db = parts.path.lstrip("/")
    return (host, port, db)


def _normalize_neo4j_target(uri: str) -> tuple[str, int]:
    parts = urlsplit(uri)
    host = (parts.hostname or "").lower()
    port = parts.port if parts.port is not None else 7687
    return (host, port)


def assert_isolated_store_config(
    store: ProvisionedStoreConfig,
    *,
    seen_postgres_targets: set[tuple[str, int, str]] | None = None,
    seen_neo4j_targets: set[tuple[str, int]] | None = None,
) -> None:
    """Validate that a store config is non-default and unique to this run."""
    if not store.namespace or not store.namespace.strip():
        raise StoreIsolationError("Isolated store requires a non-empty namespace.")
    if not store.postgres_url or not store.neo4j_uri or not store.neo4j_password:
        raise StoreIsolationError("Isolated store requires non-empty Postgres URL, Neo4j URI, and Neo4j password.")

    pg_parts = urlsplit(store.postgres_url)
    if pg_parts.scheme not in {"postgresql", "postgres"} or not pg_parts.hostname:
        raise StoreIsolationError(
            f"Invalid Postgres URL for isolated store: {_redact_url_password(store.postgres_url)}"
        )
    pg_target = _normalize_pg_target(store.postgres_url)
    pg_host, pg_port, pg_db = pg_target
    if pg_parts.password == SHARED_DEFAULT_PASSWORD:
        raise StoreIsolationError("Refusing shared default Postgres password for live benchmark arm.")
    if pg_host in SHARED_DEFAULT_HOSTS and pg_port == 5432 and pg_db in {"", "cortex_memory"}:
        raise StoreIsolationError(
            f"Refusing shared default Postgres store target: {_redact_url_password(store.postgres_url)}"
        )
    if not pg_db:
        raise StoreIsolationError("Isolated Postgres URL must specify an explicit database name.")

    neo_parts = urlsplit(store.neo4j_uri)
    if neo_parts.scheme not in {"bolt", "bolt+s", "bolt+ssc", "neo4j", "neo4j+s", "neo4j+ssc"} or not neo_parts.hostname:
        raise StoreIsolationError(f"Invalid Neo4j URI for isolated store: {store.neo4j_uri}")
    neo_target = _normalize_neo4j_target(store.neo4j_uri)
    neo_host, neo_port = neo_target
    if store.neo4j_password == SHARED_DEFAULT_PASSWORD:
        raise StoreIsolationError("Refusing shared default Neo4j password for live benchmark arm.")
    if neo_host in SHARED_DEFAULT_HOSTS and neo_port == 7687:
        raise StoreIsolationError(f"Refusing shared default Neo4j store target: {store.neo4j_uri}")

    if seen_postgres_targets is not None and pg_target in seen_postgres_targets:
        raise StoreIsolationError(
            f"Refusing reused Postgres store target across arms: {_redact_url_password(store.postgres_url)}"
        )
    if seen_neo4j_targets is not None and neo_target in seen_neo4j_targets:
        raise StoreIsolationError(f"Refusing reused Neo4j store target across arms: {store.neo4j_uri}")


def _resolve_pythonpath(value: str, *, base_cwd: Path | None = None) -> str:
    """Absolutize PYTHONPATH entries so changing child cwd preserves configured imports."""
    origin = base_cwd if base_cwd is not None else Path.cwd()
    resolved: list[str] = []
    for entry in value.split(os.pathsep):
        if not entry:
            continue
        p = Path(entry)
        if not p.is_absolute():
            p = (origin / p).resolve()
        resolved.append(str(p))
    return os.pathsep.join(resolved)


def build_isolated_mcp_env(
    store: ProvisionedStoreConfig,
    *,
    consolidation_provider: str | None = None,
    consolidation_model: str | None = None,
    consolidation_api_key: str | None = None,
    base_env: Mapping[str, str] | None = None,
    base_cwd: Path | None = None,
) -> dict[str, str]:
    """Build a minimal MCP subprocess env bound strictly to the arm's isolated stores.

    Allowlists only runtime locator env vars (``PATH``, ``HOME``, ``LANG``, ``LC_ALL``,
    ``TMPDIR``, ``PYTHONPATH``, ``VIRTUAL_ENV``), absolutizing relative ``PYTHONPATH``
    and ``VIRTUAL_ENV`` entries so launching in an isolated empty ``cwd`` preserves
    module imports. Explicitly pins store connection keys and LLM/reflection keys
    (setting ``disabled`` and empty strings when disabled or unset) so ambient host
    env or checkout ``.env`` files cannot leak into ``CortexConfig``.
    """
    src = base_env if base_env is not None else os.environ
    origin = base_cwd if base_cwd is not None else Path.cwd()
    env: dict[str, str] = {}
    for key in ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "PYTHONPATH", "VIRTUAL_ENV"):
        if key not in src:
            continue
        raw_val = src[key]
        if key == "PYTHONPATH":
            resolved = _resolve_pythonpath(raw_val, base_cwd=origin)
            if resolved:
                env[key] = resolved
        elif key == "VIRTUAL_ENV" and raw_val:
            p = Path(raw_val)
            env[key] = str(p if p.is_absolute() else (origin / p).resolve())
        else:
            env[key] = raw_val
    env["CORTEX_POSTGRES_URL"] = store.postgres_url
    env["CORTEX_NEO4J_URI"] = store.neo4j_uri
    env["CORTEX_NEO4J_USER"] = store.neo4j_user
    env["CORTEX_NEO4J_PASSWORD"] = store.neo4j_password
    provider_clean = (consolidation_provider or "").strip()
    if provider_clean and provider_clean.lower() != "disabled":
        env["CORTEX_LLM_PROVIDER"] = provider_clean
        env["CORTEX_LLM_MODEL"] = consolidation_model or ""
        env["CORTEX_LLM_API_KEY"] = consolidation_api_key or ""
    else:
        env["CORTEX_LLM_PROVIDER"] = "disabled"
        env["CORTEX_LLM_MODEL"] = ""
        env["CORTEX_LLM_API_KEY"] = ""
    return env


class DockerSandboxRunner:
    """Runs untrusted fixture commands in a disposable, network-disabled Docker container."""

    def __init__(
        self,
        *,
        image: str = DEFAULT_SANDBOX_IMAGE,
        docker_bin: str = "docker",
        timeout_seconds: float = DEFAULT_SANDBOX_TIMEOUT_SECONDS,
        memory_limit: str = DEFAULT_SANDBOX_MEMORY,
        cpus: float = DEFAULT_SANDBOX_CPUS,
        pids_limit: int = DEFAULT_SANDBOX_PIDS_LIMIT,
        tmpfs_size: str = DEFAULT_SANDBOX_TMPFS_SIZE,
        user: str = "65534:65534",
        max_output_bytes: int = DEFAULT_SANDBOX_MAX_OUTPUT_BYTES,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be > 0, got {timeout_seconds}")
        if pids_limit < 8:
            raise ValueError(f"pids_limit must be >= 8, got {pids_limit}")
        if cpus <= 0:
            raise ValueError(f"cpus must be > 0, got {cpus}")
        self.image = image
        self.docker_bin = docker_bin
        self.timeout_seconds = float(timeout_seconds)
        self.memory_limit = memory_limit
        self.cpus = float(cpus)
        self.pids_limit = int(pids_limit)
        self.tmpfs_size = tmpfs_size
        self.user = user
        self.max_output_bytes = int(max_output_bytes)

    def _run_host(
        self,
        argv: Sequence[str],
        *,
        timeout: float,
        env: Mapping[str, str],
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=dict(env),
            check=False,
        )

    def _force_remove(self, container_name: str, *, env: Mapping[str, str]) -> None:
        try:
            self._run_host([self.docker_bin, "rm", "-f", container_name], timeout=15.0, env=env)
        except (OSError, subprocess.TimeoutExpired):
            pass

    def verify_available(self) -> None:
        if shutil.which(self.docker_bin) is None:
            raise SandboxUnavailableError(
                f"Isolated container sandbox unavailable: '{self.docker_bin}' binary not found."
            )
        env = _minimal_docker_env()
        try:
            info = self._run_host([self.docker_bin, "info", "--format", "{{.ServerVersion}}"], timeout=15.0, env=env)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SandboxUnavailableError(f"Isolated container sandbox daemon unreachable: {exc}") from exc
        if info.returncode != 0:
            raise SandboxUnavailableError(
                f"Isolated container sandbox daemon unavailable: {(info.stderr or info.stdout).strip()}"
            )
        try:
            inspect = self._run_host([self.docker_bin, "image", "inspect", self.image], timeout=15.0, env=env)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SandboxUnavailableError(f"Failed to inspect sandbox image '{self.image}': {exc}") from exc
        if inspect.returncode != 0:
            raise SandboxUnavailableError(
                f"Sandbox image '{self.image}' is not available locally. Pull it explicitly before live execution."
            )

    def build_run_args(
        self,
        *,
        workspace: Path,
        command: Sequence[str],
        container_name: str,
    ) -> list[str]:
        if not command:
            raise ValueError("Sandbox command must be non-empty.")
        ws = workspace.resolve()
        if not ws.is_dir():
            raise ValueError(f"Sandbox workspace directory does not exist: {ws}")
        return [
            self.docker_bin,
            "run",
            "--rm",
            "--name",
            container_name,
            "--network",
            "none",
            "--read-only",
            "--tmpfs",
            f"/tmp:rw,noexec,nosuid,size={self.tmpfs_size}",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--ipc",
            "none",
            "--user",
            self.user,
            "--pids-limit",
            str(self.pids_limit),
            "--memory",
            self.memory_limit,
            "--memory-swap",
            self.memory_limit,
            "--cpus",
            str(self.cpus),
            "--label",
            "cortex.benchmark.sandbox=true",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "HOME=/tmp",
            "-e",
            "TMPDIR=/tmp",
            "-v",
            f"{ws}:/workspace:ro",
            "-w",
            "/workspace",
            self.image,
            *[str(c) for c in command],
        ]

    def run(
        self,
        *,
        workspace: Path,
        command: Sequence[str],
        timeout_seconds: float | None = None,
    ) -> CommandResult:
        effective_timeout = self.timeout_seconds if timeout_seconds is None else float(timeout_seconds)
        if effective_timeout <= 0:
            raise ValueError(f"timeout_seconds must be > 0, got {effective_timeout}")
        container_name = f"cortex-bench-exec-{uuid.uuid4().hex[:12]}"
        argv = self.build_run_args(workspace=workspace, command=command, container_name=container_name)
        env = _minimal_docker_env()
        try:
            proc = self._run_host(argv, timeout=effective_timeout, env=env)
        except subprocess.TimeoutExpired as exc:
            self._force_remove(container_name, env=env)
            stdout = (
                exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            )
            stderr = (
                exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            )
            return CommandResult(
                returncode=124,
                stdout=_truncate_output(stdout, self.max_output_bytes),
                stderr=_truncate_output(
                    (stderr + f"\nSandbox execution timed out after {effective_timeout}s.").strip(),
                    self.max_output_bytes,
                ),
                timed_out=True,
            )
        except OSError as exc:
            self._force_remove(container_name, env=env)
            raise SandboxUnavailableError(f"Failed to invoke container sandbox: {exc}") from exc

        # Docker CLI exits 125 when the runtime itself fails (missing image, daemon error, etc.).
        if proc.returncode == 125:
            raise SandboxUnavailableError(
                f"Container sandbox runtime failed (exit 125): {(proc.stderr or proc.stdout).strip()}"
            )
        return CommandResult(
            returncode=proc.returncode,
            stdout=_truncate_output(proc.stdout, self.max_output_bytes),
            stderr=_truncate_output(proc.stderr, self.max_output_bytes),
            timed_out=False,
        )


def _parse_docker_mapped_port(output: str) -> int:
    for line in output.splitlines():
        line = line.strip()
        if not line:
            continue
        match = re.search(r":(\d+)$", line)
        if match:
            return int(match.group(1))
    raise StoreIsolationError(f"Could not parse mapped container port from docker output: {output!r}")


class DockerMemoryStoreProvisioner:
    """Provisions disposable isolated Postgres and Neo4j containers per live Cortex arm."""

    def __init__(
        self,
        *,
        postgres_image: str = DEFAULT_POSTGRES_IMAGE,
        neo4j_image: str = DEFAULT_NEO4J_IMAGE,
        init_sql_path: Path = DEFAULT_POSTGRES_INIT_SQL,
        docker_bin: str = "docker",
        readiness_timeout_seconds: float = DEFAULT_STORE_READINESS_TIMEOUT_SECONDS,
        poll_interval_seconds: float = 0.5,
        postgres_memory: str = "512m",
        neo4j_memory: str = "1g",
    ) -> None:
        self.postgres_image = postgres_image
        self.neo4j_image = neo4j_image
        self.init_sql_path = Path(init_sql_path)
        self.docker_bin = docker_bin
        self.readiness_timeout_seconds = float(readiness_timeout_seconds)
        self.poll_interval_seconds = float(poll_interval_seconds)
        self.postgres_memory = postgres_memory
        self.neo4j_memory = neo4j_memory

    def _run_host(
        self,
        argv: Sequence[str],
        *,
        timeout: float = 30.0,
        env: Mapping[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=dict(env) if env is not None else _minimal_docker_env(),
            check=False,
        )

    def verify_available(self) -> None:
        if not self.init_sql_path.is_file():
            raise StoreIsolationError(f"Postgres schema init script not found: {self.init_sql_path}")
        if shutil.which(self.docker_bin) is None:
            raise StoreIsolationError(
                f"Isolated store provisioning unavailable: '{self.docker_bin}' binary not found."
            )
        env = _minimal_docker_env()
        try:
            info = self._run_host([self.docker_bin, "info", "--format", "{{.ServerVersion}}"], timeout=15.0, env=env)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise StoreIsolationError(f"Docker daemon unreachable for isolated store provisioning: {exc}") from exc
        if info.returncode != 0:
            raise StoreIsolationError(
                f"Docker daemon unavailable for isolated store provisioning: {(info.stderr or info.stdout).strip()}"
            )
        for label, img in (("Postgres", self.postgres_image), ("Neo4j", self.neo4j_image)):
            try:
                insp = self._run_host([self.docker_bin, "image", "inspect", img], timeout=15.0, env=env)
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise StoreIsolationError(f"Failed to inspect {label} image '{img}': {exc}") from exc
            if insp.returncode != 0:
                raise StoreIsolationError(
                    f"Required {label} image '{img}' is not available locally. Pull it explicitly before live execution."
                )

    def _remove_container(self, name: str | None) -> str | None:
        if not name:
            return None
        try:
            proc = self._run_host([self.docker_bin, "rm", "-f", name], timeout=20.0, env=_minimal_docker_env())
        except (OSError, subprocess.TimeoutExpired) as exc:
            return f"failed to remove {name}: {exc}"
        if proc.returncode != 0:
            stderr = (proc.stderr or proc.stdout).strip()
            if "no such container" in stderr.lower():
                return None
            return f"failed to remove {name} (exit {proc.returncode}): {stderr}"
        return None

    async def _wait_for_postgres(self, container: str, db_name: str) -> None:
        deadline = time.monotonic() + self.readiness_timeout_seconds
        while time.monotonic() < deadline:
            proc = await asyncio.to_thread(
                self._run_host,
                [self.docker_bin, "exec", container, "pg_isready", "-U", "cortex", "-d", db_name],
                timeout=10.0,
            )
            if proc.returncode == 0:
                return
            await asyncio.sleep(self.poll_interval_seconds)
        raise StoreIsolationError(
            f"Disposable Postgres container '{container}' did not become ready within {self.readiness_timeout_seconds}s."
        )

    async def _wait_for_neo4j(self, container: str) -> None:
        deadline = time.monotonic() + self.readiness_timeout_seconds
        # Read password inside the container from NEO4J_AUTH so it never appears in host argv.
        probe_cmd = (
            'cypher-shell -u neo4j -p "${NEO4J_AUTH#*/}" "RETURN 1"'
        )
        while time.monotonic() < deadline:
            proc = await asyncio.to_thread(
                self._run_host,
                [self.docker_bin, "exec", container, "sh", "-c", probe_cmd],
                timeout=15.0,
            )
            if proc.returncode == 0:
                return
            await asyncio.sleep(self.poll_interval_seconds)
        raise StoreIsolationError(
            f"Disposable Neo4j container '{container}' did not become ready within {self.readiness_timeout_seconds}s."
        )

    async def provision(self, namespace: str) -> ProvisionedStoreConfig:
        if not namespace or not namespace.strip():
            raise StoreIsolationError("Cannot provision isolated stores without a non-empty namespace.")
        if not self.init_sql_path.is_file():
            raise StoreIsolationError(f"Postgres schema init script not found: {self.init_sql_path}")

        safe_ns = _safe_identifier(namespace, max_len=24)
        uid = uuid.uuid4().hex[:8]
        pg_name = f"cortex-bench-pg-{safe_ns}-{uid}"
        neo_name = f"cortex-bench-neo4j-{safe_ns}-{uid}"
        pg_db = f"cortex_{safe_ns}_{uid}"[:63]
        pg_password = secrets.token_urlsafe(18)
        neo_password = secrets.token_urlsafe(18)

        started_pg = False
        started_neo = False
        try:
            pg_env = _minimal_docker_env(extra_env={"POSTGRES_PASSWORD": pg_password})
            pg_args = [
                self.docker_bin,
                "run",
                "-d",
                "--rm",
                "--name",
                pg_name,
                "--memory",
                self.postgres_memory,
                "--label",
                "cortex.benchmark.ephemeral=true",
                "--label",
                f"cortex.benchmark.namespace={namespace}",
                "-p",
                "127.0.0.1::5432",
                "-e",
                "POSTGRES_USER=cortex",
                "-e",
                f"POSTGRES_DB={pg_db}",
                "-e",
                "POSTGRES_PASSWORD",
                "-v",
                f"{self.init_sql_path.resolve()}:/docker-entrypoint-initdb.d/01-schema.sql:ro",
                self.postgres_image,
            ]
            pg_run = await asyncio.to_thread(self._run_host, pg_args, timeout=30.0, env=pg_env)
            if pg_run.returncode != 0:
                raise StoreIsolationError(
                    f"Failed to start disposable Postgres container: {(pg_run.stderr or pg_run.stdout).strip()}"
                )
            started_pg = True

            neo_env = _minimal_docker_env(extra_env={"NEO4J_AUTH": f"neo4j/{neo_password}"})
            neo_args = [
                self.docker_bin,
                "run",
                "-d",
                "--rm",
                "--name",
                neo_name,
                "--memory",
                self.neo4j_memory,
                "--label",
                "cortex.benchmark.ephemeral=true",
                "--label",
                f"cortex.benchmark.namespace={namespace}",
                "-p",
                "127.0.0.1::7687",
                "-e",
                "NEO4J_AUTH",
                self.neo4j_image,
            ]
            neo_run = await asyncio.to_thread(self._run_host, neo_args, timeout=30.0, env=neo_env)
            if neo_run.returncode != 0:
                raise StoreIsolationError(
                    f"Failed to start disposable Neo4j container: {(neo_run.stderr or neo_run.stdout).strip()}"
                )
            started_neo = True

            await self._wait_for_postgres(pg_name, pg_db)
            await self._wait_for_neo4j(neo_name)

            pg_port_proc = await asyncio.to_thread(
                self._run_host, [self.docker_bin, "port", pg_name, "5432/tcp"], timeout=10.0
            )
            if pg_port_proc.returncode != 0:
                raise StoreIsolationError(
                    f"Failed to inspect Postgres port for '{pg_name}': {(pg_port_proc.stderr or pg_port_proc.stdout).strip()}"
                )
            neo_port_proc = await asyncio.to_thread(
                self._run_host, [self.docker_bin, "port", neo_name, "7687/tcp"], timeout=10.0
            )
            if neo_port_proc.returncode != 0:
                raise StoreIsolationError(
                    f"Failed to inspect Neo4j port for '{neo_name}': {(neo_port_proc.stderr or neo_port_proc.stdout).strip()}"
                )

            pg_port = _parse_docker_mapped_port(pg_port_proc.stdout)
            neo_port = _parse_docker_mapped_port(neo_port_proc.stdout)
            store = ProvisionedStoreConfig(
                namespace=namespace,
                postgres_url=f"postgresql://cortex:{pg_password}@127.0.0.1:{pg_port}/{pg_db}",
                neo4j_uri=f"bolt://127.0.0.1:{neo_port}",
                neo4j_user="neo4j",
                neo4j_password=neo_password,
                postgres_container=pg_name,
                neo4j_container=neo_name,
                postgres_db=pg_db,
                postgres_port=pg_port,
                neo4j_port=neo_port,
                mode="ephemeral_docker",
            )
            assert_isolated_store_config(store)
            return store
        except Exception:
            if started_pg:
                await asyncio.to_thread(self._remove_container, pg_name)
            if started_neo:
                await asyncio.to_thread(self._remove_container, neo_name)
            raise

    async def teardown(self, store: ProvisionedStoreConfig) -> None:
        errors: list[str] = []
        for container in (store.postgres_container, store.neo4j_container):
            err = await asyncio.to_thread(self._remove_container, container)
            if err:
                errors.append(err)
        if errors:
            raise StoreIsolationError("Store cleanup failed: " + "; ".join(errors))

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


def execute_repo_tool(
    workspace: Path,
    tool_name: str,
    arguments: Mapping[str, Any],
    *,
    command_runner: CommandRunner | None = None,
    timeout_seconds: float | None = None,
) -> dict[str, Any]:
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
        if command_runner is None:
            raise SandboxUnavailableError(
                "run_tests requires an isolated container command_runner; host execution is disabled."
            )
        res = command_runner.run(
            workspace=workspace,
            command=["python3", "-m", "unittest", "discover", "-s", "tests", "-v"],
            timeout_seconds=timeout_seconds,
        )
        return {
            "ok": res.returncode == 0 and not res.timed_out,
            "returncode": res.returncode,
            "timed_out": res.timed_out,
            "stdout": res.stdout,
            "stderr": res.stderr,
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

    tracks_automatic_consolidation: bool = True
    consolidation_telemetry_confirmed: bool = True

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
            "telemetry_confirmed": True,
            "automatic_calls": 0,
            "llm_usage": {
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
                "cost_usd": 0.0,
            },
        }


class StdioMcpMemoryClient:
    """MCP stdio client compatible with both pre- and post-Tasks-12/14 server schemas."""

    # Class defaults remain False until connect() verifies the server exposes the read-only telemetry resource.
    tracks_automatic_consolidation: bool = False
    consolidation_telemetry_confirmed: bool = False
    supports_consolidation_telemetry_resource: bool = False

    def __init__(
        self,
        command: str,
        args: Sequence[str],
        env: Mapping[str, str] | None = None,
        cwd: str | Path | None = None,
    ) -> None:
        self.command = command
        self.args = list(args)
        self.env = dict(env) if env is not None else None
        self.cwd = Path(cwd) if cwd is not None else None
        self._owns_cwd = False
        self._effective_cwd: Path | None = None
        self._stack: AsyncExitStack | None = None
        self._session: Any = None
        self._tool_props: dict[str, set[str]] = {}
        self._resource_uris: set[str] = set()
        self._resource_templates: set[str] = set()

    async def connect(self) -> None:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        if self._session is not None:
            return
        if self.cwd is not None:
            effective_cwd = self.cwd
            self._owns_cwd = False
        else:
            effective_cwd = Path(tempfile.mkdtemp(prefix="cortex-mcp-cwd-"))
            self._owns_cwd = True
        self._effective_cwd = effective_cwd
        self._stack = AsyncExitStack()
        try:
            params = StdioServerParameters(
                command=self.command,
                args=self.args,
                env=self.env,
                cwd=str(effective_cwd),
            )
            read_stream, write_stream = await self._stack.enter_async_context(stdio_client(params))
            self._session = await self._stack.enter_async_context(ClientSession(read_stream, write_stream))
            await self._session.initialize()
            listed = await self._session.list_tools()
            self._tool_props = {
                tool.name: set((tool.inputSchema or {}).get("properties", {}).keys())
                for tool in listed.tools
            }
            self._resource_uris = set()
            self._resource_templates = set()
            if callable(getattr(self._session, "list_resources", None)):
                try:
                    listed_resources = await self._session.list_resources()
                    self._resource_uris = {
                        str(res.uri) for res in getattr(listed_resources, "resources", [])
                    }
                except Exception:
                    self._resource_uris = set()
            if callable(getattr(self._session, "list_resource_templates", None)):
                try:
                    listed_templates = await self._session.list_resource_templates()
                    self._resource_templates = {
                        str(tpl.uriTemplate) for tpl in getattr(listed_templates, "resourceTemplates", [])
                    }
                except Exception:
                    self._resource_templates = set()
            has_telemetry_resource = (
                CONSOLIDATION_TELEMETRY_URI in self._resource_uris
                or CONSOLIDATION_TELEMETRY_TEMPLATE in self._resource_templates
            )
            self.supports_consolidation_telemetry_resource = has_telemetry_resource
            self.tracks_automatic_consolidation = has_telemetry_resource
            self.consolidation_telemetry_confirmed = has_telemetry_resource
        except Exception:
            await self.close()
            raise

    async def read_consolidation_telemetry(self, session_id: str | None = None) -> dict[str, Any] | None:
        """Read the server's read-only process-scoped consolidation telemetry resource."""
        await self.connect()
        if session_id and CONSOLIDATION_TELEMETRY_TEMPLATE in self._resource_templates:
            uri = f"{CONSOLIDATION_TELEMETRY_URI}/{quote(session_id, safe='')}"
        elif CONSOLIDATION_TELEMETRY_URI in self._resource_uris:
            uri = CONSOLIDATION_TELEMETRY_URI
        else:
            return None
        from pydantic import AnyUrl

        result = await self._session.read_resource(AnyUrl(uri))
        contents = getattr(result, "contents", None) or []
        for item in contents:
            text = getattr(item, "text", None)
            if isinstance(text, str) and text.strip():
                decoded = json.loads(text)
                if isinstance(decoded, dict):
                    return decoded
        return None

    async def close(self) -> None:
        try:
            if self._stack is not None:
                await self._stack.aclose()
        finally:
            self._stack = None
            self._session = None
            if self._owns_cwd and self._effective_cwd is not None:
                shutil.rmtree(self._effective_cwd, ignore_errors=True)
            self._effective_cwd = None
            self._owns_cwd = False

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

    def __init__(
        self,
        api_key: str,
        *,
        command_runner: CommandRunner,
        max_tool_rounds: int = 8,
    ) -> None:
        if command_runner is None:
            raise SandboxUnavailableError(
                "AnthropicAgentAdapter requires an isolated container command_runner."
            )
        self.api_key = api_key
        self.command_runner = command_runner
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
                    res = execute_repo_tool(
                        ws,
                        tu.name,
                        dict(tu.input or {}),
                        command_runner=self.command_runner,
                    )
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

    def __init__(
        self,
        api_key: str,
        *,
        command_runner: CommandRunner,
        max_tool_rounds: int = 8,
    ) -> None:
        if command_runner is None:
            raise SandboxUnavailableError(
                "OpenAIAgentAdapter requires an isolated container command_runner."
            )
        self.api_key = api_key
        self.command_runner = command_runner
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
                    res = execute_repo_tool(
                        ws,
                        tc.function.name,
                        args,
                        command_runner=self.command_runner,
                    )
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
        "consolidation_tokens": "Background reflection model usage (manual and automatic calls) recorded separately via the read-only cortex://telemetry/consolidation MCP resource; marked incomplete/unconfirmed and excluded from total comparisons when usage is unavailable, calls fail, or session episodes remain pending.",
        "consolidation_cache_accounting_mode": "Derived from the reflection provider independently of the main arm (anthropic -> additive, openai -> inclusive; otherwise falls back to main arm cache_accounting_mode).",
        "pricing": "USD cost uses per-model input_per_mtok, cached_input_per_mtok (defaults to input_per_mtok), cache_creation_input_per_mtok (defaults to input_per_mtok), and output_per_mtok.",
        "mcp_isolation": "StdioMcpMemoryClient spawns the MCP child in an isolated empty temporary cwd (never loads checkout .env), absolutizes relative PYTHONPATH/VIRTUAL_ENV entries to preserve configured imports, allowlists only PATH/HOME/LANG/LC_ALL/TMPDIR/PYTHONPATH/VIRTUAL_ENV, and explicitly pins CORTEX_POSTGRES_URL, CORTEX_NEO4J_URI, CORTEX_NEO4J_USER, CORTEX_NEO4J_PASSWORD, CORTEX_LLM_PROVIDER (disabled when unset/disabled), CORTEX_LLM_MODEL (empty when disabled/unset), and CORTEX_LLM_API_KEY (empty when disabled/unset). Other CortexConfig fields use their declared defaults.",
        "sandbox_execution": "All agent run_tests calls and command_exit_zero checkpoints execute inside a disposable Docker container with --network none, --read-only, fixture-only :ro mount, no inherited secrets, bounded resources, and timeout; fails closed if unavailable.",
        "store_isolation": "Each live CortexMemory arm provisions disposable isolated Postgres and Neo4j containers with ephemeral credentials, refuses shared defaults, and guarantees failure-safe cleanup.",
        "ttft_ms": "Monotonic wall-clock milliseconds from request dispatch to first streamed token; null when non-streaming or unobserved.",
        "latency_ms": "Monotonic wall-clock milliseconds from turn dispatch to turn completion including in-turn repo tool calls; identical boundary for both arms.",
        "event_ingestion_latency_ms": "Monotonic wall-clock milliseconds for cortex_record_event MCP call on the CortexMemory arm.",
        "memory_query_latency_ms": "Monotonic wall-clock milliseconds for cortex_query_memory MCP call on the CortexMemory arm.",
        "cold_start": "True for the first run of each arm (unwarmed caches and fresh memory namespace); also noted per turn 1.",
        "paired_exclusion_policy": "A pair is excluded (comparable=false) when either arm is missing, failed, incomplete, has failed turns, lacks input_tokens, has asymmetric cache reporting (additive mode), or has incomplete/unconfirmed consolidation telemetry (including automatic calls).",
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
    *,
    command_runner: CommandRunner | None = None,
    timeout_seconds: float | None = None,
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
        if command_runner is None:
            raise SandboxUnavailableError(
                f"Executable checkpoint '{cp_id}' requires an isolated container command_runner; "
                "host execution is disabled."
            )
        res = command_runner.run(
            workspace=workspace,
            command=cmd,
            timeout_seconds=timeout_seconds,
        )
        if res.timed_out:
            return {
                "checkpoint_id": cp_id,
                "category": category,
                "passed": False,
                "reason": f"timed_out (exit_code={res.returncode})",
            }
        return {
            "checkpoint_id": cp_id,
            "category": category,
            "passed": res.returncode == 0,
            "reason": f"exit_code={res.returncode}",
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
    telemetry_status: str = "unconfirmed",
    telemetry_source: str | None = None,
    automatic_calls_tracked: bool = False,
    automatic_calls: int | None = None,
    incomplete_reasons: Sequence[str] | None = None,
) -> dict[str, Any]:
    if telemetry_status not in {"complete", "incomplete", "unconfirmed", "not_applicable"}:
        raise ValueError(f"Unsupported consolidation telemetry_status: {telemetry_status}")
    known_zero = telemetry_status in {"complete", "not_applicable"}
    reasons = list(incomplete_reasons or [])
    return {
        "model": model,
        "provider": provider,
        "telemetry_status": telemetry_status,
        "telemetry_source": telemetry_source,
        "automatic_calls_tracked": bool(automatic_calls_tracked),
        "automatic_calls": automatic_calls,
        "manual_calls": 0,
        "input_tokens": 0 if known_zero else None,
        "output_tokens": 0 if known_zero else None,
        "cache_read_input_tokens": 0 if known_zero else None,
        "cache_creation_input_tokens": 0 if known_zero else None,
        "manual_input_tokens": 0 if known_zero else None,
        "manual_output_tokens": 0 if known_zero else None,
        "automatic_input_tokens": 0 if known_zero else None,
        "automatic_output_tokens": 0 if known_zero else None,
        "events_consolidated": 0,
        "graph_mutations": {"added": 0, "updated": 0, "invalidated": 0, "noop": 0},
        "calls": 0,
        "latency_ms": 0.0,
        "cost_usd": 0.0 if known_zero else None,
        "incomplete_reasons": reasons,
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
    store_isolation: dict[str, Any] | None = None,
    cleanup_error: str | None = None,
    started_at: str | None = None,
    finished_at: str | None = None,
    wall_clock_seconds: float | None = None,
) -> dict[str, Any]:
    default_consol = (
        empty_consolidation_usage(telemetry_status="not_applicable", automatic_calls_tracked=True, automatic_calls=0)
        if arm == "baseline"
        else empty_consolidation_usage(
            telemetry_status="unconfirmed",
            incomplete_reasons=["consolidation_telemetry_unconfirmed"],
        )
    )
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
        "cleanup_error": cleanup_error,
        "store_isolation": dict(store_isolation) if store_isolation is not None else None,
        "turns": list(turns),
        "consolidation": dict(consolidation) if consolidation is not None else default_consol,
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


def _sum_present_ints(values: Sequence[int | None]) -> int | None:
    present = [int(v) for v in values if v is not None]
    return sum(present) if present else None


def _provider_cache_accounting_mode(provider: str | None, *, default_mode: str = "inclusive") -> str:
    """Return provider-specific cache accounting mode, falling back to default_mode."""
    if provider is None:
        return default_mode
    normalized = str(provider).strip().lower()
    if normalized == "anthropic":
        return "additive"
    if normalized == "openai":
        return "inclusive"
    return default_mode


def _consolidation_cache_accounting_mode(
    consol: Mapping[str, Any],
    *,
    default_mode: str = "inclusive",
) -> str:
    explicit = consol.get("cache_accounting_mode")
    if explicit in {"inclusive", "additive"}:
        return str(explicit)
    return _provider_cache_accounting_mode(consol.get("provider"), default_mode=default_mode)


def _is_non_negative_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= 0


def _optional_non_negative_int(value: Any) -> int | None:
    return int(value) if _is_non_negative_int(value) else None


def _consolidation_effective_input_tokens(
    consol: Mapping[str, Any],
    cache_accounting_mode: str,
) -> int | None:
    raw_in = consol.get("input_tokens")
    if raw_in is None:
        return None
    if cache_accounting_mode == "inclusive":
        return int(raw_in)
    total = int(raw_in)
    cr = consol.get("cache_read_input_tokens")
    cc = consol.get("cache_creation_input_tokens")
    if cr is not None:
        total += int(cr)
    if cc is not None:
        total += int(cc)
    return total


def _apply_consolidation_telemetry_snapshot(
    consolidation: dict[str, Any],
    snapshot: Mapping[str, Any] | None,
    *,
    events_recorded: int,
    consolidation_model: str | None,
    consolidation_provider: str | None,
) -> None:
    """Apply authoritative process-scoped resource counters without double counting manual tool data."""
    reasons: list[str] = []

    def _add_reason(reason: str) -> None:
        if reason not in reasons:
            reasons.append(reason)

    consolidation["telemetry_source"] = "mcp_resource"
    if snapshot is None:
        consolidation["telemetry_status"] = "incomplete"
        consolidation["automatic_calls_tracked"] = False
        consolidation["automatic_calls"] = None
        for key in (
            "input_tokens",
            "output_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
            "manual_input_tokens",
            "manual_output_tokens",
            "manual_cache_read_input_tokens",
            "manual_cache_creation_input_tokens",
            "automatic_input_tokens",
            "automatic_output_tokens",
            "automatic_cache_read_input_tokens",
            "automatic_cache_creation_input_tokens",
            "cost_usd",
        ):
            consolidation[key] = None
        _add_reason("consolidation_telemetry_resource_unavailable")
        consolidation["incomplete_reasons"] = reasons
        return

    if snapshot.get("schema_version") != 1:
        _add_reason("consolidation_telemetry_schema_unsupported")
    if snapshot.get("scope") != "process":
        _add_reason("consolidation_telemetry_scope_invalid")

    if snapshot.get("provider") is not None:
        consolidation["provider"] = snapshot.get("provider")
    elif consolidation_provider is not None:
        consolidation["provider"] = consolidation_provider
    if snapshot.get("model") is not None:
        consolidation["model"] = snapshot.get("model")
    elif consolidation_model is not None:
        consolidation["model"] = consolidation_model

    auto_tracked = snapshot.get("automatic_calls_tracked") is True
    consolidation["automatic_calls_tracked"] = auto_tracked
    if not auto_tracked:
        _add_reason("automatic_consolidation_telemetry_unavailable")

    for count_key in (
        "manual_calls",
        "automatic_calls",
        "calls",
        "failed_calls",
        "batch_failures",
        "usage_unavailable_calls",
        "in_flight_calls",
        "events_consolidated",
    ):
        val = snapshot.get(count_key)
        if _is_non_negative_int(val):
            consolidation[count_key] = int(val)
        elif count_key == "automatic_calls":
            consolidation[count_key] = None

    muts = snapshot.get("graph_mutations")
    if isinstance(muts, Mapping):
        consolidation["graph_mutations"] = {
            k: int(muts.get(k, 0) or 0) if _is_non_negative_int(muts.get(k, 0)) else 0
            for k in ("added", "updated", "invalidated", "noop")
        }

    pending_raw = snapshot.get("pending_episodes")
    pending = int(pending_raw) if _is_non_negative_int(pending_raw) else None
    settled = snapshot.get("settled")
    consolidation["pending_episodes"] = pending
    consolidation["settled"] = settled if isinstance(settled, bool) else None

    for ir in snapshot.get("incomplete_reasons") or []:
        ir_str = str(ir)
        # When zero events were recorded and usage is clean, missing DB pending count is harmless.
        if (
            events_recorded == 0
            and pending is None
            and ir_str == "pending_episode_count_unavailable"
            and snapshot.get("usage_complete") is True
            and int(consolidation.get("in_flight_calls") or 0) == 0
        ):
            continue
        _add_reason(ir_str)

    if int(consolidation.get("failed_calls") or 0) > 0 or int(consolidation.get("batch_failures") or 0) > 0:
        _add_reason("consolidation_call_failed")
    if int(consolidation.get("usage_unavailable_calls") or 0) > 0:
        _add_reason("provider_usage_unavailable")
    if int(consolidation.get("in_flight_calls") or 0) > 0:
        _add_reason("consolidation_in_flight")

    if events_recorded > 0:
        if pending is None:
            _add_reason("pending_episode_count_unavailable")
        elif pending > 0 or settled is not True:
            _add_reason("pending_episodes_unsettled")
    elif pending is not None and pending > 0:
        _add_reason("pending_episodes_unsettled")

    for src_key in (
        "manual_input_tokens",
        "manual_output_tokens",
        "manual_cache_read_input_tokens",
        "manual_cache_creation_input_tokens",
        "automatic_input_tokens",
        "automatic_output_tokens",
        "automatic_cache_read_input_tokens",
        "automatic_cache_creation_input_tokens",
    ):
        consolidation[src_key] = _optional_non_negative_int(snapshot.get(src_key))

    in_tok = _optional_non_negative_int(snapshot.get("input_tokens"))
    out_tok = _optional_non_negative_int(snapshot.get("output_tokens"))
    cr_tok = _optional_non_negative_int(snapshot.get("cache_read_input_tokens"))
    cc_tok = _optional_non_negative_int(snapshot.get("cache_creation_input_tokens"))

    if in_tok is None or out_tok is None:
        _add_reason("missing_consolidation_tokens")

    zero_event_clean = (
        events_recorded == 0
        and pending in (None, 0)
        and snapshot.get("usage_complete") is True
        and int(consolidation.get("in_flight_calls") or 0) == 0
        and snapshot.get("telemetry_status") in {"complete", "unconfirmed"}
    )
    if snapshot.get("telemetry_status") != "complete" and not zero_event_clean:
        _add_reason("consolidation_telemetry_incomplete")

    if not reasons:
        consolidation["telemetry_status"] = "complete"
        consolidation["input_tokens"] = in_tok
        consolidation["output_tokens"] = out_tok
        consolidation["cache_read_input_tokens"] = cr_tok if cr_tok is not None else 0
        consolidation["cache_creation_input_tokens"] = cc_tok if cc_tok is not None else 0
        consolidation["incomplete_reasons"] = []
        if int(consolidation.get("calls") or 0) == 0:
            consolidation["cost_usd"] = 0.0
        else:
            # Leave cost_usd for summarize_runs to compute from configured pricing (never fabricate rates).
            consolidation["cost_usd"] = None
    else:
        consolidation["telemetry_status"] = "incomplete"
        consolidation["input_tokens"] = None
        consolidation["output_tokens"] = None
        consolidation["cache_read_input_tokens"] = None
        consolidation["cache_creation_input_tokens"] = None
        consolidation["cost_usd"] = None
        consolidation["incomplete_reasons"] = reasons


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
    cache_read_input_tokens: int | None = None,
    cache_creation_input_tokens: int | None = None,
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
    cache_create_rate = float(rates.get("cache_creation_input_per_mtok", in_rate))
    cache_read = int(cache_read_input_tokens or 0)
    cache_create = int(cache_creation_input_tokens or 0)
    if cache_accounting_mode == "inclusive":
        uncached = max(0, int(input_tokens) - cache_read - cache_create)
    else:
        uncached = int(input_tokens)
    return (
        (uncached / 1_000_000.0) * in_rate
        + (cache_read / 1_000_000.0) * cached_rate
        + (cache_create / 1_000_000.0) * cache_create_rate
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
        if run.get("cleanup_error"):
            failures.append(
                {
                    "pair_id": pid,
                    "arm": arm,
                    "status": "cleanup_failed",
                    "error": str(run.get("cleanup_error")),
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
            t_status = consol.get("telemetry_status")
            auto_tracked = consol.get("automatic_calls_tracked")
            incomplete_reasons = [str(r) for r in (consol.get("incomplete_reasons") or [])]
            if t_status in {"incomplete", "unconfirmed"}:
                reasons.append("consolidation_telemetry_incomplete")
                for ir in incomplete_reasons:
                    if ir not in reasons:
                        reasons.append(ir)
                if auto_tracked is False and "automatic_consolidation_telemetry_unavailable" not in reasons:
                    reasons.append("automatic_consolidation_telemetry_unavailable")
                if consol.get("input_tokens") is None and "missing_consolidation_tokens" not in reasons:
                    reasons.append("missing_consolidation_tokens")
            elif t_status == "complete":
                if consol.get("input_tokens") is None or consol.get("output_tokens") is None:
                    reasons.append("missing_consolidation_tokens")
                if auto_tracked is False:
                    reasons.append("automatic_consolidation_telemetry_unavailable")
            elif t_status is None:
                # Backward-compatible check for manually constructed consolidation dicts.
                if auto_tracked is False:
                    reasons.append("automatic_consolidation_telemetry_unavailable")
                consol_ran_with_model = bool(consol.get("calls", 0) > 0 and consol.get("model"))
                if consol_ran_with_model and consol.get("input_tokens") is None:
                    reasons.append("missing_consolidation_tokens")
            elif t_status != "not_applicable":
                reasons.append("consolidation_telemetry_incomplete")

        if baseline is not None and cortex is not None and cache_accounting_mode == "additive":
            b_has_cache = any(t.get("cache_read_input_tokens") is not None for t in baseline.get("turns", []))
            c_has_cache = any(t.get("cache_read_input_tokens") is not None for t in cortex.get("turns", []))
            if b_has_cache != c_has_cache:
                reasons.append("asymmetric_cache_accounting")

        comparable = len(reasons) == 0
        cortex_consol = (cortex.get("consolidation") or {}) if cortex is not None else {}
        pair_consol_status = cortex_consol.get("telemetry_status")
        if pair_consol_status is None:
            if cortex is None:
                pair_consol_status = "missing"
            elif cortex_consol.get("automatic_calls_tracked") is False or (
                cortex_consol.get("calls", 0) > 0
                and cortex_consol.get("model")
                and cortex_consol.get("input_tokens") is None
            ):
                pair_consol_status = "incomplete"
            else:
                pair_consol_status = "complete"
        pair_consol_complete = (
            pair_consol_status == "complete"
            and cortex is not None
            and not any(
                r in reasons
                for r in (
                    "consolidation_telemetry_incomplete",
                    "missing_consolidation_tokens",
                    "automatic_consolidation_telemetry_unavailable",
                )
            )
        )
        consol_cache_mode = (
            _consolidation_cache_accounting_mode(cortex_consol, default_mode=cache_accounting_mode)
            if cortex is not None
            else None
        )
        entry: dict[str, Any] = {
            "pair_id": pid,
            "comparable": comparable,
            "exclusion_reasons": reasons,
            "consolidation_telemetry_status": pair_consol_status,
            "consolidation_cache_accounting_mode": consol_cache_mode,
            "consolidation_cost_complete": pair_consol_complete,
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
            effective_consol_mode = consol_cache_mode or cache_accounting_mode
            c_consol_in = _consolidation_effective_input_tokens(consol, effective_consol_mode) or 0
            c_total_in = c_hot_in + c_consol_in

            hot_pct = ((b_in - c_hot_in) / b_in * 100.0) if b_in > 0 else None
            total_pct = ((b_in - c_total_in) / b_in * 100.0) if b_in > 0 else None

            b_out = _sum_optional([t.get("output_tokens") for t in baseline.get("turns", [])])
            c_out = _sum_optional([t.get("output_tokens") for t in cortex.get("turns", [])])
            b_cache_read = _sum_present_ints([t.get("cache_read_input_tokens") for t in baseline.get("turns", [])])
            c_cache_read = _sum_present_ints([t.get("cache_read_input_tokens") for t in cortex.get("turns", [])])
            b_cache_create = _sum_present_ints(
                [t.get("cache_creation_input_tokens") for t in baseline.get("turns", [])]
            )
            c_cache_create = _sum_present_ints(
                [t.get("cache_creation_input_tokens") for t in cortex.get("turns", [])]
            )
            b_raw_in = _sum_optional([t.get("input_tokens") for t in baseline.get("turns", [])])
            c_raw_in = _sum_optional([t.get("input_tokens") for t in cortex.get("turns", [])])

            b_cost = _compute_cost_usd(
                model=model,
                input_tokens=b_raw_in,
                output_tokens=b_out,
                cache_read_input_tokens=b_cache_read,
                cache_creation_input_tokens=b_cache_create,
                pricing=pricing,
                cache_accounting_mode=cache_accounting_mode,
            )
            c_hot_cost = _compute_cost_usd(
                model=model,
                input_tokens=c_raw_in,
                output_tokens=c_out,
                cache_read_input_tokens=c_cache_read,
                cache_creation_input_tokens=c_cache_create,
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
                    cache_creation_input_tokens=consol.get("cache_creation_input_tokens"),
                    pricing=pricing,
                    cache_accounting_mode=effective_consol_mode,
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
        consol_incomplete_reasons: list[str] = []
        consol_statuses: set[str] = set()
        for r in arm_runs:
            c = r.get("consolidation") or {}
            st = c.get("telemetry_status")
            if st is None:
                if arm_name == "baseline":
                    st = "not_applicable"
                elif c.get("automatic_calls_tracked") is False or (
                    c.get("calls", 0) > 0 and c.get("model") and c.get("input_tokens") is None
                ):
                    st = "incomplete"
                else:
                    st = "complete"
            consol_statuses.add(str(st))
            for ir in c.get("incomplete_reasons") or []:
                if str(ir) not in consol_incomplete_reasons:
                    consol_incomplete_reasons.append(str(ir))
            if st in {"incomplete", "unconfirmed"} and c.get("automatic_calls_tracked") is False:
                if "automatic_consolidation_telemetry_unavailable" not in consol_incomplete_reasons:
                    consol_incomplete_reasons.append("automatic_consolidation_telemetry_unavailable")
        if arm_name == "baseline":
            arm_consol_status = "not_applicable"
            arm_consol_complete = True
        elif not arm_runs:
            arm_consol_status = "unconfirmed"
            arm_consol_complete = False
        elif consol_statuses <= {"complete", "not_applicable"} and not consol_incomplete_reasons:
            arm_consol_status = "complete"
            arm_consol_complete = True
        elif "incomplete" in consol_statuses:
            arm_consol_status = "incomplete"
            arm_consol_complete = False
        else:
            arm_consol_status = "unconfirmed"
            arm_consol_complete = False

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
            "consolidation_telemetry_status": arm_consol_status,
            "consolidation_cost_complete": arm_consol_complete,
            "consolidation_incomplete_reasons": consol_incomplete_reasons,
            "consolidation_input_tokens": (
                _sum_optional(consol_in_list) if arm_runs and arm_consol_complete else None
            ),
            "consolidation_output_tokens": (
                _sum_optional(consol_out_list) if arm_runs and arm_consol_complete else None
            ),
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
        "consolidation_telemetry_status": arms_summary["cortex"]["consolidation_telemetry_status"],
        "consolidation_cost_complete": arms_summary["cortex"]["consolidation_cost_complete"],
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
    memory_store_provisioner: MemoryStoreProvisioner | None,
    mcp_client_factory: Callable[[ProvisionedStoreConfig], MemoryClient] | None,
    command_runner: CommandRunner | None,
    seen_postgres_targets: set[tuple[str, int, str]],
    seen_neo4j_targets: set[tuple[str, int]],
    cold_start: bool,
    working_window_turns: int,
    memory_max_tokens: int,
    context_budget_ceiling: int,
    consolidation_model: str | None,
    consolidation_provider: str | None,
    timeout_seconds: float,
    max_turns: int | None,
    consolidation_settle_timeout_seconds: float = DEFAULT_CONSOLIDATION_SETTLE_TIMEOUT_SECONDS,
    consolidation_settle_poll_interval_seconds: float = DEFAULT_CONSOLIDATION_SETTLE_POLL_INTERVAL_SECONDS,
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

    if arm == "cortex" and memory_store_provisioner is None and memory_client_factory is None:
        raise ValueError("CortexMemory arm requires a memory_store_provisioner or memory_client_factory")

    started_iso = _utc_now_iso()
    wall_start = time.perf_counter()
    turn_records: list[dict[str, Any]] = []
    history: list[dict[str, str]] = []
    memory_events_log: list[dict[str, Any]] = []
    provisioned_store: ProvisionedStoreConfig | None = None
    memory_client: MemoryClient | None = None
    store_isolation: dict[str, Any] | None = None
    cleanup_error: str | None = None
    status = "completed"
    run_error: str | None = None

    if arm == "baseline":
        consolidation = empty_consolidation_usage(
            telemetry_status="not_applicable",
            telemetry_source="not_applicable",
            automatic_calls_tracked=True,
            automatic_calls=0,
        )
    else:
        consolidation = empty_consolidation_usage(
            model=consolidation_model,
            provider=consolidation_provider,
            telemetry_status="unconfirmed",
            telemetry_source="unconfirmed",
            automatic_calls_tracked=False,
            automatic_calls=None,
            incomplete_reasons=["automatic_consolidation_telemetry_unavailable"],
        )

    def _mark_consolidation_incomplete(reason: str) -> None:
        consolidation["telemetry_status"] = "incomplete"
        if reason not in consolidation["incomplete_reasons"]:
            consolidation["incomplete_reasons"].append(reason)
        consolidation["input_tokens"] = None
        consolidation["output_tokens"] = None
        consolidation["cache_read_input_tokens"] = None
        consolidation["cache_creation_input_tokens"] = None
        consolidation["cost_usd"] = None

    effective_max_tokens = min(memory_max_tokens, context_budget_ceiling)
    client_tracks_auto = False
    has_telemetry_resource = False
    events_recorded = 0

    try:
        if arm == "cortex":
            if memory_store_provisioner is not None:
                provisioned_store = await memory_store_provisioner.provision(memory_namespace)
                assert_isolated_store_config(
                    provisioned_store,
                    seen_postgres_targets=seen_postgres_targets,
                    seen_neo4j_targets=seen_neo4j_targets,
                )
                seen_postgres_targets.add(_normalize_pg_target(provisioned_store.postgres_url))
                seen_neo4j_targets.add(_normalize_neo4j_target(provisioned_store.neo4j_uri))
                store_isolation = {
                    "mode": provisioned_store.mode,
                    "isolated": True,
                    "namespace": provisioned_store.namespace,
                    "postgres_container": provisioned_store.postgres_container,
                    "neo4j_container": provisioned_store.neo4j_container,
                    "postgres_db": provisioned_store.postgres_db,
                    "postgres_port": provisioned_store.postgres_port,
                    "neo4j_port": provisioned_store.neo4j_port,
                    "cleanup_succeeded": None,
                }
                if mcp_client_factory is not None:
                    memory_client = mcp_client_factory(provisioned_store)
                else:
                    mcp_env = build_isolated_mcp_env(
                        provisioned_store,
                        consolidation_provider=consolidation_provider,
                        consolidation_model=consolidation_model,
                    )
                    memory_client = StdioMcpMemoryClient(sys.executable, ["-m", "cortex.mcp.server"], env=mcp_env)
            else:
                assert memory_client_factory is not None
                memory_client = memory_client_factory(memory_namespace)
                store_isolation = {
                    "mode": "injected_factory",
                    "isolated": None,
                    "namespace": memory_namespace,
                    "cleanup_succeeded": None,
                }

            await memory_client.connect()
            has_telemetry_resource = bool(
                getattr(memory_client, "supports_consolidation_telemetry_resource", False)
            )
            client_tracks_auto = bool(getattr(memory_client, "tracks_automatic_consolidation", False))
            client_telemetry_confirmed = bool(getattr(memory_client, "consolidation_telemetry_confirmed", False))
            if has_telemetry_resource:
                consolidation = empty_consolidation_usage(
                    model=consolidation_model,
                    provider=consolidation_provider,
                    telemetry_status="unconfirmed",
                    telemetry_source="mcp_resource",
                    automatic_calls_tracked=client_tracks_auto,
                    automatic_calls=0 if client_tracks_auto else None,
                    incomplete_reasons=["consolidation_telemetry_unconfirmed"],
                )
            elif client_tracks_auto and client_telemetry_confirmed:
                consolidation = empty_consolidation_usage(
                    model=consolidation_model,
                    provider=consolidation_provider,
                    telemetry_status="complete",
                    telemetry_source="client_confirmed",
                    automatic_calls_tracked=True,
                    automatic_calls=0,
                    incomplete_reasons=[],
                )
            else:
                reasons = []
                if not client_tracks_auto:
                    reasons.append("automatic_consolidation_telemetry_unavailable")
                if not client_telemetry_confirmed:
                    reasons.append("consolidation_telemetry_unconfirmed")
                consolidation = empty_consolidation_usage(
                    model=consolidation_model,
                    provider=consolidation_provider,
                    telemetry_status="unconfirmed",
                    telemetry_source="unconfirmed",
                    automatic_calls_tracked=client_tracks_auto,
                    automatic_calls=0 if client_tracks_auto else None,
                    incomplete_reasons=reasons,
                )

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
                    events_recorded += 1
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
                    consolidation["latency_ms"] = float(consolidation["latency_ms"] or 0.0) + c_ms
                    if not has_telemetry_resource:
                        consolidation["calls"] = int(consolidation["calls"]) + 1
                        consolidation["manual_calls"] = int(consolidation["manual_calls"]) + 1
                        ev_count = int(
                            c_res.get("events_consolidated", c_res.get("consolidated_count", 0)) or 0
                        )
                        consolidation["events_consolidated"] = int(consolidation["events_consolidated"]) + ev_count
                        muts = c_res.get("graph_mutations") or {}
                        for k in ("added", "updated", "invalidated", "noop"):
                            consolidation["graph_mutations"][k] += int(muts.get(k, 0) or 0)

                        usage = c_res.get("llm_usage") or c_res.get("usage")
                        has_manual_usage = (
                            isinstance(usage, Mapping)
                            and usage.get("input_tokens") is not None
                            and usage.get("output_tokens") is not None
                        )
                        if has_manual_usage:
                            assert isinstance(usage, Mapping)
                            consolidation["manual_input_tokens"] = int(
                                consolidation["manual_input_tokens"] or 0
                            ) + int(usage["input_tokens"])
                            consolidation["manual_output_tokens"] = int(
                                consolidation["manual_output_tokens"] or 0
                            ) + int(usage["output_tokens"])
                        else:
                            _mark_consolidation_incomplete("missing_consolidation_tokens")

                        auto_calls_reported = c_res.get("automatic_calls")
                        auto_usage = c_res.get("automatic_usage")
                        if auto_calls_reported is not None:
                            consolidation["automatic_calls"] = int(auto_calls_reported)
                            if int(auto_calls_reported) > 0:
                                has_auto_usage = (
                                    isinstance(auto_usage, Mapping)
                                    and auto_usage.get("input_tokens") is not None
                                    and auto_usage.get("output_tokens") is not None
                                )
                                if has_auto_usage:
                                    assert isinstance(auto_usage, Mapping)
                                    consolidation["automatic_input_tokens"] = int(
                                        consolidation["automatic_input_tokens"] or 0
                                    ) + int(auto_usage["input_tokens"])
                                    consolidation["automatic_output_tokens"] = int(
                                        consolidation["automatic_output_tokens"] or 0
                                    ) + int(auto_usage["output_tokens"])
                                else:
                                    _mark_consolidation_incomplete("missing_automatic_consolidation_tokens")

                        if not client_tracks_auto or c_res.get("telemetry_confirmed") is not True:
                            if not client_tracks_auto:
                                _mark_consolidation_incomplete("automatic_consolidation_telemetry_unavailable")
                            elif c_res.get("telemetry_confirmed") is not True:
                                _mark_consolidation_incomplete("consolidation_telemetry_unconfirmed")

                        if consolidation["telemetry_status"] == "complete":
                            assert isinstance(usage, Mapping)
                            for uk in (
                                "input_tokens",
                                "output_tokens",
                                "cache_read_input_tokens",
                                "cache_creation_input_tokens",
                            ):
                                add_val = int(usage.get(uk) or 0)
                                if isinstance(auto_usage, Mapping):
                                    add_val += int(auto_usage.get(uk) or 0)
                                if consolidation[uk] is not None:
                                    consolidation[uk] = int(consolidation[uk]) + add_val
                            call_cost = usage.get("cost_usd")
                            auto_cost = auto_usage.get("cost_usd") if isinstance(auto_usage, Mapping) else 0.0
                            if call_cost is not None and auto_cost is not None and consolidation["cost_usd"] is not None:
                                consolidation["cost_usd"] = float(consolidation["cost_usd"]) + float(call_cost) + float(
                                    auto_cost
                                )
                            elif consolidation_model is not None and consolidation_provider not in {None, "disabled"}:
                                consolidation["cost_usd"] = None

            assertion_outcomes = [
                evaluate_checkpoint(
                    cp,
                    workspace,
                    resp.response_text,
                    memory_events_log,
                    command_runner=command_runner,
                )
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
        if arm == "cortex" and memory_client is not None and has_telemetry_resource:
            read_telemetry = getattr(memory_client, "read_consolidation_telemetry", None)
            snapshot: dict[str, Any] | None = None
            if callable(read_telemetry):
                deadline = time.monotonic() + max(0.0, float(consolidation_settle_timeout_seconds))
                poll_interval = max(0.01, float(consolidation_settle_poll_interval_seconds))
                try:
                    while True:
                        snapshot = await read_telemetry(session_id=session_id)
                        if snapshot is None:
                            break
                        in_flight = int(snapshot.get("in_flight_calls") or 0)
                        pending_raw = snapshot.get("pending_episodes")
                        pending_val = int(pending_raw) if _is_non_negative_int(pending_raw) else None
                        failed_now = (
                            int(snapshot.get("failed_calls") or 0) > 0
                            or int(snapshot.get("batch_failures") or 0) > 0
                            or int(snapshot.get("usage_unavailable_calls") or 0) > 0
                        )
                        is_settled = (
                            (pending_val == 0 and in_flight == 0 and snapshot.get("settled") is True)
                            or (events_recorded == 0 and pending_val is None and in_flight == 0)
                        )
                        if is_settled or (failed_now and in_flight == 0):
                            break
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        await asyncio.sleep(min(poll_interval, remaining))
                except Exception:
                    snapshot = None
            _apply_consolidation_telemetry_snapshot(
                consolidation,
                snapshot,
                events_recorded=events_recorded,
                consolidation_model=consolidation_model,
                consolidation_provider=consolidation_provider,
            )
        close_err: str | None = None
        if memory_client is not None:
            try:
                await memory_client.close()
            except Exception as exc:
                close_err = f"memory_client.close failed: {type(exc).__name__}: {exc}"
        if provisioned_store is not None and memory_store_provisioner is not None:
            try:
                await memory_store_provisioner.teardown(provisioned_store)
                if store_isolation is not None:
                    store_isolation["cleanup_succeeded"] = True
                if close_err:
                    cleanup_error = close_err
            except Exception as exc:
                teardown_err = f"store teardown failed: {type(exc).__name__}: {exc}"
                cleanup_error = f"{close_err}; {teardown_err}" if close_err else teardown_err
                if store_isolation is not None:
                    store_isolation["cleanup_succeeded"] = False
        elif close_err:
            cleanup_error = close_err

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
        cleanup_error=cleanup_error,
        store_isolation=store_isolation,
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
    memory_store_provisioner: MemoryStoreProvisioner | None = None,
    mcp_client_factory: Callable[[ProvisionedStoreConfig], MemoryClient] | None = None,
    command_runner: CommandRunner | None = None,
    workspace_root: Path | None = None,
    keep_workspaces: bool = False,
    cache_accounting_mode: str = "inclusive",
    working_window_turns: int | None = None,
    memory_max_tokens: int | None = None,
    context_budget_ceiling: int | None = None,
    consolidation_model: str | None = None,
    consolidation_provider: str | None = None,
    consolidation_settle_timeout_seconds: float = DEFAULT_CONSOLIDATION_SETTLE_TIMEOUT_SECONDS,
    consolidation_settle_poll_interval_seconds: float = DEFAULT_CONSOLIDATION_SETTLE_POLL_INTERVAL_SECONDS,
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

    # Fail closed before starting any arm if an executable checkpoint lacks a sandbox runner.
    active_turn_nums = {int(t["turn"]) for t in scenario["turns"][:expected_turns]}
    has_exec_checkpoint = any(
        int(cp["turn"]) in active_turn_nums and (cp.get("verifier") or {}).get("type") == "command_exit_zero"
        for cp in scenario.get("checkpoints", [])
    )
    if has_exec_checkpoint and command_runner is None:
        raise SandboxUnavailableError(
            "Scenario includes command_exit_zero checkpoints; an isolated container command_runner is required."
        )

    created_temp = workspace_root is None
    ws_root = workspace_root or Path(tempfile.mkdtemp(prefix="cortex-bench-"))
    ws_root.mkdir(parents=True, exist_ok=True)

    runs: list[dict[str, Any]] = []
    seen_arms: set[str] = set()
    seen_postgres_targets: set[tuple[str, int, str]] = set()
    seen_neo4j_targets: set[tuple[str, int]] = set()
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
                    memory_store_provisioner=memory_store_provisioner,
                    mcp_client_factory=mcp_client_factory,
                    command_runner=command_runner,
                    seen_postgres_targets=seen_postgres_targets,
                    seen_neo4j_targets=seen_neo4j_targets,
                    cold_start=cold_start,
                    working_window_turns=win_turns,
                    memory_max_tokens=mem_tokens,
                    context_budget_ceiling=ceiling,
                    consolidation_model=consolidation_model,
                    consolidation_provider=consolidation_provider,
                    timeout_seconds=timeout_seconds,
                    max_turns=max_turns,
                    consolidation_settle_timeout_seconds=consolidation_settle_timeout_seconds,
                    consolidation_settle_poll_interval_seconds=consolidation_settle_poll_interval_seconds,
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
    parser.add_argument(
        "--sandbox-image",
        default=DEFAULT_SANDBOX_IMAGE,
        help="Local Docker image for isolated fixture test and checkpoint execution.",
    )
    parser.add_argument(
        "--sandbox-timeout-seconds",
        type=float,
        default=DEFAULT_SANDBOX_TIMEOUT_SECONDS,
        help="Per-command timeout inside the isolated container sandbox.",
    )
    parser.add_argument(
        "--sandbox-memory",
        default=DEFAULT_SANDBOX_MEMORY,
        help="Docker memory limit (and swap cap) for sandbox containers.",
    )
    parser.add_argument(
        "--sandbox-cpus",
        type=float,
        default=DEFAULT_SANDBOX_CPUS,
        help="Docker CPU quota for sandbox containers.",
    )
    parser.add_argument(
        "--sandbox-pids-limit",
        type=int,
        default=DEFAULT_SANDBOX_PIDS_LIMIT,
        help="Docker PIDs limit for sandbox containers.",
    )
    parser.add_argument(
        "--postgres-image",
        default=DEFAULT_POSTGRES_IMAGE,
        help="Local Docker image for disposable per-arm Postgres stores.",
    )
    parser.add_argument(
        "--neo4j-image",
        default=DEFAULT_NEO4J_IMAGE,
        help="Local Docker image for disposable per-arm Neo4j stores.",
    )
    parser.add_argument(
        "--store-readiness-timeout-seconds",
        type=float,
        default=DEFAULT_STORE_READINESS_TIMEOUT_SECONDS,
        help="Startup readiness timeout per disposable Postgres/Neo4j container.",
    )
    parser.add_argument(
        "--consolidation-settle-timeout-seconds",
        type=float,
        default=DEFAULT_CONSOLIDATION_SETTLE_TIMEOUT_SECONDS,
        help="Bounded wait for pending session episodes to consolidate before reading final telemetry.",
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
    else:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            parser.error("Live benchmark with --provider openai requires OPENAI_API_KEY to be set.")

    sandbox_runner = DockerSandboxRunner(
        image=args.sandbox_image,
        timeout_seconds=args.sandbox_timeout_seconds,
        memory_limit=args.sandbox_memory,
        cpus=args.sandbox_cpus,
        pids_limit=args.sandbox_pids_limit,
    )
    store_provisioner = DockerMemoryStoreProvisioner(
        postgres_image=args.postgres_image,
        neo4j_image=args.neo4j_image,
        init_sql_path=DEFAULT_POSTGRES_INIT_SQL,
        readiness_timeout_seconds=args.store_readiness_timeout_seconds,
    )

    # Fail closed before instantiating adapters, provisioning stores, or calling any live API.
    try:
        sandbox_runner.verify_available()
        store_provisioner.verify_available()
    except (SandboxUnavailableError, StoreIsolationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.provider == "anthropic":
        agent: AgentAdapter = AnthropicAgentAdapter(api_key=api_key, command_runner=sandbox_runner)
    else:
        agent = OpenAIAgentAdapter(api_key=api_key, command_runner=sandbox_runner)

    mcp_args = args.mcp_args if args.mcp_args is not None else ["-m", "cortex.mcp.server"]
    consolidation_api_key = (
        os.environ.get("CORTEX_LLM_API_KEY")
        if args.consolidation_provider and args.consolidation_provider.strip().lower() != "disabled"
        else None
    )

    def _build_mcp_client(store: ProvisionedStoreConfig) -> MemoryClient:
        env = build_isolated_mcp_env(
            store,
            consolidation_provider=args.consolidation_provider,
            consolidation_model=args.consolidation_model,
            consolidation_api_key=consolidation_api_key,
        )
        return StdioMcpMemoryClient(args.mcp_command, mcp_args, env=env)

    report = asyncio.run(
        run_benchmark(
            scenario=scenario,
            fixture_dir=fixture_dir,
            model=args.model,
            repetitions=args.repetitions,
            agent=agent,
            memory_store_provisioner=store_provisioner,
            mcp_client_factory=_build_mcp_client,
            command_runner=sandbox_runner,
            workspace_root=args.workspace_root,
            keep_workspaces=args.keep_workspaces,
            cache_accounting_mode=cache_mode,
            working_window_turns=args.working_window_turns,
            memory_max_tokens=args.memory_max_tokens,
            context_budget_ceiling=args.context_budget_ceiling,
            consolidation_model=args.consolidation_model,
            consolidation_provider=args.consolidation_provider,
            consolidation_settle_timeout_seconds=args.consolidation_settle_timeout_seconds,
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
