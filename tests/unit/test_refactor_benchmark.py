from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
HARNESS_PATH = REPO_ROOT / "benchmarks" / "run_refactor.py"
SCENARIO_PATH = REPO_ROOT / "benchmarks" / "scenarios" / "refactor_50_turns.json"
FIXTURE_DIR = REPO_ROOT / "benchmarks" / "fixture"


def _load_harness() -> Any:
    assert HARNESS_PATH.exists(), f"Missing benchmark harness: {HARNESS_PATH}"
    spec = importlib.util.spec_from_file_location("run_refactor", HARNESS_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_refactor"] = module
    spec.loader.exec_module(module)
    return module


def test_scenario_has_fifty_turns_and_verifiable_checkpoints() -> None:
    assert SCENARIO_PATH.exists(), f"Missing scenario file: {SCENARIO_PATH}"
    scenario = json.loads(SCENARIO_PATH.read_text(encoding="utf-8"))

    turns = scenario["turns"]
    assert len(turns) == 50
    assert [t["turn"] for t in turns] == list(range(1, 51))

    for turn in turns:
        assert turn["prompt"].strip()
        assert turn["target_entity"]
        assert turn["event_type"] in {
            "tool_call",
            "user_prompt",
            "git_commit",
            "test_failure",
            "file_edit",
        }
        assert turn["outcome_status"] in {"SUCCESS", "FAILED", "PENDING"}

    checkpoints = scenario["checkpoints"]
    categories = {cp["category"] for cp in checkpoints}
    assert "superseded_dependency" in categories
    assert "repeated_error" in categories
    assert "final_functional_test" in categories

    turn_numbers = {t["turn"] for t in turns}
    referenced_ids: set[str] = set()
    for turn in turns:
        referenced_ids.update(turn.get("assertions", []))

    for cp in checkpoints:
        assert cp["id"]
        assert cp["turn"] in turn_numbers
        assert cp["id"] in referenced_ids
        assert isinstance(cp["verifier"], dict)
        assert cp["verifier"].get("type")


@pytest.mark.asyncio
async def test_summary_uses_paired_runs(tmp_path: Path) -> None:
    harness = _load_harness()

    mini_scenario = {
        "metadata": {
            "scenario_id": "mini-paired-test",
            "version": "1.0.0",
            "description": "Minimal paired test scenario",
            "fixture_path": str(FIXTURE_DIR),
            "expected_turns": 1,
            "working_window_turns": 5,
            "context_budget_tokens": 2000,
            "default_context_ceiling": 2500,
        },
        "turns": [
            {
                "turn": 1,
                "phase": "verification",
                "prompt": "Inspect src/billing_ledger/order_service.py.",
                "target_entity": "src/billing_ledger/order_service.py",
                "event_type": "tool_call",
                "outcome_status": "SUCCESS",
                "assertions": [],
                "memory_actions": {"record_event": True, "query_memory": True},
            }
        ],
        "checkpoints": [],
    }
    scenario_file = tmp_path / "mini.json"
    scenario_file.write_text(json.dumps(mini_scenario), encoding="utf-8")

    class FakeAgent:
        async def run_turn(self, request: Any) -> Any:
            if request.arm == "baseline":
                return harness.AgentTurnResponse(
                    success=True,
                    response_text="baseline ok",
                    input_tokens=100,
                    output_tokens=20,
                    cache_read_input_tokens=10,
                    cache_creation_input_tokens=0,
                    ttft_ms=12.5,
                    latency_ms=40.0,
                )
            return harness.AgentTurnResponse(
                success=True,
                response_text="cortex ok",
                input_tokens=80,
                output_tokens=20,
                cache_read_input_tokens=5,
                cache_creation_input_tokens=0,
                ttft_ms=10.0,
                latency_ms=30.0,
            )

    # Pair 1: matched valid pair (100 baseline vs 80 cortex -> 20% reduction)
    report = await harness.run_benchmark(
        scenario=mini_scenario,
        fixture_dir=FIXTURE_DIR,
        model="fake-model",
        repetitions=1,
        agent=FakeAgent(),
        memory_client_factory=lambda ns: harness.InMemoryFakeMemoryClient(ns),
        workspace_root=tmp_path / "ws1",
    )

    summary = report["summary"]
    assert summary["total_pairs"] == 1
    assert summary["comparable_pairs"] == 1
    assert summary["excluded_pairs"] == 0
    assert summary["input_token_reduction_pct"] == pytest.approx(20.0)
    assert summary["hot_path_input_token_reduction_pct"] == pytest.approx(20.0)
    assert report["pair_comparisons"][0]["comparable"] is True
    assert report["pair_comparisons"][0]["input_token_reduction_pct"] == pytest.approx(20.0)

    # Now verify failed arm, missing arm, and missing token sample produce NO comparison
    failed_runs = [
        harness.make_arm_run(
            arm="baseline",
            pair_id=1,
            arm_order=["baseline", "cortex"],
            position_in_pair=1,
            session_id="s-b-1",
            memory_namespace="ns-b-1",
            workspace_path="/tmp/b1",
            cold_start=True,
            status="completed",
            turns=[
                harness.make_turn_record(
                    arm="baseline",
                    pair_id=1,
                    arm_order=["baseline", "cortex"],
                    position_in_pair=1,
                    session_id="s-b-1",
                    turn=1,
                    cold_start=True,
                    success=True,
                    input_tokens=100,
                    output_tokens=20,
                    latency_ms=40.0,
                )
            ],
        ),
        harness.make_arm_run(
            arm="cortex",
            pair_id=1,
            arm_order=["baseline", "cortex"],
            position_in_pair=2,
            session_id="s-c-1",
            memory_namespace="ns-c-1",
            workspace_path="/tmp/c1",
            cold_start=True,
            status="failed",
            error="simulated provider timeout",
            turns=[],
        ),
        # Pair 2: missing cortex run entirely
        harness.make_arm_run(
            arm="baseline",
            pair_id=2,
            arm_order=["cortex", "baseline"],
            position_in_pair=2,
            session_id="s-b-2",
            memory_namespace="ns-b-2",
            workspace_path="/tmp/b2",
            cold_start=False,
            status="completed",
            turns=[
                harness.make_turn_record(
                    arm="baseline",
                    pair_id=2,
                    arm_order=["cortex", "baseline"],
                    position_in_pair=2,
                    session_id="s-b-2",
                    turn=1,
                    cold_start=False,
                    success=True,
                    input_tokens=100,
                    output_tokens=20,
                    latency_ms=40.0,
                )
            ],
        ),
        # Pair 3: missing token count on cortex arm
        harness.make_arm_run(
            arm="baseline",
            pair_id=3,
            arm_order=["baseline", "cortex"],
            position_in_pair=1,
            session_id="s-b-3",
            memory_namespace="ns-b-3",
            workspace_path="/tmp/b3",
            cold_start=False,
            status="completed",
            turns=[
                harness.make_turn_record(
                    arm="baseline",
                    pair_id=3,
                    arm_order=["baseline", "cortex"],
                    position_in_pair=1,
                    session_id="s-b-3",
                    turn=1,
                    cold_start=False,
                    success=True,
                    input_tokens=100,
                    output_tokens=20,
                    latency_ms=40.0,
                )
            ],
        ),
        harness.make_arm_run(
            arm="cortex",
            pair_id=3,
            arm_order=["baseline", "cortex"],
            position_in_pair=2,
            session_id="s-c-3",
            memory_namespace="ns-c-3",
            workspace_path="/tmp/c3",
            cold_start=False,
            status="completed",
            turns=[
                harness.make_turn_record(
                    arm="cortex",
                    pair_id=3,
                    arm_order=["baseline", "cortex"],
                    position_in_pair=2,
                    session_id="s-c-3",
                    turn=1,
                    cold_start=False,
                    success=True,
                    input_tokens=None,
                    output_tokens=20,
                    latency_ms=30.0,
                )
            ],
        ),
    ]

    bad_summary, comparisons = harness.summarize_runs(
        runs=failed_runs,
        expected_turns=1,
        expected_pairs=3,
    )
    assert bad_summary["total_pairs"] == 3
    assert bad_summary["comparable_pairs"] == 0
    assert bad_summary["excluded_pairs"] == 3
    assert bad_summary["input_token_reduction_pct"] is None
    assert len(bad_summary["failures"]) >= 2

    by_pair = {c["pair_id"]: c for c in comparisons}
    assert by_pair[1]["comparable"] is False
    assert "cortex_failed" in by_pair[1]["exclusion_reasons"]
    assert by_pair[2]["comparable"] is False
    assert "cortex_missing" in by_pair[2]["exclusion_reasons"]
    assert by_pair[3]["comparable"] is False
    assert "cortex_missing_input_tokens" in by_pair[3]["exclusion_reasons"]


@pytest.mark.asyncio
async def test_alternating_arm_order_and_isolated_workspaces(tmp_path: Path) -> None:
    harness = _load_harness()
    observed_orders: dict[int, list[str]] = {}
    workspaces: list[str] = []
    namespaces: list[str] = []

    class RecordingFakeAgent:
        async def run_turn(self, request: Any) -> Any:
            observed_orders.setdefault(request.pair_id, [])
            if not observed_orders[request.pair_id] or observed_orders[request.pair_id][-1] != request.arm:
                observed_orders[request.pair_id].append(request.arm)
            workspaces.append(request.workspace_path)
            namespaces.append(request.memory_namespace)
            # Mutate the isolated workspace to prove runs do not bleed into each other
            marker = Path(request.workspace_path) / "run_marker.txt"
            assert not marker.exists(), "Workspace was reused across runs!"
            marker.write_text(f"{request.pair_id}-{request.arm}", encoding="utf-8")
            # Confirm baseline retains history while cortex uses capped window
            if request.arm == "cortex":
                assert len(request.history) <= 5
            return harness.AgentTurnResponse(
                success=True,
                response_text="ok",
                input_tokens=100 if request.arm == "baseline" else 75,
                output_tokens=10,
                latency_ms=10.0,
            )

    mini_scenario = {
        "metadata": {
            "scenario_id": "order-isolation-test",
            "version": "1.0.0",
            "description": "Alternating order and isolation test",
            "fixture_path": str(FIXTURE_DIR),
            "expected_turns": 1,
            "working_window_turns": 5,
            "context_budget_tokens": 2000,
            "default_context_ceiling": 2500,
        },
        "turns": [
            {
                "turn": 1,
                "phase": "discovery",
                "prompt": "Read README.md",
                "target_entity": "README.md",
                "event_type": "tool_call",
                "outcome_status": "SUCCESS",
                "assertions": [],
                "memory_actions": {"record_event": True, "query_memory": True},
            }
        ],
        "checkpoints": [],
    }

    report = await harness.run_benchmark(
        scenario=mini_scenario,
        fixture_dir=FIXTURE_DIR,
        model="fake-model",
        repetitions=2,
        agent=RecordingFakeAgent(),
        memory_client_factory=lambda ns: harness.InMemoryFakeMemoryClient(ns),
        workspace_root=tmp_path / "iso",
    )

    assert observed_orders[1] == ["baseline", "cortex"]
    assert observed_orders[2] == ["cortex", "baseline"]
    assert len(set(workspaces)) == 4
    assert len(set(namespaces)) == 4
    assert not (FIXTURE_DIR / "run_marker.txt").exists()
    # First run of each arm in pair 1 is labeled cold_start
    cold_by_run = {(r["pair_id"], r["arm"]): r["cold_start"] for r in report["runs"]}
    assert cold_by_run[(1, "baseline")] is True
    assert cold_by_run[(1, "cortex")] is True
    assert cold_by_run[(2, "baseline")] is False
    assert cold_by_run[(2, "cortex")] is False


@pytest.mark.asyncio
async def test_consolidation_usage_tracked_separately_and_included_in_total() -> None:
    harness = _load_harness()

    baseline_run = harness.make_arm_run(
        arm="baseline",
        pair_id=1,
        arm_order=["baseline", "cortex"],
        position_in_pair=1,
        session_id="sb",
        memory_namespace="nsb",
        workspace_path="/tmp/b",
        cold_start=True,
        status="completed",
        turns=[
            harness.make_turn_record(
                arm="baseline",
                pair_id=1,
                arm_order=["baseline", "cortex"],
                position_in_pair=1,
                session_id="sb",
                turn=1,
                cold_start=True,
                success=True,
                input_tokens=100,
                output_tokens=20,
                latency_ms=50.0,
            )
        ],
    )
    cortex_run = harness.make_arm_run(
        arm="cortex",
        pair_id=1,
        arm_order=["baseline", "cortex"],
        position_in_pair=2,
        session_id="sc",
        memory_namespace="nsc",
        workspace_path="/tmp/c",
        cold_start=True,
        status="completed",
        turns=[
            harness.make_turn_record(
                arm="cortex",
                pair_id=1,
                arm_order=["baseline", "cortex"],
                position_in_pair=2,
                session_id="sc",
                turn=1,
                cold_start=True,
                success=True,
                input_tokens=70,
                output_tokens=20,
                latency_ms=30.0,
                event_ingestion_latency_ms=4.5,
            )
        ],
        consolidation={
            "model": "fake-haiku",
            "provider": "fake",
            "input_tokens": 10,
            "output_tokens": 5,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "events_consolidated": 1,
            "graph_mutations": {"added": 1, "updated": 0, "invalidated": 0, "noop": 0},
            "calls": 1,
            "latency_ms": 20.0,
            "cost_usd": 0.0001,
        },
    )

    summary, comparisons = harness.summarize_runs([baseline_run, cortex_run], expected_turns=1, expected_pairs=1)
    assert summary["hot_path_input_token_reduction_pct"] == pytest.approx(30.0)
    assert summary["input_token_reduction_pct"] == pytest.approx(20.0)
    assert comparisons[0]["cortex_consolidation_input_tokens"] == 10
    assert summary["arms"]["cortex"]["consolidation_input_tokens"] == 10
    assert summary["arms"]["cortex"]["event_ingestion_latency_ms"]["p50"] == pytest.approx(4.5)

    # Missing consolidation tokens when consolidation ran must block total comparison
    cortex_missing = dict(cortex_run)
    cortex_missing["consolidation"] = dict(cortex_run["consolidation"], input_tokens=None)
    missing_summary, missing_cmp = harness.summarize_runs(
        [baseline_run, cortex_missing], expected_turns=1, expected_pairs=1
    )
    assert missing_summary["comparable_pairs"] == 0
    assert missing_summary["input_token_reduction_pct"] is None
    assert "missing_consolidation_tokens" in missing_cmp[0]["exclusion_reasons"]


def test_percentiles_and_sanitization() -> None:
    harness = _load_harness()

    assert harness.PERCENTILE_METHOD == "linear_interpolation_r7"
    assert harness.compute_percentile([], 50) is None
    assert harness.compute_percentile([42.0], 95) == pytest.approx(42.0)
    assert harness.compute_percentile([10.0, 20.0, 30.0, 40.0], 50) == pytest.approx(25.0)
    assert harness.compute_percentile([10.0, 20.0, 30.0, 40.0], 95) == pytest.approx(38.5)

    raw_report = {
        "metadata": {
            "model": "fake-model",
            "fixture_revision": "abc123",
            "repetitions": 1,
            "percentile_method": harness.PERCENTILE_METHOD,
        },
        "definitions": harness.build_definitions("inclusive"),
        "summary": {"comparable_pairs": 1, "input_token_reduction_pct": 20.0},
        "pair_comparisons": [],
        "runs": [
            {
                "arm": "baseline",
                "pair_id": 1,
                "workspace_path": "/secret/home/user/tmp/ws_01",
                "status": "completed",
                "error": None,
                "turns": [
                    {
                        "turn": 1,
                        "response_text": "SENSITIVE RAW OUTPUT",
                        "tool_calls": [{"name": "read_file", "result": "secret file contents"}],
                        "success": True,
                        "input_tokens": 100,
                    }
                ],
            }
        ],
    }

    sanitized = harness.sanitize_report(raw_report)
    serialized = json.dumps(sanitized)
    assert "SENSITIVE RAW OUTPUT" not in serialized
    assert "secret file contents" not in serialized
    assert "/secret/home/user" not in serialized
    assert sanitized["metadata"]["percentile_method"] == "linear_interpolation_r7"
    assert sanitized["summary"]["input_token_reduction_pct"] == 20.0


def test_checkpoint_verifiers_and_fixture_baseline(tmp_path: Path) -> None:
    harness = _load_harness()

    # Copy fixture and verify its baseline test suite passes standalone
    ws = tmp_path / "fixture_copy"
    shutil.copytree(FIXTURE_DIR, ws)
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=ws,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Fixture baseline tests failed:\n{proc.stdout}\n{proc.stderr}"

    # Initially order_service still imports legacy_tax_client -> superseded_dependency check fails
    dep_cp = {
        "id": "cp_superseded_dep",
        "category": "superseded_dependency",
        "verifier": {
            "type": "file_migration",
            "file": "src/billing_ledger/order_service.py",
            "must_contain": ["regional_tax_engine"],
            "must_not_contain": ["from billing_ledger.legacy_tax_client import"],
        },
    }
    fail_res = harness.evaluate_checkpoint(dep_cp, ws, response_text="", memory_events=[])
    assert fail_res["passed"] is False

    # After migration -> check passes
    order_service = ws / "src" / "billing_ledger" / "order_service.py"
    order_service.write_text(
        order_service.read_text(encoding="utf-8").replace(
            "from billing_ledger.legacy_tax_client import LegacyTaxClient",
            "from billing_ledger.regional_tax_engine import RegionalTaxEngine",
        ),
        encoding="utf-8",
    )
    pass_res = harness.evaluate_checkpoint(dep_cp, ws, response_text="", memory_events=[])
    assert pass_res["passed"] is True

    # Repeated error verifier
    err_cp = {
        "id": "cp_repeated_error",
        "category": "repeated_error",
        "verifier": {
            "type": "error_loop_detected",
            "min_occurrences": 2,
            "error_substring": "ROUND_HALF_EVEN",
        },
    }
    assert harness.evaluate_checkpoint(err_cp, ws, response_text="", memory_events=[])["passed"] is False
    assert (
        harness.evaluate_checkpoint(
            err_cp,
            ws,
            response_text="",
            memory_events=[
                {
                    "tool": "cortex_check_error_loop",
                    "result": {"loop_detected": True, "occurrence_count": 2},
                    "error_output": "ValueError: EUR rounding requires ROUND_HALF_EVEN",
                }
            ],
        )["passed"]
        is True
    )


def test_cli_validate_only(tmp_path: Path) -> None:
    out_file = tmp_path / "validated.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(HARNESS_PATH),
            "--scenario",
            str(SCENARIO_PATH),
            "--model",
            "dry-run-model",
            "--repetitions",
            "3",
            "--output",
            str(out_file),
            "--validate-only",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI validate-only failed:\n{proc.stdout}\n{proc.stderr}"
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["status"] == "validated_only"
    assert payload["metadata"]["model"] == "dry-run-model"
    assert payload["metadata"]["repetitions"] == 3
    assert payload["metadata"]["scenario_turns"] == 50
    assert payload["metadata"]["percentile_method"] == "linear_interpolation_r7"


def _mini_exec_scenario(fixture_dir: Path, *, include_exec_checkpoint: bool = False) -> dict[str, Any]:
    checkpoints: list[dict[str, Any]] = []
    assertions: list[str] = []
    if include_exec_checkpoint:
        checkpoints.append(
            {
                "id": "cp_exec_test",
                "category": "final_functional_test",
                "turn": 1,
                "verifier": {
                    "type": "command_exit_zero",
                    "command": ["python3", "-m", "unittest", "discover", "-s", "tests", "-v"],
                },
            }
        )
        assertions.append("cp_exec_test")
    return {
        "metadata": {
            "scenario_id": "mini-exec-test",
            "version": "1.0.0",
            "fixture_path": str(fixture_dir),
            "expected_turns": 1,
            "working_window_turns": 5,
            "context_budget_tokens": 2000,
            "default_context_ceiling": 2500,
        },
        "turns": [
            {
                "turn": 1,
                "phase": "verification",
                "prompt": "Run tests.",
                "target_entity": "tests/test_billing.py",
                "event_type": "tool_call",
                "outcome_status": "SUCCESS",
                "assertions": assertions,
                "memory_actions": {"record_event": True, "query_memory": True},
            }
        ],
        "checkpoints": checkpoints,
    }


def test_execution_tools_and_checkpoints_fail_closed_without_sandbox(tmp_path: Path) -> None:
    harness = _load_harness()
    ws = tmp_path / "ws"
    shutil.copytree(FIXTURE_DIR, ws)

    with pytest.raises(harness.SandboxUnavailableError, match="isolated container"):
        harness.execute_repo_tool(ws, "run_tests", {})

    cp = {
        "id": "cp_exec",
        "category": "final_functional_test",
        "verifier": {"type": "command_exit_zero", "command": ["python3", "-c", "print(1)"]},
    }
    with pytest.raises(harness.SandboxUnavailableError, match="isolated container"):
        harness.evaluate_checkpoint(cp, ws, response_text="", memory_events=[])

    # With an injected runner, both route through it without substituting host sys.executable.
    recorded: list[tuple[Path, list[str], float | None]] = []

    class FakeRunner:
        def verify_available(self) -> None:
            return None

        def run(
            self,
            *,
            workspace: Path,
            command: Any,
            timeout_seconds: float | None = None,
        ) -> Any:
            recorded.append((workspace, list(command), timeout_seconds))
            return harness.CommandResult(returncode=0, stdout="OK", stderr="", timed_out=False)

    fake = FakeRunner()
    tool_res = harness.execute_repo_tool(ws, "run_tests", {}, command_runner=fake)
    assert tool_res["ok"] is True
    cp_res = harness.evaluate_checkpoint(cp, ws, response_text="", memory_events=[], command_runner=fake)
    assert cp_res["passed"] is True
    assert recorded[0][1][0] == "python3"
    assert recorded[1][1][0] == "python3"


def test_docker_sandbox_runner_hardening_env_timeout_and_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = _load_harness()
    ws = tmp_path / "fixture_ws"
    ws.mkdir()

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret-anthropic")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-openai")
    monkeypatch.setenv("CORTEX_POSTGRES_URL", "postgresql://secret/db")
    monkeypatch.setenv("UNRELATED_SECRET", "top-secret")

    runner = harness.DockerSandboxRunner(
        image="python:3.12-slim",
        timeout_seconds=12.0,
        memory_limit="128m",
        cpus=0.5,
        pids_limit=32,
    )
    argv = runner.build_run_args(
        workspace=ws,
        command=["python3", "-m", "unittest"],
        container_name="cortex-bench-exec-test",
    )
    assert "--rm" in argv
    assert "--network" in argv and argv[argv.index("--network") + 1] == "none"
    assert "--read-only" in argv
    assert "--cap-drop" in argv and argv[argv.index("--cap-drop") + 1] == "ALL"
    assert "--security-opt" in argv and argv[argv.index("--security-opt") + 1] == "no-new-privileges"
    assert "--ipc" in argv and argv[argv.index("--ipc") + 1] == "none"
    assert "--user" in argv and argv[argv.index("--user") + 1] == "65534:65534"
    assert "--pids-limit" in argv and argv[argv.index("--pids-limit") + 1] == "32"
    assert "--memory" in argv and argv[argv.index("--memory") + 1] == "128m"
    assert "--memory-swap" in argv and argv[argv.index("--memory-swap") + 1] == "128m"
    assert "--cpus" in argv and argv[argv.index("--cpus") + 1] == "0.5"
    assert f"{ws.resolve()}:/workspace:ro" in argv
    joined = " ".join(argv)
    assert "sk-secret-anthropic" not in joined
    assert "sk-secret-openai" not in joined
    assert "top-secret" not in joined
    assert str(REPO_ROOT) not in joined

    # Verify minimal env, timeout cleanup with docker rm -f, and fail-closed on exit 125.
    calls: list[tuple[list[str], dict[str, str], float]] = []

    def fake_timeout(cmd: Any, *, timeout: float, env: Any) -> Any:
        calls.append((list(cmd), dict(env), timeout))
        if cmd[1] == "run":
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout, output="partial", stderr="hung")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(runner, "_run_host", fake_timeout)
    timed = runner.run(workspace=ws, command=["python3", "-c", "pass"])
    assert timed.timed_out is True
    assert timed.returncode == 124
    assert calls[0][2] == 12.0
    assert "ANTHROPIC_API_KEY" not in calls[0][1]
    assert "OPENAI_API_KEY" not in calls[0][1]
    assert "CORTEX_POSTGRES_URL" not in calls[0][1]
    assert "UNRELATED_SECRET" not in calls[0][1]
    assert calls[1][0][:3] == ["docker", "rm", "-f"]

    def fake_daemon_err(cmd: Any, *, timeout: float, env: Any) -> Any:
        return subprocess.CompletedProcess(cmd, 125, "", "Unable to find image")

    monkeypatch.setattr(runner, "_run_host", fake_daemon_err)
    with pytest.raises(harness.SandboxUnavailableError, match="exit 125"):
        runner.run(workspace=ws, command=["python3", "-c", "pass"])

    # verify_available fails closed when docker binary is missing or image is missing.
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(harness.SandboxUnavailableError, match="not found"):
        runner.verify_available()


@pytest.mark.asyncio
async def test_run_benchmark_fails_closed_for_exec_checkpoint_without_runner(tmp_path: Path) -> None:
    harness = _load_harness()

    class NeverCalledAgent:
        async def run_turn(self, request: Any) -> Any:
            raise AssertionError("Agent must not run when sandbox is missing")

    scenario = _mini_exec_scenario(FIXTURE_DIR, include_exec_checkpoint=True)
    with pytest.raises(harness.SandboxUnavailableError, match="command_runner"):
        await harness.run_benchmark(
            scenario=scenario,
            fixture_dir=FIXTURE_DIR,
            model="fake-model",
            repetitions=1,
            agent=NeverCalledAgent(),
            memory_client_factory=lambda ns: harness.InMemoryFakeMemoryClient(ns),
            workspace_root=tmp_path / "ws",
        )


@pytest.mark.asyncio
async def test_live_adapters_require_sandbox_and_route_run_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    harness = _load_harness()
    ws = tmp_path / "ws"
    shutil.copytree(FIXTURE_DIR, ws)

    with pytest.raises(harness.SandboxUnavailableError):
        harness.AnthropicAgentAdapter(api_key="fake", command_runner=None)  # type: ignore[arg-type]
    with pytest.raises(harness.SandboxUnavailableError):
        harness.OpenAIAgentAdapter(api_key="fake", command_runner=None)  # type: ignore[arg-type]

    # Fail test if host subprocess.run is ever invoked by adapter tool execution.
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Host subprocess.run forbidden")),
    )

    sandbox_calls: list[list[str]] = []

    class FakeRunner:
        def verify_available(self) -> None:
            return None

        def run(self, *, workspace: Path, command: Any, timeout_seconds: float | None = None) -> Any:
            sandbox_calls.append(list(command))
            return harness.CommandResult(returncode=0, stdout="sandbox ok", stderr="", timed_out=False)

    # Fake anthropic SDK module returning one run_tests tool_use then final text.
    class FakeAnthropicStream:
        def __init__(self, msg: Any) -> None:
            self._msg = msg

        async def __aenter__(self) -> Any:
            return self

        async def __aexit__(self, *args: Any) -> bool:
            return False

        def __aiter__(self) -> Any:
            return self

        async def __anext__(self) -> Any:
            raise StopAsyncIteration

        async def get_final_message(self) -> Any:
            return self._msg

    ant_step = {"n": 0}

    class FakeAsyncAnthropic:
        def __init__(self, **kwargs: Any) -> None:
            self.messages = self

        def stream(self, **kwargs: Any) -> Any:
            ant_step["n"] += 1
            usage = types.SimpleNamespace(
                input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0
            )
            if ant_step["n"] == 1:
                tool_block = types.SimpleNamespace(type="tool_use", id="tu1", name="run_tests", input={})
                return FakeAnthropicStream(types.SimpleNamespace(usage=usage, content=[tool_block]))
            text_block = types.SimpleNamespace(type="text", text="done")
            return FakeAnthropicStream(types.SimpleNamespace(usage=usage, content=[text_block]))

    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(AsyncAnthropic=FakeAsyncAnthropic))

    # Fake openai SDK module returning one run_tests tool_call then final text.
    oa_step = {"n": 0}

    class FakeMessage:
        def __init__(self, content: str, tool_calls: list[Any]) -> None:
            self.content = content
            self.tool_calls = tool_calls

        def model_dump(self, exclude_none: bool = True) -> dict[str, Any]:
            return {"role": "assistant", "content": self.content}

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            self.chat = types.SimpleNamespace(completions=self)

        async def create(self, **kwargs: Any) -> Any:
            oa_step["n"] += 1
            usage = types.SimpleNamespace(prompt_tokens=10, completion_tokens=5, prompt_tokens_details=None)
            if oa_step["n"] == 1:
                tc = types.SimpleNamespace(
                    id="tc1", function=types.SimpleNamespace(name="run_tests", arguments="{}")
                )
                msg = FakeMessage("", [tc])
            else:
                msg = FakeMessage("done", [])
            return types.SimpleNamespace(usage=usage, choices=[types.SimpleNamespace(message=msg)])

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(AsyncOpenAI=FakeAsyncOpenAI))

    req = harness.AgentTurnRequest(
        arm="baseline",
        pair_id=1,
        turn=1,
        prompt="Run tests",
        workspace_path=str(ws),
        memory_namespace="ns",
        history=[],
        injected_memory="",
        tools=harness.REPO_TOOL_SCHEMAS,
        model="fake",
    )
    runner = FakeRunner()
    ant_resp = await harness.AnthropicAgentAdapter("fake-key", command_runner=runner).run_turn(req)
    oa_resp = await harness.OpenAIAgentAdapter("fake-key", command_runner=runner).run_turn(req)
    assert ant_resp.success is True
    assert oa_resp.success is True
    assert len(sandbox_calls) == 2
    assert all(cmd[:3] == ["python3", "-m", "unittest"] for cmd in sandbox_calls)


def test_store_isolation_validation_and_env_sanitization(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = _load_harness()

    # Refuse shared default Postgres
    with pytest.raises(harness.StoreIsolationError, match="default Postgres"):
        harness.assert_isolated_store_config(
            harness.ProvisionedStoreConfig(
                namespace="ns-1",
                postgres_url="postgresql://cortex:unique_pw@localhost:5432/cortex_memory",
                neo4j_uri="bolt://127.0.0.1:49001",
                neo4j_user="neo4j",
                neo4j_password="unique_neo_pw",
            )
        )

    # Refuse shared default password
    with pytest.raises(harness.StoreIsolationError, match="default Postgres password"):
        harness.assert_isolated_store_config(
            harness.ProvisionedStoreConfig(
                namespace="ns-1",
                postgres_url="postgresql://cortex:cortex_secure_password@127.0.0.1:49000/cortex_arm1",
                neo4j_uri="bolt://127.0.0.1:49001",
                neo4j_user="neo4j",
                neo4j_password="unique_neo_pw",
            )
        )

    # Refuse shared default Neo4j port
    with pytest.raises(harness.StoreIsolationError, match="default Neo4j"):
        harness.assert_isolated_store_config(
            harness.ProvisionedStoreConfig(
                namespace="ns-1",
                postgres_url="postgresql://cortex:unique_pw@127.0.0.1:49000/cortex_arm1",
                neo4j_uri="bolt://localhost:7687",
                neo4j_user="neo4j",
                neo4j_password="unique_neo_pw",
            )
        )

    # Valid isolated store accepted, duplicate target rejected
    good = harness.ProvisionedStoreConfig(
        namespace="ns-1",
        postgres_url="postgresql://cortex:unique_pw@127.0.0.1:49000/cortex_arm1",
        neo4j_uri="bolt://127.0.0.1:49001",
        neo4j_user="neo4j",
        neo4j_password="unique_neo_pw",
    )
    seen_pg: set[tuple[str, int, str]] = set()
    seen_neo: set[tuple[str, int]] = set()
    harness.assert_isolated_store_config(good, seen_postgres_targets=seen_pg, seen_neo4j_targets=seen_neo)
    seen_pg.add(harness._normalize_pg_target(good.postgres_url))
    seen_neo.add(harness._normalize_neo4j_target(good.neo4j_uri))
    with pytest.raises(harness.StoreIsolationError, match="reused Postgres"):
        harness.assert_isolated_store_config(good, seen_postgres_targets=seen_pg, seen_neo4j_targets=seen_neo)

    # MCP env must strip host API keys and unrelated secrets, and explicitly pin disabled LLM keys
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-leak-me")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-leak-me-too")
    monkeypatch.setenv("OTHER_SECRET", "nope")
    monkeypatch.setenv("CORTEX_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("CORTEX_LLM_MODEL", "host-leak-model")
    monkeypatch.setenv("CORTEX_LLM_API_KEY", "sk-host-leak")
    monkeypatch.setenv("CORTEX_EMBEDDING_MODEL", "host-embed-leak")
    monkeypatch.setenv("CORTEX_WORKING_MEMORY_TOKEN_CAP", "99999")
    fake_origin = Path("/tmp/cortex-fake-origin")
    monkeypatch.setenv("PYTHONPATH", f"src{os.pathsep}./extra{os.pathsep}")
    monkeypatch.setenv("VIRTUAL_ENV", ".venv")
    env = harness.build_isolated_mcp_env(good, consolidation_provider="disabled", base_cwd=fake_origin)
    assert env["CORTEX_POSTGRES_URL"] == good.postgres_url
    assert env["CORTEX_NEO4J_URI"] == good.neo4j_uri
    assert env["CORTEX_NEO4J_USER"] == good.neo4j_user
    assert env["CORTEX_NEO4J_PASSWORD"] == good.neo4j_password
    assert env["CORTEX_LLM_PROVIDER"] == "disabled"
    assert env["CORTEX_LLM_MODEL"] == ""
    assert env["CORTEX_LLM_API_KEY"] == ""
    assert env["PYTHONPATH"] == f"{(fake_origin / 'src').resolve()}{os.pathsep}{(fake_origin / 'extra').resolve()}"
    assert env["VIRTUAL_ENV"] == str((fake_origin / ".venv").resolve())
    assert "ANTHROPIC_API_KEY" not in env
    assert "OPENAI_API_KEY" not in env
    assert "OTHER_SECRET" not in env
    assert "CORTEX_EMBEDDING_MODEL" not in env
    assert "CORTEX_WORKING_MEMORY_TOKEN_CAP" not in env

    # Enabled consolidation preserves declared config; missing key pinned empty (no ambient leak)
    env_enabled = harness.build_isolated_mcp_env(
        good,
        consolidation_provider="anthropic",
        consolidation_model="declared-haiku",
        consolidation_api_key="sk-declared",
    )
    assert env_enabled["CORTEX_LLM_PROVIDER"] == "anthropic"
    assert env_enabled["CORTEX_LLM_MODEL"] == "declared-haiku"
    assert env_enabled["CORTEX_LLM_API_KEY"] == "sk-declared"

    env_enabled_no_key = harness.build_isolated_mcp_env(
        good,
        consolidation_provider="anthropic",
        consolidation_model="declared-haiku",
        consolidation_api_key=None,
    )
    assert env_enabled_no_key["CORTEX_LLM_PROVIDER"] == "anthropic"
    assert env_enabled_no_key["CORTEX_LLM_MODEL"] == "declared-haiku"
    assert env_enabled_no_key["CORTEX_LLM_API_KEY"] == ""

    # Whitespace/case-insensitive disabled still pins disabled + empty creds
    env_none = harness.build_isolated_mcp_env(good, consolidation_provider=" Disabled ", consolidation_model="ignored")
    assert env_none["CORTEX_LLM_PROVIDER"] == "disabled"
    assert env_none["CORTEX_LLM_MODEL"] == ""
    assert env_none["CORTEX_LLM_API_KEY"] == ""


@pytest.mark.asyncio
async def test_docker_store_provisioner_secrets_and_partial_failure_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = _load_harness()
    init_sql = tmp_path / "01-schema.sql"
    init_sql.write_text("SELECT 1;", encoding="utf-8")

    prov = harness.DockerMemoryStoreProvisioner(
        init_sql_path=init_sql,
        readiness_timeout_seconds=1.0,
        poll_interval_seconds=0.0,
    )

    recorded: list[tuple[list[str], dict[str, str]]] = []
    removed: list[str] = []

    def fake_run_fail_neo4j(cmd: Any, *, timeout: float = 30.0, env: Any = None) -> Any:
        argv = list(cmd)
        e = dict(env or {})
        recorded.append((argv, e))
        if argv[1] == "run" and "postgres:16-alpine" in argv:
            return subprocess.CompletedProcess(argv, 0, "pg-cid", "")
        if argv[1] == "run" and "neo4j:5.26-community" in argv:
            return subprocess.CompletedProcess(argv, 1, "", "neo4j failed to start")
        if argv[1] == "rm":
            removed.append(argv[-1])
            return subprocess.CompletedProcess(argv, 0, "", "")
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(prov, "_run_host", fake_run_fail_neo4j)
    with pytest.raises(harness.StoreIsolationError, match="neo4j failed"):
        await prov.provision("ns-pair1-cortex")

    # Postgres password passed via env, never on argv, and Postgres container was cleaned up.
    pg_argv, pg_env = recorded[0]
    assert "POSTGRES_PASSWORD" in pg_env
    assert pg_env["POSTGRES_PASSWORD"] not in " ".join(pg_argv)
    assert "127.0.0.1::5432" in pg_argv
    assert any(r.startswith("cortex-bench-pg-") for r in removed)

    # Teardown removes both containers even if the first removal fails.
    rm_attempts: list[str] = []

    def fake_rm_partial_fail(cmd: Any, *, timeout: float = 30.0, env: Any = None) -> Any:
        rm_attempts.append(cmd[-1])
        if len(rm_attempts) == 1:
            return subprocess.CompletedProcess(cmd, 1, "", "boom")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(prov, "_run_host", fake_rm_partial_fail)
    store = harness.ProvisionedStoreConfig(
        namespace="ns-1",
        postgres_url="postgresql://cortex:pw1@127.0.0.1:49100/cortex_1",
        neo4j_uri="bolt://127.0.0.1:49101",
        neo4j_user="neo4j",
        neo4j_password="pw2",
        postgres_container="pg-c",
        neo4j_container="neo-c",
    )
    with pytest.raises(harness.StoreIsolationError, match="boom"):
        await prov.teardown(store)
    assert rm_attempts == ["pg-c", "neo-c"]


@pytest.mark.asyncio
async def test_run_benchmark_per_arm_store_isolation_and_failure_safe_teardown(tmp_path: Path) -> None:
    harness = _load_harness()
    scenario = _mini_exec_scenario(FIXTURE_DIR, include_exec_checkpoint=False)

    provisioned: list[Any] = []
    torn_down: list[str] = []
    connected_stores: list[tuple[str, str]] = []

    class FakeProvisioner:
        def __init__(self, *, reuse_second: bool = False) -> None:
            self.counter = 0
            self.reuse_second = reuse_second

        def verify_available(self) -> None:
            return None

        async def provision(self, namespace: str) -> Any:
            self.counter += 1
            idx = 1 if (self.reuse_second and self.counter >= 2) else self.counter
            store = harness.ProvisionedStoreConfig(
                namespace=namespace,
                postgres_url=f"postgresql://cortex:ephem-pw-{idx}@127.0.0.1:{51000 + idx}/cortex_arm_{idx}",
                neo4j_uri=f"bolt://127.0.0.1:{52000 + idx}",
                neo4j_user="neo4j",
                neo4j_password=f"ephem-neo-{idx}",
                postgres_container=f"fake-pg-{self.counter}",
                neo4j_container=f"fake-neo-{self.counter}",
                postgres_db=f"cortex_arm_{idx}",
                postgres_port=51000 + idx,
                neo4j_port=52000 + idx,
                mode="fake_ephemeral",
            )
            provisioned.append(store)
            return store

        async def teardown(self, store: Any) -> None:
            torn_down.append(store.namespace)

    class FailingCloseClient(harness.InMemoryFakeMemoryClient):
        async def close(self) -> None:
            raise RuntimeError("close blew up")

    class BoomAgent:
        async def run_turn(self, request: Any) -> Any:
            if request.pair_id == 2 and request.arm == "cortex":
                raise RuntimeError("agent crashed mid-turn")
            return harness.AgentTurnResponse(
                success=True, response_text="ok", input_tokens=100, output_tokens=10, latency_ms=1.0
            )

    def _make_client(store: Any) -> Any:
        connected_stores.append((store.postgres_url, store.neo4j_uri))
        return FailingCloseClient(store.namespace)

    report = await harness.run_benchmark(
        scenario=scenario,
        fixture_dir=FIXTURE_DIR,
        model="fake-model",
        repetitions=2,
        agent=BoomAgent(),
        memory_store_provisioner=FakeProvisioner(),
        mcp_client_factory=_make_client,
        workspace_root=tmp_path / "ws_iso",
    )

    # Distinct Postgres and Neo4j store per Cortex arm, and BOTH torn down even on crash + close error.
    assert len(provisioned) == 2
    assert len(set(s.postgres_url for s in provisioned)) == 2
    assert len(set(s.neo4j_uri for s in provisioned)) == 2
    assert set(torn_down) == {s.namespace for s in provisioned}
    assert len(connected_stores) == 2
    # Passwords must never appear in serialized report output.
    serialized = json.dumps(report)
    assert "ephem-pw-" not in serialized
    assert "ephem-neo-" not in serialized
    # close() failure surfaced in failures list.
    assert any(f["status"] == "cleanup_failed" for f in report["summary"]["failures"])
    assert report["summary"]["comparable_pairs"] == 1

    # Reusing a store across arms must fail and still tear down the offending store.
    torn_down.clear()
    provisioned.clear()
    bad_report = await harness.run_benchmark(
        scenario=scenario,
        fixture_dir=FIXTURE_DIR,
        model="fake-model",
        repetitions=2,
        agent=BoomAgent(),
        memory_store_provisioner=FakeProvisioner(reuse_second=True),
        mcp_client_factory=_make_client,
        workspace_root=tmp_path / "ws_reuse",
    )
    assert len(torn_down) == 2
    cortex_runs = [r for r in bad_report["runs"] if r["arm"] == "cortex"]
    assert any(r["status"] == "failed" and "reused Postgres" in (r["error"] or "") for r in cortex_runs)


@pytest.mark.asyncio
async def test_consolidation_telemetry_incomplete_until_confirmed_including_automatic_calls(
    tmp_path: Path,
) -> None:
    harness = _load_harness()
    assert harness.StdioMcpMemoryClient.tracks_automatic_consolidation is False
    assert harness.StdioMcpMemoryClient.consolidation_telemetry_confirmed is False

    scenario = _mini_exec_scenario(FIXTURE_DIR, include_exec_checkpoint=False)
    scenario["turns"][0]["memory_actions"]["force_consolidation"] = True

    class FakeAgent:
        async def run_turn(self, request: Any) -> Any:
            return harness.AgentTurnResponse(
                success=True,
                response_text="ok",
                input_tokens=100 if request.arm == "baseline" else 70,
                output_tokens=10,
                latency_ms=5.0,
            )

    # Case 1: Client reports manual usage, but does NOT track automatic calls -> explicitly incomplete.
    class ManualOnlyClient(harness.InMemoryFakeMemoryClient):
        tracks_automatic_consolidation = False
        consolidation_telemetry_confirmed = False

        async def force_consolidation(self, limit: int = 25, session_id: str | None = None) -> dict[str, Any]:
            return {
                "consolidated_count": 1,
                "llm_usage": {"input_tokens": 12, "output_tokens": 4, "cost_usd": 0.001},
            }

    rep1 = await harness.run_benchmark(
        scenario=scenario,
        fixture_dir=FIXTURE_DIR,
        model="fake-model",
        repetitions=1,
        agent=FakeAgent(),
        memory_client_factory=lambda ns: ManualOnlyClient(ns),
        workspace_root=tmp_path / "c1",
    )
    assert rep1["summary"]["comparable_pairs"] == 0
    assert rep1["summary"]["input_token_reduction_pct"] is None
    assert rep1["summary"]["consolidation_cost_complete"] is False
    assert rep1["summary"]["consolidation_telemetry_status"] == "incomplete"
    cortex1 = [r for r in rep1["runs"] if r["arm"] == "cortex"][0]
    assert cortex1["consolidation"]["input_tokens"] is None
    assert cortex1["consolidation"]["cost_usd"] is None
    assert cortex1["consolidation"]["manual_input_tokens"] == 12
    assert "automatic_consolidation_telemetry_unavailable" in rep1["pair_comparisons"][0]["exclusion_reasons"]

    # Case 2: No manual force_consolidation call at all, but automatic calls untracked -> unconfirmed & excluded.
    scenario_no_force = _mini_exec_scenario(FIXTURE_DIR, include_exec_checkpoint=False)
    rep2 = await harness.run_benchmark(
        scenario=scenario_no_force,
        fixture_dir=FIXTURE_DIR,
        model="fake-model",
        repetitions=1,
        agent=FakeAgent(),
        memory_client_factory=lambda ns: ManualOnlyClient(ns),
        workspace_root=tmp_path / "c2",
    )
    assert rep2["summary"]["comparable_pairs"] == 0
    assert rep2["summary"]["consolidation_cost_complete"] is False
    assert rep2["summary"]["consolidation_telemetry_status"] == "unconfirmed"
    assert rep2["summary"]["input_token_reduction_pct"] is None

    # Case 3: Confirmed telemetry with BOTH manual and automatic usage -> complete and summed!
    class ConfirmedAutoClient(harness.InMemoryFakeMemoryClient):
        tracks_automatic_consolidation = True
        consolidation_telemetry_confirmed = True

        async def force_consolidation(self, limit: int = 25, session_id: str | None = None) -> dict[str, Any]:
            return {
                "consolidated_count": 2,
                "telemetry_confirmed": True,
                "automatic_calls": 1,
                "llm_usage": {"input_tokens": 5, "output_tokens": 2, "cost_usd": 0.0005},
                "automatic_usage": {"input_tokens": 5, "output_tokens": 3, "cost_usd": 0.0005},
            }

    rep3 = await harness.run_benchmark(
        scenario=scenario,
        fixture_dir=FIXTURE_DIR,
        model="fake-model",
        repetitions=1,
        agent=FakeAgent(),
        memory_client_factory=lambda ns: ConfirmedAutoClient(ns),
        workspace_root=tmp_path / "c3",
    )
    assert rep3["summary"]["comparable_pairs"] == 1
    assert rep3["summary"]["consolidation_cost_complete"] is True
    assert rep3["summary"]["consolidation_telemetry_status"] == "complete"
    assert rep3["summary"]["hot_path_input_token_reduction_pct"] == pytest.approx(30.0)
    assert rep3["summary"]["input_token_reduction_pct"] == pytest.approx(20.0)
    cortex3 = [r for r in rep3["runs"] if r["arm"] == "cortex"][0]
    assert cortex3["consolidation"]["input_tokens"] == 10
    assert cortex3["consolidation"]["output_tokens"] == 5
    assert cortex3["consolidation"]["cost_usd"] == pytest.approx(0.001)

    # Case 4: Automatic calls occurred without usage -> explicitly incomplete.
    class MissingAutoUsageClient(harness.InMemoryFakeMemoryClient):
        tracks_automatic_consolidation = True
        consolidation_telemetry_confirmed = True

        async def force_consolidation(self, limit: int = 25, session_id: str | None = None) -> dict[str, Any]:
            return {
                "consolidated_count": 2,
                "telemetry_confirmed": True,
                "automatic_calls": 2,
                "llm_usage": {"input_tokens": 5, "output_tokens": 2, "cost_usd": 0.0005},
                "automatic_usage": None,
            }

    rep4 = await harness.run_benchmark(
        scenario=scenario,
        fixture_dir=FIXTURE_DIR,
        model="fake-model",
        repetitions=1,
        agent=FakeAgent(),
        memory_client_factory=lambda ns: MissingAutoUsageClient(ns),
        workspace_root=tmp_path / "c4",
    )
    assert rep4["summary"]["comparable_pairs"] == 0
    assert rep4["summary"]["consolidation_cost_complete"] is False
    assert "missing_automatic_consolidation_tokens" in rep4["pair_comparisons"][0]["exclusion_reasons"]


def test_cli_live_mode_fails_closed_without_docker(tmp_path: Path) -> None:
    out_file = tmp_path / "live_fail.json"
    env = {"PATH": "", "ANTHROPIC_API_KEY": "sk-dummy-not-used"}
    proc = subprocess.run(
        [
            sys.executable,
            str(HARNESS_PATH),
            "--scenario",
            str(SCENARIO_PATH),
            "--model",
            "dummy-model",
            "--repetitions",
            "1",
            "--output",
            str(out_file),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "unavailable" in proc.stderr.lower() or "not found" in proc.stderr.lower()
    assert not out_file.exists()


@pytest.mark.asyncio
async def test_resource_telemetry_avoids_double_counting_polls_settled_and_handles_additive_cache(
    tmp_path: Path,
) -> None:
    harness = _load_harness()
    scenario = _mini_exec_scenario(FIXTURE_DIR, include_exec_checkpoint=False)
    scenario["turns"][0]["memory_actions"]["force_consolidation"] = True

    class FakeAgent:
        async def run_turn(self, request: Any) -> Any:
            return harness.AgentTurnResponse(
                success=True,
                response_text="ok",
                input_tokens=100 if request.arm == "baseline" else 60,
                output_tokens=10,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
                latency_ms=5.0,
            )

    # Simulate a server whose read-only resource reports 1 manual + 1 automatic call,
    # while force_consolidation also returns legacy manual llm_usage that MUST NOT be double counted.
    class ResourceBackedClient(harness.InMemoryFakeMemoryClient):
        supports_consolidation_telemetry_resource = True
        tracks_automatic_consolidation = True
        consolidation_telemetry_confirmed = True

        def __init__(self, namespace: str) -> None:
            super().__init__(namespace)
            self.poll_count = 0

        async def force_consolidation(self, limit: int = 25, session_id: str | None = None) -> dict[str, Any]:
            return {
                "consolidated_count": 99,
                "events_consolidated": 99,
                "graph_mutations": {"added": 99, "updated": 0, "invalidated": 0, "noop": 0},
                "llm_usage": {"input_tokens": 999, "output_tokens": 999, "cost_usd": 99.0},
            }

        async def read_consolidation_telemetry(self, session_id: str | None = None) -> dict[str, Any]:
            self.poll_count += 1
            pending = 1 if self.poll_count == 1 else 0
            settled = pending == 0
            return {
                "schema_version": 1,
                "scope": "process",
                "provider": "anthropic",
                "model": "fake-consol-model",
                "provider_enabled": True,
                "telemetry_status": "complete" if settled else "incomplete",
                "telemetry_complete": settled,
                "usage_complete": True,
                "automatic_calls_tracked": True,
                "manual_calls": 1,
                "automatic_calls": 1,
                "calls": 2,
                "failed_calls": 0,
                "batch_failures": 0,
                "usage_unavailable_calls": 0,
                "in_flight_calls": 0,
                "pending_scope": "session",
                "pending_episodes": pending,
                "settled": settled,
                "events_consolidated": 2,
                "graph_mutations": {"added": 1, "updated": 0, "invalidated": 0, "noop": 1},
                "input_tokens": 10,
                "output_tokens": 5,
                "cache_read_input_tokens": 6,
                "cache_creation_input_tokens": 4,
                "manual_input_tokens": 6,
                "manual_output_tokens": 3,
                "manual_cache_read_input_tokens": 4,
                "manual_cache_creation_input_tokens": 2,
                "automatic_input_tokens": 4,
                "automatic_output_tokens": 2,
                "automatic_cache_read_input_tokens": 2,
                "automatic_cache_creation_input_tokens": 2,
                "incomplete_reasons": [] if settled else ["pending_episodes_unsettled"],
                "session_id": session_id,
            }

    seen_clients: list[ResourceBackedClient] = []

    def _factory(ns: str) -> ResourceBackedClient:
        c = ResourceBackedClient(ns)
        seen_clients.append(c)
        return c

    rep = await harness.run_benchmark(
        scenario=scenario,
        fixture_dir=FIXTURE_DIR,
        model="fake-model",
        repetitions=1,
        agent=FakeAgent(),
        memory_client_factory=_factory,
        workspace_root=tmp_path / "ok",
        cache_accounting_mode="additive",
        consolidation_model="fake-consol-model",
        consolidation_provider="anthropic",
        consolidation_settle_timeout_seconds=2.0,
        consolidation_settle_poll_interval_seconds=0.01,
    )
    assert len(seen_clients) == 1
    assert seen_clients[0].poll_count == 2
    assert rep["summary"]["comparable_pairs"] == 1
    assert rep["summary"]["consolidation_cost_complete"] is True
    assert rep["summary"]["consolidation_telemetry_status"] == "complete"

    cortex_run = [r for r in rep["runs"] if r["arm"] == "cortex"][0]
    consol = cortex_run["consolidation"]
    assert consol["calls"] == 2
    assert consol["manual_calls"] == 1
    assert consol["automatic_calls"] == 1
    assert consol["events_consolidated"] == 2
    assert consol["graph_mutations"]["added"] == 1
    assert consol["input_tokens"] == 10
    assert consol["cache_read_input_tokens"] == 6
    assert consol["cache_creation_input_tokens"] == 4

    # In additive mode: effective consolidation input = 10 + 6 + 4 = 20; hot path = 60 -> total = 80 vs 100 baseline.
    cmp0 = rep["pair_comparisons"][0]
    assert cmp0["cortex_hot_path_input_tokens"] == 60
    assert cmp0["cortex_consolidation_input_tokens"] == 20
    assert cmp0["cortex_total_input_tokens"] == 80
    assert cmp0["hot_path_input_token_reduction_pct"] == pytest.approx(40.0)
    assert cmp0["input_token_reduction_pct"] == pytest.approx(20.0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case_name,override,expected_reason",
    [
        (
            "pending_unsettled",
            {"pending_episodes": 2, "settled": False, "telemetry_status": "incomplete", "incomplete_reasons": ["pending_episodes_unsettled"]},
            "pending_episodes_unsettled",
        ),
        (
            "usage_unavailable",
            {
                "usage_unavailable_calls": 1,
                "usage_complete": False,
                "telemetry_status": "incomplete",
                "input_tokens": None,
                "output_tokens": None,
                "incomplete_reasons": ["provider_usage_unavailable"],
            },
            "provider_usage_unavailable",
        ),
        (
            "call_failed",
            {
                "failed_calls": 1,
                "usage_complete": False,
                "telemetry_status": "incomplete",
                "input_tokens": None,
                "output_tokens": None,
                "incomplete_reasons": ["consolidation_call_failed"],
            },
            "consolidation_call_failed",
        ),
        (
            "missing_pending_count",
            {
                "pending_episodes": None,
                "settled": None,
                "telemetry_status": "unconfirmed",
                "incomplete_reasons": ["pending_episode_count_unavailable"],
            },
            "pending_episode_count_unavailable",
        ),
    ],
)
async def test_resource_telemetry_preserves_incomplete_for_unsettled_failures_and_unavailable_usage(
    tmp_path: Path,
    case_name: str,
    override: dict[str, Any],
    expected_reason: str,
) -> None:
    harness = _load_harness()
    scenario = _mini_exec_scenario(FIXTURE_DIR, include_exec_checkpoint=False)

    class FakeAgent:
        async def run_turn(self, request: Any) -> Any:
            return harness.AgentTurnResponse(
                success=True,
                response_text="ok",
                input_tokens=100 if request.arm == "baseline" else 60,
                output_tokens=10,
                latency_ms=5.0,
            )

    class IncompleteResourceClient(harness.InMemoryFakeMemoryClient):
        supports_consolidation_telemetry_resource = True
        tracks_automatic_consolidation = True
        consolidation_telemetry_confirmed = True

        async def read_consolidation_telemetry(self, session_id: str | None = None) -> dict[str, Any]:
            base: dict[str, Any] = {
                "schema_version": 1,
                "scope": "process",
                "provider": "anthropic",
                "model": "fake-consol-model",
                "provider_enabled": True,
                "telemetry_status": "complete",
                "telemetry_complete": True,
                "usage_complete": True,
                "automatic_calls_tracked": True,
                "manual_calls": 0,
                "automatic_calls": 1,
                "calls": 1,
                "failed_calls": 0,
                "batch_failures": 0,
                "usage_unavailable_calls": 0,
                "in_flight_calls": 0,
                "pending_scope": "session",
                "pending_episodes": 0,
                "settled": True,
                "events_consolidated": 1,
                "graph_mutations": {"added": 0, "updated": 0, "invalidated": 0, "noop": 1},
                "input_tokens": 10,
                "output_tokens": 5,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
                "incomplete_reasons": [],
            }
            base.update(override)
            return base

    rep = await harness.run_benchmark(
        scenario=scenario,
        fixture_dir=FIXTURE_DIR,
        model="fake-model",
        repetitions=1,
        agent=FakeAgent(),
        memory_client_factory=lambda ns: IncompleteResourceClient(ns),
        workspace_root=tmp_path / case_name,
        consolidation_settle_timeout_seconds=0.05,
        consolidation_settle_poll_interval_seconds=0.01,
    )
    assert rep["summary"]["comparable_pairs"] == 0
    assert rep["summary"]["consolidation_cost_complete"] is False
    assert rep["summary"]["input_token_reduction_pct"] is None
    assert expected_reason in rep["pair_comparisons"][0]["exclusion_reasons"]
    cortex_run = [r for r in rep["runs"] if r["arm"] == "cortex"][0]
    assert cortex_run["consolidation"]["telemetry_status"] == "incomplete"
    assert cortex_run["consolidation"]["input_tokens"] is None
    assert cortex_run["consolidation"]["cost_usd"] is None


@pytest.mark.asyncio
async def test_stdio_mcp_client_reads_real_cortex_telemetry_resource_and_handles_legacy_server() -> None:
    harness = _load_harness()
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, patch
    from mcp.shared.memory import create_connected_server_and_client_session
    from cortex.config import CortexConfig
    from cortex.engine.reflection import AnthropicReflectionProvider
    from cortex.mcp.server import create_cortex_mcp_server

    # 1. Real CortexMemory server with fake Anthropic provider.
    class _FakeMessages:
        async def create(self, **kwargs):
            return SimpleNamespace(content=[], usage=None)

    provider = AnthropicReflectionProvider(
        model="fake-haiku",
        api_key="sk-secret-do-not-expose",
        client=SimpleNamespace(messages=_FakeMessages()),
    )
    cfg = CortexConfig(
        llm_provider="anthropic",
        llm_model="fake-haiku",
        llm_api_key="sk-secret-do-not-expose",
    )
    server = create_cortex_mcp_server(config=cfg, reflection_provider=provider)

    with patch("cortex.storage.postgres_store.PostgresEpisodicStore.connect", new_callable=AsyncMock), \
         patch("cortex.storage.neo4j_store.Neo4jGraphStore.connect", new_callable=AsyncMock), \
         patch("cortex.storage.postgres_store.PostgresEpisodicStore.disconnect", new_callable=AsyncMock), \
         patch("cortex.storage.neo4j_store.Neo4jGraphStore.disconnect", new_callable=AsyncMock), \
         patch("cortex.mcp.server._initialize_memory_schema", new_callable=AsyncMock), \
         patch("cortex.engine.consolidation_worker.ConsolidationWorker.serve", new_callable=AsyncMock):
        async with create_connected_server_and_client_session(server._mcp_server) as session:
            client = harness.StdioMcpMemoryClient("unused", [])
            client._session = session
            listed_res = await session.list_resources()
            listed_tpl = await session.list_resource_templates()
            client._resource_uris = {str(r.uri) for r in listed_res.resources}
            client._resource_templates = {str(t.uriTemplate) for t in listed_tpl.resourceTemplates}
            client.supports_consolidation_telemetry_resource = True

            with patch("cortex.storage.postgres_store.PostgresEpisodicStore.is_connected", True), \
                 patch(
                     "cortex.storage.postgres_store.PostgresEpisodicStore.count_unconsolidated",
                     new_callable=AsyncMock,
                     return_value=0,
                 ):
                snap = await client.read_consolidation_telemetry(session_id="sess_live_fake")
                assert snap is not None
                assert snap["schema_version"] == 1
                assert snap["scope"] == "process"
                assert snap["pending_scope"] == "session"
                assert snap["session_id"] == "sess_live_fake"
                assert snap["pending_episodes"] == 0
                assert snap["settled"] is True
                assert snap["telemetry_status"] == "complete"
                assert "sk-secret-do-not-expose" not in json.dumps(snap)

    # 2. Legacy server without telemetry resources returns None.
    legacy = harness.StdioMcpMemoryClient("unused", [])
    legacy._session = SimpleNamespace()
    legacy._resource_uris = set()
    legacy._resource_templates = set()
    assert await legacy.read_consolidation_telemetry(session_id="sess_old") is None


@pytest.mark.asyncio
async def test_stdio_mcp_client_isolated_cwd_blocks_host_dotenv_and_preserves_imports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _load_harness()

    fake_checkout = tmp_path / "checkout"
    fake_checkout.mkdir()
    (fake_checkout / ".env").write_text(
        "\n".join(
            [
                "CORTEX_LLM_PROVIDER=anthropic",
                "CORTEX_LLM_MODEL=sentinel-dotenv-model",
                "CORTEX_LLM_API_KEY=sk-sentinel-dotenv-secret",
                "CORTEX_EMBEDDING_MODEL=sentinel-embedding-model",
                "CORTEX_WORKING_MEMORY_TOKEN_CAP=12345",
                "CORTEX_POSTGRES_URL=postgresql://sentinel:sentinel@localhost:5432/sentinel",
                "CORTEX_NEO4J_URI=bolt://localhost:7687",
                "CORTEX_NEO4J_USER=sentinel_user",
                "CORTEX_NEO4J_PASSWORD=sentinel_password",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # Relative PYTHONPATH package in checkout to prove absolutization preserves imports across cwd change.
    sentinel_src = fake_checkout / "rel_src"
    sentinel_src.mkdir()
    (sentinel_src / "rel_import_marker.py").write_text("MARKER = 'imported-via-rel-pythonpath'\n", encoding="utf-8")

    monkeypatch.chdir(fake_checkout)
    checkout_src = Path(__file__).resolve().parents[2] / "src"
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(("rel_src", str(checkout_src))))
    monkeypatch.setenv("CORTEX_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("CORTEX_LLM_MODEL", "host-env-sentinel")
    monkeypatch.setenv("CORTEX_LLM_API_KEY", "sk-host-env-sentinel")
    monkeypatch.setenv("CORTEX_EMBEDDING_MODEL", "host-env-embed-sentinel")

    store = harness.ProvisionedStoreConfig(
        namespace="ns-dotenv-iso",
        postgres_url="postgresql://cortex:unique_iso_pw@127.0.0.1:49100/cortex_iso_test",
        neo4j_uri="bolt://127.0.0.1:49101",
        neo4j_user="neo4j",
        neo4j_password="unique_iso_neo_pw",
    )
    env = harness.build_isolated_mcp_env(store, consolidation_provider="disabled")

    probe_script = (
        "import json, os; from pathlib import Path; "
        "from mcp.server.fastmcp import FastMCP; "
        "import cortex.mcp.server as cms; "
        "from cortex.config import CortexConfig; "
        "import rel_import_marker; "
        "mcp = FastMCP('probe'); "
        "\n@mcp.tool()\n"
        "def inspect_env() -> dict:\n"
        "    cfg = CortexConfig()\n"
        "    key_val = cfg.llm_api_key.get_secret_value() if cfg.llm_api_key is not None else ''\n"
        "    return {\n"
        "        'cwd': str(Path.cwd().resolve()),\n"
        "        'cwd_entries': sorted(p.name for p in Path.cwd().iterdir()),\n"
        "        'marker': rel_import_marker.MARKER,\n"
        "        'cortex_server_file': str(Path(cms.__file__).resolve()),\n"
        "        'llm_provider': cfg.llm_provider,\n"
        "        'llm_model': cfg.llm_model,\n"
        "        'llm_api_key': key_val,\n"
        "        'embedding_model': cfg.embedding_model,\n"
        "        'working_memory_token_cap': cfg.working_memory_token_cap,\n"
        "        'postgres_url': cfg.postgres_url,\n"
        "        'neo4j_uri': cfg.neo4j_uri,\n"
        "        'neo4j_user': cfg.neo4j_user,\n"
        "        'neo4j_password': cfg.neo4j_password,\n"
        "    }\n"
        "mcp.run(transport='stdio')\n"
    )

    client = harness.StdioMcpMemoryClient(sys.executable, ["-c", probe_script], env=env)
    child_cwd: Path | None = None
    try:
        await client.connect()
        child_cwd = client._effective_cwd
        assert child_cwd is not None
        assert child_cwd.resolve() != fake_checkout.resolve()
        info = await client._call_tool("inspect_env", {})
        assert info["cwd"] == str(child_cwd.resolve())
        assert info["cwd_entries"] == []
        assert info["marker"] == "imported-via-rel-pythonpath"
        assert Path(info["cortex_server_file"]) == checkout_src / "cortex/mcp/server.py"
        # Zero host .env or host env sentinels loaded; disabled LLM pinned explicitly.
        assert info["llm_provider"] == "disabled"
        assert info["llm_model"] == ""
        assert info["llm_api_key"] == ""
        assert info["embedding_model"] == "BAAI/bge-small-en-v1.5"
        assert info["working_memory_token_cap"] == 4000
        assert info["postgres_url"] == store.postgres_url
        assert info["neo4j_uri"] == store.neo4j_uri
        assert info["neo4j_user"] == store.neo4j_user
        assert info["neo4j_password"] == store.neo4j_password
        assert "sentinel" not in json.dumps(info)
    finally:
        await client.close()

    assert child_cwd is not None and not child_cwd.exists()

    # Failed connect() must also remove the owned temporary cwd.
    bad_client = harness.StdioMcpMemoryClient(sys.executable, ["-c", "import sys; sys.exit(1)"], env=env)
    with pytest.raises(Exception):
        await bad_client.connect()
    assert bad_client._effective_cwd is None


def test_compute_cost_usd_counts_cache_creation_with_optional_rate() -> None:
    harness = _load_harness()

    pricing_explicit = {
        "claude-main": {
            "input_per_mtok": 3.0,
            "cached_input_per_mtok": 0.3,
            "cache_creation_input_per_mtok": 3.75,
            "output_per_mtok": 15.0,
        },
        "claude-default-create": {
            "input_per_mtok": 4.0,
            "cached_input_per_mtok": 0.4,
            "output_per_mtok": 20.0,
        },
    }

    # Additive mode with distinct cache_creation_input_per_mtok
    cost_explicit = harness._compute_cost_usd(
        model="claude-main",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        cache_read_input_tokens=1_000_000,
        cache_creation_input_tokens=1_000_000,
        pricing=pricing_explicit,
        cache_accounting_mode="additive",
    )
    assert cost_explicit == pytest.approx(3.0 + 0.3 + 3.75 + 15.0)

    # Additive mode without cache_creation_input_per_mtok defaults to input_per_mtok
    cost_default = harness._compute_cost_usd(
        model="claude-default-create",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        cache_read_input_tokens=1_000_000,
        cache_creation_input_tokens=1_000_000,
        pricing=pricing_explicit,
        cache_accounting_mode="additive",
    )
    assert cost_default == pytest.approx(4.0 + 0.4 + 4.0 + 20.0)

    # Inclusive mode subtracts both cache_read and cache_creation so tokens are not double-charged
    cost_inclusive = harness._compute_cost_usd(
        model="claude-main",
        input_tokens=1_000_000,
        output_tokens=0,
        cache_read_input_tokens=200_000,
        cache_creation_input_tokens=100_000,
        pricing=pricing_explicit,
        cache_accounting_mode="inclusive",
    )
    expected_inclusive = (700_000 / 1e6) * 3.0 + (200_000 / 1e6) * 0.3 + (100_000 / 1e6) * 3.75
    assert cost_inclusive == pytest.approx(expected_inclusive)


def test_summarize_runs_derives_reflection_cache_mode_from_provider() -> None:
    harness = _load_harness()

    pricing = {
        "gpt-main": {
            "input_per_mtok": 2.0,
            "cached_input_per_mtok": 0.5,
            "output_per_mtok": 8.0,
        },
        "claude-reflect": {
            "input_per_mtok": 1.0,
            "cached_input_per_mtok": 0.1,
            "cache_creation_input_per_mtok": 1.25,
            "output_per_mtok": 5.0,
        },
        "claude-reflect-default-create": {
            "input_per_mtok": 1.0,
            "cached_input_per_mtok": 0.1,
            "output_per_mtok": 5.0,
        },
    }

    # Mixed: OpenAI main arm (inclusive) + Anthropic reflection (additive)
    baseline_openai = harness.make_arm_run(
        arm="baseline",
        pair_id=1,
        arm_order=["baseline", "cortex"],
        position_in_pair=1,
        session_id="sb",
        memory_namespace="nsb",
        workspace_path="/tmp/b",
        cold_start=True,
        status="completed",
        turns=[
            harness.make_turn_record(
                arm="baseline",
                pair_id=1,
                arm_order=["baseline", "cortex"],
                position_in_pair=1,
                session_id="sb",
                turn=1,
                cold_start=True,
                success=True,
                input_tokens=1_000,
                output_tokens=100,
                cache_read_input_tokens=200,
                cache_creation_input_tokens=0,
            )
        ],
    )
    cortex_openai_with_anthropic_reflect = harness.make_arm_run(
        arm="cortex",
        pair_id=1,
        arm_order=["baseline", "cortex"],
        position_in_pair=2,
        session_id="sc",
        memory_namespace="nsc",
        workspace_path="/tmp/c",
        cold_start=True,
        status="completed",
        turns=[
            harness.make_turn_record(
                arm="cortex",
                pair_id=1,
                arm_order=["baseline", "cortex"],
                position_in_pair=2,
                session_id="sc",
                turn=1,
                cold_start=True,
                success=True,
                input_tokens=400,
                output_tokens=100,
                cache_read_input_tokens=100,
                cache_creation_input_tokens=None,
            )
        ],
        consolidation={
            "model": "claude-reflect",
            "provider": "anthropic",
            "telemetry_status": "complete",
            "automatic_calls_tracked": True,
            "calls": 1,
            "input_tokens": 100,
            "output_tokens": 40,
            "cache_read_input_tokens": 80,
            "cache_creation_input_tokens": 50,
            "cost_usd": None,
            "incomplete_reasons": [],
        },
    )

    summary, comparisons = harness.summarize_runs(
        [baseline_openai, cortex_openai_with_anthropic_reflect],
        expected_turns=1,
        expected_pairs=1,
        cache_accounting_mode="inclusive",
        model="gpt-main",
        pricing=pricing,
    )
    cmp0 = comparisons[0]
    assert cmp0["comparable"] is True
    assert cmp0["consolidation_cache_accounting_mode"] == "additive"
    assert cmp0["baseline_input_tokens"] == 1_000
    assert cmp0["cortex_hot_path_input_tokens"] == 400
    # Anthropic reflection effective input = 100 + 80 + 50 = 230 (not 100)
    assert cmp0["cortex_consolidation_input_tokens"] == 230
    assert cmp0["cortex_total_input_tokens"] == 630
    assert cmp0["hot_path_input_token_reduction_pct"] == pytest.approx(60.0)
    assert cmp0["input_token_reduction_pct"] == pytest.approx(37.0)
    assert summary["input_token_reduction_pct"] == pytest.approx(37.0)

    expected_b_cost = (800 / 1e6) * 2.0 + (200 / 1e6) * 0.5 + (100 / 1e6) * 8.0
    expected_c_hot_cost = (300 / 1e6) * 2.0 + (100 / 1e6) * 0.5 + (100 / 1e6) * 8.0
    expected_c_consol_cost = (100 / 1e6) * 1.0 + (80 / 1e6) * 0.1 + (50 / 1e6) * 1.25 + (40 / 1e6) * 5.0
    assert cmp0["baseline_cost_usd"] == pytest.approx(expected_b_cost)
    assert cmp0["cortex_total_cost_usd"] == pytest.approx(expected_c_hot_cost + expected_c_consol_cost)

    # Same mixed run with reflection model omitting cache_creation_input_per_mtok -> defaults to input_per_mtok
    cortex_default_create = dict(cortex_openai_with_anthropic_reflect)
    cortex_default_create["consolidation"] = dict(
        cortex_openai_with_anthropic_reflect["consolidation"],
        model="claude-reflect-default-create",
    )
    _, comparisons_default = harness.summarize_runs(
        [baseline_openai, cortex_default_create],
        expected_turns=1,
        expected_pairs=1,
        cache_accounting_mode="inclusive",
        model="gpt-main",
        pricing=pricing,
    )
    expected_default_consol_cost = (100 / 1e6) * 1.0 + (80 / 1e6) * 0.1 + (50 / 1e6) * 1.0 + (40 / 1e6) * 5.0
    assert comparisons_default[0]["cortex_total_cost_usd"] == pytest.approx(
        expected_c_hot_cost + expected_default_consol_cost
    )

    # Reverse mixed: Anthropic main arm (additive) + OpenAI reflection (inclusive)
    cortex_anthropic_with_openai_reflect = harness.make_arm_run(
        arm="cortex",
        pair_id=1,
        arm_order=["baseline", "cortex"],
        position_in_pair=2,
        session_id="sc2",
        memory_namespace="nsc2",
        workspace_path="/tmp/c2",
        cold_start=True,
        status="completed",
        turns=[
            harness.make_turn_record(
                arm="cortex",
                pair_id=1,
                arm_order=["baseline", "cortex"],
                position_in_pair=2,
                session_id="sc2",
                turn=1,
                cold_start=True,
                success=True,
                input_tokens=300,
                output_tokens=50,
                cache_read_input_tokens=100,
                cache_creation_input_tokens=50,
            )
        ],
        consolidation={
            "model": "gpt-main",
            "provider": "openai",
            "telemetry_status": "complete",
            "automatic_calls_tracked": True,
            "calls": 1,
            "input_tokens": 200,
            "output_tokens": 30,
            "cache_read_input_tokens": 150,
            "cache_creation_input_tokens": 0,
            "cost_usd": None,
            "incomplete_reasons": [],
        },
    )
    baseline_anthropic = harness.make_arm_run(
        arm="baseline",
        pair_id=1,
        arm_order=["baseline", "cortex"],
        position_in_pair=1,
        session_id="sb2",
        memory_namespace="nsb2",
        workspace_path="/tmp/b2",
        cold_start=True,
        status="completed",
        turns=[
            harness.make_turn_record(
                arm="baseline",
                pair_id=1,
                arm_order=["baseline", "cortex"],
                position_in_pair=1,
                session_id="sb2",
                turn=1,
                cold_start=True,
                success=True,
                input_tokens=900,
                output_tokens=50,
                cache_read_input_tokens=100,
                cache_creation_input_tokens=None,
            )
        ],
    )
    _, comparisons_rev = harness.summarize_runs(
        [baseline_anthropic, cortex_anthropic_with_openai_reflect],
        expected_turns=1,
        expected_pairs=1,
        cache_accounting_mode="additive",
        model="claude-reflect",
        pricing=pricing,
    )
    rev0 = comparisons_rev[0]
    assert rev0["comparable"] is True
    assert rev0["consolidation_cache_accounting_mode"] == "inclusive"
    assert rev0["cortex_hot_path_input_tokens"] == 450
    # OpenAI reflection effective input stays 200 (not 200 + 150)
    assert rev0["cortex_consolidation_input_tokens"] == 200
    assert rev0["cortex_total_input_tokens"] == 650
    expected_rev_b_cost = (900 / 1e6) * 1.0 + (100 / 1e6) * 0.1 + (50 / 1e6) * 5.0
    expected_rev_c_hot_cost = (300 / 1e6) * 1.0 + (100 / 1e6) * 0.1 + (50 / 1e6) * 1.25 + (50 / 1e6) * 5.0
    expected_rev_c_consol_cost = (50 / 1e6) * 2.0 + (150 / 1e6) * 0.5 + (30 / 1e6) * 8.0
    assert rev0["baseline_cost_usd"] == pytest.approx(expected_rev_b_cost)
    assert rev0["cortex_total_cost_usd"] == pytest.approx(expected_rev_c_hot_cost + expected_rev_c_consol_cost)

    defs = harness.build_definitions("inclusive")
    assert "cache_creation_input_per_mtok" in defs["pricing"]
    assert "anthropic -> additive" in defs["consolidation_cache_accounting_mode"]
    assert "CORTEX_LLM_PROVIDER" in defs["mcp_isolation"]
    assert "isolated empty temporary cwd" in defs["mcp_isolation"]


def test_summarize_runs_counts_partial_turn_cache_creation_in_cost() -> None:
    harness = _load_harness()
    pricing = {
        "claude-main": {
            "input_per_mtok": 3.0,
            "cached_input_per_mtok": 0.3,
            "cache_creation_input_per_mtok": 3.75,
            "output_per_mtok": 15.0,
        }
    }
    baseline = harness.make_arm_run(
        arm="baseline",
        pair_id=1,
        arm_order=["baseline", "cortex"],
        position_in_pair=1,
        session_id="sb",
        memory_namespace="nsb",
        workspace_path="/tmp/b",
        cold_start=True,
        status="completed",
        turns=[
            harness.make_turn_record(
                arm="baseline",
                pair_id=1,
                arm_order=["baseline", "cortex"],
                position_in_pair=1,
                session_id="sb",
                turn=1,
                cold_start=True,
                success=True,
                input_tokens=100,
                output_tokens=10,
                cache_read_input_tokens=20,
                cache_creation_input_tokens=50,
            ),
            harness.make_turn_record(
                arm="baseline",
                pair_id=1,
                arm_order=["baseline", "cortex"],
                position_in_pair=1,
                session_id="sb",
                turn=2,
                cold_start=False,
                success=True,
                input_tokens=100,
                output_tokens=10,
                cache_read_input_tokens=None,
                cache_creation_input_tokens=None,
            ),
        ],
    )
    cortex = harness.make_arm_run(
        arm="cortex",
        pair_id=1,
        arm_order=["baseline", "cortex"],
        position_in_pair=2,
        session_id="sc",
        memory_namespace="nsc",
        workspace_path="/tmp/c",
        cold_start=True,
        status="completed",
        turns=[
            harness.make_turn_record(
                arm="cortex",
                pair_id=1,
                arm_order=["baseline", "cortex"],
                position_in_pair=2,
                session_id="sc",
                turn=1,
                cold_start=True,
                success=True,
                input_tokens=80,
                output_tokens=10,
                cache_read_input_tokens=10,
                cache_creation_input_tokens=0,
            ),
            harness.make_turn_record(
                arm="cortex",
                pair_id=1,
                arm_order=["baseline", "cortex"],
                position_in_pair=2,
                session_id="sc",
                turn=2,
                cold_start=False,
                success=True,
                input_tokens=80,
                output_tokens=10,
                cache_read_input_tokens=10,
                cache_creation_input_tokens=0,
            ),
        ],
        consolidation=harness.empty_consolidation_usage(
            telemetry_status="complete",
            automatic_calls_tracked=True,
            automatic_calls=0,
        ),
    )
    _, cmps = harness.summarize_runs(
        [baseline, cortex],
        expected_turns=2,
        expected_pairs=1,
        cache_accounting_mode="additive",
        model="claude-main",
        pricing=pricing,
    )
    expected_b = (200 / 1e6) * 3.0 + (20 / 1e6) * 0.3 + (50 / 1e6) * 3.75 + (20 / 1e6) * 15.0
    assert cmps[0]["baseline_cost_usd"] == pytest.approx(expected_b)
