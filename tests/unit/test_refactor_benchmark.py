from __future__ import annotations

import importlib.util
import json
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
