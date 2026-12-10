"""CPU-side tests for the g_gate orchestrator and perf collector.

Only fixtures and the report pipeline are exercised: no card, no weights,
no real server. Stage order, hard-gate detection, verdict logic and the
performance report schema are what these tests cover.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from acceptance.g0g9.base import StageResult, Status  # noqa: E402
from acceptance.tools.g_gate import g_gate, perf_collector  # noqa: E402


def _args(**overrides) -> argparse.Namespace:
    base = dict(repo=str(REPO), stage=None, port=8001, reports_dir=None,
                dry_run=True, scenario="ok", keep_going=False, list=False)
    base.update(overrides)
    return argparse.Namespace(**base)


# ---------------------------------------------------------------------------
# Stage registry
# ---------------------------------------------------------------------------

def test_core_stage_order():
    ids = [s.id for s in g_gate.CORE_STAGES]
    assert ids == ["G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G9"]


def test_supplementary_stages_registered():
    ids = [s.id for s in g_gate.SUPP_STAGES]
    assert ids == ["G9-CONC", "G9-STAB", "G9-MTP"]


# ---------------------------------------------------------------------------
# Hard-gate detection
# ---------------------------------------------------------------------------

def _res(status: Status, detail: str, metrics: dict) -> StageResult:
    return StageResult("GX", status, 0.01, detail, metrics)


def test_gate_detects_oom():
    res = _res(Status.FAIL, "HIP out of memory during load", {"oom": True})
    gates = g_gate.evaluate_gate(res)
    assert [g["gate"] for g in gates] == ["oom"]
    assert gates[0]["hard"]


def test_gate_detects_lowered_memory_util():
    res = _res(Status.PASS, "started", {"gpu_memory_utilization": 0.70})
    gates = g_gate.evaluate_gate(res)
    assert "memory_util_lowered" in [g["gate"] for g in gates]


def test_gate_detects_fallback():
    res = _res(Status.FAIL, "MoE fell back to reference implementation",
               {"fallback_triggered": True, "backend": "reference"})
    gates = g_gate.evaluate_gate(res)
    assert "fallback_path" in [g["gate"] for g in gates]


def test_gate_detects_precision():
    res = _res(Status.FAIL, "layer output non-finite",
               {"layer_finite": False, "rel_err": 0.31})
    gates = g_gate.evaluate_gate(res)
    assert "precision_degraded" in [g["gate"] for g in gates]


def test_benign_result_has_no_gate():
    res = _res(Status.PASS, "loaded 35 layers, finite, native path",
               {"gpu_memory_utilization": 0.95, "layer_mode": "native",
                "layer_finite": True, "fallback_triggered": False})
    assert g_gate.evaluate_gate(res) == []


# ---------------------------------------------------------------------------
# Orchestration / verdict (dry-run fixtures)
# ---------------------------------------------------------------------------

def test_ok_dry_run_covers_all_core_stages():
    with tempfile.TemporaryDirectory() as td:
        summary = g_gate.run_gate(_args(reports_dir=td))
    ids = [r["stage"] for r in summary["results"]]
    for gid in ["G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G9"]:
        assert gid in ids
    assert summary["verdict"] == "N/A"  # dry-run is never a PASS
    assert summary["counts"]["fail"] == 0
    assert summary["counts"]["error"] == 0
    assert summary["header"]["git_commit"]
    for key in ("slurm_job_id", "slurm_partition", "slurm_alloc_cpus"):
        assert key in summary["header"]


def test_oom_scenario_fails_and_aborts():
    with tempfile.TemporaryDirectory() as td:
        summary = g_gate.run_gate(_args(reports_dir=td, scenario="oom"))
        assert summary["verdict"] == "FAIL"
        gates = [g["gate"] for g in summary["hard_gates"]]
        assert gates == ["oom"]
        # stages after the aborted one are marked NOT_RUN
        assert summary["counts"]["not_run"] > 0
        assert Path(summary["report_json"]).is_file()
        assert Path(summary["report_md"]).is_file()


def test_fallback_scenario_fails():
    with tempfile.TemporaryDirectory() as td:
        summary = g_gate.run_gate(_args(reports_dir=td, scenario="fallback"))
    assert summary["verdict"] == "FAIL"
    assert "fallback_path" in [g["gate"] for g in summary["hard_gates"]]


def test_precision_scenario_fails():
    with tempfile.TemporaryDirectory() as td:
        summary = g_gate.run_gate(_args(reports_dir=td, scenario="precision"))
    assert summary["verdict"] == "FAIL"
    assert "precision_degraded" in [g["gate"] for g in summary["hard_gates"]]


def test_nonhard_failure_still_fails_verdict():
    with tempfile.TemporaryDirectory() as td:
        summary = g_gate.run_gate(_args(reports_dir=td, scenario="mixed"))
    assert summary["verdict"] == "FAIL"
    assert summary["hard_gates"] == []


# ---------------------------------------------------------------------------
# Perf collector
# ---------------------------------------------------------------------------

def test_perf_spec_fixed_calibration():
    spec = perf_collector.build_spec()
    assert spec["dtype"] == "bfloat16"
    assert spec["tensor_parallel_size"] == 2
    assert spec["output_tokens"] == 64
    assert spec["concurrency_levels"] == [1, 2, 4, 8, 16]
    ids = {m["id"] for m in spec["metrics"]}
    for required in ("ttft_ms_p50", "ttft_ms_p95", "decode_tok_s_p50",
                     "prefill_tps", "concurrency_throughput_tok_s",
                     "mtp_accept_rate", "mtp_speedup", "oom_count",
                     "orphan_workers", "deadlock_flag", "sse_ok"):
        assert required in ids


def test_perf_dry_run_values_are_none_and_targets_na():
    spec = perf_collector.build_spec()
    metrics = perf_collector.collect(None, spec, dry_run=True)
    targets = perf_collector.evaluate_targets(metrics)
    assert targets["value"] is None
    assert targets["verdict"] == "N/A"
    assert metrics["single_stream"]["decode_tok_s_p50"] is None


def test_perf_outputs_written():
    spec = perf_collector.build_spec()
    metrics = perf_collector.collect(None, spec, dry_run=True)
    with tempfile.TemporaryDirectory() as td:
        paths = perf_collector.write_outputs(spec, metrics, Path(td), "teststamp")
        assert paths["json"].is_file() and paths["csv"].is_file()
        assert paths["md"].is_file()
        payload = json.loads(paths["json"].read_text())
        assert payload["targets"]["verdict"] == "N/A"
        csv_text = paths["csv"].read_text()
        assert "concurrency" in csv_text and "mtp_accept_rate" in csv_text
