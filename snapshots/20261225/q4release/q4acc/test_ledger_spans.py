"""CPU regression for the Runner V2 execute and sample instrumentation."""

import importlib.util
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from analyze_exec_host import attribute

LEDGER = Path(__file__).parent / "bootstrap" / "q4_step_ledger.py"


def load():
    spec = importlib.util.spec_from_file_location("q4_step_ledger_under_test", LEDGER)
    mod = importlib.util.module_from_spec(spec)
    with tempfile.TemporaryDirectory() as directory, patch.dict(
        os.environ, {"Q4_STEP_LEDGER": "0", "Q4_LEDGER_DIR": directory}
    ):
        spec.loader.exec_module(mod)
    return mod


class LedgerSpanTest(unittest.TestCase):
    def test_runner_v2_records_host_stages_with_its_real_entrypoints(self):
        led = load()
        now = 100_000_000
        records = []
        stamps = []

        def spend(ms):
            nonlocal now
            now += ms * 1_000_000

        mod = SimpleNamespace(dispatch_cg_and_sync_dp=lambda: spend(2))

        class Runner:
            def __init__(self):
                self.block_tables = SimpleNamespace(apply_staged_writes=lambda: spend(1))
                self.model_state = SimpleNamespace(prepare_attn=lambda: spend(3))
                self.cudagraph_manager = SimpleNamespace(run_fullgraph=lambda desc: spend(4))

            def finish_requests(self, batch):
                spend(1)

            def prepare_inputs(self, batch):
                spend(2)
                return batch

            def prepare_attn(self, batch):
                spend(2)
                return batch

            def postprocess_sampled(self):
                spend(1)

            def execute_model(self, batch):
                self.finish_requests(batch)
                self.block_tables.apply_staged_writes()
                mod.dispatch_cg_and_sync_dp()
                batch = self.prepare_inputs(batch)
                self.prepare_attn(batch)
                self.model_state.prepare_attn()
                self.cudagraph_manager.run_fullgraph(batch)
                spend(2)
                return batch

            def sample_tokens(self):
                self.postprocess_sampled()
                return "sampled"

        mod.GPUModelRunner = Runner
        led._NS = lambda: now
        led._stamp = lambda: stamps.append(now)
        led._write = lambda kind, row: records.append(row)
        led._status = lambda *args, **kwargs: None
        led._STATE["flush_every"] = 1
        led.profiling_armed = lambda: False
        runner = Runner()
        batch = SimpleNamespace(total_num_scheduled_tokens=3)
        with patch.object(led.atexit, "register"):
            self.assertTrue(led._patch_runner(mod))

        led.recording = lambda: False
        self.assertIs(runner.execute_model(batch), batch)
        self.assertEqual(stamps, [])
        self.assertEqual(records, [])

        led.recording = lambda: True
        enclosing = []
        led._TIMING.spans = enclosing
        self.assertIs(runner.execute_model(batch), batch)
        self.assertEqual(runner.sample_tokens(), "sampled")
        self.assertEqual(len(records), 1)
        row = records[0]
        self.assertEqual(row["m"], 3)
        self.assertEqual(row["attn_metadata_host_ms"], 3)
        self.assertIs(led._TIMING.spans, enclosing)
        self.assertEqual(enclosing, [])
        self.assertEqual(row["dispatch_graph_host_ms"], 2)
        self.assertEqual(row["prepare_attn_host_ms"], 2)
        self.assertEqual(row["commit_host_ms"], 1)
        self.assertNotIn("commit", [span[0] for span in row["exec_host_intervals_ns"]])
        self.assertNotIn("prepare_inputs_gpu_ms", row)
        # Execute, sample, graph and commit each take two GPU event stamps.
        self.assertEqual(len(stamps), 8)
        metrics = attribute(row)
        self.assertEqual(metrics["execute_ms"], 17)
        self.assertEqual(metrics["target_call_ms"], 4)
        self.assertEqual(metrics["before_target_ms"], 11)
        self.assertEqual(metrics["after_target_ms"], 2)
        self.assertEqual(metrics["covered_outside_target_ms"], 11)
        self.assertEqual(metrics["unattributed_ms"], 2)

    def test_nested_intervals_and_legacy_records(self):
        self.assertIsNone(attribute({"exec_host_us": 6200, "target_host_ms": 2}))
        self.assertIsNone(attribute({"exec_host_us": 6200,
                                     "exec_host_intervals_ns": [["target", 0, 2000]]}))
        metrics = attribute({
            "exec_host_us": 9000,
            "exec_host_intervals_ns": [
                ["prepare_attn", 0, 4_000_000],
                ["nested", 1_000_000, 3_000_000],
                ["target", 5_000_000, 7_000_000],
            ],
        })
        self.assertEqual(metrics["outside_target_ms"], 7)
        self.assertEqual(metrics["covered_outside_target_ms"], 4)
        self.assertEqual(metrics["unattributed_ms"], 3)
        self.assertEqual(metrics["stages"]["nested"], 2)


if __name__ == "__main__":
    unittest.main()
