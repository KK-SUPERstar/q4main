"""Offline regression tests. No accelerator or model imports."""
import ast
import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
AMD = HERE.parents[1] / 'production_overlay/vllm/models/qwen4_exp/amd'


def load(name):
    spec = importlib.util.spec_from_file_location("offline", HERE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Checks(unittest.TestCase):
    def test_empty_tiles(self):
        # Evaluate the actual Triton predicate on CPU, including rows with
        # holes before the last valid block, padding and the 2051-column tail.
        tree = ast.parse((AMD / "ops/qsa.py").read_text(encoding="utf-8"))
        kernel = next(f for f in tree.body if getattr(f, "name", "") ==
                      "_qsa_sparse_paged_gqa_splitk_kernel")
        loop = next(n for n in kernel.body if isinstance(n, ast.For))
        gate = next(n for n in loop.body if isinstance(n, ast.Assign)
                    and getattr(n.targets[0], "id", "") == "active")
        test = compile(ast.Expression(gate.value), "tile", "eval")
        for count in (0, 1, 15, 16, 17, 128, 256, 257, 1024, 2048, 2051):
            indices = np.full(129 * 16, -1, dtype=np.int32)
            indices[:count] = np.arange(count)[::-1]
            for fragmented in (False, True):
                if fragmented:
                    indices[16:49] = -1
                    indices[2050] = 0
                keep = []
                for tile in indices.reshape(-1, 16):
                    env = dict(tl=np, logical_token=tile, SKIP_EMPTY=True)
                    active = eval(test, env)
                    self.assertEqual(active, bool(np.any(tile >= 0)))
                    if active:
                        keep.extend(tile[tile >= 0])
                    env["SKIP_EMPTY"] = False
                    self.assertTrue(eval(test, env))
                np.testing.assert_array_equal(keep, indices[indices >= 0])

    def test_residual_gather(self):
        rng = np.random.default_rng(123)
        def bf(x):
            u = x.astype(np.float32).view(np.uint32)
            rounded = u + 0x7fff + ((u >> 16) & 1)
            return (rounded & np.uint32(0xffff0000)).view(np.float32)
        for m in (1, 2, 3, 4, 16, 37):
            e = bf(rng.normal(size=(m, 1, 2048)))
            h = bf(rng.normal(size=(m, 4, 2048)))
            expected = bf(e + h)
            shards = [bf(x + y) for x, y in zip(np.split(e, 2, -1), np.split(h, 2, -1))]
            np.testing.assert_array_equal(expected.view(np.uint32),
                                          np.concatenate(shards, -1).view(np.uint32))

    def test_sse(self):
        bench = load("bench_tpot_dist")
        ids = list(range(258))
        counts = list(range(3, 259, 3))
        times = [0.1 + i * 0.024 for i in range(len(counts))]
        r = bench.measure(ids, times, counts, [], 0, times[-1] + 0.01)
        self.assertEqual(r["tps"], 125)
        for bad in (-1, 248320, 4649122191432941568, True):
            with self.assertRaisesRegex(ValueError, "invalid Qwen4 token"):
                bench.measure([bad] + ids[1:], times, counts, [], 0, times[-1])
        self.assertEqual(r["tpot_mean_ms"], 8)
        self.assertTrue(r["performance_pass"])
        self.assertFalse(bench.measure(ids, times, counts, [], 0, 3)["performance_pass"])
        slow = [0.05 + min(i, 43)*0.032 + max(i-43, 0)*0.01 for i in range(len(counts))]
        r = bench.measure(ids, slow, counts, [], 0, 2)
        self.assertGreater(r["e2e_tps"], 100)
        self.assertFalse(r["performance_pass"])
        with patch.object(bench.urllib.request, "urlopen",
                          return_value=io.BytesIO(b'data: {"choices":[{"token_ids":[1]}]}\n')):
            with self.assertRaises(ValueError):
                bench.run("test", 1)

    def test_runner(self):
        with patch.dict("os.environ", {"Q4_STEP_LEDGER": "0", "Q4_LEDGER_DIR": "unused"}):
            diag = load("bootstrap/q4_step_ledger")
        rows = []
        class Event:
            ready = False
            def query(self):
                return self.ready
            def elapsed_time(self, other):
                return 1.25
        class Runner:
            def __init__(self):
                self.cudagraph_manager = NS(run_fullgraph=lambda: 3)
                self.model = NS(compute_logits=lambda: 4)
                self.speculator = NS(prefill_cudagraph_manager=NS(run_fullgraph=lambda: 5),
                                     decode_cudagraph_manager=NS(run_fullgraph=lambda: 6))
                self.speculator.propose = lambda: (
                    self.speculator.prefill_cudagraph_manager.run_fullgraph(),
                    self.speculator.decode_cudagraph_manager.run_fullgraph())
            def sample(self):
                return self.model.compute_logits()
            def execute_model(self, batch):
                return self.cudagraph_manager.run_fullgraph()
            def sample_tokens(self):
                return self.sample(), self.speculator.propose()
        diag.recording = lambda: True
        diag.profiling_armed = lambda: False
        diag._stamp = Event
        diag._write = lambda kind, r: rows.append(r)
        diag._status = lambda *a, **kw: None
        diag._STATE["flush_every"] = 1
        with patch.object(diag.atexit, "register"):
            diag._patch_runner(NS(GPUModelRunner=Runner))
        runner = Runner()
        for _ in range(2):
            self.assertEqual(runner.execute_model(NS(total_num_scheduled_tokens=3)), 3)
            self.assertEqual(runner.sample_tokens(), (4, (5, 6)))
        self.assertFalse(rows)
        Event.ready = True
        diag._flush_pending()
        self.assertEqual(len(rows), 2)
        self.assertTrue(rows[0]["full_cg"])
        for name in ("target", "head", "verify", "propose", "draft0", "draft_next"):
            self.assertEqual(rows[1][name + "_calls"], 1)
        self.assertEqual(rows[1]["step_gpu_ms"], 1.25)
        self.assertEqual(rows[1]["handoff_gpu_ms"], 1.25)


if __name__ == "__main__":
    unittest.main()
