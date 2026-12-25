"""Hardware-free tests for single100 acceptance boundaries and state ordering."""
import ast
import itertools
from pathlib import Path
import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np

import single100_greedy as greedy
from single100_output import validate_result, snapshot_result
from single100_schedule import schedule


class V(np.ndarray):
    def int(self):
        return self.astype(np.int32)


class Checks(unittest.TestCase):
    def test_three_token_acceptance(self):
        for a, b, c in itertools.product((-1, 7, 8, 9), repeat=3):
            target = np.asarray([7, 8, 9]).view(V)
            draft = np.asarray([a, b, c]).view(V)
            n = greedy.prefix_length(target, draft)
            self.assertEqual(n.tolist(), [1 if b != 7 else (2 if c != 8 else 3)])
            self.assertEqual(target[:n[0]-1].tolist(), draft[1:n[0]].tolist())

    def test_reject_general_sampling(self):
        b = NS(num_reqs=1, num_draft_tokens=2, logits_indices=NS(numel=lambda: 3),
               idx_mapping_np=[0])
        r = NS(batch_sharder=None, vocab_size=248320, speculator=NS(draft_logits=None),
               sampler=NS(return_sampling_mask=False, compute_nans=False,
                          trace_replay_state=None, needs_logits_processing=[False],
                          sampling_states=NS(any_greedy=lambda _: True),
                          get_logprobs_dims=lambda _: None),
               rejection_sampler=NS(num_speculative_steps=2,
                                    enable_adaptive_verification=False,
                                    synthetic_conditional_rates=None,
                                    use_block_verification=False, watermark_key=None))
        self.assertTrue(greedy.eligible(r, b, None))
        self.assertFalse(greedy.eligible(r, b, object()))
        for obj, key, value in [(r, "batch_sharder", 1), (b, "num_reqs", 2),
                                (r.sampler, "needs_logits_processing", [True]),
                                (r.sampler, "get_logprobs_dims", lambda _: (1, 0)),
                                (r.sampler.sampling_states, "any_greedy", lambda _: False),
                                (r.rejection_sampler, "watermark_key", 1)]:
            with patch.object(obj, key, value):
                self.assertFalse(greedy.eligible(r, b, None))

    def test_producer_and_async_corruption(self):
        class Fake:
            def __init__(self, values):
                self.values = values
            def detach(self):
                return self
            def cpu(self):
                return self
            def tolist(self):
                return self.values
        with patch.dict(os.environ, Q4_TOKEN_AUDIT="1"):
            with self.assertRaisesRegex(RuntimeError, "sampler"):
                snapshot_result(Fake([[4649122191432941568]]), Fake([1]))
            snapshot = snapshot_result(Fake([[1, 2, -1]]), Fake([2]))
            validate_result([[1, 2, 999999]], [2], snapshot)
            with self.assertRaisesRegex(RuntimeError, "copy mismatch"):
                validate_result([[1, 3, 0]], [2], snapshot)
            with self.assertRaisesRegex(RuntimeError, "copy after valid"):
                validate_result([[1, -1, 0]], [2], snapshot)
        for bad in [-1, 4, True]:
            with self.assertRaises(RuntimeError):
                validate_result([[1, 2, 3]], [bad], None)

    def test_short_causal_indices(self):
        path = Path(__file__).resolve().parents[2] / "production_overlay/vllm/models/qwen4_exp/amd/ops/qsa.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        fn = next(n for n in tree.body if getattr(n, "name", "") == "_short_causal_indices")
        rhs = next(n.value for n in fn.body if isinstance(n, ast.Assign)
                   and getattr(n.targets[0], "id", "") == "visible")
        boundary = compile(ast.Expression(rhs), "<causal bound>", "eval")
        for length, pos in ((0, 7), (4, 9), (64, 13), (2048, 2047), (2048, -1)):
            visible = eval(boundary, {"tl": np, "length": length, "pos": pos})
            self.assertEqual(visible, len(range(max(0, min(length, pos + 1)))))

    def test_speculation_schedule(self):
        self.assertEqual(schedule(3, "[[1,1,2],[2,3,1]]"), "[[1,1,2],[2,3,1]]")
        for value in ("[]", "[[2,2,1]]", "[[1,1,4]]", "[[1,1,true]]", "[[1,1,3],[3,3,1]]"):
            with self.assertRaises(ValueError):
                schedule(3, value)

    def test_draft_tail(self):
        # All three KV writes must precede a single shared gather index.
        rng = np.random.default_rng(18)
        x, att, inj = [rng.normal(size=(3, 4, 16)) for _ in range(3)]
        def tail(state, output, gate):
            mixed = state + output * gate
            return mixed.mean(1), mixed
        for index in (2, 1, 0, 2):
            fields = [v[[index]] for v in (x, att, inj)]
            for y, ref in zip(tail(*fields), tail(x, att, inj)):
                np.testing.assert_array_equal(y, ref[[index]])

    def test_speculative_history(self):
        rng = np.random.default_rng(44)
        for layout in ("DS", "SD"):
            hist = rng.normal(size=(7,4096,5)).astype("f")
            if layout == "SD":
                hist = hist.transpose(0,2,1).copy().transpose(0,2,1)
            weight = rng.normal(size=(4096,4)).astype("f")
            slots = [5,2,4]
            for accepted in [3,1,2,3]:
                qkv = rng.normal(size=(3,4096)).astype("f")
                old = hist.copy()
                rows = np.concatenate((hist[slots[0],:,accepted-1:accepted+2], qkv.T), axis=1)
                for t in range(3):
                    direct = np.stack([hist[slots[0],:,accepted-1+t+k]
                                       if t+k < 3 else qkv[t+k-3] for k in range(4)], 1)
                    np.testing.assert_array_equal((direct*weight).sum(1),
                                                  (rows[:,t:t+4]*weight).sum(1))
                hist[slots[0],:,:2] = old[slots[0],:,accepted:accepted+2]
                hist[slots[0],:,2:] = qkv.T
                np.testing.assert_array_equal(hist[slots[0]], rows[:,1:])
                np.testing.assert_array_equal(hist[:5], old[:5])


if __name__ == "__main__":
    unittest.main()
