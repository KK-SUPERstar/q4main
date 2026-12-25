"""CPU wiring contracts for the isolated TP2 candidate tree.

These do not run kernels; they fail if a pinned site file drifts away from the
exact anchors the runtime patches rely on, or if a safety precondition is
removed from an injected hot path.
"""
import importlib.util
import os
from types import SimpleNamespace
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def site(*parts):
    sp = os.environ.get("Q4SP")
    if not sp:
        raise unittest.SkipTest("Q4SP not set")
    fn = os.path.join(sp, *parts)
    if not os.path.exists(fn):
        raise unittest.SkipTest("missing " + fn)
    return open(fn).read()


class WiringContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapt = load("adapt_contract", "adapt_single100.py")

    def test_draft_tail_uses_compact_row_selection(self):
        src = site("vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py")
        out = self.adapt.adapt(self.adapt.SPEC, src)
        self.assertIn("q4_tail_indices", out)
        self.assertIn("q4_compact_tail", out)
        # R36 prefill must keep its first sampled draft write.
        self.assertIn("self.draft_tokens[:num_reqs, 0] = self.sample_draft(", out)

    def test_gdn_spec3_is_decode_only_and_gets_accepted(self):
        src = site("vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py")
        out = self.adapt.adapt(self.adapt.GDN, src)
        # Mixed prefill/decode is the known state-divergence path; the indexed
        # three-step kernel must not run there until its commit is proven.
        self.assertIn("attn_metadata.num_prefills == 0", out)
        self.assertIn("attn_metadata.num_spec_decodes == 1", out)
        self.assertIn("num_accepted_tokens", out)
        self.assertIn("_q4_scan(", out)

    def test_overlay_mtp_carries_tail_and_gather(self):
        fn = os.path.join(
            ROOT, "production_overlay/vllm/models/qwen4_exp/amd/mtp.py")
        if not os.path.exists(fn):
            self.skipTest("overlay mtp absent")
        src = open(fn).read()
        self.assertIn("q4_tail_indices", src)
        self.assertIn("Q4_MTP_GATHER_RESIDUAL", src)
        self.assertIn("tensor_model_parallel_all_gather", src)

    def test_r15_qsa_draft_metadata_hooks_present(self):
        src = site("vllm/models/qwen4_exp/common/qsa_cache.py")
        self.assertIn("supports_draft_decode_metadata_update", src)
        self.assertIn("def update_draft_decode_metadata", src)

    def test_sampler_upload_guard_preserves_admission_and_extensions(self):
        class Sampler:
            def __init__(self):
                self.logits_processors = [None] * 3
                self.trace_replay_state = None
                self.uploads = 0

            def apply_staged_writes(self):
                self.uploads += 1

        entry = """def step(self, scheduler_output):
        if self.sampler is not None:
            self.sampler.apply_staged_writes()
"""
        env = {"Sampler": Sampler, "_Q4_SAMPLER_UPLOAD_ON_ADMISSION": True}
        exec(self.adapt.adapt(self.adapt.RUNNER, entry), env)
        plain = Sampler()
        runner = SimpleNamespace(sampler=plain)
        cached = SimpleNamespace(scheduled_new_reqs=[])
        admission = SimpleNamespace(scheduled_new_reqs=[object()])
        env["step"](runner, admission)
        env["step"](runner, cached)
        env["step"](runner, admission)  # Including a streaming update.
        self.assertEqual(plain.uploads, 2)
        plain.logits_processors.append(object())
        env["step"](runner, cached)
        plain.logits_processors.pop()
        plain.trace_replay_state = object()
        env["step"](runner, cached)
        plain.trace_replay_state = None
        env["_Q4_SAMPLER_UPLOAD_ON_ADMISSION"] = False
        env["step"](runner, cached)
        self.assertEqual(plain.uploads, 5)

    def test_block_count_upload_tracks_counts_independently_of_ids(self):
        class Counts:
            def __init__(self):
                self.np = {(0, 0): 0}
                self.uploads = []

            def copy_to_uva(self):
                self.uploads.append(self.np[0, 0])

        source = """class Table:
    def __init__(self):
        self.num_blocks = UvaBackedTensor()
        self.staged = []
        self.applied = []

    def append(self, i, req_index, block_ids):
        for end in [len(block_ids)]:
            self.staged.extend(block_ids)
            self.num_blocks.np[i, req_index] = end

    def apply_staged_writes(self):
        self.applied.extend(self.staged)
        self.staged.clear()
        self.num_blocks.copy_to_uva()
"""
        env = {"UvaBackedTensor": Counts}
        exec(self.adapt.adapt(self.adapt.BLOCK_TABLE, source), env)
        table = env["Table"]()
        table.apply_staged_writes()
        table.append(0, 0, [10, 11])
        table.apply_staged_writes()
        table.append(0, 0, [20, 21])
        table.apply_staged_writes()
        table.append(0, 0, [])
        table.apply_staged_writes()
        table.apply_staged_writes()
        self.assertEqual(table.applied, [10, 11, 20, 21])
        self.assertEqual(table.num_blocks.uploads, [2, 0])


if __name__ == "__main__":
    unittest.main()
