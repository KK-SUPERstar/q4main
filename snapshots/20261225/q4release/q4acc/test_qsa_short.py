import importlib.util
import os
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ShortPolicyTest(unittest.TestCase):
    def setUp(self):
        self.sched = load("sched_under_test", "single100_schedule.py")

    def test_requires_enable(self):
        f = self.sched.short_direct_allowed
        self.assertFalse(f(enabled=False, max_total_tokens=10, output_width=512))

    def test_budget_must_fit_width(self):
        f = self.sched.short_direct_allowed
        self.assertTrue(f(enabled=True, max_total_tokens=512, output_width=512))
        self.assertFalse(f(enabled=True, max_total_tokens=513, output_width=512))
        self.assertFalse(f(enabled=True, max_total_tokens=0, output_width=512))
        self.assertFalse(f(enabled=True, max_total_tokens="bad", output_width=512))

    def test_adapt_patch_applies_to_pinned_indexer(self):
        adapt = load("adapt_under_test", "adapt_single100.py")
        sp = os.environ.get("Q4SP")
        if not sp:
            self.skipTest("Q4SP not set")
        fn = os.path.join(sp, "vllm/models/qwen4_exp/amd/indexer_qsa.py")
        if not os.path.exists(fn):
            self.skipTest("pinned indexer absent")
        src = open(fn).read()
        out = adapt.adapt(adapt.INDEXER, src)
        self.assertIn("Q4_QSA_SHORT_MAXLEN", out)
        self.assertIn("short_direct_allowed", out)
        self.assertIn("qsa_short_indices", out)


if __name__ == "__main__":
    unittest.main()
