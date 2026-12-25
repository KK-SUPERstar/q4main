import os
import importlib.util
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "mtp_depth_policy", os.path.join(HERE, "mtp_depth_policy.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class PolicyTest(unittest.TestCase):
    def test_stable_until_full_window(self):
        p = m.AcceptanceDepthPolicy(k_max=2)
        for _ in range(10):
            self.assertEqual(p.observe(0), 2)

    def test_sustained_rejection_steps_down(self):
        p = m.AcceptanceDepthPolicy(k_max=2, cooldown=0)
        k = 2
        for _ in range(40):
            k = p.observe(0)
        self.assertEqual(k, 1)

    def test_high_acceptance_steps_up_with_cooldown(self):
        p = m.AcceptanceDepthPolicy(k_max=2, k_min=1, cooldown=0, start_k=1)
        k = 1
        for _ in range(40):
            k = p.observe(2)
        self.assertEqual(k, 2)

    def test_never_exceeds_proposed_or_bounds(self):
        p = m.AcceptanceDepthPolicy(k_max=3, k_min=0, cooldown=0)
        for _ in range(5):
            a = p.observe(99, proposed_k=2)
        self.assertLessEqual(a, 3)
        self.assertGreaterEqual(a, 0)

    def test_schedule_matches_validator(self):
        import json
        import single100_schedule as sch
        p = m.AcceptanceDepthPolicy(k_max=2, start_k=1)
        out = p.schedule_json(1)
        self.assertEqual(json.loads(out), [[1, 1, 1]])
        self.assertEqual(sch.schedule(2, out), out)

    def test_offline_choice(self):
        self.assertEqual(m.choose_offline_k([2] * 64, k_max=2), 2)


if __name__ == "__main__":
    unittest.main()
