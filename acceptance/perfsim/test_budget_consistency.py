"""Guards for the three numbers that were wrong in the first pass.

Each of these was a real defect that would have pushed the next research round
in the wrong direction, so they are pinned as assertions rather than prose:

1. TP2 aggregate throughput must not exist. Two cards run one model for one
   request; they do not each produce a token stream.
2. The per-launch allowance at 10 ms/token follows from the *remaining* budget
   after everything that is not launch, not from the whole 10 ms.
3. The assumed launch cost must stay labelled as an assumption - 6.090 ms is
   exactly 1218 x 5 us and is therefore an arithmetic consequence, not a
   measurement.
"""
from __future__ import annotations

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
N_LAUNCH = 1218


def _budget():
    with open(os.path.join(HERE, "latency_budget.json")) as f:
        return json.load(f)


def test_no_tp2_aggregate_throughput():
    d = _budget()
    for tier, t in d.items():
        assert "aggregate_tok_s_tp2" not in t, f"{tier} still multiplies by two"
        assert t.get("aggregate_tok_s_note"), f"{tier} lacks the explanation"


def test_docs_do_not_quote_a_doubled_number():
    for name in ("predictions.md", "latency_budget.md"):
        text = open(os.path.join(HERE, name)).read()
        for bad in ("176.16", "255.49", "115.08"):
            assert bad not in text, f"{name} still contains {bad} tok/s"


def test_launch_budget_is_the_remainder_not_the_whole_step():
    d = _budget()
    t = d["typical"]
    assert abs(t["non_launch_ms"] + t["launch_ms_assumed"]
               - t["total_ms_per_token"]) < 0.01
    # 10 ms minus the 5.264 ms of non-launch work, over 1218 launches
    assert abs(t["launch_budget_us_at_10ms"] - 3.889) < 0.002, t["launch_budget_us_at_10ms"]
    # and it is emphatically not 10 ms / 1218
    assert abs(t["launch_budget_us_at_10ms"] - 10000 / N_LAUNCH) > 4.0


def test_graph_sensitivity_is_165_not_190_to_225():
    d = _budget()
    t = d["typical"]
    assert abs(t["hip_graph_0p8ms_tok_s"] - 164.9) < 0.2, t["hip_graph_0p8ms_tok_s"]


def test_launch_cost_is_labelled_an_assumption():
    text = open(os.path.join(HERE, "latency_budget.md")).read()
    row = [l for l in text.splitlines() if l.startswith("| 9 |")]
    assert row, "launch row missing"
    assert "解析假设" in row[0] or "未实测" in row[0], row[0][:120]


def test_single_user_numbers_are_intact():
    d = _budget()
    assert abs(d["conservative"]["single_user_tok_s"] - 57.54) < 0.02
    assert abs(d["typical"]["single_user_tok_s"] - 88.08) < 0.02
    assert abs(d["ideal"]["single_user_tok_s"] - 127.75) < 0.02


def main():
    cases = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    fails = 0
    for fn in cases:
        try:
            fn()
            print(f"  PASS {fn.__name__}")
        except AssertionError as e:
            fails += 1
            print(f"  FAIL {fn.__name__}: {e}")
    print(f"== {len(cases) - fails}/{len(cases)} passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
