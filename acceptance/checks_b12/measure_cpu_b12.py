"""CPU-side measured numbers for the B12/B13/PLE audit report.

Runs the reference implementations on fixed-seed inputs and records:
  * MTP acceptance rate (position-level) and fully-accepted fraction
  * Engram gather BF16 round-trip max abs / rel error
  * PLE gate / conv BF16-path max rel error vs fp64 exact

This is CPU evidence only; device benchmarking stays in bench_shapes.json.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from acceptance.checks_b12 import reference_b12 as R

CFG = R.CFG


def measure_mtp() -> dict:
    rng = np.random.default_rng(41)
    B, L, V = 8, 5, CFG.vocab
    counts = rng.integers(1, L + 1, size=B)
    cu = np.cumsum(counts)
    n = int(cu[-1])
    draft = rng.integers(0, V, size=n)
    targ = draft.copy()
    flip = rng.random(n) < 0.5
    targ[flip] = rng.integers(0, V, size=int(flip.sum()))
    bonus = rng.integers(0, V, size=B)
    stats = R.acceptance_stats(draft, cu, targ, np.ones(B, bool))
    out = R.verify_greedy_naive(draft, cu, targ, bonus, np.ones(B, bool), L)
    out_v = R.verify_greedy_vec(draft, cu, targ, bonus, np.ones(B, bool), L)
    stats["verify_exact_match"] = bool(np.array_equal(out, out_v))
    # hand-computed anchor: 2/3 + 3/3
    hand = R.acceptance_stats(np.array([1, 2, 9, 5, 6, 7]),
                              np.array([3, 6]), np.array([1, 2, 3, 5, 6, 7]))
    stats["hand_anchor"] = hand
    return stats


def measure_engram() -> dict:
    rng = np.random.default_rng(31)
    rows, D = 512, CFG.ngram_head_dim
    exact = rng.standard_normal((rows, D)).astype(np.float64)
    table = R.bf16_round(exact.astype(np.float32))
    ids = rng.integers(0, rows, size=64)
    got = R.gather_vec(table, ids).astype(np.float64)
    want = exact[ids]
    return {"max_abs": R.max_abs(got, want), "max_rel": R.max_rel(got, want),
            "rows": rows, "dim": D}


def measure_ple() -> dict:
    rng = np.random.default_rng(89)
    T, C, head = 4, 16, 4
    key = rng.standard_normal((T, C)); value = rng.standard_normal((T, head))
    hidden = rng.standard_normal((T, C))
    nk = rng.standard_normal(C) * 0.01; nq = rng.standard_normal(C) * 0.01
    ncw = rng.standard_normal(C) * 0.01
    eg, en = R.ple_gate_vec(key.astype(np.float64), value.astype(np.float64),
                            hidden.astype(np.float64), nk.astype(np.float64),
                            nq.astype(np.float64), ncw.astype(np.float64), 1e-6, head)
    gg, gn = R.ple_gate_vec(R.bf16_round(key), R.bf16_round(value),
                            R.bf16_round(hidden), R.bf16_round(nk),
                            R.bf16_round(nq), R.bf16_round(ncw), 1e-6, head)
    T3, C3, K, Dd = 8, 8, CFG.ple_conv_kernel, CFG.conv_dilation
    x = rng.standard_normal((T3, C3)); res = rng.standard_normal((T3, C3))
    w = rng.standard_normal((C3, K))
    ec, _ = R.ple_conv_prefill_vec(x.astype(np.float64), res.astype(np.float64),
                                   w.astype(np.float64), Dd)
    gc, _ = R.ple_conv_prefill_vec(R.bf16_round(x), R.bf16_round(res),
                                   R.bf16_round(w), Dd)
    return {
        "gate_gated_max_rel": R.max_rel(gg, eg),
        "gate_normed_max_rel": R.max_rel(gn, en),
        "conv_max_rel": R.max_rel(gc, ec),
        "bf16_eps": R.BF16_EPS,
    }


def main():
    manifest = {
        "config": {"vocab": CFG.vocab, "hidden": CFG.hidden, "heads": CFG.ngram_heads,
                   "head_dim": CFG.ngram_head_dim, "ple_channels": CFG.ple_channels},
        "mtp": measure_mtp(),
        "engram": measure_engram(),
        "ple": measure_ple(),
    }
    out = Path(os.environ.get("Q4REPO", "/public/home/ac9nhstknb/q4main"))
    out = out / "acceptance" / "checks_b12" / "measure_cpu_b12.json"
    out.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
