#!/usr/bin/env python
"""R08 HC rework one-shot verification (run on the GPU node, project env).

Proves the two root causes are fixed:
  A) down is now bitwise-identical to the production reference (F.linear + hc_silu)
     at M=1 AND M=2  -> no accumulation-order flip -> full-model token identity.
  B) down graph latency is back to BLAS scale (target <= 20 us), not ~1071 us.

Usage:
  python tools/verify_hc_rework.py --lib /path/to/libq4hc_gemv.so
Env:
  Q4_HC_HIP_CANDIDATE=1 is set by this script; the hc_mix dispatcher switch is
  forced on so the candidate path is exercised.
Exit code 0 only if A passes for both M and B meets the gate.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("Q4_HC_HIP_CANDIDATE", "1")

import torch
from torch.nn import functional as F


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True, help="candidate libq4hc_gemv.so (ABI-2)")
    ap.add_argument("--gate-us", type=float, default=20.0)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--replays", type=int, default=30)
    args = ap.parse_args()

    os.environ["Q4_HC_GEMM_SO"] = os.path.abspath(args.lib)

    from vllm.models.qwen4_exp.amd.ops import hc_fused
    from vllm.models.qwen4_exp.amd.ops.hc import hc_silu

    # Force the candidate dispatcher on regardless of runtime config.
    hc_fused._enabled = lambda: True

    if not torch.cuda.is_available():
        print(json.dumps({"error": "no CUDA device; run on the GPU node"}))
        return 2

    torch.manual_seed(123)
    HC, LORA, K, N = 4, 256, 8192, 272
    dev = "cuda"
    w_down = (torch.randn(N, K, device=dev) / K**0.5).to(torch.bfloat16)
    w_up = (torch.randn(HC * 2048, LORA, device=dev) / 16).to(torch.bfloat16)

    results = {"down_bitwise": {}, "down_us": None, "chain_max_abs": {}}

    def ref_down(xn):
        d = F.linear(xn, w_down)
        out = d.clone()
        out[:, :LORA] = hc_silu(d[:, :LORA], HC)
        return out

    def ref_chain(xn):
        d = ref_down(xn)
        lora = d[:, :LORA].contiguous()
        gate = F.linear(lora, w_up)
        M = xn.shape[0]
        g = gate.to(torch.float32).view(M, HC, 2048)
        xx = xn.to(torch.float32).view(M, HC, 2048)
        bi = (torch.sigmoid(g) * xx).mean(dim=1).to(torch.bfloat16)
        return bi

    for M in (1, 2):
        xn = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        cand = hc_fused.hc_down_inject_silu(xn, w_down, HC, LORA, True)
        ref = ref_down(xn)
        if cand is None:
            results["down_bitwise"][M] = "CANDIDATE_NONE"
            continue
        exact = torch.equal(cand, ref)
        maxabs = (cand.float() - ref.float()).abs().max().item()
        results["down_bitwise"][M] = {"exact": bool(exact), "max_abs": maxabs}

        chain = hc_fused.hc_decode_fused(xn, w_down, w_up, HC, LORA, True)
        if chain is not None:
            bi, _inj = chain
            results["chain_max_abs"][M] = (bi.float() - ref_chain(xn).float()).abs().max().item()

    # B) down graph latency (BLAS path), same methodology as bench_hc_candidate_gpu.py
    xn = torch.randn(1, K, device=dev, dtype=torch.bfloat16)

    def launch():
        hc_fused.hc_down_inject_silu(xn, w_down, HC, LORA, True)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(args.repeats):
            launch()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(args.replays):
        g.replay()
    e.record()
    e.synchronize()
    us = s.elapsed_time(e) * 1000 / (args.repeats * args.replays)
    results["down_us"] = round(us, 3)

    a_ok = all(
        isinstance(v, dict) and v["exact"] for v in results["down_bitwise"].values()
    ) and len(results["down_bitwise"]) == 2
    b_ok = us <= args.gate_us
    results["PASS"] = bool(a_ok and b_ok)
    results["gate_us"] = args.gate_us
    print(json.dumps(results, indent=2))
    return 0 if results["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())