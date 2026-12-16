#!/usr/bin/env python
"""R09 ① reduce-fusion parity + bandwidth gate (run on the GPU node).

The fused kernel must be BITWISE identical to the original two-kernel split-K
path (same phase-1 arithmetic + same fixed-order z reduction). This script
proves it across M=1..16 and the real layer shapes, then measures fused bandwidth.

Usage (GPU node, project env):
  python tools/verify_splitk_fused_parity.py --lib <libq4gemv_nt_splitk_fused.so>
The fused .so exports BOTH q4_gemv_bf16_nt_splitk (original) and
q4_gemv_bf16_nt_splitk_fused, so one library suffices.
Exit 0 only if every (M,shape) is bitwise equal.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import sys

import torch

SHAPES = [
    (272, 8192),    # HC down (lora 256 + inject 4 + pad 12)
    (2048, 2048),   # qkv / o_proj
    (4096, 2048),   # q_proj full
    (512, 2048),    # shared expert / mlp
    (256, 2048),    # kv / small proj
    (2048, 512),    # moe intermediate
]


def bind(lib):
    lib.q4_gemv_splitk_plan.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    lib.q4_gemv_splitk_plan.restype = ctypes.c_int
    sig = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
           ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.q4_gemv_bf16_nt_splitk.argtypes = sig
    lib.q4_gemv_bf16_nt_splitk.restype = ctypes.c_int
    lib.q4_gemv_bf16_nt_splitk_fused.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.q4_gemv_bf16_nt_splitk_fused.restype = ctypes.c_int


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--replays", type=int, default=50)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print(json.dumps({"error": "no CUDA device; run on GPU node"}))
        return 2
    lib = ctypes.CDLL(args.lib)
    bind(lib)
    dev = "cuda"
    stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    torch.manual_seed(7)
    results = {"bitwise": [], "mismatch": [], "bandwidth_gbs": {}}
    all_ok = True

    for (N, K) in SHAPES:
        split = ctypes.c_int(); kper = ctypes.c_int()
        lib.q4_gemv_splitk_plan(K, N, ctypes.byref(split), ctypes.byref(kper))
        S = split.value
        W = (torch.randn(N, K, device=dev) / K**0.5).to(torch.bfloat16)
        for M in (1, 2, 4, 8, 16):
            A = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
            scratch = torch.empty(S * 16 * N, dtype=torch.float32, device=dev)
            counter = torch.zeros(1, dtype=torch.int32, device=dev)
            C_orig = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
            C_fused = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
            rc0 = lib.q4_gemv_bf16_nt_splitk(
                A.data_ptr(), W.data_ptr(), C_orig.data_ptr(),
                scratch.data_ptr(), M, K, N, stream)
            rc1 = lib.q4_gemv_bf16_nt_splitk_fused(
                A.data_ptr(), W.data_ptr(), C_fused.data_ptr(),
                scratch.data_ptr(), counter.data_ptr(), M, K, N, stream)
            torch.cuda.synchronize()
            ok = (rc0 == 0 and rc1 == 0 and torch.equal(C_orig, C_fused))
            tag = f"N{N}_K{K}_M{M}_S{S}"
            results["bitwise"].append({"case": tag, "equal": bool(ok),
                                       "rc_orig": rc0, "rc_fused": rc1})
            if not ok:
                all_ok = False
                d = (C_orig.float() - C_fused.float()).abs()
                results["mismatch"].append({"case": tag, "max_abs": d.max().item(),
                                            "num_diff": int((d > 0).sum())})
            # bandwidth of fused (bytes = W + A + C read/written)
            if M == 1:
                for _ in range(3):
                    lib.q4_gemv_bf16_nt_splitk_fused(
                        A.data_ptr(), W.data_ptr(), C_fused.data_ptr(),
                        scratch.data_ptr(), counter.data_ptr(), M, K, N, stream)
                torch.cuda.synchronize()
                s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
                s.record()
                for _ in range(args.replays):
                    lib.q4_gemv_bf16_nt_splitk_fused(
                        A.data_ptr(), W.data_ptr(), C_fused.data_ptr(),
                        scratch.data_ptr(), counter.data_ptr(), M, K, N, stream)
                e.record(); e.synchronize()
                us = s.elapsed_time(e) * 1000 / args.replays
                bytes_ = (N * K + M * K + M * N) * 2
                results["bandwidth_gbs"][f"N{N}_K{K}"] = round(bytes_ / (us * 1e-6) / 1e9, 1)

    results["PASS"] = bool(all_ok)
    print(json.dumps(results, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())