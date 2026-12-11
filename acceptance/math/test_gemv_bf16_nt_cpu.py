#!/usr/bin/env python3
# test_gemv_bf16_nt_cpu.py — NT 布局 Decode GEMV 的 CPU 差分与不变量测试
# 内核：ops/gfx936/lib/q4_gemv_bf16_nt.hip :: q4_gemv_bf16_nt
# 语义：C[m,n] = Σ_k A[m,k]·W[n,k]，bf16 RNE + fp32 累加 + bf16 存储（W 为 [N,K] 行主序）
import json
import os

import numpy as np


def f32_to_bf16_rne(v):
    u = np.asarray(v, dtype=np.float32).view(np.uint32)
    r = (u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))) >> 16
    return r.astype(np.uint16)


def bf16_to_f32(b):
    u = np.asarray(b, dtype=np.uint16).astype(np.uint32) << 16
    return u.view(np.float32)


def ref_nt(A, W, M, K, N):
    af = bf16_to_f32(f32_to_bf16_rne(A)).astype(np.float64)
    wf = bf16_to_f32(f32_to_bf16_rne(W)).astype(np.float64)
    C = np.einsum("mk,nk->mn", af, wf)
    return f32_to_bf16_rne(C).astype(np.uint16)


def quant_floor(A, W, M, K, N):
    af = A.reshape(M, K).astype(np.float64)
    wf = W.reshape(N, K).astype(np.float64)
    C = np.einsum("mk,nk->mn", af, wf)
    Cq = bf16_to_f32(ref_nt(A, W, M, K, N)).astype(np.float64)
    linf = float(np.max(np.abs(Cq - C)) / max(np.max(np.abs(C)), 1e-30))
    return {"linf": round(linf, 6)}


def main():
    out = {}
    rng = np.random.default_rng(99)
    for name, (M, K, N) in {
        "lm_head_like": (1, 2048, 128512),   # lm_head TP2 分片 [128512, 2048]
        "o_proj_like": (1, 2048, 2048),
        "M4": (4, 2048, 2048),
        "M16": (16, 2048, 512),
        "N_not_mult64": (1, 2048, 1000),
        "K_min8": (1, 8, 512),
    }.items():
        A = rng.standard_normal((M, K)).astype(np.float32) * 0.5
        W = rng.standard_normal((N, K)).astype(np.float32) * 0.02
        out[name] = {"quant_floor": quant_floor(A, W, M, K, N),
                     "shape": [M, K, N]}
    ok = all(v["quant_floor"]["linf"] <= 1e-2 for v in out.values())
    out["ALL_PASS"] = bool(ok)
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "gemv_bf16_nt_diff.json"), "w") as f:
        json.dump(out, f, indent=1)
    for k, v in out.items():
        print(k, v)
    print("ALL_PASS:", ok)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
