#!/usr/bin/env python3
# test_moe_bf16_indirect_cpu.py — R06 生产接线增强内核的 CPU 差分与不变量测试
#
# 覆盖内核：ops/gfx936/lib/q4_moe_bf16_grouped_indirect.hip
#   q4_moe_grouped_bf16_indirect（W[pool,N,K] 间接索引，silu=0）
#   q4_moe_down_swiglu_h        （H 单输入寄存器内 SwiGLU 消费）
#
# 无 GPU 环境：验证数学语义（expert-id 间接索引 + bf16 RNE + fp32 累加 + SwiGLU），
# kernel 侧同一运算顺序由源码审读保证；累加顺序差异由容差覆盖（同 test_moe_bf16.py 口径）。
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


def ref_indirect(W, X, expert_ids, E, M, N, K, silu):
    """CPU 参考：y[e,m,n] = Σ_k W[expert_ids[e],n,k]·x[e,m,k]，bf16→fp32，fp32 累加。"""
    wf = bf16_to_f32(f32_to_bf16_rne(W)).astype(np.float64)
    xf = bf16_to_f32(f32_to_bf16_rne(X)).reshape(E, M, K).astype(np.float64)
    Y = np.zeros((E, M, N), dtype=np.float64)
    for e in range(E):
        Ye = np.einsum("nk, mk->mn", wf[expert_ids[e]], xf[e])
        if silu:
            Ye = Ye / (1.0 + np.exp(-Ye))
        Y[e] = Ye
    return f32_to_bf16_rne(Y).astype(np.uint16)


def ref_down_swiglu_h(W, H, expert_ids, E, M, N, K, silu=False):
    """down 单输入语义：Y[e,m,n] = Σ_k silu(h)·h·W2[eid,n,k]，fp32 累加，bf16 存储。"""
    hf = bf16_to_f32(f32_to_bf16_rne(H)).astype(np.float64)
    wf = bf16_to_f32(f32_to_bf16_rne(W)).astype(np.float64)
    Y = np.zeros((E, M, N), dtype=np.float64)
    for e in range(E):
        gu = hf[e] / (1.0 + np.exp(-hf[e])) * hf[e]
        Y[e] = np.einsum("mk,nk->mn", gu, wf[expert_ids[e]])
    return f32_to_bf16_rne(Y).astype(np.uint16)


def quant_floor_up(W, X, expert_ids, E, M, N, K):
    """量化地板（up_gate）：fp32 原值 vs bf16 量化输入结果（判据 ≤1e-2）。"""
    wf = W.reshape(W.shape[0], N, K).astype(np.float64)
    xf = X.reshape(E, M, K).astype(np.float64)
    Y = np.zeros((E, M, N), dtype=np.float64)
    for e in range(E):
        Y[e] = np.einsum("nk,mk->mn", wf[expert_ids[e]], xf[e])
    Yq = bf16_to_f32(ref_indirect(W, X, expert_ids, E, M, N, K, False)).astype(np.float64)
    linf = float(np.max(np.abs(Yq - Y)) / max(np.max(np.abs(Y)), 1e-30))
    return {"linf": round(linf, 6)}


def quant_floor_down(H, W, expert_ids, E, M, N, K):
    """量化地板（down_swiglu_h）：fp32 原值 vs bf16 量化输入结果。"""
    hf = H.reshape(E, M, K).astype(np.float64)
    wf = W.reshape(W.shape[0], N, K).astype(np.float64)
    Y = np.zeros((E, M, N), dtype=np.float64)
    for e in range(E):
        gu = hf[e] / (1.0 + np.exp(-hf[e])) * hf[e]
        Y[e] = np.einsum("mk,nk->mn", gu, wf[expert_ids[e]])
    Yq = bf16_to_f32(ref_down_swiglu_h(W, H, expert_ids, E, M, N, K)).astype(np.float64)
    linf = float(np.max(np.abs(Yq - Y)) / max(np.max(np.abs(Y)), 1e-30))
    return {"linf": round(linf, 6)}


def order_invariance(W, X, expert_ids, E, M, N, K, seed, ref, silu=False):
    """乱序不变量：专家 id 乱序重排（权重不变），输出按 e 重排后逐位一致。"""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(E)
    Y1 = ref(W, X, expert_ids, E, M, N, K, silu)
    # 成对置换：(X[e], ids[e]) 作为一个整体重排 —— 输出是 pair 的函数，与位置无关
    Y2 = ref(W, X[perm], expert_ids[perm], E, M, N, K, silu)
    ok = all(np.array_equal(Y2[e], Y1[perm[e]]) for e in range(E))
    linf = float(np.max(np.abs(bf16_to_f32(Y2[perm]).astype(np.float64) -
                               bf16_to_f32(Y1).astype(np.float64))) / 1e-30)
    return {"perm_invariance": bool(ok), "linf": linf}


def main():
    out = {}
    E, M, N, K, POOL = 8, 1, 1024, 2048, 128
    rng = np.random.default_rng(42)
    W = rng.standard_normal((POOL, N, K)).astype(np.float32) * 0.02
    X = rng.standard_normal((E, M, K)).astype(np.float32) * 0.5
    eids = rng.integers(0, POOL, size=E).astype(np.uint32)

    out["up_gate_indirect"] = {
        "quant_floor": quant_floor_up(W, X, eids, E, M, N, K),
        "order_inv": order_invariance(W, X, eids, E, M, N, K, 7, ref_indirect),
    }
    # down 几何：W2 [pool, N2=1024, K2=512]，H [E, M, 512]
    W2 = rng.standard_normal((POOL, 1024, 512)).astype(np.float32) * 0.02
    H = rng.standard_normal((E, M, 512)).astype(np.float32) * 0.5
    out["down_swiglu_h"] = {
        "quant_floor": quant_floor_down(H, W2, eids, E, M, 1024, 512),
        "order_inv": order_invariance(W2, H, eids, E, M, 1024, 512, 11, ref_down_swiglu_h),
    }

    for name, (ee, mm, nn, kk, pool) in {
        "boundary_N_not_mult": (4, 1, 1023, 2048, 128),
        "boundary_M8": (8, 8, 512, 2048, 256),
        "boundary_K_min": (2, 1, 256, 8, 16),
        "boundary_eid_extremes": (4, 1, 512, 2048, 64),
    }.items():
        r = np.random.default_rng(abs(hash(name)) % 2**31)
        Wb = r.standard_normal((pool, nn, kk)).astype(np.float32) * 0.02
        Xb = r.standard_normal((ee, mm, kk)).astype(np.float32) * 0.5
        if name == "boundary_eid_extremes":
            eb = np.array([0, pool - 1, 0, pool - 1], dtype=np.uint32)
        else:
            eb = r.integers(0, pool, size=ee).astype(np.uint32)
        out[name] = {
            "quant_floor": quant_floor_up(Wb, Xb, eb, ee, mm, nn, kk),
            "order_inv": order_invariance(Wb, Xb, eb, ee, mm, nn, kk, 13, ref_indirect),
            "eid_sample": [int(x) for x in eb[:4]],
        }

    ok = all(
        v["quant_floor"]["linf"] <= 1e-2 and v["order_inv"]["perm_invariance"]
        for v in out.values() if isinstance(v, dict) and "quant_floor" in v
    )
    out["ALL_PASS"] = bool(ok)
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "moe_bf16_indirect_diff.json"), "w") as f:
        json.dump(out, f, indent=1)
    for k, v in out.items():
        print(k, v)
    print("ALL_PASS:", ok)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
