#!/usr/bin/env python3
# test_moe_bf16_indirect_cpu.py — R06 生产接线增强内核的 CPU 差分与不变量测试
#
# 覆盖内核：ops/gfx936/lib/q4_moe_bf16_grouped_indirect.hip
#   q4_moe_grouped_bf16_indirect（W[pool,N,K] 间接索引，silu=0）
#   q4_moe_down_swiglu_h        （H 的 gate/up 两半寄存器内 SwiGLU 消费）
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
    """CPU 参考：同一 [M,K] 输入广播给每个专家。"""
    wf = bf16_to_f32(f32_to_bf16_rne(W)).astype(np.float64)
    xf = bf16_to_f32(f32_to_bf16_rne(X)).reshape(M, K).astype(np.float64)
    Y = np.zeros((E, M, N), dtype=np.float64)
    for e in range(E):
        Ye = np.einsum("nk, mk->mn", wf[expert_ids[e]], xf)
        if silu:
            Ye = Ye / (1.0 + np.exp(-Ye))
        Y[e] = Ye
    return f32_to_bf16_rne(Y).astype(np.uint16)


def ref_down_swiglu_h(W, H, expert_ids, E, M, N, K, silu=False):
    """Y[e,m,n] = Σ_k bf16(silu(gate)·up)·W2[eid,n,k]。"""
    hf = bf16_to_f32(f32_to_bf16_rne(H)).astype(np.float64)
    wf = bf16_to_f32(f32_to_bf16_rne(W)).astype(np.float64)
    Y = np.zeros((E, M, N), dtype=np.float64)
    for e in range(E):
        gate, up = hf[e, :, :K], hf[e, :, K:]
        gu = bf16_to_f32(f32_to_bf16_rne(gate / (1.0 + np.exp(-gate)) * up))
        Y[e] = np.einsum("mk,nk->mn", gu, wf[expert_ids[e]])
    return f32_to_bf16_rne(Y).astype(np.uint16)


def quant_floor_up(W, X, expert_ids, E, M, N, K):
    """量化地板（up_gate）：fp32 原值 vs bf16 量化输入结果（判据 ≤1e-2）。"""
    wf = W.reshape(W.shape[0], N, K).astype(np.float64)
    xf = X.reshape(M, K).astype(np.float64)
    Y = np.zeros((E, M, N), dtype=np.float64)
    for e in range(E):
        Y[e] = np.einsum("nk,mk->mn", wf[expert_ids[e]], xf)
    Yq = bf16_to_f32(ref_indirect(W, X, expert_ids, E, M, N, K, False)).astype(np.float64)
    linf = float(np.max(np.abs(Yq - Y)) / max(np.max(np.abs(Y)), 1e-30))
    return {"linf": round(linf, 6)}


def quant_floor_down(H, W, expert_ids, E, M, N, K):
    """量化地板：未量化输入 vs BF16 gate/up 与中间乘积。"""
    hf = H.reshape(E, M, 2 * K).astype(np.float64)
    wf = W.reshape(W.shape[0], N, K).astype(np.float64)
    Y = np.zeros((E, M, N), dtype=np.float64)
    for e in range(E):
        gate, up = hf[e, :, :K], hf[e, :, K:]
        gu = gate / (1.0 + np.exp(-gate)) * up
        Y[e] = np.einsum("mk,nk->mn", gu, wf[expert_ids[e]])
    Yq = bf16_to_f32(ref_down_swiglu_h(W, H, expert_ids, E, M, N, K)).astype(np.float64)
    linf = float(np.max(np.abs(Yq - Y)) / max(np.max(np.abs(Y)), 1e-30))
    return {"linf": round(linf, 6)}


def order_invariance(W, X, expert_ids, E, M, N, K, seed, ref, silu=False):
    """乱序不变量：专家 id 乱序重排（权重不变），输出按 e 重排后逐位一致。"""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(E)
    Y1 = ref(W, X, expert_ids, E, M, N, K, silu)
    # Up broadcasts X; down has one distinct gate/up row per expert.
    permuted_x = X if ref is ref_indirect else X[perm]
    Y2 = ref(W, permuted_x, expert_ids[perm], E, M, N, K, silu)
    ok = all(np.array_equal(Y2[e], Y1[perm[e]]) for e in range(E))
    inverse = np.argsort(perm)
    lhs = bf16_to_f32(Y2[inverse]).astype(np.float64)
    rhs = bf16_to_f32(Y1).astype(np.float64)
    linf = float(np.max(np.abs(lhs - rhs)) / max(np.max(np.abs(rhs)), 1e-30))
    return {"perm_invariance": bool(ok), "linf": linf}


def main():
    out = {}
    # Keep CPU reference cases small; real TP2 shapes are checked separately
    # by the wrapper and require a GPU differential test before activation.
    E, M, N, K, POOL = 8, 1, 64, 128, 16
    rng = np.random.default_rng(42)
    W = rng.standard_normal((POOL, N, K)).astype(np.float32) * 0.02
    X = rng.standard_normal((M, K)).astype(np.float32) * 0.5
    eids = rng.integers(0, POOL, size=E).astype(np.uint32)

    out["up_gate_indirect"] = {
        "quant_floor": quant_floor_up(W, X, eids, E, M, N, K),
        "order_inv": order_invariance(W, X, eids, E, M, N, K, 7, ref_indirect),
    }
    # down 几何：W2 [pool, N2=64, K2=32]，H [E, M, 2*K2]
    W2 = rng.standard_normal((POOL, 64, 32)).astype(np.float32) * 0.02
    H = rng.standard_normal((E, M, 64)).astype(np.float32) * 0.5
    out["down_swiglu_h"] = {
        "quant_floor": quant_floor_down(H, W2, eids, E, M, 64, 32),
        "order_inv": order_invariance(W2, H, eids, E, M, 64, 32, 11, ref_down_swiglu_h),
    }
    # A separate gate/up counterexample: the former silu(h)*h formula is half
    # the correct result when gate=1 and up=2.
    one_w = np.ones((1, 1, 8), dtype=np.float32)
    distinct_h = np.concatenate((np.ones((1, 1, 8), dtype=np.float32),
                                 np.full((1, 1, 8), 2, dtype=np.float32)), axis=-1)
    corrected = bf16_to_f32(ref_down_swiglu_h(
        one_w, distinct_h, np.array([0], dtype=np.uint32), 1, 1, 1, 8
    ))[0, 0, 0]
    old_formula = 8 / (1 + np.exp(-1))
    out["distinct_gate_up"] = {
        "corrected": float(corrected),
        "old_formula": float(old_formula),
        "separated": bool(abs(corrected - old_formula) > 1),
    }

    for case_idx, (name, (ee, mm, nn, kk, pool)) in enumerate({
        "boundary_N_not_mult": (4, 1, 63, 128, 16),
        "boundary_M8": (8, 8, 64, 128, 16),
        "boundary_K_min": (2, 1, 16, 8, 16),
        "boundary_eid_extremes": (4, 1, 64, 128, 16),
    }.items()):
        r = np.random.default_rng(1000 + case_idx)
        Wb = r.standard_normal((pool, nn, kk)).astype(np.float32) * 0.02
        Xb = r.standard_normal((mm, kk)).astype(np.float32) * 0.5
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
    out["ALL_PASS"] = bool(ok and out["distinct_gate_up"]["separated"])
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "moe_bf16_indirect_diff.json"), "w") as f:
        json.dump(out, f, indent=1)
    for k, v in out.items():
        print(k, v)
    print("ALL_PASS:", ok)
    raise SystemExit(0 if out["ALL_PASS"] else 1)


if __name__ == "__main__":
    main()
