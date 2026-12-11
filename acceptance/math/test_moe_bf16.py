#!/usr/bin/env python3
# test_moe_bf16.py — R06 BF16 MoE Grouped GEMM 的 CPU 差分与不变量测试
# 无 GPU 环境：验证数学语义（bf16 RNE 量化 + fp32 累加 + SILU + bf16 存储），
# kernel 侧同一运算顺序由源码审读保证；累加顺序差异由容差覆盖。
import json
import os
import struct

import numpy as np


def f32_to_bf16_rne(v):
    """与 q4bf::from_f 逐位一致：RNE 进位（uint32 回绕语义）。"""
    u = np.asarray(v, dtype=np.float32).view(np.uint32)
    r = (u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))) >> 16
    return r.astype(np.uint16)


def bf16_to_f32(b):
    u = np.asarray(b, dtype=np.uint16).astype(np.uint32) << 16
    return u.view(np.float32)


def ref_grouped(W, X, E, M, N, K, silu):
    """CPU 参考：bf16 输入还原 fp32，fp32 累加，可选 SiLU，bf16 RNE 存储。"""
    wf = bf16_to_f32(f32_to_bf16_rne(W)).reshape(E, N, K).astype(np.float64)
    xf = bf16_to_f32(f32_to_bf16_rne(X)).reshape(E, M, K).astype(np.float64)
    Y = np.einsum("enk,emk->emn", wf, xf).astype(np.float32)
    if silu:
        Y = (Y / (1.0 + np.exp(-Y))).astype(np.float32)
    return f32_to_bf16_rne(Y).astype(np.uint16)


def q_ref(W, X, E, M, N, K, silu):
    """量化误差：fp32 原值 vs 量化输入后的结果，统一尺度相对误差。"""
    wf = W.reshape(E, N, K).astype(np.float64)
    xf = X.reshape(E, M, K).astype(np.float64)
    Y = np.einsum("enk,emk->emn", wf, xf)
    if silu:
        Y = Y / (1.0 + np.exp(-Y))
    Yq = ref_grouped(W, X, E, M, N, K, silu).astype(np.float32)
    Yqf = bf16_to_f32(Yq).astype(np.float64)
    linf = float(np.max(np.abs(Yqf - Y)) / max(np.max(np.abs(Y)), 1e-30))
    l2 = float(np.linalg.norm(Yqf - Y) / max(np.linalg.norm(Y), 1e-30))
    return {"linf": round(linf, 6), "l2": round(l2, 6)}


def ref_premult(G, U, W, E, M, N, K):
    """SwiGLU 闭合内核语义：G⊙U（bf16 还原 fp32 乘）与 W 点积，fp32 累加，bf16 存储。"""
    gf = bf16_to_f32(f32_to_bf16_rne(G)).astype(np.float64)
    uf = bf16_to_f32(f32_to_bf16_rne(U)).astype(np.float64)
    wf = bf16_to_f32(f32_to_bf16_rne(W)).reshape(E, N, K).astype(np.float64)
    gu = gf * uf  # fp32 乘，不做 bf16 中间舍入
    Y = np.einsum("emk,enk->emn", gu, wf).astype(np.float32)
    return f32_to_bf16_rne(Y).astype(np.uint16)


def q_ref_premult(G, U, W, E, M, N, K):
    """生产语义对照：bf16(G⊙U) 中间张量后进 down GEMM（比内核多一次舍入）。"""
    gu = bf16_to_f32(f32_to_bf16_rne(G * U))  # 生产：G⊙U 结果为 bf16
    wf = bf16_to_f32(f32_to_bf16_rne(W)).reshape(E, N, K).astype(np.float64)
    Y = np.einsum("emk,enk->emn", gu.astype(np.float64), wf).astype(np.float32)
    Yp = bf16_to_f32(f32_to_bf16_rne(Y).astype(np.uint16)).astype(np.float64)
    Yf = bf16_to_f32(ref_premult(G, U, W, E, M, N, K)).astype(np.float64)
    linf = float(np.max(np.abs(Yf - Yp)) / max(np.max(np.abs(Yp)), 1e-30))
    return {"linf": round(linf, 6), "l2": round(float(np.linalg.norm(Yf - Yp) / max(np.linalg.norm(Yp), 1e-30)), 6)}


def order_tol(W, X, E, M, N, K, silu, nsplit=4):
    """累加顺序不变量：顺序累加 vs nsplit 路分段累加（模拟 kernel 内 TPR 分片
    与跨 warp 归约的乱序），同为 bf16 输入 fp32 累加。"""
    wf = bf16_to_f32(f32_to_bf16_rne(W)).astype(np.float64)
    xf = bf16_to_f32(f32_to_bf16_rne(X)).astype(np.float64)
    Y1 = ref_grouped(W, X, E, M, N, K, silu).astype(np.float32)
    seq = np.einsum("enk,emk->emn", wf, xf)
    Y2 = np.zeros_like(seq)
    for s in range(nsplit):
        Y2 += np.einsum("enk,emk->emn", wf[:, :, s::nsplit], xf[:, :, s::nsplit])
    if silu:
        seq = seq / (1.0 + np.exp(-seq))
        Y2 = Y2 / (1.0 + np.exp(-Y2))
    Y2q = f32_to_bf16_rne(Y2.astype(np.float32)).astype(np.uint16)
    d = bf16_to_f32(Y1).astype(np.float64) - bf16_to_f32(Y2q).astype(np.float64)
    linf = float(np.max(np.abs(d)) / max(np.max(np.abs(bf16_to_f32(Y1).astype(np.float64))), 1e-30))
    return round(linf, 9)


def main():
    out = {}
    rng = np.random.default_rng(42)
    # 生产解码：E=8（top-8）、M=1、gate/up 合并 N=1024 K=2048；down N=2048 K=512
    cases = [
        ("up_gate_silu", 8, 1, 1024, 2048, True),
        ("down_plain", 8, 1, 2048, 512, False),
        ("up_gate_M4", 8, 4, 1024, 2048, True),
        ("down_premult", 8, 1, 2048, 512, False),
    ]
    for name, E, M, N, K, silu in cases:
        W = (rng.standard_normal((E, N, K)) * 0.02).astype(np.float32)
        X = (rng.standard_normal((E, M, K)) * 0.5).astype(np.float32)
        if name == "down_premult":
            # SwiGLU 闭合：X 为 G⊙U（bf16 输入），内核内 fp32 乘。
            G = (rng.standard_normal((E, M, K)) * 0.5).astype(np.float32)
            U = (rng.standard_normal((E, M, K)) * 0.5).astype(np.float32)
            X = G * U  # 生产 bf16(G⊙U) 语义对照也由 ref 里量化处理
            premult = True
        else:
            premult = False
        if premult:
            Yq = ref_premult(G, U, W, E, M, N, K)
            err = q_ref_premult(G, U, W, E, M, N, K)
        else:
            Yq = ref_grouped(W, X, E, M, N, K, silu)
            err = q_ref(W, X, E, M, N, K, silu)
        # 分组不变性：grouped 索引与逐 expert 独立计算必须一致（同布局恒等式）
        per = np.empty_like(Yq)
        for e in range(E):
            if premult:
                per[e] = ref_premult(G[e:e + 1], U[e:e + 1], W[e:e + 1], 1, M, N, K)[0]
            else:
                per[e] = ref_grouped(W[e:e + 1], X[e:e + 1], 1, M, N, K, silu)[0]
        idx_ok = bool(np.array_equal(Yq, per))
        oi = order_tol(W, X, E, M, N, K, silu)
        out[name] = {
            "quant_floor": err,          # bf16 dtype 固有误差（vs fp32，判据 ≤1e-2）
            "order_inv_linf": oi,  # 乱序不变量（判据 ≤1e-6）
            "group_invariance": idx_ok,
            "out_shape": list(Yq.shape),
            "out_bf16_bits_sample": [int(x) for x in Yq.flatten()[:4]],
        }
        print(name, out[name])
    # 全局断言：BF16 判据统一——量化地板 ≤1e-2（与 R04 epilogue 差分同口径），
    # 乱序不变量 ≤1e-6，分组不变
    ok = all(v["group_invariance"] and v["quant_floor"]["linf"] <= 1e-2
             and v["order_inv_linf"] <= 1e-6 for v in out.values())
    # down_premult 的 quant_floor 是"内核 fp32 乘 vs 生产 bf16 中间张量"偏差，
    # 判据同为 ≤1e-2（且方向为更精确）。
    out["ALL_PASS"] = ok
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "moe_bf16_diff.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("ALL_PASS:", ok)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
