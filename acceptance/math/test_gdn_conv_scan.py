#!/usr/bin/env python3
"""test_gdn_conv_scan.py — GDN conv1d+scan 融合内核 vs 生产 Triton 语义的 CPU 对照。

生产参考严格按 vllm/third_party/flash_linear_attention/ops/fused_recurrent.py::
fused_recurrent_gated_delta_rule_packed_decode_kernel 实现：
  布局 S[hv][V][K]（行=v，列=k），mixed_qkv = [q | k | v]
  x = a+dt_bias; softplus = x<=20 ? log(1+exp(x)) : x; g = -exp(A_log)*softplus
  beta = sigmoid(b); q,k 在 K 维 L2 归一(+1e-6)，q*=scale
  h *= exp(g); v' = (v - h·k)·beta; h += v'⊗k; o = h·q

两份实现：
  ref_prod   — 直接照抄生产公式（矩阵形式）
  ref_kernel — 内核操作顺序：每线程一行 v、conv 窗口寄存器、行内两趟累加
两者在 fp64 下应逐位一致，并给出长序列稳定性与 bf16 状态对照。

注意：CPU 算法复刻，不是 GPU 实测；HIP 侧数值等价需真机。
"""
import json
import os

import numpy as np

K = 128
V = 128
W = 4
THRESH = 20.0


def silu(x):
    return x / (1.0 + np.exp(-x))


def softplus_prod(x):
    return np.where(x <= THRESH, np.log(1.0 + np.exp(x)), x)


def conv_step(state, x, w, b):
    cat = np.concatenate([state, x[:, None]], axis=1)   # [C,4]
    y = (cat * w).sum(axis=1) + b
    return silu(y), cat[:, 1:4]


def chan_slices(h, HV, Hk):
    kh = h // (HV // Hk)
    key_dim = Hk * K
    return (slice(kh * K, kh * K + K),
            slice(key_dim + kh * K, key_dim + kh * K + K),
            slice(2 * key_dim + h * V, 2 * key_dim + h * V + V))


def ref_prod(qkv, cs, cw, cb, a, b, A_log, dt_bias, S0, HV, Hk, T, scale):
    st = {h: [cs[sl].copy() for sl in chan_slices(h, HV, Hk)] for h in range(HV)}
    S = S0.copy()
    ys = np.zeros((T, HV, V))
    for t in range(T):
        row = qkv[t]
        for h in range(HV):
            cq, ck, cv = chan_slices(h, HV, Hk)
            xq, st[h][0] = conv_step(st[h][0], row[cq], cw[cq], cb[cq])
            xk, st[h][1] = conv_step(st[h][1], row[ck], cw[ck], cb[ck])
            xv, st[h][2] = conv_step(st[h][2], row[cv], cw[cv], cb[cv])
            qn = xq / np.sqrt((xq * xq).sum() + 1e-6) * scale
            kn = xk / np.sqrt((xk * xk).sum() + 1e-6)
            g = -np.exp(A_log[h]) * softplus_prod(a[t, h] + dt_bias[h])
            beta = 1.0 / (1.0 + np.exp(-b[t, h]))
            hm = S[h] * np.exp(g)
            vv = (xv - hm @ kn) * beta
            hm = hm + np.outer(vv, kn)
            ys[t, h] = hm @ qn
            S[h] = hm
    cs_out = cs.copy()
    for h in range(HV):
        cq, ck, cv = chan_slices(h, HV, Hk)
        cs_out[cq] = st[h][0]
        cs_out[ck] = st[h][1]
        cs_out[cv] = st[h][2]
    return ys, S, cs_out


def ref_kernel(qkv, cs, cw, cb, a, b, A_log, dt_bias, S0, HV, Hk, T, scale):
    """内核顺序：每线程一行 v；decay 先作用整行，再两趟累加。"""
    st = {h: [cs[sl].copy() for sl in chan_slices(h, HV, Hk)] for h in range(HV)}
    S = S0.copy()
    ys = np.zeros((T, HV, V))
    kn_all = np.zeros((HV, K))
    qn_all = np.zeros((HV, K))
    for t in range(T):
        row = qkv[t]
        for h in range(HV):
            cq, ck, cv = chan_slices(h, HV, Hk)
            xq, st[h][0] = conv_step(st[h][0], row[cq], cw[cq], cb[cq])
            xk, st[h][1] = conv_step(st[h][1], row[ck], cw[ck], cb[ck])
            xv, st[h][2] = conv_step(st[h][2], row[cv], cw[cv], cb[cv])
            qn_all[h] = xq / np.sqrt((xq * xq).sum() + 1e-6) * scale
            kn_all[h] = xk / np.sqrt((xk * xk).sum() + 1e-6)
            g = -np.exp(A_log[h]) * softplus_prod(a[t, h] + dt_bias[h])
            beta = 1.0 / (1.0 + np.exp(-b[t, h]))
            decay = np.exp(g)
            kn, qn, xv_ = kn_all[h], qn_all[h], xv
            for vrow in range(V):
                hs = S[h][vrow] * decay
                kv = 0.0
                for k in range(K):
                    kv += hs[k] * kn[k]
                dd = (xv_[vrow] - kv) * beta
                o = 0.0
                for k in range(K):
                    hs[k] = hs[k] + dd * kn[k]
                    o += hs[k] * qn[k]
                ys[t, h, vrow] = o
                S[h][vrow] = hs
    cs_out = cs.copy()
    for h in range(HV):
        cq, ck, cv = chan_slices(h, HV, Hk)
        cs_out[cq] = st[h][0]
        cs_out[ck] = st[h][1]
        cs_out[cv] = st[h][2]
    return ys, S, cs_out


def to_bf16(x):
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    r = (u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))) >> 16
    return (r.astype(np.uint32) << 16).view(np.float32)


def main():
    rng = np.random.default_rng(11)
    Hk, HV = 16, 32
    key_dim = Hk * K
    conv_dim = 2 * key_dim + HV * V
    scale = K ** -0.5
    out = {}

    for T in (1, 8, 32):
        qkv = rng.standard_normal((T, conv_dim))
        cs = rng.standard_normal((conv_dim, 3)) * 0.1
        cw = rng.standard_normal((conv_dim, W)) * 0.5
        cb = rng.standard_normal(conv_dim) * 0.1
        a = rng.standard_normal((T, HV)) * 2.0
        b = rng.standard_normal((T, HV))
        A_log = np.log(rng.uniform(0.5, 4.0, HV))
        dt_bias = rng.standard_normal(HV) * 0.1
        S0 = rng.standard_normal((HV, V, K)) * 0.01
        y1, S1, c1 = ref_prod(qkv, cs, cw, cb, a, b, A_log, dt_bias, S0, HV, Hk, T, scale)
        y2, S2, c2 = ref_kernel(qkv, cs, cw, cb, a, b, A_log, dt_bias, S0, HV, Hk, T, scale)
        e_y = float(np.max(np.abs(y1 - y2)) / (np.max(np.abs(y1)) + 1e-30))
        e_S = float(np.max(np.abs(S1 - S2)) / (np.max(np.abs(S1)) + 1e-30))
        e_c = float(np.max(np.abs(c1 - c2)))
        out[f"T{T}"] = {"y_rel": e_y, "S_rel": e_S, "conv_state_abs": e_c,
                        "finite": bool(np.isfinite(y1).all() and np.isfinite(S1).all())}
        print(f"T={T:<3} y_rel={e_y:.3e} S_rel={e_S:.3e} cs_abs={e_c:.3e}")

    for T in (256, 1024):
        qkv = rng.standard_normal((T, conv_dim)) * 0.5
        cs = np.zeros((conv_dim, 3))
        cw = rng.standard_normal((conv_dim, W)) * 0.3
        cb = np.zeros(conv_dim)
        a = np.full((T, HV), 1.0)
        b = np.zeros((T, HV))
        A_log = np.log(np.full(HV, 2.0))
        dt_bias = np.zeros(HV)
        S0 = np.zeros((HV, V, K))
        y, S, _ = ref_prod(qkv, cs, cw, cb, a, b, A_log, dt_bias, S0, HV, Hk, T, scale)
        out[f"stability_T{T}"] = {
            "S_fro": float(np.linalg.norm(S)),
            "S_max": float(np.max(np.abs(S))),
            "y_finite": bool(np.isfinite(y).all()),
            "S_finite": bool(np.isfinite(S).all()),
        }
        print(f"T={T:<5} |S|_F={np.linalg.norm(S):.4f} max|S|={np.max(np.abs(S)):.4f}")

    T = 32
    qkv = rng.standard_normal((T, conv_dim)) * 0.5
    cs = np.zeros((conv_dim, 3))
    cw = rng.standard_normal((conv_dim, W)) * 0.3
    cb = np.zeros(conv_dim)
    a = rng.standard_normal((T, HV))
    b = rng.standard_normal((T, HV))
    A_log = np.log(np.full(HV, 2.0))
    dt_bias = np.zeros(HV)
    S0 = rng.standard_normal((HV, V, K)) * 0.01
    y_f, S_f, _ = ref_prod(qkv, cs, cw, cb, a, b, A_log, dt_bias, S0, HV, Hk, T, scale)
    S = to_bf16(S0.astype(np.float32)).astype(np.float64)
    st = {h: [cs[sl].copy() for sl in chan_slices(h, HV, Hk)] for h in range(HV)}
    ys = np.zeros_like(y_f)
    for t in range(T):
        for h in range(HV):
            cq, ck, cv = chan_slices(h, HV, Hk)
            xq, st[h][0] = conv_step(st[h][0], qkv[t][cq], cw[cq], cb[cq])
            xk, st[h][1] = conv_step(st[h][1], qkv[t][ck], cw[ck], cb[ck])
            xv, st[h][2] = conv_step(st[h][2], qkv[t][cv], cw[cv], cb[cv])
            qn = xq / np.sqrt((xq * xq).sum() + 1e-6) * scale
            kn = xk / np.sqrt((xk * xk).sum() + 1e-6)
            g = -np.exp(A_log[h]) * softplus_prod(a[t, h] + dt_bias[h])
            beta = 1.0 / (1.0 + np.exp(-b[t, h]))
            hm = S[h] * np.exp(g)
            vv = (xv - hm @ kn) * beta
            hm = hm + np.outer(vv, kn)
            ys[t, h] = hm @ qn
            S[h] = to_bf16(hm.astype(np.float32)).astype(np.float64)
    out["bf16_state_T32_rel"] = round(
        float(np.linalg.norm(ys - y_f) / (np.linalg.norm(y_f) + 1e-30)), 6)
    print("bf16 状态 32 token 相对误差:", out["bf16_state_T32_rel"])

    ok = all(v["y_rel"] <= 1e-12 and v["S_rel"] <= 1e-12 and v["conv_state_abs"] <= 1e-12
             and v["finite"] for k, v in out.items() if k.startswith("T"))
    ok = ok and all(v["y_finite"] and v["S_finite"]
                    for k, v in out.items() if k.startswith("stability"))
    out["ALL_PASS"] = ok
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "gdn_conv_scan.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("ALL_PASS:", ok)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
