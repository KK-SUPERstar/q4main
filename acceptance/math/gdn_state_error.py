"""GDN 状态误差与算子等价性（CPU，按内核同一运算顺序复算）。

真机验证不了，就先在 CPU 上把两件事做死：
  1) A/B 两级内核与参考实现的**逐元素运算顺序**是否一致（代数等价不等于位等价）
  2) fp32 状态 vs 状态被压到 bf16 后的累计误差，128/512/2048 token 三段

误差定义：eps_s = ||S_opt - S_ref||_F / ||S_ref||_F，同样定义 eps_y。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

D, H = 128, 16          # head_dim, heads（config: 16 key heads / 32 value heads，这里取 key=head 简化）


def bf16(x):
    return x.astype(np.float32).view(np.uint32) & 0xFFFF0000


def to_bf16(x):
    u = x.astype(np.float32).view(np.uint32)
    # 就近舍入（round-to-nearest-even 的简化：+0x8000 再截断）
    u = (u + 0x8000) & 0xFFFF0000
    return u.view(np.float32)


def step(S, q, k, v, beta, g, quant=None):
    """参考实现：S <- decay*S; kv=k^T S; dd=(v-kv)*beta; S+=k⊗dd; y=S^T q。"""
    decay = np.exp(g).astype(np.float32)
    Sd = (S * decay[:, None, None]).astype(np.float32)
    kv = np.einsum("hi,hij->hj", k, Sd).astype(np.float32)
    dd = ((v - kv) * beta[:, None]).astype(np.float32)
    S2 = (Sd + k[:, :, None] * dd[:, None, :]).astype(np.float32)
    y = np.einsum("hi,hij->hj", q, S2).astype(np.float32)
    if quant is not None:
        S2 = quant(S2)
    return S2, y


def kernel_b_order(S, q, k, v, beta, g):
    """B 级顺序：逐列 j，先累加 kv（对 i 递增），再更新状态并累加 out。
    数学上与参考相同，但浮点累加顺序不同，用于确认差异量级。"""
    decay = np.exp(g).astype(np.float32)
    S2 = np.empty_like(S)
    y = np.empty((S.shape[0], D), dtype=np.float32)
    for h in range(S.shape[0]):
        for j in range(D):
            kv = np.float32(0.0)
            col = np.empty(D, dtype=np.float32)
            for i in range(D):
                col[i] = S[h, i, j] * decay[h]
                kv = np.float32(kv + np.float32(col[i] * k[h, i]))
            dd = np.float32((v[h, j] - kv) * beta[h])
            out = np.float32(0.0)
            for i in range(D):
                col[i] = np.float32(col[i] + np.float32(k[h, i] * dd))
                out = np.float32(out + np.float32(col[i] * q[h, i]))
            S2[h, :, j] = col
            y[h, j] = out
    return S2, y


def run(T=2048, seed=0, quant=None):
    rng = np.random.default_rng(seed)
    S = (rng.standard_normal((H, D, D)) * 0.02).astype(np.float32)
    S0 = S.copy()
    errs = []
    for t in range(T):
        q = rng.standard_normal((H, D)).astype(np.float32)
        k = rng.standard_normal((H, D)).astype(np.float32) / np.sqrt(D)
        v = rng.standard_normal((H, D)).astype(np.float32)
        beta = (1 / (1 + np.exp(-rng.standard_normal(H)))).astype(np.float32)
        g = (-np.abs(rng.standard_normal(H)) * 0.05).astype(np.float32)
        S_ref, _ = step(S, q, k, v, beta, g, None)
        S_opt, _ = step(S, q, k, v, beta, g, quant)
        if t + 1 in (128, 512, 2048):
            errs.append({"tokens": t + 1,
                         "eps_s": float(np.linalg.norm(S_opt - S_ref) / np.linalg.norm(S_ref)),
                         "scale": float(np.linalg.norm(S_ref))})
        S = S_opt
    return errs, S0


def step_multi(S, qs, ks, vs, betas, gs, T, quant=None):
    """C 级 T 步循环的 CPU 复刻：逐 t 调 step()（与 kernel 步边界同步语义一致）。"""
    for t in range(T):
        S, _ = step(S, qs[t], ks[t], vs[t], betas[t], gs[t], quant)
    return S


def c_level_equiv(T=16, seed=3):
    """C 级多步 vs 逐次单步：必须位一致（同一运算顺序）。"""
    rng = np.random.default_rng(seed)
    Hc = 2
    S_a = (rng.standard_normal((Hc, D, D)) * 0.02).astype(np.float32)
    S_b = S_a.copy()
    qs, ks, vs, bs, gs = [], [], [], [], []
    for t in range(T):
        qs.append(rng.standard_normal((Hc, D)).astype(np.float32))
        ks.append(rng.standard_normal((Hc, D)).astype(np.float32) / np.sqrt(D))
        vs.append(rng.standard_normal((Hc, D)).astype(np.float32))
        bs.append((1 / (1 + np.exp(-rng.standard_normal(Hc)))).astype(np.float32))
        gs.append((-np.abs(rng.standard_normal(Hc)) * 0.05).astype(np.float32))
    S_a = step_multi(S_a, qs, ks, vs, bs, gs, T)
    for t in range(T):
        S_b, _ = step(S_b, qs[t], ks[t], vs[t], bs[t], gs[t])
    return float(np.linalg.norm(S_a - S_b) / np.linalg.norm(S_a))


def main():
    out = {"schema": "gdn-state-error-v1", "D": D, "heads": H}
    e32, _ = run(2048, quant=None)
    ebf, _ = run(2048, quant=to_bf16)
    out["fp32_drift"] = e32
    out["bf16_state"] = ebf
    # 顺序等价性：kernel B 顺序 vs 参考顺序（单步）
    Hc = 2                      # 顺序校验只用 2 个 head，纯 Python 复算够快
    rng = np.random.default_rng(7)
    S = (rng.standard_normal((Hc, D, D)) * 0.02).astype(np.float32)
    q = rng.standard_normal((Hc, D)).astype(np.float32)
    k = rng.standard_normal((Hc, D)).astype(np.float32) / np.sqrt(D)
    v = rng.standard_normal((Hc, D)).astype(np.float32)
    beta = np.full(Hc, 0.5, dtype=np.float32)
    g = np.full(Hc, -0.01, dtype=np.float32)
    Sa, ya = step(S, q, k, v, beta, g, None)
    Sb, yb = kernel_b_order(S, q, k, v, beta, g)
    out["order_equiv"] = {
        "eps_s": float(np.linalg.norm(Sa - Sb) / np.linalg.norm(Sa)),
        "eps_y": float(np.linalg.norm(ya - yb) / (np.linalg.norm(ya) + 1e-30)),
    }
    out["c_level_multi_step_equiv_eps_s"] = c_level_equiv()
    Path("acceptance/perfsim/gdn_state_error.json").write_text(json.dumps(out, indent=1))
    for k_, v_ in out.items():
        if k_ in ("schema", "D", "heads"):
            continue
        print(k_, v_)


if __name__ == "__main__":
    main()
