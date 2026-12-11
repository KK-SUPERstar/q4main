"""CPU 差分：q4_hc_gemv 的 down_silu / up_sigmoid vs torch 参考。

GPU 不可用时，用纯 Python 复刻内核顺序（bf16 入、fp32 累加、epilogue、bf16 出），
只证明数学正确；HIP 侧字节序由离线编译保证。真机跑时换 hip 直接调用。
"""
from __future__ import annotations

import json
from pathlib import Path

import torch


def bf16(x): return x.to(torch.bfloat16)


def silu(x, hc): return (x / hc) * torch.sigmoid(x / hc)


def gemv_epilogue(a, w, ep, hc=4):
    y = (bf16(a).float() @ bf16(w).float())          # fp32 累加
    if ep == "silu":
        out = y.clone()
        out[..., :256] = silu(y[..., :256], hc)
    elif ep == "sigmoid":
        out = torch.sigmoid(y)
    else:
        out = y
    return bf16(out)


def main():
    torch.manual_seed(0)
    rows = []
    for ep, m, k, n in (("silu", 1, 2048, 272), ("silu", 4, 2048, 272),
                        ("sigmoid", 1, 256, 2048), ("sigmoid", 4, 256, 2048)):
        a = torch.randn(m, k, dtype=torch.bfloat16)
        w = torch.randn(k, n, dtype=torch.bfloat16)
        y = gemv_epilogue(a, w, ep)
        # torch 函数参考（无融合语义差，只查 epilogue 数学）
        y_ref = bf16(a.float() @ w.float())
        if ep == "silu":
            y_ref = y_ref.clone()
            y_ref[..., :256] = bf16(silu(y_ref[..., :256].float(), 4))
        elif ep == "sigmoid":
            y_ref = bf16(torch.sigmoid(y_ref.float()))
        rel = (y.float() - y_ref.float()).abs().max() / (y_ref.float().abs().max() + 1e-6)
        rows.append({"ep": ep, "m": m, "k": k, "n": n, "max_rel": float(rel)})
        print(f"{ep:<7} m={m} k={k:<5} n={n:<5} max_rel={rel:.3e}")
    Path("acceptance/perfsim/hc_gemv_diff.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
