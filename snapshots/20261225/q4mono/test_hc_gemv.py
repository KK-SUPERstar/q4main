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


def up_gate_mix_ref(lora, w_up, xn, hc=4, quant_gate=True):
    """生产语义参考：gate=Linear(lora)（fp32 累加后可选 bf16 量化），
    out[m,j] = (1/hc)·Σ_s σ(gate[m,s·hd+j])·xn[m,s·hd+j]。"""
    gate = bf16(lora).float() @ bf16(w_up).float()   # [M, 2048]
    if quant_gate:
        gate = bf16(gate).float()                    # 生产的 bf16 gate 舍入
    hd = gate.shape[-1] // hc
    g = gate.view(-1, hc, hd)
    x = bf16(xn).float().view(-1, hc, hd)
    out = (torch.sigmoid(g) * x).sum(dim=1) / hc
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

    # up+sigmoid+gate_mix 三合一：内核语义（fp32 gate，不量化）vs 生产语义（bf16 gate）
    for m in (1, 4):
        lora = torch.randn(m, 256, dtype=torch.bfloat16)
        w_up = torch.randn(256, 2048, dtype=torch.bfloat16)
        xn = torch.randn(m, 2048, dtype=torch.bfloat16)
        fused = up_gate_mix_ref(lora, w_up, xn, quant_gate=False)   # 内核语义
        prod = up_gate_mix_ref(lora, w_up, xn, quant_gate=True)     # 生产语义
        dev = (fused.float() - prod.float()).abs().max() / (prod.float().abs().max() + 1e-6)
        rows.append({"ep": "up_gate_mix", "m": m, "dev_vs_prod_bf16gate": float(dev)})
        print(f"up_gate_mix m={m} dev_vs_prod_bf16gate={dev:.3e}")
    Path("acceptance/perfsim/hc_gemv_diff.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
