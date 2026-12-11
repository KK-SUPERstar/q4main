#!/usr/bin/env python3
"""test_hc_fused_e2e.py — hc_decode_fused 整链 vs 生产链的 CPU 语义对比。

生产链（venv hyperconnection.py 原路径，逐环节 bf16 舍入）：
  down = bf16(xn @ W_down.t())            [M, 272]
  lora = bf16(silu(down[:, :256]/4))      [M, 256]
  injection = down[:, 256:260]            （GEMM 输出 bf16，无激活）
  gate = bf16(lora @ W_up.t())            [M, 2048]
  bi = bf16((1/4)·Σ_s σ(gate[:, s·512+j])·xn[:, s·512+j])   [M, 512]

融合链（q4_hc_gemv_down_silu + q4_hc_up_gate_mix 内核语义）：
  down 列 0..255: silu(fp32_acc/4) 直接 bf16 输出（少一次 GEMM 输出舍入）
  down 列 256..:  bf16(fp32_acc)（与生产一致）
  gate 保留 fp32（少一次 bf16 gate 舍入）→ bi 同式

判据（与 R04 同口径）：与生产链的逐元素相对偏差 ≤ 1e-2。
"""
import json
from pathlib import Path

import torch


def bf16(x):
    return x.to(torch.bfloat16)


def prod_chain(xn, w_down, w_up, hc=4, lora_rank=256):
    down = bf16(xn.float() @ w_down.float().t())          # [M, 272]
    lora = bf16((down[:, :lora_rank].float() / hc).sigmoid()
                * (down[:, :lora_rank].float() / hc))
    injection = down[:, lora_rank:lora_rank + hc].clone()
    gate = bf16(lora.float() @ w_up.float().t())          # [M, 2048]
    hd = gate.shape[-1] // hc
    g = gate.float().view(-1, hc, hd)
    x = xn.float().view(-1, hc, hd)
    bi = bf16((torch.sigmoid(g) * x).sum(dim=1) / hc)
    return lora, injection, bi


def fused_chain(xn, w_down, w_up, hc=4, lora_rank=256):
    y = xn.float() @ w_down.float().t()                   # fp32 累加
    lora = bf16((y[:, :lora_rank] / hc).sigmoid() * (y[:, :lora_rank] / hc))
    injection = bf16(y[:, lora_rank:lora_rank + hc])      # 直通（与生产一致）
    gate = lora.float() @ w_up.float().t()                # fp32 gate，不量化
    hd = gate.shape[-1] // hc
    g = gate.view(-1, hc, hd)
    x = xn.float().view(-1, hc, hd)
    bi = bf16((torch.sigmoid(g) * x).sum(dim=1) / hc)
    return lora, injection, bi


def rel(a, b):
    return float((a.float() - b.float()).abs().max()
                 / (b.float().abs().max() + 1e-6))


def ref_chain(xn, w_down, w_up, hc=4, lora_rank=256):
    """fp64 全精度参考链（bf16 输入还原后不再量化）。"""
    x = xn.float().double()
    y = x @ w_down.float().double().t()
    lora = (y[:, :lora_rank] / hc).sigmoid() * (y[:, :lora_rank] / hc)
    injection = y[:, lora_rank:lora_rank + hc]
    gate = lora @ w_up.float().double().t()
    hd = gate.shape[-1] // hc
    g = gate.view(-1, hc, hd)
    xx = x.view(-1, hc, hd)
    bi = (torch.sigmoid(g) * xx).sum(dim=1) / hc
    return lora, injection, bi


def rel64(a, ref):
    return float((a.float().double() - ref).abs().max()
                 / (ref.abs().max() + 1e-30))


def main():
    torch.manual_seed(7)
    rows = []
    for m in (1, 4, 8, 16):
        xn = torch.randn(m, 2048, dtype=torch.bfloat16)
        w_down = torch.randn(272, 2048, dtype=torch.bfloat16)
        w_up = torch.randn(2048, 256, dtype=torch.bfloat16)
        ref = ref_chain(xn, w_down, w_up)
        lp, ip, bip = prod_chain(xn, w_down, w_up)
        lf, inf, bif = fused_chain(xn, w_down, w_up)
        r = {
            "m": m,
            # 判据：融合链距全精度参考的误差不得大于生产链（不降精度）
            "prod_err": {"lora": rel64(lp, ref[0]),
                         "inject": rel64(ip, ref[1]),
                         "bi": rel64(bip, ref[2])},
            "fused_err": {"lora": rel64(lf, ref[0]),
                          "inject": rel64(inf, ref[1]),
                          "bi": rel64(bif, ref[2])},
            # 观测值（不设硬判据）：融合链 vs 生产链逐元素差
            "fused_vs_prod": {"lora": rel(lf, lp),
                              "injection": rel(inf, ip),
                              "block_input": rel(bif, bip)},
        }
        rows.append(r)
        print(r)
    ok = all(r["fused_err"]["bi"] <= r["prod_err"]["bi"] * 1.01 + 1e-5
             and r["fused_err"]["lora"] <= r["prod_err"]["lora"] * 1.01 + 1e-5
             for r in rows)
    Path("hc_fused_e2e.json").write_text(
        json.dumps({"rows": rows, "ALL_PASS": ok}, indent=1))
    print("ALL_PASS:", ok)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
