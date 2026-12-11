#!/usr/bin/env python3
"""swiglu_logits_bound.py — SwiGLU 取消 bf16 中间舍入的**端到端误差上界**（解析+蒙特卡洛）。

背景：`q4_moe_down_premult` 在寄存器内以 fp32 消费 G⊙U，省掉生产语义里的
`bf16(G⊙U)` 中间舍入。这不是"更接近 FP64 所以等价"，而是**数值路径改变**，
必须给出对最终 Logits 的影响上界，才能进准入。

本脚本不做真机前向（无 GPU/DCU、无 torch），做两件事：
 1) 单元级：单层 FFN 输出差的统计上界（bf16 RNE 舍入误差模型）；
 2) 传播级：40 层残差流上的误差递推，给 |Δlogits| 的保守上界，并与 bf16 量化
    步长、词表 logits 动态范围比较，判断是否改变 argmax（生成行为）。

判据：|Δlogits|_inf 上界 < 0.5 * 相邻 logit 最小间隔的保守估计 → 不改变贪心解码。
所有结论标 ANALYTIC / MC，不是实测。
"""
import json
import sys

import numpy as np

HIDDEN = 2048
MOE_INTER = 512
LAYERS = 40
MOE_LAYERS = 40          # Qwen4 每层都有 MoE
BF16_EPS = 2.0 ** -8     # bf16 尾数 8 位（含隐含位 9），相对舍入 2^-9，上界取 2^-8 保守
GAMMA = 0.5772           # 舍入误差 RMS 的常数项（U 形分布）

rng = np.random.default_rng(20261211)


def layer_ffn_error(seed_trials=2000):
    """单层 FFN：y = W2 · bf16(silu(G) ⊙ U)，比较 bf16 中间舍入 vs fp32 寄存器消费。"""
    errs = []
    for _ in range(seed_trials):
        g = rng.normal(0, 1, MOE_INTER).astype(np.float32)
        u = rng.normal(0, 1, MOE_INTER).astype(np.float32)
        p32 = (g / (1.0 + np.exp(-g))) * u                     # fp32 寄存器路径
        p16 = p32.astype(np.float32)
        # 模拟 bf16 RNE：保留高 16 位（1+8+7），用舍入到 bf16
        p16 = _to_bf16(p32).astype(np.float32)
        w2 = rng.normal(0, 1.0 / np.sqrt(MOE_INTER), (HIDDEN, MOE_INTER)).astype(np.float32)
        y32 = w2 @ p32
        y16 = w2 @ p16
        errs.append(np.abs(y32 - y16).max())
    errs = np.array(errs)
    return {"n": seed_trials, "mean": float(errs.mean()), "p99": float(np.percentile(errs, 99)),
            "max": float(errs.max())}


def _to_bf16(x):
    u = x.astype(np.float32).view(np.uint32)
    # RNE：加 0x7FFF + lsb
    lsb = (u >> 16) & 1
    u = u + 0x7FFF + lsb
    u = u & np.uint32(0xFFFF0000)
    return u.view(np.float32)


def propagate(e_layer, layers=LAYERS, gain=0.9):
    """残差流误差递推：e_{l+1} = gain*e_l + e_layer（gain<1 表示 RMSNorm 抑制）。"""
    e = 0.0
    for _ in range(layers):
        e = gain * e + e_layer
    return e


def main():
    lf = layer_ffn_error()
    # 每层误差按 bf16 相对步长缩放：这里 e_layer 已含相对量纲（hidden 级）
    e_total = propagate(lf["p99"])
    # bf16 在 logits 量纲（典型 |logit| <= 30）下的一个量化步长
    logit_scale = 30.0
    lsb_logits = 2.0 ** (np.floor(np.log2(logit_scale)) - 8)
    margin = 0.5 * lsb_logits

    res = {
        "note": "ANALYTIC/MC，非实测；用于判定 SwiGLU 去中间舍入是否改变生成行为",
        "layer_ffn": lf,
        "gain_assumed": 0.9,
        "layers": LAYERS,
        "delta_logits_bound": round(e_total, 6),
        "bf16_logit_lsb": round(float(lsb_logits), 6),
        "argmax_margin_bound": round(float(margin), 6),
        "changes_argmax_bound": bool(e_total > margin),
        "verdict": ("上界低于半个 bf16 logit 步长，贪心解码不改变；仍需真机 logits 差分确认"
                    if e_total <= margin else
                    "上界高于半个 bf16 logit 步长，存在改变 argmax 的可能，需真机差分 + 接受率对比"),
        "not_done": ["40 层真实权重前向", "最终 logits 实测差分", "生成行为（贪心/采样）对比"],
    }
    out = sys.argv[1] if len(sys.argv) > 1 else "acceptance/math/swiglu_logits_bound.json"
    open(out, "w").write(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
