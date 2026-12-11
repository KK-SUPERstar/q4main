#!/usr/bin/env python3
"""test_bf16_rne_bounds.py — BF16 uint16 RNE 转换边界测试（统一数值判据的第 0 级）。

判据来源：生产 bf16 转换必须与 IEEE-754 round-to-nearest-even 一致，
边界集合覆盖：±0、次正规、tie（低 16 位 = 0x8000 且 bit16 奇偶）、
截断、±Inf、NaN、最大有限值溢出。
本测试只校验"转换原语"，不涉及算子误差预算；算子误差预算见 BF16_ACCEPTANCE。
"""
import json
import os
import struct

import numpy as np

CASES = [
    ("pos_zero", 0x00000000, 0x0000),
    ("neg_zero", 0x80000000, 0x8000),
    ("min_subnormal_bf16", 0x00000001, 0x0000),   # 低于 bf16 最小次正规 -> 0
    ("bf16_min_subnormal", 0x00010000, 0x0001),
    ("one", 0x3F800000, 0x3F80),
    ("tie_even_down", 0x3F807FFF, 0x3F80),         # 未过半 -> 舍
    ("tie_half_even_up", 0x3F808000, 0x3F80),      # 恰半 + bit16=0 -> 偶 -> 舍
    ("tie_half_odd_up", 0x3F818000, 0x3F82),       # 恰半 + bit16=1 -> 奇 -> 进
    ("just_above_half", 0x3F808001, 0x3F81),
    ("pos_inf", 0x7F800000, 0x7F80),
    ("neg_inf", 0xFF800000, 0xFF80),
    ("nan_q", 0x7FC00001, 0x7FC0),
    ("nan_payload", 0x7FFFFFFF, 0x7FC0),           # 保持 NaN，不落到 Inf
    ("max_finite_f32", 0x7F7FFFFF, 0x7F80),        # 溢出 -> Inf（RNE 正确语义）
    ("neg_max_finite", 0xFF7FFFFF, 0xFF80),
]


def rne_bf16(u32: int) -> int:
    """IEEE-754 RNE 到 bf16。Inf/NaN 必须单独处理：
    朴素的 (u + 0x7FFF + lsb) >> 16 在尾数全 1 的 NaN 上会进位溢出到符号位，
    0x7FFFFFFF 会变成 0x8000（-0），这是本轮边界测试抓到的真实缺陷。"""
    exp = (u32 >> 23) & 0xFF
    man = u32 & 0x7FFFFF
    if exp == 0xFF:                     # Inf / NaN：保留符号+指数+高 7 位尾数
        hi = (u32 >> 16) & 0x7FFF
        if man != 0 and (hi & 0x7F) == 0:
            hi |= 0x01                  # NaN 尾数不得为 0，避免退化成 Inf
        return hi | (u32 >> 31 << 15)
    u = np.uint32(u32)
    r = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)
    return int(r)


def main():
    out = {"cases": [], "reference": "IEEE-754 RNE"}
    ok = True
    for name, u32, want in CASES:
        got = rne_bf16(u32)
        # NaN 只要求仍是 NaN（指数全 1、尾数非 0），不比较 payload
        exp_w = (want >> 7) & 0xFF
        man_w = want & 0x7F
        if exp_w == 0xFF and man_w != 0:
            exp_g = (got >> 7) & 0xFF
            man_g = got & 0x7F
            pass_case = exp_g == 0xFF and man_g != 0
        else:
            pass_case = got == want
        ok &= pass_case
        out["cases"].append({"name": name, "in": f"0x{u32:08X}", "want": f"0x{want:04X}",
                             "got": f"0x{got:04X}", "pass": pass_case})
        print(f"{name:22s} 0x{u32:08X} -> 0x{got:04X} want 0x{want:04X} {'PASS' if pass_case else 'FAIL'}")

    # torch 对照（若可用）
    try:
        import torch

        vals = []
        for _, u32, _ in CASES:
            f = struct.unpack("<f", struct.pack("<I", u32))[0]
            vals.append(f)
        t = torch.tensor(vals, dtype=torch.float32)
        tb = t.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
        cpu = np.array([rne_bf16(u) for _, u, _ in CASES], dtype=np.int64)
        diff = [(CASES[i][0], int(tb[i]), int(cpu[i])) for i in range(len(CASES))
                if int(tb[i]) != int(cpu[i]) and not _both_nan(int(tb[i]), int(cpu[i]))]
        out["torch_cross_check"] = {"n_diff": len(diff), "diff": diff,
                                    "note": "torch 用 float32->bfloat16 硬件等价路径"}
        print("torch 交叉核对差异:", len(diff))
        ok &= len(diff) == 0
    except Exception as exc:
        out["torch_cross_check"] = {"skipped": str(exc)}

    out["ALL_PASS"] = bool(ok)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "bf16_rne_bounds.json"), "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("ALL_PASS:", ok)
    raise SystemExit(0 if ok else 1)


def _both_nan(a, b):
    return ((a >> 7) & 0xFF) == 0xFF and (a & 0x7F) and ((b >> 7) & 0xFF) == 0xFF and (b & 0x7F)


if __name__ == "__main__":
    main()
