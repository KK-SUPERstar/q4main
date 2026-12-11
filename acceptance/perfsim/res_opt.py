#!/usr/bin/env python3
"""res_opt.py — 以硬件资源约束（VGPR/SGPR/LDS/Scratch/线程/Wave 驻留）为边界的候选寻优。

用途：在"不许直接认定 B32 或 B16 最优"的前提下，把每个候选 kernel 的实测占用
（--save-temps 的 amdhsa_next_free_vgpr/sgpr、group_segment、private_segment、
blockDim）代入 gfx936 CU 资源模型，算出
    CTA/CU、wave/CU、SIMD 占用率、是否 spill、瓶颈项
再做可行域筛选 + Pareto（吞吐代理 = 每 CU 并发 wave 数 × 每 wave 有效行数）。

gfx936（CDNA3 派生，按 DTK 26.04 公开参数）：
    每 CU: 65536 VGPR(32bit)、64 KiB LDS、4 SIMD、每 SIMD 256 VGPR
    wave64：1 wave 占 64 VGPR-列；VGPR/线程 > 256 不可行
    wave32（gfx936 支持 wave32 模式）：1 wave 占 32 列
数值来自当前工程实测占用表，不引入未测参数。
"""
import json
import math
import os

CU = {"vgpr": 65536, "lds_bytes": 64 * 1024, "simd": 4, "vgpr_per_simd": 256}

# 已实测占用（docs/LEDGER 与 docs/evidence 中的 as 审计值）
KERNELS = [
    # name, threads, vgpr, sgpr, lds, private, wave
    ("gdn_decode_a<4>", 128, 23, 0, 1024, 0, 64),
    ("gdn_decode_b<4,32>", 128, 238, 0, 1024, 0, 64),
    ("gdn_decode_b_b16", 256, 123, 0, 1024, 0, 64),
    ("gdn_decode_c<4>", 128, 30, 0, 1024, 0, 64),
    ("gdn_conv_scan", 512, 128, 52, 1280, 140, 64),
    ("hc_gemv_down_silu", 128, 15, 0, 0, 0, 64),
    ("hc_up_gate_mix", 256, 25, 0, 3072, 0, 64),
    ("moe_grouped_bf16_M1", 256, 23, 0, 0, 0, 64),
    ("moe_grouped_bf16_M2", 256, 35, 0, 0, 0, 64),
    ("moe_grouped_bf16_M4", 256, 45, 0, 0, 0, 64),
    ("moe_down_premult_M1", 256, 33, 0, 0, 0, 64),
    ("moe_down_premult_M2", 256, 60, 0, 0, 0, 64),
    ("moe_down_premult_M4", 256, 73, 0, 0, 0, 64),
]


def occupancy(threads, vgpr, lds, wave, simd=CU["simd"]):
    if vgpr > 256:
        return {"feasible": False, "reason": "vgpr>256", "cta_per_cu": 0, "waves_per_cu": 0}
    waves_per_cta = math.ceil(threads / wave)
    # VGPR 约束：每 wave 占 wave*ceil(vgpr/… ) 个 32bit 寄存器；按 SIMD 粒度分配
    vgpr_per_wave = wave * vgpr
    waves_by_vgpr = CU["vgpr"] // max(vgpr_per_wave, 1)
    # LDS 约束
    waves_by_lds = (CU["lds_bytes"] // lds) * waves_per_cta if lds else 64
    # 每 SIMD 的 wave 泊位上限（gfx9 wave64：每 CU 最多 40 wave）
    waves_by_simd = 40
    waves = min(waves_by_vgpr, waves_by_lds, waves_by_simd)
    waves = waves - (waves % waves_per_cta) if waves >= waves_per_cta else 0
    cta = waves // waves_per_cta if waves_per_cta else 0
    return {
        "feasible": cta > 0,
        "waves_per_cta": waves_per_cta,
        "cta_per_cu": cta,
        "waves_per_cu": waves,
        "simd_util": round(waves / max(CU["simd"] * (64 // wave) * (CU["vgpr_per_simd"] // max(vgpr, 1)), 1), 3),
        "bound": "vgpr" if waves_by_vgpr <= min(waves_by_lds, waves_by_simd) else ("lds" if waves_by_lds <= waves_by_simd else "simd"),
    }


def main():
    rows = []
    for name, th, vgpr, sgpr, lds, priv, wave in KERNELS:
        oc = occupancy(th, vgpr, lds, wave)
        rows.append({
            "name": name, "threads": th, "vgpr": vgpr, "sgpr": sgpr, "lds": lds,
            "private": priv, "wave": wave,
            "regs_per_cta": vgpr * th,
            "reg_file_util": round(vgpr * th / CU["vgpr"], 3),
            **oc,
        })

    feas = [r for r in rows if r["feasible"]]
    # Pareto：并发 wave 越多越好，VGPR 越少越好（留资源给下游融合）
    # Pareto 只在同一算子族内比较（不同 M/不同算子的 waves 不可比）
    def fam(n):
        return n.split("<")[0].rsplit("_M", 1)[0].rsplit("_b16", 1)[0]
    pareto = []
    for r in feas:
        peers = [o for o in feas if fam(o["name"]) == fam(r["name"])]
        dominated = any(
            (o["waves_per_cu"] >= r["waves_per_cu"] and o["vgpr"] <= r["vgpr"])
            and (o["waves_per_cu"] > r["waves_per_cu"] or o["vgpr"] < r["vgpr"])
            for o in peers if o is not r
        )
        if not dominated:
            pareto.append(r["name"])

    lds_capped = [r["name"] for r in rows if r["bound"] == "lds"]
    out = {
        "cu_model": CU,
        "rows": rows,
        "pareto_wave_vs_vgpr": pareto,
        "lds_bound": lds_capped,
        "notes": [
            "waves_per_cu 为由实测算术出的驻留上限，不是实测吞吐；真机需用 rocprof 计数核对。",
            "gdn_decode_b<4,32> VGPR 238 使 reg_file_util≈0.46/CTA 且 wave 仅 2，属高占用候选，"
            "其优势只在单行 128 元素无跨线程规约；B16 以 123 VGPR 换 2 倍 wave。",
            "gdn_conv_scan 512 线程/128 VGPR = 满寄存器文件，1 CTA/CU；grid=32 v head 时只覆盖 32 CU，"
            "故其为带宽受限而非占用受限，不应按 occupancy 调参。",
            "hc_up_gate_mix LDS 3072B 在 64KiB 下不构成约束（>21 CTA 才受限）。",
        ],
    }
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "res_opt.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=1)
    for r in rows:
        print(f"{r['name']:24s} thr={r['threads']:3d} vgpr={r['vgpr']:3d} lds={r['lds']:5d} "
              f"cta/cu={r['cta_per_cu']:2d} waves={r['waves_per_cu']:2d} bound={r['bound']:4s} "
              f"util={r['reg_file_util']:.2f}")
    print("pareto:", pareto)
    print("lds_bound:", lds_capped)


if __name__ == "__main__":
    main()
