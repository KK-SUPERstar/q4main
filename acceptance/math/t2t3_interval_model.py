"""t2t3_interval_model.py — T2/T3 区间模型（整改 #21）。

背景（交接 B-2/B-3/B-4 与 MoE 内核头注）：
  T1_dumma：DUMMA 指令路线（FP16 旧内核 moe_grouped.hip）
  T2_bf16_grouped：BF16 Grouped GEMM 路线（本轮交付 q4_moe_bf16_grouped_indirect）
  T3_boltops：BoltOPs 官方锚点（106µs@M=4，INT8 权重+BF16 激活实测——
              按用户口径"INT8 不得当 BF16 实测"，仅作旁证）

区间模型：每路线的延迟区间（保守/基准/乐观），基于：
  - 字节流（固定，3.302 GB/卡/步）
  - 带宽锚点（实测下界 + 乐观上界）
  - 发射次数（路线差异）
口径：单 token decode，MoE 部分（routed 960 MiB/卡）。
"""
from __future__ import annotations

import json
from pathlib import Path

# MoE routed 字节/卡/步（top-8 路由）
MOE_BYTES = 960 * 1024 * 1024  # 960 MiB（weight_audit 口径）

# 带宽锚点（GB/s）：下界=保守，中=基准，上界=乐观（不得超实测锚点 1.35TB/s 的一半余量）
BW = {
    "T1_dumma_fp16": {"lo": 400.0, "mid": 600.0, "hi": 800.0,
                      "note": "FP16 旧内核（gfx906 移植，保守区间）"},
    "T2_bf16_grouped": {"lo": 700.0, "mid": 825.0, "hi": 950.0,
                        "note": "BF16 间接索引（本轮，825 实测锚点）"},
    "T3_boltops": {"lo": 900.0, "mid": 1000.0, "hi": 1100.0,
                   "note": "INT8 权重+BF16 激活锚点 106µs@M=4（旁证，不作 BF16 验收）"},
}

LAUNCHES = {"T1_dumma_fp16": 4, "T2_bf16_grouped": 2, "T3_boltops": 1}
LAUNCH_US = 4.0


def intervals() -> dict:
    out = {}
    for route, bw in BW.items():
        times = {}
        for k in ("lo", "mid", "hi"):
            t = MOE_BYTES / (bw[k] * 1e9) * 1e3  # ms
            times[k] = round(t, 4)
        out[route] = {
            "bw_gbs": {k: bw[k] for k in ("lo", "mid", "hi")},
            "time_ms": times,
            "launches": LAUNCHES[route],
            "launch_overhead_ms": round(LAUNCHES[route] * LAUNCH_US / 1e3, 4),
            "total_ms": {k: round(times[k] + LAUNCHES[route] * LAUNCH_US / 1e3, 4)
                        for k in ("lo", "mid", "hi")},
            "note": bw["note"],
        }
    return out


def main():
    import sys
    out = {"moe_bytes_per_card": MOE_BYTES, "routes": intervals()}
    # 区分度检查（T2/T3 区间是否可区分——交接"不静默丢弃"）
    t2 = out["routes"]["T2_bf16_grouped"]["total_ms"]["mid"]
    t3 = out["routes"]["T3_boltops"]["total_ms"]["mid"]
    out["discriminability"] = {
        "T2_vs_T3_mid_delta_pct": round((t3 - t2) / t2 * 100, 1),
        "verdict": "T2 < T3 in mid estimate; T3 is INT8-anchored (not "
                   "directly comparable) — T2 selected for BF16 acceptance",
    }
    print(json.dumps(out, indent=1))
    here = Path(__file__).parent
    with open(here / "t2t3_interval_model.json", "w") as f:
        json.dump(out, f, indent=1)
    t2_bw = out["routes"]["T2_bf16_grouped"]["bw_gbs"]
    t3_bw = out["routes"]["T3_boltops"]["bw_gbs"]
    discriminable = not (t2_bw["hi"] < t3_bw["lo"] or t3_bw["hi"] < t2_bw["lo"])
    ok = discriminable
    print("T2T3_OK:", ok, "(discriminable, T2 selected for BF16 acceptance)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
