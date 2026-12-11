"""cu_queue_model.py — CU 提交队列与发射串行化资源模型（整改 #5 剩余项）。

在 res_opt.py（占用可行性）基础上补提交侧：
  1. 发射串行化：host 每 step 发射 321 次自定义内核 + torch API（串行提交）
  2. CU 队列：每 CU 一次只跑有限并发（occupancy 上限），队列深度建模
  3. 提交开销：launch_us × 发射数（串行）+ 图重放时降为 1 次（UNVERIFIED 折扣）
  4. 队列饱和分析：CU 忙时 vs 提交时（决定图收益上限）

口径（单 token decode，每 step）：
  发射 321 自定义 + 243 torch API；CU 执行时间 = 字节/BW（memory-bound，
  CU 大部分时间等内存 → 提交队列几乎不饱和，图收益 = 省 host 提交串行化）
"""
from __future__ import annotations

import json
from pathlib import Path

# 资源模型（res_opt.py CU 常量）
CU = {"vgpr": 65536, "lds_bytes": 64 * 1024, "simd": 4, "vgpr_per_simd": 256,
      "max_waves_per_cu": 40}

# 每 step 发射台账（dispatcher 口径）
LAUNCHES = {
    "custom_kernels": 321,     # hc 160 + gdn 80 + moe 80 + head 1
    "torch_api": 243,
    "total": 564,
}

# CU 执行时间（memory-bound：字节/BW，取 Roofline 口径）
CU_EXEC_MS = {
    "moe_routed": 1.220,      # moe_routed 1.22 ms（最大单项）
    "dense_gemm": 1.661,
    "lm_head": 0.958,         # 1017118720 / 1059.4e9 * 1e3
    "elem_norm": 0.664,
    "gdn_state": 0.693,
}


def queue_model() -> dict:
    """提交队列分析：CU 忙时 vs 提交时。"""
    total_exec_ms = sum(CU_EXEC_MS.values())       # CU 串行执行总时间
    # host 提交串行化时间（无图）
    launch_us = 4.0                                  # UNMEASURED 占位
    submit_serial_ms = LAUNCHES["custom_kernels"] * launch_us / 1e3
    # 图重放：host 提交 1 次/step（UNVERIFIED 折扣 40/60%）
    graph_replay_ms = {
        "no_graph": submit_serial_ms,
        "graph_40pct": submit_serial_ms * 0.6,
        "graph_60pct": submit_serial_ms * 0.4,
    }
    # CU 队列饱和：CU 忙时 vs 提交时
    cu_busy_ratio = total_exec_ms / (total_exec_ms + submit_serial_ms)
    out = {
        "cu_model": CU,
        "launches_per_step": LAUNCHES,
        "cu_exec_ms_total": round(total_exec_ms, 4),
        "host_submit_serial_ms": round(submit_serial_ms, 4),
        "graph_replay_ms": {k: round(v, 4) for k, v in graph_replay_ms.items()},
        "cu_busy_ratio": round(cu_busy_ratio, 4),
        "queue_saturation": {
            "cu_busy": cu_busy_ratio,
            "host_submit_bound": 1 - cu_busy_ratio,
            "note": "memory-bound → CU 等内存，提交队列不饱和；"
                    "图收益 = 省 host 提交串行化（非 CU 吞吐）",
        },
        "graph_gain_upper_ms": round(
            submit_serial_ms - graph_replay_ms["graph_60pct"], 4),
        "unmeasured": ["launch_us=4.0", "graph discount 40/60%"],
    }
    return out


def main():
    import sys
    out = queue_model()
    print(json.dumps(out, indent=1))
    here = Path(__file__).parent
    with open(here / "cu_queue_model.json", "w") as f:
        json.dump(out, f, indent=1)
    # 断言：CU 忙时 > 0.5（memory-bound 串行执行主导）
    ok = out["cu_busy_ratio"] > 0.5
    print("CU_QUEUE_OK:", ok)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
