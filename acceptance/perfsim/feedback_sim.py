"""生产反馈闭环：选收益最大的一个点，在仿真器里实现等效成本变化，重仿真记录前后差异。

选取的改动（typical 档）：
  MoE routed/shared 激活（SiLU）+ residual add 融合，消除 512-wide 激活中间张量
  的写+读往返，并每层少 2 次 launch（routed 激活 1 + shared 激活 1）。

等效成本改动（写进本仿真，不改生产源码）：
  - launch 数：1218 → 1138（40 层 × 2）
  - 单次 launch 保持 5 µs（融合后 CTA 略大，占用不变）
  - 逐元素耗时：0.300 → 0.200 ms（去掉一次激活中间量往返）
  - 权重流 / 通信 / 状态等其余项不变

输出：feedback_results.json（前后各模块耗时与 tok/s 差异）。
"""

import json
import sys

from qwen4_graph import Qwen4Graph, load_config, LAUNCHES_PER_STEP, LAUNCH_US_TIERS


def simulate(launch_count: int, elem_ms: float, tier: str = "typical") -> dict:
    graph = Qwen4Graph(load_config())
    rows = graph.decode_budget(tier)
    total = 0.0
    breakdown = {}
    for r in rows:
        if r.detail.get("excluded_from_speed"):
            continue
        ms = r.ms
        if "Kernel launch" in r.module:
            ms = launch_count * LAUNCH_US_TIERS[tier] / 1000.0
        elif "逐元素" in r.module:
            ms = elem_ms
        breakdown[r.module] = round(ms, 4)
        total += ms
    return {
        "total_ms": round(total, 4),
        "tok_s": round(1000.0 / total, 2),
        "breakdown": breakdown,
    }


def main():
    baseline = simulate(LAUNCHES_PER_STEP, 0.300)
    fused = simulate(LAUNCHES_PER_STEP - 2 * 40, 0.200)

    delta_ms = round(baseline["total_ms"] - fused["total_ms"], 4)
    delta_tok = round(fused["tok_s"] - baseline["tok_s"], 2)

    out = {
        "change": "MoE routed/shared SiLU 激活 + residual add 融合；每层 -2 launch，去激活中间量往返",
        "tier": "typical",
        "baseline": baseline,
        "after_fusion": fused,
        "delta": {
            "ms_per_token_saved": delta_ms,
            "tok_s_gain": delta_tok,
        },
        "note": "未修改任何生产算子源码；本结果为仿真等效成本，落点见 production_feedback.md",
    }
    with open("feedback_results.json", "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
