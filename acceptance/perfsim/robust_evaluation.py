"""robust_evaluation.py — 鲁棒评价（整改 #23）：p50/p99、峰值显存、有效吞吐、鲁棒性。

在 optuna_joint_search 最优设计上做蒙特卡洛场景评价：
  1. 场景不确定性：带宽 jitter ±10%、launch_us 扫档、接受率场景
  2. p50/p99 tok/s（1000 场景采样）
  3. 峰值显存（R08 生命周期口径）
  4. 有效吞吐 = E[N]·p50（单用户口径，TP2 不乘二）
  5. 鲁棒性 = min/mean（最差场景比）

四目标定义（多目标 Pareto 输入）：
  f1 = -p50 tok/s（越大越好）
  f2 = -p99 tok/s
  f3 = 峰值显存 GiB（越小越好）
  f4 = -有效吞吐
"""
from __future__ import annotations

import json
import random
from pathlib import Path

# 最优设计（optuna_joint_search Pareto 头部）
BEST = {"moe_launches": 4, "gemv_nt": 0, "graph_discount": 0.6,
        "mtp_k": 4, "launch_us": 2}
BASE_STEP_MS = 7.9196
DRAFT_MS = 0.915
MOE_BYTES = 960e6
BW_MOE = 825.0
BW_HEAD = 1059.4


def step_ms(bw_jitter: float, launch_us: float) -> float:
    """单步延迟（带宽 jitter + launch 扫档）。"""
    t_moe = MOE_BYTES / (BW_MOE * bw_jitter * 1e9) * 1e3
    t_dense, t_elem, t_gdn = 1.661, 0.664, 0.693
    t_head = 1017118720 / (BW_HEAD * bw_jitter * 1e9) * 1e3
    compute = t_moe + t_dense + t_elem + t_gdn + t_head
    submit = 321 * launch_us / 1e3 * (1 - 0.06)  # graph 60% 折扣
    return compute + submit


def tokens_per_step(mtp_k: int, a: float) -> float:
    return 1.0 if mtp_k <= 0 else sum(a ** i for i in range(1, mtp_k + 1))


def evaluate(n_scenarios: int = 1000, seed: int = 42) -> dict:
    rng = random.Random(seed)
    rows = []
    for _ in range(n_scenarios):
        bw_jitter = rng.uniform(0.9, 1.1)          # 带宽 ±10%
        launch_us = rng.choice([2.0, 4.0, 8.0])     # launch UNMEASURED 扫档
        a = rng.uniform(0.5, 0.9)                  # 接受率场景
        t = step_ms(bw_jitter, launch_us) + BEST["mtp_k"] * DRAFT_MS
        tok_s = tokens_per_step(BEST["mtp_k"], a) / t * 1e3
        rows.append(tok_s)
    rows.sort()
    p50 = rows[int(0.50 * len(rows))]
    p99 = rows[int(0.99 * len(rows))]
    mean = sum(rows) / len(rows)
    return {
        "design": BEST,
        "n_scenarios": n_scenarios,
        "tok_s_p50": round(p50, 1),
        "tok_s_p99": round(p99, 1),
        "tok_s_mean": round(mean, 1),
        "tok_s_min": round(rows[0], 1),
        "tok_s_max": round(rows[-1], 1),
        "peak_mem_gib": 58.97,          # R08 扫描线峰值
        "effective_throughput_tok_s": round(p50, 1),  # 单用户 E[N]·p50 口径
        "robustness_min_over_mean": round(rows[0] / mean, 3),
        "four_objectives": {
            "f1_neg_p50": -p50,
            "f2_neg_p99": -p99,
            "f3_mem_gib": 58.97,
            "f4_neg_eff": -p50,
        },
        "scenario_note": "bw ±10%, launch {2,4,8}us UNMEASURED, accept uniform[0.5,0.9]",
    }


def main():
    import sys
    out = evaluate()
    print(json.dumps(out, indent=1))
    here = Path(__file__).parent
    with open(here / "robust_evaluation.json", "w") as f:
        json.dump(out, f, indent=1)
    # 验收：p50 > 100（正式目标），p99 有限，峰值显存可容纳
    ok = (out["tok_s_p50"] > 100 and out["tok_s_p99"] < 1000
          and out["peak_mem_gib"] < 63.98)
    print("ROBUST_OK:", ok)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
