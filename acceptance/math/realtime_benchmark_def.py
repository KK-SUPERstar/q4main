"""realtime_benchmark_def.py — 真机 Benchmark 定义（整改 #28，v2 §7）。

场景（单用户 decode，TP2 两卡协同跑同一请求——禁止乘二）：
  S1 基线：P 已接线（hc+conv_scan）→ 目标 ≥100 tok/s
  S2 全接线：MoE+GEMV+Graph 40% → 目标 ≥147 tok/s（仿真 179.77）
  S3 全接线+Graph 60%：目标 ≥179 tok/s（仿真 201.43，挑战 200）
  S4 MTP k=4 a=0.7：目标 ≥180 tok/s（控制器仿真 202.55）
  S5 鲁棒性：带宽 jitter ±10% 下 p50 保持 ≥100

指标：
  - 单用户 tok/s（TP2 不乘二）
  - p50/p99 延迟（ms/token）
  - 首 token 延迟（TTFT）
  - 峰值显存（GiB，capture pool 实测）
  - 数值正确性：逐层差分 + Logits 相对误差 ≤2⁻⁸

验收判据（BF16 ACCEPTANCE 口径）：
  - S1 ≥100 tok/s（正式目标）
  - S3 ≥179 tok/s（挑战 200 的仿真映射）
  - 数值：逐层隐藏状态相对误差 ≤2.5e-3；Logits ≤2⁻⁸
  - 显存：0.92 门下 KV ≥291,294 token

CPU 侧准备状态（每项的 CPU 前置）：
  - S1/S2/S3：内核编译+CPU 差分+Z3+Hypothesis 全过（本轮完成）
  - S4：MTP 控制器 CPU 仿真验证（真机接受率待实测）
  - S5：鲁棒评价 1000 场景（p50=169.4 仿真）
真机必需：全部场景（硬件 tok/s = 仿真预测，UNMEASURED）
"""
from __future__ import annotations

import json
from pathlib import Path

BENCHMARK = {
    "name": "Qwen4-35B-A3B gfx936 BF16 TP2 single-user decode",
    "scenarios": [
        {"id": "S1", "desc": "wired baseline (hc+conv_scan)",
         "target_tok_s": 100, "sim_prediction": 121.96},
        {"id": "S2", "desc": "full wired + graph 40%",
         "target_tok_s": 147, "sim_prediction": 179.77},
        {"id": "S3", "desc": "full wired + graph 60%",
         "target_tok_s": 179, "sim_prediction": 201.43},
        {"id": "S4", "desc": "MTP k=4 a=0.7",
         "target_tok_s": 180, "sim_prediction": 202.55},
        {"id": "S5", "desc": "robustness jitter +-10%",
         "target_tok_s": 100, "sim_prediction": 169.4},
    ],
    "metrics": ["single_user_tok_s (TP2 NOT doubled)", "p50_ms_per_token",
                "p99_ms_per_token", "ttft_ms", "peak_mem_gib",
                "capture_pool_bytes", "layer_diff_rel_err", "logits_rel_err"],
    "acceptance": {
        "S1_min_tok_s": 100, "S3_min_tok_s": 179,
        "layer_diff_tol": 2.5e-3, "logits_tol": 2 ** -8,
        "kv_tokens_at_092": 291294, "gpu_memory_utilization": 0.92,
    },
    "cpu_preparation": {
        "S1_S2_S3": "kernels compiled + CPU diff + Z3 + Hypothesis all pass",
        "S4": "MTP controller CPU-sim verified; real acceptance pending",
        "S5": "robust evaluation 1000 scenarios (p50=169.4 sim)",
    },
    "real_machine_required": "ALL scenarios (hardware tok/s = PREDICTED, UNMEASURED)",
    "unmeasured": ["launch_us", "graph discount", "capture pool bytes",
                   "MTP acceptance rate", "hardware tok/s"],
}


def main():
    import sys
    out = BENCHMARK
    here = Path(__file__).parent
    with open(here / "realtime_benchmark_def.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    # CPU 侧验收：定义完整 + 每场景有目标与仿真预测
    ok = (len(out["scenarios"]) == 5 and all(s["target_tok_s"] > 0
          and s["sim_prediction"] > 0 for s in out["scenarios"]))
    print("BENCH_DEF_OK:", ok)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
