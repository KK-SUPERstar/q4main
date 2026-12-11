"""decode 配置搜索矩阵：分块 × wave × LDS 缓冲 × MTP × HIP Graph × 通信重叠 × persistent。

本地先剪枝；重算可走 Slurm 批量（`--gres=none --cpus-per-task=8`，纯 CPU，不占 DCU）。
显存判据（本仓历史实测/仿真冻结值，不得突破）：
  - 每卡权重 52.921 GiB（weight_audit.json v2：33 分片实测，TP2 + PLE vocab-parallel）
  - 每卡预算 60.781 GiB（0.95 x 63.984 GiB 卡容量；gpu_gate 同口径）
  - 激活/临时张量峰值上限 0.388 GiB（profile_run 预算，仅激活，不含权重）
  旧值 33.082 / 48.208 已废止：33.082 漏掉 PLE n-gram 表（38.148 GiB 全表，TP2 后 19.07）。

输出：search_results.json（候选排序 + 淘汰理由）。
"""

import argparse
import itertools
import json
import sys

# 冻结显存预算（来源见模块 docstring）
WEIGHTS_PER_CARD_GIB = 52.921
BUDGET_PER_CARD_GIB = 60.781
ACTIVATION_CAP_GIB = 0.388

# 基础激活（无 MTP 草稿），GiB；MTP 每个草稿位置额外占用解析估算。
BASE_ACTIVATION_GIB = 0.388
PER_DRAFT_ACTIVATION_GIB = 0.06   # 解析推算：1 位置隐态+残差中间量，待真机

# 档位基准（与 qwen4_graph 一致，typical 档）
BASE_LAUNCHES = 1218
LAUNCH_US_BASE = 5.0   # UNMEASURED：解析假设（无真机测量证据），禁止当实测引用
AR_US = 10.0
AR_COUNT = 80
BASE_WEIGHT_MS = 2.3488      # typical MoE+GDN+QSA+lm_head 权重流合计
BASE_ELEM_MS = 0.3
BASE_OTHER_MS = 0.1 + 0.1 + 0.03 + 0.1  # gated + sampling + ngram + state 余量

BLOCKS = [32, 64, 128, 256]
WAVES = [4, 8, 16]
LDS_MODES = ["single", "double"]
MTP_DRAFTS = [0, 1, 2, 3]
GRAPH = [False, True]
COMM_OVERLAP = [False, True]
PERSISTENT = [False, True]
# MoE 实现三档（Job 1397930 闭环；triton_gfx936_codegen_probe.md）：
#   T1 自研 DUMMA（gemm_dumma.hip）：mmac 已发，VGPR 243 → 占用率 30%（3 wave/SIMD），压制 wave 并发
#   T2 Triton HCU（生产默认 backend，vllm_fl dispatch → Triton/FlagGems）
#   T3 海光官方库 hipBLAS/BoltOPs：M=1 实测 47.519 µs/call（上游官方锚点）
MOE_IMPL = ["T1_dumma", "T2_triton_hcu", "T3_boltops"]

# T1 占用率折扣：VGPR 243 → 3 wave/SIMD（30%，roofline §4.2）；有效带宽达成率打折。
T1_OCCUPANCY_DISCOUNT = 0.60
# T3 单步 MoE 锚点：47.519 µs/call × 40 层（BoltOPs 官方，M=1 中位）。
T3_MOE_US_PER_CALL = 47.519


def estimate_activation_gib(mtp_drafts: int) -> float:
    return BASE_ACTIVATION_GIB + mtp_drafts * PER_DRAFT_ACTIVATION_GIB


def register_pressure(block: int, wave: int, lds: str) -> str:
    """粗判寄存器/LDS 压力；返回 None 或淘汰理由。"""
    if block == 256 and wave == 16:
        return "block256×wave16：VGPR/LDS 压力过高，疑似寄存器溢出（静态启发式，待真机 occupancy 核对）"
    if lds == "double" and block == 256:
        return "block256 + LDS 双缓冲：64 KiB LDS/CU 装不下双缓冲 tile（静态启发式）"
    return None


def score_combo(block, wave, lds, mtp, graph_on, comm_ovl, persistent, moe_impl) -> dict:
    reasons = []

    # 显存判据
    act_gib = estimate_activation_gib(mtp)
    total_gib = WEIGHTS_PER_CARD_GIB + act_gib
    if act_gib > ACTIVATION_CAP_GIB:
        reasons.append(f"激活 {act_gib:.3f} GiB > 上限 {ACTIVATION_CAP_GIB} GiB")
    if total_gib > BUDGET_PER_CARD_GIB:
        reasons.append(f"总显存 {total_gib:.3f} GiB > 预算 {BUDGET_PER_CARD_GIB} GiB")

    # 寄存器/LDS 启发式
    rp = register_pressure(block, wave, lds)
    if rp:
        reasons.append(rp)

    # T1 DUMMA：VGPR 243 已把驻留 wave 压到 3/SIMD（30%），wave16 候选无并发余量
    if moe_impl == "T1_dumma" and wave == 16:
        reasons.append("T1 DUMMA VGPR 243 占用 30%，wave16 无并发余量（roofline §4.2）")

    # ---- 理论耗时模型（typical 档基准，按开关调整） ----
    # launch：HIP Graph 关闭时裸 launch 开销 +2 µs/次；persistent 减少重复启动。
    launch_us = LAUNCH_US_BASE + (0.0 if graph_on else 2.0)
    if persistent:
        launch_us *= 0.8
    launches = BASE_LAUNCHES
    t_launch = launches * launch_us / 1000.0

    # 通信：重叠开启则藏入计算临界路径；关闭则全计。
    t_comm = 0.0 if comm_ovl else AR_COUNT * AR_US / 1000.0

    # 权重流：persistent + 高 wave 占用提升有效带宽达成率（解析推算）。
    bw_gain = 1.0
    if persistent:
        bw_gain *= 0.92
    bw_gain *= {4: 1.05, 8: 1.0, 16: 0.95}[wave]

    # MoE 三档耗时（典型档权重流拆分：MoE 2.3488，其余 2.9045）
    moe_w_ms = 2.3488
    other_w_ms = BASE_WEIGHT_MS - moe_w_ms
    if moe_impl == "T1_dumma":
        t_moe = moe_w_ms / T1_OCCUPANCY_DISCOUNT * bw_gain
    elif moe_impl == "T3_boltops":
        t_moe = T3_MOE_US_PER_CALL * 40 / 1000.0  # 实测锚点，不走带宽模型
    else:
        t_moe = moe_w_ms * bw_gain
    t_weight = t_moe + other_w_ms * bw_gain

    # MTP 草稿验证开销（不计入生成速度，单列）；接受率见 predictions.md。
    t_mtp = 4.0 * (mtp / 3.0)

    t_total = t_launch + t_comm + t_weight + BASE_ELEM_MS + BASE_OTHER_MS
    tok_s = 1000.0 / t_total if t_total > 0 else float("inf")

    feasible = len(reasons) == 0
    return {
        "params": {
            "block": block, "wave": wave, "lds": lds, "mtp_drafts": mtp,
            "hip_graph": graph_on, "comm_overlap": comm_ovl, "persistent": persistent,
            "moe_impl": moe_impl,
        },
        "feasible": feasible,
        "reject_reasons": reasons,
        "theory_ms": round(t_total, 4),
        "theory_tok_s": round(tok_s, 2),
        "mtp_overhead_ms": round(t_mtp, 4),
        "activation_gib": round(act_gib, 3),
        "breakdown_ms": {
            "launch": round(t_launch, 4), "comm": round(t_comm, 4),
            "weight_stream": round(t_weight, 4), "moe": round(t_moe, 4),
            "elementwise": BASE_ELEM_MS, "other": BASE_OTHER_MS,
        },
    }


def run():
    combos = list(itertools.product(
        BLOCKS, WAVES, LDS_MODES, MTP_DRAFTS, GRAPH, COMM_OVERLAP, PERSISTENT, MOE_IMPL
    ))
    results = [score_combo(*c) for c in combos]
    feasible = [r for r in results if r["feasible"]]
    feasible.sort(key=lambda r: -r["theory_tok_s"])
    rejected = [r for r in results if not r["feasible"]]

    # 淘汰归类统计
    reason_summary = {}
    for r in rejected:
        for reason in r["reject_reasons"]:
            key = reason.split("：")[0]
            reason_summary[key] = reason_summary.get(key, 0) + 1

    return {
        "total_combos": len(results),
        "feasible_count": len(feasible),
        "rejected_count": len(rejected),
        "reason_summary": reason_summary,
        "budget": {
            "weights_per_card_gib": WEIGHTS_PER_CARD_GIB,
            "budget_per_card_gib": BUDGET_PER_CARD_GIB,
            "activation_cap_gib": ACTIVATION_CAP_GIB,
            "source": "acceptance/reports/b07_model_results.json:383; profile_run_budget.md:23,27",
        },
        "top_candidates": feasible[:20],
        "rejected_sample": rejected[:10],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="search_results.json")
    args = ap.parse_args()
    out = run()
    with open(args.out, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"total={out['total_combos']} feasible={out['feasible_count']} "
          f"rejected={out['rejected_count']}")
    if out["top_candidates"]:
        top = out["top_candidates"][0]
        print(f"best: {top['params']} -> {top['theory_tok_s']} tok/s, {top['theory_ms']} ms")


if __name__ == "__main__":
    main()
