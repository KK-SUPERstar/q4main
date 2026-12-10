#!/usr/bin/env python3
"""B14 operator-fusion opportunity analytical model (offline, CPU-only).

Scope
-----
Static analysis of the Qwen4-35B-A3B (Qwen4Exp) decode / prefill kernel
sequence and a reproducible estimate of what each fusion candidate would save
(kernel launches, HBM round-trip bytes, intermediate tensor bytes).

Status discipline
-----------------
* Every figure here is an **analytical estimate / static inference** from the
  text_config snapshot and the vLLM / vendor_patches source tree. It is NOT a
  profiler measurement. Real launch counts, HBM traffic and peak intermediate
  memory must be captured on a gfx936/BW1000 card with a profiler.
* No GPU/DCU is opened, no checkpoint is loaded, no sbatch job is submitted.
* Anything not measured is written ``N/A（未实测）``; no speed-up percentage is
  promised.

Shapes (text_config snapshot, mirrors acceptance/model/formal_config.py)
----------------------------------------------------------------------
H=2048, L=40, E=256, top-k=8, expert intermediate N=512, shared Ns=512,
heads=16, KV heads=2, head_dim=256, vocab=248320, TP=2, HC=4, HC_lowrank=256;
GDN key heads 16x128, value heads 32x128. BF16 = 2 bytes/elem.
Prefill reference T=2048 (the 0.388 GiB intermediate-peak configuration);
decode reference T=1.

Usage
-----
  python3 fusion_analysis.py [--json fusion_analysis.json] [--markdown table.md]
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from typing import Dict, List

# ---------------------------------------------------------------------------
# Baseline config
# ---------------------------------------------------------------------------
H = 2048
L = 40
E = 256
TOPK = 8
N = 512          # routed expert intermediate size
NS = 512         # shared expert intermediate size
NH = 16          # query heads
KV = 2           # KV heads
HEAD_DIM = 256
VOCAB = 248320
TP = 2
HC = 4
HC_LOWRANK = 256
GDN_KI = 16 * 128
GDN_VI = 32 * 128
BYTES = 2        # BF16
GIB = 1 << 30

N_FULL = 10      # full-attention (QSA) layers
N_GDN = 30       # linear-attention (GDN) layers
PLE_LAYERS = 1   # ple_layer_ids = [2] (1-indexed)

T_PREFILL = 2048
T_DECODE = 1


# ---------------------------------------------------------------------------
# Per-layer kernel launch model (decode, T=1)
#
# Counts are device kernel launches only. Collectives (AllReduce) are listed
# as a communication stage, not counted as a device kernel here. The split
# below follows the production source:
#   * vendor_patches/vllm/models/qwen4_exp/amd/model.py  (decoder layer)
#   * vendor_patches/vllm/models/qwen4_exp/amd/qsa.py   (QSA owner)
#   * vllm/layers/mamba/gdn/qwen_gdn_linear_attn.py     (GDN)
#   * vendor_patches/vllm_fl/ops/fused_moe/fused_moe.py (MoE experts)
#
# Each tuple: (stage, kernel_launches, note).
# ---------------------------------------------------------------------------

# --- GDN layer -------------------------------------------------------------
GDN_LAYER: List[tuple[str, int, str]] = [
    ("in_proj_qkvz GEMM", 1, "packed projection"),
    ("in_proj_ba GEMM", 1, "packed projection"),
    ("gating / post-conv prep", 1, "sigmoid gating prep"),
    ("causal conv1d update", 1, "short conv state update"),
    ("recurrent gated-delta decode", 1, "state update (BoltOPs candidate)"),
    ("out_proj GEMM", 1, "row-parallel output"),
    ("attn HC block", 5, "norm/down-gemm/silu/up-gemm/gate-mix"),
    ("mlp HC block", 5, "norm/down-gemm/silu/up-gemm/gate-mix"),
    ("MoE router GEMM", 1, "router logits"),
    ("MoE router top-k + renorm", 2, "selection + weight renorm"),
    ("MoE experts: align/w1/act/w2/sum", 5, "fused MoE grouped GEMM"),
    ("shared expert: gate/up/act/down", 4, "shared FFN GEMMs"),
    ("shared gate sigmoid + combine", 2, "gate elementwise + add"),
]

# --- Full-attention QSA layer ---------------------------------------------
QSA_LAYER: List[tuple[str, int, str]] = [
    ("qkv GEMM", 1, "packed Q/K/V/gate projection"),
    ("prepare fused op", 1, "norm/RoPE/gate/KV-write (one custom op)"),
    ("QSA sparse attend", 1, "paged sparse attention kernel"),
    ("o_proj GEMM", 1, "row-parallel + AllReduce stage"),
    ("indexer: QK proj GEMM", 1, "retrieval indexer projection"),
    ("indexer: norm + RoPE", 1, "indexer head norm + rotary"),
    ("indexer: top-k selection", 1, "indexer token selection"),
    ("attn HC block", 5, "norm/down-gemm/silu/up-gemm/gate-mix"),
    ("mlp HC block", 5, "norm/down-gemm/silu/up-gemm/gate-mix"),
    ("MoE router GEMM", 1, "router logits"),
    ("MoE router top-k + renorm", 2, "selection + weight renorm"),
    ("MoE experts: align/w1/act/w2/sum", 5, "fused MoE grouped GEMM"),
    ("shared expert: gate/up/act/down", 4, "shared FFN GEMMs"),
    ("shared gate sigmoid + combine", 2, "gate elementwise + add"),
]

# --- Once-per-step global kernels ------------------------------------------
GLOBAL_STAGES: List[tuple[str, int, str]] = [
    ("embed_tokens lookup", 1, "vocab-parallel embedding"),
    ("final HC mixer", 5, "norm/down-gemm/silu/up-gemm/gate-mix"),
    ("lm_head GEMM", 1, "vocab-parallel logits"),
    ("logits / sampling", 1, "argmax / sampling kernel"),
]


def _layer_launch(table: List[tuple[str, int, str]]) -> int:
    return sum(k for _, k, _ in table)


def decode_step_launches() -> Dict[str, object]:
    gdn = _layer_launch(GDN_LAYER)
    qsa = _layer_launch(QSA_LAYER)
    global_k = sum(k for _, k, _ in GLOBAL_STAGES)
    total = N_FULL * qsa + N_GDN * gdn + global_k
    return {
        "per_gdn_layer": gdn,
        "per_qsa_layer": qsa,
        "global_per_step": global_k,
        "full_attn_layers": N_FULL,
        "gdn_layers": N_GDN,
        "total_decode_step_estimate": total,
        "note": "静态分析推算（非 profiler 实测）；实际 launch 次数取决于后端 "
                "(Triton/aiter/BoltOPs)、CUDA graph 融合与调度，需真机 profiler 核实。",
    }


# ---------------------------------------------------------------------------
# Tensor size helpers (bytes)
# ---------------------------------------------------------------------------
def _elems(rows: int, cols: int) -> int:
    return rows * cols


def q_bytes(t: int) -> int:
    return _elems(t, NH * HEAD_DIM) * BYTES


def k_bytes(t: int) -> int:
    return _elems(t, KV * HEAD_DIM) * BYTES


def routed_act_bytes(t: int) -> int:
    # cache2: [T, topk, N/2] after SiLU(gate)*up
    return t * TOPK * (N // 2) * BYTES


def shared_act_bytes(t: int) -> int:
    return t * (NS // 2) * BYTES


def _round_trip(size: int) -> int:
    # eliminated tensor: write once + read once => 2 passes over its bytes
    return 2 * size


# ---------------------------------------------------------------------------
# Fusion candidates
# ---------------------------------------------------------------------------
# Each candidate: id, title, current_state, plan, saves, risk, boltops,
# launches_saved_decode, hbm_saved_bytes (prefill), intermediate_bytes (prefill),
# boltops_status, priority.

@dataclass
class Candidate:
    cid: str
    title: str
    current_state: str
    plan: str
    saves: str
    risk: str
    boltops_covered: str
    launches_saved_decode: int
    hbm_saved_bytes_prefill: int
    intermediate_bytes_prefill: int
    boltops_status: str
    notes: str = ""


def build_candidates() -> List[Candidate]:
    cands: List[Candidate] = []

    # C1: RMSNorm + RoPE (Q/K side)
    qk_size = q_bytes(T_PREFILL) + k_bytes(T_PREFILL)
    cands.append(Candidate(
        cid="C1",
        title="RMSNorm + RoPE 融合（Q/K 侧）",
        current_state="QSA 路径上 Q/K 先各过一次 RMSNorm，再各自做 RoPE；norm 输出先写 HBM 再被 RoPE 读回。"
                      "GDN 侧由 gdn_rmsnorm_gated 覆盖。",
        plan="把 head_dim 维 RMSNorm 与 partial-NeoX RoPE 合到同一个 kernel：归一化后在寄存器内直接做旋转变换，"
             "不再落盘 norm 中间量。",
        saves="每层 QSA 省 2 次 launch（Q、K 各 norm+rope 合一）；消除 norm 后 Q/K 中间张量的一次写+读往返。",
        risk="低：只改 elementwise/旋转，不动 GEMM 形状与权重；RoPE 半维旋转边界需对拍。",
        boltops_covered="部分覆盖：BoltOPs `step4_dsa/triton/norm_rope.py` 为 indexer norm+RoPE 融合，"
                        "`gdn_rmsnorm_gated` 为 GDN 门控归一化；无通用 QSA Q/K 的 RMSNorm+RoPE 内核，需移植适配。",
        launches_saved_decode=N_FULL * 2,
        hbm_saved_bytes_prefill=_round_trip(qk_size),
        intermediate_bytes_prefill=qk_size,
        boltops_status="部分覆盖（需移植到 QSA 主路径）",
        notes="Q/K 中间量在 prefill T=2048 下估算；decode T=1 同结构、量级更小。",
    ))

    # C2: QKV 三合一投影 + 拆分
    cands.append(Candidate(
        cid="C2",
        title="QKV 三合一投影 + 拆分",
        current_state="QSA 已用 QKVParallelLinear 把 Q/K/V(+gate) 打包成一次 GEMM，拆分只是视图/步幅操作；"
                      "GDN 投影拆分由 gdn_qkvzba_split 承担。",
        plan="无需新写 kernel；保持打包 GEMM，拆分留在视图层。",
        saves="无额外 launch 可省；避免三次独立投影 GEMM 已是现状。",
        risk="无。",
        boltops_covered="已覆盖：GDN 侧 `gdn_qkvzba_split`；QSA 侧打包 GEMM 为 vLLM 既有封装。",
        launches_saved_decode=0,
        hbm_saved_bytes_prefill=0,
        intermediate_bytes_prefill=0,
        boltops_status="已由 BoltOPs / vLLM 封装覆盖，无需自研",
    ))

    # C3: gate + up 投影融合（routed expert）
    cands.append(Candidate(
        cid="C3",
        title="MoE 专家 gate+up 投影融合",
        current_state="FusedMoE 的 w1 已是打包 gate_up 权重，一次 grouped GEMM 同时产出 gate 与 up；"
                      "BoltOPs fused_moe 同样使用打包 w1。",
        plan="无需新写 kernel；保持打包投影。",
        saves="无额外 launch 可省；gate/up 两次投影合一已是现状。",
        risk="无。",
        boltops_covered="已覆盖：vLLM FusedMoE 打包 gate_up；BoltOPs `fused_experts` 同款 w1 打包。",
        launches_saved_decode=0,
        hbm_saved_bytes_prefill=0,
        intermediate_bytes_prefill=0,
        boltops_status="已由 BoltOPs / FusedMoE 覆盖，无需自研",
    ))

    # C4: SwiGLU activation mul (SiLU(gate) * up)
    routed_act = routed_act_bytes(T_PREFILL)
    shared_act = shared_act_bytes(T_PREFILL)
    cands.append(Candidate(
        cid="C4",
        title="SiLU(gate) × up（SwiGLU）激活融合",
        current_state="w1 GEMM 后单独跑一次 silu_and_mul 内核：先写 cache2 再被 w2 GEMM 读回；"
                      "shared expert 同样有一次激活乘。BoltOPs 的 gated activation 仍是独立内核，未跨 GEMM 融合。",
        plan="把 SiLU(gate)*up 折进 w1 GEMM 的 epilogue（或 w2 GEMM 的 prologue），寄存器内完成激活乘，"
             "消除 cache2 中间张量往返。",
        saves="每个 MoE 层省 1 次 routed 激活 launch + 1 次 shared 激活 launch；消除激活中间张量的写+读往返。",
        risk="中：epilogue 融合受 GEMM tile/累加器布局约束；若不改 GEMM，也可先做独立 silu_mul 合并版，"
             "数值需对拍 BF16。",
        boltops_covered="未覆盖：BoltOPs `moe_activation` 提供独立 gated silu/gelu 内核，未与前后 GEMM 融合。",
        launches_saved_decode=L * 2,  # routed + shared, per layer
        hbm_saved_bytes_prefill=_round_trip(routed_act + shared_act),
        intermediate_bytes_prefill=routed_act + shared_act,
        boltops_status="未覆盖（需自研 epilogue/prologue 融合）",
        notes="routed cache2 = [T,topk,N/2]；shared act = [T,Ns/2]。prefill T=2048 估算。",
    ))

    # C5: Residual add + RMSNorm
    cands.append(Candidate(
        cid="C5",
        title="残差累加 + RMSNorm 融合",
        current_state="HC 的 combine（残差加）在 attn HC 的 mix 路径上是独立 kernel，随后再接分组 RMSNorm；"
                      "mlp HC 的 combine_and_mix 路径已有 `hc_combine_norm` 把 combine+norm 合一。",
        plan="把残差加与下一个分组 RMSNorm 合一：在归一化前先把支路残差累加进主状态，寄存器内完成归一化。",
        saves="每层 attn HC 省 1 次 launch（combine 与 norm 合一）；消除残差流中间量往返。",
        risk="低-中：涉及多流 HC 状态的累加顺序，需保证 delayed combine 语义不被破坏。",
        boltops_covered="部分覆盖：`hc_combine_norm` 为 q4main 自研 ops/hc 内核（非 BoltOPs）；"
                        "BoltOPs 无对应通用 residual+norm 融合。",
        launches_saved_decode=L,
        hbm_saved_bytes_prefill=_round_trip(_elems(T_PREFILL, HC * H) * BYTES),
        intermediate_bytes_prefill=_elems(T_PREFILL, HC * H) * BYTES,
        boltops_status="部分覆盖（自研 hc_combine_norm，attn 路径待推广）",
    ))

    # C6: MoE 路由 top-k + 重排
    cands.append(Candidate(
        cid="C6",
        title="MoE 路由 top-k + 专家重排/对齐融合",
        current_state="router GEMM → top-k/renorm → align_block_size/token-permute 为分段内核；"
                      "对齐排序独立 launch。",
        plan="把 top-k 选择结果直接生成专家分组后的 token 顺序/对齐表，省掉独立的 align/permute 往返。",
        saves="每个 MoE 层保守省 1 次 align/重排 launch；消除 permute 中间张量往返。",
        risk="中：重排与分组块大小(BLOCK_SIZE_M)对齐耦合，改动需覆盖 padding 与无效专家分支。",
        boltops_covered="未覆盖：BoltOPs fused_moe 的 align_block_size 仍为独立阶段。",
        launches_saved_decode=L,
        hbm_saved_bytes_prefill=0,
        intermediate_bytes_prefill=0,
        boltops_status="未覆盖（需自研路由-重排融合）",
        notes="permute 中间张量形状随 topk/专家分布变化，字节数 N/A（未实测）。",
    ))

    # C7: PLE grouped-norm + dilated short conv
    cands.append(Candidate(
        cid="C7",
        title="PLE 分组归一 + 空洞短卷积融合",
        current_state="PLE 自研路径：分组归一(norm_query/norm_key/norm_conv) 与空洞短卷积(shortconv) 为分段 HIP 内核；"
                      "仅 1 个 PLE 层。",
        plan="把分组归一折进短卷积 kernel 的入口，卷积窗口读取前在寄存器内完成归一化。",
        saves="每个 PLE 层省 1 次 norm launch；消除 norm 后卷积输入中间量往返。",
        risk="中：短卷积为 dilation=ngram 的分组卷积，归一化维与卷积分组需对齐；仅单层，影响面小。",
        boltops_covered="未覆盖：PLE 为 q4main/ops 自研，BoltOPs 无对应内核。",
        launches_saved_decode=PLE_LAYERS,
        hbm_saved_bytes_prefill=0,
        intermediate_bytes_prefill=0,
        boltops_status="未覆盖（自研 PLE 内核内融合）",
        notes="卷积/norm 中间张量字节随 PLE embed 维度而定，N/A（未实测）。",
    ))

    # C8: KV cache write + RoPE (decode)
    cands.append(Candidate(
        cid="C8",
        title="KV cache 写入 + RoPE 融合（decode）",
        current_state="QSA 的 prepare 定制 op 已在同一内核内完成 norm/RoPE/gate 与 K/V cache 写入（条件开启）；"
                      "GDN 为循环状态、无 KV cache。非融合回退路径上 K/V 写 cache 与 RoPE 分离。",
        plan="在未开启 prepare 的回退路径上，把 K/V cache 写入与 RoPE 末端合一；保持主路径现状。",
        saves="条件性省 1 次 KV 写往返；主路径已融合，收益取决于回退路径占比。",
        risk="低-中：cache 写入与 slot_mapping 绑定，需保证并发写无覆盖。",
        boltops_covered="部分覆盖：QSA prepare 为 vLLM/q4main 定制 op；BoltOPs 无独立 KV-write+RoPE 内核。",
        launches_saved_decode=0,
        hbm_saved_bytes_prefill=0,
        intermediate_bytes_prefill=0,
        boltops_status="部分覆盖（主路径已融合，回退路径待评估）",
    ))

    # C9: AllReduce + Residual (TP2, communication side)
    cands.append(Candidate(
        cid="C9",
        title="AllReduce + 残差累加（TP2 通信侧，非算子融合）",
        current_state="o_proj/行并行 GEMM 后接 AllReduce，残差累加在后续 HC 支路；通信与逐点累加未显式重叠。",
        plan="调度层把 AllReduce 与残差/HC 累加重叠（stream/计算-通信 overlap），不属于单 kernel 算子融合。",
        saves="隐藏通信延迟，不减少设备 kernel launch 数；收益为延迟项，launch 计数 N/A。",
        risk="中-高：通信正确性与 TP 同步语义敏感，需真机验证不串 rank。",
        boltops_covered="未覆盖：属通信调度范畴，BoltOPs 算子库不涉及。",
        launches_saved_decode=0,
        hbm_saved_bytes_prefill=0,
        intermediate_bytes_prefill=0,
        boltops_status="未覆盖（通信调度项，非算子侧）",
    ))

    return cands


# ---------------------------------------------------------------------------
# Priority ranking (benefit / risk)
# ---------------------------------------------------------------------------
def rank(cands: List[Candidate]) -> List[Candidate]:
    # Heuristic score: benefit (launches + intermediate bytes) penalized by risk.
    # Explicitly a static heuristic, not a measured ranking.
    def score(c: Candidate) -> float:
        risk_w = {"低": 1.0, "低-中": 1.2, "中": 1.6, "中-高": 2.2, "高": 2.5}
        r = 1.0
        for k, w in risk_w.items():
            if k in c.risk:
                r = w
                break
        benefit = c.launches_saved_decode * 1000 + c.intermediate_bytes_prefill
        return benefit / r

    return sorted(cands, key=score, reverse=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="B14 fusion opportunity analytical model")
    ap.add_argument("--json", help="write machine-readable JSON to this path")
    ap.add_argument("--markdown", help="write candidate table as markdown to this path")
    args = ap.parse_args()

    launches = decode_step_launches()
    cands = build_candidates()
    ranked = rank(cands)

    covered = [c for c in cands if "已由" in c.boltops_status or "已覆盖" in c.boltops_status]
    partial = [c for c in cands if c.boltops_status not in
               ("已由 BoltOPs / vLLM 封装覆盖，无需自研",
                "已由 BoltOPs / FusedMoE 覆盖，无需自研") and "部分" in c.boltops_status]
    not_covered = [c for c in cands if c not in covered and c not in partial]

    result: Dict[str, object] = {
        "status": "analytical estimate only; 待真机 profiler 验证",
        "config": {
            "H": H, "L": L, "E": E, "topk": TOPK, "N": N, "Ns": NS,
            "NH": NH, "KV": KV, "head_dim": HEAD_DIM, "vocab": VOCAB,
            "TP": TP, "HC": HC, "hc_lowrank": HC_LOWRANK,
            "GDN_KI": GDN_KI, "GDN_VI": GDN_VI, "bytes_per_elem": BYTES,
            "T_prefill": T_PREFILL, "T_decode": T_DECODE,
            "full_attn_layers": N_FULL, "gdn_layers": N_GDN,
        },
        "decode_step_launches": launches,
        "candidates": [
            {
                "cid": c.cid, "title": c.title,
                "launches_saved_decode": c.launches_saved_decode,
                "hbm_saved_bytes_prefill": c.hbm_saved_bytes_prefill,
                "intermediate_bytes_prefill": c.intermediate_bytes_prefill,
                "boltops_status": c.boltops_status,
                "risk": c.risk,
            }
            for c in ranked
        ],
        "summary": {
            "candidate_total": len(cands),
            "already_covered_count": len(covered),
            "partial_covered_count": len(partial),
            "not_covered_count": len(not_covered),
            "top3": [
                {
                    "cid": c.cid, "title": c.title,
                    "launches_saved_decode": c.launches_saved_decode,
                    "intermediate_bytes_prefill": c.intermediate_bytes_prefill,
                    "hbm_saved_bytes_prefill": c.hbm_saved_bytes_prefill,
                }
                for c in ranked[:3]
            ],
        },
    }

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

    if args.markdown:
        lines = [
            "| 排名 | ID | 候选 | 省 launch/step(推算) | 消除中间量 MiB(prefill,推算) | HBM 往返字节(推算) | BoltOPs | 风险 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for i, c in enumerate(ranked, 1):
            mib = c.intermediate_bytes_prefill / (1 << 20)
            hbm = c.hbm_saved_bytes_prefill
            lines.append(
                f"| {i} | {c.cid} | {c.title} | {c.launches_saved_decode} | "
                f"{mib:.2f} | {hbm} | {c.boltops_status} | {c.risk} |"
            )
        with open(args.markdown, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(f"\nDecode-step launches (推算): {launches['total_decode_step_estimate']}")


if __name__ == "__main__":
    main()
