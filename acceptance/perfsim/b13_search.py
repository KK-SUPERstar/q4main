"""B13 自动化性能寻优（optuna + perfsim，纯 CPU，不申请 DCU/GPU）。

复用 B12 ``acceptance/perfsim/search_matrix.py`` 的约束判据、基础成本模型与冻结
显存预算；不引入 Kernel Tuner；不覆盖、不改写 B12 的 12 个既有文件。

口径纪律（本专项最高要求）
--------------------------
- 所有 ``tok/s`` / ``ms`` 均为【解析模型预测值】，**非真机实测**；四档标注：
  实测引用 / 实测反推 / 解析推算 / N/A。
- MoE 实现三档可用性状态（详见 ``b13_moe_dtype_audit.md`` / 核查 b）：
  * T1_dumma：自研 DUMMA，mmac 已发、VGPR 243 / 占用 30%（roofline §4.2），无真机 µs 实测。
  * T2_triton_hcu：编译能力已验证（Job 1397930，LLIR mmac=5 / amdgcn mmac=4），
    生产调用链**待接线**（B01 接线专项进行中）；其性能收益**不计入已落地收益**。
  * T3_boltops：官方锚点为 **INT8 权重 + BF16 激活**实测（M=1 47.519µs / M=4 106.105µs），
    不能当作纯 BF16 权重性能；纯 BF16 权重折算系数见 dtype 审计（推定，非实测）。
- SQLite 原生存储 + ``load_if_exists`` 断点续跑；参数哈希去重；Pareto 前沿落盘。

形状锚点（``qwen4_config.json``，解析推算）
-----------------------------------------
- MoE up/gate：K=2048, N=512；MoE down：K=512, N=2048。
- QSA：K=2048；GDN：32 value heads × 128；lm_head GEMV：K=2048, N=124160（TP2 分片）。
- gfx936：80 CU，wave64，LDS 64 KiB/CU（本专项保守判据 ≤48 KiB），VGPR 上限 256/线程，线程 ≤1024。
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from dataclasses import dataclass, field
from typing import Optional

import optuna

# 复用 B12 既有模块（stdlib-only，无 InferSim 依赖）；禁止改写其文件。
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import search_matrix as sm  # noqa: E402

# ---------------------------------------------------------------------------
# 常量锚点（来源：search_matrix.py / qwen4_graph.py / qwen4_config.json）
# ---------------------------------------------------------------------------

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_STUDY = "b13_decode"
DEFAULT_STORAGE = "sqlite:///" + os.path.join(
    REPO_ROOT, "acceptance", "perfsim", "b13_study.db"
)

# 真实形状（用于分块整除性核查）
SHAPE_K_MOE_UP = 2048
SHAPE_N_MOE_UP = 512
SHAPE_K_MOE_DOWN = 512
SHAPE_N_MOE_DOWN = 2048

# 硬件静态判据（gfx936，解析推算/静态结构）
LDS_BUDGET_BYTES = 48 * 1024          # 保守 48 KiB（CU 物理 64 KiB）
VGPR_CAP = 256
THREADS_CAP = 1024
BYTES_BF16 = 2

# 分块候选（任务口径：32/64/128/256）
BLOCK_CHOICES = [32, 64, 128, 256]

# 融合组合对应的 launch 消除数（减法核算，见 b13_launch_accounting.md）
# C1 QSA norm+rope：2/层 ×10 = 20；C4 SwiGLU：2/层 ×40 = 80；
# C5 残差+norm：1/层 ×40 = 40；C6 MoE align/permute：1/层 ×40 = 40（保守）。
FUSION_LAUNCH_ELIMINATED = {
    "none": 0,
    "partial": 20 + 40,                 # C1 + C5
    "full": 20 + 80 + 40 + 40,         # C1 + C4 + C5 + C6
}

# 带宽/占用启发式系数（解析推算，待真机 rocProfiler 核对）
BK_BW_FACTOR = {32: 1.06, 64: 1.03, 128: 1.00, 256: 0.97}
WAVE_BW_FACTOR = {4: 1.05, 8: 1.00, 16: 0.95}

# 真实权重流（acceptance/perfsim/weight_audit.json，33 分片实测）：
#   每卡每步 3.095 GiB = 3.3236e9 B（专家 960 + 稠密 1724.5 + lm_head 485 MiB）
WEIGHT_BYTES_PER_RANK = 3324_000_000
# 实测带宽锚点：lm_head gemv N=248320 K=2048 -> 1059.4 GB/s（FREEZE_20261210）
REF_BW_GBPS = 1059.4
# MoE 在权重流中的占比：专家 960 MiB / 3169 MiB
MOE_SHARE_OF_STREAM = 960.0 / 3169.5
# T2 Triton 相对参考核的效率（中性，1.0 = 无额外增益或损失）
T2_TRITON_EFFICIENCY = 1.0

# 典型档基线（B12 predictions.md：88.08 tok/s，11.354 ms），仅作对照锚点。
TYPICAL_BASELINE_TOK_S = 88.08
TYPICAL_BASELINE_MS = 11.354


# ---------------------------------------------------------------------------
# 约束核查（约束函数优先于目标函数；淘汰 trial 计数并落盘）
# ---------------------------------------------------------------------------

@dataclass
class Feasibility:
    feasible: bool
    reasons: list = field(default_factory=list)
    lds_bytes: Optional[float] = None
    vgpr_est: Optional[int] = None
    threads: Optional[int] = None


def _lds_bytes(bm: int, bn: int, bk: int, lds: str) -> int:
    tile_a = bm * bk * BYTES_BF16
    tile_b = bk * bn * BYTES_BF16
    mul = 2 if lds == "double" else 1
    return (tile_a + tile_b) * mul


def _vgpr_est(bm: int, bn: int, bk: int) -> int:
    # 透明启发式：基址/累加器/tile 描述寄存器按 tile 边长线性增长（非 tile 面积）。
    # 锚点：T1 DUMMA 实测 VGPR 243（roofline §4.2）；上限 256/线程。
    return 32 + bm // 8 + bn // 8 + bk // 16


def check_constraints(p: dict) -> Feasibility:
    reasons: list = []
    bm, bn, bk = p["bm"], p["bn"], p["bk"]
    lds = _lds_bytes(bm, bn, bk, p["lds"])
    vgpr = _vgpr_est(bm, bn, bk)
    threads = min(THREADS_CAP, bm * bn)

    # 1) 分块整除真实形状
    if SHAPE_K_MOE_UP % bk != 0:
        reasons.append(f"BK={bk} 不整除 MoE-up K={SHAPE_K_MOE_UP}")
    if SHAPE_K_MOE_DOWN % bk != 0:
        reasons.append(f"BK={bk} 不整除 MoE-down K={SHAPE_K_MOE_DOWN}")
    if SHAPE_N_MOE_UP % bn != 0:
        reasons.append(f"BN={bn} 不整除 MoE-up N={SHAPE_N_MOE_UP}")
    if SHAPE_N_MOE_DOWN % bn != 0:
        reasons.append(f"BN={bn} 不整除 MoE-down N={SHAPE_N_MOE_DOWN}")

    # 2) LDS 预算
    if lds > LDS_BUDGET_BYTES:
        reasons.append(f"LDS {lds} B > 预算 {LDS_BUDGET_BYTES} B")

    # 3) VGPR / 线程
    if vgpr > VGPR_CAP:
        reasons.append(f"VGPR 估计 {vgpr} > {VGPR_CAP}")
    if threads > THREADS_CAP:
        reasons.append(f"线程 {threads} > {THREADS_CAP}")

    # 4) B12 既有寄存器/LDS 启发式（复用，不重写）
    rp = sm.register_pressure(bm, p["wave"], p["lds"])
    if rp:
        reasons.append(rp)

    # 5) T1 DUMMA 占用压制（复用 B12 判据）
    if p["moe_impl"] == "T1_dumma" and p["wave"] == 16:
        reasons.append("T1 DUMMA VGPR 243 占用 30%，wave16 无并发余量（roofline §4.2）")

    # 6) 显存预算（复用 B12 estimate_activation_gib + 预算判据）
    act = sm.estimate_activation_gib(p["mtp_drafts"])
    if act > sm.ACTIVATION_CAP_GIB:
        reasons.append(f"激活 {act:.3f} GiB > 上限 {sm.ACTIVATION_CAP_GIB} GiB")
    if sm.WEIGHTS_PER_CARD_GIB + act > sm.BUDGET_PER_CARD_GIB:
        reasons.append(f"总显存 {sm.WEIGHTS_PER_CARD_GIB + act:.3f} GiB > 预算 {sm.BUDGET_PER_CARD_GIB} GiB")

    return Feasibility(
        feasible=len(reasons) == 0, reasons=reasons,
        lds_bytes=lds, vgpr_est=vgpr, threads=threads,
    )


# ---------------------------------------------------------------------------
# 成本模型（解析推算；锚点复用 search_matrix.score_combo 的基准拆分）
# ---------------------------------------------------------------------------

def evaluate(p: dict) -> dict:
    """给定参数集，返回延迟 / tok/s / 分项拆解。"""
    feas = check_constraints(p)

    # 融合消除 launch（减法，不连乘；见 launch 核算表）
    fusion_eliminated = FUSION_LAUNCH_ELIMINATED[p["fusion"]]
    launches_eff = sm.BASE_LAUNCHES - fusion_eliminated

    # 单次 launch 开销：HIP Graph 关闭时裸 launch +2µs；persistent 压重复启动。
    launch_us = sm.LAUNCH_US_BASE + (0.0 if p["hip_graph"] else 2.0)
    if p["persistent"]:
        launch_us *= 0.8   # UNMEASURED：折扣系数为解析假设

    t_launch = launches_eff * launch_us / 1000.0

    # 通信：重叠开启则藏入计算临界路径。
    t_comm = 0.0 if p["comm_overlap"] else sm.AR_COUNT * sm.AR_US / 1000.0

    # 带宽达成率（解析推算）：persistent / wave / BK / 流水线 / 展开 / 双缓冲。
    bw_gain = 1.0
    if p["persistent"]:
        bw_gain *= 0.92
    bw_gain *= WAVE_BW_FACTOR[p["wave"]]
    bw_gain *= BK_BW_FACTOR[p["bk"]]
    if p["pipeline"]:
        bw_gain *= 0.98
    if p["unroll"]:
        bw_gain *= 0.98
    if p["lds"] == "double":
        bw_gain *= 0.98

    # ---- 权重流：按真实读取字节核算，不再按“MoE 2.3488 + 其余”拆 ----
    # 每卡每步读取量来自 weight_audit.json（33 分片实测形状），不是估的：
    #   专家 960 MiB + 稠密 1724.5 MiB + lm_head 485 MiB = 3.095 GiB/卡
    # 参考带宽取实测 lm_head gemv 1059.4 GB/s；块/wave/LDS 等参数通过 bw_gain
    # 在参考值上做减分（≤1.0），不制造超过实测上限的加速。
    ref_bytes = WEIGHT_BYTES_PER_RANK
    t_weight_ref = ref_bytes / (REF_BW_GBPS * 1e9) * 1000.0     # 参考带宽下的毫秒
    # 实测锚点已经是“达到过的速率”，参数调优只能在它之下做减分；
    # 若允许 gain>1，模型会算出比 lm_head GEMV 实测更快的权重流（3.064 vs 3.138 ms）。
    t_weight = t_weight_ref / min(1.0, bw_gain)
    t_moe = t_weight * MOE_SHARE_OF_STREAM
    moe_impl = p["moe_impl"]
    moe_counted_gain = True
    if moe_impl == "T1_dumma":
        # R06（2026-12-11）：T1 已有真实 BF16 grouped GEMM 实现
        # （q4_moe_bf16_grouped.hip，CPU 差分闭合 quant_floor 3.6e-3，
        #  VGPR 23~35、无 scratch、离线编译 rc=0）；真机带宽/占用率未测，
        #  OCCUPANCY_DISCOUNT 维持解析值，待硬件实测后回填。
        t_moe = t_moe / sm.T1_OCCUPANCY_DISCOUNT
        t_weight = t_weight - t_weight * MOE_SHARE_OF_STREAM + t_moe
        moe_note = "T1 自研 BF16 grouped GEMM 已落地（R06）；真机 µs 未测，占用率折扣为解析推算"
    elif moe_impl == "T3_boltops":
        # BoltOPs 官方 106µs@M=4 是 INT8 权重锚点，只在 dtype_audit 里作旁证，
        # 不作为 BF16 主模型的输入（用户口径：INT8 不得当 BF16 实测）。
        moe_note = ("T3 BoltOPs 生产 dispatch 已接线（6490534）；性能按 BF16 字节流核算，"
                    "官方 106µs@M=4 为 INT8 锚点，仅作旁证不计入")
    else:
        t_moe = t_moe / T2_TRITON_EFFICIENCY
        t_weight = t_weight - t_weight * MOE_SHARE_OF_STREAM + t_moe
        moe_counted_gain = False
        moe_note = ("T2 Triton HCU：编译能力已验证（1397930），生产调用待接线（B01）；"
                    "本项性能收益不计入已落地收益")

    t_mtp = 4.0 * (p["mtp_drafts"] / 3.0)  # 单列，不计入生成速度

    t_total = t_launch + t_comm + t_weight + sm.BASE_ELEM_MS + sm.BASE_OTHER_MS
    tok_s = 1000.0 / t_total if t_total > 0 else float("inf")
    act_gib = round(sm.estimate_activation_gib(p["mtp_drafts"]), 3)

    return {
        "params": p,
        "feasible": feas.feasible,
        "reject_reasons": feas.reasons,
        "theory_ms": round(t_total, 4),
        "theory_tok_s": round(tok_s, 2),
        "mtp_overhead_ms": round(t_mtp, 4),
        "activation_gib": act_gib,
        "moe_counted_gain": moe_counted_gain,
        "moe_note": moe_note,
        "breakdown_ms": {
            "launch": round(t_launch, 4),
            "comm": round(t_comm, 4),
            "weight_stream": round(t_weight, 4),
            "moe": round(t_moe, 4),
            "elementwise": sm.BASE_ELEM_MS,
            "other": sm.BASE_OTHER_MS,
        },
        "launch_accounting": {
            "baseline_launches": sm.BASE_LAUNCHES,
            "fusion_eliminated": fusion_eliminated,
            "remaining_launches": launches_eff,
            "note": "减法核算；HIP Graph/persistent 不减 kernel 次数，仅降单次 launch 开销",
        },
        "hardware_check": {
            "lds_bytes": feas.lds_bytes, "vgpr_est": feas.vgpr_est,
            "threads": feas.threads, "lds_cap_bytes": LDS_BUDGET_BYTES,
            "vgpr_cap": VGPR_CAP, "threads_cap": THREADS_CAP,
        },
    }


def _param_hash(p: dict) -> str:
    return hashlib.md5(json.dumps(p, sort_keys=True).encode()).hexdigest()[:12]


def suggest_params(trial: optuna.Trial) -> dict:
    return {
        "bm": trial.suggest_categorical("bm", BLOCK_CHOICES),
        "bn": trial.suggest_categorical("bn", BLOCK_CHOICES),
        "bk": trial.suggest_categorical("bk", BLOCK_CHOICES),
        "wave": trial.suggest_categorical("wave", [4, 8, 16]),
        "lds": trial.suggest_categorical("lds", ["single", "double"]),
        "pipeline": trial.suggest_categorical("pipeline", [0, 1]),
        "unroll": trial.suggest_categorical("unroll", [0, 1]),
        "mtp_drafts": trial.suggest_categorical("mtp_drafts", [0, 1, 2, 3]),
        "fusion": trial.suggest_categorical("fusion", ["none", "partial", "full"]),
        "hip_graph": trial.suggest_categorical("hip_graph", [False, True]),
        "comm_overlap": trial.suggest_categorical("comm_overlap", [False, True]),
        "persistent": trial.suggest_categorical("persistent", [False, True]),
        "moe_impl": trial.suggest_categorical(
            "moe_impl", ["T1_dumma", "T2_triton_hcu", "T3_boltops"]),
    }


def build_study(storage: str, study_name: str, seed: int) -> optuna.Study:
    sampler = optuna.samplers.TPESampler(seed=seed)
    return optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="minimize",
        sampler=sampler,
        load_if_exists=True,
    )


def collect_rows(study) -> list[dict]:
    """Rebuild the ledger from the persisted study.

    The previous version counted only the rows produced by the current process,
    so a resume run that added nothing (or only a few trials) rewrote the
    frontier with that subset - a frontier of a subset is not the frontier.
    evaluate() is deterministic, so every trial's row can be recomputed from its
    stored params.
    """
    rows: list[dict] = []
    seen: set[str] = set()
    for t in study.get_trials(deepcopy=False):
        if not t.params:
            continue
        h = _param_hash(t.params)
        if h in seen:
            continue
        seen.add(h)
        rows.append(evaluate(dict(t.params)))
    return rows


def pareto_front(rows: list[dict]) -> list[dict]:
    """Non-dominated set over (latency, activation memory), both minimised."""
    front: list[dict] = []
    for row in rows:
        dominated = False
        for q in rows:
            if q is row:
                continue
            if (q["theory_ms"] <= row["theory_ms"]
                    and q["activation_gib"] <= row["activation_gib"]
                    and (q["theory_ms"] < row["theory_ms"]
                         or q["activation_gib"] < row["activation_gib"])):
                dominated = True
                break
        if not dominated:
            front.append(row)
    front.sort(key=lambda r: r["theory_ms"])
    return front


def run_search(n_trials: int, storage: str, study_name: str, seed: int,
               results_out: str, pareto_out: str, warm_start: str | None = None) -> dict:
    study = build_study(storage, study_name, seed)
    if warm_start and len(study.get_trials(deepcopy=False)) == 0:
        # 目标函数换过一次（权重段改字节流），旧 study 里的 value 是旧口径，
        # 拿它继续喂 TPE 会带偏。新 study 只继承参数点，不继承旧打分。
        warm = json.loads(Path(warm_start).read_text())
        for params in warm:
            study.enqueue_trial(params)
        print(f"warm start: {len(warm)} param sets enqueued")

    seen_hashes: set[str] = set()
    # 断点续跑：被剪枝的 trial 也带 params，只按 COMPLETE 去重会让重复组合在
    # 每次续跑时重新抽一遍，白白消耗预算。
    for t in study.get_trials(deepcopy=False):
        if t.params:
            seen_hashes.add(_param_hash(t.params))

    rejected: list[dict] = []
    feasible_rows: list[dict] = []
    n_duplicate = 0
    reason_summary: dict[str, int] = {}

    def objective(trial: optuna.Trial) -> float:
        p = suggest_params(trial)
        h = _param_hash(p)
        if h in seen_hashes:
            nonlocal n_duplicate
            n_duplicate += 1
            raise optuna.TrialPruned("duplicate-param-combo")
        seen_hashes.add(h)

        row = evaluate(p)
        if not row["feasible"]:
            for r in row["reject_reasons"]:
                key = r.split("：")[0]
                reason_summary[key] = reason_summary.get(key, 0) + 1
            rejected.append(row)
            raise optuna.TrialPruned("constraint-rejection")

        feasible_rows.append(row)
        # 附带记录次目标（显存），供 Pareto 使用。
        trial.set_user_attr("activation_gib", row["activation_gib"])
        trial.set_user_attr("param_hash", h)
        return row["theory_ms"]

    study.optimize(objective, n_trials=n_trials, catch=(optuna.TrialPruned,))

    # 全量账本：按 study 里所有 trial 重算，断点续跑结果幂等
    all_rows = collect_rows(study)
    feasible_rows = [r for r in all_rows if r["feasible"]]
    feasible_rows.sort(key=lambda r: r["theory_ms"])
    pareto = pareto_front(feasible_rows)
    # 次目标退化的判据：所有可行解的激活显存一样时，“非支配”只剩最快的那个，
    # 多目标搜索在这套参数化下没有意义，必须写明而不是当成结论。
    degenerate = len({round(r["activation_gib"], 6) for r in feasible_rows}) == 1
    if feasible_rows and not pareto:
        raise SystemExit(
            f"frontier is empty with {len(feasible_rows)} feasible rows - "
            "objective or constraint direction is wrong; refusing to write a bogus frontier"
        )

    best = feasible_rows[0] if feasible_rows else None
    # 已落地可计入候选：剔除生产待接线的 T2 Triton（moe_counted_gain=False）。
    counted_rows = [r for r in feasible_rows if r["moe_counted_gain"]]
    best_counted = counted_rows[0] if counted_rows else None

    # 三档预测（固定开关组合，解析推算；非真机实测）
    tier_forecast = forecast_tiers()

    results = {
        "schema": "b13-results-v1",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "head": _git_head(),
        "study_name": study_name,
        "storage": storage,
        "baseline": {
            "typical_tok_s": TYPICAL_BASELINE_TOK_S,
            "typical_ms": TYPICAL_BASELINE_MS,
            "note": "B12 typical 档基线（predictions.md）；B13 全部数值为解析模型预测",
        },
        "search_space": {
            "bm_bn_bk": BLOCK_CHOICES, "wave": [4, 8, 16],
            "lds": ["single", "double"], "pipeline": [0, 1], "unroll": [0, 1],
            "mtp_drafts": [0, 1, 2, 3],
            "fusion": list(FUSION_LAUNCH_ELIMINATED.keys()),
            "hip_graph": [False, True], "comm_overlap": [False, True],
            "persistent": [False, True],
            "moe_impl": ["T1_dumma", "T2_triton_hcu", "T3_boltops"],
        },
        "n_trials_total": len(study.get_trials(deepcopy=False)),
        "n_unique_params": len(all_rows),
        "n_feasible": len(feasible_rows),
        "n_rejected": len([r for r in all_rows if not r["feasible"]]),
        "n_duplicate": len(study.get_trials(deepcopy=False)) - len(all_rows),
        "reject_reason_summary": reason_summary,
        "best": best,
        "best_counted": best_counted,
        "tier_forecast": tier_forecast,
        "triton_status": (
            "T2 Triton HCU：编译能力已验证（Job 1397930，LLIR mmac=5 / amdgcn mmac=4）；"
            "生产 MoE 调用链待接线（B01 接线专项进行中）。T2 候选的 mmac 能力不计入已落地性能收益。"
        ),
        "caveats": [
            "全部 tok/s / ms 为解析模型预测，非真机实测；待 gfx936 真机 rocProfiler 核对。",
            "T3 锚点为 INT8 权重 + BF16 激活；纯 BF16 权重 MoE 未实测（见 b13_moe_dtype_audit.md）。",
            "launch 消除为减法核算；禁止总提升=单项提升连乘（见 b13_launch_accounting.md）。",
        ],
    }

    pareto_doc = {
        "schema": "b13-pareto-v1",
        "objectives": ["theory_ms (min)", "activation_gib (min)"],
        "frontier_size": len(pareto),
        "frontier": pareto,
        "degenerate_second_objective": degenerate,
        "second_objective_note": (
            "activation_gib 只随 mtp_drafts 变化且 mtp_drafts=0 同时最快最省，"
            "因此前沿退化为 1 点；延迟排序才是有信息量的结果"
            if degenerate else "frontier spans distinct memory points"
        ),
        "top10": feasible_rows[:10],
    }

    with open(results_out, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    with open(pareto_out, "w") as f:
        json.dump(pareto_doc, f, ensure_ascii=False, indent=2)

    print(f"study={study_name} storage={storage}")
    print(f"trials={results['n_trials_total']} unique={results['n_unique_params']} "
          f"feasible={len(feasible_rows)} rejected={results['n_rejected']} "
          f"duplicate={results['n_duplicate']} frontier={len(pareto)}")
    if best:
        print(f"best: {best['params']} -> {best['theory_tok_s']} tok/s, "
              f"{best['theory_ms']} ms")
    return results


def forecast_tiers() -> dict:
    """三档固定组合预测（解析推算；非真机实测）。"""
    base = dict(bm=128, bn=128, bk=128, wave=8, lds="single",
                pipeline=1, unroll=1, mtp_drafts=0)
    tiers = {
        "conservative": {**base, "fusion": "none", "hip_graph": False,
                         "comm_overlap": False, "persistent": False,
                         "moe_impl": "T3_boltops", "wave": 4},
        "typical": {**base, "fusion": "partial", "hip_graph": True,
                    "comm_overlap": False, "persistent": False,
                    "moe_impl": "T3_boltops"},
        "ideal": {**base, "fusion": "full", "hip_graph": True,
                  "comm_overlap": True, "persistent": True,
                  "moe_impl": "T3_boltops"},
    }
    out = {}
    for tier, p in tiers.items():
        row = evaluate(p)
        out[tier] = {
            "theory_ms": row["theory_ms"],
            "theory_tok_s": row["theory_tok_s"],
            "activation_gib": row["activation_gib"],
            "basis": "解析推算（perfsim 成本模型）；非真机实测",
        }
    return out


def _git_head() -> str:
    try:
        import subprocess
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser(description="B13 optuna decode 性能寻优（CPU）")
    ap.add_argument("--n-trials", type=int, default=500)
    ap.add_argument("--storage", default=DEFAULT_STORAGE)
    ap.add_argument("--study", default=DEFAULT_STUDY)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--results-out",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "b13_results.json"))
    ap.add_argument("--warm-start", default=None,
                    help="json list of param dicts enqueued into an empty study")
    ap.add_argument("--pareto-out",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "b13_pareto.json"))
    args = ap.parse_args()

    run_search(args.n_trials, args.storage, args.study, args.seed,
               args.results_out, args.pareto_out, args.warm_start)


if __name__ == "__main__":
    main()
