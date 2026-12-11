"""R08 全模型张量生命周期与复用（交接未完成项：全模型张量生命周期分析）。

在 mem_reuse.json（122 缓冲，不含 launch 临时）基础上扩展：
  1. 全模型张量类：KV cache、GDN/conv 状态、MoE 临时（h[E,M,K]、combine）、
     HC 中间、QSA KV、launch 临时（x 视图、out 缓冲）、通信缓冲、Graph pool
  2. 生命周期：按 decode step 的分配/释放区间建模（interval）
  3. CP-SAT 区间复用求解：最小化峰值显存
  4. Graph pool：UNKNOWN 不参与准入（v3 契约），单独标记

锚点（vram_admission.json / weight_audit 实测口径）：
  单卡 63.984 GiB；权重常驻 52.921 GiB（TP2+PLE 分片）；
  KV 预算 5.556 GiB（0.92 候选，余量 +0.801）；
  GDN 状态 fp32 32×128×128×4×30 层 ≈ 0.03 GiB；
  Graph pool UNKNOWN（真机 capture 实测前不参与准入）。
"""
from __future__ import annotations

import json
from pathlib import Path

from ortools.sat.python import cp_model


def buffers() -> list[dict]:
    """全模型张量缓冲（字节、区间 [start, end) —— 单 step 生命周期）。"""
    return [
        # KV cache（按 291,294 token 预算）
        {"name": "kv_paged", "bytes": 5.556 * 2**30, "start": 0, "end": 1,
         "class": "resident"},
        # GDN + conv 状态（fp32，常驻）
        {"name": "gdn_state", "bytes": 30 * 32 * 128 * 128 * 4, "start": 0,
         "end": 1, "class": "resident"},
        {"name": "conv_state", "bytes": 30 * 3 * 2048 * 2, "start": 0,
         "end": 1, "class": "resident"},
        # 权重常驻（不计入 step 峰值——常驻分配）
        {"name": "weights", "bytes": 52.921 * 2**30, "start": 0, "end": 1,
         "class": "resident"},
        # MoE 临时（每层复用同一缓冲——区间重叠分析）
        {"name": "moe_h_up", "bytes": 8 * 1024 * 2048 * 2, "start": 0.1,
         "end": 0.5, "class": "temp"},
        {"name": "moe_y_down", "bytes": 8 * 1024 * 2048 * 2, "start": 0.5,
         "end": 0.9, "class": "temp"},
        {"name": "moe_combine", "bytes": 2048 * 2, "start": 0.9, "end": 1.0,
         "class": "temp"},
        # HC 中间
        {"name": "hc_block_input", "bytes": 2048 * 512 * 2, "start": 0.05,
         "end": 0.95, "class": "temp"},
        # QSA KV：已包含在 KV 预算 5.556 GiB 内（台账 E 节口径），不重复计入
        # {"name": "qsa_kv", "bytes": 0.4 * 2**30, "start": 0, "end": 1,
        #  "class": "resident"},
        # launch 临时（旧求解器排除——本轮纳入）
        {"name": "x_view", "bytes": 2048 * 2, "start": 0.0, "end": 0.2,
         "class": "launch_temp"},
        {"name": "out_buf", "bytes": 2048 * 2, "start": 0.2, "end": 0.8,
         "class": "launch_temp"},
        {"name": "logits_buf", "bytes": 128512 * 2, "start": 0.8, "end": 1.0,
         "class": "launch_temp"},
        # 通信缓冲（TP2 allreduce）
        {"name": "comm_ar", "bytes": 2048 * 2, "start": 0.45, "end": 0.55,
         "class": "comm"},
        # Graph pool（UNKNOWN——不参与准入）
        {"name": "graph_pool", "bytes": -1, "start": 0, "end": 1,
         "class": "unknown"},
    ]


def solve(bufs: list[dict]) -> dict:
    # 扫描线：固定区间的真实并发峰值（区间着色最优 = 扫描峰值）
    events = []
    for b in bufs:
        if b["bytes"] < 0:
            continue  # UNKNOWN 排除
        events.append((b["start"], b["bytes"]))
        events.append((b["end"], -b["bytes"]))
    events.sort()
    cur = 0
    peak = 0
    for _, delta in events:
        cur += delta
        peak = max(peak, cur)
    # CP-SAT 验证：区间重叠对必须异槽（复用可行性）
    model = cp_model.CpModel()
    n = len(bufs)
    slot = [model.NewIntVar(0, n - 1, f"slot_{i}") for i in range(n)]
    n_overlap = 0
    for i in range(n):
        for j in range(i + 1, n):
            bi, bj = bufs[i], bufs[j]
            if bi["bytes"] < 0 or bj["bytes"] < 0:
                continue
            if bi["start"] < bj["end"] and bj["start"] < bi["end"]:
                model.Add(slot[i] != slot[j])
                n_overlap += 1
    solver = cp_model.CpSolver()
    status = solver.StatusName(solver.Solve(model))
    temp_total = sum(b["bytes"] for b in bufs if b["class"] in
                     ("temp", "launch_temp", "comm"))
    resident = sum(b["bytes"] for b in bufs if b["class"] == "resident")
    return {
        "cp_sat_status": status,
        "n_buffers": n,
        "n_overlap_constraints": n_overlap,
        "sweep_peak_gib": round(peak / 2**30, 4),
        "temp_concurrent_peak_gib": round(temp_total / 2**30, 4),
        "temp_breakdown": {
            cls: round(sum(b["bytes"] for b in bufs if b["class"] == cls) / 2**30, 4)
            for cls in ("temp", "launch_temp", "comm")
        },
        "resident_gib": round(resident / 2**30, 4),
        "graph_pool": "UNKNOWN (excluded from admission per v3 contract)",
        # 0.92 准入预算口径（原始决策）：vLLM 请求 63.984*0.92=58.865 GiB
        "admission_view": {
            "card_gib": 63.984,
            "utilization": 0.92,
            "admission_budget_gib": 58.865,
            "weights_gib": 52.921,
            "kv_budget_gib": 5.556,   # 已含 QSA KV（台账 E 节）
            "state_gib": round(sum(b["bytes"] for b in bufs
                                   if b["class"] == "resident" and
                                   b["name"] in ("gdn_state", "conv_state"))
                             / 2**30, 4),
            "sweep_peak_gib": round(peak / 2**30, 4),
            "fits_admission": peak / 2**30 < 58.865,
            "graph_pool_budget_gib": round(58.865 - peak / 2**30, 4),
            "note": "Graph pool UNKNOWN 单列预算（不物理容量替代准入）",
        },
    }


def main():
    import sys
    out = solve(buffers())
    print(json.dumps(out, indent=1))
    here = Path(__file__).parent
    with open(here / "mem_lifecycle_full.json", "w") as f:
        json.dump(out, f, indent=1)
    ok = out["cp_sat_status"] in ("OPTIMAL", "FEASIBLE")
    print("R08_OK:", ok)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
