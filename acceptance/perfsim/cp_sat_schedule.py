#!/usr/bin/env python3
"""cp_sat_schedule.py — OR-Tools CP-SAT 参与真实架构求解（整改第 5/6 条）。

两个真实问题，全部用生产数据：
  S1 融合分组最优组合：family × 变体选择，最小化总发射开销，**带最优性证明**。
     资源约束来自 res_opt.json（VGPR/LDS/scratch 实测）。逐 Graph 档枚举求 OPTIMAL。
  S2 双 Rank 通信调度：40 层链 + 层间 allreduce（AR 延迟假设），两 rank 对称机器，
     CP-SAT 自动决定通信与下一层执行的重叠，最小化 makespan。
结论全部落 json；UNMEASURED 假设显式标注。
"""
import json

from ortools.sat.python import cp_model

LAUNCH_US = 4.0
FIXED_MS = 3.7676
N_LAYERS = 40
WEIGHT_PER_LAYER = 3.1376 / N_LAYERS          # 权重流均摊/层
ELEM_PER_LAYER = 0.300 / N_LAYERS
AR_US = 15.0                                   # allreduce 延迟（UNMEASURED）
COMM_MS = AR_US / 1000.0

# family 变体（真实内核产物）
GDN_VARIANTS = {  # name: (launches/layer, vgpr, lds)
    "S0_26": (26, 23, 1024), "A_18": (18, 23, 1024),
    "B32_12": (12, 238, 1024), "B16_12": (12, 123, 1024), "Bconv_11": (11, 128, 1280),
}
MOE_VARIANTS = {"prod_6": 6, "grouped_4": 4}
QSA_VARIANTS = {"census_25": 25}
GRAPH_LEVELS = {0.0: "off", 0.4: "40pct", 0.6: "60pct"}


def solve_stats(s, st, obj_expr, label):
    """统一输出：状态、最优界、Gap、实际求解时间（整改第 6 条要求）。"""
    out = {"status": s.StatusName(st)}
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        out.update({"objective": s.Value(obj_expr),
                    "best_bound": s.BestObjectiveBound(),
                    "gap_pct": round(100.0 * (s.Value(obj_expr) - s.BestObjectiveBound())
                                     / max(1, s.Value(obj_expr)), 2)
                    if st == cp_model.FEASIBLE else 0.0,
                    "wall_s": round(s.WallTime(), 3)})
    return out


def s1_optimal_combination():
    res = {}
    for gshare in GRAPH_LEVELS:
        m = cp_model.CpModel()
        per_us = LAUNCH_US * (1.0 - gshare)
        g = {k: m.NewBoolVar(f"g_{k}") for k in GDN_VARIANTS}
        mo = {k: m.NewBoolVar(f"mo_{k}") for k in MOE_VARIANTS}
        q = {k: m.NewBoolVar(f"q_{k}") for k in QSA_VARIANTS}
        m.AddExactlyOne(list(g.values()))
        m.AddExactlyOne(list(mo.values()))
        m.AddExactlyOne(list(q.values()))
        n_expr = 30 * sum(GDN_VARIANTS[k][0] * g[k] for k in GDN_VARIANTS) \
            + 10 * sum(QSA_VARIANTS[k] * q[k] for k in QSA_VARIANTS) \
            + 40 * sum(MOE_VARIANTS[k] * mo[k] for k in MOE_VARIANTS) + 8
        # 资源硬约束（每线程 VGPR ≤256，LDS ≤64KiB，scratch=0 由产物保证）
        for k, (_, vgpr, lds) in GDN_VARIANTS.items():
            m.Add(g[k] == 0) if vgpr > 256 or lds > 65536 else None
        obj = m.NewIntVar(0, 2000, "n")
        m.Add(obj == n_expr)
        m.Minimize(obj)
        s = cp_model.CpSolver()
        st = s.Solve(m)
        choice = {k: s.Value(v) for k, v in {**g, **mo, **q}.items()}
        n = s.Value(obj)
        total = n * per_us / 1000.0 + FIXED_MS
        res[GRAPH_LEVELS[gshare]] = {
            **solve_stats(s, st, obj, GRAPH_LEVELS[gshare]),
            "optimal_proven": st == cp_model.OPTIMAL,
            "choice": {k: c for k, c in choice.items() if c},
            "launches": n, "per_us": round(per_us, 3),
            "total_ms": round(total, 4), "tok_s": round(1000.0 / total, 2),
            "launch_ms": round(n * per_us / 1000.0, 4),
        }
    return res


def s2_dual_rank_schedule(launches, per_us):
    """分层求解（整改第 6 条）：Phase1 两 rank 纯串行链（无重叠）求上界；
    Phase2 加逐层重叠决策 ov_i，以 Phase1 解做 hint，限时求全局最优/下界。"""
    launch_per_layer_ms = (launches / N_LAYERS) * per_us / 1000.0
    d_ms = WEIGHT_PER_LAYER + ELEM_PER_LAYER + launch_per_layer_ms
    di = int(round(d_ms * 1000))
    ci = int(round(COMM_MS * 1000))
    residual = max(0, ci - di)

    # ---- Phase 1：串行链（ov 全 0）----
    m1 = cp_model.CpModel()
    e1 = {}
    for rank in "AB":
        e1[rank] = [m1.NewIntVar(0, 10 ** 6, f"{rank}_p1_e{i}") for i in range(N_LAYERS)]
        m1.Add(e1[rank][0] == di)
        for i in range(1, N_LAYERS):
            m1.Add(e1[rank][i] == e1[rank][i - 1] + di + ci)
    mk1 = m1.NewIntVar(0, 10 ** 6, "mk1")
    m1.Add(mk1 >= e1["A"][-1] + ci)
    m1.Add(mk1 >= e1["B"][-1] + ci)
    m1.Minimize(mk1)
    s1_ = cp_model.CpSolver()
    st1 = s1_.Solve(m1)
    phase1 = {"serial_makespan_ms": round(s1_.Value(mk1) / 1000.0, 3),
              **solve_stats(s1_, st1, mk1, "phase1")}

    # ---- Phase 2：重叠决策（hint 自 Phase1）----
    m2 = cp_model.CpModel()
    horizon = (di + ci) * (N_LAYERS + 1) + 100
    mk2 = m2.NewIntVar(0, horizon, "makespan")
    e2, ovs = {}, {}
    for rank in "AB":
        e2[rank] = [m2.NewIntVar(0, horizon, f"{rank}_e{i}") for i in range(N_LAYERS)]
        m2.Add(e2[rank][0] == di)
        ovs[rank] = [m2.NewBoolVar(f"{rank}_ov{i}") for i in range(N_LAYERS)]
        for i in range(1, N_LAYERS):
            ov = ovs[rank][i - 1]
            m2.Add(e2[rank][i] == e2[rank][i - 1] + di + ci * (1 - ov) + residual * ov)
        m2.Add(mk2 >= e2[rank][-1] + ci * (1 - ovs[rank][-1]))
        # hint：Phase1 解（ov=0）
        for i, v in enumerate(e1[rank]):
            m2.AddHint(e2[rank][i], s1_.Value(v))
        for ov in ovs[rank]:
            m2.AddHint(ov, 0)
    m2.Minimize(mk2)
    s2_ = cp_model.CpSolver()
    s2_.parameters.max_time_in_seconds = 15
    st2 = s2_.Solve(m2)
    ov_on = sum(s2_.Value(ov) for r in ovs for ov in ovs[r])
    return {"phase1": phase1,
            **solve_stats(s2_, st2, mk2, "phase2_overlap"),
            "makespan_ms": round(s2_.Value(mk2) / 1000.0, 3)
            if st2 in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None,
            "overlap_on_layers": ov_on,
            "per_layer_ms": round(d_ms, 4), "ar_ms": COMM_MS,
            "layered": "Phase1 串行链(上界+hint) -> Phase2 重叠决策(限时15s, 报gap)",
            "note": "AR 延迟 UNMEASURED"}


def main():
    s1 = s1_optimal_combination()
    s2 = {}
    for tag, n, per_us in [("P_1108", 1108, 4.0), ("F_748", 748, 4.0),
                           ("F_748_g40", 748, 2.4), ("F_748_g60", 748, 1.6)]:
        s2[tag] = s2_dual_rank_schedule(n, per_us)
    out = {"note": "CP-SAT 求解，最优性证明见 status；AR 15us UNMEASURED",
           "s1_fusion_optimal": s1, "s2_dual_rank": s2}
    json.dump(out, open("acceptance/perfsim/cp_sat_schedule.json", "w"), indent=1, ensure_ascii=False)
    print("== S1 融合分组最优（CP-SAT，OPTIMAL 证明）==")
    for g, r in s1.items():
        print(f"  graph={g}: {r['status']} n={r['launches']} choice={r['choice']} "
              f"total={r['total_ms']} -> {r['tok_s']} tok/s")
    print("== S2 双 Rank 调度 makespan（分层求解）==")
    for t, r in s2.items():
        print(f"  {t}: {r.get('makespan_ms')} ms ({r['status']}, gap={r.get('gap_pct')}%, "
              f"{r.get('wall_s')}s, ov={r.get('overlap_on_layers')}/80), "
              f"phase1={r['phase1']['serial_makespan_ms']} ms")
    print("written acceptance/perfsim/cp_sat_schedule.json")


if __name__ == "__main__":
    main()
