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
            "status": s.StatusName(st), "optimal_proven": st == cp_model.OPTIMAL,
            "choice": {k: c for k, c in choice.items() if c},
            "launches": n, "per_us": round(per_us, 3),
            "total_ms": round(total, 4), "tok_s": round(1000.0 / total, 2),
            "launch_ms": round(n * per_us / 1000.0, 4),
        }
    return res


def s2_dual_rank_schedule(launches, per_us):
    """两 rank 40 层链 + 层间 AR；每层 AR 可选重叠（ov_i），CP-SAT 最小化 makespan。
    重叠语义：AR 与下一层权重流并发，残余暴露 = max(0, AR − 下一层时长)。"""
    launch_per_layer_ms = (launches / N_LAYERS) * per_us / 1000.0
    d_ms = WEIGHT_PER_LAYER + ELEM_PER_LAYER + launch_per_layer_ms
    di = int(round(d_ms * 1000))
    ci = int(round(COMM_MS * 1000))
    m = cp_model.CpModel()
    horizon = (di + ci) * (N_LAYERS + 1) * 2 + 100
    mk = m.NewIntVar(0, horizon, "makespan")
    for rank in "AB":
        e = [m.NewIntVar(0, horizon, f"{rank}_e{i}") for i in range(N_LAYERS)]
        m.Add(e[0] == di)
        for i in range(1, N_LAYERS):
            ov = m.NewBoolVar(f"{rank}_ov{i - 1}")
            # 串行：+ci；重叠：仅暴露 max(0, ci−di) 残余
            residual = max(0, ci - di)
            m.Add(e[i] == e[i - 1] + di + ci * (1 - ov) + residual * ov)
        ov_last = m.NewBoolVar(f"{rank}_ov{39}")
        m.Add(mk >= e[-1] + ci * (1 - ov_last))
    m.Minimize(mk)
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = 30
    st = s.Solve(m)
    return {"status": s.StatusName(st), "makespan_ms": round(s.Value(mk) / 1000.0, 3),
            "per_layer_ms": round(d_ms, 4), "ar_ms": COMM_MS,
            "note": "AR 延迟 UNMEASURED；comm 与下一层重叠由求解器逐层决策（OV 全开=重叠最优）"}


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
    print("== S2 双 Rank 调度 makespan ==")
    for t, r in s2.items():
        print(f"  {t}: {r['makespan_ms']} ms ({r['status']}), 每层 {r['per_layer_ms']} ms")
    print("written acceptance/perfsim/cp_sat_schedule.json")


if __name__ == "__main__":
    main()
