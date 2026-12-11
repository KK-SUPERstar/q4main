#!/usr/bin/env python3
"""joint_search_v3.py — P3 联合寻优（整改第 7 条）：B13 v3 三基线口径 + 修正 MTP 公式。

设计变量（TPE 寻优）：gdn 变体、moe 变体、graph 档、qsa 每层发射。
场景变量（不寻优，栅格鲁棒）：draft_ms ∈ {0.3,0.5,0.7}、accept ∈ {0.5,0.7,0.9}。
目标 = 9 场景栅格上 max(单 token, 最优 k 的 MTP) 的均值（另报最差场景）。
E[N]=Σa^i。launch 4µs 与 graph 折扣 UNMEASURED。
"""
import json

import optuna

LAUNCH_US = 4.0
FIXED = {"weight_ms": 3.1376, "elem_ms": 0.300, "other_ms": 0.330}
GDN_VARIANTS = {"S0_26": 26, "A_18": 18, "B32_12": 12, "B16_12": 12, "Bconv_11": 11}
MOE_VARIANTS = {"prod_6": 6, "grouped_4": 4}
GRAPH_SHARE = {"off": 0.0, "40pct": 0.4, "60pct": 0.6}
DRAFTS = (0.3, 0.5, 0.7)
ACCEPTS = (0.5, 0.7, 0.9)


def en(a, k):
    return sum(a ** i for i in range(k + 1))


def single(gdn, moe, graph, qsa):
    n = GDN_VARIANTS[gdn] * 30 + qsa * 10 + MOE_VARIANTS[moe] * 40 + 8
    per_us = LAUNCH_US * (1.0 - GRAPH_SHARE[graph])
    total = n * per_us / 1000.0 + FIXED["weight_ms"] + FIXED["elem_ms"] + FIXED["other_ms"]
    return 1000.0 / total


def mtp_best(moe, graph, qsa, draft_ms, accept):
    """verify 批量模型（mtp_model_v3 同口径）：GDN 360 发射+批量前向；k=1..4。"""
    best = 0.0
    for k in (1, 2, 3, 4):
        T = k + 1
        n = 360 + qsa * 10 + MOE_VARIANTS[moe] * 40 + 8
        per_us = LAUNCH_US * (1.0 - GRAPH_SHARE[graph])
        step = n * per_us / 1000.0 + FIXED["weight_ms"] + FIXED["elem_ms"] * T \
            + FIXED["other_ms"] + k * draft_ms
        best = max(best, en(accept, k) * 1000.0 / step)
    return best


def scenario_table(gdn, moe, graph, qsa_per_layer):
    rows = []
    scores = []
    qsa = qsa_per_layer
    for d in DRAFTS:
        for a in ACCEPTS:
            s = single(gdn, moe, graph, qsa)
            m = mtp_best(moe, graph, qsa, d, a)
            score = max(s, m)
            scores.append(score)
            rows.append({"draft_ms": d, "accept": a, "single": round(s, 2),
                         "mtp": round(m, 2), "score": round(score, 2)})
    return rows, sum(scores) / len(scores), min(scores)


def main():
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(t):
        gdn = t.suggest_categorical("gdn", list(GDN_VARIANTS))
        moe = t.suggest_categorical("moe", list(MOE_VARIANTS))
        graph = t.suggest_categorical("graph", list(GRAPH_SHARE))
        qsa = t.suggest_int("qsa_per_layer", 20, 26)
        _, mean_s, _ = scenario_table(gdn, moe, graph, qsa)
        return mean_s

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=20261211))
    study.optimize(objective, n_trials=400)
    b = study.best_trial
    rows, mean_s, worst_s = scenario_table(**b.params)
    cross = {
        "P_wired_1108": round(1000.0 / (1108 * 4.0 / 1000.0 + 3.7676), 2),
        "F_748_graph_off": round(1000.0 / (748 * 4.0 / 1000.0 + 3.7676), 2),
        "F_748_graph_40": round(1000.0 / (748 * 2.4 / 1000.0 + 3.7676), 2),
        "F_748_graph_60": round(1000.0 / (748 * 1.6 / 1000.0 + 3.7676), 2),
        "cp_sat_optimal_n": 748,
    }
    out = {
        "note": "设计变量 TPE 寻优；场景变量栅格鲁棒(9档)；目标=栅格均值；E[N]=Σa^i",
        "n_trials": 400,
        "best_params": b.params,
        "mean_over_scenarios": round(mean_s, 2),
        "worst_scenario": round(worst_s, 2),
        "best_scenario_table": rows,
        "cross_check": cross,
        "top5_designs": [{"params": x.params, "mean": round(x.value, 2)}
                         for x in sorted([t for t in study.trials if t.value is not None],
                                         key=lambda t: -t.value)[:5]],
    }
    json.dump(out, open("acceptance/perfsim/arch_v3_joint.json", "w"), indent=1, ensure_ascii=False)
    print(f"joint best design = {b.params}  mean={round(mean_s,2)} worst={round(worst_s,2)}")
    print("scenario table (best design):")
    for r in rows:
        print(f"  draft={r['draft_ms']} a={r['accept']}: single={r['single']} "
              f"mtp={r['mtp']} score={r['score']}")
    print("top5 designs:", [(x["params"], x["mean"]) for x in out["top5_designs"]])
    print("cross_check:", cross)
    print("written acceptance/perfsim/arch_v3_joint.json")


if __name__ == "__main__":
    main()
