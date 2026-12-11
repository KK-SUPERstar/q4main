#!/usr/bin/env python3
"""arch_model_v3.py — B13 v3 联合寻优（新评分口径，2026-12-11 整改第 5/6 条）。

与旧 B13（v2，10000 轮，已冻结）的差别：
  1. **单 token decode 不含 GDN C 级收益**：C 的 T 步循环在普通 decode 下 T=1，
     跨步摊销为 0（见 cfgdn_semantics.json 的判定）。C2 只在 MTP verify 场景计入。
  2. 单 token 与 MTP 两条路径**分别评分**，不混用。
  3. 新增变量：gdn 变体（A/B/B+convscan）、moe 实现（none/M1M2M4）、graph 档、
     资源约束（VGPR/LDS/Scratch 实测表）、MTP 草稿数与接受率、显存余量。
  4. 目标：单 token tok/s 最大化 + MTP 有效吞吐最大化 + 显存峰值最小，输出 Pareto。

所有 tok/s 为**解析模型预测**，launch 4µs 为 UNMEASURED 假设。
"""
import argparse
import json
import os

LAUNCH_US = 4.0
LAYERS = 40
GDN_LAYERS = 30
QSA_LAYERS = 10
HEAD_N = 8
FIXED = {"weight_ms": 3.1376, "elem_ms": 0.300, "other_ms": 0.330}   # 单 token 固定项
MTP_DRAFT_MS = 0.988        # 单草稿完整增量成本（v2 模型，UNMEASURED 参数）
WEIGHT_MS = FIXED["weight_ms"]

# GDN 变体：层内发射数与资源（实测占用）
GDN_VARIANTS = {
    "A":        {"per_layer": 18, "vgpr": 23,  "lds": 1024, "scratch": 0},
    "B32":      {"per_layer": 12, "vgpr": 238, "lds": 1024, "scratch": 0},
    "B16":      {"per_layer": 12, "vgpr": 123, "lds": 1024, "scratch": 0},
    "B+conv":   {"per_layer": 11, "vgpr": 128, "lds": 1280, "scratch": 0},
    "C2_verify": {"per_layer": 11, "vgpr": 30, "lds": 1024, "scratch": 0},
}
MOE_IMPL = {"none": {"launch": 6, "vgpr": 0},
            "fused_M1": {"launch": 2, "vgpr": 45},
            "fused_M4": {"launch": 2, "vgpr": 73}}
GRAPH_SHARE = {"off": 0.0, "v3": 0.40, "v3_opt": 0.60}


def single_token(gdn, moe, graph, qsa_per_layer=25):
    per_layer = GDN_VARIANTS[gdn]["per_layer"]
    n = per_layer * GDN_LAYERS + qsa_per_layer * QSA_LAYERS + HEAD_N
    n += (MOE_IMPL[moe]["launch"] - 6) * LAYERS      # MoE 6->2 的减量
    per_us = LAUNCH_US * (1.0 - GRAPH_SHARE[graph])
    launch_ms = n * per_us / 1000.0
    total = launch_ms + FIXED["weight_ms"] + FIXED["elem_ms"] + FIXED["other_ms"]
    return {"launches": n, "per_us": round(per_us, 3), "launch_ms": round(launch_ms, 4),
            "total_ms": round(total, 4), "tok_s": round(1000.0 / total, 2)}


def mtp_step(gdn_verify, drafts, accept, moe, graph, qsa_per_layer=25):
    """MTP 步：k 个草稿 + 一次 verify（T=k+1 个已知 token，批量前向）。

    【2026-12-11 二次修正】E[N] = Σ_{i=0..k} a^i（几何和，不是 1+a·k）。
    verify 的 GDN 发射：批量算子 300 + conv 30 + scan（有 C=30 / 无 C=30T）。
    权威模型见 mtp_model_v3.py；本函数仅供 arch_v3.json 的 mtp 段续算。
    """
    T = drafts + 1
    gdn_n = 300 + 30 + (30 if gdn_verify == "C2_verify" else 30 * T)
    qsa_n = qsa_per_layer * QSA_LAYERS        # 批量：不随 T 线性增长
    moe_n = MOE_IMPL[moe]["launch"] * LAYERS * 1  # 批量
    head_n = HEAD_N
    n = gdn_n + qsa_n + moe_n + head_n
    per_us = LAUNCH_US * (1.0 - GRAPH_SHARE[graph])
    launch_ms = n * per_us / 1000.0
    verify_ms = launch_ms + WEIGHT_MS + FIXED["elem_ms"] * T + FIXED["other_ms"]
    step_ms = verify_ms + MTP_DRAFT_MS * drafts
    produced = sum(accept ** i for i in range(drafts + 1))   # 几何和（修正）
    return {"T": T, "launches": n, "verify_ms": round(verify_ms, 3),
            "step_ms": round(step_ms, 3), "produced": round(produced, 4),
            "tok_s": round(produced * 1000.0 / step_ms, 2),
            "break_even_accept": round(MTP_DRAFT_MS * drafts / verify_ms, 4),
            "superseded_by": "mtp_model_v3.py"}


def run_optuna(trials, seed=20261211):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(t):
        gdn = t.suggest_categorical("gdn", list(GDN_VARIANTS))
        moe = t.suggest_categorical("moe", list(MOE_IMPL))
        graph = t.suggest_categorical("graph", list(GRAPH_SHARE))
        qsa = t.suggest_int("qsa_per_layer", 18, 25)
        r = single_token(gdn, moe, graph, qsa)
        # 资源约束：VGPR<=256、LDS<=64KiB、scratch 访问=0
        v = GDN_VARIANTS[gdn]
        if v["vgpr"] > 256 or v["lds"] > 65536 or v["scratch"] > 0:
            raise optuna.TrialPruned()
        t.set_user_attr("single_tok_s", r["tok_s"])
        return r["tok_s"]

    st = optuna.create_study(direction="maximize",
                             sampler=optuna.samplers.TPESampler(seed=seed))
    st.optimize(objective, n_trials=trials)
    best = st.best_trial
    return {"n_trials": trials, "best_value": round(best.value, 2),
            "best_params": best.params,
            "top5": [{"value": round(x.value, 2), "params": x.params}
                     for x in st.trials if x.value is not None][:5]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=600)
    ap.add_argument("--out", default="acceptance/perfsim/arch_v3.json")
    a = ap.parse_args()

    rows = []
    for gdn in ("A", "B32", "B16", "B+conv"):
        for graph in ("off", "v3"):
            for moe in ("none", "fused_M4"):
                r = single_token(gdn, moe, graph)
                rows.append({"gdn": gdn, "graph": graph, "moe": moe, **r})
    rows.sort(key=lambda x: -x["tok_s"])

    mtp = []
    for k in (1, 2, 3, 4):
        for acc in (0.5, 0.7):
            m = mtp_step("C2_verify", k, acc, "fused_M4", "v3")
            mtp.append({"drafts": k, "accept": acc, **m})

    res = {
        "note": "解析预测；launch 4us UNMEASURED；单 token 不含 GDN C 级跨步收益",
        "frozen_previous": {"model": "b13_study_v2.db", "trials": 10000,
                            "best_tok_s": 127.45,
                            "status": "已冻结，不再作为新生产代码的性能预测"},
        "single_token_top": rows[:8],
        "single_token_best": rows[0],
        "mtp": mtp,
        "optuna": run_optuna(a.trials),
    }
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)

    print("== 单 token decode（不含 C 级跨步）==")
    for r in rows[:8]:
        print(f"  gdn={r['gdn']:8s} graph={r['graph']:3s} moe={r['moe']:9s} "
              f"n={r['launches']:4d} total={r['total_ms']:.3f}ms -> {r['tok_s']:.2f} tok/s")
    print("== MTP 路径（C2 在 verify 内生效）==")
    for m in mtp:
        print(f"  k={m['drafts']} a={m['accept']:.1f} T={m['T']} n={m['launches']:4d} "
              f"step={m['step_ms']:.3f}ms 产出={m['produced']} -> {m['tok_s']:.2f} tok/s "
              f"(盈亏 a*={m['break_even_accept']})")
    print("== Optuna v3 ==", res["optuna"]["best_value"], res["optuna"]["best_params"])


if __name__ == "__main__":
    main()
