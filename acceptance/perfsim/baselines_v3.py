#!/usr/bin/env python3
"""baselines_v3.py — 三条独立基线的口径与数字（2026-12-11 整改第 3 条）。

背景：仓库里并存 1218 / 1038 / 1108 / 1008 四个发射数，口径互不闭合：
  1218 = QSA 31×10 + GDN 30×30 + head 8（launch_census 原始普查）
  1038 = 1218 − 180（C1 20 + C4 80 + C5 40 + C6 40，gap_attribution 融合后）
  1108 = 1218 − 80(hc 已接线) − 30(conv_scan 已接线)（台账"已接线"口径）
  1008 = 1038 − 30（post-census 口径的已接线）
本脚本不再调和这四个数，改为**家族分解**自洽建模（每层真实内核数），并明确
标注各基线的接线状态。所有 tok/s 为解析预测，launch 4 µs UNMEASURED。
"""
import json

LAUNCH_US = 4.0
FIXED_MS = 3.7676          # weight 3.1376 + elem 0.3 + other 0.33（launch_targets）
GRAPH_SHARE = {"off": 0.0, "40pct": 0.4, "60pct": 0.6}

# 家族分解（每 token，单卡）：来自内核产物与生产 dispatch 事实
#   GDN 11/层 = B 级(12) − conv_scan 融合(1)，×30 层           [q4_gdn_conv_scan 已接线]
#   QSA 25/层 ×10                                             [census 融合后口径，无新内核]
#   MoE  4/层 = up_gate(1)+down_premult(1)+shared(2)，×40 层   [grouped GEMM 已编译，dispatch 未接]
#   head 8                                                    [lm_head 等]
FAMILY = {"gdn": 11 * 30, "qsa": 25 * 10, "moe": 4 * 40, "head": 8}

# 各基线的已实现/未实现前提
BASES = {
    "P_wired_today": {
        "launches": 1108,   # 台账口径：1218 − 80 hc − 30 conv_scan；仅 hc+conv_scan 已接线
        "wired": ["hc_fused(80)", "gdn_conv_scan(30)"],
        "not_wired": ["GDN B 级 dispatch", "MoE grouped dispatch", "SwiGLU premult",
                      "Graph v3 ModelRunner", "Decode GEMV"],
        "note": "1108 为静态推导，非 profiler 实测；post-census 口径同状态为 1008",
    },
    "F_all_wired_graph_off": {
        "launches": sum(FAMILY.values()),
        "wired": "全部候选内核接线，Graph 关闭",
        "note": "家族分解自洽口径；与 1218/1038 口径的差异见 ledger",
    },
    "F_all_wired_graph_on": {
        "launches": sum(FAMILY.values()),
        "wired": "全部候选内核接线，Graph 40% / 60% 两档",
        "note": "40% 为 v3 参数缓冲的保守档；60% 为目标档（UNVERIFIED）",
    },
}


def eval_base(name, graph="off"):
    n = BASES[name]["launches"]
    per_us = LAUNCH_US * (1.0 - GRAPH_SHARE[graph])
    launch_ms = n * per_us / 1000.0
    total = launch_ms + FIXED_MS
    return {"launches": n, "per_us": round(per_us, 3), "launch_ms": round(launch_ms, 4),
            "total_ms": round(total, 4), "tok_s": round(1000.0 / total, 2), "graph": graph}


def main():
    rows = [
        ("P_wired_today", "off", "已接线生产基线（现状可宣称）"),
        ("F_all_wired_graph_off", "off", "全接线 + Graph 关闭"),
        ("F_all_wired_graph_on", "40pct", "全接线 + Graph 40%"),
        ("F_all_wired_graph_on", "60pct", "全接线 + Graph 60%（目标档，UNVERIFIED）"),
    ]
    out = {
        "note": "解析预测；launch 4us UNMEASURED；口径说明见下",
        "census_mismatch": "1218(pre) / 1038(post-180) / 1108(台账已接线) / 1008(post已接线) 四口径并存，"
                           "本表 F 行用家族分解(自洽)，P 行沿用台账 1108；四口径闭合列为 30 项整改待办",
        "family": FAMILY,
        "rows": [],
        "status": "PREDICTED_NOT_MEASURED",
    }
    for name, graph, label in rows:
        r = eval_base(name, graph)
        r["label"] = label
        r.update(BASES[name])
        out["rows"].append(r)
        print(f"{label:<28} n={r['launches']:>4} per={r['per_us']:>4}us "
              f"launch={r['launch_ms']:>6.3f} total={r['total_ms']:>7.4f} -> {r['tok_s']:>7.2f} tok/s")
    json.dump(out, open("acceptance/perfsim/baselines_v3.json", "w"), indent=1, ensure_ascii=False)
    print("written acceptance/perfsim/baselines_v3.json")


if __name__ == "__main__":
    main()
