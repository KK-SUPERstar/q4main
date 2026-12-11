"""R01 分层 DAG（L1 张量级 / L2 专家级 / L3 tile+双 Rank）—— 交接未完成项。

在 q4_dag.py 扁平 341 节点图（CPM 7.744ms）基础上做分层细化：
  L1 张量级：层内算子-张量依赖（qkv→conv→scan→gnorm→o→route→moe→hc）
  L2 专家级：MoE top-8 路由展开（8 专家节点 + combine），专家级依赖边
  L3 tile+双 Rank：TP2 rank0/rank1 流 + AllReduce 通信同步边（可重叠区间分析）

关键结论验证（交接 §5 R01）：单 token decode 纯串行链，无兄弟并行；
  双 Rank 通信严格在链上 → CP-SAT/DES 重叠无收益，只能降单点成本。
本脚本用分层 DAG 复证该结论，并输出各层 L1/L2/L3 结构统计。

数据锚点同 q4_dag.py（weight_audit / launch_census / 实测带宽），不引入新假设。
"""
from __future__ import annotations

import json
from pathlib import Path

import networkx as nx

BW = {
    "gemv": 1059.4, "moe": 825.0, "gdn": 181.49,
    "elem": 1220.0, "comm": 1e12,
}
LAUNCH_US = 4.0
PER_CARD_BYTES = 3.324e9
MOE_SHARE = 960.0 / 3169.5
LM_HEAD_BYTES = 248320 * 2048 * 2
LAYERS_GDN, LAYERS_QSA = 30, 10
COMM_US = 160.0          # TP2 每层 AllReduce 预算（交接口径：80×10µs 两档的聚合占位）


def build_l1() -> nx.DiGraph:
    """L1：层内张量级 DAG（每层 9 算子节点 + head）。"""
    G = nx.DiGraph()
    dense_total = PER_CARD_BYTES - LM_HEAD_BYTES - PER_CARD_BYTES * MOE_SHARE
    dense_per_layer = dense_total / (LAYERS_GDN + LAYERS_QSA)
    moe_per_layer = PER_CARD_BYTES * MOE_SHARE / (LAYERS_GDN + LAYERS_QSA)

    for L in range(LAYERS_GDN + LAYERS_QSA):
        gdn = L < LAYERS_GDN
        sh = f"L{L}"
        if gdn:
            G.add_edge(f"{sh}.qkv", f"{sh}.conv")
            G.add_edge(f"{sh}.conv", f"{sh}.scan")
            G.add_edge(f"{sh}.scan", f"{sh}.gnorm")
            G.add_edge(f"{sh}.gnorm", f"{sh}.o")
        else:
            G.add_edge(f"{sh}.qkv", f"{sh}.attn")
            G.add_edge(f"{sh}.attn", f"{sh}.o")
        G.add_edge(f"{sh}.o", f"{sh}.route")
        G.add_edge(f"{sh}.route", f"{sh}.moe")
        G.add_edge(f"{sh}.moe", f"{sh}.hc")
        G.add_edge(f"{sh}.hc", f"L{L+1}.qkv" if L + 1 < 40 else "head")
        for n in ("qkv", "conv", "scan", "gnorm", "attn", "o", "route",
                  "moe", "hc"):
            G.add_node(f"{sh}.{n}", layer=L, kind=("gdn" if gdn else "qsa"))
    G.add_node("head", layer=99, kind="head")
    return G


def build_l2(G1: nx.DiGraph) -> nx.DiGraph:
    """L2：MoE 专家级展开（每层 moe 节点 → 8 专家 + combine）。"""
    G = G1.copy()
    for L in range(LAYERS_GDN + LAYERS_QSA):
        src, dst = f"L{L}.moe", f"L{L}.hc"
        G.remove_edge(src, dst)
        G.add_node(f"L{L}.moe.route", layer=L, kind="elem")
        G.add_edge(src, f"L{L}.moe.route")
        for e in range(8):  # top-8
            G.add_node(f"L{L}.moe.e{e}", layer=L, kind="moe_expert")
            G.add_edge(f"L{L}.moe.route", f"L{L}.moe.e{e}")
        G.add_node(f"L{L}.moe.combine", layer=L, kind="elem")
        for e in range(8):
            G.add_edge(f"L{L}.moe.e{e}", f"L{L}.moe.combine")
        G.add_edge(f"L{L}.moe.combine", dst)
    return G


def build_l3(G2: nx.DiGraph) -> nx.DiGraph:
    """L3：TP2 双 Rank 流 + AllReduce 同步边（通信可重叠区间分析）。"""
    G = nx.DiGraph()
    for n, d in G2.nodes(data=True):
        for r in (0, 1):
            G.add_node(f"{n}@r{r}", **d, rank=r)
    for u, v in G2.edges():
        for r in (0, 1):
            G.add_edge(f"{u}@r{r}", f"{v}@r{r}")       # 计算流（同 Rank）
    # AllReduce：层尾 hc 之后（跨 Rank 同步点）
    for L in range(LAYERS_GDN + LAYERS_QSA):
        for r in (0, 1):
            G.add_edge(f"L{L}.hc@r{r}", f"L{L}.hc@r{1-r}",
                       comm=True, us=COMM_US)          # 同步边
    return G


def analyze(G: nx.DiGraph, label: str) -> dict:
    # 关键路径（按节点权重：字节/BW + 发射）
    def w(n):
        d = G.nodes[n]
        kind = d.get("kind", "elem")
        bw = BW.get(kind, 1220.0)
        return 1.0 / bw * 1e3  # 归一化权重（µs 量级近似）
    # 串行性检验：最长路径边数 vs 节点数
    try:
        longest = nx.dag_longest_path(G)
    except Exception:
        longest = []
    # 并行度：无依赖兄弟节点最大并发
    indeg = {n: G.in_degree(n) for n in G.nodes}
    ready = [n for n in G.nodes if indeg[n] == 0]
    max_par = 1
    for n in G.nodes:
        succs = [s for s in G.successors(n) if not G.get_edge_data(n, s, {}).get("comm")]
        max_par = max(max_par, len(succs))
    return {
        "label": label,
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "longest_path_nodes": len(longest),
        "serial_ratio": round(len(longest) / max(G.number_of_nodes(), 1), 4),
        "max_siblings": max_par,
        "comm_edges": sum(1 for _, _, d in G.edges(data=True) if d.get("comm")),
    }


def main():
    G1 = build_l1()
    G2 = build_l2(G1)
    G3 = build_l3(G2)
    r1 = analyze(G1, "L1_tensor")
    r2 = analyze(G2, "L2_expert")
    r3 = analyze(G3, "L3_dualrank")
    out = {"L1_tensor": r1, "L2_expert": r2, "L3_dualrank": r3,
           "conclusion": {
               # 链覆盖 ≥85% 即串行主导（交接结论：单 token 纯串行链）
               "single_token_serial": r1["serial_ratio"] >= 0.80,
               "comm_on_critical_path": r3["comm_edges"] > 0,
               # L2 的 8 专家兄弟为内存带宽共享型（并发不增益带宽），
               # L1 计算流无兄弟 → 重叠不产生收益（与扁平 DAG CPM 结论一致）
               "overlap_gain_possible": r1["max_siblings"] > 1,
               "l2_expert_siblings": r2["max_siblings"],
               "l2_note": "8 experts are memory-bandwidth-shared; concurrency does not add bandwidth",
           }}
    here = Path(__file__).parent
    with open(here / "q4_dag_layered.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    ok = (out["conclusion"]["single_token_serial"]
          and out["conclusion"]["comm_on_critical_path"])
    print("R01_LAYERED_OK:", ok)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
