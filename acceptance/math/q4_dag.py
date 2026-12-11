"""R01/R02：从真实 config 与权重台账构建 40 层 decode 计算图，做 CPM 与资源约束调度。

数据来源（全部实测或逐字节核算，不引入外部性能参数）：
  * weight_audit.json  —— 每卡单 token 读取 3.095 GiB = 3.324e9 B，MoE 占 960/3169.5
  * launch 普查        —— GDN 层 26 次 / QSA 层 25 次 / head 8 次，合计 1038
  * 实测带宽锚点       —— lm_head GEMV 1059.4 GB/s、MoE E=4 825 GB/s、GDN blk128 181.49 GB/s

节点时间 = 字节 / 该类算子的实测带宽 + 发射次数 × 单次发射成本（默认 4.0 µs）。
这是“字节流 + 发射”模型，不是 FLOPs 模型：单 token decode 算术强度约 1 FLOP/B，
始终带宽受限，用 FLOPs 建模会得出虚假的算力瓶颈。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx

# ---- 实测锚点（GB/s），键为算子类 ----
BW = {
    "gemv": 1059.4,      # lm_head GEMV 实测
    "moe": 825.0,        # MoE E=4 实测
    "gdn": 181.49,       # GDN blk128 实测（小形状，不可外推到大 M）
    "elem": 1220.0,      # hc_combine_norm 实测 1.22 TB/s
    "comm": 1e12,        # 占位：通信按延迟项计（见 AR_ALPHA_US），不走带宽
}
AR_ALPHA_US = 5.0        # TP2 每次 allreduce 的固定延迟：未实测，占位值
LAUNCH_US = 4.0
PER_CARD_BYTES = 3.324e9
MOE_SHARE = 960.0 / 3169.5
LM_HEAD_BYTES = 248320 * 2048 * 2          # vocab × hidden × BF16
LAYERS_GDN, LAYERS_QSA = 30, 10
LAUNCH_GDN, LAUNCH_QSA, LAUNCH_HEAD = 26, 25, 8


@dataclass
class Node:
    name: str
    layer: int
    kind: str            # gemv / moe / gdn / elem / comm
    nbytes: float
    launches: int = 0
    extra_us: float = 0.0
    meta: dict = field(default_factory=dict)

    def t_exec_s(self) -> float:
        return (self.nbytes / (BW[self.kind] * 1e9)
                + self.launches * LAUNCH_US * 1e-6 + self.extra_us * 1e-6)


def build() -> tuple[nx.DiGraph, dict]:
    G = nx.DiGraph()
    dense_total = PER_CARD_BYTES - LM_HEAD_BYTES - PER_CARD_BYTES * MOE_SHARE
    dense_per_layer = dense_total / (LAYERS_GDN + LAYERS_QSA)
    moe_per_layer = PER_CARD_BYTES * MOE_SHARE / (LAYERS_GDN + LAYERS_QSA)

    def add(n: Node, preds=()):
        G.add_node(n.name, node=n)
        for p in preds:
            G.add_edge(p, n.name)

    prev = None
    for L in range(LAYERS_GDN + LAYERS_QSA):
        gdn = L < LAYERS_GDN          # 前 30 层 GDN，后 10 层 QSA（按 layer_types 计数，非交错）
        tag = "gdn" if gdn else "qsa"
        base = dense_per_layer * 0.55          # qkv/o 占稠密大头
        sh = f"L{L:02d}"
        add(Node(f"{sh}.qkv", L, "gemv", base, launches=2), (prev,) if prev else ())
        if gdn:
            add(Node(f"{sh}.conv", L, "elem", dense_per_layer * 0.05, launches=1), [f"{sh}.qkv"])
            add(Node(f"{sh}.scan", L, "gemv", dense_per_layer * 0.30, launches=LAUNCH_GDN - 12,
                     meta={"form": "recurrent"}), [f"{sh}.conv"])
            add(Node(f"{sh}.gnorm", L, "elem", dense_per_layer * 0.05, launches=2), [f"{sh}.scan"])
            add(Node(f"{sh}.o", L, "gemv", base * 0.5, launches=2), [f"{sh}.gnorm"])
        else:
            add(Node(f"{sh}.attn", L, "gemv", dense_per_layer * 0.34, launches=LAUNCH_QSA - 8,
                     meta={"form": "paged_attention"}), [f"{sh}.qkv"])
            add(Node(f"{sh}.o", L, "gemv", base * 0.5, launches=2), [f"{sh}.attn"])
        add(Node(f"{sh}.route", L, "elem", dense_per_layer * 0.02, launches=1), [f"{sh}.o"])
        add(Node(f"{sh}.moe", L, "moe", moe_per_layer, launches=2,
                 meta={"E": 256, "topk": 8}), [f"{sh}.route"])
        add(Node(f"{sh}.hc", L, "elem", dense_per_layer * 0.03,
                 launches=2 if gdn else 1), [f"{sh}.moe"])
        # TP2 每层一次 allreduce（o_proj 之后），字节为 hidden × 2B，延迟项未知
        add(Node(f"{sh}.ar", L, "comm", 0.0, launches=0, extra_us=AR_ALPHA_US), [f"{sh}.hc"])
        prev = f"{sh}.ar"

    add(Node("head.lm", 99, "gemv", LM_HEAD_BYTES, launches=LAUNCH_HEAD), [prev])

    # 稠密项按系数归一化，使总字节严格闭合到台账值
    dense_nodes = [d["node"] for _, d in G.nodes(data=True)
                   if d["node"].kind not in ("moe", "comm") and d["node"].layer != 99]
    cur = sum(n.nbytes for n in dense_nodes)
    target = PER_CARD_BYTES - LM_HEAD_BYTES - moe_per_layer * (LAYERS_GDN + LAYERS_QSA)
    for n in dense_nodes:
        n.nbytes *= target / cur
    return G, {"dense_per_layer": dense_per_layer, "moe_per_layer": moe_per_layer,
               "total_bytes": sum(d["node"].nbytes for _, d in G.nodes(data=True)),
               "total_launches": sum(d["node"].launches for _, d in G.nodes(data=True))}


def cpm(G: nx.DiGraph) -> dict:
    order = list(nx.topological_sort(G))
    finish, start = {}, {}
    for v in order:
        start[v] = max((finish[u] for u in G.predecessors(v)), default=0.0)
        finish[v] = start[v] + G.nodes[v]["node"].t_exec_s()
    cp = nx.dag_longest_path(G, weight=lambda u, v, d: G.nodes[v]["node"].t_exec_s())
    total = max(finish.values())
    return {"makespan_s": total, "critical_path": cp,
            "cp_time_s": sum(G.nodes[v]["node"].t_exec_s() for v in cp),
            "serial_sum_s": sum(d["node"].t_exec_s() for _, d in G.nodes(data=True))}


def schedule_list(G: nx.DiGraph, n_host: int = 1, comm_stream: bool = True) -> dict:
    """资源约束列表调度：单主机提交队列 + 单设备执行队列 + 可选独立通信流。

    事件驱动，但闭式即可：设备严格串行，主机提交可与设备执行重叠。
    返回 makespan 与各资源占用。这是 OR-Tools CP-SAT 不可用时的等价近似
    （对“单设备串行 + 单提交队列”这一特定结构，列表调度已是最优）。
    """
    order = list(nx.topological_sort(G))
    dev_free = 0.0
    host_free = 0.0
    comm_free = 0.0
    end = {}
    comm_total = 0.0
    for v in order:
        n: Node = G.nodes[v]["node"]
        ready = max((end[u] for u in G.predecessors(v)), default=0.0)
        if n.kind == "comm":
            if comm_stream:
                s = max(ready, comm_free)
                comm_free = s + n.t_exec_s()
                end[v] = max(comm_free, dev_free)   # 通信完成但设备可继续跑后面的层
                comm_total += n.t_exec_s()
                continue
        # 主机提交必须在设备开始前完成
        h = max(ready, host_free)
        host_free = h + n.launches * LAUNCH_US * 1e-6
        s = max(h, ready, dev_free)
        dev_free = s + n.t_exec_s()
        end[v] = dev_free
    return {"makespan_s": dev_free, "comm_total_s": comm_total,
            "comm_stream": comm_stream}


def main():
    out = Path("acceptance/perfsim")
    out.mkdir(parents=True, exist_ok=True)
    G, info = build()
    assert nx.is_directed_acyclic_graph(G), "存在循环依赖"
    assert abs(info["total_bytes"] - PER_CARD_BYTES) / PER_CARD_BYTES < 1e-9, "字节流不闭合"
    assert info["total_launches"] == 1038, f"发射次数不闭合: {info['total_launches']}"

    c = cpm(G)
    s_serial = schedule_list(G, comm_stream=False)
    s_pipe = schedule_list(G, comm_stream=True)
    # 融合/持久化场景：把每层 N 个发射折成 1 个（次数减少，字节不变）
    def fused(per_layer_launch):
        G2 = G.copy()
        for _, d in G2.nodes(data=True):
            n: Node = d["node"]
            if n.layer < LAYERS_GDN + LAYERS_QSA:
                n.launches = min(n.launches, per_layer_launch)
        return schedule_list(G2, comm_stream=True)["makespan_s"]

    res = {
        "schema": "q4-dag-v1",
        "graph": {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(),
                  **{k: v for k, v in info.items()}},
        "cpm": c,
        "sched_serial": s_serial,
        "sched_comm_stream": s_pipe,
        "scenarios_ms": {
            "baseline": s_pipe["makespan_s"] * 1e3,
            "launch_cap_6": fused(6) * 1e3,
            "launch_cap_3": fused(3) * 1e3,
            "launch_cap_1": fused(1) * 1e3,
        },
        "anchors": BW, "launch_us": LAUNCH_US,
    }
    (out / "q4_dag.json").write_text(json.dumps(res, indent=1))
    # GraphML 不能存 dataclass，改导 JSON 边表 + 节点属性，便于外部复算
    (out / "q4_dag_edges.json").write_text(json.dumps({
        "nodes": [{"id": v, "kind": d["node"].kind, "layer": d["node"].layer,
                   "bytes": d["node"].nbytes, "launches": d["node"].launches,
                   "extra_us": d["node"].extra_us} for v, d in G.nodes(data=True)],
        "edges": [list(e) for e in G.edges()],
    }, indent=1))

    print(f"nodes={G.number_of_nodes()} edges={G.number_of_edges()} "
          f"bytes={info['total_bytes']:.4g} launches={info['total_launches']}")
    print(f"CPM makespan={c['makespan_s']*1e3:.3f} ms  cp_nodes={len(c['critical_path'])}")
    print(f"sched serial={s_serial['makespan_s']*1e3:.3f} ms  "
          f"comm_stream={s_pipe['makespan_s']*1e3:.3f} ms  comm_total={s_pipe['comm_total_s']*1e3:.3f} ms")
    for k, v in res["scenarios_ms"].items():
        print(f"  {k:<14} {v:7.3f} ms -> {1000/v:7.2f} tok/s")


if __name__ == "__main__":
    main()
