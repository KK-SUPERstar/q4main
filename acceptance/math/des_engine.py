"""R05/R07：离散事件仿真（SimPy 不可用时的等价实现）。

集群离线环境没有 simpy / ortools / z3 / SALib / scipy（已探明），
不允许为了“用上工具”去联网装包。这里用标准库 heapq 写一个最小 DES：
  * 三种资源：host_submit（单队列）、device（单执行引擎）、comm（独立流）
  * 服务时间带抖动，用于给出 p50 / p99，而不是只给一个确定性数字
  * 事件语义与 SimPy 的 Resource 一致：先到先服务、占用期间阻塞

用途：验证“确定性调度”给出的 makespan 是不是过于乐观；真机上
p99 才是验收指标，仿真必须能出分布。"""
from __future__ import annotations

import heapq
import json
import random
from dataclasses import dataclass
from pathlib import Path



@dataclass(order=True)
class Ev:
    t: float
    seq: int
    kind: str
    payload: dict


class Engine:
    def __init__(self):
        self.q: list[Ev] = []
        self.n = 0
        self.now = 0.0

    def push(self, t, kind, **payload):
        self.n += 1
        heapq.heappush(self.q, Ev(t, self.n, kind, payload))

    def run(self, until=1e9):
        while self.q and self.q[0].t <= until:
            e = heapq.heappop(self.q)
            self.now = e.t
            yield e


def simulate(nodes, edges, jitter=0.05, seed=0, comm_stream=True, n_rep=50):
    """nodes: list of dict(name, dur, launches, kind)；edges: list of (u, v)。"""
    rng = random.Random(seed)
    idx = {n["name"]: i for i, n in enumerate(nodes)}
    preds = {n["name"]: [] for n in nodes}
    for u, v in edges:
        preds[v].append(u)
    makespans = []
    for rep in range(n_rep):
        e = Engine()
        done_at, ready_cnt = {}, {}
        dev_free = [0.0]
        host_free = [0.0]
        comm_free = [0.0]
        for n in nodes:
            ready_cnt[n["name"]] = len(preds[n["name"]])
        # 起点
        for n in nodes:
            if ready_cnt[n["name"]] == 0:
                e.push(0.0, "ready", name=n["name"])
        fin = 0.0
        while True:
            try:
                ev = next(e.run())
            except StopIteration:
                break
            nm = ev.payload.get("name")
            n = nodes[idx[nm]]
            jit = 1.0 + rng.uniform(-jitter, jitter)
            if n["kind"] == "comm" and comm_stream:
                s = max(ev.t, comm_free[0])
                end = s + n["dur"] * jit
                comm_free[0] = end
                # 通信不占设备，只作为数据依赖
                done_at[nm] = end
            else:
                h = max(ev.t, host_free[0])
                host_free[0] = h + n["launches"] * 4.0e-6
                s = max(h, dev_free[0])
                end = s + n["dur"] * jit
                dev_free[0] = end
                done_at[nm] = end
            fin = max(fin, end)
            for v in [x for x in preds if nm in preds[x]]:
                ready_cnt[v] -= 1
                if ready_cnt[v] == 0:
                    e.push(max(done_at[p] for p in preds[v]), "ready", name=v)
        makespans.append(fin)
    makespans.sort()
    pick = lambda q: makespans[min(len(makespans) - 1, int(q * len(makespans)))]
    return {"p50_s": pick(0.50), "p90_s": pick(0.90), "p99_s": pick(0.99),
            "mean_s": sum(makespans) / len(makespans), "n_rep": n_rep, "jitter": jitter}


def main():
    from q4_dag import build

    G, _ = build()
    nodes = [{"name": v, "dur": d["node"].t_exec_s(),
              "launches": d["node"].launches, "kind": d["node"].kind}
             for v, d in G.nodes(data=True)]
    edges = list(G.edges())
    out = {}
    for js, cs in ((0.0, True), (0.05, True), (0.10, True), (0.10, False)):
        r = simulate(nodes, edges, jitter=js, comm_stream=cs)
        out[f"jitter{js}_comm{int(cs)}"] = r
        print(f"jitter={js:<5} comm_stream={cs}  p50={r['p50_s']*1e3:7.3f} "
              f"p99={r['p99_s']*1e3:7.3f} ms  -> p99 {1000/r['p99_s']:6.2f} tok/s")
    Path("acceptance/perfsim/q4_des.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
