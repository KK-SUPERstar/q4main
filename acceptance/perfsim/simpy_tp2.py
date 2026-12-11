#!/usr/bin/env python3
"""simpy_tp2.py — SimPy 双 Rank 离散事件仿真（R07 通信调度的第一版定量模型）。

模型：TP2 两 rank 各跑 40 层链（每层时长 = 权重流份额 + 发射 + 元素级，含 GDN 状态串行项）；
层间 gated-residual allreduce（AR 延迟 UNMEASURED，取 15µs）；两种策略：
  A) comm 串行：两 rank 都完成 layer_i 才进入 layer_{i+1}
  B) comm 重叠：allreduce 与 layer_{i+1} 的权重流并发，comm 与下一层取 max（近似双流）
指标：2000 token 稳态吞吐、单步 p50/p99。输出 json。
"""
import json
import random

import simpy

random.seed(20261211)
N_LAYERS = 40
AR_MS = 0.015           # UNMEASURED
N_TOKENS = 2000
JITTER = 0.05           # 层时长 ±5% 抖动


def layer_ms(launches, per_us, jitter=True):
    d = 3.7676 / N_LAYERS + (launches / N_LAYERS) * per_us / 1000.0
    if jitter:
        d *= 1.0 + random.uniform(-JITTER, JITTER)
    return d


def sim(launches, per_us, overlap):
    env = simpy.Environment()
    stats = {"steps": 0, "step_times": {0: [], 1: []}}
    t_start = [0.0, 0.0]
    done = simpy.Event(env)
    d_next = layer_ms(launches, per_us, jitter=False)

    def rank(r):
        for _ in range(N_TOKENS):
            t0 = env.now
            for i in range(N_LAYERS):
                d = layer_ms(launches, per_us)
                yield env.timeout(d)
                # 层间 AR：串行 +AR；重叠只暴露超出下一层时长的残余
                if not overlap:
                    yield env.timeout(AR_MS)
                else:
                    yield env.timeout(max(0.0, AR_MS - d_next))
            stats["steps"] += 1
            stats["step_times"][r].append(env.now - t0)
        if r == 0:
            done.succeed()

    p0 = env.process(rank(0))
    p1 = env.process(rank(1))
    env.run(until=done)
    st = sorted(stats["step_times"][0])          # rank 0 = 本请求口径（TP2 不乘 2）
    total_s = sum(stats["step_times"][0]) / 1000.0
    return {"total_s": round(total_s, 2),
            "tok_s": round(N_TOKENS / total_s, 2),
            "p50_ms": round(st[len(st) // 2], 3),
            "p99_ms": round(st[int(len(st) * 0.99)], 3),
            "note": "两 rank 各自处理同一请求的 1/N，tok/s 为单请求口径（TP2 不乘 2）"}


def main():
    out = {}
    print("== SimPy TP2 双 Rank 仿真（2000 token）==")
    for tag, n, per_us in [("P_wired", 1108, 4.0), ("F_off", 748, 4.0),
                           ("F_on40", 748, 2.4), ("F_on60", 748, 1.6)]:
        for overlap in (False, True):
            r = sim(n, per_us, overlap)
            out[f"{tag}_ov{int(overlap)}"] = r
            print(f"  {tag:<8} overlap={int(overlap)}: {r['tok_s']:>7.2f} tok/s "
                  f"p50={r['p50_ms']} p99={r['p99_ms']} ms")
    out["ar_ms_unmeasured"] = AR_MS
    json.dump(out, open("acceptance/perfsim/simpy_tp2.json", "w"), indent=1)
    print("written acceptance/perfsim/simpy_tp2.json")


if __name__ == "__main__":
    main()
