#!/usr/bin/env python3
"""mem_reuse.py — R08 显存生命周期与复用求解器（OR-Tools CP-SAT，首版）。

问题：decode 步内 40 层的层内 scratch/激活缓冲有先后生命周期，串行执行下
跨层可复用同一物理区。CP-SAT 给每个缓冲区分配偏移，约束"生命周期重叠的
缓冲区不得共用"，最小化峰值。数据全部来自已核算的预算表：
  权重常驻 52.921 GiB、GDN state 30.70 MiB/序列、KV 追加 20,480 B/token、
  hidden 流 4×2048×2 B、MoE 专家中间 8×512×2 B/层、qkv 8 KiB/层。
另做 KV 池准入核算：58.866 GiB 申请余量下的最大序列长度与并发序列数。
"""
import json

from ortools.sat.python import cp_model

MiB = 2 ** 20
WEIGHTS = 52.921 * 2 ** 30
STATE = 30.70 * MiB
BUDGET = 58.866 * 2 ** 30            # 0.92 门 58.866 GiB
KV_TOKEN = 20480

# 生命周期缓冲（单 token 步内）：name, size_bytes, (layer_start, layer_end)
HIDDEN = 4 * 2048 * 2
BUFS = []
for L in range(40):
    BUFS.append((f"moe_mid_L{L}", 8 * 512 * 2, (L, L + 1)))
    BUFS.append((f"qkv_L{L}", 8192 * 2, (L, L + 1)))
    BUFS.append((f"attn_out_L{L}", 2048 * 2, (L, L + 1)))
BUFS.append(("hidden_stream", HIDDEN, (0, 40)))
BUFS.append(("lm_head_scratch", 248320 * 4, (39, 40)))


def solve_reuse():
    m = cp_model.CpModel()
    n = len(BUFS)
    off = [m.NewIntVar(0, int(64 * MiB), f"off_{i}") for i in range(n)]
    # 生命周期重叠 ⇒ 不共享区段（串行层内缓冲天然不重叠，只约束区间重叠对）
    for i in range(n):
        for j in range(i + 1, n):
            si, ei = BUFS[i][2]; sj, ej = BUFS[j][2]
            if ei > sj and ej > si:            # 区间重叠 ⇒ 必须互斥
                b = m.NewBoolVar(f"order_{i}_{j}")
                m.Add(off[i] + BUFS[i][1] <= off[j]).OnlyEnforceIf(b)
                m.Add(off[j] + BUFS[j][1] <= off[i]).OnlyEnforceIf(b.Not())
    peak = m.NewIntVar(0, int(64 * MiB), "peak")
    for i in range(n):
        m.Add(peak >= off[i] + BUFS[i][1])
    m.Minimize(peak)
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = 20
    st = s.Solve(m)
    static = sum(b[1] for b in BUFS)
    return {"status": s.StatusName(st), "static_peak": static,
            "reuse_peak": None if st != cp_model.OPTIMAL else s.Value(peak),
            "saved": static - (s.Value(peak) if st == cp_model.OPTIMAL else 0),
            "n_buffers": n}


def kv_admission():
    # 58.866 GiB 预算 − 权重 − state = 余量；KV 追加 20,480 B/token
    avail = BUDGET - WEIGHTS - STATE
    max_tokens_per_seq = avail / KV_TOKEN
    return {"budget": BUDGET, "weights": WEIGHTS, "state": STATE,
            "avail_for_kv": avail, "max_tokens_per_seq": max_tokens_per_seq,
            "max_seq_at_291294_tokens": avail / (291294 * KV_TOKEN)}


def main():
    r = solve_reuse()
    k = kv_admission()
    out = {"note": "CP-SAT 区间调度复用求解；峰值不含 launch 临时与 Graph 捕获池",
           "reuse": {kk: vv for kk, vv in r.items() if not kk.startswith("s_")},
           "kv_admission": {kk: round(vv, 3) if isinstance(vv, float) else vv
                            for kk, vv in k.items()}}
    json.dump(out, open("acceptance/perfsim/mem_reuse.json", "w"), indent=1)
    print("== R08 层内缓冲复用（CP-SAT）==")
    print(f"  status={r['status']} static={r['static_peak'] / MiB:.2f} MiB "
          f"reuse={r['reuse_peak'] / MiB:.2f} MiB 节省 {r['saved'] / MiB:.2f} MiB")
    print("== KV 池准入核算 ==")
    print(f"  余量 {k['avail_for_kv'] / 2**30:.2f} GiB -> 单序列最大 "
          f"{k['max_tokens_per_seq']:.0f} token；291,294 token 时 "
          f"{k['max_seq_at_291294_tokens']:.1f} 序列")
    print("written acceptance/perfsim/mem_reuse.json")


if __name__ == "__main__":
    main()
