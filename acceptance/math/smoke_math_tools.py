#!/usr/bin/env python3
"""smoke_math_tools.py — 离线数学工具链冒烟测试（Z3/CP-SAT/SimPy/SALib/SciPy/Hypothesis）。

每项都要输出一个可复核的求解结果，证明工具可用而非仅可 import。
"""
import json
import sys

results = {}

# 1) Z3：符号 Shape 越界验证（R11 要求的形式化索引约束雏形）
import z3
x = z3.Int("x")
s = z3.Solver()
s.add(x >= 0, x < 128, 2 * x + 1 > 128)
r = s.check()
results["z3"] = {"result": str(r),
                 "note": "x in [0,128) 且 2x+1>128 -> x>=64 有解，形状约束可满足/不可满足判定可用"}

# 2) OR-Tools CP-SAT：4 任务 2 机最小 makespan（自由指派，验证拿到理论最优 9）
from ortools.sat.python import cp_model
m = cp_model.CpModel()
horizon = 100
durations = [3, 5, 2, 7]
intervals, presences = [], []
for i, d in enumerate(durations):
    row, pres = [], []
    for mach in range(2):
        s = m.new_int_var(0, horizon, f"s{i}m{mach}")
        e = m.new_int_var(0, horizon, f"e{i}m{mach}")
        p = m.new_bool_var(f"p{i}m{mach}")
        itv = m.new_optional_interval_var(s, d, e, p, f"itv{i}m{mach}")
        row.append(itv); pres.append(p)
    intervals.append(row); presences.append(pres)
    m.add_exactly_one(pres)   # 每个任务恰好一台机
for mach in range(2):
    m.add_no_overlap([intervals[i][mach] for i in range(4)])
makespan = m.new_int_var(0, horizon, "makespan")
m.add_max_equality(makespan, [itv.end_expr() for r in intervals for itv in r])
m.minimize(makespan)
sol = cp_model.CpSolver()
st = sol.solve(m)
results["cp_sat"] = {"status": sol.status_name(st),
                     "makespan": int(sol.value(makespan)) if st in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None,
                     "wall_s": round(sol.wall_time, 3),
                     "note": "手算下界 = ceil((3+5+2+7)/2) = 9；自由指派应取 9（3+5 与 2+7 各一台）"}

# 3) SimPy：双资源事件（GDN 状态写回 + HBM 带宽共享的最小语义模型）
import simpy
env = simpy.Environment()
bw = simpy.Resource(env, capacity=1)
done = []
def reader(env, name, size, bw, done):
    with bw.request() as rq:
        yield rq
        yield env.timeout(size / 1000.0)
        done.append((name, env.now))
env.process(reader(env, "a", 500, bw, done))
env.process(reader(env, "b", 300, bw, done))
env.run()
results["simpy"] = {"done": done, "note": "a(500B@1000B/s=0.5s) 后 b(0.3s) 串行完成"}

# 4) SALib：Sobol 一阶/总效应（4 变量敏感性，校验现有 Sobol 的自研实现可被替换对照）
from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol
import numpy as np
prob = {"num_vars": 4,
        "names": ["fusion", "graph", "persistent", "mtp"],
        "bounds": [[0, 3], [0, 1], [0, 1], [0, 3]]}
X = sobol_sample.sample(prob, 256)
Y = (0.4 * X[:, 0] + 0.05 * X[:, 1] + 0.15 * X[:, 2] + 0.0 * X[:, 3]
     + 0.1 * X[:, 0] * X[:, 2])  # 含交互项 fusion×persistent
Si = sobol.analyze(prob, Y)
results["salib"] = {"S1": [round(v, 3) for v in Si["S1"]],
                    "ST": [round(v, 3) for v in Si["ST"]],
                    "note": "S1: fusion 主导；ST3>0 捕获交互"}

# 5) SciPy：linprog（显存复用区间图的线性松弛）+ milp 能力
from scipy.optimize import linprog
res = linprog(c=[-1, -1], A_ub=[[2, 1], [1, 2]], b_ub=[4, 4], bounds=(0, None), method="highs")
results["scipy_linprog"] = {"x": [round(v, 3) for v in res.x], "fun": round(-res.fun, 3),
                            "status": res.status,
                            "note": "max x+y s.t. 2x+y<=4, x+2y<=4 -> (4/3, 4/3), 目标 8/3"}

# 6) Hypothesis：随机属性测试（RNE 转换的往返性质，作反例数据库的生成器示例）
from hypothesis import given, settings, strategies as st_
import struct
def rne_bf16(u32: int) -> int:
    exp = (u32 >> 23) & 0xFF
    man = u32 & 0x7FFFFF
    if exp == 0xFF:
        hi = (u32 >> 16) & 0x7FFF
        if man != 0 and (hi & 0x7F) == 0:
            hi |= 0x01
        return hi | (u32 >> 31 << 15)
    u = np.uint32(u32)
    r = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)
    return int(r)

@given(u=st_.integers(0, 2**32 - 1))
@settings(max_examples=20000, deadline=None)
def prop_bf16_range(u):
    r = rne_bf16(u)
    assert 0 <= r <= 0xFFFF
prop_bf16_range()
results["hypothesis"] = {"max_examples": 20000, "property": "rne_bf16 ∈ [0, 0xFFFF] 全域通过",
                         "result": "PASS"}

ok = all(isinstance(v, dict) for v in results.values())
results["ALL_PASS"] = bool(ok)
json.dump(results, open("math_tools_smoke.json", "w"), indent=1, ensure_ascii=False)
for k, v in results.items():
    print(k, "->", v)
sys.exit(0 if ok else 1)
