#!/usr/bin/env python3
"""把 joint_sim.py 的 C 三行标为作废（v3 口径）。幂等。"""
from pathlib import Path

p = Path("acceptance/perfsim/joint_sim.py")
s = p.read_text()
if "作废声明" in s:
    print("already patched")
    raise SystemExit(0)

head = '''"""Graph / Fusion / Persistent 联合仿真（v3 口径，2026-12-11 修正）。

【作废声明】v2 的 C_单层多阶段持久化 / C+Graph / C+Graph(0.6) 三行作废（valid=False）：
普通自回归 decode 中下一 token 的输入须等当前 token 走完 40 层 + LM Head + Sampling，
T 恒为 1，跨步 launch 摊销为 0；__syncthreads() 仅线程块内同步。
C 的收益只在 MTP verify（T 个 token 已知）场景成立，见 cfgdn_semantics.json 与 arch_v3.json。

'''
old_head = '"""Graph / Fusion / Persistent 联合仿真：禁止重复累计 launch 削减。\n'
assert old_head in s
s = s.replace(old_head, head, 1)

rules = {
    '"C_单层多阶段持久化":   {"gdn_per_layer": 1,  "qsa_per_layer": 25, "graph": 0.0, "persist": 1.0}':
    '"C_单层多阶段持久化":   {"gdn_per_layer": 1,  "qsa_per_layer": 25, "graph": 0.0, "persist": 1.0, "valid": False}',
    '"C+Graph":           {"gdn_per_layer": 1,  "qsa_per_layer": 25, "graph": 0.40, "persist": 1.0}':
    '"C+Graph":           {"gdn_per_layer": 1,  "qsa_per_layer": 25, "graph": 0.40, "persist": 1.0, "valid": False}',
    '"C+Graph(0.6)":      {"gdn_per_layer": 1,  "qsa_per_layer": 25, "graph": 0.60, "persist": 1.0}':
    '"C+Graph(0.6)":      {"gdn_per_layer": 1,  "qsa_per_layer": 25, "graph": 0.60, "persist": 1.0, "valid": False}',
}
for a, b in rules.items():
    assert a in s, a
    s = s.replace(a, b, 1)

s = s.replace('return {"scheme": name,', 'return {"scheme": name, "valid": s.get("valid", True),', 1)
s = s.replace('"rows": rows,', '"rows": rows,\n           "invalid_rows": [r["scheme"] for r in rows if not r["valid"]],', 1)

old_loop = '    for r in rows:\n        print(f"{r[\'scheme\']:<22}'
new_loop = ('    for r in rows:\n'
            '        if not r["valid"]:\n'
            '            r["scheme"] += " [INVALID]"\n'
            '        print(f"{r[\'scheme\']:<30}')
assert old_loop in s
s = s.replace(old_loop, new_loop, 1)
s = s.replace('f"{r[\'launch_ms\']:>7.3f}{r[\'total_ms\']:>8.3f}{r[\'tok_s\']:>8.2f}")',
              'f"{r[\'launch_ms\']:>7.3f}{r[\'total_ms\']:>8.3f}{r[\'tok_s\']:>8.2f}")', 1)
p.write_text(s)
print("patched")
