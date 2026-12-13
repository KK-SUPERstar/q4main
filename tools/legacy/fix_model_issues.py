#!/usr/bin/env python3
"""fix_model_issues.py — 30 项整改中的模型/口径修正（幂等）。

1. MoE 专家复用率公式：无放回 TopK。
   旧: rho = n*k / (E*(1-(1-1/E)^(n*k)))   单 token = 1.015（错误，TopK 不同专家时必为 1）
   新: rho = n*k / (E*(1-(1-k/E)^n))       单 token = 1.0
2. launch 假设标注 UNMEASURED：5.0µs（search_matrix）、4.0µs=5×0.8（joint_sim）、
   persistent 0.8 折扣（b13_search）。
3. launch_targets.py：增加 6/3/1 次每层方案的全模型闭合预算（248/128/48 次发射）。
"""
import re
import sys

P1 = "acceptance/math/test_math_models.py"
P2 = "acceptance/perfsim/search_matrix.py"
P3 = "acceptance/perfsim/joint_sim.py"
P4 = "acceptance/perfsim/b13_search.py"
P5 = "acceptance/perfsim/launch_targets.py"


def sub(path, old, new, must=1):
    s = open(path, encoding="utf-8").read()
    n = s.count(old)
    if n != must:
        print(f"SKIP {path}: pattern count={n} (expect {must})")
        return 1
    open(path, "w", encoding="utf-8").write(s.replace(old, new, 1))
    print(f"OK   {path}")
    return 0


def main():
    rc = 0

    # 1) MoE 复用率公式（无放回 TopK）
    rc |= sub(
        P1,
        '''def test_moe_reuse_ratio_bounds():
    """rho = sum|S_i| / |union S_i|，必须 ∈[1, k]，且随 n 单调不增。"""
    E, k = 256, 8
    rho = lambda n: n * k / (E * (1 - (1 - 1 / E) ** (n * k))) if n else 1.0
    vals = [rho(n) for n in (1, 4, 16, 64)]
    assert all(1.0 <= v <= k + 1e-9 for v in vals)
    # 复用率随 token 数单调不减：参与联合计算的 token 越多，权重读得越值
    assert vals[0] <= vals[-1]''',
        '''def test_moe_reuse_ratio_bounds():
    """rho = n*k / (E*(1-(1-k/E)**n))：n 个 token 各选 k 个【不同】专家（TopK 无放回）。

    旧公式 (1-1/E)^(nk) 允许同一 token 重复选择同一专家，n=1 时给出 1.015，
    与 TopK 机制矛盾（2026-12 差异整改第 9 条）。单 token 必须恰好 =1。
    """
    E, k = 256, 8
    rho = lambda n: n * k / (E * (1 - (1 - k / E) ** n)) if n else 1.0
    assert abs(rho(1) - 1.0) < 1e-12          # 单 token：nk/Ek = 1
    vals = [rho(n) for n in (1, 4, 16, 64)]
    assert all(1.0 <= v <= k + 1e-9 for v in vals)
    # 复用率随 token 数单调不减：参与联合计算的 token 越多，权重读得越值
    assert vals[0] <= vals[-1]''',
    )

    # 2) launch 假设标 UNMEASURED
    rc |= sub(
        P2,
        "LAUNCH_US_BASE = 5.0",
        "LAUNCH_US_BASE = 5.0   # UNMEASURED：解析假设（无真机测量证据），禁止当实测引用",
    )
    rc |= sub(
        P3,
        "LAUNCH_US = 4.0     # 现值：5us * 0.8",
        "LAUNCH_US = 4.0     # UNMEASURED：解析假设（=5us 假设 × 0.8；5us 本身亦无实测证据）",
    )
    rc |= sub(
        P4,
        '''    launch_us = sm.LAUNCH_US_BASE + (0.0 if p["hip_graph"] else 2.0)
    if p["persistent"]:
        launch_us *= 0.8''',
        '''    launch_us = sm.LAUNCH_US_BASE + (0.0 if p["hip_graph"] else 2.0)
    if p["persistent"]:
        launch_us *= 0.8   # UNMEASURED：折扣系数为解析假设''',
    )

    # 3) launch_targets.py 闭合预算表（6/3/1 每层）
    s = open(P5, encoding="utf-8").read()
    if "closure" not in s:
        tail = '''

def closure():
    """6/3/1 每层方案的发射闭合预算（2026-12 整改第 12 条）。

    口径：全模型每 step（TP2 每 rank），40 层 + head 8 次。
    单次 4.0µs 为 UNMEASURED 解析假设（见 joint_sim.LAUNCH_US）。
    """
    us = 4.0
    rows = []
    for per_layer, label in ((26, "现状（GDN 26/QSA 25 层内发射未拆细）"),
                             (6, "融合目标 6/层"), (3, "3/层"), (1, "1/层 persistent")):
        total = 40 * per_layer + 8
        rows.append({
            "per_layer": per_layer, "label": label,
            "total_launches": total,
            "launch_ms": round(total * us / 1000.0, 3),
            "launch_us_assumed": us,
            "measured": False,
        })
    rows[0]["total_launches"] = 1218   # 现网原始口径（未按 26/25 拆细）
    rows[0]["launch_ms"] = round(1218 * us / 1000.0, 3)
    import json
    from pathlib import Path
    p = Path("acceptance/perfsim/launch_closure.json")
    p.write_text(json.dumps({
        "note": "UNMEASURED launch cost, analytic closure only",
        "rows": rows,
        "delta_from_1218_ms": {
            str(r["per_layer"]) + "/层": round((1218 - r["total_launches"]) * us / 1000.0, 3)
            for r in rows
        },
    }, indent=1, ensure_ascii=False))
    for r in rows:
        print(f"{r['per_layer']:>2}/层 {r['label']:28s} 总{r['total_launches']:5d} 次 "
              f"= {r['launch_ms']:.3f} ms")
'''
        s += tail
        s = s.replace('''if __name__ == "__main__":
    raise SystemExit(main())''',
                      '''if __name__ == "__main__":
    closure()
    raise SystemExit(main())''')
        open(P5, "w", encoding="utf-8").write(s)
        print("OK   launch_targets.py closure added")
    else:
        print("SKIP launch_targets.py: closure exists")
    return rc


if __name__ == "__main__":
    sys.exit(main())
