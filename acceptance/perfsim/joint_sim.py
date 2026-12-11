"""Graph / Fusion / Persistent 联合仿真（v3 口径，2026-12-11 修正）。

【作废声明】v2 的 C_单层多阶段持久化 / C+Graph / C+Graph(0.6) 三行作废（valid=False）：
普通自回归 decode 中下一 token 的输入须等当前 token 走完 40 层 + LM Head + Sampling，
T 恒为 1，跨步 launch 摊销为 0；__syncthreads() 仅线程块内同步。
C 的收益只在 MTP verify（T 个 token 已知）场景成立，见 cfgdn_semantics.json 与 arch_v3.json。


三条机制作用维度不同，必须按顺序施加且互斥计数：
  1) Fusion 改**次数**（把 k 个 kernel 合成 1 次发射）
  2) Persistent 改**次数**（一个常驻 kernel 吃完整层，不再逐算子发射）
  3) Graph 改**单次成本**（主机提交摊薄），不改次数

所以：先 Fusion 减次数 → 再 Persistent 吃掉的次数归零 → 剩余次数才享受
Graph 的单次成本折扣。若把三者各自“省下的 ms”相加，会得到比物理更快的数。"""
from __future__ import annotations
import argparse, json
from pathlib import Path

BASE = {"launch_ms": 4.152, "weight_ms": 3.1376, "elem_ms": 0.300, "other_ms": 0.330}
FAMILY = {"gdn": 780, "qsa": 250, "head": 8}
LAUNCH_US = 4.0     # UNMEASURED：解析假设（=5us 假设 × 0.8；5us 本身亦无实测证据）
GRAPH_SHARE = 0.6   # 单次发射里属于“主机提交”的比例（未实测，作为场景参数）

# 方案：每层剩下多少次发射
SCHEMES = {
    "S0_现状":            {"gdn_per_layer": 26, "qsa_per_layer": 25, "graph": 0.0, "persist": 0.0},
    "A_逐元素融合":        {"gdn_per_layer": 18, "qsa_per_layer": 25, "graph": 0.0, "persist": 0.0},
    "B_状态更新+输出融合":  {"gdn_per_layer": 12, "qsa_per_layer": 25, "graph": 0.0, "persist": 0.0},
    "C_单层多阶段持久化":   {"gdn_per_layer": 1,  "qsa_per_layer": 25, "graph": 0.0, "persist": 1.0, "valid": False},
    "B+Graph":           {"gdn_per_layer": 12, "qsa_per_layer": 25, "graph": 0.40, "persist": 0.0},
    "C+Graph":           {"gdn_per_layer": 1,  "qsa_per_layer": 25, "graph": 0.40, "persist": 1.0, "valid": False},
    "C+Graph(0.6)":      {"gdn_per_layer": 1,  "qsa_per_layer": 25, "graph": 0.60, "persist": 1.0, "valid": False},
}


def sim(name, s, sync_ms=0.20):
    gdn = s["gdn_per_layer"] * 30
    qsa = s["qsa_per_layer"] * 10
    head = 8
    n = gdn + qsa + head
    per_us = LAUNCH_US * (1.0 - GRAPH_SHARE * s["graph"])
    launch_ms = n * per_us / 1000.0 + (sync_ms if s["persist"] else 0.0)
    total = launch_ms + BASE["weight_ms"] + BASE["elem_ms"] + BASE["other_ms"]
    return {"scheme": name, "valid": s.get("valid", True), "launches": n, "per_us": round(per_us, 3),
            "launch_ms": round(launch_ms, 3), "total_ms": round(total, 3),
            "tok_s": round(1000.0 / total, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="acceptance/perfsim/joint_sim.json")
    a = ap.parse_args()
    rows = [sim(k, v) for k, v in SCHEMES.items()]
    s0 = rows[0]["launch_ms"]
    for r in rows:
        r["launch_saved_ms"] = round(s0 - r["launch_ms"], 3)
    out = {"schema": "joint-sim-v1", "base": BASE, "family": FAMILY,
           "launch_us_now": LAUNCH_US, "graph_host_share": GRAPH_SHARE,
           "rule": "fusion 减次数 -> persistent 归零 -> graph 只压剩余单次成本；三者不可相加",
           "rows": rows,
           "invalid_rows": [r["scheme"] for r in rows if not r["valid"]],
           "unmeasured": ["graph 主机提交占比", "持久化同步/调度开销", "跨层依赖是否允许"]}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"{'scheme':<22}{'launch':>7}{'us':>7}{'l.ms':>7}{'total':>8}{'tok/s':>8}")
    for r in rows:
        if not r["valid"]:
            r["scheme"] += " [INVALID]"
        print(f"{r['scheme']:<30}{r['launches']:>7}{r['per_us']:>7.2f}"
              f"{r['launch_ms']:>7.3f}{r['total_ms']:>8.3f}{r['tok_s']:>8.2f}")
    print(f"written {a.out}")


if __name__ == "__main__":
    main()
