"""7 ms 缺口的第一层拆解：发射开销到底花在哪些 kernel 家族上。

口径来自 `acceptance/reports/fusion_opportunities.md §1.7` 的静态清点：
1218 = 10 层 QSA × 31 + 30 层 GDN × 30 + 8（head/采样/同步）。

融合项按 C1/C4/C5/C6 的减法核算（不连乘）：
  C1 QSA norm+rope      2/层 × 10 = 20
  C4 SwiGLU             2/层 × 40 = 80
  C5 残差 + norm        1/层 × 40 = 40
  C6 MoE align/permute  1/层 × 40 = 40
融合后 1038 次；HIP Graph 只改单次成本，不改次数；Persistent Kernel 才减次数。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

QSA_LAYERS = 10
GDN_LAYERS = 30
QSA_PER_LAYER = 31
GDN_PER_LAYER = 30
HEAD_KERNELS = 8

C1 = 2 * QSA_LAYERS
C4 = 2 * (QSA_LAYERS + GDN_LAYERS)
C5 = 1 * (QSA_LAYERS + GDN_LAYERS)
C6 = 1 * (QSA_LAYERS + GDN_LAYERS)
FUSED_TOTAL = C1 + C4 + C5 + C6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="acceptance/perfsim/b13_results.json")
    ap.add_argument("--out", default="acceptance/perfsim/gap_attribution.json")
    args = ap.parse_args()

    doc = json.loads(Path(args.results).read_text())
    best = doc["best"]
    launch_ms = best["breakdown_ms"]["launch"]
    launches_after = int(best["launch_accounting"]["remaining_launches"])
    us_per = launch_ms * 1000.0 / launches_after

    raw = {"qsa": QSA_LAYERS * QSA_PER_LAYER,
           "gdn": GDN_LAYERS * GDN_PER_LAYER,
           "head": HEAD_KERNELS}
    # C1 only touches QSA layers; C4/C5/C6 touch all 40
    cut = {"qsa": 2 * QSA_LAYERS + 2 * QSA_LAYERS + 1 * QSA_LAYERS + 1 * QSA_LAYERS,
           "gdn": 2 * GDN_LAYERS + 1 * GDN_LAYERS + 1 * GDN_LAYERS,
           "head": 0}

    rows = []
    for fam in ("qsa", "gdn", "head"):
        remain = raw[fam] - cut[fam]
        rows.append({
            "family": fam,
            "layers": QSA_LAYERS if fam == "qsa" else (GDN_LAYERS if fam == "gdn" else 0),
            "raw_launches": raw[fam],
            "fusion_removes": cut[fam],
            "after_fusion": remain,
            "launch_ms_at_current": round(remain * us_per / 1000.0, 3),
            "share_of_launch_pct": round(100.0 * remain / launches_after, 1),
        })

    fixed = (best["breakdown_ms"]["weight_stream"] + best["breakdown_ms"]["elementwise"]
             + best["breakdown_ms"]["other"])

    scenarios = []
    for label, us in (("current_4.0us", us_per), ("tuned_2.0us", 2.0),
                      ("graph_0.8ms_total", launch_ms and 800.0 / launches_after),
                      ("target_200tok", None)):
        if label == "target_200tok":
            budget = 5000.0 / 1000.0 - fixed          # ms
            us = budget * 1000.0 / launches_after
        total = fixed + launches_after * us / 1000.0
        scenarios.append({
            "scenario": label,
            "us_per_launch": round(us, 3),
            "total_ms": round(total, 3),
            "tok_s": round(1000.0 / total, 2),
        })

    out = {
        "schema": "gap-attribution-v1",
        "source": {"results": args.results, "launch_ms": launch_ms,
                   "launches_after_fusion": launches_after,
                   "us_per_launch": round(us_per, 3)},
        "census": {"raw_total": sum(raw.values()), "fusion_total": FUSED_TOTAL,
                   "after_fusion": sum(r["after_fusion"] for r in rows)},
        "families": sorted(rows, key=lambda r: -r["after_fusion"]),
        "fixed_ms": round(fixed, 4),
        "scenarios": scenarios,
        "finding": ("GDN 家族占融合后发射次数的 75%，是 HIP Graph 之后唯一值得"
                    "做 persistent 化的对象；QSA 与 head 已不是主要项。"),
    }
    Path(args.out).write_text(json.dumps(out, indent=1))

    print(f"launch {launch_ms} ms / {launches_after} 次 = {us_per:.3f} µs/次")
    print(f"{'family':>8}{'layers':>7}{'raw':>6}{'cut':>6}{'after':>7}{'ms':>8}{'share':>7}")
    for r in out["families"]:
        print(f"{r['family']:>8}{r['layers']:>7}{r['raw_launches']:>6}"
              f"{r['fusion_removes']:>6}{r['after_fusion']:>7}"
              f"{r['launch_ms_at_current']:>8.3f}{r['share_of_launch_pct']:>6.1f}%")
    print(f"fixed (weights+elem+other) = {fixed:.4f} ms")
    for s in scenarios:
        print(f"  {s['scenario']:20s} {s['us_per_launch']:7.3f} µs -> "
              f"{s['total_ms']:7.3f} ms = {s['tok_s']:7.2f} tok/s")
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
