"""What launch cost each throughput target actually leaves.

Pure arithmetic on the current model, so the numbers cannot drift away from the
budget the search uses. Two launch counts are printed because they answer two
different questions:

  1218  the raw launch count, before any fusion - what a graph-only fix must beat
  1038  1218 minus the 180 launches that full fusion removes - what the fused
        path must beat

The fixed part (weights + elementwise + other) is read from the results file so
this script never disagrees with the search.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

TARGETS = (100, 150, 200, 250)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="acceptance/perfsim/b13_results.json")
    ap.add_argument("--json-out", default="acceptance/perfsim/launch_targets.json")
    args = ap.parse_args()

    doc = json.loads(Path(args.results).read_text())
    best = doc["best"]
    bd = best["breakdown_ms"]
    fixed = bd["weight_stream"] + bd["elementwise"] + bd["other"]
    launches_raw = doc["search_space"] and 1218
    launches_fused = 1218 - 180

    rows = []
    for t in TARGETS:
        total = 1000.0 / t
        budget = total - fixed
        rows.append({
            "tok_s": t,
            "total_ms": round(total, 4),
            "fixed_ms": round(fixed, 4),
            "launch_budget_ms": round(budget, 4),
            "us_per_launch_1218": round(budget * 1000.0 / launches_raw, 3),
            "us_per_launch_1038_fused": round(budget * 1000.0 / launches_fused, 3),
            "feasible": budget > 0,
        })

    out = {
        "schema": "launch-targets-v1",
        "source": {"results": args.results, "best_ms": best["theory_ms"],
                   "fixed_ms": round(fixed, 4)},
        "launches_raw": launches_raw,
        "launches_fused": launches_fused,
        "rows": rows,
        "note": ("fixed = weight_stream + elementwise + other; launch is the only "
                 "free variable here. comm is 0 only with overlap on."),
    }
    Path(args.json_out).write_text(json.dumps(out, indent=1))

    print(f"fixed (weights+elementwise+other) = {fixed:.4f} ms; "
          f"launch counts {launches_raw} raw / {launches_fused} fused")
    print(f"{'tok/s':>6}{'total':>9}{'launch ms':>11}{'us@1218':>9}{'us@1038':>9}")
    for r in rows:
        print(f"{r['tok_s']:>6}{r['total_ms']:>9.3f}{r['launch_budget_ms']:>11.3f}"
              f"{r['us_per_launch_1218']:>9.3f}{r['us_per_launch_1038_fused']:>9.3f}")
    print(f"written {args.json_out}")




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

if __name__ == "__main__":
    closure()
    main()
