#!/usr/bin/env python3
import json
from pathlib import Path
E4 = Path("/root/q4-release/evidence/20261226_moe_gemv_p0")
d = json.load(open(E4 / "results/microbench_r3.json"))
reasons = []
ok = True
if not d.get("meta", {}).get("done"):
    ok = False; reasons.append("microbench not done")
if not d.get("gemv_edge_exact", {}).get("ok"):
    ok = False; reasons.append(f"edge exact failed: {d.get('gemv_edge_exact')}")
if not d.get("mode14_dropin_exact", False):
    ok = False; reasons.append("mode14 dropin exact failed")
g = d.get("gemv", {})
proj_m4_us = 0.0
proj_best_us = 0.0
table_parts = []
per_shape = {}
for k, v in g.items():
    be = v["bit_exact"]
    if not be.get("mode4", {}).get("exact"):
        ok = False; reasons.append(f"mode4 not exact on {k}")
    exact_modes = [int(mn[4:]) for mn, bv in be.items() if bv.get("exact")]
    bm = min(exact_modes, key=lambda m: v["us"][f"mode{m}"]) if exact_modes else 4
    tc = v["trace_calls"]
    proj_m4_us += v["us"]["mode4"] * tc
    proj_best_us += v["us"][f"mode{bm}"] * tc
    table_parts.append(f"{v['K']},{v['N']},{v['rs']}:{bm}")
    per_shape[k] = {"best_mode": bm, "best_us": v["us"][f"mode{bm}"], "m4_us": v["us"]["mode4"], "m0_us": v["us"]["mode0"], "K": v["K"], "N": v["N"], "rs": v["rs"]}
proj_best_ms = round(proj_best_us / 1000.0, 4)
proj_m4_ms = round(proj_m4_us / 1000.0, 4)
base_ms = round(sum(v["us"]["mode0"] * v["trace_calls"] for v in g.values()) / 1000.0, 4)
table = ";".join(table_parts)
if proj_best_ms < proj_m4_ms - 0.01 and table_parts:
    mode = 14
    reasons.append(f"mode14 table chosen: {proj_best_ms} vs m4 {proj_m4_ms}")
else:
    mode = 4
    reasons.append(f"fixed mode4 chosen: m4 {proj_m4_ms} vs table {proj_best_ms}")
if d.get("moe_phase_profile", {}).get("ok") is False:
    reasons.append(f"moe phase profile issue: {d.get('moe_phase_profile')}")
choice = {
    "ok": ok, "lib": str(E4 / "build/libgemv_opt_r3.so"), "mode": mode,
    "table": table if mode == 14 else None,
    "table_all": table,
    "baseline_200_ms": base_ms, "proj_m4_ms": proj_m4_ms, "proj_table_ms": proj_best_ms,
    "delta_m4_ms": round(base_ms - proj_m4_ms, 4),
    "delta_table_ms": round(base_ms - proj_best_ms, 4),
    "per_shape": per_shape, "moe_phase_profile": d.get("moe_phase_profile"),
    "reasons": reasons,
}
(E4 / "results/r3_choice.json").write_text(json.dumps(choice, indent=2))
print("R3 choice ok=", ok, "mode=", mode, "m4_ms=", proj_m4_ms, "table_ms=", proj_best_ms, flush=True)
raise SystemExit(0 if ok else 2)
