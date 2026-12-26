#!/usr/bin/env python3
import json
from pathlib import Path
R = Path("/root/q4-release/evidence/20261226_moe_gemv_p0/results")
def ld(p):
    try: return json.loads(Path(p).read_text())
    except Exception as e: return {"error": str(e)}
b1 = ld(R/"full_w5/cand_B1.json"); b2 = ld(R/"full_w5/cand_B2.json")
gs = ld(R/"full_w5/gate_sweep.json"); xq = ld(R/"full_w5/xreq/cross_request_api_20261226.json")
ch = ld(R/"r3_choice.json")
def brief(b):
    s = b.get("summary") or {}
    out = {k: s.get(k) for k in ("tps_median", "tpot_mean_median", "reference_exact", "repeat_exact", "performance_pass", "pertok_p50_worst", "pertok_p95_worst", "min_e2e_tps")}
    out["tps_rows"] = [r.get("tps") for r in b.get("rows", [])]
    out["events_rows"] = [r.get("events") for r in b.get("rows", [])]
    out["decode_wall_ms_rows"] = [r.get("decode_wall_ms") for r in b.get("rows", [])]
    return out
summary = {
    "choice": {k: ch.get(k) for k in ("mode", "table", "proj_m4_ms", "proj_table_ms", "delta_m4_ms", "delta_table_ms")},
    "B1": brief(b1), "B2": brief(b2),
    "gate_sweep": {k: gs.get(k) for k in ("ok", "repeat_exact", "repeat_ref_exact", "all_prefix_exact", "error")},
    "xreq_ok": xq.get("ok"),
    "maps_evidence_present": (R/"full_w5/cand_maps_evidence.txt").exists(),
}
(R/"w5_summary.json").write_text(json.dumps(summary, indent=2))
print("W5 SUMMARY FIXED:", json.dumps(summary), flush=True)
