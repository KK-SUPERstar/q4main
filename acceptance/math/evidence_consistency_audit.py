"""evidence_consistency_audit.py — evidence consistency audit (raw_decode)."""
from __future__ import annotations
import json
from pathlib import Path

REPO = Path("/public/home/ac9nhstknb/q4main")

EVIDENCE = [
    ("tools/gq_aggregated_result.json", "GQ aggregation"),
    ("tools/gq_gate_result.json", "GQ gate full"),
    ("acceptance/math/gate_result_math.json", "math layer"),
    ("acceptance/math/gate_result_e2e.json", "e2e layer"),
    ("acceptance/math/prod_patch_applicability.json", "patch applicability"),
    ("acceptance/math/model_registry_check.json", "registry"),
    ("acceptance/math/mini_e2e_numerical.json", "mini e2e"),
    ("acceptance/math/fullvocab_e2e.json", "fullvocab e2e"),
    ("acceptance/math/callchain_connectivity.json", "callchain"),
    ("acceptance/math/stage11_warmup_graph.json", "stage 11"),
    ("acceptance/math/deployment_drift_audit.json", "drift audit"),
]


def main():
    import sys
    results = []
    for rel, desc in EVIDENCE:
        p = REPO / rel
        ok, detail = False, "missing"
        if p.exists():
            try:
                dec = json.JSONDecoder()
                d, _ = dec.raw_decode(p.read_text())
                ok, detail = True, "parsed ok (raw_decode)"
            except Exception as ex:
                detail = f"corrupt: {str(ex)[:50]}"
        results.append({"evidence": desc, "exists": ok, "detail": detail})
    all_ok = all(r["exists"] for r in results)
    out = {"evidence_files": results,
           "n_total": len(results),
           "n_ok": sum(1 for r in results if r["exists"]),
           "ALL_EVIDENCE_PRESENT": bool(all_ok)}
    print(json.dumps(out, indent=1, ensure_ascii=False)[:1800])
    here = Path(__file__).parent
    with open(here / "evidence_consistency_audit.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("EVIDENCE_AUDIT_OK:", out["ALL_EVIDENCE_PRESENT"])
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
