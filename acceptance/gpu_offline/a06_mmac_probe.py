"""A06: compile the DCU-native MMAC probe kernel and inspect the object.

Records whether __builtin_amdgcn_mmac_* lowers to v_mmac_* on gfx936. Evidence
goes to acceptance/evidence/hsaco_gfx936/mmac_probe.json. Audit-only; this file
never runs on a device.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a06_hsaco_audit as A  # noqa: E402

PROBE = Path(__file__).resolve().parent / "mmac_probe.hip"
EVIDENCE = A.EVIDENCE
OUT = EVIDENCE / "mmac_probe.json"


def main():
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    work = EVIDENCE / "_work_mmac"
    work.mkdir(parents=True, exist_ok=True)
    ll = work / "mmac_probe.ll"
    obj = work / "mmac_probe.o"
    hsaco = EVIDENCE / "mmac_probe.hsaco"

    rec = {"source_abs": str(PROBE), "hsaco_abs": str(hsaco),
           "status": "pending", "failures": [], "kernels": []}

    (c1, a1) = A.compile_ir(PROBE, ll)
    rec["compile_commands"] = {"ir": [str(x) for x in a1]}
    if c1[0] != 0 or not ll.is_file():
        rec["status"] = "failed"
        rec["failures"] += ["front-end: " + e for e in A.first_errors(c1[2])]
        OUT.write_text(json.dumps(rec, indent=1))
        print(json.dumps(rec, indent=1))
        return 1

    (c2, a2) = A.lower(ll, obj)
    rec["compile_commands"]["obj"] = [str(x) for x in a2]
    if c2[0] != 0 or not obj.is_file():
        rec["status"] = "failed"
        rec["failures"].append("llc: " + (c2[2].strip().splitlines() or ["?"])[-1][:300])
        OUT.write_text(json.dumps(rec, indent=1))
        print(json.dumps(rec, indent=1))
        return 1

    (c3, a3, method) = A.package(obj, hsaco)
    rec["compile_commands"]["hsaco"] = [str(x) for x in a3]
    audit_obj = hsaco if c3[0] == 0 and hsaco.is_file() else obj
    rec["packaged"] = audit_obj == hsaco
    rec["packaging_method"] = method

    kernels, meta_err = A.metadata(audit_obj)
    dis, dis_err = A.disassemble(audit_obj)
    if dis is None:
        rec["status"] = "failed"
        rec["failures"].append("objdump: " + (dis_err or "")[:200])
        OUT.write_text(json.dumps(rec, indent=1))
        return 1

    for k in kernels:
        name = k.get("name", "?")
        rec["kernels"].append({
            "name": name,
            "instructions": dis["by_function"].get(name, 0),
            "counts": A.tally(dis["by_mnemonic"]),
            "vgpr": k.get("vgpr"), "sgpr": k.get("sgpr"),
            "lds_bytes": k.get("lds_bytes", 0),
            "scratch_bytes": k.get("scratch_bytes", 0),
            "wavefront": k.get("wavefront"),
        })
    rec["totals"] = {"instructions": dis["instructions"],
                     **A.tally(dis["by_mnemonic"])}
    if rec["packaged"]:
        rec["sha256"] = hashlib.sha256(hsaco.read_bytes()).hexdigest()
        rec["bytes"] = hsaco.stat().st_size
    rec["status"] = "ok" if not rec["failures"] else "failed"
    OUT.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    print(json.dumps(rec, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
