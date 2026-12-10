"""Recompute boltops ISA from the HCU llc18 objects and patch hsaco_report.json.

The probe first lowered with the generic llvm/bin llc17, which silently
scalarizes hcu.mmac; the saved .hcu18.o objects were lowered with the HCU
aillvm llc. This patch replaces the misleading llc17 ISA snapshot.
"""
import json
import re
import subprocess
from pathlib import Path

WORK = Path("/public/home/ac9nhstknb/q4main/acceptance/checks_hsaco")
EVID = WORK / "evidence"
DTK = "/public/software/compiler/dtk-26.04"
OBJDUMP = f"{DTK}/aillvm/bin/llvm-objdump"
READELF = f"{DTK}/llvm/bin/llvm-readelf"

INS_RE = re.compile(r"^\s+([a-z][a-z0-9_.]*)\s")
ADDR_RE = re.compile(r"//\s+([0-9a-fA-F]{6,}):")


def run(argv):
    p = subprocess.run(argv, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def isa(obj: Path) -> dict:
    rc, out, _ = run([OBJDUMP, "-d", str(obj)])
    hist: dict[str, int] = {}
    ins = 0
    for line in out.splitlines():
        if not ADDR_RE.search(line):
            continue
        if not INS_RE.match(line):
            continue
        ins += 1
        mn = INS_RE.match(line).group(1).rstrip(".")
        hist[mn] = hist.get(mn, 0) + 1
    def _pref(prefix):
        return sum(v for k, v in hist.items() if k.startswith(prefix))
    return {
        "instructions": ins,
        "v_mmac": _pref("v_mmac"),
        "v_mfma": _pref("v_mfma"),
        "v_pk_fma": hist.get("v_pk_fma", 0),
        "v_fma": hist.get("v_fma", 0),
        "v_fmac": hist.get("v_fmac_f32_e32", 0),
        "v_dot": _pref("v_dot"),
        "ds_": _pref("ds_"),
        "by_mnemonic": dict(sorted(hist.items(), key=lambda kv: -kv[1])[:20]),
        "static_note": (
            "static mnemonic counts, affected by llc loop re-roll; do NOT "
            "infer dynamic matrix-core utilization from them."),
        "lowering": "aillvm/bin/llc (HCU LLVM18 fork)",
    }


def meta(obj: Path) -> list[dict]:
    rc, out, _ = run([READELF, "-n", str(obj)])
    fields = {".name": "name", ".vgpr_count": "vgpr", ".sgpr_count": "sgpr",
              ".group_segment_fixed_size": "lds_bytes",
              ".private_segment_fixed_size": "scratch_bytes"}
    cur, blocks, inb = {}, [], False
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("amdhsa.kernels:"):
            inb = True
            continue
        if not inb:
            continue
        if s.startswith("- .args:") or (s.startswith("- ") and ".name" in s):
            if cur:
                blocks.append(cur)
            cur = {}
            continue
        m = re.match(r"^([.\w]+):\s+(.*)$", s)
        if m and m.group(1) in fields:
            v = m.group(2).strip().strip("'\"")
            cur[fields[m.group(1)]] = int(v) if v.isdigit() else v
    if cur:
        blocks.append(cur)
    return blocks


rep = json.loads((WORK / "hsaco_report.json").read_text())
for cname in ("E256_N512_K2048", "M1_decode"):
    entry = rep["boltops"].get(cname)
    if not entry:
        continue
    obj = EVID / f"boltops_{cname}.hcu18.o"
    entry["obj_hcu18"] = str(obj)
    entry["meta"] = meta(obj)
    entry["isa_hcu18"] = isa(obj)
    entry["isa_note"] = (
        "isa (llc17) in this file used the generic llc which silently "
        "scalarizes hcu.mmac; use isa_hcu18 (HCU fork) for the static ISA.")

(WORK / "hsaco_report.json").write_text(json.dumps(rep, indent=1, default=str))
print("patched")
for k, v in rep["boltops"].items():
    if isinstance(v, dict) and "isa_hcu18" in v:
        i = v["isa_hcu18"]
        print(k, "ins=", i["instructions"], "mmac=", i["v_mmac"],
              "mfma=", i["v_mfma"], "fmac=", i["v_fmac"], "pk_fma=", i["v_pk_fma"],
              "meta=", v["meta"])
