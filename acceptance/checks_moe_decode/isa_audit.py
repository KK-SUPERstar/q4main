#!/usr/bin/env python3
"""Offline ISA audit for the M<64 decode MoE slice (no DCU/GPU touched).

Pipeline mirrors acceptance/checks_isa/isa_levels.py and the known-good A06
two-stage route on this DTK:

    clang++ -x hip --offload-arch=gfx936:sramecc+:xnack- --cuda-device-only
            -S -emit-llvm  (IR @ -O3)
    llc -march=amdgcn -mcpu=gfx936 -O3 -filetype=obj
    llvm-objdump -d  -> static instruction histogram
    llvm-readelf -n  -> VGPR/SGPR/LDS/scratch metadata

Static instruction counts are a codegen snapshot ONLY: they are not a
utilization, bandwidth or performance metric. The HIP kernels are offline-
compiled and have NOT been run on a DCU in this phase.

Output: acceptance/checks_moe_decode/isa_report.json
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DTK = Path(os.environ.get("Q4DTK", "/public/software/compiler/dtk-26.04"))
CLANG = DTK / "llvm" / "bin" / "clang++"
LLC = DTK / "llvm" / "bin" / "llc"
OBJDUMP = DTK / "aillvm" / "bin" / "llvm-objdump"
READELF = DTK / "llvm" / "bin" / "llvm-readelf"
ARCH = "gfx936:sramecc+:xnack-"
SRC = REPO / "ops" / "gfx906" / "src" / "moe"
INCLUDE = [DTK / "include", SRC]

KERNELS = [
    ("moe_gemv_decode", "moe_gemv_decode.hip"),
    ("moe_grouped_gemm_decode", "moe_grouped_gemm_decode.hip"),
]

INS_RE = re.compile(r"^\s+([a-z][a-z0-9_.]*)\s")
ADDR_RE = re.compile(r"//\s+([0-9a-fA-F]{6,}):")
FUNC_HDR = re.compile(r"^[0-9a-f]{16} <(.+)>:$")
META = {
    ".group_segment_fixed_size": "lds_bytes",
    ".private_segment_fixed_size": "scratch_bytes",
    ".sgpr_count": "sgpr",
    ".vgpr_count": "vgpr",
    ".agpr_count": "agpr",
}


def run(argv, timeout=300):
    p = subprocess.run([str(a) for a in argv], capture_output=True,
                       text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def compile_ir(src: Path, ll: Path):
    argv = [CLANG, "-x", "hip", f"--offload-arch={ARCH}", "-O3", "-std=c++17",
            "-fPIC", "-nogpulib", "--cuda-device-only", "-S", "-emit-llvm", "-w"]
    for inc in INCLUDE:
        argv += ["-I", inc]
    argv += [src, "-o", ll]
    return run(argv)


def metadata(obj: Path):
    rc, out, _ = run([READELF, "-n", obj])
    kernels, cur, in_block = [], None, False
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("amdhsa.kernels:"):
            in_block = True
            continue
        if not in_block:
            continue
        if s.startswith("- .args:") or (s.startswith("- ") and ".name" in s):
            if cur:
                kernels.append(cur)
            cur = {}
            continue
        if cur is None:
            continue
        m = re.match(r"^([.\w]+):\s+(.*)$", s)
        if m and m.group(1) in META:
            val = m.group(2).strip()
            cur[META[m.group(1)]] = int(val) if val.isdigit() else val.strip("'\"")
    if cur:
        kernels.append(cur)
    return kernels


def disassemble(obj: Path):
    rc, out, err = run([OBJDUMP, "-d", obj])
    if rc != 0:
        return None, err
    hist: dict[str, int] = {}
    spill = 0
    for line in out.splitlines():
        hdr = FUNC_HDR.match(line.strip())
        if hdr:
            continue
        m = INS_RE.match(line)
        if not m or not ADDR_RE.search(line):
            continue
        mn = m.group(1).rstrip(".")
        hist[mn] = hist.get(mn, 0) + 1
        if "spill" in mn or "reload" in mn:
            spill += 1

    def cnt(prefix):
        return sum(v for k, v in hist.items() if k.startswith(prefix))

    summary = {
        "instructions": sum(hist.values()),
        "v_mmac": cnt("v_mmac"),
        "v_mfma": cnt("v_mfma"),
        "v_fma": cnt("v_fma_"),
        "v_fmac": cnt("v_fmac_"),
        "v_pk_fma": cnt("v_pk_fma"),
        "ds_read": cnt("ds_read"),
        "ds_write": cnt("ds_write"),
        "flat_load": cnt("flat_load"),
        "flat_store": cnt("flat_store"),
        "spill_instructions": spill,
    }
    return summary, err


def main():
    work = REPO / "acceptance" / "checks_moe_decode" / "work"
    work.mkdir(parents=True, exist_ok=True)
    out_json = REPO / "acceptance" / "checks_moe_decode" / "isa_report.json"

    rec = {
        "method": {
            "pipeline": "clang++ -S -emit-llvm (IR @ -O3) -> llc -mcpu=gfx936 -O3 -filetype=obj -> llvm-objdump/readelf",
            "arch": ARCH,
            "note": "Static instruction counts are a codegen snapshot, NOT a utilization, bandwidth or performance metric. mmac count is not a matrix-core utilization indicator.",
            "device_status": "HIP kernels offline-compiled only; NOT run on a DCU in this phase.",
        },
        "kernels": [],
    }

    for kid, rel in KERNELS:
        src = SRC / rel
        krec = {"kernel": kid, "source": str(Path("ops/gfx906/src/moe") / rel)}
        if not src.is_file():
            krec["failure"] = f"source missing: {src}"
            rec["kernels"].append(krec)
            continue

        ll = work / f"{kid}.ll"
        rc, _, err = compile_ir(src, ll)
        if rc != 0:
            krec["failure"] = "IR: " + err[-400:]
            rec["kernels"].append(krec)
            continue
        obj = work / f"{kid}.o"
        rc, _, lerr = run([LLC, "-march=amdgcn", "-mcpu=gfx936", "-O3",
                           "-filetype=obj", str(ll), "-o", str(obj)])
        if rc != 0:
            krec["failure"] = "llc: " + lerr[-300:]
            rec["kernels"].append(krec)
            continue

        dis, derr = disassemble(obj)
        metas = metadata(obj)
        agg = {"vgpr": None, "sgpr": None, "lds_bytes": None,
               "scratch_bytes": None, "agpr": None, "kernel_count": len(metas)}
        if metas:
            for f in ("vgpr", "sgpr", "lds_bytes", "scratch_bytes", "agpr"):
                vals = [m[f] for m in metas if isinstance(m.get(f), int)]
                agg[f] = max(vals) if vals else None

        krec["isa"] = dis
        krec["resources"] = agg
        krec["spill"] = bool((agg["scratch_bytes"] or 0) > 0
                             or (dis and dis["spill_instructions"] > 0))
        # Explicit verdicts required by the decode MoE spec.
        krec["verdict"] = {
            "mmac_zero": dis is not None and dis["v_mmac"] == 0 and dis["v_mfma"] == 0,
            "no_register_overflow": bool(agg["vgpr"] is not None and agg["vgpr"] <= 256
                                         and not krec["spill"]),
        }
        rec["kernels"].append(krec)

    # Top-level explicit answer for the GEMV kernel.
    gemv = next((k for k in rec["kernels"] if k["kernel"] == "moe_gemv_decode"), {})
    rec["gemv_mmac_is_zero"] = bool(gemv.get("verdict", {}).get("mmac_zero"))
    rec["gemv_spill"] = gemv.get("spill")
    rec["gemv_vgpr"] = (gemv.get("resources") or {}).get("vgpr")

    out_json.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    print(f"ISA report -> {out_json}")
    for k in rec["kernels"]:
        print(k["kernel"], "mmac=", k.get("isa", {}).get("v_mmac"),
              "vgpr=", (k.get("resources") or {}).get("vgpr"),
              "spill=", k.get("spill"))


if __name__ == "__main__":
    main()
