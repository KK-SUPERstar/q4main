"""B01 diagnostic: compile one gfx936 source and capture where the matrix MMA
instructions are (or are lost), at -O3.

Offline only: no device, no GPU/DCU request. Two-stage build mirroring
acceptance/gpu_offline/offline_audit.py:

    clang++ -S -emit-llvm -O3 -> llc -filetype=obj -> llvm-objdump -d

The report separates:
  * IR-level builtin calls (does the front-end actually emit mmac intrinsics?)
  * disassembly-level v_mmac/v_mfma (did the backend keep them?)
  * per-function mmac distribution (outline vs inline)
  * kernel metadata: vgpr/sgpr/lds/scratch/wavefront

Usage:
    python3 diag_dumma.py <source-rel-under-src> <variant> <work-dir>
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "ops" / "gfx906" / "src"
DTK = Path(os.environ.get("Q4DTK", "/public/software/compiler/dtk-26.04"))
CLANG = DTK / "llvm" / "bin" / "clang++"
LLC = DTK / "llvm" / "bin" / "llc"
READELF = DTK / "llvm" / "bin" / "llvm-readelf"
OBJDUMP = DTK / "aillvm" / "bin" / "llvm-objdump"
INCLUDE = [DTK / "include", SRC, SRC / "gemv"]
ARCH = "gfx936:sramecc+:xnack-"

KERNEL_FIELDS = {
    ".name": "name",
    ".kernarg_segment_size": "kernarg_bytes",
    ".group_segment_fixed_size": "lds_bytes",
    ".private_segment_fixed_size": "scratch_bytes",
    ".wavefront_size": "wavefront",
    ".vgpr_count": "vgpr",
    ".sgpr_count": "sgpr",
    ".vgpr_spill_count": "vgpr_spill",
}

INS_RE = re.compile(r"^\s+([a-z][a-z0-9_.]*)\s")
ADDR_RE = re.compile(r"//\s+([0-9a-fA-F]{6,}):")
FUNC_RE = re.compile(r"^[0-9a-f]{16} <(.+)>:$")


def run(argv, timeout=300):
    p = subprocess.run([str(a) for a in argv], capture_output=True, text=True,
                       timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def main():
    rel = sys.argv[1] if len(sys.argv) > 1 else "gemm/gemm_dumma.hip"
    variant = sys.argv[2] if len(sys.argv) > 2 else "baseline"
    work = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(os.environ.get(
        "Q4_AUDIT_WORK", "/tmp/a06-diag"))
    work.mkdir(parents=True, exist_ok=True)
    src = SRC / rel

    rec = {"source": str(src.relative_to(REPO)), "variant": variant,
           "failures": []}

    ir = work / "dumma.ll"
    obj = work / "dumma.o"

    # 1) IR
    argv = [CLANG, "-x", "hip", f"--offload-arch={ARCH}", "-O3", "-nogpulib",
            "--cuda-device-only", "-S", "-emit-llvm", "-w"]
    for inc in INCLUDE:
        argv += ["-I", inc]
    argv += [src, "-o", ir]
    rc, _, err = run(argv)
    if rc != 0 or not ir.is_file():
        rec["failures"].append("IR: " + "; ".join(
            l.strip() for l in err.splitlines() if "error:" in l)[:400])
        print(json.dumps(rec, indent=1))
        return 1
    ir_text = ir.read_text(errors="replace")
    ir_intr = {}
    for line in ir_text.splitlines():
        for m in re.finditer(r"@(llvm\.amdgcn\.[A-Za-z0-9_]+)", line):
            ir_intr[m.group(1)] = ir_intr.get(m.group(1), 0) + 1
    rec["ir"] = {
        "bytes": ir.stat().st_size,
        "mmac_builtin_calls": sum(v for k, v in ir_intr.items()
                                   if "mmac" in k),
        "mfma_builtin_calls": sum(v for k, v in ir_intr.items()
                                   if "mfma" in k),
        "intrinsics": dict(sorted(ir_intr.items(),
                                  key=lambda kv: -kv[1])[:20]),
    }

    # 2) object
    rc, _, err = run([LLC, "-march=amdgcn", "-mcpu=gfx936", "-filetype=obj",
                      ir, "-o", obj])
    if rc != 0 or not obj.is_file():
        rec["failures"].append("llc: " + (err.strip().splitlines() or ["?"])[-1][:400])
        print(json.dumps(rec, indent=1))
        return 1
    rec["obj_bytes"] = obj.stat().st_size

    # 3) metadata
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
        if m and m.group(1) in KERNEL_FIELDS:
            val = m.group(2).strip()
            cur[KERNEL_FIELDS[m.group(1)]] = int(val) if val.isdigit() else val.strip("'\"")
    if cur:
        kernels.append(cur)
    rec["kernels"] = kernels

    # 4) disassembly
    rc, out, err = run([OBJDUMP, "-d", obj])
    if rc != 0:
        rec["failures"].append("objdump: " + (err or "")[:200])
        print(json.dumps(rec, indent=1))
        return 1
    (work / "dumma.disasm.txt").write_text(out)
    funcs, cur, ins = {}, None, 0
    hist = {}
    mmac_lines = []
    for line in out.splitlines():
        hdr = FUNC_RE.match(line.strip())
        if hdr:
            cur = hdr.group(1)
            funcs.setdefault(cur, {"ins": 0, "v_mmac": 0, "v_mfma": 0})
            continue
        m = INS_RE.match(line)
        if not m or not ADDR_RE.search(line):
            continue
        mn = m.group(1).rstrip(".")
        ins += 1
        hist[mn] = hist.get(mn, 0) + 1
        if cur:
            funcs[cur]["ins"] += 1
            if mn.startswith("v_mmac"):
                funcs[cur]["v_mmac"] += 1
                mmac_lines.append((cur, line.strip()))
            elif mn.startswith("v_mfma"):
                funcs[cur]["v_mfma"] += 1
    rec["isa"] = {
        "instructions": ins,
        "v_mmac": sum(v["v_mmac"] for v in funcs.values()),
        "v_mfma": sum(v["v_mfma"] for v in funcs.values()),
        "v_fma": sum(v for k, v in hist.items() if k.startswith("v_fma")),
        "v_fmac": sum(v for k, v in hist.items() if k.startswith("v_fmac")),
        "functions": funcs,
        "mmac_lines": mmac_lines,
        "top": dict(sorted(hist.items(), key=lambda kv: -kv[1])[:12]),
    }
    print(json.dumps(rec, indent=1, ensure_ascii=False))
    return 0 if not rec["failures"] else 1


if __name__ == "__main__":
    sys.exit(main())
