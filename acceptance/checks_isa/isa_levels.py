"""ISA audit: optimization-level (-O0 / -O2 / -O3) codegen comparison across kernels.

Offline, CPU-only. No GPU/DCU is requested or touched. Pipeline mirrors the A06
two-stage route that is known to work on this DTK:

    clang++ -x hip --offload-arch=gfx936:sramecc+:xnack- --cuda-device-only
            -S -emit-llvm   ->  IR (.ll), emitted once per kernel at -O3
    llc -march=amdgcn -mcpu=gfx936 <level> -filetype=obj  ->  relocatable ELF
    llvm-objdump -d  ->  static instruction histogram
    llvm-readelf -n  ->  kernel resource metadata (VGPR/SGPR/LDS/scratch)

Method caveat (matches A06 seed reroll_probe.py): the IR is optimized once at
-O3 and re-rolled by llc at each level; the -O0 numbers therefore reflect
llc/backend codegen level, not a fully unoptimized frontend. Static instruction
counts are a codegen artifact, NOT a utilization or performance metric.

Usage:
    python3 isa_levels.py [work-dir] [out-json]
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
OBJDUMP = DTK / "aillvm" / "bin" / "llvm-objdump"
READELF = DTK / "llvm" / "bin" / "llvm-readelf"
ARCH = "gfx936:sramecc+:xnack-"
INCLUDE = [DTK / "include", SRC, SRC / "gemv", SRC / "moe", SRC / "gdn", SRC / "lib"]

KERNELS = [
    ("gemm_dumma", "gemm/gemm_dumma.hip"),
    ("engram_gather", "engram/engram_gather.hip"),
    ("ple_shortconv", "ple/ple_shortconv.hip"),
]
LEVELS = ["-O0", "-O2", "-O3"]

INS_RE = re.compile(r"^\s+([a-z][a-z0-9_.]*)\s")
ADDR_RE = re.compile(r"//\s+([0-9a-fA-F]{6,}):")
FUNC_HDR = re.compile(r"^[0-9a-f]{16} <(.+)>:$")
META_FIELDS = {
    ".name": "name",
    ".group_segment_fixed_size": "lds_bytes",
    ".private_segment_fixed_size": "scratch_bytes",
    ".wavefront_size": "wavefront",
    ".sgpr_count": "sgpr",
    ".vgpr_count": "vgpr",
    ".agpr_count": "agpr",
}
BRANCH_PREFIXES = ("s_branch", "s_cbranch", "v_cbranch", "s_setpc")


def run(argv, timeout=300):
    p = subprocess.run([str(a) for a in argv], capture_output=True,
                       text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def compile_ir(src: Path, ll: Path):
    argv = [CLANG, "-x", "hip", f"--offload-arch={ARCH}", "-O3",
            "-std=c++17", "-fPIC", "-nogpulib", "--cuda-device-only",
            "-S", "-emit-llvm", "-w"]
    for inc in INCLUDE:
        argv += ["-I", inc]
    argv += [src, "-o", ll]
    return run(argv), argv


def metadata(obj: Path):
    rc, out, err = run([READELF, "-n", obj])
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
        if m and m.group(1) in META_FIELDS:
            key = META_FIELDS[m.group(1)]
            val = m.group(2).strip()
            cur[key] = int(val) if val.isdigit() else val.strip("'\"")
    if cur:
        kernels.append(cur)
    return kernels, err


def disassemble(obj: Path):
    rc, out, err = run([OBJDUMP, "-d", obj])
    if rc != 0:
        return None, err
    hist: dict[str, int] = {}
    funcs: dict[str, int] = {}
    cur = None
    spill_ins = 0
    for line in out.splitlines():
        hdr = FUNC_HDR.match(line.strip())
        if hdr:
            cur = hdr.group(1)
            funcs.setdefault(cur, 0)
            continue
        m = INS_RE.match(line)
        if not m or not ADDR_RE.search(line):
            continue
        mn = m.group(1).rstrip(".")
        hist[mn] = hist.get(mn, 0) + 1
        if cur:
            funcs[cur] = funcs.get(cur, 0) + 1
        if "spill" in mn or "reload" in mn:
            spill_ins += 1

    def cnt(prefix):
        return sum(v for k, v in hist.items() if k.startswith(prefix))

    summary = {
        "instructions": sum(hist.values()),
        "v_mmac": cnt("v_mmac"),
        "v_mfma": cnt("v_mfma"),
        "v_pk_fma": cnt("v_pk_fma"),
        "v_fma": cnt("v_fma_"),
        "v_fmac": cnt("v_fmac_"),
        "ds_read": cnt("ds_read"),
        "ds_write": cnt("ds_write"),
        "ds_other": cnt("ds_") - cnt("ds_read") - cnt("ds_write"),
        "flat_load": cnt("flat_load"),
        "flat_store": cnt("flat_store"),
        "global_load": cnt("global_load"),
        "global_store": cnt("global_store"),
        "branches": sum(v for k, v in hist.items()
                         if k.startswith(BRANCH_PREFIXES)),
        "distinct_funcs": len(funcs),
        "spill_instructions": spill_ins,
    }
    return summary, err


def main():
    work = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        os.environ.get("Q4_ISA_WORK", "/tmp/isa_levels"))
    work.mkdir(parents=True, exist_ok=True)
    out_json = Path(sys.argv[2]) if len(sys.argv) > 2 else (
        REPO / "acceptance" / "checks_isa" / "isa_levels.json")

    rec = {
        "method": {
            "pipeline": "clang++ -S -emit-llvm (IR @ -O3) -> llc -mcpu=gfx936 <level> -filetype=obj",
            "arch": ARCH,
            "note": "Static instruction counts are a codegen snapshot, NOT a utilization "
                    "or performance metric. mmac count can vary with codegen path and is "
                    "not a matrix-core utilization indicator.",
            "ir_optimization": "-O3 once; per-level re-roll happens in llc",
        },
        "kernels": [],
    }

    for kid, rel in KERNELS:
        src = SRC / rel
        krec = {"kernel": kid, "source": str(src.relative_to(REPO)), "levels": []}
        if not src.is_file():
            krec["failure"] = f"source missing: {src}"
            rec["kernels"].append(krec)
            continue

        ll = work / f"{kid}.ll"
        (rc, _, err), _ = compile_ir(src, ll)
        if rc != 0:
            krec["failure"] = "IR: " + err[-400:]
            rec["kernels"].append(krec)
            continue

        for lv in LEVELS:
            obj = work / f"{kid}_{lv.lstrip('-')}.o"
            llc_argv = [LLC, "-march=amdgcn", "-mcpu=gfx936", lv,
                        "-filetype=obj", str(ll), "-o", str(obj)]
            rc, _, lerr = run(llc_argv)
            lrec: dict = {"level": lv}
            if rc != 0:
                lrec["failure"] = "llc: " + lerr[-300:]
                krec["levels"].append(lrec)
                continue
            dis, derr = disassemble(obj)
            if dis is None:
                lrec["failure"] = "objdump: " + derr[-300:]
                krec["levels"].append(lrec)
                continue
            metas, _ = metadata(obj)
            # Aggregate resource metadata across the kernel(s) in this object.
            agg = {"vgpr": None, "sgpr": None, "lds_bytes": None,
                   "scratch_bytes": None, "wavefront": None, "agpr": None,
                   "kernels": metas}
            if metas:
                for f in ("vgpr", "sgpr", "lds_bytes", "scratch_bytes",
                          "wavefront", "agpr"):
                    vals = [m[f] for m in metas if isinstance(m.get(f), int)]
                    agg[f] = max(vals) if vals else None
            lrec.update(dis)
            lrec["resources"] = agg
            lrec["spill"] = bool(
                (agg["scratch_bytes"] or 0) > 0 or dis["spill_instructions"] > 0)
            krec["levels"].append(lrec)
        rec["kernels"].append(krec)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rec, indent=1, ensure_ascii=False),
                        encoding="utf-8")
    print(json.dumps(rec, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
