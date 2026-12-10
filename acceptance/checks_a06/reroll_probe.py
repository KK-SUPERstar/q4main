"""A06 follow-up: quantify how the static v_mmac count of gemm_dumma changes
with llc optimization level, to prove the static number is a codegen artifact
(llc re-roll) rather than a matrix-core utilization metric.

Offline CPU-only. IR is emitted once at -O3; llc is then run at -O0/-O1/-O2/-O3
and default. For each level we count static v_mmac, ds_*, flat_load/store,
global_load/store. IR call sites vs declares are counted separately.

Usage:
    python3 reroll_probe.py <work-dir>
"""
from __future__ import annotations
import json, os, re, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "ops" / "gfx906" / "src"
DTK = Path(os.environ.get("Q4DTK", "/public/software/compiler/dtk-26.04"))
CLANG = DTK / "llvm" / "bin" / "clang++"
LLC = DTK / "llvm" / "bin" / "llc"
OBJDUMP = DTK / "aillvm" / "bin" / "llvm-objdump"
INCLUDE = [DTK / "include", SRC, SRC / "gemv", SRC / "moe", SRC / "gdn", SRC / "lib"]
ARCH = "gfx936:sramecc+:xnack-"
SRC_REL = "gemm/gemm_dumma.hip"

INS_RE = re.compile(r"^\s+([a-z][a-z0-9_.]*)\s")
ADDR_RE = re.compile(r"//\s+([0-9a-fA-F]{6,}):")


def run(argv, timeout=300):
    p = subprocess.run([str(a) for a in argv], capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def main():
    work = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("Q4_AUDIT_WORK", "/tmp/a06-reroll"))
    work.mkdir(parents=True, exist_ok=True)
    src = SRC / SRC_REL
    rec = {"source": str(src.relative_to(REPO)), "levels": []}

    ir = work / "dumma.ll"
    argv = [CLANG, "-x", "hip", f"--offload-arch={ARCH}", "-O3", "-std=c++17", "-fPIC",
            "-nogpulib", "--cuda-device-only", "-S", "-emit-llvm", "-w"]
    for inc in INCLUDE:
        argv += ["-I", inc]
    argv += [src, "-o", ir]
    rc, _, err = run(argv)
    if rc != 0:
        rec["failures"] = ["IR: " + err[-400:]]
        print(json.dumps(rec, indent=1)); return 1
    ir_text = ir.read_text(errors="replace")
    rec["ir"] = {
        "mmac_call_sites": len(re.findall(r"tail call.*@llvm\.amdgcn\.mmac", ir_text)),
        "mmac_declares": len(re.findall(r"declare.*@llvm\.amdgcn\.mmac", ir_text)),
        "mmac_total_refs": len(re.findall(r"@llvm\.amdgcn\.mmac", ir_text)),
    }

    levels = ["default", "-O0", "-O1", "-O2", "-O3"]
    for lv in levels:
        obj = work / f"dumma_{lv.replace('-','')}.o"
        llc_argv = [LLC, "-march=amdgcn", "-mcpu=gfx936", "-filetype=obj"]
        if lv != "default":
            llc_argv.append(lv)
        llc_argv += [ir, "-o", obj]
        rc, _, err = run(llc_argv)
        if rc != 0:
            rec["levels"].append({"level": lv, "failures": err[-200:]}); continue
        _, out, _ = run([OBJDUMP, "-d", obj])
        hist = {}; ins = 0
        for line in out.splitlines():
            m = INS_RE.match(line)
            if not m or not ADDR_RE.search(line):
                continue
            mn = m.group(1).rstrip(".")
            ins += 1; hist[mn] = hist.get(mn, 0) + 1
        def cnt(prefix): return sum(v for k, v in hist.items() if k.startswith(prefix))
        rec["levels"].append({
            "level": lv, "instructions": ins,
            "v_mmac": cnt("v_mmac"), "v_mfma": cnt("v_mfma"),
            "ds": cnt("ds_"), "flat_load": cnt("flat_load"), "flat_store": cnt("flat_store"),
            "global_load": cnt("global_load"), "global_store": cnt("global_store"),
            "v_pk_fma": cnt("v_pk_fma"),
        })
    print(json.dumps(rec, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
