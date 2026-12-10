"""B12/B13/PLE offline gfx936 compile audit (CPU-only, no accelerator).

Pipeline per source, mirroring acceptance/gpu_offline/a06_hsaco_audit.py:

    .hip --(clang++ -x hip, device-only, -S -emit-llvm, -O3)--> .ll
         --(llc -march=amdgcn -mcpu=gfx936 -filetype=obj)--> .o
         --(llvm-readelf -n/-s, llvm-objdump -d)--> manifest

No device is opened, no weight is loaded, Slurm never appears in product
code. The audit records per-kernel instruction count, v_mmac / v_pk_fma /
v_fma buckets, VGPR/SGPR, LDS bytes and scratch bytes.

Run (CPU node):
    PYTHONPATH=$PWD:$Q4SP:$PWD/acceptance $Q4PY -m \
        acceptance.checks_b12.compile_audit_b12
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(os.environ.get("Q4REPO", "/public/home/ac9nhstknb/q4main"))
SRC = REPO / "ops" / "gfx906" / "src"
DTK = Path(os.environ.get("Q4DTK", "/public/software/compiler/dtk-26.04"))
LLVM = DTK / "llvm"
AILLVM = DTK / "aillvm"

CLANG = LLVM / "bin" / "clang++"
LLC = LLVM / "bin" / "llc"
READELF = LLVM / "bin" / "llvm-readelf"
LLD = LLVM / "bin" / "ld.lld"
OBJDUMP = AILLVM / "bin" / "llvm-objdump"

OUT_DIR = REPO / "acceptance" / "checks_b12"
EVIDENCE = REPO / "acceptance" / "evidence" / "hsaco_gfx936_b12"
ARCH = "gfx936:sramecc+:xnack-"
INCLUDE = [DTK / "include", SRC, SRC / "gemv"]
SPILL_FLAG_BYTES = 32 * 1024

SOURCES = [
    SRC / "engram" / "engram_gather.hip",
    SRC / "mtp" / "mtp_verify.hip",
    SRC / "ple" / "ple_shortconv.hip",
]

KERNEL_FIELDS = {
    ".name": "name",
    ".symbol": "symbol",
    ".kernarg_segment_size": "kernarg_bytes",
    ".group_segment_fixed_size": "lds_bytes",
    ".private_segment_fixed_size": "scratch_bytes",
    ".wavefront_size": "wavefront",
    ".sgpr_count": "sgpr",
    ".vgpr_count": "vgpr",
    ".agpr_count": "agpr",
    ".kernarg_segment_align": "kernarg_align",
}

INS_RE = re.compile(r"^\s+([a-z][a-z0-9_.]*)\s")
ADDR_RE = re.compile(r"//\s+([0-9a-fA-F]{6,}):")
FUNC_HDR = re.compile(r"^[0-9a-f]{16} <(.+)>:$")
GLOBAL_KERNEL_RE = re.compile(r"__global__\s+[\w:<>\s\*]+\s+(\w+)\s*\(")

BUCKETS = [
    ("v_mfma", lambda n: n.startswith("v_mfma")),
    ("v_mmac", lambda n: n.startswith("v_mmac")),
    ("v_mac", lambda n: n.startswith("v_mac") and not n.startswith("v_mmac")
     and not n.startswith("v_mfma")),
    ("v_fma", lambda n: n.startswith("v_fma") and not n.startswith("v_pk_fma")),
    ("v_pk_fma", lambda n: n.startswith("v_pk_fma")),
    ("v_dot", lambda n: n.startswith("v_dot")),
    ("ds", lambda n: n.startswith("ds_")),
    ("global_load", lambda n: n.startswith("global_load")),
    ("global_load_wide", lambda n: n in ("global_load_dwordx2",
                                         "global_load_dwordx3",
                                         "global_load_dwordx4")),
    ("buffer_load", lambda n: n.startswith("buffer_load")),
    ("flat_load", lambda n: n.startswith("flat_load")),
]


def run(argv, timeout=300):
    p = subprocess.run([str(a) for a in argv], capture_output=True, text=True,
                       timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def first_errors(err, n=4):
    return [l.strip() for l in (err or "").splitlines() if "error:" in l][:n]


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
        if m and m.group(1) in KERNEL_FIELDS:
            key = KERNEL_FIELDS[m.group(1)]
            val = m.group(2).strip().strip("'\"")
            cur[key] = int(val) if val.isdigit() else val
    if cur:
        kernels.append(cur)
    return kernels, err


def disassemble(obj: Path):
    rc, out, err = run([OBJDUMP, "-d", obj])
    if rc != 0:
        return None, err
    funcs, cur, unknown = {}, None, 0
    hist, func_hist = {}, {}
    for line in out.splitlines():
        hdr = FUNC_HDR.match(line.strip())
        if hdr:
            cur = hdr.group(1)
            funcs.setdefault(cur, 0)
            func_hist.setdefault(cur, {})
            continue
        m = INS_RE.match(line)
        if not m or not ADDR_RE.search(line):
            continue
        mnem = m.group(1).rstrip(".")
        hist[mnem] = hist.get(mnem, 0) + 1
        if cur:
            funcs[cur] = funcs.get(cur, 0) + 1
            func_hist[cur][mnem] = func_hist[cur].get(mnem, 0) + 1
        if "<unknown>" in line:
            unknown += 1
    return {"instructions": sum(funcs.values()), "unknown": unknown,
            "by_mnemonic": hist, "by_function": funcs,
            "func_hist": func_hist}, None


def tally(hist: dict) -> dict:
    out = {k: 0 for k, _ in BUCKETS}
    for mnem, cnt in hist.items():
        for key, pred in BUCKETS:
            if pred(mnem):
                out[key] += cnt
    return out


def audit_one(src: Path, work: Path):
    rel = src.relative_to(REPO)
    tag = str(src.relative_to(SRC)).replace("/", "_").removesuffix(".hip")
    ll = work / f"{tag}.ll"
    obj = work / f"{tag}.o"
    hsaco = EVIDENCE / f"{tag}.hsaco"

    text = src.read_text(errors="replace")
    decls = GLOBAL_KERNEL_RE.findall(text)
    rec = {"source_rel": str(rel), "tag": tag,
           "source_kernel_decls": len(decls), "failures": [], "warnings": [],
           "kernels": [], "totals": {}, "status": "pending"}

    argv = [CLANG, "-x", "hip", f"--offload-arch={ARCH}", "-nogpulib",
            "--cuda-device-only", "-O3", "-std=c++17", "-fPIC",
            "-S", "-emit-llvm", "-w"]
    for inc in INCLUDE:
        argv += ["-I", str(inc)]
    argv += [str(src), "-o", str(ll)]
    rc1, _, err1 = run(argv)
    if rc1 != 0 or not ll.is_file():
        rec["failures"] += ["front-end: " + e for e in first_errors(err1)]
        rec["status"] = "failed" if "__global__" in text else "host_only"
        return rec

    rc2, _, err2 = run([LLC, "-march=amdgcn", "-mcpu=gfx936",
                        "-filetype=obj", str(ll), "-o", str(obj)])
    if rc2 != 0 or not obj.is_file():
        rec["status"] = "failed"
        rec["failures"].append("llc: " + (err2.strip().splitlines() or ["?"])[-1][:300])
        return rec

    kernels, meta_err = metadata(obj)
    if not kernels:
        rec["status"] = "failed" if "__global__" in text else "host_only"
        rec["failures"].append("no kernel metadata" +
                               (f": {meta_err}" if meta_err else ""))
        return rec

    # Best-effort packaging; relocatable ELF retained if lld cannot resolve
    # the device builtins under -nogpulib.
    rc3, _, err3 = run([LLD, "-shared", "--unresolved-symbols=ignore-all",
                        "-o", str(hsaco), str(obj)])
    if rc3 != 0 or not hsaco.is_file():
        import shutil
        shutil.copyfile(obj, hsaco)
        rec["warnings"].append("lld packaging failed; retained llc ELF")

    dis, dis_err = disassemble(obj)
    if dis is None:
        rec["status"] = "failed"
        rec["failures"].append("objdump: " + (dis_err or "")[:200])
        return rec

    for k in kernels:
        name = k.get("name", "?")
        hist = dis["func_hist"].get(name, {})
        kern = {
            "name": name,
            "instructions": dis["by_function"].get(name, 0),
            "vgpr": k.get("vgpr"), "sgpr": k.get("sgpr"),
            "agpr": k.get("agpr"),
            "lds_bytes": k.get("lds_bytes", 0),
            "scratch_bytes": k.get("scratch_bytes", 0),
            "kernarg_bytes": k.get("kernarg_bytes"),
            "wavefront": k.get("wavefront"),
            "counts": tally(hist),
        }
        if (k.get("scratch_bytes") or 0) > SPILL_FLAG_BYTES:
            rec["failures"].append(
                f"{name}: scratch {k['scratch_bytes']} B > {SPILL_FLAG_BYTES} B")
        rec["kernels"].append(kern)

    totals = {"instructions": dis["instructions"], "kernels": len(kernels)}
    totals.update(tally(dis["by_mnemonic"]))
    rec["totals"] = totals
    rec["status"] = "failed" if rec["failures"] else "ok"
    return rec


def main():
    for tool in (CLANG, LLC, READELF, OBJDUMP):
        if not tool.is_file():
            print(json.dumps({"error": f"missing tool {tool}"}))
            return 2
    work = EVIDENCE / "_work"
    work.mkdir(parents=True, exist_ok=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)

    recs = []
    missing = [str(s) for s in SOURCES if not s.is_file()]
    for src in SOURCES:
        if src.is_file():
            recs.append(audit_one(src, work))
        else:
            recs.append({"source_rel": str(src.relative_to(REPO)), "status": "missing",
                         "failures": ["source file absent"], "kernels": [], "totals": {}})

    summary = {
        "sources": len(recs),
        "ok": sum(1 for r in recs if r["status"] == "ok"),
        "failed": sum(1 for r in recs if r["status"] == "failed"),
        "host_only": sum(1 for r in recs if r["status"] == "host_only"),
        "missing": len(missing),
        "kernels": sum(len(r["kernels"]) for r in recs),
        "instructions": sum(r["totals"].get("instructions", 0) for r in recs),
    }
    for bk, _ in BUCKETS:
        summary[bk] = sum(r["totals"].get(bk, 0) for r in recs)

    manifest = {
        "arch": ARCH,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "sources": recs,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "audit_b12.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False))

    print(json.dumps({"summary": summary}, indent=1))
    for r in recs:
        isa = r["totals"]
        print(f"{r['status'].upper():9s} {r['source_rel']:42s} "
              f"k={len(r['kernels'])} ins={isa.get('instructions',0)} "
              f"mmac={isa.get('v_mmac',0)} pk_fma={isa.get('v_pk_fma',0)} "
              f"fma={isa.get('v_fma',0)}", file=sys.stderr)
        for f in r["failures"]:
            print(f"     - {f}", file=sys.stderr)
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
