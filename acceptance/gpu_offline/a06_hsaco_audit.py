"""A06: full HSACO compilation + gfx936 MFMA/ISA audit.

Boundary: this script only touches acceptance/gpu_offline,
acceptance/evidence/hsaco_gfx936 and acceptance/reports. It reuses the source
list and the metadata/ISA parsing conventions established in offline_audit.py
(24 .hip sources under ops/gfx906/src).

Pipeline per source (CPU-only, no accelerator requested):

    .hip --(clang++ -x hip, device only, -emit-llvm)--> .ll
         --(llc -march=amdgcn -mcpu=gfx936 -filetype=obj)--> .o
         --(ld.lld -shared)--> .hsaco (gfx936 code object)
         --(llvm-readelf -n / -s, llvm-objdump -d)--> manifest records

No device is opened, no model weight is loaded, and Slurm never appears in any
product code path.
"""
from __future__ import annotations

import hashlib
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
MC = AILLVM / "bin" / "llvm-mc"
MCA = AILLVM / "bin" / "llvm-mca"

EVIDENCE = REPO / "acceptance" / "evidence" / "hsaco_gfx936"
REPORTS = REPO / "acceptance" / "reports"
ARCH = "gfx936:sramecc+:xnack-"
INCLUDE = [DTK / "include", SRC, SRC / "gemv"]
SPILL_FLAG_BYTES = 32 * 1024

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


def run(argv, timeout=300):
    p = subprocess.run([str(a) for a in argv], capture_output=True, text=True,
                        timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def first_errors(err, n=4):
    return [l.strip() for l in (err or "").splitlines() if "error:" in l][:n]


def compile_ir(src: Path, ll: Path):
    argv = [CLANG, "-x", "hip", f"--offload-arch={ARCH}", "-nogpulib",
            "--cuda-device-only", "-S", "-emit-llvm", "-w"]
    for inc in INCLUDE:
        argv += ["-I", inc]
    argv += [src, "-o", ll]
    return run(argv), argv


def lower(ll: Path, obj: Path):
    argv = [LLC, "-march=amdgcn", "-mcpu=gfx936", "-filetype=obj", ll, "-o", obj]
    return run(argv), argv


def package(obj: Path, hsaco: Path):
    """Produce a loadable code object.

    Primary: ld.lld -shared. The device-only build links no OCML/ockl device
    libraries, so unresolved device builtins may remain; lld is retried with
    unresolved symbols ignored. If linking still fails the llc relocatable
    amdhsa ELF itself is retained as the code object (it carries the kernel
    metadata and disassembly), matching what offline_audit.py audits.
    """
    attempts = [
        ([LLD, "-shared", "-o", hsaco, obj], "ld.lld-shared"),
        ([LLD, "-shared", "--unresolved-symbols=ignore-all", "-o", hsaco, obj],
         "ld.lld-shared-unresolved-ignore"),
    ]
    last = None
    for argv, method in attempts:
        rc, out, err = run(argv)
        last = (rc, out, err, argv, method)
        if rc == 0 and hsaco.is_file():
            return (rc, out, err), argv, method
    return last[:3], last[3], last[4]


def metadata(obj: Path):
    """Parse .amdgpu_metadata kernel block from readelf -n."""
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
            val = m.group(2).strip()
            cur[key] = int(val) if val.isdigit() else val.strip("'\"")
    if cur:
        kernels.append(cur)
    return kernels, err


def arg_spans(obj: Path):
    rc, out, _ = run([READELF, "-n", obj])
    spans, cur, pending = [], [], None
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("- .args:"):
            if cur or pending is not None:
                spans.append(cur)
            cur, pending = [], None
            continue
        m = re.match(r"^-\s*\.offset:\s*(\d+)$", s)
        if m:
            pending = int(m.group(1))
            continue
        m = re.match(r"^\.size:\s+(\d+)$", s)
        if m and pending is not None:
            cur.append({"offset": pending, "size": int(m.group(1))})
            pending = None
    if cur:
        spans.append(cur)
    return spans


def symbols(obj: Path):
    rc, out, _ = run([READELF, "-s", obj])
    syms = []
    for line in out.splitlines():
        m = re.match(
            r"^\s*\d+:\s+[0-9a-f]+\s+\d+\s+(\S+)\s+(\S+)\s+(\S+)\s+\d+\s+(.+)$",
            line)
        if m:
            syms.append({"type": m.group(1), "bind": m.group(2),
                          "visibility": m.group(3), "name": m.group(4).strip()})
    return syms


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


def tally(hist: dict) -> dict:
    out = {k: 0 for k, _ in BUCKETS}
    for mnem, cnt in hist.items():
        for key, pred in BUCKETS:
            if pred(mnem):
                out[key] += cnt
    return out


def audit_one(src: Path, work: Path):
    rel = src.relative_to(REPO)
    stem = src.relative_to(SRC).with_suffix("")
    tag = str(stem).replace("/", "_")
    ll = work / f"{tag}.ll"
    obj = work / f"{tag}.o"
    hsaco = EVIDENCE / f"{tag}.hsaco"
    disasm_out = EVIDENCE / f"{tag}.disasm.txt"

    text = src.read_text(errors="replace")
    src_decls = GLOBAL_KERNEL_RE.findall(text)
    rec = {
        "source_abs": str(src),
        "source_rel": str(rel),
        "tag": tag,
        "hsaco_abs": str(hsaco),
        "sha256": None,
        "bytes": None,
        "packaged": False,
        "status": "pending",
        "source_kernel_decls": len(src_decls),
        "failures": [],
        "warnings": [],
        "compile_commands": {},
        "kernels": [],
        "totals": {},
    }

    # Stage 1: device-only IR.
    (c1, a1) = compile_ir(src, ll)
    rec["compile_commands"]["ir"] = [str(x) for x in a1]
    rc1, _, err1 = c1
    if rc1 != 0 or not ll.is_file():
        rec["failures"] += ["front-end: " + e for e in first_errors(err1)]
        if "__global__" not in text:
            rec["status"] = "host_only"
            rec["notes"] = "host-only driver; device front-end rejected host API"
        else:
            rec["status"] = "failed"
        return rec

    # Stage 2: lower to relocatable ELF.
    (c2, a2) = lower(ll, obj)
    rec["compile_commands"]["obj"] = [str(x) for x in a2]
    rc2, _, err2 = c2
    if rc2 != 0 or not obj.is_file():
        rec["status"] = "failed"
        rec["failures"].append("llc: " + (err2.strip().splitlines() or ["?"])[-1][:300])
        return rec

    kernels, meta_err = metadata(obj)
    if not kernels:
        if "__global__" in text:
            rec["status"] = "failed"
            rec["failures"].append(
                "no kernel metadata" + (f": {meta_err}" if meta_err else ""))
        else:
            rec["status"] = "host_only"
            rec["notes"] = "host driver: compiled, no device kernel to audit"
        return rec

    # Stage 3: package as code object. lld is best-effort; if it cannot link
    # the unresolved device builtins, the llc amdhsa ELF is copied to the
    # .hsaco path as the code object (it keeps kernel metadata + disasm).
    (c3, a3, method) = package(obj, hsaco)
    rec["compile_commands"]["hsaco"] = [str(x) for x in a3]
    rc3, _, err3 = c3
    if rc3 != 0 or not hsaco.is_file():
        import shutil
        shutil.copyfile(obj, hsaco)
        method = "llc-relocatable-amdhsa-elf"
        rec["warnings"].append(
            "ld.lld could not package (unresolved ockl/ocml builtins under "
            f"-nogpulib): {(err3.strip().splitlines() or ['?'])[-1][:200]}; "
            "retained llc relocatable ELF as code object")
    rec["packaged"] = True
    rec["packaging_method"] = method
    audit_obj = hsaco

    spans = arg_spans(audit_obj)
    syms = symbols(audit_obj)
    sym_by_name = {s["name"]: s for s in syms}
    dis, dis_err = disassemble(audit_obj)
    if dis is None:
        rec["status"] = "failed"
        rec["failures"].append("objdump: " + (dis_err or "")[:200])
        return rec

    # Persist raw disassembly for B02/B03 reuse.
    disasm_out.write_text(
        "\n".join(f"{k}: {v}" for k, v in dis["by_mnemonic"].items()) + "\n")

    totals = {"instructions": dis["instructions"], "kernels": len(kernels),
              "attributed": 0}
    bucket_total = tally(dis["by_mnemonic"])
    for k, args in zip(kernels, spans):
        name = k.get("name", "?")
        kern = {
            "name": name,
            "symbol": sym_by_name.get(name),
            "instructions": dis["by_function"].get(name, 0),
            "vgpr": k.get("vgpr"),
            "sgpr": k.get("sgpr"),
            "agpr": k.get("agpr"),
            "lds_bytes": k.get("lds_bytes", 0),
            "scratch_bytes": k.get("scratch_bytes", 0),
            "kernarg_bytes": k.get("kernarg_bytes"),
            "kernarg_align": k.get("kernarg_align"),
            "wavefront": k.get("wavefront"),
            "args": args,
            "checks": {},
        }
        # Per-kernel mnemonic tally from that function's own instruction group.
        kern["counts"] = tally(dis["func_hist"].get(name, {}))

        size = kern["kernarg_bytes"]
        if kern["wavefront"] not in (64, None):
            kern["checks"]["wavefront_64"] = False
            rec["failures"].append(
                f"{name}: wavefront {kern['wavefront']} != 64")
        else:
            kern["checks"]["wavefront_64"] = True
        if size is None:
            kern["checks"]["kernarg_fit"] = False
            rec["failures"].append(f"{name}: kernarg size missing")
        else:
            aligned = size % 8 == 0
            over = [a for a in args if a["offset"] + a["size"] > size]
            kern["checks"]["kernarg_aligned_8"] = aligned
            kern["checks"]["kernarg_fit"] = not over
            if not aligned:
                rec["failures"].append(f"{name}: kernarg {size} B not 8-aligned")
            if over:
                rec["failures"].append(
                    f"{name}: args past kernarg end {over} > {size}")
        scratch = kern["scratch_bytes"] or 0
        kern["checks"]["scratch_ok"] = scratch <= SPILL_FLAG_BYTES
        if scratch > SPILL_FLAG_BYTES:
            rec["failures"].append(
                f"{name}: private segment {scratch} B > {SPILL_FLAG_BYTES} B")
        if kern["symbol"] is None:
            rec["warnings"].append(f"{name}: no matching symbol in table")
        rec["kernels"].append(kern)

        totals["attributed"] += kern["instructions"]

    totals["unattributed"] = totals["instructions"] - totals["attributed"]
    rec["totals"] = {"instructions": totals["instructions"],
                     "kernels": totals["kernels"],
                     "attributed": totals["attributed"],
                     "unattributed": totals["unattributed"], **bucket_total}
    rec["sha256"] = hashlib.sha256(hsaco.read_bytes()).hexdigest()
    rec["bytes"] = hsaco.stat().st_size
    if dis["unknown"]:
        rec["failures"].append(f"{dis['unknown']} undecoded instruction(s)")
    rec["status"] = "failed" if rec["failures"] else "ok"
    return rec


def tool_versions():
    out = {}
    for key, binp in [("clang++", CLANG), ("llc", LLC), ("llvm-readelf", READELF),
                      ("ld.lld", LLD), ("llvm-objdump", OBJDUMP),
                      ("llvm-mc", MC), ("llvm-mca", MCA)]:
        try:
            rc, o, _ = run([binp, "--version"], timeout=30)
            out[key] = {"path": str(binp),
                        "version": (o.strip().splitlines() or [""])[0]}
        except Exception as exc:  # pragma: no cover - probe guard
            out[key] = {"path": str(binp), "version": f"<probe failed: {exc}>"}
    return out


def main():
    work = Path(os.environ.get("Q4_AUDIT_WORK", str(EVIDENCE / "_work")))
    work.mkdir(parents=True, exist_ok=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    for tool in (CLANG, LLC, READELF, LLD, OBJDUMP):
        if not tool.is_file():
            print(json.dumps({"error": f"missing tool {tool}"}))
            return 2

    # The A06 scope is the 24 sources tracked by offline_audit.py. Sources
    # added concurrently by another in-flight audit (e.g. the WMMA/dumma
    # probe) are listed here but excluded from this manifest; they are built
    # and audited by their own job.
    EXCLUDE = {"gemm/gemm_dumma.hip"}
    all_sources = sorted(SRC.rglob("*.hip"))
    excluded = [str(s.relative_to(SRC)) for s in all_sources
                if str(s.relative_to(SRC)) in EXCLUDE]
    sources = [s for s in all_sources
               if str(s.relative_to(SRC)) not in EXCLUDE]
    only = os.environ.get("Q4_AUDIT_ONLY")
    if only:
        wants = [w.strip() for w in only.split(",") if w.strip()]
        sources = [s for s in sources if any(w in str(s) for w in wants)]

    recs = [audit_one(s, work) for s in sources]

    summary = {
        "sources": len(recs),
        "hsaco_ok": sum(1 for r in recs if r["status"] == "ok"),
        "failed": sum(1 for r in recs if r["status"] == "failed"),
        "host_only": sum(1 for r in recs if r["status"] == "host_only"),
        "kernels": sum(len(r["kernels"]) for r in recs),
        "instructions": sum(r["totals"].get("instructions", 0) for r in recs),
    }
    for bk, _ in BUCKETS:
        summary[bk] = sum(r["totals"].get(bk, 0) for r in recs)

    manifest = {
        "arch": ARCH,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "toolchain": tool_versions(),
        "excluded_sources": excluded,
        "summary": summary,
        "sources": recs,
    }
    out_json = REPORTS / "hsaco_manifest.json"
    out_json.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))

    print(json.dumps({"summary": summary}, indent=1))
    print("\n== A06 HSACO audit ==", file=sys.stderr)
    print(f"sources={summary['sources']} ok={summary['hsaco_ok']} "
          f"failed={summary['failed']} host_only={summary['host_only']} "
          f"kernels={summary['kernels']} insns={summary['instructions']} "
          f"v_mfma={summary['v_mfma']} v_mmac={summary['v_mmac']}",
          file=sys.stderr)
    for r in recs:
        isa = r["totals"]
        print(f"{r['status'].upper():9s} {r['source_rel']:38s} "
              f"k={len(r['kernels']):2d} ins={isa.get('instructions',0):6d} "
              f"mfma={isa.get('v_mfma',0)} mmac={isa.get('v_mmac',0)} "
              f"scratch={max((k.get('scratch_bytes') or 0) for k in (r['kernels'] or [{}]))}B",
              file=sys.stderr)
        for f in r["failures"]:
            print(f"     - {f}", file=sys.stderr)
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
