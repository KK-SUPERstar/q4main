"""Compile the gfx906 sources for gfx936 offline, then audit what came out.

No device is involved and none is requested. The pipeline is the backend's own:

    .hip --(clang -x hip, device only, -O3)--> LLVM IR
         --(llc -march=amdgcn -mcpu=gfx936)--> relocatable ELF
         --(llvm-readelf -n)--> ABI metadata
         --(llvm-objdump -d)--> ISA

That is deliberately not `hipcc`: the driver needs ROCm device libraries and a
runtime, neither of which a CPU node has. Going through llc audits the same
backend lowering without pretending a GPU is present.

What is asserted mechanically:

* the source compiles for gfx936 at all;
* the emitted code object declares gfx936 and wavefront 64;
* every kernel's kernarg segment is 8-byte aligned and every argument fits
  inside it - an argument that does not fit is silent memory corruption on
  the device, not a compile error;
* every instruction decodes (objdump prints `<unknown>` otherwise);
* private segment (spill) size is reported, and anything above 32 KiB is
  flagged because occupancy collapses there.

Instruction counts are reported, not graded: whether a GEMM kernel uses the
DCU matrix core (`v_mmac`), the ROCm mAI path (`v_mfma`, not exposed on
gfx936 in this DTK), or plain FMA is a design fact. The audit reports which
it is per kernel rather than declaring one correct.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "ops" / "gfx906" / "src"
DTK = Path(os.environ.get("Q4DTK", "/public/software/compiler/dtk-26.04"))
CLANG = DTK / "llvm" / "bin" / "clang++"
LLC = DTK / "llvm" / "bin" / "llc"
READELF = DTK / "llvm" / "bin" / "llvm-readelf"
OBJDUMP = DTK / "aillvm" / "bin" / "llvm-objdump"
INCLUDE = [DTK / "include", SRC, SRC / "gemv", SRC / "moe", SRC / "gdn", SRC / "lib"]

ARCH = "gfx936:sramecc+:xnack-"
SPILL_FLAG_BYTES = 32 * 1024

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
# Addresses carry uppercase hex digits; the match must be case-insensitive or
# every instruction line with an A-F digit is silently dropped.
ADDR_RE = re.compile(r"//\s+([0-9a-fA-F]{6,}):")
FUNC_RE = re.compile(r"^[0-9a-f]{16} <(.+)>:$")


def run(argv, timeout=300):
    p = subprocess.run([str(a) for a in argv], capture_output=True, text=True,
                       timeout=timeout)
    return p.returncode, p.stdout, p.stderr


# Build flags mirror tools/build_ops.sh (production gfx936 build):
#   FLAGS="-O3 -std=c++17 -fPIC -shared -I. -I../gemv -I../moe -I../gdn"
# "-shared" is a host linker flag and does not apply to a device-only IR emit;
# the device emit carries the matching -O3 -std=c++17 -fPIC subset.
DEV_FLAGS = ["-O3", "-std=c++17", "-fPIC"]


def compile_ir(src: Path, out: Path):
    argv = [CLANG, "-x", "hip", f"--offload-arch={ARCH}", *DEV_FLAGS,
            "-nogpulib", "--cuda-device-only", "-S", "-emit-llvm", "-w"]
    for inc in INCLUDE:
        argv += ["-I", inc]
    argv += [src, "-o", out]
    return run(argv)


def compile_host(src: Path, out: Path):
    """Ordinary host+device compile, for files that are drivers, not kernels."""
    argv = [CLANG, "-x", "hip", f"--offload-arch={ARCH}", *DEV_FLAGS, "-w"]
    for inc in INCLUDE:
        argv += ["-I", inc]
    argv += ["-c", src, "-o", out]
    return run(argv)


def first_errors(err, n=3):
    return [l.strip() for l in (err or "").splitlines() if "error:" in l][:n]


def lower(ir: Path, out: Path):
    return run([LLC, "-march=amdgcn", "-mcpu=gfx936", "-filetype=obj", ir,
                "-o", out])


def metadata(obj: Path):
    rc, out, err = run([READELF, "-n", obj])
    if rc != 0:
        return [], err
    kernels, cur = [], None
    in_block = False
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
    return kernels, None


ARG_RE = re.compile(r"^-\s*\.offset:\s*(\d+)$")


def arg_spans(obj: Path):
    """(offset, size) for every argument of every kernel, from the metadata."""
    rc, out, _ = run([READELF, "-n", obj])
    spans, cur, pending = [], [], None
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("- .args:"):
            if cur or pending is not None:
                spans.append(cur)
            cur, pending = [], None
            continue
        m = ARG_RE.match(s)
        if m:
            pending = int(m.group(1))
            continue
        m = re.match(r"^\.size:\s+(\d+)$", s)
        if m and pending is not None:
            cur.append((pending, int(m.group(1))))
            pending = None
    if cur:
        spans.append(cur)
    return spans


def disassemble(obj: Path):
    rc, out, err = run([OBJDUMP, "-d", obj])
    if rc != 0:
        return None, err
    funcs, cur, ins = {}, None, 0
    unknown = 0
    hist = {}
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
            elif mn.startswith("v_mfma"):
                funcs[cur]["v_mfma"] += 1
        if "<unknown>" in line:
            unknown += 1
    return {"instructions": ins, "unknown": unknown, "by_mnemonic": hist,
            "by_function": funcs}, None


def audit_one(src: Path, work: Path):
    stem = src.relative_to(SRC).with_suffix("")
    tag = str(stem).replace("/", "_")
    ir, obj = work / f"{tag}.ll", work / f"{tag}.o"
    rec = {"source": str(src.relative_to(REPO)), "tag": tag,
           "compiled": False, "lowered": False, "failures": [], "notes": []}

    text = src.read_text(errors="replace")
    # The device front-end is the authority on "has kernels": q4*_api.hip only
    # #includes a kernel source, so grepping the text would misclassify them.
    rc, _, err = compile_ir(src, ir)
    if rc != 0 or not ir.is_file():
        rc2, _, err2 = compile_host(src, work / f"{tag}_host.o")
        if rc2 == 0:
            rec["compiled"] = True
            if "__global__" in text or "kernel" in text:
                rec["partial"] = True
                rec["notes"].append(
                    "device-only front-end rejected host API; host+device build "
                    "OK, device ISA not audited")
                rec["notes"] += first_errors(err)
            else:
                rec["host_only"] = True
        else:
            rec["failures"] += ["front-end: " + e for e in first_errors(err)]
            rec["failures"] += ["host: " + e for e in first_errors(err2)]
        return rec
    rec["compiled"] = True
    rec["ir_bytes"] = ir.stat().st_size

    rc, _, err = lower(ir, obj)
    if rc != 0 or not obj.is_file():
        rec["failures"].append("llc: " + (err.strip().splitlines() or ["?"])[-1][:300])
        return rec
    rec["lowered"] = True
    rec["obj_bytes"] = obj.stat().st_size

    kernels, meta_err = metadata(obj)
    rec["kernels"] = kernels
    if not kernels:
        if "__global__" in text:
            rec["failures"].append(
                "no kernel metadata" + (f": {meta_err}" if meta_err else ""))
        else:
            rec["host_only"] = True
            rec["notes"].append("host driver: compiled, no device kernel to audit")
        return rec

    spans = arg_spans(obj)
    for k, args in zip(kernels, spans):
        size = k.get("kernarg_bytes")
        name = k.get("name", "?")
        if k.get("wavefront") not in (64, None):
            rec["failures"].append(f"{name}: wavefront {k['wavefront']} != 64")
        if size is None:
            rec["failures"].append(f"{name}: kernarg size missing")
            continue
        if size % 8:
            rec["failures"].append(f"{name}: kernarg size {size} not 8-byte aligned")
        over = [a for a in args if a[0] + a[1] > size]
        if over:
            rec["failures"].append(f"{name}: argument past kernarg end {over} > {size}")
        scratch = k.get("scratch_bytes") or 0
        if scratch > SPILL_FLAG_BYTES:
            rec["failures"].append(
                f"{name}: private segment {scratch} B above {SPILL_FLAG_BYTES} B "
                f"(spill pressure)")

    dis, dis_err = disassemble(obj)
    if dis is None:
        rec["failures"].append("objdump: " + (dis_err or "")[:200])
        return rec
    rec["device_audited"] = True
    by_func = dis["by_function"]
    # Attach per-kernel ISA by matching the mangled metadata name to the ELF
    # symbol in the disassembly.
    for k in kernels:
        fn = by_func.get(k.get("name"), {})
        k["inst_total"] = fn.get("ins", 0)
        k["v_mmac"] = fn.get("v_mmac", 0)
        k["v_mfma"] = fn.get("v_mfma", 0)
    hist = dis["by_mnemonic"]

    def _bucket(*prefixes):
        return sum(v for k2, v in hist.items() if any(k2.startswith(p) for p in prefixes))

    rec["isa"] = {
        "instructions": dis["instructions"],
        "undecoded": dis["unknown"],
        "mfma": _bucket("v_mfma"),
        "mmac": _bucket("v_mmac"),
        "pk_fma": _bucket("v_pk_fma"),
        "pk_mul": _bucket("v_pk_mul"),
        "fma": _bucket("v_fma"),
        "fmac": _bucket("v_fmac"),
        "dot": _bucket("v_dot"),
        "mac": _bucket("v_mac"),
        "lds": _bucket("ds_"),
        "global_loads": _bucket("global_load"),
        "top": dict(sorted(hist.items(), key=lambda kv: -kv[1])[:10]),
    }
    if dis["unknown"]:
        rec["failures"].append(f"{dis['unknown']} undecoded instruction(s)")
    if dis["instructions"] == 0:
        rec["failures"].append("no instructions disassembled")
    return rec


def main():
    work = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get(
        "Q4_AUDIT_WORK", "/tmp/q4-offline-audit"))
    work.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(
        os.environ.get("Q4_MANIFEST", ""))

    sources = sorted(p for p in SRC.rglob("*.hip"))
    only = os.environ.get("Q4_AUDIT_ONLY")
    if only:
        wants = [w.strip() for w in only.split(",") if w.strip()]
        sources = [s for s in sources if any(w in str(s) for w in wants)]
    if not sources:
        print(json.dumps({"error": f"no sources under {SRC}"}))
        return 2

    for tool in (CLANG, LLC, READELF, OBJDUMP):
        if not Path(tool).is_file():
            print(json.dumps({"error": f"missing tool {tool}"}))
            return 2

    recs = [audit_one(s, work) for s in sources]

    # Production-path classification (repo: qwen4_vllm @ 05dcde6).
    # libq4*.so are registry candidates behind dispatch.py; on gfx936 their
    # acceptance record is not passed, so they are NOT active on the production
    # default path (vLLM vendor_patches fused_moe / FlagGems dispatch).
    REGISTRY_CANDIDATE = {
        "lib/q4gemv_api.hip": "b01.gemv_dispatch (AUTO, gfx936 acceptance not passed; FP16 sig)",
        "lib/q4moe_api.hip": "b04.moe_grouped (AUTO, gfx936 acceptance not passed; FP16 sig)",
        "lib/q4gdn_api.hip": "b05.gdn_decode (AUTO, gfx936 acceptance not passed; FP16 sig)",
    }
    for r in recs:
        rel = r["source"].split("src/", 1)[-1]
        if rel in REGISTRY_CANDIDATE:
            r["production_path"] = "registry-candidate"
            r["production_note"] = REGISTRY_CANDIDATE[rel]
        elif rel == "gemm/gemm_dumma.hip":
            r["production_path"] = "offline-only"
            r["production_note"] = "not in registry; first gfx936 mmac probe kernel"
        else:
            r["production_path"] = "implementation-component"
            r["production_note"] = "device component behind a registry candidate; not dispatched directly"
        # Signature dtype, from source text. libq4*.so ship __half (FP16) only;
        # enabling one under a BF16 model is a correctness error, not a perf one.
        txt = Path(r["source"]).read_text(errors="replace")
        if "__hip_bfloat16" in txt or "__bf16" in txt or "bf16" in rel:
            r["dtype_signature"] = "bf16"
        elif "__half" in txt:
            r["dtype_signature"] = "fp16"
        else:
            r["dtype_signature"] = "unknown"

    ok = [r for r in recs if not r["failures"]]

    def isa_sum(rec, key):
        return (rec.get("isa") or {}).get(key, 0)

    summary = {
        "arch": ARCH,
        "opt": "-O3",
        "git_sha": os.environ.get("Q4_GIT_SHA", ""),
        "sources": len(recs),
        "clean": len(ok),
        "failed": len(recs) - len(ok),
        "host_only": sum(1 for r in recs if r.get("host_only")),
        "partial": sum(1 for r in recs if r.get("partial")),
        "device_audited": sum(1 for r in recs if r.get("device_audited")),
        "kernels": sum(len(r.get("kernels") or []) for r in recs),
        "instructions": sum(isa_sum(r, "instructions") for r in recs),
        "mfma": sum(isa_sum(r, "mfma") for r in recs),
        "mmac": sum(isa_sum(r, "mmac") for r in recs),
        "pk_fma": sum(isa_sum(r, "pk_fma") for r in recs),
        "pk_mul": sum(isa_sum(r, "pk_mul") for r in recs),
        "fma": sum(isa_sum(r, "fma") + isa_sum(r, "fmac") for r in recs),
        "dot": sum(isa_sum(r, "dot") for r in recs),
        "mac": sum(isa_sum(r, "mac") for r in recs),
        "lds": sum(isa_sum(r, "lds") for r in recs),
        "global_loads": sum(isa_sum(r, "global_loads") for r in recs),
    }
    manifest = {
        "arch": ARCH,
        "build_flags": {"device": DEV_FLAGS,
                        "production_script": "tools/build_ops.sh",
                        "production_flags": "-O3 -std=c++17 -fPIC -shared"},
        "opt": "-O3",
        "git_sha": summary["git_sha"],
        "production_repo": {"path": "/public/home/ac9nhstknb/qwen4_vllm", "git_sha": "05dcde6"},
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "toolchain": {"clang": str(CLANG), "llc": str(LLC),
                      "readelf": str(READELF), "objdump": str(OBJDUMP)},
        "summary": summary,
        "sources": recs,
    }

    if manifest_path and str(manifest_path):
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))

    print(json.dumps({"summary": summary, "files": recs}, indent=1))

    print("\n== offline audit (-O3) ==", file=sys.stderr)
    print(f"sources={summary['sources']} clean={summary['clean']} "
          f"failed={summary['failed']} host_only={summary['host_only']} "
          f"partial={summary['partial']} device_audited={summary['device_audited']} "
          f"kernels={summary['kernels']} insns={summary['instructions']} "
          f"mfma={summary['mfma']} mmac={summary['mmac']}", file=sys.stderr)
    for r in recs:
        flag = "FAIL" if r["failures"] else ("HOST" if r.get("host_only")
                                            else ("PART" if r.get("partial") else "OK  "))
        isa = r.get("isa") or {}
        print(f"{flag} {r['source']:38s} k={len(r.get('kernels') or []):2d} "
              f"ins={isa.get('instructions', 0):6d} mmac={isa.get('mmac', 0):5d} "
              f"scratch={max((k.get('scratch_bytes') or 0) for k in (r.get('kernels') or [{}]))}B",
              file=sys.stderr)
        for f in r["failures"]:
            print(f"     - {f}", file=sys.stderr)
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
