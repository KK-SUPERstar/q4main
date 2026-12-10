"""Offline HSACO/ISA audit for gfx936, CPU node, no GPU/DCU requested.

Two jobs this probe does:

1. Reproduce the triton HCU backend's ``.amdgcn`` assembly failure offline,
   capture the exact clang argv / rc / stderr, and test the two bypasses
   (repoint to the HCU LLVM18 clang, or feed the cached ``.llir`` straight to
   ``llc``).
2. Compile the official BoltOPs ``fused_moe_kernel`` to IR for two shapes,
   count IR-level matrix-core builtin call sites and inspect the enclosing
   loop, then lower through ``llc`` to a relocatable object and count static
   ISA mnemonics (static counts are degraded evidence: llc may re-roll loops,
   so static ``v_mmac`` counts do not represent dynamic execution).

This is offline compilation only: no device is allocated, no weights are
loaded, and no kernel is launched.
"""
from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/public/home/ac9nhstknb/q4main")
PKG_ROOT = REPO / "third_party/boltops"
sys.path.insert(0, str(PKG_ROOT))

WORK = REPO / "acceptance" / "checks_hsaco"
EVID = WORK / "evidence"
EVID.mkdir(parents=True, exist_ok=True)

DTK = Path(os.environ.get("Q4DTK", "/public/software/compiler/dtk-26.04"))
CLANG17 = DTK / "llvm" / "bin" / "clang"
CLANG18 = DTK / "aillvm" / "bin" / "clang-18"
LLC17 = DTK / "llvm" / "bin" / "llc"
LLC18 = DTK / "aillvm" / "bin" / "llc"
OBJDUMP = DTK / "aillvm" / "bin" / "llvm-objdump"
READELF = DTK / "llvm" / "bin" / "llvm-readelf"

ARCH = "gfx936"
report: dict = {"env": {}, "toolchain": {}, "minimal_dot": {}, "boltops": {},
                "q4moe_so": {}, "notes": []}

import atexit  # noqa: E402


def _dump_atexit() -> None:
    try:
        out = Path(os.environ.get("Q4_HSACO_REPORT",
                                  str(WORK / "hsaco_report.json")))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=1, default=str))
    except Exception:  # noqa: BLE001
        pass


atexit.register(_dump_atexit)


def run(argv, timeout=300):
    p = subprocess.run([str(a) for a in argv], capture_output=True, text=True,
                       timeout=timeout)
    return p.returncode, p.stdout, p.stderr


# --------------------------------------------------------------------------
# 0. Fake the HIP device surface ONLY so import-time arch queries do not abort.
#    This does not allocate a device and does not launch anything.
# --------------------------------------------------------------------------
import torch  # noqa: E402

torch.cuda.is_available = lambda: True
torch.cuda.device_count = lambda: 1
torch.cuda.current_device = lambda: 0


class _FakeProps:
    gcnArchName = "gfx936"
    arch_name = "gfx936"
    name = "gfx936"
    multi_processor_count = 64


torch.cuda.get_device_properties = lambda *a, **k: _FakeProps()

# Trace every subprocess triton spawns (clang/lld/...): full argv, rc, stderr.
_orig_run = subprocess.run


def traced(argv, *a, **kw):
    r = _orig_run(argv, *a, **kw)
    try:
        cmd = argv if isinstance(argv, (list, tuple)) else [argv]
        report.setdefault("subprocess", []).append({
            "argv": [str(x) for x in cmd],
            "rc": r.returncode,
            "stderr": (r.stderr or "")[:2000],
            "stdout": (r.stdout or "")[:500],
        })
    except Exception:  # noqa: BLE001
        pass
    return r


subprocess.run = traced

os.environ.setdefault("TRITON_CACHE_DIR", str(WORK / "triton_cache"))

import triton  # noqa: E402
import triton.language as tl  # noqa: E402
from triton.compiler import compile, ASTSource  # noqa: E402
from triton.backends.compiler import GPUTarget  # noqa: E402

report["env"] = {
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "triton": triton.__version__,
    "triton_file": triton.__file__,
    "clang17": str(CLANG17),
    "clang18": str(CLANG18),
    "llc17": str(LLC17),
    "llc18": str(LLC18),
}

target = GPUTarget("hip", "gfx936", 64)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _llir_files() -> list[Path]:
    return [Path(p) for p in glob.glob(
        f"{os.environ['TRITON_CACHE_DIR']}/**/*.llir", recursive=True)]


def newest_llir(after: float) -> Path | None:
    fresh = [p for p in _llir_files() if p.stat().st_mtime > after]
    if not fresh:
        return None
    fresh.sort(key=lambda p: p.stat().st_mtime)
    return fresh[-1]


def newest_mtime() -> float:
    files = _llir_files()
    return max((p.stat().st_mtime for p in files), default=0.0)


def ir_counts(text: str) -> dict:
    return {
        "hcu_mmac_sites": len(re.findall(r"call[^@]*@llvm\.hcu\.mmac", text)),
        "hcu_mfma_sites": len(re.findall(r"call[^@]*@llvm\.hcu\.mfma", text)),
        "amdgcn_mmac_sites": len(re.findall(r"call[^@]*@llvm\.amdgcn\.mmac", text)),
        "mmac_decl": "llvm.hcu.mmac" in text or "llvm.amdgcn.mmac" in text,
    }


def loop_structure(text: str) -> dict:
    """Locate the block holding each mmac callsite and whether it is a loop.

    LLVM IR loops: a conditional branch ``br i1 %c, label %H, label %E`` that
    jumps back to an earlier label is a backedge. We record the enclosing
    label of every mmac callsite and the labels that look like loop headers.
    """
    backedges = re.findall(r"br i1 %[\w.]+, label (%[\w.\-]+), label (%[\w.\-]+)", text)
    headers = {h for h, _ in backedges}
    blocks: list[tuple[str, str]] = []
    cur = "entry"
    for line in text.splitlines():
        m = re.match(r"^\s*(%[\w.\-]+):", line)
        if m:
            cur = m.group(1)
        if "hcu.mmac" in line or "amdgcn.mmac" in line:
            blocks.append((cur, "loop" if cur in headers else "straight-line"))
    return {"loop_headers": sorted(headers), "mmac_blocks": blocks,
            "nesting_note": "single K-loop expected; nesting depth not "
                            "unrolled in this probe"}


INS_RE = re.compile(r"^\s+([a-z][a-z0-9_.]*)\s")
ADDR_RE = re.compile(r"//\s+([0-9a-fA-F]{6,}):")
FUNC_RE = re.compile(r"^[0-9a-f]{16} <(.+)>:$")


def isa_counts(obj: Path) -> dict:
    rc, out, err = run([OBJDUMP, "-d", obj])
    if rc != 0:
        return {"error": err.strip()[-300:]}
    hist: dict[str, int] = {}
    funcs: dict[str, dict] = {}
    cur = None
    unknown = 0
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
        hist[mn] = hist.get(mn, 0) + 1
        if cur:
            funcs[cur]["ins"] += 1
            if mn.startswith("v_mmac"):
                funcs[cur]["v_mmac"] += 1
            elif mn.startswith("v_mfma"):
                funcs[cur]["v_mfma"] += 1
        if "<unknown>" in line:
            unknown += 1
    return {
        "instructions": sum(hist.values()),
        "unknown": unknown,
        "v_mmac": hist.get("v_mmac", 0),
        "v_mfma": hist.get("v_mfma", 0),
        "v_pk_fma": hist.get("v_pk_fma", 0),
        "v_fma": hist.get("v_fma", 0),
        "v_dot": sum(v for k, v in hist.items() if k.startswith("v_dot")),
        "ds_": sum(v for k, v in hist.items() if k.startswith("ds_")),
        "by_mnemonic": dict(sorted(hist.items(), key=lambda kv: -kv[1])[:20]),
        "by_function": funcs,
    }


def kernel_meta(obj: Path) -> list[dict]:
    rc, out, _ = run([READELF, "-n", obj])
    fields = {".name": "name", ".kernarg_segment_size": "kernarg_bytes",
              ".group_segment_fixed_size": "lds_bytes",
              ".private_segment_fixed_size": "scratch_bytes",
              ".wavefront_size": "wavefront", ".vgpr_count": "vgpr",
              ".sgpr_count": "sgpr"}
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
        m = re.match(r"^([.\w]+):\s+(.*)$", s)
        if m and m.group(1) in fields:
            v = m.group(2).strip().strip("'\"")
            cur[fields[m.group(1)]] = int(v) if v.isdigit() else v
    if cur:
        kernels.append(cur)
    return kernels


# --------------------------------------------------------------------------
# 1. Minimal BF16 tl.dot through triton (expect the amdgcn-stage failure)
# --------------------------------------------------------------------------
@triton.jit
def _dot_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = b_ptr + offs_k[:, None] * N + offs_n[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b, out_dtype=tl.float32)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * N
    tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], acc)


sig_dot = {
    "a_ptr": "*bf16", "b_ptr": "*bf16", "c_ptr": "*fp32",
    "M": "i32", "N": "i32", "K": "i32",
    "BLOCK_M": "constexpr", "BLOCK_N": "constexpr", "BLOCK_K": "constexpr",
}
consts_dot = {"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 32}

before = newest_mtime()
try:
    c = compile(ASTSource(fn=_dot_kernel, signature=sig_dot,
                          constexprs=consts_dot), target=target)
    report["minimal_dot"]["compiled"] = True
    report["minimal_dot"]["asm_keys"] = list(c.asm.keys())
except Exception as exc:  # noqa: BLE001
    report["minimal_dot"]["compiled"] = False
    report["minimal_dot"]["error"] = repr(exc)

llir_dot = newest_llir(before)
if llir_dot is not None:
    dst = EVID / "minimal_dot.llir"
    dst.write_text(llir_dot.read_text(errors="replace"))
    report["minimal_dot"]["llir"] = str(dst)
    report["minimal_dot"]["ir"] = ir_counts(llir_dot.read_text(errors="replace"))
    report["minimal_dot"]["loop"] = loop_structure(
        llir_dot.read_text(errors="replace"))


# --------------------------------------------------------------------------
# 2. Toolchain reproduction: which clang/llc combination emits code for the
#    cached llir, and what does the failing triton flag set do?
# --------------------------------------------------------------------------
def toolchain_experiments(llir: Path) -> None:
    if llir is None:
        report["toolchain"]["skipped"] = "no llir captured"
        return
    work = WORK / "toolchain"
    work.mkdir(exist_ok=True)
    ll_copy = work / "k.ll"
    ll_copy.write_text(llir.read_text(errors="replace"))
    hcu_flags = [
        "-mllvm=-check-valu-data-forward-hazards=0",
        "-mllvm=-disable-cluster-lds-memops=true",
        "-mllvm=-hcu-pre-emit-load-store-opt=false",
        "-mllvm=-support-768-vgprs=true",
    ]
    base = ["-target", "amdgcn-amd-amdhsa", f"-mcpu={ARCH}:xnack-", "-O3"]
    variants = {
        "clang17_triton_flags": [CLANG17, *base, *hcu_flags, ll_copy,
                                 "-S", "-o", work / "c17.s"],
        "clang17_no_hcu_flags": [CLANG17, *base, ll_copy, "-S", "-o",
                                 work / "c17n.s"],
        "clang18_triton_flags": [CLANG18, *base, *hcu_flags, ll_copy,
                                 "-S", "-o", work / "c18.s"],
        "llc17_obj": [LLC17, "-march=amdgcn", f"-mcpu={ARCH}",
                      "-filetype=obj", ll_copy, "-o", work / "l17.o"],
        "llc18_obj": [LLC18, "-march=amdgcn", f"-mcpu={ARCH}",
                      "-filetype=obj", ll_copy, "-o", work / "l18.o"],
    }
    for name, argv in variants.items():
        out = Path(argv[-1])
        rc, _, err = run(argv)
        report["toolchain"][name] = {
            "argv": [str(a) for a in argv],
            "rc": rc,
            "stderr_tail": err.strip()[-800:],
            "out_exists": out.is_file(),
            "out_bytes": out.stat().st_size if out.is_file() else 0,
        }


toolchain_experiments(llir_dot)


# --------------------------------------------------------------------------
# 3. BoltOPs fused_moe_kernel, two shapes -> IR -> llc object -> ISA counts
# --------------------------------------------------------------------------
PTR = {
    "a_ptr": "*bf16", "b_ptr": "*bf16", "c_ptr": "*bf16",
    "topk_weights_ptr": "*fp32", "num_tokens_post_padded_ptr": "*i32",
    "expert_ids_ptr": "*i32", "sorted_token_ids_ptr": "*i32",
    "sorted_weights_ptr": "*fp32", "a_scale_ptr": "*fp32",
    "b_scale_ptr": "*fp32", "b_bias_ptr": "*fp32",
}
INTS = ["N", "K", "EM", "num_valid_tokens", "stride_am", "stride_ak",
        "stride_be", "stride_bk", "stride_bn", "stride_cm", "stride_cn",
        "stride_asm", "stride_ask", "stride_bse", "stride_bsk",
        "stride_bsn", "stride_bbe", "stride_bbn", "total_tokens"]
SIGNATURE = dict(PTR)
for n in INTS:
    SIGNATURE[n] = "i32"


def base_constexprs(block_m: int) -> dict:
    return {
        "group_n": 0, "group_k": 0,
        "block_k_diviable": True, "block_n_diviable": True,
        "BLOCK_SIZE_M": block_m, "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 4,
        "COMBINE_SCALE_LOAD": False, "USE_MLS_LOAD": False,
        "MUL_ROUTED_WEIGHT": True,
        "USE_ADDR_OFFSET_INT64_A": False, "USE_ADDR_OFFSET_INT64_B": False,
        "USE_ADDR_OFFSET_INT64_C": False,
        "top_k": 8, "compute_type": tl.bfloat16,
        "use_fp8_w8a8": False, "use_int8_w8a8": False,
        "use_int8_w8a16": False, "per_channel_quant": False,
        "c_sorted": False, "a_sorted": False,
        "bottom_a_use_mls_load": False, "ck_sorting": False, "ck_topk": False,
        "naive_block_assignment": False, "NUM_XCDS": 4,
        "SCALE_BIAS_WITH_ROUTED_WEIGHT": False, "ADD_BIAS": False,
        "single_k_tile": False, "N_TILES_PER_CTA": 1, "use_mxfp8": False,
    }


CONFIGS = {
    # baseline-ish: E256 / N512 / K2048 / topk8
    "E256_N512_K2048": {"BLOCK_SIZE_M": 16, "GROUP_SIZE_M": 4},
    # decode: single token, M tile = 1
    "M1_decode": {"BLOCK_SIZE_M": 1, "GROUP_SIZE_M": 1},
}

try:
    from boltops.fused_moe.triton.moe_op import fused_moe_kernel  # noqa: E402
    report["boltops"]["import"] = "ok"
except Exception as exc:  # noqa: BLE001
    report["boltops"]["import"] = repr(exc)
    fused_moe_kernel = None

if fused_moe_kernel is not None:
    # fused_moe_kernel is a @triton.heuristics-wrapped Heuristics object;
    # ASTSource needs the inner jit kernel. Heuristic flags are resolved here
    # from the constexprs (mirroring moe_op.py's heuristic lambdas).
    raw_kernel = fused_moe_kernel.fn if hasattr(fused_moe_kernel, "fn") \
        else fused_moe_kernel
    heur_values = getattr(fused_moe_kernel, "values", {}) or {}
    for cname, overrides in CONFIGS.items():
        entry: dict = {"constexprs": {**base_constexprs(16), **overrides}}
        cons = entry["constexprs"]
        args = {**cons}
        for hname, hfn in heur_values.items():
            try:
                cons[hname] = bool(hfn(args))
            except Exception:  # noqa: BLE001
                cons.setdefault(hname, False)
        before_k = newest_mtime()
        try:
            c = compile(
                ASTSource(fn=raw_kernel, signature=SIGNATURE,
                          constexprs=cons), target=target)
            entry["compiled"] = True
            entry["asm_keys"] = list(c.asm.keys())
        except Exception as exc:  # noqa: BLE001
            entry["compiled"] = False
            entry["error"] = repr(exc)
            entry["note"] = "IR captured before the amdgcn stage if present"

        llir = newest_llir(before_k)
        if llir is not None:
            dst = EVID / f"boltops_{cname}.llir"
            dst.write_text(llir.read_text(errors="replace"))
            entry["llir"] = str(dst)
            txt = llir.read_text(errors="replace")
            entry["ir"] = ir_counts(txt)
            entry["loop"] = loop_structure(txt)
            # dynamic estimate: mmac sites inside the K loop, per K-step
            kmac = entry["ir"]["hcu_mmac_sites"] + entry["ir"]["amdgcn_mmac_sites"]
            entry["dynamic_estimate"] = {
                "mmac_sites_in_body": kmac,
                "k_tiles": 2048 // cons["BLOCK_SIZE_K"],
                "mmac_per_wave_k_step": kmac,
                "note": "callsites per K-loop step; mmac is 16x16x16. Full "
                        "dynamic count = sites * k_tiles * wave-level "
                        "repetition; unrolled bodies counted site-by-site.",
            }
            # llc bypass -> object -> ISA. Must use the HCU LLVM18 fork:
            # the generic llvm/bin llc17 does not lower hcu.mmac and silently
            # scalarizes it, which yields a misleading 0 mmac static count.
            obj = EVID / f"boltops_{cname}.hcu18.o"
            rc, _, err = run([LLC18, "-march=amdgcn", f"-mcpu={ARCH}",
                              "-filetype=obj", dst, "-o", obj])
            entry["llc_rc"] = rc
            if rc == 0 and obj.is_file():
                entry["obj_bytes"] = obj.stat().st_size
                entry["meta"] = kernel_meta(obj)
                entry["isa"] = isa_counts(obj)
                entry["isa"]["static_note"] = (
                    "static mnemonic counts, affected by llc loop re-roll; "
                    "do NOT infer dynamic matrix-core utilization from them.")
            else:
                entry["isa_error"] = err.strip()[-300:]
        report["boltops"][cname] = entry


# --------------------------------------------------------------------------
# 4. Compare against the shipped production library libq4moe.so.
#    Device code lives in the .hip_fatbin section; the host .text holds only
#    stubs, so a plain objdump -d of the .so decodes no ISA. The mmac/mfma
#    absence is taken from the prior HIP-source offline audit (a06 manifest),
#    which lowered the same sources through clang+llc on this CPU node.
# --------------------------------------------------------------------------
so = REPO / "release" / "lib_gfx936" / "libq4moe.so"
if so.is_file():
    report["q4moe_so"]["path"] = str(so)
    report["q4moe_so"]["note"] = (
        "fatbin section; host stubs only, ISA not decoded from the .so here. "
        "Prior offline HIP-source audit: v_mmac=0, v_mfma=0 for q4moe kernels.")
    report["q4moe_so"]["meta"] = kernel_meta(so)
    isa = isa_counts(so)
    report["q4moe_so"]["isa"] = isa
    report["q4moe_so"]["isa"]["caveat"] = (
        "host-stub disassembly only; counts do not cover the fatbin device code.")
else:
    report["q4moe_so"]["error"] = f"not found: {so}"

out = Path(os.environ.get("Q4_HSACO_REPORT", str(WORK / "hsaco_report.json")))
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, indent=1, default=str))
print(json.dumps(report, indent=1, default=str))
print(f"report written: {out}", flush=True)
