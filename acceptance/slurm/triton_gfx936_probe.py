"""Offline-compile a BF16 dot through Triton for gfx936 and inspect the codegen.

Runs INSIDE the apptainer container (glibc 2.35) so the HCU Triton wheel can
load. No GPU is touched: triton.compiler.compile with an explicit GPUTarget
does not need a device. The answer we need: does the HCU Triton backend emit
llvm.amdgcn.mmac (the gfx936 matrix core) for a BF16 dot?
"""
import json
import os
import sys

print("== env fingerprint ==", flush=True)
for label, fn in [
    ("python", lambda: sys.version.split()[0]),
    ("glibc", lambda: os.popen("ldd --version").read().splitlines()[0]),
]:
    try:
        print(f"{label}: {fn()}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"{label}: ERROR {e}", flush=True)

import subprocess as _sp
_orig_run = _sp.run
import os as _os
def _traced(a, *args, **kw):
    cmd = a[0] if isinstance(a, (list, tuple)) and a else str(a)
    full = " ".join(str(x) for x in cmd) if isinstance(cmd, (list, tuple)) else str(cmd)
    print(f"[RUN] {full}", flush=True)
    r = _orig_run(a, *args, **kw)
    err = getattr(r, "stderr", "") or ""
    if getattr(r, "returncode", 0) != 0:
        print(f"[RC!={r.returncode}] stderr={err[:800]}", flush=True)
    else:
        print(f"[OK rc=0] stderr={err[:300]}", flush=True)
        if isinstance(cmd, (list, tuple)) and "-o" in cmd:
            o = cmd[cmd.index("-o") + 1]
            print(f"[OUT exists={_os.path.exists(str(o))}] {o}", flush=True)
    return r
_sp.run = _traced

import torch  # noqa: E402
os.environ.setdefault("AMDGCN_ENABLE_DUMP", "1")
os.environ.setdefault("TRITON_CACHE_DIR", "/public/home/ac9nhstknb/q4main/acceptance/reports/triton_cache")

print(f"torch: {torch.__version__}", flush=True)

import triton  # noqa: E402
import triton.language as tl  # noqa: E402
from triton.compiler import compile, ASTSource  # noqa: E402

print(f"triton: {triton.__version__}", flush=True)
print(f"triton file: {triton.__file__}", flush=True)

try:
    from triton.backends.compiler import GPUTarget

    print("GPUTarget import: ok", flush=True)
except Exception as e:  # noqa: BLE001
    print(f"GPUTarget import: ERROR {e}", flush=True)
    sys.exit(2)


@triton.jit
def bf16_dot_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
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
    c_ptrs = c_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc)


signature = {
    "a_ptr": "*bf16", "b_ptr": "*bf16", "c_ptr": "*fp32",
    "M": "i32", "N": "i32", "K": "i32",
    "BLOCK_M": "constexpr", "BLOCK_N": "constexpr", "BLOCK_K": "constexpr",
}
consts = {"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 32}

report = {"imports": {"torch": torch.__version__, "triton": triton.__version__}}
target = GPUTarget("hip", "gfx936", 64)
print(f"target: {target}", flush=True)
try:
    c = compile(
        ASTSource(fn=bf16_dot_kernel, signature=signature, constexprs=consts),
        target=target,
    )
    report["compiled"] = True
    keys = list(c.asm.keys())
    report["asm_keys"] = keys
    print(f"asm keys: {keys}", flush=True)
    for key in keys:
        txt = c.asm[key]
        if not isinstance(txt, str):
            continue
        mmac = txt.count("mmac")
        mfma = txt.count("mfma")
        report[key] = {"bytes": len(txt), "mmac": mmac, "mfma": mfma}
        print(f"{key}: {len(txt)}B mmac={mmac} mfma={mfma}", flush=True)
except Exception as e:  # noqa: BLE001
    report["compiled"] = False
    report["error"] = repr(e)
    print(f"compile ERROR: {e!r}", flush=True)
    import glob
    report["tmp_amdgcn"] = glob.glob("/tmp/*.amdgcn")[:5]
    report["tmp_llir"] = glob.glob("/tmp/*.llir")[:3]
    print("tmp amdgcn:", report["tmp_amdgcn"], flush=True)

out = os.environ.get("Q4_TRITON_REPORT", "/tmp/triton_gfx936_report.json")
with open(out, "w") as f:
    json.dump(report, f, indent=1)
print(f"report written: {out}", flush=True)
