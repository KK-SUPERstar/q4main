"""BoltOPs offline-compile probe for gfx936 (CPU node, inside apptainer).

No GPU/DCU is touched. Triton compiles against an explicit ``GPUTarget``
(hip, gfx936), which does not require a device.

Evidence levels
---------------
* HSACO/ISA: full compile to code object; ``v_mmac`` / ``v_pk_fma`` counts in
  disassembly only available if the offline link succeeds.
* LLVM IR fallback: if the HSACO link fails in the CPU environment, read the
  Triton cache ``*.llir`` and count the matrix-core builtins
  ``llvm.hcu.mmac`` / ``llvm.hcu.mfma`` (IR-level matrix-core evidence).

Numerics are NOT verified here: correctness on real hardware belongs to the
"待 16GB 卡验证" list.
"""

import glob
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# package root: third_party/boltops/ (parent of the `boltops` package dir)
PKG_ROOT = REPO / "third_party" / "boltops"
sys.path.insert(0, str(PKG_ROOT))

CACHE = os.path.expanduser("~/.triton/cache")
report: dict = {"env": {}, "imports": {}, "minimal_dot": {}, "boltops_kernel": {}}


def _exists(p: str) -> bool:
    try:
        return bool(p) and Path(p).is_file()
    except Exception:  # noqa: BLE001
        return False


def fingerprint() -> None:
    report["env"]["python"] = sys.version.split()[0]
    for key in ("ROCM_PATH", "TRITON_HIP_CLANG_PATH", "TRITON_HIP_LLD_PATH",
                "TRITON_MUSA_LLD_PATH"):
        report["env"][key] = os.environ.get(key)
    report["env"]["clang_file"] = _exists(
        os.environ.get("TRITON_HIP_CLANG_PATH", ""))
    lld = os.environ.get("TRITON_MUSA_LLD_PATH") or os.environ.get(
        "TRITON_HIP_LLD_PATH", "")
    report["env"]["lld_file"] = _exists(lld)
    try:
        report["env"]["glibc"] = os.popen(
            "ldd --version").read().splitlines()[0]
    except Exception as exc:  # noqa: BLE001
        report["env"]["glibc"] = f"ERROR {exc!r}"


def _llir_files() -> list[Path]:
    return [Path(p) for p in glob.glob(f"{CACHE}/**/*.llir", recursive=True)]


def _newest_llir(after: float) -> Path | None:
    fresh = [p for p in _llir_files() if p.stat().st_mtime > after]
    if not fresh:
        return None
    fresh.sort(key=lambda p: p.stat().st_mtime)
    return fresh[-1]


def count_ir(path: Path) -> dict:
    txt = path.read_text(errors="replace")
    return {
        "llir": str(path),
        "hcu_mmac_calls": len(re.findall(r"call[^@]*@llvm\.hcu\.mmac", txt)),
        "hcu_mfma_calls": len(re.findall(r"call[^@]*@llvm\.hcu\.mfma", txt)),
        "mmac_builtin_decl": "llvm.hcu.mmac" in txt,
    }


def _insns(text: str) -> dict:
    return {
        "v_mmac": text.count("v_mmac"),
        "mmac": text.count("mmac"),
        "mfma": text.count("mfma"),
        "v_pk_fma": text.count("v_pk_fma"),
        "pk_fma": text.count("pk_fma"),
    }


def main() -> int:
    fingerprint()

    try:
        import torch  # noqa: E402
        report["imports"]["torch"] = torch.__version__
    except Exception as exc:  # noqa: BLE001
        report["imports"]["torch"] = f"ERROR {exc!r}"

    try:
        import triton  # noqa: E402
        import triton.language as tl  # noqa: E402
        from triton.compiler import compile, ASTSource  # noqa: E402
        from triton.backends.compiler import GPUTarget  # noqa: E402

        report["imports"]["triton"] = triton.__version__
        report["imports"]["triton_file"] = triton.__file__
    except Exception as exc:  # noqa: BLE001
        report["imports"]["triton"] = f"ERROR {exc!r}"
        _dump(report)
        return 2

    # --- boltops top-level import (no torch at package root) ---------------
    try:
        import boltops  # noqa: E402
        report["imports"]["boltops"] = {
            "ok": True,
            "version": getattr(boltops, "__version__", "?"),
            "file": boltops.__file__,
        }
    except Exception as exc:  # noqa: BLE001
        report["imports"]["boltops"] = {"ok": False, "error": repr(exc)}

    # fused_experts pulls torch; record separately.
    try:
        from boltops.fused_moe import fused_experts  # noqa: F401
        report["imports"]["boltops"]["fused_experts_import"] = True
    except Exception as exc:  # noqa: BLE001
        report["imports"]["boltops"]["fused_experts_import"] = repr(exc)

    target = GPUTarget("hip", "gfx936", 64)
    report["target"] = str(target)

    # --- minimal BF16 dot kernel ------------------------------------------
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

    sig = {
        "a_ptr": "*bf16", "b_ptr": "*bf16", "c_ptr": "*fp32",
        "M": "i32", "N": "i32", "K": "i32",
        "BLOCK_M": "constexpr", "BLOCK_N": "constexpr", "BLOCK_K": "constexpr",
    }
    consts = {"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 32}
    before = max((p.stat().st_mtime for p in _llir_files()), default=0.0)
    try:
        c = compile(ASTSource(fn=_dot_kernel, signature=sig, constexprs=consts),
                    target=target)
        text = "\n".join(v for v in c.asm.values() if isinstance(v, str))
        report["minimal_dot"] = {
            "compiled": True, "asm_keys": list(c.asm.keys()),
            **_insns(text),
        }
    except Exception as exc:  # noqa: BLE001
        report["minimal_dot"] = {"compiled": False, "error": repr(exc)}

    llir = _newest_llir(before)
    if llir is not None:
        report["minimal_dot"]["ir"] = count_ir(llir)

    # --- best-effort: BoltOPs own fused_moe_kernel -------------------------
    try:
        from boltops.fused_moe.triton.moe_op import fused_moe_kernel  # noqa: E402

        ptr = {
            "a_ptr": "*bf16", "b_ptr": "*bf16", "c_ptr": "*bf16",
            "topk_weights_ptr": "*fp32",
            "num_tokens_post_padded_ptr": "*i32",
            "expert_ids_ptr": "*i32",
            "sorted_token_ids_ptr": "*i32",
            "sorted_weights_ptr": "*fp32",
            "a_scale_ptr": "*fp32", "b_scale_ptr": "*fp32",
            "b_bias_ptr": "*fp32",
        }
        ints = ["N", "K", "EM", "num_valid_tokens",
                "stride_am", "stride_ak", "stride_be", "stride_bk",
                "stride_bn", "stride_cm", "stride_cn", "stride_asm",
                "stride_ask", "stride_bse", "stride_bsk", "stride_bsn",
                "stride_bbe", "stride_bbn", "total_tokens"]
        signature = dict(ptr)
        for name in ints:
            signature[name] = "i32"
        constexprs = {
            "group_n": 0, "group_k": 0,
            "block_k_diviable": True, "block_n_diviable": True,
            "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128,
            "GROUP_SIZE_M": 4, "COMBINE_SCALE_LOAD": False,
            "USE_MLS_LOAD": False, "MUL_ROUTED_WEIGHT": True,
            "USE_ADDR_OFFSET_INT64_A": False, "USE_ADDR_OFFSET_INT64_B": False,
            "USE_ADDR_OFFSET_INT64_C": False,
            "top_k": 8, "compute_type": tl.bfloat16,
            "use_fp8_w8a8": False, "use_int8_w8a8": False,
            "use_int8_w8a16": False, "per_channel_quant": False,
            "c_sorted": False, "a_sorted": False,
            "bottom_a_use_mls_load": False, "ck_sorting": False,
            "ck_topk": False, "naive_block_assignment": False,
            "NUM_XCDS": 4, "SCALE_BIAS_WITH_ROUTED_WEIGHT": False,
            "ADD_BIAS": False, "single_k_tile": False,
            "N_TILES_PER_CTA": 1, "use_mxfp8": False,
        }
        before_k = max((p.stat().st_mtime for p in _llir_files()), default=0.0)
        c = compile(
            ASTSource(fn=fused_moe_kernel, signature=signature,
                      constexprs=constexprs),
            target=target,
        )
        text = "\n".join(v for v in c.asm.values() if isinstance(v, str))
        report["boltops_kernel"] = {
            "compiled": True, "asm_keys": list(c.asm.keys()), **_insns(text),
        }
        llir_k = _newest_llir(before_k)
        if llir_k is not None:
            report["boltops_kernel"]["ir"] = count_ir(llir_k)
    except Exception as exc:  # noqa: BLE001
        report["boltops_kernel"] = {"compiled": False, "error": repr(exc)}

    _dump(report)
    return 0


def _dump(rep: dict) -> None:
    out = os.environ.get(
        "Q4_BOLTOPS_REPORT",
        str(REPO / "acceptance" / "reports" / "boltops-offline-report.json"),
    )
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    print(f"report written: {out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
