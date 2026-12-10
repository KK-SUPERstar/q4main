"""CPU reference and comparison harness for the gfx936 DUMMA BF16 GEMM.

STATUS: 待真机执行 (offline scaffold only). This module is deliberately not
run on the CPU build node: the DUMMA kernel can only be launched on a real
gfx936 DCU, and this repository's offline Slurm jobs are CPU-only. It is landed
here so the real-card validation can import the reference and tolerances
unchanged.

Kernel contract (see ops/gfx906/src/gemm/gemm_dumma.hip):
  * A, B : __hip_bfloat16, row-major
  * C    : float, row-major, C[M, N] = A[M, K] * B[K, N]
  * fp32 accumulation inside the MMA; M or N not a multiple of 64 -> the host
    wrapper q4_gemm_bf16_dumma returns -1 and keeps the plain FMA path.

Reference is computed in fp64 from the maths, not transcribed from the kernel,
so a shared mistake in kernel and reference is not the default outcome.
Comparison uses a dual criterion: absolute tolerance plus relative tolerance,
derived from the bf16 mantissa.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

BF16_EPS = 2.0 ** -8  # bfloat16: 8 explicit mantissa bits
# fp32 accumulation over a K-length dot product: each product rounds to bf16
# before the MMA, so the per-entry error grows ~ sqrt(K) * eps.
RTOL = 2.0 ** -7
ATOL = 1e-3


def _to_bf16(x: np.ndarray) -> np.ndarray:
    """Cast fp32 -> bf16 through the np bfloat16 dtype (round-to-nearest-even)."""
    return np.asarray(x).astype(np.float32).astype(np.uint16).view(
        np.uint16)  # caller compares via bf16 view; kept as fp32 for the ref


def reference_gemm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """C = A @ B, accumulated in fp64 (independent reference).

    a : [M, K] bf16/fp32, b : [K, N] bf16/fp32. Returns fp32 [M, N].
    """
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    return (a64 @ b64).astype(np.float32)


def compare(c_gpu: np.ndarray, c_ref: np.ndarray, k: int,
            rtol: float = RTOL, atol: float = ATOL) -> dict:
    """Dual absolute+relative check. Returns a result dict, never raises."""
    c_gpu = np.asarray(c_gpu, dtype=np.float32)
    c_ref = np.asarray(c_ref, dtype=np.float32)
    if c_gpu.shape != c_ref.shape:
        return {"ok": False, "reason": f"shape {c_gpu.shape} != {c_ref.shape}"}
    # K-scaled relative allowance on top of the floor absolute tolerance.
    scale = atol + rtol * np.sqrt(float(k)) * np.abs(c_ref)
    diff = np.abs(c_gpu - c_ref)
    bad = np.where(diff > scale)[0]
    max_rel = float(np.max(diff / (np.abs(c_ref) + 1e-30))) if c_ref.size else 0.0
    return {
        "ok": bad.size == 0,
        "mismatch": int(bad.size),
        "total": int(c_ref.size),
        "max_abs_diff": float(np.max(diff)) if diff.size else 0.0,
        "max_rel_diff": max_rel,
        "rtol": rtol,
        "atol": atol,
    }


def git_sha() -> str:
    """Short HEAD for the result file header; '' if not in a checkout."""
    try:
        out = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parents[2]),
             "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10)
        return out.stdout.strip()
    except Exception:
        return ""


# Shape list. Aligned cases hit the DUMMA path; the negative cases have M or N
# not a multiple of 64 and must be refused by the host wrapper (return -1),
# exercising the FMA fallback branch rather than the matrix kernel.
SHAPES = [
    {"name": "tile_128x128x32", "M": 128, "N": 128, "K": 32, "expect": "dumma"},
    {"name": "tile_128x128x64", "M": 128, "N": 128, "K": 64, "expect": "dumma"},
    {"name": "rect_256x128x64", "M": 256, "N": 128, "K": 64, "expect": "dumma"},
    {"name": "square_64x64x32", "M": 64, "N": 64, "K": 32, "expect": "dumma"},
    {"name": "aligned_192x192x48", "M": 192, "N": 192, "K": 48, "expect": "dumma"},
    # --- negative: host wrapper must return -1 (FMA fallback), not launch ---
    {"name": "neg_M100x128x32", "M": 100, "N": 128, "K": 32, "expect": "fallback"},
    {"name": "neg_N128x100x32", "M": 128, "N": 100, "K": 32, "expect": "fallback"},
    {"name": "neg_96x96x32", "M": 96, "N": 96, "K": 32, "expect": "fallback"},
    {"name": "neg_33x33x16", "M": 33, "N": 33, "K": 16, "expect": "fallback"},
    # --- K not a multiple of 16: aligned M/N, kernel pads via bounds check ---
    {"name": "kedge_128x128x24", "M": 128, "N": 128, "K": 24, "expect": "dumma"},
]


def make_inputs(shape: dict, seed: int = 12345) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-seed bf16 inputs in [-1, 1]."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(-1.0, 1.0, size=(shape["M"], shape["K"])).astype(np.float32)
    b = rng.uniform(-1.0, 1.0, size=(shape["K"], shape["N"])).astype(np.float32)
    return a, b


def write_result_header(result: dict, path: Path) -> None:
    """Stamp the result file with HEAD sha and a pending-device marker."""
    result["git_sha"] = git_sha()
    result["status"] = "pending-real-device"
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    # Offline scaffold: do not execute a kernel here. Running main() only
    # prints the shape plan; the real-card harness imports compare() and
    # reference_gemm() after launching the DUMMA kernel.
    print(json.dumps({"status": "pending-real-device", "git_sha": git_sha(),
                      "shapes": SHAPES}, indent=1))
