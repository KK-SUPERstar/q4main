"""Q4_DISPATCH_M3: shape/M-keyed GEMM fallback for split-K GEMV hook (default off).

Frozen independent switch: Q4_DISPATCH_M3=1 enables only entries measured on GPU.
All other calls keep the original split-K path or the original vLLM GEMM fallback.
No weight packing, no persistent weight copy: zero extra weight VRAM.
"""
import os
Q4_DISPATCH_M3_TABLE = frozenset({
    # target verify M=3 (hiBLAS/rocm_unquantized_gemm faster on gfx936)
    (3, 2048, 6144),  # GDN in_proj_qkvz  (packed local TP shard)
    (3, 2048, 32),    # GDN in_proj_ba
    (3, 2048, 2048),  # GDN out_proj / QSA o_proj
    (3, 2048, 4608),  # QSA qkv_proj
    (3, 8192, 272),   # HC packed down (combine+inject)
    (3, 8192, 256),   # HC replicated down
    (3, 256, 8192),   # HC up
    # MTP fc_hidden M=4 (T=1 x HC4)
    (4, 2048, 1024),
})
_Q4_DISPATCH_GEMM = 0

def q4_dispatch_use_gemm(m: int, k: int, n: int) -> bool:
    if os.getenv("Q4_DISPATCH_M3", "0") != "1":
        return False
    return (int(m), int(k), int(n)) in Q4_DISPATCH_M3_TABLE

def q4_dispatch_gemm_count() -> int:
    return _Q4_DISPATCH_GEMM
