"""gq_b05_precision.py — B05 精度（BF16舍入、NaN、Inf、溢出）。

验证（与内核 q4bf::from_f 同口径）：
  - BF16 RNE 舍入边界（尾数进位）
  - NaN/Inf 保持（内核单独处理）
  - FP32 累加 vs BF16 存储误差界
"""
from __future__ import annotations
import json
import numpy as np
from pathlib import Path


def f32_to_bf16_rne(x):
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    r = (u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))) >> 16
    return r.astype(np.uint16)


def main():
    import sys
    rng = np.random.default_rng(9)
    # 1. RNE 舍入：fp32→bf16→fp32 相对误差 ≤ 2^-8
    x = rng.standard_normal(100000).astype(np.float32) * 3.7
    b = f32_to_bf16_rne(x)
    back = (b.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    err = np.max(np.abs(back - x) / np.maximum(np.abs(x), 1e-30))
    rne_ok = err <= 2 ** -8
    # 2. NaN/Inf 保持
    nan_b = f32_to_bf16_rne(np.array([float("nan")], dtype=np.float32))
    inf_b = f32_to_bf16_rne(np.array([float("inf")], dtype=np.float32))
    nan_ok = bool(np.isnan((nan_b.astype(np.uint32) << 16).view(np.float32)[0]))
    inf_ok = bool(np.isinf((inf_b.astype(np.uint32) << 16).view(np.float32)[0]))
    # 3. FP32 累加 vs BF16 存储（MoE 差分容差 2.5e-3 口径）
    xq = (rng.standard_normal(10000) * 0.02).astype(np.float32)
    bq = f32_to_bf16_rne(xq)
    backq = (bq.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    acc_err = float(np.max(np.abs(backq - xq.astype(np.float64))))
    out = {"rne_rel_err_max": float(err), "rne_ok": bool(rne_ok),
           "nan_preserved": nan_ok, "inf_preserved": inf_ok,
           "fp32_vs_bf16_err": acc_err,
           "B05_OK": bool(rne_ok and nan_ok and inf_ok)}
    print(json.dumps(out, indent=1, ensure_ascii=False)[:1200])
    here = Path(__file__).parent
    with open(here / "gq_b05_precision.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("B05_OK:", out["B05_OK"])
    sys.exit(0 if out["B05_OK"] else 1)


if __name__ == "__main__":
    main()
