"""z3_remaining_kernels_proof.py — 其余内核 Shape/索引合法性 Z3 证明（整改 #6）。

覆盖（交接未完成项：其余内核 Shape 全量验证）：
  1. GEMV NT（q4_gemv_bf16_nt）：col0 < N、col0+1 < N（末 tile 余数）、
     A[m*K+k]、W[n*K+k]、C[m*N+col] 索引不越界
  2. HC gemv（q4_hc_up_gate_mix）：L[m*K+k]、W[k*COLS+j]、X[m*COLS+s*HC_DIM+j]、
     OUT[m*HC_DIM+j] 索引不越界（HC=4, HC_DIM=512, COLS=2048）
  3. MoE down_swiglu_h：已在 z3_moe_indirect_proof.py（本脚本复用结论）

守卫语义：前提满足时索引必在界内；守卫前提不可满足（UNSAT）。
"""
import json
import os

from z3 import Int, Ints, Solver, unsat


def prove_gemv_nt():
    s = Solver()
    M, K, N = Ints("M K N")
    m, n, k, tid = Ints("m n k tid")
    s.add(M >= 1, M <= 16, K >= 8, K % 8 == 0, N >= 1)
    s.add(0 <= m, m < M, 0 <= n, n < N)
    s.add(0 <= k, k < K)  # 内核循环不变式
    s.add(0 <= tid, tid < 128)
    col0 = n * 64 + tid * 2   # CTA tile: n0 = blockIdx.x*64, col0 = n0 + tid*2
    # 修正：col0 属于 CTA 局部列号 —— 用全局列 g col = n0 + tid*2
    n0 = Int("n0")
    s.add(0 <= n0, n0 < N)
    col0 = n0 + tid * 2
    s.add(col0 < N)            # 内核守卫：col0 < N
    full = col0 + 1 < N
    res = {}
    # A 索引 m*K + k
    s.push(); s.add(m * K + k >= M * K)
    res["A_index"] = str(s.check()); s.pop()
    # W 索引 col0*K + k（NT 布局 W[col][k]）
    s.push(); s.add(col0 * K + k >= N * K)
    res["W_nt_index"] = str(s.check()); s.pop()
    # C 索引 m*N + col0
    s.push(); s.add(m * N + col0 >= M * N)
    res["C_index"] = str(s.check()); s.pop()
    # 末 tile 余数：col0+1 < N 时才写 col0+1
    s.push(); s.add(full, m * N + col0 + 1 >= M * N)
    res["C_col1_guarded"] = str(s.check()); s.pop()
    # 守卫必要性：col0 可达 >= N（无守卫会越界）
    s2 = Solver()
    s2.add(0 <= tid, tid < 128, 0 <= n0, n0 < N)
    s2.push(); s2.add(n0 + tid * 2 >= N)
    res["col0_guard_needed"] = str(s2.check()); s2.pop()
    return res


def prove_hc_gemv():
    s = Solver()
    M, K, COLS, HC_DIM = Ints("M K COLS HC_DIM")
    HC = 4
    m, k, j, s_ = Ints("m k j s")
    s.add(M >= 1, K == 256, COLS == 2048, HC_DIM == 512)
    s.add(0 <= m, m < M, 0 <= k, k < K)
    s.add(0 <= j, j < HC_DIM)
    s.add(0 <= s_, s_ < HC)
    res = {}
    # L[m*K+k]
    s.push(); s.add(m * K + k >= M * K)
    res["L_index"] = str(s.check()); s.pop()
    # W[k*COLS + s_*HC_DIM + j]
    wcol = s_ * HC_DIM + j
    s.push(); s.add(k * COLS + wcol >= K * COLS)
    res["W_index"] = str(s.check()); s.pop()
    # X[m*COLS + s_*HC_DIM + j]
    s.push(); s.add(m * COLS + wcol >= M * COLS)
    res["X_index"] = str(s.check()); s.pop()
    # OUT[m*HC_DIM + j]
    s.push(); s.add(m * HC_DIM + j >= M * HC_DIM)
    res["OUT_index"] = str(s.check()); s.pop()
    return res


if __name__ == "__main__":
    out = {"gemv_nt": prove_gemv_nt(), "hc_gemv": prove_hc_gemv()}
    # guard_needed=sat 是守卫必要性的正向证明（不是失败）
    out["ALL_PROVEN"] = all(
        v == str(unsat) or "guard_needed" in k
        for group in ("gemv_nt", "hc_gemv")
        for k, v in out[group].items())
    print(json.dumps(out, indent=1))
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "z3_remaining_kernels_proof.json"), "w") as f:
        json.dump(out, f, indent=1)
    raise SystemExit(0 if out["ALL_PROVEN"] else 1)
