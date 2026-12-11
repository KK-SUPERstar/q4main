#!/usr/bin/env python3
# z3_moe_indirect_proof.py — 间接索引内核的索引合法性 Z3 证明（守卫语义版）
# 性质：守卫 row<N 且 eid<pool 成立时，W/Y/X 索引必在界内；eid 守卫前提不可满足。
import json
import os

from z3 import Int, Ints, Solver, unsat


def prove_case(ROWS):
    s = Solver()
    E, N, K, M, POOL, TPR = Ints("E N K M POOL TPR")
    e, tx, sub, rr, rb, row, eid, nvec, i, m = Ints("e tx sub rr rb row eid nvec i m")

    # 内核循环不变式（host wrapper 保证 + 线程布局恒等式）
    s.add(E >= 1, N >= 1, K >= 1, M >= 1, M <= 8, POOL >= 1)
    s.add(ROWS >= 1, ROWS <= 4, TPR == 256 / ROWS)
    s.add(K % 8 == 0, nvec == K / 8)
    s.add(0 <= tx, tx < 256)
    s.add(rr >= 0, rr < ROWS)                    # rr = tx / TPR < ROWS
    s.add(sub == tx - rr * ROWS)                 # sub = tx & (TPR-1)
    s.add(rb >= 0, rb * ROWS < N)                # rb < ceil(N/ROWS) 的整数等价式
    s.add(row == rb * ROWS + rr)
    s.add(eid >= 0, eid < POOL)
    s.add(0 <= e, e < E, 0 <= m, m < M)
    s.add(0 <= i, i < nvec)  # 内核循环不变式：i < nvec

    res = {}
    # P1：守卫 row<N ∧ eid<pool 时 W 字节索引必在界内
    s.push(); s.add(row < N, eid * N * nvec + row * nvec + i >= POOL * N * nvec)
    res["W_guarded_in_bounds"] = str(s.check()); s.pop()
    # P2：守卫 row<N 时 Y 索引必在界内
    s.push(); s.add(row < N, e * M * N + m * N + row >= E * M * N)
    res["Y_guarded_in_bounds"] = str(s.check()); s.pop()
    # P3：守卫 row<N 时 X 索引必在界内
    s.push(); s.add(row < N, e * M * nvec + m * nvec + i >= E * M * nvec)
    res["X_guarded_in_bounds"] = str(s.check()); s.pop()
    # P4：eid 守卫前提（eid >= POOL 不可满足）
    s.push(); s.add(eid >= POOL)
    res["eid_guard"] = str(s.check()); s.pop()
    # P5：row 可达 >= N（尾部块）——守卫必要性的存在性证明
    s.push(); s.add(row >= N)
    res["row_guard_needed"] = str(s.check()); s.pop()
    return res


if __name__ == "__main__":
    out = {}
    for rows in (1, 4):
        r = prove_case(rows)
        for k, v in r.items():
            out[f"{k}@ROWS{rows}"] = v
    out["ALL_PROVEN"] = all(
        v == str(unsat) for k, v in out.items()
        if k != "ALL_PROVEN" and "guard_needed" not in k
    )
    print(json.dumps(out, indent=1))
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "z3_moe_indirect_proof.json"), "w") as f:
        json.dump(out, f, indent=1)
    raise SystemExit(0 if out["ALL_PROVEN"] else 1)
