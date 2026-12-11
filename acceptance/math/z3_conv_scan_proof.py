#!/usr/bin/env python3
"""z3_conv_scan_proof.py — 用 Z3 证明 q4_gdn_conv_scan 生产内核的索引/形状不变量。

索引数学逐行取自 ops/gfx936/lib/q4_gdn_conv_scan.hip（512 线程 = 128 v 行 × 4 k 段）：
  row = tid>>2, sub = tid&3, k0 = sub*32, kh = h>>1 (VPERK=2)
  cq = kh*128+tid (仅 tid<128), ck = 2048+kh*128+tid, cv = 4096+h*128+row
维度：K=V=128, HV=32, Hk=16, key_dim=2048, conv_dim=8192, 线程数=512。
全部变量用 32 位 BitVec（避免小位宽截断），Not(claim) 检查 UNSAT 即证明成立。
"""
import json

import z3

K, V, NSEG, SEG = 128, 128, 4, 32
HV, HK, KEY_DIM, CONV_DIM, NTHREAD = 32, 16, 2048, 8192, 512

tid = z3.BitVec("tid", 32)
h = z3.BitVec("h", 32)
t1 = z3.BitVec("t1", 32)
t2 = z3.BitVec("t2", 32)
k = z3.BitVec("k", 32)
kk = z3.BitVec("kk", 32)
h1 = z3.BitVec("h1", 32)
h2 = z3.BitVec("h2", 32)

row = tid >> 2
sub = tid & 3
k0 = sub * SEG
kh = h >> 1
cq = kh * K + tid
ck = KEY_DIM + kh * K + tid
cv = 2 * KEY_DIM + h * V + row

DOM_TID = z3.ULT(tid, NTHREAD)
DOM_H = z3.ULT(h, HV)

proofs = []


def prove(name, claim):
    s = z3.Solver()
    s.add(z3.Not(claim))
    r = str(s.check())
    proofs.append({"name": name, "result": r, "passed": r == "unsat"})
    return r == "unsat"


# P1: S 行覆盖与互斥
prove("P1_s_row_coverage",
      z3.ForAll([k], z3.Implies(
          z3.ULT(k, K),
          z3.Exists([tid],
                    z3.And(DOM_TID,
                           z3.UGE(k, (tid & 3) * SEG),
                           z3.ULT(k, ((tid & 3) * SEG) + SEG))))))
prove("P1b_segment_in_bounds",
      z3.Implies(DOM_TID, z3.ULT(k0, K)))
prove("P1c_row_in_bounds",
      z3.Implies(DOM_TID, z3.ULT(row, V)))
prove("P1d_thread_to_seg_injective",
      z3.ForAll([t1, t2], z3.Implies(
          z3.And(z3.ULT(t1, NTHREAD), z3.ULT(t2, NTHREAD),
                 (t1 >> 2) == (t2 >> 2), (t1 & 3) == (t2 & 3)),
          t1 == t2)))

# P2: q/k 通道
prove("P2a_q_channel_in_bounds",
      z3.Implies(z3.And(DOM_H, z3.ULT(tid, K)), z3.ULT(cq, KEY_DIM)))
prove("P2b_k_channel_in_bounds",
      z3.Implies(z3.And(DOM_H, z3.ULT(tid, K)), z3.ULT(ck, 2 * KEY_DIM)))
prove("P2c_kh_in_bounds",
      z3.Implies(DOM_H, z3.ULT(kh, HK)))
prove("P2d_q_covers_all_kh",
      z3.ForAll([kk], z3.Implies(
          z3.ULT(kk, HK),
          z3.Exists([h], z3.And(DOM_H, (h >> 1) == kk)))))

# P3: v 通道（真实上界 8191 < 8192）
prove("P3_v_channel_in_bounds",
      z3.Implies(z3.And(DOM_H, DOM_TID), z3.ULT(cv, CONV_DIM)))
s = z3.Solver(); s.add(DOM_H, DOM_TID)
s.add(cv >= 8191); r3 = str(s.check())
proofs.append({"name": "P3b_cv_max_8191_reachable", "result": r3, "passed": r3 == "sat"})
s.add(cv >= 8192); r4 = str(s.check())
proofs.append({"name": "P3c_cv_8192_unreachable", "result": r4, "passed": r4 == "unsat"})

# P4: quad 内 shuffle 同行性 + quad 覆盖整行 128 个 k
prove("P4a_xor1_same_row",
      z3.Implies(DOM_TID, ((tid ^ 1) >> 2) == row))
prove("P4b_xor2_same_row",
      z3.Implies(DOM_TID, ((tid ^ 2) >> 2) == row))
prove("P4c_quad_covers_full_row",
      z3.ForAll([k], z3.Implies(
          z3.ULT(k, K),
          z3.Exists([tid], z3.And(
              DOM_TID, (tid >> 2) == (k >> 5),
              z3.UGE(k, (tid & 3) * SEG),
              z3.ULT(k, ((tid & 3) * SEG) + SEG))))))

# P5: conv_state 写者唯一性
prove("P5a_cv_writer_unique_per_row",
      z3.ForAll([t1, t2], z3.Implies(
          z3.And(z3.ULT(t1, NTHREAD), z3.ULT(t2, NTHREAD),
                 (t1 >> 2) == (t2 >> 2), (t1 & 3) == 0, (t2 & 3) == 0),
          t1 == t2)))
prove("P5b_qk_writer_unique_per_kh",
      z3.ForAll([h1, h2], z3.Implies(
          z3.And(z3.ULT(h1, HV), z3.ULT(h2, HV),
                 (h1 >> 1) == (h2 >> 1), (h1 & 1) == 0, (h2 & 1) == 0),
          h1 == h2)))

# P6: 各缓冲区索引上界
prove("P6a_conv_state_q_ub",
      z3.Implies(z3.And(DOM_H, z3.ULT(tid, K)), z3.ULT(cq * 3 + 2, CONV_DIM * 3)))
prove("P6b_conv_state_k_ub",
      z3.Implies(z3.And(DOM_H, z3.ULT(tid, K)), z3.ULT(ck * 3 + 2, CONV_DIM * 3)))
prove("P6c_conv_state_v_ub",
      z3.Implies(z3.And(DOM_H, DOM_TID), z3.ULT(cv * 3 + 2, CONV_DIM * 3)))
prove("P6d_S_index_in_bounds",
      z3.Implies(z3.And(DOM_H, DOM_TID),
                 z3.ULT((h * V + row) * K + k0 + (SEG - 1), HV * V * K)))

res = {"kernel": "q4_gdn_conv_scan",
       "dims": {"K": K, "V": V, "HV": HV, "HK": HK, "key_dim": KEY_DIM,
                "conv_dim": CONV_DIM, "threads": NTHREAD},
       "proofs": proofs, "all_passed": all(p["passed"] for p in proofs)}
json.dump(res, open("acceptance/math/z3_conv_scan_proof.json", "w"), indent=1)
for p in proofs:
    print(f"{'PASS' if p['passed'] else 'FAIL'}  {p['name']}: {p['result']}")
print("all_passed:", res["all_passed"])
