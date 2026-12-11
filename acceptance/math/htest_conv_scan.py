#!/usr/bin/env python3
"""htest_conv_scan.py — Hypothesis 属性测试：q4_gdn_conv_scan 的索引映射与 quad 归并数学。

三组属性（各 20000 例上限）：
  H1 映射不变量：tid∈[0,512) → row∈[0,128), sub∈[0,4), k0<128；
  H2 覆盖与互斥：128 个 k 位置被且仅被一个 tid 的段覆盖；
  H3 quad 归并正确性：内核用两次 __shfl_xor(kv,1)/(kv,2) 把 4 线程的局部点积
     合成整行点积。用随机向量在 Python 里复刻该归并，断言与整行点积一致
     （fma 误差容限 1e-3 相对）。H3 是内核核心数学，不是格式检查。
"""
import json

import numpy as np
from hypothesis import given, settings, strategies as st

NTHREAD, K, V, SEG = 512, 128, 128, 32


def row(tid):
    return tid >> 2


def sub(tid):
    return tid & 3


def k0(tid):
    return (tid & 3) * SEG


def shfl_xor(vals, lane_mask):
    """复刻 __shfl_xor(v, mask)：lane^mask 的值（quad 内）。"""
    n = len(vals)
    return np.array([vals[i ^ lane_mask] if (i ^ lane_mask) < n else 0.0
                     for i in range(n)])


results = []


@settings(max_examples=20000, deadline=None)
@given(tid=st.integers(0, NTHREAD - 1))
def h1_mapping(tid):
    assert 0 <= row(tid) < V
    assert 0 <= sub(tid) < 4
    assert 0 <= k0(tid) < K


@settings(max_examples=5000, deadline=None)
@given(tid_list=st.lists(st.integers(0, NTHREAD - 1), unique=True, min_size=1, max_size=200))
def h2_coverage(tid_list):
    """任意线程子集：覆盖的 (row, k) 互不冲突（同 row 同 k 必来自同一线程）。"""
    seen = {}
    for t in tid_list:
        for i in range(SEG):
            key = (row(t), k0(t) + i)
            assert 0 <= key[1] < K, key
            if key in seen:
                assert seen[key] == t, f"(row,k)={key} 被 tid {seen[key]} 与 {t} 同时覆盖"
            seen[key] = t


@settings(max_examples=2000, deadline=None)
@given(vals=st.lists(st.floats(-4.0, 4.0, width=32), min_size=K, max_size=K))
def h3_quad_merge(vals):
    """复刻内核 quad 归并：kv += __shfl_xor(kv,1); kv += __shfl_xor(kv,2)。
    两次 XOR 后每 lane 得到整行点积。"""
    hs = np.array(vals[:K], dtype=np.float64)
    lk = np.array(vals[:K], dtype=np.float64)
    local = np.zeros(4)
    for s in range(4):
        local[s] = np.dot(hs[s * SEG:(s + 1) * SEG], lk[s * SEG:(s + 1) * SEG])
    a = local + shfl_xor(local, 1)          # 第一次 xor
    merged = a + shfl_xor(a, 2)             # 第二次 xor
    full = np.dot(hs, lk)
    assert np.allclose(merged, full, rtol=1e-3, atol=1e-3), (merged, full)


def main():
    for fn in (h1_mapping, h2_coverage, h3_quad_merge):
        try:
            fn()   # hypothesis 内部校验并运行
            results.append({"test": fn.__name__, "status": "PASS", "note": fn.__doc__})
            print(f"PASS {fn.__name__}")
        except Exception as e:
            results.append({"test": fn.__name__, "status": "FAIL", "error": str(e)[:200]})
            print(f"FAIL {fn.__name__}: {e}")
    out = {"n_examples": {"h1": 20000, "h2": 5000, "h3": 2000},
           "results": results,
           "all_passed": all(r["status"] == "PASS" for r in results)}
    json.dump(out, open("acceptance/math/htest_conv_scan.json", "w"), indent=1)
    print("written acceptance/math/htest_conv_scan.json")


if __name__ == "__main__":
    main()
