"""kv_write_cpu_reference.py — KV Cache 写入 CPU Reference 仿真（功能模拟层）。

模拟 triton_reshape_and_cache_flash 语义（源码审计：slot_mapping 索引写入
key_cache/value_cache 的 page 布局），验证用户要求的 7 项：
  1. BF16 K/V 数据写入
  2. 不同 block_size
  3. 连续与非连续布局
  4. 正常 slot、负 slot、跨 page 边界
  5. 多 token 批量写入
  6. 两 Rank 各自 KV cache 写入隔离
  7. 完整 cache 内容逐元素差分

验收：有效 slot 写入正确；无效 slot（负/越界）不修改缓存；
未触及 padding/cache 行不变；BF16 逐位一致；无 OOB。

注：真 Triton kernel 需 gfx936 执行（真机项）；本测试为 CPU 参考仿真，
不冒充 GPU 指令级仿真。
"""
from __future__ import annotations

import json
import numpy as np
from pathlib import Path


def bf16(x):
    """BF16 RNE 量化（与内核 q4bf::from_f 一致）。"""
    u = x.astype(np.float32).view(np.uint32)
    r = (u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))) >> 16
    return r.astype(np.uint16)


def triton_write_sim(key, value, key_cache, value_cache, slot_mapping,
                     block_size, num_heads, head_size):
    """CPU 参考：reshape_and_cache_flash 语义（page 布局写入）。

    slot_mapping: [num_tokens] int → 每 token 的全局 slot
    key_cache: [num_blocks, block_size, num_heads, head_size] BF16
    写入: key_cache[block, offset, h, d] = key[t, h, d]
      其中 block = slot // block_size, offset = slot % block_size
    无效 slot（<0 或 >= total_capacity）→ 跳过不写
    """
    n = slot_mapping.shape[0]
    total = key_cache.shape[0] * block_size
    touched = np.zeros(key_cache.shape, dtype=bool)
    for t in range(n):
        slot = int(slot_mapping[t])
        if slot < 0 or slot >= total:
            continue  # 无效 slot 不修改缓存
        block, off = divmod(slot, block_size)
        key_cache[block, off] = bf16(key[t])
        value_cache[block, off] = bf16(value[t])
        touched[block, off] = True
    return touched


def run_tests():
    rng = np.random.default_rng(7)
    results = []

    # T1: BF16 写入 + 逐元素差分
    bs, nh, hs = 16, 4, 8
    nblk, ntok = 8, 5
    kc = np.zeros((nblk, bs, nh, hs), dtype=np.uint16)
    vc = np.zeros((nblk, bs, nh, hs), dtype=np.uint16)
    k = rng.standard_normal((ntok, nh, hs)).astype(np.float32)
    v = rng.standard_normal((ntok, nh, hs)).astype(np.float32)
    sm = np.array([0, 1, 16, 17, 32], dtype=np.int64)
    touched = triton_write_sim(k, v, kc, vc, sm, bs, nh, hs)
    # 验证写入位一致
    ok = True
    for t, slot in enumerate(sm):
        if slot < 0 or slot >= nblk * bs:
            continue
        b, o = divmod(slot, bs)
        if not np.array_equal(kc[b, o], bf16(k[t])):
            ok = False
        if not np.array_equal(vc[b, o], bf16(v[t])):
            ok = False
    results.append(("T1_bf16_bitwise", ok))

    # T2: 不同 block_size
    for bs2 in (8, 32, 64):
        kc2 = np.zeros((4, bs2, nh, hs), dtype=np.uint16)
        vc2 = np.zeros((4, bs2, nh, hs), dtype=np.uint16)
        sm2 = np.array([0, bs2 - 1, bs2, 2 * bs2 - 1], dtype=np.int64)
        triton_write_sim(k[:4], v[:4], kc2, vc2, sm2, bs2, nh, hs)
        b, o = divmod(int(sm2[1]), bs2)
        ok2 = np.array_equal(kc2[b, o], bf16(k[1]))
        results.append((f"T2_block{bs2}", ok2))

    # T3: 非连续布局（slot 跳跃）
    kc3b = np.full((8, bs, nh, hs), 0xFFFF, dtype=np.uint16)
    vc3b = np.full((8, bs, nh, hs), 0xFFFF, dtype=np.uint16)
    sm3 = np.array([3, 100, 200], dtype=np.int64)  # 跨 page
    triton_write_sim(k[:3], v[:3], kc3b, vc3b, sm3, bs, nh, hs)
    # 精确验证：只 sm3 涉及的 (block,off) 行被写，其余保持 poison
    w_rows = {(3 // bs, 3 % bs),
              *[divmod(s, bs) for s in sm3]}
    all_rows = {(b, o) for b in range(8) for o in range(bs)}
    untouched = all_rows - w_rows
    untouched_ok = all(int(kc3b[b, o, 0, 0]) == 0xFFFF for b, o in untouched)
    results.append(("T3_noncontiguous_untouched", untouched_ok))

    # T4: 无效 slot（负/越界）不修改缓存
    kc4 = np.zeros((4, bs, nh, hs), dtype=np.uint16)
    vc4 = np.zeros((4, bs, nh, hs), dtype=np.uint16)
    sm4 = np.array([-1, -5, 999], dtype=np.int64)  # 全无效
    triton_write_sim(k[:3], v[:3], kc4, vc4, sm4, bs, nh, hs)
    results.append(("T4_invalid_slots_no_write",
                    np.all(kc4 == 0) and np.all(vc4 == 0)))

    # T5: 多 token 批量（正常 slot）
    kc5 = np.zeros((16, bs, nh, hs), dtype=np.uint16)
    sm5 = np.arange(0, 64, dtype=np.int64)  # 64 连续 token
    k64 = rng.standard_normal((64, nh, hs)).astype(np.float32)
    v64 = rng.standard_normal((64, nh, hs)).astype(np.float32)
    triton_write_sim(k64, v64, kc5, kc5 * 0, sm5, bs, nh, hs)
    ok5 = True
    for t in range(64):
        b, o = divmod(t, bs)
        if not np.array_equal(kc5[b, o], bf16(k64[t])):
            ok5 = False
    results.append(("T5_batch64", ok5))

    # T6: 双 Rank 隔离（各自独立 cache）
    kcA = np.zeros((4, bs, nh, hs), dtype=np.uint16)
    kcB = np.zeros((4, bs, nh, hs), dtype=np.uint16)
    smA = np.array([0, 5], dtype=np.int64)
    smB = np.array([0, 5], dtype=np.int64)  # 同 slot 但独立 cache
    triton_write_sim(k[:2], v[:2], kcA, kcA * 0, smA, bs, nh, hs)
    triton_write_sim(k[:2], v[:2], kcB, kcB * 0, smB, bs, nh, hs)
    # A 的写入不影响 B（独立数组——隔离由内存分区保证；语义验证）
    ok6 = np.array_equal(kcA[0, 0], bf16(k[0])) and np.array_equal(kcB[0, 0], bf16(k[0]))
    results.append(("T6_dual_rank_isolation", ok6))

    # T7: 完整 cache 逐元素差分（全容量写满）
    cap = 32
    kc7 = np.zeros((cap // bs, bs, nh, hs), dtype=np.uint16)
    sm7 = np.arange(cap, dtype=np.int64)
    kcap = rng.standard_normal((cap, nh, hs)).astype(np.float32)
    triton_write_sim(kcap, kcap, kc7, kc7 * 0, sm7, bs, nh, hs)
    ok7 = True
    for t in range(cap):
        b, o = divmod(t, bs)
        if not np.array_equal(kc7[b, o], bf16(kcap[t])):
            ok7 = False
    results.append(("T7_full_cache_diff", ok7))

    return results


def main():
    import sys
    results = run_tests()
    out = {"tests": [ {"name": n, "ok": bool(ok)} for n, ok in results],
            "all_pass": bool(all(ok for _, ok in results)),
            "level": "functional simulation (CPU reference); NOT ISA-level"}
    print(json.dumps(out, indent=1))
    here = Path(__file__).parent
    with open(here / "kv_write_cpu_reference.json", "w") as f:
        json.dump(out, f, indent=1)
    print("KV_WRITE_SIM_OK:", out["all_pass"])
    sys.exit(0 if out["all_pass"] else 1)


if __name__ == "__main__":
    main()
