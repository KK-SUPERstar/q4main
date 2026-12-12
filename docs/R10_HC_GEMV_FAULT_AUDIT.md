# R10 HC GEMV 故障根因审计（CPU-only，2026-12-13）

> 故障：q4_hc_gemv_down_silu → q4hc::hc_gemv_kernel<Epilogue::kSiluHC, 4>
> 证据：grid.x=512, grid.y=2, workgroup.x=128, W alloc=20MiB, invalid addr=W alloc end,
> hc_dim=8192, hc_count=4。本轮仅 CPU 静态分析，未动 GPU/venv/.so。

## 1. 完整调用链

```
hyperconnection.py mix（每层每 token）
  → amd/ops/hc_fused.py hc_decode_fused
    → hc_down_inject_silu(xn, w_down, hc, lora_rank, use_combine)
      → _wt(w_down)：[N,K] → 连续 [K,N]（转置缓存）
      → lib.q4_hc_gemv_down_silu(A, W, C, M, K, N, stream)
        → q4hc::launch<kSiluHC> → hc_gemv_kernel<kSiluHC,4><<<grid,128>>>
```

## 2. 调用方参数表（数学还原）

| 参数 | 值 | 依据 |
|---|---|---|
| M | 2 | grid.y=2（warmup batch=2）|
| N'（kernel 入参）| **32768** | grid.x=ceil(N/64)=512 → N=32768 |
| K | 2048（推）| 见下 |
| W 实际分配 | 20MiB=10,485,760 bf16 元素 | 证据 |
| W 实际形状 | **[K=2048, N=5120]** | 2048×5120=10,485,760 ✓ 精确闭合 |
| hc_count×hc_dim | 4×8192=32768 | 证据（=N'）|

**矛盾**：调用方传 N'=32768（=hc_count×hc_dim），但 W 实际 N=5120。

## 3. HIP 源码 Grid 公式（q4_hc_gemv.hip:86）

```cpp
dim3 grid((unsigned)((N + 63) / 64), (unsigned)M);   // grid.x=ceil(N/64)
W 访问（:66）：W + (size_t)k * N + col0（[K,N] 行主序）
```

## 4. 编译产物来源与 SHA256

| 项 | 值 |
|---|---|
| 源码 SHA256 | 56fd50a9…（q4_hc_gemv.hip）|
| .so SHA256 | 8cdc4ab6…（libq4hc_gemv.so，31552B，Dec 11 12:19）|
| 导出符号 | q4_hc_gemv_down_silu / up_sigmoid / up_gate_mix ✓ |
| **版本漂移** | .so 构建 12:19:05 **早于** NaN 修复 b938ad8 12:20:07——.so 不含 NaN 修复。**与地址故障无关**，独立漂移项 |

## 5. W 地址计算与边界证明

```
分配区间：元素 [0, 10,485,759]（20MiB/2B）
Kernel 读：W[k*N' + col0]，k∈[0,2048), col0∈[0,32768)
最大索引 = 2047×32768 + 32767 = 67,108,863
字节偏移 = 134,217,726 B ≈ 分配的 6.4× → 越界 ✓
invalid address = W alloc end ✓（首批越界读即触分配尾）
```

**结论：N'=32768 与 W 实际 N=5120 不匹配 → 内核按 N' 步进读取，6.4× 越过分配。**

## 6. 根因分类

**调用方参数错误**（证据支持）：
- N' = hc_count×hc_dim = 32768（调用方按 config 推导）
- W 实际 N = 5120（生产形状，UNVERIFIED 精确构成）
- repo amd/ops/hc_fused.py 用 N = w_down.shape[0]（正确）——**r9 故障调用方不在 repo overlay**
- 故障调用方位置：真机 venv 版本（UNVERIFIED——机器已退出，CPU 不可核）

**排除**：二进制索引错误（grid/W 公式与源码一致）；K 错误（K=2048 与 W[1] 一致）。

## 7. 最小修复方案（未实施）

调用方必须传 N = w_down.shape[0]（repo amd 已如此）——
定位真机 venv 中传 N'=hc_count×hc_dim 的调用行并修正。

## 8. CPU-only 回归测试方案

1. **边界数学测试**（CPU）：模拟 kernel 索引公式，断言
   max_index = (K-1)*N' + (N'-1) < K*N_alloc——N'≠N 时必失败（复现 r9）
2. **守卫测试**：hc_down_inject_silu 传 W=[2048,5120] 验证 N 取 shape[0]
3. **grid 一致性**：ceil(N/64) 与 W 列数闭合断言
4. **二进制漂移测试**：.so 构建时间 vs 源码提交时间（本轮已证 12:19<12:20）

## 状态

- 根因：**调用方参数错误（N'=32768 ≠ W N=5120）**——数学证明 ✓
- 故障调用方行：UNVERIFIED（真机 venv，CPU 不可核）
- 二进制漂移：NaN 修复未入 .so（独立问题）
- 本轮未修改任何生产代码（仅审计）
