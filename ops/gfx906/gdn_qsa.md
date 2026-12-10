# GDN / QSA / 融合算子实测（gfx906, 2026-12-09 第二轮）

真实规格全部取自 `ops/common/qwen4_shapes.txt` 与 `config.json`：
`hidden=2048`、`linear_conv_kernel_dim=4`、`linear_num_key_heads=16`、`linear_num_value_heads=32`、
`linear_key/value_head_dim=128`、`indexer_n_heads=4`、`indexer_head_dim=128`、`indexer_budget=2048`、
`indexer_compress_ratio=4`、`num_experts=256`、`top_k=8`、`hc_width=8192`。

测量协议：独立分配 + 10 次预热 + 9×20 median。`pressure` 模式在每组测量前 memset 512 MiB，
用于区分"L2 热态"与"完整模型访存压力下的冷态"。

---

## 1. GDN Conv1D

`y[t][c] = b[c] + sum_{k<4} w[c][k] * x[t-3+k][c]`，depthwise，C=8192。

| T | v1 逐 token 并行 | v2 权重常驻单 CTA 链 | v3 每线程 8 通道向量化 |
|---|---|---|---|
| 1 | 24.0 µs | **6.3 µs** | 9.9 µs |
| 64 | **26.2 µs / 40.0 GB/s** | 30.1 / 34.8 | 50.0 / 21.0 |
| 256 | **69.8 µs / 60.1 GB/s** | 126.8 / 33.1 | 188.3 / 22.3 |
| 1024 | **254.0 µs / 66.0 GB/s** | 490.2 / 34.2 | 725.3 / 23.1 |

结论（实测，非推测）：
1. prefill 阶段 **token 并行（v1）最优**，权重常驻（v2）在 T≥64 时反而慢一倍——
   grid 只有 32 个 CTA，64 CU 上一半空闲，且每 CTA 串行 T 次，延迟无法隐藏。
2. 向量化（v3）**没有收益**：当前 t 的 8 通道能合成 uint4，但历史 `t-1..t-3` 仍是跨
   `C*2=16 KiB` 的标量读，向量化只优化了 1/4 的访存，反而增加了寄存器压力。
3. 66 GB/s 的天花板来自**布局**而非 kernel：每个通道每次只读 4 个 half（8 B），
   stride 16 KiB，无法形成 128 B 事务。真正的优化点在生产者侧——
   让 `in_proj_qkv` 写出时按 `[channel][token]` 排布，conv1d 就能连续读。
   这需要改上游 GEMM 的输出布局，属于集成决策，不在本算子内。
4. T=1（decode）时 6.3 µs 已接近 launch 下限（3.04 µs + 小搬运），无优化空间。

状态：**BASELINE + 布局限制结论**。正确性 maxAbsErr ≤ 4.9e-4（FP16 输出，相对误差 < 1e-3）。

---

## 2. GDN SSM Decode（gated delta rule）

`S[h][i][j]` fp32，h∈[0,32)，i,j∈[0,128)，state 2 MiB。
`S *= exp(g); kv[j] = Σ_i S[i][j]k[i]; d[j] = (v[j]-kv[j])·β; S[i][j] += k[i]d[j]; o[j] = Σ_i S[i][j]q[i]`

| impl | ms | 有效带宽 | maxAbsErr | pressure 下 |
|---|---|---|---|---|
| v1 每 (head, 列块) 一个 CTA，32 线程 | 664.1 µs | 6.39 GB/s | 2.09e-07 | 666.3 µs |
| **v2 每 head 一个 CTA，warp 覆盖 32 列，8 warp 分行** | **53.8 µs** | **78.9 GB/s** | **5.96e-08** | 54.1 µs |

**收益 12.3×**（664.1 → 53.8 µs），且 pressure 模式下只差 0.5%，说明收益不是靠缓存，
而是把非合并的逐列访问改成了 warp 级 128 B 合并访问 + LDS 归约。

正确性：v2 首轮实现漏了输出跨 warp 归约，误差 0.543（错误结果，已作废）；
修正后误差 5.96e-08。**该 bug 及修复过程保留在日志里，不隐藏。**

剩余空间：78.9 GB/s 只有 HBM 上限的 12%。原因明确——只有 32 个 CTA（每 head 一个），
64 CU 用不满。下一轮候选：按 (head, 列半区) 切 64 CTA，或把 i 维再 split 成 2 段。
寄存器 26、LDS 2 KiB，资源不构成限制。

---

## 3. QSA Indexer 打分

`logits[t][b] = Σ_{d<512} q[t][d]·k[b][d]`，H=4 × D=128 = 512 维。

| T | B | v1 warp/block | v2 4 block/CTA |
|---|---|---|---|
| 1 | 512 | 24.0 µs / 22.0 GB/s | 24.0 / 22.0 |
| 1 | 1024 | 24.0 / 44.0 | 23.9 / 44.0 |
| 1 | 4096 | 24.0 / 175.7 | 23.9 / 176.4 |
| 1 | 8192 | 32.0 / 263.0 | **26.9 / 313.5** |
| 32 | 512 | 53.8 / 312 GFLOP/s | **32.4 / 517** |
| 32 | 1024 | 103.8 / 323 | **53.6 / 626** |
| 32 | 4096 | 403.9 / 332 | **222.4 / 603** |
| 32 | 8192 | 803.3 / 334 | **462.3 / 581** |

结论：
1. T=1（decode）时全部落在 24 µs 的平台，**这是 launch + 单波次的下限，不是带宽**。
   8 KiB 的 key 读取在 24 µs 内只跑出 313 GB/s，是因为 8192 个 warp 每个只读 1 KiB。
2. T=32 时 v2 比 v1 快 **1.74×**，因为 q 常驻 LDS，4 个 block 共享一次 q 读取。
3. 计算吞吐 581–626 GFLOP/s，只有 FP16 峰值的 4.5%（峰值本身是 SPEC-NOT-MEASURED）。
   瓶颈是每 warp 只算 512 维点积就结束，算术强度 1 FLOP/B，纯访存 bound。
4. 正确性 maxAbsErr ≤ 4.8e-7。

状态：**BASELINE**（可测、可用，但未达带宽上限；T=1 已到 launch 下限）。

---

## 4. QSA Sparse Attention —— BLOCKED

实现：warp 级 online softmax，1 warp 处理 (token, head)，32 lane 各持 D/32=4 维，
split-K=4 加 merge kernel。

**结果：两次修复后仍触发 GPU VMFault（HSA_STATUS_ERROR_EXCEPTION, code 0x1016），无任何数据产出。**
已核对的边界：q/o 索引最大 511（分配 512 元素）、k/v 索引最大 65535（分配 65536 元素）、
split 输出索引最大 2047（分配 2048 float）、grid 数按 warp 数向上取整。
未找到越界点，按"无收益即停机"原则**停止继续烧卡时**。

状态：**BLOCKED**（原因：kernel 触发硬件异常，两轮定位未果）。
下一步建议：先用 `hipMemcheck`/compute-sanitizer 等价工具在单 kernel 上定位，
或在 x86 侧用同一索引逻辑做 host 模拟；不在 DCU 上继续盲试。

---

## 5. MoE Router 全链

`logits[e] = W[e]·x`（E=256, K=2048）→ top-8 → 按 expert id 排序 → 归一化。

| impl | ms | 有效带宽 | 权重重合 |
|---|---|---|---|
| 朴素：1 CTA 内逐 expert 串行 | 453.7 µs | 2.31 GB/s | err 7.45e-8，id 全一致 |
| 2 launch：row-per-CTA dot + topk | **260.6 µs** | 4.02 GB/s | 同上 |

问题：同样 1 MiB 的权重读取，GEMV 基准只要 8 µs（131 GB/s），这里 260 µs。
两者 kernel 结构已对齐（每 CTA 一行、256 线程协作、warp 归约 + LDS 合并），
差异无法用并行度解释。**标记 NO_GAIN，原因未定位**，不继续在同一实现上试参数。

注：top-8 需要全局 256 个 logit，单 kernel 内无法在不引入 cooperative launch 的情况下完成，
因此"融合成 1 launch"在 gfx906 上不成立，2 launch 是结构性下限。

---

## 6. HC / GemmaRMSNorm + SiLU + gate

D=8192，`y = (x·rstd·(1+w)) · silu(z) · g`。

| impl | ms | 有效带宽 | 差值 |
|---|---|---|---|
| 融合 1 launch（x 缓存 LDS） | **30.0 µs** | 2.73 GB/s | maxAbsErr 0 |
| 分段 3 launch | 37.1 µs | 2.21 GB/s | 同 |

1.24× 收益，来自省掉 2 次 launch 与 2 个中间张量的读写。绝对值偏低是因为只有 1 个 CTA
（8192 元素 / 256 线程 = 32 个/线程），单 CU 上限约 10 GB/s，2.73 GB/s 仍有空间，
但再拆 CTA 需要两阶段全局归约，会多一次 launch，净收益需重测。

---

## 7. Graph 捕获 / 重放

8 个算子组成链（4× hc_fused + 4× silu），实测 2 个 graph 节点。

| impl | ms |
|---|---|
| 逐 launch | 141.2 µs |
| graph replay | 137.5 µs |

**1.027×，基本无收益**。原因：链上每个 kernel 30 µs，远大于 3.04 µs 的 launch 开销，
CPU 提交不是瓶颈。graph 的价值要到"几十个微秒级小 kernel"时才体现，
当前这个链不满足条件。状态 **NO_GAIN**（有证据，非未测）。

---

## 8. 本轮卡时

| 作业 | 内容 | 卡时 |
|---|---|---|
| 130660052 | GDN/QSA/融合 首轮（QSA 崩溃） | 17 s |
| 130660163 | 修复后重跑（QSA 仍崩） | 15 s |
| 130660317 | 二轮修复（GDN 修好，QSA 仍崩） | 13 s |
| **本轮合计** | | **45 s** |
| 累计（含上一轮 91 s） | | **136 s = 0.0378 DCU·h** |

编译全部在 login01 CPU 节点，零卡时。
